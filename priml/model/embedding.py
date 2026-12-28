"""Embedding layers.

:class:`MultiHotEmbedding`'s fixed-point gradient transcribes PufferLib's embedding
bag; its Triton kernels are :mod:`priml.model.multi_hot_kernel`.

References:
    https://github.com/PufferAI/PufferLib
        Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``ocean/craftax/craftax.cu``, pin
        ``6ffa5b10``.

"""

from __future__ import annotations

from dataclasses import KW_ONLY
from functools import cache, partial
from typing import TYPE_CHECKING, Protocol, override

import itertools

from configgle import Fig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensor
from torch.nn import functional

import torch

from priml.cost import register_reference
from priml.model.custom_types import DepthIndex, ShardStyle
from priml.model.init import InitFn, call_init, normal, truncated_normal
from priml.model.multi_hot_kernel import (
    backward_runs_triton,
    forward_runs_triton,
    multi_hot_backward_triton,
    multi_hot_forward_triton,
)


if TYPE_CHECKING:
    from collections.abc import Sequence


class Embedding(nn.Embedding):
    """Embedding with truncated normal init."""

    class Config(Fig["Embedding"], kw_only=False):
        channels_in: int = -1
        """Vocabulary size: the input token range the table indexes."""

        channels_out: int = -1
        """Dimensionality of each embedding vector."""

        _: KW_ONLY

        padding_idx: int | None = None
        """Index whose embedding is zeroed out (e.g. for padding tokens)."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

        lookup_dtype: torch.dtype | None = None
        """Optional compute dtype for gathered rows; the master table is unchanged."""

        shard: ShardStyle | None = None
        """Tensor-parallel shard style over the mesh tp dim; ``None`` replicates."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (-1 = no scaling).

        Present, and forwarded, for the same reason ``Linear`` and ``Conv``
        carry one: every initializer in :mod:`priml.model.init` divides by
        ``sqrt(depth + 1)`` and DEFAULTS that depth to 1, so a table that never
        states one is drawn at 0.707 of the spread it asked for. A lookup table
        has no residual branch to scale down, hence -1 rather than a depth."""

        init_weight: InitFn = partial(truncated_normal, std=0.02)
        """Draws the table.

        A slot rather than a fixed rule, because the right spread is a property
        of what READS the table: one feeding an RMS norm has its scale divided
        out and wants unit variance, while one summed into a residual stream
        does not."""

    def __init__(self, config: Config) -> None:
        self.shard = config.shard
        self.depth_index = config.depth_index
        self._init_weight = config.init_weight
        self.lookup_dtype = config.lookup_dtype
        super().__init__(
            num_embeddings=config.channels_in,
            embedding_dim=config.channels_out,
            padding_idx=config.padding_idx,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def reset_parameters(self) -> None:
        # Depth is PASSED, as every other parameterized module here passes it.
        # Omitting it does not mean "no scaling": it takes the initializer's own
        # default of 1, which divides by sqrt(2) -- a table 0.707 as wide as the
        # one requested, invisible to every shape, name, and dtype check.
        call_init(self._init_weight, self.weight, depth_index=self.depth_index)
        if self.padding_idx is not None:
            with torch.no_grad():
                self.weight[self.padding_idx].fill_(0)

    @override
    def forward(self, input: Tensor) -> Tensor:
        """Gather rows, casting the lookup view when requested."""
        weight = (
            self.weight
            if self.lookup_dtype is None
            else self.weight.to(self.lookup_dtype)
        )
        return functional.embedding(
            input,
            weight,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )


class MultiHotEmbedding(nn.Module):
    """Embed rows of multi-hot cells: sum each cell's rows, then append the scalars.

    A row packs ``num_cells`` cells of ``len(offsets)`` categorical ids, then
    ``num_scalars`` continuous values. Every field has its own vocabulary: the
    rows of one shared table from its offset on. A cell's embedding is the sum
    of its fields' rows, added in fp32 in field order and rounded once to the
    table's dtype; the scalars pass through. So a cell is a multi-hot vector
    over the table, one hot per field, and its embedding is that vector times
    the table.

    A module of its own rather than an ``nn.Embedding``: it reads packed rows,
    not token ids, so code that special-cases embeddings (tensor-parallel
    sharding, for one) must not take it for one. Autograd reaches the table
    through :meth:`backward`, which is exact: each contribution is rounded to a
    multiple of ``2^-24`` and summed as an integer, so no scatter order can
    move a bit.
    """

    class Config(Fig["MultiHotEmbedding"], kw_only=False):
        """The table, and the packed row's layout."""

        channels_in: int = -1
        """Rows: every field's vocabulary laid end to end."""

        channels_out: int = -1
        """Width of one embedding, and of one summed cell."""

        _: KW_ONLY

        offsets: tuple[int, ...] = (0,)
        """Each field's first row in the table; the tuple's length is the
        field count."""

        num_cells: int = 1
        """Cells per row, each ``len(offsets)`` ids wide."""

        num_scalars: int = 0
        """Continuous values after the cells, copied through unchanged."""

        dtype: torch.dtype | None = None
        """The table's dtype; ``None`` is torch's default unless a parent sets it."""

        init_weight: InitFn = partial(normal, std=1.0)
        """Draws the table; N(0, 1), as ``nn.Embedding`` draws its own."""

        @property
        def observation_size(self) -> int:
            """Width of one packed row: the cells' ids, then the scalars."""
            return self.num_cells * len(self.offsets) + self.num_scalars

        @property
        def channels_concat(self) -> int:
            """Width of the features: every cell's embedding, then the scalars."""
            return self.num_cells * self.channels_out + self.num_scalars

    def __init__(self, config: Config) -> None:
        """Allocate the table and draw it.

        Args:
          config: The table's geometry, dtype and initializer.

        """
        super().__init__()
        if (
            not config.offsets
            or config.offsets[0] != 0
            or any(a >= b for a, b in itertools.pairwise(config.offsets))
            or config.offsets[-1] >= config.channels_in
        ):
            raise ValueError(
                "offsets must start at 0, increase strictly, and stay below channels_in.",
            )
        self.weight = nn.Parameter(
            torch.empty(config.channels_in, config.channels_out, dtype=config.dtype),
        )
        self._init_weight = config.init_weight
        self.num_cells = config.num_cells
        self.num_scalars = config.num_scalars
        self.field_offsets = config.offsets
        """The offsets on the host: reading the device buffer would sync."""
        self.offsets: Tensor
        self.register_buffer(
            "offsets",
            torch.tensor(config.offsets, device=self.weight.device),
            persistent=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the table with the config's initializer, undivided by any depth."""
        self.offsets = torch.tensor(self.field_offsets, device=self.weight.device)
        call_init(self._init_weight, self.weight, depth_index=())

    @override
    def forward(self, input: Tensor) -> Tensor:
        """Embed one packed row per leading index.

        On a CUDA device with a bf16 table this is one Triton launch per batch;
        elsewhere the torch reference. Either way autograd differentiates the
        table through :func:`multi_hot_backward`.

        Args:
          input: Packed rows, ``[..., observation_size]``, in any float dtype
            whose values are the cells' ids and the scalars.

        Returns:
          features: ``[..., channels_concat]`` in the table's dtype.

        """
        return _MultiHotLookup.apply(
            input,
            self.weight,
            self.offsets,
            list(self.field_offsets),
            self.num_cells,
        )


def _lookup_backward(
    ctx: _LookupContext,
    /,
    *grad_outputs: Tensor,
) -> tuple[None, Tensor, None, None, None]:
    """Return the table's fixed-point gradient; nothing else takes one."""
    (grad,) = grad_outputs
    input, weight, offsets = ctx.saved_tensors
    backward = (
        _multi_hot_backward_op if isinstance(grad, FakeTensor) else multi_hot_backward
    )
    return (
        None,
        backward(
            input,
            grad,
            weight,
            offsets,
            field_offsets=ctx.field_offsets,
            num_cells=ctx.num_cells,
        ),
        None,
        None,
        None,
    )


def multi_hot_forward(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor,
    num_cells: int,
) -> Tensor:
    """Embed packed rows: Triton for a CUDA bf16 table, else the torch reference.

    Args:
      input: Packed rows, ``[..., num_cells * fields + scalars]``.
      weight: The table, ``[rows, width]``.
      offsets: Each field's first table row, on the table's device.
      num_cells: Cells per packed row.

    Returns:
      features: ``[..., num_cells * width + scalars]`` in the table's dtype.

    """
    if forward_runs_triton(input, weight):
        return multi_hot_forward_triton(input, weight, offsets, num_cells)
    return multi_hot_forward_torch(input, weight, offsets, num_cells)


def multi_hot_forward_torch(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor,
    num_cells: int,
) -> Tensor:
    """Embed with torch ops, in field order: the reference, and the CPU path.

    Args:
      input: As for :func:`multi_hot_forward`.
      weight: As for :func:`multi_hot_forward`.
      offsets: As for :func:`multi_hot_forward`.
      num_cells: As for :func:`multi_hot_forward`.

    Returns:
      features: As for :func:`multi_hot_forward`.

    """
    cells = num_cells * offsets.shape[0]
    ids = input[..., :cells].reshape(*input.shape[:-1], num_cells, -1).long()
    rows = functional.embedding(ids + offsets, weight).float()
    # Sequential in field order: a reduction would add in another order.
    summed = rows[..., 0, :]
    for field in range(1, rows.shape[-2]):
        summed = summed + rows[..., field, :]
    dtype = weight.dtype
    return torch.cat(
        (summed.to(dtype).flatten(-2), input[..., cells:].to(dtype)),
        dim=-1,
    )


def multi_hot_backward(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    offsets: Tensor,
    *,
    field_offsets: list[int],
    num_cells: int,
) -> Tensor:
    """Return the table's gradient, accumulated in 2^-24 fixed point.

    Each contribution is rounded to a multiple of 2^-24, the integers are
    summed in int64 -- exact whatever the scatter order, and wrapping as
    unsigned atomics do -- and the sums are decoded through double and
    float before rounding to the table's dtype. On a CUDA device with a
    bf16 table in the layout its kernels unroll (eight fields, rows a power
    of two of at least 16 wide) this is :func:`multi_hot_backward_triton`, two
    launches and no host read, so a captured graph can hold it; otherwise
    :func:`multi_hot_backward_torch`, whose sums are the same integers.

    Args:
      input: The forward's packed rows.
      grad_output: Gradient of the forward's features; the scalar
        columns carry none.
      weight: The forward's table; only its shape and dtype are read.
      offsets: The forward's field offsets, on its device; the kernel reads them.
      field_offsets: The same offsets on the host.
      num_cells: Cells per packed row.

    Returns:
      grad_weight: The table's, ``[rows, width]`` in its dtype.

    """
    if backward_runs_triton(input, weight, field_offsets):
        return multi_hot_backward_triton(
            input,
            grad_output,
            weight,
            offsets,
            field_offsets=field_offsets,
            num_cells=num_cells,
        )
    return multi_hot_backward_torch(
        input,
        grad_output,
        weight,
        offsets,
        field_offsets=field_offsets,
        num_cells=num_cells,
    )


def multi_hot_backward_torch(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    offsets: Tensor,
    *,
    field_offsets: Sequence[int],
    num_cells: int,
) -> Tensor:
    """Return the table's gradient with torch ops: the reference and the CPU path.

    Args:
      input: As for :func:`multi_hot_backward`.
      grad_output: As for :func:`multi_hot_backward`.
      weight: As for :func:`multi_hot_backward`.
      offsets: Unread; the host offsets index on any device without a sync.
      field_offsets: As for :func:`multi_hot_backward`.
      num_cells: As for :func:`multi_hot_backward`.

    Returns:
      grad_weight: As for :func:`multi_hot_backward`.

    """
    del offsets
    fields = len(field_offsets)
    width = weight.shape[1]
    ids = input[..., : num_cells * fields].reshape(-1, fields).long()
    fixed = (
        (grad_output[..., : num_cells * width].float() * 2.0**24)
        .round()
        .long()
        .reshape(-1, width)
    )
    total = torch.zeros(weight.shape, dtype=torch.int64, device=input.device)
    for field, offset in enumerate(field_offsets):
        total.index_add_(0, ids[:, field] + offset, fixed)
    return (total.double() * 2.0**-24).float().to(weight.dtype)


class _LookupContext(Protocol):
    """What the lookup keeps between its forward and its backward."""

    field_offsets: list[int]
    num_cells: int
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


# Real tensors launch directly: dispatching through a custom op measured 30 us
# more per step. Only fake tensors (a traced cost, a compile), which a Triton
# launch cannot take, go through the ops and their fakes. Every tensor the
# backward reads is saved from the forward's arguments, never read off the
# module, whose tensors a caller may have swapped for the forward only.
class _MultiHotLookup(torch.autograd.Function):
    """The lookup as an autograd node whose backward is the fixed-point one."""

    @classmethod
    @override
    def forward(
        cls,
        ctx: _LookupContext,
        /,
        input: Tensor,
        weight: Tensor,
        offsets: Tensor,
        field_offsets: list[int],
        num_cells: int,
    ) -> Tensor:
        ctx.field_offsets = field_offsets
        ctx.num_cells = num_cells
        ctx.save_for_backward(input, weight, offsets)
        if isinstance(input, FakeTensor):
            _register_cost_references()
            return _multi_hot_forward_op(input, weight, offsets, num_cells)
        return multi_hot_forward(input, weight, offsets, num_cells)

    # Torch declares ``backward`` a staticmethod, and an override must stay one.
    backward = staticmethod(_lookup_backward)


@torch.library.custom_op("priml::multi_hot_forward", mutates_args=())
def _multi_hot_forward_op(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor,
    num_cells: int,
) -> Tensor:
    return multi_hot_forward(input, weight, offsets, num_cells)


@_multi_hot_forward_op.register_fake
def _multi_hot_forward_fake(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor,
    num_cells: int,
) -> Tensor:
    scalars = input.shape[-1] - num_cells * offsets.shape[0]
    return input.new_empty(
        (*input.shape[:-1], num_cells * weight.shape[1] + scalars),
        dtype=weight.dtype,
    )


@torch.library.custom_op("priml::multi_hot_backward", mutates_args=())
def _multi_hot_backward_op(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    offsets: Tensor,
    *,
    field_offsets: list[int],
    num_cells: int,
) -> Tensor:
    return multi_hot_backward(
        input,
        grad_output,
        weight,
        offsets,
        field_offsets=field_offsets,
        num_cells=num_cells,
    )


@_multi_hot_backward_op.register_fake
def _multi_hot_backward_fake(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    offsets: Tensor,
    *,
    field_offsets: list[int],
    num_cells: int,
) -> Tensor:
    del input, offsets, field_offsets, num_cells
    return grad_output.new_empty(weight.shape, dtype=weight.dtype)


# Once per process, on the first traced lookup: ``cost`` then counts both ops as
# the torch path's ops.
@cache
def _register_cost_references() -> None:
    register_reference("priml::multi_hot_forward", multi_hot_forward_torch)
    register_reference("priml::multi_hot_backward", multi_hot_backward_torch)
