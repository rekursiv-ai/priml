"""Causal n-gram embeddings and their fused value mixing.

The fused kernels are ``ngram_mix_kernel``.
"""

from collections.abc import Callable
from dataclasses import field
from functools import partial
from typing import NamedTuple, Protocol, Self, cast, override

from configgle import Fig, Makes
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.baselines.nanochat.ngram_mix_kernel import (
    clear_marked_sinks_cuda,
    mix_backward_cuda,
    mix_forward_cuda,
)
from priml.model.embedding import Embedding
from priml.model.narrow_embedding import NarrowEmbedding


class _FusedContext(Protocol):
    saved_tensors: tuple[Tensor, ...]
    sources: int
    marked: int

    def save_for_backward(self, *tensors: Tensor) -> None: ...


class NgramEmbedding(NarrowEmbedding):
    """Embed direct or hashed tokens and add optional context embeddings."""

    class Config(Makes["NgramEmbedding"], NarrowEmbedding.Config):
        multipliers: tuple[int, ...] = ()
        """Causal hash coefficients, current token first; empty uses direct IDs."""

        scale: float = 1.0
        """Multiplier applied to this lookup before adding its contexts."""

        contexts: dict[str, NarrowEmbedding.Config] = field(
            default_factory=dict[str, NarrowEmbedding.Config],
        )
        """Named context embeddings added in insertion order; empty adds none."""

        @override
        def finalize(self) -> Self:
            for context in self.contexts.values():
                context.channels_out = self.channels_out
                context.dtype = self.dtype
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.multipliers = config.multipliers
        self.num_embeddings = config.channels_in
        self.scale = config.scale
        self.contexts = nn.ModuleDict(
            {name: context.make() for name, context in config.contexts.items()},
        )

    @override
    def reset_parameters(self) -> None:
        """Reset this lookup and its contexts in their construction order."""
        super().reset_parameters()
        for context in self.contexts.values():
            assert isinstance(context, NarrowEmbedding)
            context.reset_parameters()

    @override
    def forward(self, tokens: Tensor, **kwargs: object) -> Tensor:
        """Add direct or hashed token lookups and configured context embeddings.

        Args:
          tokens: Token IDs with sequence on the last axis.
          **kwargs: Messages forwarded to the embedding components.

        Returns:
          embeddings: Token representations with channels on the last axis.

        """
        indices = tokens
        if self.multipliers:
            indices = tokens * self.multipliers[0]
            for lag, multiplier in enumerate(self.multipliers[1:], start=1):
                previous = functional.pad(tokens, (lag, 0))[..., :-lag]
                indices = indices + multiplier * previous
            indices = indices % self.num_embeddings
        output = super().forward(indices, **kwargs)
        if self.multipliers:
            prefix = len(self.multipliers) - 1
            output = torch.cat(
                (torch.zeros_like(output[..., :prefix, :]), output[..., prefix:, :]),
                dim=-2,
            )
        if self.scale != 1.0:
            output = self.scale * output
        for context in self.contexts.values():
            assert isinstance(context, NarrowEmbedding)
            output = output + context(tokens, **kwargs)
        return output


class HashedNgramTables(nn.Module):
    """Concatenate independently hashed tables over causal token n-grams."""

    class Config(Fig["HashedNgramTables"]):
        channels_out: int = -1
        """Concatenated width; inherited from the attention values."""

        num_embeddings: int = 8192
        """Buckets in each independent table."""

        hash_multipliers: tuple[tuple[int, ...], ...] = ((1,),)
        """Multipliers, oldest token first, for each hash."""

        table: Embedding.Config = field(default_factory=Embedding.Config)
        """Table template; width and initialization follow the full value width."""

        init_after: Callable[[Tensor], Tensor] | None = None
        """Optional transform after all table draws, preserving their RNG sequence."""

        @override
        def finalize(self) -> Self:
            # ``max`` only so an empty tuple still prints; the build rejects it.
            self.table.channels_out = self.channels_out // max(
                len(self.hash_multipliers),
                1,
            )
            self.table.channels_in = self.num_embeddings
            bound = cast(float, (3 / self.channels_out) ** 0.5)
            self.table.init_weight = partial(nn.init.uniform_, a=-bound, b=bound)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if not config.hash_multipliers or config.channels_out % len(
            config.hash_multipliers,
        ):
            raise ValueError("Hash count must divide the value width.")
        if len({len(row) for row in config.hash_multipliers}) != 1:
            raise ValueError("All hashes must have the same n-gram order.")
        super().__init__()
        self.hash_multipliers = config.hash_multipliers
        self.num_embeddings = config.num_embeddings
        self.tables = nn.ModuleList(
            [config.table.make() for _ in config.hash_multipliers],
        )
        self.init_after = config.init_after
        if self.init_after is not None:
            for table in self.tables:
                self.init_after(table.weight)
        self.gradient_sinks: list[Tensor] = []
        self.gradient_bitmaps: list[Tensor] = []

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        """Move auxiliary buffers with their tables while retaining FP32 sinks."""
        super()._apply(fn, recurse)
        # These non-checkpointed buffers are not Parameters. Applying the dtype
        # transform itself would quantize accumulated gradients, so follow only
        # the table's destination device. Meta materialization resets them later.
        for buffers in (self.gradient_sinks, self.gradient_bitmaps):
            for index, buffer in enumerate(buffers):
                device = self.tables[index].weight.device
                buffers[index] = (
                    torch.empty_like(buffer, device=device)
                    if buffer.is_meta
                    else buffer.to(device=device)
                )
        return self

    def prepare_gradient_sinks(self, *, dirty_bitmaps: bool = False) -> None:
        """Allocate FP32 table-gradient buffers after parameter materialization.

        Args:
          dirty_bitmaps: Allocate row flags for sparse updates and gradient clearing.

        """
        self.gradient_sinks = [
            torch.zeros_like(table.weight, dtype=torch.float32) for table in self.tables
        ]
        self.gradient_bitmaps = (
            [
                torch.zeros(
                    table.weight.shape[0],
                    dtype=torch.uint8,
                    device=table.weight.device,
                )
                for table in self.tables
            ]
            if dirty_bitmaps
            else []
        )

    def reset_parameters(self) -> None:
        """Initialize all tables, then apply the configured transform."""
        for table in self.tables:
            table.reset_parameters()
        if self.init_after is not None:
            for table in self.tables:
                self.init_after(table.weight)

    @override
    def forward(self, tokens: Tensor, **kwargs: object) -> Tensor:
        """Concatenate independently hashed table lookups.

        Args:
          tokens: Token IDs with sequence on the last axis.
          **kwargs: Unused model messages.

        Returns:
          embeddings: Concatenated table outputs with channels last.

        """
        del kwargs
        return torch.cat(
            [
                table(index)
                for table, index in zip(self.tables, self.indices(tokens), strict=True)
            ],
            dim=-1,
        )

    def indices(self, tokens: Tensor) -> list[Tensor]:
        """Compute causal XOR-hash indices for each embedding table.

        Args:
          tokens: Token IDs with sequence on the last axis.

        Returns:
          indices: One tensor of bucket IDs per table, shaped like ``tokens``.

        """
        order = len(self.hash_multipliers[0])
        shifted = [
            torch.cat((tokens[..., :lag], tokens[..., :-lag]), dim=-1)
            if lag
            else tokens
            for lag in reversed(range(order))
        ]
        indices: list[Tensor] = []
        for hash_multipliers in self.hash_multipliers:
            index = shifted[0] * hash_multipliers[0]
            for previous, prime in zip(shifted[1:], hash_multipliers[1:], strict=True):
                index = index ^ (previous * prime)
            indices.append(index % self.num_embeddings)
        return indices


class NgramSource(NamedTuple):
    """Describe one fused n-gram source and its precomputed indices."""

    gate_index: int
    table: HashedNgramTables
    indices: list[Tensor]


@torch.library.custom_op("priml_nanochat::ngram_mix", mutates_args=())
def ngram_mix(  # noqa: PLR0917 -- The operator schema fixes the positional arity.
    v: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
    bitmaps: list[Tensor],
) -> Tensor:
    """Add gated n-gram values and accumulate table gradients in FP32 buffers.

    Args:
      v: Contiguous values shaped ``[batch, tokens, heads, channels]``.
      gates: Per-head gate logits for one or two n-gram sources.
      weights: Two half-width embedding tables per source.
      indices: Flattenable int64 lookup indices for each table.
      sinks: Persistent FP32 gradient buffers matching the tables.
      bitmaps: Optional row flags written by backward for selective updates.

    Returns:
      values: Mixed values with the shape and dtype of ``v``.

    """
    del bitmaps  # Part of the schema; only the BACKWARD writes it.
    _check_mix(v, gates, weights, indices, sinks)
    if v.is_cuda:
        return mix_forward_cuda(v, gates, weights, indices)
    b, t, h, d = v.shape
    out = v.float()
    for source, gate in enumerate(gates):
        rows = torch.cat(
            [
                weights[2 * source + j][indices[2 * source + j].reshape(-1)]
                for j in (0, 1)
            ],
            dim=-1,
        ).reshape(b, t, h, d)
        out = out + 2 * torch.sigmoid(gate.float()).reshape(b, t, h, 1) * rows.float()
    return out.to(v.dtype)


def _check_mix(
    v: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
) -> None:
    if len(gates) < 1 or len(gates) > 2:
        raise ValueError(f"Need one or two gate tensors, got {len(gates)}.")
    if not len(weights) == len(indices) == len(sinks) == 2 * len(gates):
        raise ValueError("Each gate needs two tables, two indices and two sinks.")
    if v.ndim != 4:
        raise ValueError(
            f"Values must be [batch, tokens, heads, channels], got {v.ndim} dims.",
        )
    if not v.is_contiguous():
        raise ValueError("Values must be contiguous.")
    b, t, h, d = v.shape
    for w, s in zip(weights, sinks, strict=True):
        if w.shape[1] * 2 != h * d:
            raise ValueError(
                f"Table width {w.shape[1]} must be half of heads x channels {h * d}.",
            )
        if w.shape != s.shape:
            raise ValueError("Each gradient sink must match its table's shape.")
        if not w.is_contiguous():
            raise ValueError("Tables must be contiguous.")
        if not s.is_contiguous():
            raise ValueError("Gradient sinks must be contiguous.")
        if s.dtype != torch.float32:
            raise ValueError(f"Gradient sinks must be float32, got {s.dtype}.")
        if w.dtype != v.dtype:
            raise ValueError(f"Tables must have dtype {v.dtype}, got {w.dtype}.")
    for index in indices:
        if index.numel() != b * t:
            raise ValueError(f"Indices need {b * t} entries, got {index.numel()}.")
        if index.dtype != torch.int64:
            raise ValueError(f"Indices must be int64, got {index.dtype}.")
        if not index.is_contiguous():
            raise ValueError("Indices must be contiguous.")
    for gate in gates:
        if gate.shape[-1] != h:
            raise ValueError(f"Gates need {h} heads last, got {gate.shape[-1]}.")
        if gate.numel() != b * t * h:
            raise ValueError(f"Gates need {b * t * h} entries, got {gate.numel()}.")
        if not gate.is_contiguous():
            raise ValueError("Gates must be contiguous.")


@torch.library.custom_op(
    "priml_nanochat::ngram_backward",
    mutates_args=("sinks", "bitmaps"),
)
def _mix_backward(  # noqa: PLR0917 -- The operator schema fixes the positional arity.
    dv: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
    bitmaps: list[Tensor],
) -> "tuple[Tensor, Tensor]":
    dv = dv.contiguous()
    _check_mix(dv, gates, weights, indices, sinks)
    if dv.is_cuda:
        grads = mix_backward_cuda(
            dv,
            gates,
            weights,
            indices,
            sinks,
            bitmaps=bitmaps or None,
        )
    else:
        grads = _mix_backward_reference(dv, gates, weights, indices, sinks)
        for bitmap, index in zip(bitmaps, indices, strict=False):
            flat = index.reshape(-1)
            bitmap[flat[flat != -1]] = 1
    # Two tensors, never a list: the second is an empty placeholder for one source.
    return grads[0], grads[1] if len(grads) == 2 else gates[0].new_empty(0)


def _mix_backward_reference(
    dv: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
) -> list[Tensor]:
    b, t, h, d = dv.shape
    half = weights[0].shape[1]
    grads: list[Tensor] = []
    for source, gate in enumerate(gates):
        sig = torch.sigmoid(gate.float()).reshape(b, t, h)
        rows = (
            torch.cat(
                [
                    weights[2 * source + j][indices[2 * source + j].reshape(-1)]
                    for j in (0, 1)
                ],
                dim=-1,
            )
            .reshape(b, t, h, d)
            .float()
        )
        grads.append(
            ((dv.float() * rows).sum(-1) * (2 * sig * (1 - sig)))
            .to(gate.dtype)
            .reshape(gate.shape),
        )
        contribution = (dv.float() * (2 * sig).unsqueeze(-1)).reshape(-1, h * d)
        for j in (0, 1):
            index = indices[2 * source + j].reshape(-1)
            sinks[2 * source + j].index_add_(
                0,
                index,
                contribution[:, j * half : (j + 1) * half],
            )
    return grads


def _mix_setup(
    ctx: _FusedContext,
    inputs: tuple[
        Tensor,
        list[Tensor],
        list[Tensor],
        list[Tensor],
        list[Tensor],
        list[Tensor],
    ],
    output: object,
) -> None:
    del output
    _, gates, weights, indices, sinks, bitmaps = inputs
    ctx.sources = len(gates)
    ctx.marked = len(bitmaps)
    ctx.save_for_backward(*gates, *weights, *indices, *sinks, *bitmaps)


def _register_mix_autograd[FunctionT: Callable[..., object]](
    function: FunctionT,
) -> FunctionT:
    ngram_mix.register_autograd(function, setup_context=_mix_setup)
    return function


def clear_marked_sinks(sinks: list[Tensor], bitmaps: list[Tensor]) -> None:
    """Clear marked gradient rows and their flags after the optimizer consumes them.

    Args:
      sinks: Persistent table-gradient buffers.
      bitmaps: One row-flag tensor per buffer.

    """
    if not sinks:
        return
    if sinks[0].is_cuda:
        clear_marked_sinks_cuda(sinks, bitmaps)
        return
    for sink, bitmap in zip(sinks, bitmaps, strict=True):
        marked = bitmap != 0
        sink[marked] = 0
        bitmap.zero_()


@ngram_mix.register_fake
def _mix_fake(  # noqa: PLR0917 -- The operator schema fixes the positional arity.
    v: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
    bitmaps: list[Tensor],
) -> Tensor:
    del gates, weights, indices, sinks, bitmaps
    return torch.empty_like(v)


@_mix_backward.register_fake
def _mix_backward_fake(  # noqa: PLR0917 -- The operator schema fixes the positional arity.
    dv: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
    bitmaps: list[Tensor],
) -> "tuple[Tensor, Tensor]":
    del dv, weights, indices, sinks, bitmaps
    return torch.empty_like(gates[0]), torch.empty_like(gates[1]) if len(
        gates,
    ) == 2 else gates[0].new_empty(0)


@_register_mix_autograd
def _mix_autograd(
    ctx: _FusedContext,
    gradient: Tensor,
) -> "tuple[Tensor, list[Tensor], list[None], list[None], list[None], list[None]]":
    saved = list(ctx.saved_tensors)
    n = ctx.sources
    grads = _mix_backward(
        gradient,
        saved[:n],
        saved[n : 3 * n],
        saved[3 * n : 5 * n],
        saved[5 * n : 7 * n],
        saved[7 * n : 7 * n + ctx.marked],
    )
    # None suppresses BF16 embedding-gradient materialization; RMSProp reads sinks.
    return (
        gradient,
        list(grads[:n]),
        [None] * (2 * n),
        [None] * (2 * n),
        [None] * (2 * n),
        [None] * ctx.marked,
    )
