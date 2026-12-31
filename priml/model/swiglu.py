"""Feed-forward network with SwiGLU gating."""

from __future__ import annotations

from dataclasses import KW_ONLY
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Self, override

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.distributed.tensor import Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    RowwiseParallel,
    parallelize_module,
)
from torch.nn import functional

import torch

from priml.math.basic import ceil_multiple
from priml.math.custom_types import TensorFn
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    Compiler,
    DenseLinearProjection,
    DepthIndex,
    HasResetParameters,
    ShardStyle,
    TensorModule,
)
from priml.model.init import InitFn, unit_fan_in_uniform
from priml.model.linear import Linear


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch.distributed.device_mesh import DeviceMesh


def gelu(x: Tensor) -> Tensor:
    """Apply exact GELU.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``x * (1 + erf(x / sqrt(2))) / 2``, elementwise.

    """
    return functional.gelu(x)


def gelu_tanh(x: Tensor) -> Tensor:
    """Apply the tanh approximation of GELU.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))``.

    References:
      https://arxiv.org/abs/1606.08415
        Hendrycks & Gimpel 2016, "Gaussian Error Linear Units (GELUs)."

    """
    return functional.gelu(x, approximate="tanh")


def elu(x: Tensor) -> Tensor:
    """Apply ``x`` for positive input and ``exp(x) - 1`` otherwise.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``elu(x)``, elementwise.

    """
    return functional.elu(x)


def relu(x: Tensor) -> Tensor:
    """Apply ``max(0, x)``.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``max(0, x)``, elementwise.

    """
    return nn.functional.relu(x)


def sigmoid(x: Tensor) -> Tensor:
    """Apply ``1 / (1 + exp(-x))``.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``sigmoid(x)``, elementwise.

    """
    return nn.functional.sigmoid(x)


def tanh(x: Tensor) -> Tensor:
    """Apply ``tanh(x)``.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``tanh(x)``, elementwise.

    """
    return torch.tanh(x)


def softplus(x: Tensor) -> Tensor:
    """Apply ``log(1 + exp(x))``, linear above torch's threshold of twenty.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``log1p(exp(x))`` where ``x <= 20``, else ``x``, elementwise.

    """
    return functional.softplus(x)


def silu(x: Tensor) -> Tensor:
    """Apply ``x * sigmoid(x)``; its gate-norm factor is the sigmoid.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``x * sigmoid(x)``, elementwise.

    """
    return nn.functional.silu(x)


def relu_squared(x: Tensor) -> Tensor:
    """Apply ``relu(x) ** 2``, with continuous derivative ``2 * relu(x)``.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``max(0, x) ** 2``, elementwise.

    References:
      https://arxiv.org/abs/2109.08668
        So et al. 2021, "Primer: Searching for Efficient Transformer for
        Language Modeling."

    """
    return nn.functional.relu(x).square()


def shifted_relu_squared(x: Tensor, *, threshold: float) -> Tensor:
    """Apply ``relu(x - threshold) ** 2``; bind ``threshold`` with ``functools.partial``.

    :func:`relu_squared` after one subtract, whose gradient passes through.

    Args:
      x: Pre-activation values, any shape.
      threshold: Shift subtracted before the squared ReLU.

    Returns:
      activated: ``max(0, x - threshold) ** 2``, elementwise.

    """
    return nn.functional.relu(x - threshold).square()


FACTORS: Final[Mapping[TensorFn, TensorFn]] = MappingProxyType(
    {silu: sigmoid, relu_squared: relu},
)
"""The ``f`` of each activation ``act(x) = f(x) * x`` a gate norm can split.

:class:`SwiGLU` with a ``norm`` computes ``f(g) * norm(g * x)``, so only an
activation listed here can be normalized that way; ``FACTORS[act]`` raises
``KeyError`` for any other, naming it.
"""


class SwiGLU(nn.Module):
    """Feed-forward network with optional SwiGLU gating.

    Uses a fused up_proj for gate+input (Muon-friendly: one matrix to
    orthogonalize). When gate=True, up_proj output is 2*channels_hidden
    and gets chunked into (gate, x).

    SwiGLU: out = down_proj(silu(gate) * x)  where gate, x = up_proj(input).chunk(2)
    Without gate: out = down_proj(silu(up_proj(input)))
    """

    class Config(Fig["SwiGLU"], kw_only=False):
        channels_in: int = -1
        """Number of input channels (-1 to infer from channels_out)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        channels_hidden: int = -1
        """Hidden dimension (-1 to compute from channels_in * expansion)."""

        expansion: float = -1
        """Hidden-to-input ratio; -1 infers 8/3 when gated, otherwise 4."""

        round_to: int = 256
        """Round inferred channels_hidden up to nearest multiple of this."""

        gate: bool = True
        """Use SwiGLU gating (fused gate+input via 2x-wide up_proj)."""

        bias: bool = False
        """Include bias in linear projections."""

        split_gate_projection: bool = False
        """Run gate/up projections as separate matmuls.

        Keep this disabled for normal use: the fused projection is the
        loop-native path. The split path exists for HuggingFace parity tests,
        where matching HF's operation order avoids small floating-point drift.
        """

        norm: Makeable[TensorModule] | None = None
        """Optional norm inside the factored activation, for Muon compatibility.

        For act(x) = f(x) * x, normalize as f(g) * norm(g * x) when gated,
        or f(x) * norm(x) when ungated. ``act`` must have its ``f`` in
        :data:`FACTORS`; :func:`silu` and :func:`relu_squared` do.

        References:
          https://arxiv.org/abs/2601.19085
            Dillon, Joshua V. Speed is Confidence. 2026.
        """

        act: TensorFn = silu
        """Nonlinearity; ``norm`` needs one listed in :data:`FACTORS`."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled initializers; empty means no scaling."""

        init_weight: InitFn = unit_fan_in_uniform
        """Weight init for ``up_proj``."""

        init_weight_out: InitFn = nn.init.zeros_
        """Weight init for ``down_proj``; zero keeps the residual stream unchanged."""

        up_proj: Makeable[DenseLinearProjection] | None = None
        """Optional input projection; its config owns dimensions and initialization."""

        middle: Makeable[TensorModule] | None = None
        """Optional mixer applied to the activated hidden sequence."""

        down_proj: Makeable[DenseLinearProjection] | None = None
        """Optional output projection; its config owns dimensions and initialization."""

        shard: ShardStyle | None = None
        """Tensor-parallel shard style over the mesh tp dim; ``None`` replicates."""

        compiler: Compiler | None = None
        """Compiles the activation between the projections into one kernel; None
        runs its operations apart."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            if self.expansion == -1:
                # ``4.0``, not ``4``: the field is declared ``float``, and an
                # int literal survives as an int through pprint -- which is a
                # golden-config diff, not a numeric one.
                self.expansion = 8 / 3 if self.gate else 4.0
            if self.channels_hidden == -1:
                self.channels_hidden = ceil_multiple(
                    self.channels_in * self.expansion,
                    self.round_to,
                )
            # Pushed here, not in __init__: the norm is finalized with the tree,
            # so a width written afterwards never reaches pprint or a diff.
            if isinstance(self.norm, ChannelsIn) and self.norm.channels_in == -1:
                self.norm.channels_in = self.channels_hidden  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if isinstance(self.up_proj, ChannelsIn) and self.up_proj.channels_in == -1:
                self.up_proj.channels_in = self.channels_in  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if (
                isinstance(self.up_proj, ChannelsOut)
                and self.up_proj.channels_out == -1
            ):
                self.up_proj.channels_out = self.channels_hidden * (  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
                    2 if self.gate else 1
                )
            if (
                isinstance(self.down_proj, ChannelsIn)
                and self.down_proj.channels_in == -1
            ):
                self.down_proj.channels_in = self.channels_hidden  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if (
                isinstance(self.down_proj, ChannelsOut)
                and self.down_proj.channels_out == -1
            ):
                self.down_proj.channels_out = self.channels_out  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if isinstance(self.middle, ChannelsIn) and self.middle.channels_in == -1:
                self.middle.channels_in = self.channels_hidden  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if isinstance(self.middle, ChannelsOut) and self.middle.channels_out == -1:
                self.middle.channels_out = self.channels_hidden  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        c_h = config.channels_hidden
        self.gate = config.gate
        self.depth_index = config.depth_index
        self.channels_hidden = c_h
        self.split_gate_projection = config.split_gate_projection
        self.shard = config.shard
        self._activate: Callable[[SwiGLU, Tensor | None, Tensor], Tensor] = (
            _activate if config.compiler is None else config.compiler(_activate)
        )

        self.up_proj: DenseLinearProjection = (
            config.up_proj
            if config.up_proj is not None
            else Linear.Config(
                channels_in=config.channels_in,
                channels_out=(c_h * 2) if config.gate else c_h,
                bias=config.bias,
                depth_index=config.depth_index,
                init_weight=config.init_weight,
            )
        ).make()
        if config.gate and isinstance(self.up_proj, Linear):
            self.up_proj.output_sizes = [c_h, c_h]
        self.middle: TensorModule | None = (
            config.middle.make() if config.middle is not None else None
        )
        self.down_proj: DenseLinearProjection = (
            config.down_proj
            if config.down_proj is not None
            else Linear.Config(
                channels_in=c_h,
                channels_out=config.channels_out,
                bias=config.bias,
                depth_index=config.depth_index,
                init_weight=config.init_weight_out,
            )
        ).make()
        self.act: TensorFn = config.act
        self.norm: TensorModule | None
        if config.norm is None:
            self.norm = None
        else:
            self.act = FACTORS[config.act]
            self.norm = config.norm.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.up_proj.reset_parameters()
        if self.middle is not None:
            self.middle.reset_parameters()
        self.down_proj.reset_parameters()
        if isinstance(self.norm, HasResetParameters):
            self.norm.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        gate: Tensor | None = None
        if not self.gate:
            x = self.up_proj(x)
        elif self.split_gate_projection:
            gate, x = self._split_gate_projection(x)
        else:
            gate, x = self.up_proj(x).chunk(2, dim=-1)
        x = self._activate(self, gate, x)
        if self.middle is not None:
            x = self.middle(x)
        return self.down_proj(x)

    def tensor_parallel_style(self) -> ParallelStyle:
        """Return the split-aligned ParallelStyle for tensor parallelism.

        The fused ``up_proj`` is column-sharded but its output is kept as a
        DTensor (``use_local_output=False``), so the ``chunk(2)`` in
        ``forward`` splits the *logical* tensor and gate/up halves stay
        aligned across ranks. ``down_proj`` is row-sharded.

        Returns:
          style: ParallelStyle for tensor parallelism across ranks.

        """
        if self.split_gate_projection:
            raise NotImplementedError(
                "SwiGLU tensor parallelism does not support "
                "split_gate_projection (it reads up_proj.weight directly).",
            )
        if self.norm is not None:
            raise NotImplementedError(
                "SwiGLU tensor parallelism does not support a gate norm "
                "(it normalizes over the sharded hidden dim).",
            )
        if self.middle is not None:
            raise NotImplementedError(
                "SwiGLU tensor parallelism does not support an injected middle "
                "module (its sequence/channel layout is not sharded).",
            )
        return _SwiGLUParallel()

    def _split_gate_projection(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Project gate/up separately while reusing the fused parameter layout."""
        # Only a plain linear layer is its weight: an injected projection may compute
        # more, as LoRA's does, and reading the weight here would leave that out.
        if not isinstance(self.up_proj, nn.Linear):
            gate, up = self.up_proj(x).chunk(2, dim=-1)
            return gate, up
        c = self.channels_hidden
        w = self.up_proj.weight.to(x.dtype)
        bias = self.up_proj.bias
        b = bias.to(x.dtype) if bias is not None else None
        # The bias goes into the product: added after it, it would round twice.
        return (
            functional.linear(x, w[:c], None if b is None else b[:c]),
            functional.linear(x, w[c:], None if b is None else b[c:]),
        )


def _activate(ffn: SwiGLU, gate: Tensor | None, x: Tensor) -> Tensor:
    if gate is None:
        return ffn.act(x) if ffn.norm is None else ffn.act(x) * ffn.norm(x)
    if ffn.norm is None:
        return ffn.act(gate) * x
    # Factor silu(g) = sigmoid(g)*g and relu_squared(g) = relu(g)*g so identity
    # normalization recovers the unnormalized branch.
    return ffn.act(gate) * ffn.norm(gate * x)


class SwiGLUReluSquared(SwiGLU):
    """Ungated feed-forward with a squared-ReLU nonlinearity.

    One matrix in and one out, where gated SwiGLU is three: the nonlinearity
    carries what the gate otherwise would. Cheaper per parameter, and the shape
    the speedrun recipes settled on.

    Only the gate and activation defaults differ from :class:`SwiGLU`:
    no gate and ``relu**2``. Both use rounded hidden widths and a zero-initialized
    output projection, so a fresh block leaves its residual stream unchanged.

    References:
        https://arxiv.org/abs/2109.08668
          So et al. Primer: Searching for Efficient Transformer for Language
          Modeling.

    """

    class Config(Makes["SwiGLUReluSquared"], SwiGLU.Config, kw_only=False):
        """:class:`SwiGLU.Config` re-defaulted; every field keeps its meaning."""

        _: KW_ONLY

        gate: bool = False
        """Ungated: one matrix in, one out."""

        act: TensorFn = relu_squared
        """Carries the whole nonlinearity, in place of the gate."""


class _SwiGLUParallel(ParallelStyle):
    """Split-aligned tensor-parallel style for the fused SwiGLU block.

    Column-shards ``up_proj`` while keeping its output a DTensor sharded on
    the last dim, so the fused-gate ``chunk(2)`` in ``SwiGLU.forward`` stays
    aligned with the shard boundary (a local chunk would mis-pair gate/up).
    Row-shards ``down_proj`` and all-reduces its output to replicated activations.
    """

    @override
    def _apply(self, module: nn.Module, device_mesh: DeviceMesh) -> nn.Module:
        return parallelize_module(
            module,
            device_mesh,
            {
                "up_proj": ColwiseParallel(
                    output_layouts=Shard(-1),
                    use_local_output=False,
                ),
                "down_proj": RowwiseParallel(input_layouts=Shard(-1)),
            },
        )
