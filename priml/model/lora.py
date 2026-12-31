"""Low-rank adaptation (LoRA): a projection plus a trainable low-rank update.

:class:`LoraLinear` fills any linear-projection slot. Its weight may stack
several matrices along the output, as a fused QKV or gate/up projection does;
each stacked matrix then gets its own adapter, as PEFT adapts each of the
separate Hugging Face matrices they stand for. Segment ``i`` computes PEFT's
``Linear.forward`` in PEFT's order::

    out_i = linear(x, W_i) + lora_B_i(lora_A_i(dropout(x))) * alpha / rank

A projection may also carry updates that are never trained, such as a published
few-step adapter beside the one a run trains. Each is a :class:`FrozenLora`, added
before the trained update, and the sum is rounded once.

Freezing the weight is the training recipe's choice, not the layer's: an
optimizer that claims only the ``lora_`` factors leaves the rest untrained.

References:
  https://arxiv.org/abs/2106.09685
    Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. 2021.
  https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/layer.py
    ``Linear.forward``, ``get_delta_weight`` and ``reset_lora_parameters``.

"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from typing import TYPE_CHECKING, Self, override

import math
import re

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.custom_types import DepthIndex, ShardStyle
from priml.model.init import InitFn, call_init, kaiming_uniform
from priml.model.linear import EnsembleLinear, Linear


if TYPE_CHECKING:
    from collections.abc import Sequence


class LoraAdapter(nn.Module):
    """One low-rank update ``lora_B(lora_A(dropout(x)))``, unscaled."""

    def __init__(
        self,
        *,
        channels_in: int,
        channels_out: int,
        rank: int,
        dropout: float,
        dtype_autocast: torch.dtype | None = None,
    ) -> None:
        """Allocate the factors; ``reset_parameters`` draws them."""
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, channels_in))
        self.lora_B = nn.Parameter(torch.empty(channels_out, rank))
        self.dropout = dropout
        self.dtype_autocast = dtype_autocast

    def reset_parameters(self) -> None:
        """Draw the factors as PEFT does: A Kaiming-uniform, B zero."""
        call_init(kaiming_uniform, self.lora_A)
        nn.init.zeros_(self.lora_B)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the update of ``x``, in ``dtype_autocast`` or the factors' dtype."""
        dtype = self.dtype_autocast or self.lora_A.dtype
        x = x.to(dtype)
        # PEFT builds no dropout at zero, so a zero rate draws nothing either.
        if self.dropout:
            x = functional.dropout(x, self.dropout, training=self.training)
        low = functional.linear(x, self.lora_A.to(dtype))
        return functional.linear(low, self.lora_B.to(dtype))


class FrozenFactors(nn.Module):
    """The two factors of one segment's finished update; zero until loaded.

    They are not named ``lora_``, so a recipe that trains those by name leaves them alone.
    """

    def __init__(
        self,
        *,
        channels_in: int,
        channels_out: int,
        rank: int,
        dtype_autocast: torch.dtype | None = None,
    ) -> None:
        """Allocate the factors; ``reset_parameters`` zeroes them."""
        super().__init__()
        self.dtype_autocast = dtype_autocast
        self.frozen_A = nn.Parameter(
            torch.empty(rank, channels_in),
            requires_grad=False,
        )
        self.frozen_B = nn.Parameter(
            torch.empty(channels_out, rank),
            requires_grad=False,
        )

    def reset_parameters(self) -> None:
        """Zero both factors."""
        nn.init.zeros_(self.frozen_A)
        nn.init.zeros_(self.frozen_B)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the unscaled update of ``x``, in ``dtype_autocast`` or the factors'."""
        dtype = self.dtype_autocast or self.frozen_A.dtype
        low = functional.linear(x.to(dtype), self.frozen_A.to(dtype))
        return functional.linear(low, self.frozen_B.to(dtype))


class FrozenLora(nn.Module):
    """A finished low-rank update of every stacked segment, which nothing trains."""

    class Config(Fig["FrozenLora"]):
        rank: int = 8
        """Inner width ``r`` of every segment's factors."""

        alpha: float = 8.0
        """Update scale numerator: each update is multiplied by ``alpha / rank``."""

        dtype_autocast: torch.dtype | None = None
        """Dtype the update is computed in; None is the factors' own."""

        channels_in: int = -1
        """Number of input features; the projection sets it."""

        segments: list[int] = field(default_factory=list[int])
        """Widths of the matrices stacked along the output; the projection sets them."""

    def __init__(self, config: Config) -> None:
        """Allocate the factors at zero.

        Raises:
          ValueError: ``rank`` is not positive.

        """
        if config.rank < 1:
            raise ValueError(f"rank must be positive; got {config.rank}.")
        super().__init__()
        self.scaling = config.alpha / config.rank
        self.factors = nn.ModuleList(
            FrozenFactors(
                channels_in=config.channels_in,
                channels_out=width,
                rank=config.rank,
                dtype_autocast=config.dtype_autocast,
            )
            for width in config.segments
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Zero every factor, so the update adds nothing until a checkpoint fills it."""
        for factors in self.factors:
            factors.reset_parameters()

    @override
    def forward(self, x: Tensor) -> list[Tensor]:
        """Return each segment's scaled update of ``x``, as :class:`FrozenFactors` does."""
        return [factors(x) * self.scaling for factors in self.factors]

    def delta(self) -> Tensor:
        """Return the scaled update of the whole weight, ``[channels_out, channels_in]``."""
        return torch.cat(
            [factors.frozen_B @ factors.frozen_A for factors in self.factors],
        ).mul(self.scaling)


class LoraLinear(nn.Module):
    """A linear projection plus one LoRA adapter per stacked output segment."""

    class Config(Fig["LoraLinear"], kw_only=False):
        channels_in: int = -1
        """Number of input features (-1 to infer from channels_out)."""

        channels_out: int = -1
        """Number of output features (-1 to infer from channels_in)."""

        _: KW_ONLY

        segments: list[int] = field(default_factory=list[int])
        """Widths of the matrices stacked along the output, each adapted on its
        own; empty adapts the whole output as one."""

        num_ensemble: int = -1
        """Equal parts of the output the weight stacks on a leading axis, as
        ``EnsembleLinear``'s does, so that the two can hold one weight. The output
        gains the same axis. -1 keeps the weight a matrix."""

        rank: int = 8
        """Inner width ``r`` of every adapter; 0 trains none, leaving ``frozen``."""

        alpha: float = 8.0
        """Update scale numerator: each update is multiplied by ``alpha / rank``."""

        dropout: float = 0.0
        """Dropout on each adapter's input; the projection's input is not dropped."""

        frozen: list[FrozenLora.Config] = field(default_factory=list[FrozenLora.Config])
        """Untrained updates, added in order before the trained one. ``share_state`` by
        ``lora_`` shares them with the weight, so its source must hold them too."""

        depth_index: DepthIndex = ()
        """Block depth index for the weight's depth-scaled init."""

        dtype: torch.dtype | None = None
        """Weight dtype; the adapters keep the default, as PEFT keeps them float32."""

        dtype_autocast: torch.dtype | None = None
        """Dtype the trained update is computed in; None is the factors' own, as PEFT
        does. The factors and their gradients stay float32 at any."""

        init_weight: InitFn = kaiming_uniform
        """Weight initialization; the adapters always start as PEFT's do."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            if not self.segments:
                self.segments = [self.channels_out]
            for update in self.frozen:
                update.channels_in = self.channels_in
                update.segments = list(self.segments)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Build the weight and one adapter per segment, then draw them.

        Raises:
          ValueError: ``rank`` is negative, ``dropout`` is outside
            ``[0, 1)``, ``segments`` does not sum to ``channels_out``, or
            ``num_ensemble`` does not divide it.

        """
        if config.rank < 0:
            raise ValueError(f"rank must not be negative; got {config.rank}.")
        if math.isnan(config.dropout) or config.dropout < 0 or config.dropout >= 1:
            raise ValueError(f"dropout must be in [0, 1); got {config.dropout}.")
        if sum(config.segments) != config.channels_out:
            raise ValueError(
                f"segments {config.segments} do not sum to channels_out="
                f"{config.channels_out}.",
            )
        shape = [config.channels_out]
        if config.num_ensemble != -1:
            if config.num_ensemble < 1 or config.channels_out % config.num_ensemble:
                raise ValueError(
                    f"num_ensemble={config.num_ensemble} does not divide "
                    f"channels_out={config.channels_out}.",
                )
            shape = [config.num_ensemble, config.channels_out // config.num_ensemble]
        super().__init__()
        self.in_features = config.channels_in
        self.out_features = config.channels_out
        self.segments = list(config.segments)
        self.scaling = config.alpha / config.rank if config.rank else 0.0
        self.depth_index = config.depth_index
        self.bias: Tensor | None = None
        self.shard: ShardStyle | None = None
        self._init_weight = config.init_weight
        self.weight = nn.Parameter(
            torch.empty(*shape, config.channels_in, dtype=config.dtype),
        )
        self.adapters = nn.ModuleList(
            LoraAdapter(
                channels_in=config.channels_in,
                channels_out=width,
                rank=config.rank,
                dropout=config.dropout,
                dtype_autocast=config.dtype_autocast,
            )
            for width in (config.segments if config.rank else ())
        )
        self.frozen = nn.ModuleList(update.make() for update in config.frozen)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the weight, each part of an ensemble alone, then each adapter.

        A zero B makes a fresh adapter leave the projection unchanged, as the zeroed
        frozen updates do.
        """
        weight = self.weight.data
        for matrix in weight if weight.ndim == 3 else [weight]:
            call_init(self._init_weight, matrix, depth_index=self.depth_index)
        for adapter in (*self.adapters, *self.frozen):
            adapter.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Project ``x`` through every segment, each plus its scaled updates.

        Args:
          x: Input ``[..., channels_in]``.
          **kwargs: The rest of the bus, unread.

        Returns:
          out: ``[..., channels_out]``, the segments joined in order, or
            ``[..., num_ensemble, channels_out // num_ensemble]``.

        """
        del kwargs
        frozen: list[list[Tensor]] = [update(x) for update in self.frozen]
        outputs: list[Tensor] = []
        for index, weight in enumerate(self.weight.flatten(0, -2).split(self.segments)):
            result = functional.linear(x, weight)
            # PEFT's order for several adapters: one running sum, rounded at its end.
            updated = result
            for updates in frozen:
                updated = updated + updates[index]
            if self.adapters:
                updated = updated + self.adapters[index](x) * self.scaling
            outputs.append(updated.to(result.dtype))
        return torch.cat(outputs, dim=-1).unflatten(-1, self.weight.shape[:-1])

    def merged_weight(
        self,
        *,
        adapters: Sequence[LoraAdapter] | None = None,
        dtype: torch.dtype | None = None,
    ) -> Tensor:
        """Return the weight with every adapter folded in, as PEFT's merge computes it.

        The weight itself is left as it is.

        Args:
          adapters: Trained updates to fold in for the layer's own, one a segment.
          dtype: Of the result, the weight's own if None. The weight lies on the grid of
            its dtype, so an update below half a step is lost in that one; to quantize
            the sum, take it in float32.

        Returns:
          merged: ``weight + (lora_B @ lora_A) * alpha / rank`` per segment and
            update, summed in the wider dtype and rounded once to ``dtype``, as PEFT's
            in-place ``weight += delta`` rounds.

        """
        deltas = [update.delta() for update in self.frozen]
        trained = self.adapters if adapters is None else adapters
        if len(trained):
            deltas.append(
                torch.cat([adapter.lora_B @ adapter.lora_A for adapter in trained]).mul(
                    self.scaling,
                ),
            )
        merged = self.weight
        for delta in deltas:
            merged = merged + delta.view_as(self.weight)
        return merged.to(dtype or self.weight.dtype)


class Lora:
    """Puts an adapter on each linear layer of a built model whose name matches.

    PEFT's design: the model is built and loaded without knowing of adapters, then each
    layer named by ``match`` is replaced by a :class:`LoraLinear` holding its weight, so
    the names a checkpoint loads by do not change. A layer whose weight holds several
    matrices (``Linear.output_sizes``) gets an adapter for each, as PEFT adapts the
    separate layers Hugging Face holds.
    """

    class Config(Fig["Lora"]):
        match: list[str] = field(default_factory=list[str])
        """Regular expressions; a layer whose whole dotted name fits one is adapted,
        such as ``blocks\\.\\d+\\.attn\\.proj_\\w+``."""

        rank: int = 8
        """Inner width ``r`` of every adapter."""

        alpha: float = 8.0
        """Update scale numerator: each update is multiplied by ``alpha / rank``."""

        dropout: float = 0.0
        """Dropout on each adapter's input."""

        dtype: torch.dtype | None = None
        """What an adapted layer's own weight is cast to; None keeps it. The adapters
        stay in the default dtype."""

        dtype_autocast: torch.dtype | None = None
        """Dtype each update is computed in; None is the factors' own."""

    def __init__(self, config: Config) -> None:
        """Hold the settings.

        Raises:
          ValueError: ``rank`` is not positive.

        """
        if config.rank < 1:
            raise ValueError(f"rank must be positive; got {config.rank}.")
        self.config = config

    def __call__(self, model: nn.Module) -> list[str]:
        """Adapt ``model``'s matching layers in place.

        Args:
          model: Any module; its layers' weights are kept, not redrawn.

        Returns:
          names: The adapted layers, in the model's order.

        Raises:
          ValueError: An expression matches no linear layer, or a matching layer has a
            bias, which :class:`LoraLinear` does not.

        """
        linears = {
            name: module
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear | EnsembleLinear)
        }
        matched = {
            pattern: [name for name in linears if re.fullmatch(pattern, name)]
            for pattern in self.config.match
        }
        idle = [pattern for pattern, names in matched.items() if not names]
        if idle:
            raise ValueError(f"LoRA expressions that match no linear layer: {idle}.")
        chosen = {name for names in matched.values() for name in names}
        adapted = [name for name in linears if name in chosen]
        for name in adapted:
            path, _, leaf = name.rpartition(".")
            owner = model.get_submodule(path)
            # Popped, so its float32 weight is freed before the next is cast: Muse
            # Glimmer 30B's together, beside their bfloat16 copies, overfill an H200.
            linear = linears.pop(name)
            if linear.bias is not None:
                raise ValueError(f"{name} has a bias, which LoraLinear lacks.")
            owner.register_module(leaf, self._adapted(linear))
            del linear
        return adapted

    def _adapted(self, linear: nn.Linear | EnsembleLinear) -> LoraLinear:
        """Return a :class:`LoraLinear` holding ``linear``'s weight."""
        weight = linear.weight
        config = LoraLinear.Config(weight.shape[-1], math.prod(weight.shape[:-1]))
        if isinstance(linear, Linear | EnsembleLinear):
            config.segments = linear.output_sizes
        config.rank = self.config.rank
        config.alpha = self.config.alpha
        config.dropout = self.config.dropout
        config.dtype_autocast = self.config.dtype_autocast
        # On meta the layer's own weight is neither allocated nor drawn.
        with torch.device("meta"):
            adapted = config.make()
        # It keeps its shape too: an ensemble's leading axis, which the output takes.
        adapted.weight = nn.Parameter(
            weight.data.to(self.config.dtype or weight.dtype),
            requires_grad=weight.requires_grad,
        )
        adapted.adapters.to_empty(device=weight.device)
        for adapter in adapted.adapters:
            adapter.reset_parameters()
        return adapted


def cast_base[ModuleT: nn.Module](
    module: ModuleT,
    dtype: torch.dtype | None,
) -> ModuleT:
    """Cast a module but for its adapters, whose small updates need their precision.

    Args:
      module: Cast in place.
      dtype: Floating dtype of every other parameter and buffer; None changes nothing.

    Returns:
      module: The same module.

    """
    kept = [
        (factor, factor.data)
        for adapter in module.modules()
        if isinstance(adapter, (LoraAdapter, FrozenFactors))
        for factor in adapter.parameters()
    ]
    module.to(dtype=dtype)
    for factor, value in kept:
        factor.data = value
    return module
