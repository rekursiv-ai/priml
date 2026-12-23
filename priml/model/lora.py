"""Low-rank adaptation (LoRA): a projection plus a trainable low-rank update.

:class:`LoraLinear` fills any linear-projection slot. Its weight may stack
several matrices along the output, as a fused QKV or gate/up projection does;
each stacked matrix then gets its own adapter, as PEFT adapts each of the
separate Hugging Face matrices they stand for. Segment ``i`` computes PEFT's
``Linear.forward`` in PEFT's order::

    out_i = linear(x, W_i) + lora_B_i(lora_A_i(dropout(x))) * alpha / rank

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
from typing import Self, override

import math

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.custom_types import DepthIndex, ShardStyle
from priml.model.init import InitFn, call_init, kaiming_uniform


class LoraAdapter(nn.Module):
    """One low-rank update ``lora_B(lora_A(dropout(x)))``, unscaled."""

    def __init__(
        self,
        *,
        channels_in: int,
        channels_out: int,
        rank: int,
        dropout: float,
    ) -> None:
        """Allocate the factors; ``reset_parameters`` draws them."""
        super().__init__()
        self.lora_A = nn.Parameter(torch.empty(rank, channels_in))
        self.lora_B = nn.Parameter(torch.empty(channels_out, rank))
        self.dropout = dropout

    def reset_parameters(self) -> None:
        """Draw the factors as PEFT does: A Kaiming-uniform, B zero."""
        call_init(kaiming_uniform, self.lora_A)
        nn.init.zeros_(self.lora_B)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the update of ``x``, in the factors' dtype."""
        x = x.to(self.lora_A.dtype)
        # PEFT builds no dropout at zero, so a zero rate draws nothing either.
        if self.dropout:
            x = functional.dropout(x, self.dropout, training=self.training)
        return functional.linear(functional.linear(x, self.lora_A), self.lora_B)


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
        """Inner width ``r`` of every adapter."""

        alpha: float = 8.0
        """Update scale numerator: each update is multiplied by ``alpha / rank``."""

        dropout: float = 0.0
        """Dropout on each adapter's input; the projection's input is not dropped."""

        depth_index: DepthIndex = ()
        """Block depth index for the weight's depth-scaled init."""

        dtype: torch.dtype | None = None
        """Weight dtype; the adapters keep the default, as PEFT keeps them float32."""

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
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Build the weight and one adapter per segment, then draw them.

        Raises:
          ValueError: ``rank`` is not positive, ``dropout`` is outside
            ``[0, 1)``, ``segments`` does not sum to ``channels_out``, or
            ``num_ensemble`` does not divide it.

        """
        if config.rank < 1:
            raise ValueError(f"rank must be positive; got {config.rank}.")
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
        self.scaling = config.alpha / config.rank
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
            )
            for width in config.segments
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Draw the weight, each part of an ensemble alone, then each adapter.

        A zero B makes a fresh adapter leave the projection unchanged.
        """
        weight = self.weight.data
        for matrix in weight if weight.ndim == 3 else [weight]:
            call_init(self._init_weight, matrix, depth_index=self.depth_index)
        for adapter in self.adapters:
            adapter.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Project ``x`` through every segment, each plus its scaled update.

        Args:
          x: Input ``[..., channels_in]``.
          **kwargs: The rest of the bus, unread.

        Returns:
          out: ``[..., channels_out]``, the segments joined in order, or
            ``[..., num_ensemble, channels_out // num_ensemble]``.

        """
        del kwargs
        outputs: list[Tensor] = []
        for weight, adapter in zip(
            self.weight.flatten(0, -2).split(self.segments),
            self.adapters,
            strict=True,
        ):
            result = functional.linear(x, weight)
            outputs.append((result + adapter(x) * self.scaling).to(result.dtype))
        return torch.cat(outputs, dim=-1).unflatten(-1, self.weight.shape[:-1])

    def merged_weight(self) -> Tensor:
        """Return the weight with every adapter folded in, as PEFT's merge computes it.

        The weight itself is left as it is.

        Returns:
          merged: ``weight + (lora_B @ lora_A) * alpha / rank`` per segment, summed
            in the wider dtype and rounded once to the weight's, as PEFT's
            in-place ``weight += delta`` rounds.

        """
        delta = torch.cat(
            [adapter.lora_B @ adapter.lora_A for adapter in self.adapters],
        ).mul(self.scaling)
        return (self.weight + delta.view_as(self.weight)).to(self.weight.dtype)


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
        if isinstance(adapter, LoraAdapter)
        for factor in adapter.parameters()
    ]
    module.to(dtype=dtype)
    for factor, value in kept:
        factor.data = value
    return module
