"""Small forecast projections that learn corrections to the input mean."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from typing import Self, override

from configgle import Fig, Makeable
from torch import Tensor, nn

from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    TensorModule,
    propagate_attr,
)
from priml.model.linear import Linear


class LowRankProjection(nn.Module):
    """Add a small learned forecast to the input mean."""

    class Config(Fig["LowRankProjection"], kw_only=False):
        channels_in: int = -1
        """History length, supplied by DLinear."""

        channels_out: int = -1
        """Forecast length, supplied by DLinear."""

        _: KW_ONLY

        channels_hidden: int = 32
        """Width between the two projections."""

        proj_in: Makeable[TensorModule] = field(default_factory=Linear.Config)
        """Compress the input window."""

        proj_out: Makeable[TensorModule] = field(
            default_factory=lambda: Linear.Config(
                bias=True,
                init_weight=nn.init.zeros_,
            ),
        )
        """Start with no correction, then learn the forecast."""

        @override
        def finalize(self) -> Self:
            for child, inputs, outputs in (
                (self.proj_in, self.channels_in, self.channels_hidden),
                (self.proj_out, self.channels_hidden, self.channels_out),
            ):
                propagate_attr(child, "channels_in", inputs, protocol=ChannelsIn)
                propagate_attr(child, "channels_out", outputs, protocol=ChannelsOut)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        if min(config.channels_in, config.channels_out, config.channels_hidden) <= 0:
            raise ValueError("Projection widths must be positive.")
        self.proj_in = config.proj_in.make()
        self.proj_out = config.proj_out.make()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Predict the correction and restore the window's average."""
        return self.proj_out(self.proj_in(x)) + x.mean(dim=-1, keepdim=True)
