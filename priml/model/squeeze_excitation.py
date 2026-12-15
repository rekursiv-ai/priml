"""Squeeze-excitation with independently injected projections and tensor layouts."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from typing import Self, override

from configgle import Fig, Makeable
from torch import Tensor, nn

import torch

from priml.math.custom_types import TensorFn
from priml.model.conv import Conv2d
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    PreservesGrid,
    TensorModule,
    infer_same_width,
    propagate_attr,
    validate_same_width,
)
from priml.model.swiglu import relu, sigmoid


class SqueezeExcitation(nn.Module):
    """Gate channels through mean squeeze, two projections, and an injected gate."""

    class Config(PreservesGrid, Fig["SqueezeExcitation"], kw_only=False):
        channels_in: int = -1
        """Input channel count."""

        channels_out: int = -1
        """Channel count preserved by gating."""

        _: KW_ONLY

        channels_hidden: int = -1
        """Explicit bottleneck width; the enclosing recipe owns its reduction rule."""

        fc1: Makeable[TensorModule] = field(
            default_factory=lambda: Conv2d.Config(kernel_size=1, padding=0),
        )
        """Bottleneck projection, including its weight layout and initialization."""

        fc2: Makeable[TensorModule] = field(
            default_factory=lambda: Conv2d.Config(kernel_size=1, padding=0),
        )
        """Projection back to the input channel width."""

        squeeze: TensorFn = partial(torch.mean, dim=(2, 3), keepdim=True)
        """Mean each channel to one value, in the first projection's input layout."""

        expand: TensorFn | None = None
        """View projected gates in broadcast layout; None retains the squeeze layout."""

        act: TensorFn = relu
        """Activation between projections."""

        gate: TensorFn = sigmoid
        """Gate applied after the second projection."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            for child, incoming, outgoing in (
                (self.fc1, self.channels_in, self.channels_hidden),
                (self.fc2, self.channels_hidden, self.channels_out),
            ):
                propagate_attr(child, "channels_in", incoming, protocol=ChannelsIn)
                propagate_attr(child, "channels_out", outgoing, protocol=ChannelsOut)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        validate_same_width(config)
        if config.channels_hidden < 1:
            raise ValueError("channels_hidden must be positive.")
        super().__init__()
        self.fc1 = config.fc1.make()
        self.fc2 = config.fc2.make()
        self.squeeze = config.squeeze
        self.expand = config.expand
        self.act = config.act
        self.gate = config.gate

    def reset_parameters(self) -> None:
        """Reset the two projections in their registration order."""
        self.fc1.reset_parameters()
        self.fc2.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        gates = self.gate(self.fc2(self.act(self.fc1(self.squeeze(x)))))
        return x * (self.expand(gates) if self.expand is not None else gates)
