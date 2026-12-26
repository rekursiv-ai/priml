"""Residual convolution blocks, and the post-activation ResNet built of them."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from typing import TYPE_CHECKING, Self, override

import re

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

from priml.math.custom_types import TensorFn
from priml.model.conv import Conv2d
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    HasResetParameters,
    TensorModule,
    propagate_attr,
)
from priml.model.init import InitFn, call_init
from priml.model.linear import Linear
from priml.model.norm import BatchNorm2d, GroupNorm2d
from priml.model.state_dict import remap_state_dict, validate_state_dict
from priml.model.swiglu import silu


if TYPE_CHECKING:
    from collections.abc import Mapping


def relu_inplace(x: Tensor) -> Tensor:
    """Rectify in place."""
    return functional.relu(x, inplace=True)


class ResNetBlock(nn.Module):
    """Two convolutional residual branches with postaddition activation."""

    class Config(Fig["ResNetBlock"]):
        channels_in: int = -1
        """Width entering the block."""

        channels_out: int = -1
        """Width leaving the block."""

        _: KW_ONLY

        stride: int = 1
        """Spatial stride of the first convolution and of the shortcut projection."""

        conv1: Conv2d.Config = field(
            default_factory=lambda: Conv2d.Config(
                padding=1,
                init_weight=partial(
                    nn.init.kaiming_normal_,
                    mode="fan_out",
                    nonlinearity="relu",
                ),
            ),
        )
        """First three-by-three convolution."""

        norm1: BatchNorm2d.Config = field(
            default_factory=lambda: BatchNorm2d.Config(elementwise_affine=True),
        )
        """Normalization before the first activation."""

        conv2: Conv2d.Config = field(
            default_factory=lambda: Conv2d.Config(
                padding=1,
                init_weight=partial(
                    nn.init.kaiming_normal_,
                    mode="fan_out",
                    nonlinearity="relu",
                ),
            ),
        )
        """Second three-by-three convolution."""

        norm2: BatchNorm2d.Config = field(
            default_factory=lambda: BatchNorm2d.Config(elementwise_affine=True),
        )
        """Normalization before the residual addition."""

        projection: Conv2d.Config = field(
            default_factory=lambda: Conv2d.Config(
                kernel_size=1,
                padding=0,
                init_weight=partial(
                    nn.init.kaiming_normal_,
                    mode="fan_out",
                    nonlinearity="relu",
                ),
            ),
        )
        """Shortcut projection used when width or stride changes."""

        norm_projection: BatchNorm2d.Config = field(
            default_factory=lambda: BatchNorm2d.Config(elementwise_affine=True),
        )
        """Normalization of the projected shortcut."""

        activation: TensorFn = relu_inplace
        """Inplace rectification before and after the residual addition."""

        init_scale_residual: InitFn | None = None
        """Initializer of the second normalization's scale, set last on every reset.

        Zeroing it makes each block start as the identity; None keeps the
        normalization's own initialization.
        """

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            self.conv1.channels_in = self.channels_in
            self.conv1.channels_out = self.conv2.channels_in = (
                self.conv2.channels_out
            ) = self.channels_out
            self.conv1.stride = self.stride
            self.norm1.channels_in = self.norm2.channels_in = (
                self.norm_projection.channels_in
            ) = self.channels_out
            self.projection.channels_in = self.channels_in
            self.projection.channels_out = self.channels_out
            self.projection.stride = self.stride
            return super().finalize()

        def projects(self) -> bool:
            """Whether the shortcut needs a projection to match the residual branch."""
            return self.stride != 1 or self.channels_in != self.channels_out

        def output_grid(self, input_grid: tuple[int, ...]) -> tuple[int, ...]:
            """Return the spatial extents after both residual convolutions."""
            return self.conv2.output_grid(self.conv1.output_grid(input_grid))

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.conv1 = config.conv1.make()
        self.norm1 = config.norm1.make()
        self.conv2 = config.conv2.make()
        self.norm2 = config.norm2.make()
        self.downsample = (
            nn.Sequential(config.projection.make(), config.norm_projection.make())
            if config.projects()
            else None
        )
        self.activation = config.activation
        self.init_scale_residual = config.init_scale_residual
        self._init_scale_residual()

    def reset_parameters(self) -> None:
        """Reset learned state and running statistics, then the residual scale."""
        for module in (self.conv1, self.norm1, self.conv2, self.norm2):
            module.reset_parameters()
        for child in self.downsample or ():
            child.reset_parameters()
        self._init_scale_residual()

    def _init_scale_residual(self) -> None:
        if self.init_scale_residual is not None and self.norm2.affine:
            call_init(self.init_scale_residual, self.norm2.weight)

    @override
    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        hidden = self.activation(self.norm1(self.conv1(x)))
        hidden = self.norm2(self.conv2(hidden))
        if self.downsample is not None:
            shortcut = self.downsample(shortcut)
        hidden += shortcut
        return self.activation(hidden)


class PreActResNetBlock(nn.Module):
    """Two layers of norm, activation and convolution, added to their input.

    The block of diffusion autoencoders, whose shortcut reads the raw input.

    References:
      https://arxiv.org/abs/1603.05027
        He et al. 2016, "Identity Mappings in Deep Residual Networks."

    """

    class Config(Fig["PreActResNetBlock"], kw_only=False):
        channels_in: int = -1
        """Width entering the block."""

        channels_out: int = -1
        """Width leaving the block."""

        _: KW_ONLY

        norm1: Makeable[TensorModule] = field(
            default_factory=partial(GroupNorm2d.Config, elementwise_affine=True),
        )
        """Normalization before the first convolution."""

        conv1: Makeable[TensorModule] = field(
            default_factory=partial(Conv2d.Config, bias=True),
        )
        """Changes the width."""

        norm2: Makeable[TensorModule] = field(
            default_factory=partial(GroupNorm2d.Config, elementwise_affine=True),
        )
        """Normalization before the second convolution."""

        conv2: Makeable[TensorModule] = field(
            default_factory=partial(Conv2d.Config, bias=True),
        )
        """Keeps the width."""

        projection: Makeable[TensorModule] = field(
            default_factory=partial(Conv2d.Config, kernel_size=1, bias=True),
        )
        """Shortcut projection; built only when the width changes."""

        activation: TensorFn = silu
        """Nonlinearity after each normalization."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            for child, before, after in (
                (self.norm1, self.channels_in, self.channels_in),
                (self.conv1, self.channels_in, self.channels_out),
                (self.norm2, self.channels_out, self.channels_out),
                (self.conv2, self.channels_out, self.channels_out),
                (self.projection, self.channels_in, self.channels_out),
            ):
                propagate_attr(child, "channels_in", before, protocol=ChannelsIn)
                propagate_attr(child, "channels_out", after, protocol=ChannelsOut)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm1 = config.norm1.make()
        self.conv1 = config.conv1.make()
        self.norm2 = config.norm2.make()
        self.conv2 = config.conv2.make()
        self.projection = (
            None
            if config.channels_in == config.channels_out
            else config.projection.make()
        )
        self.activation = config.activation

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (self.norm1, self.conv1, self.norm2, self.conv2, self.projection):
            if module is not None:
                module.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Map ``[N, channels_in, ...]`` to ``[N, channels_out, ...]``."""
        hidden = self.conv1(self.activation(self.norm1(x)))
        hidden = self.conv2(self.activation(self.norm2(hidden)))
        return (x if self.projection is None else self.projection(x)) + hidden


class ResNetStage(nn.Sequential):
    """Ordered residual blocks of one stage, the first of which may stride."""

    class Config(Fig["ResNetStage"]):
        channels_in: int = -1
        """Width entering the stage."""

        channels_out: int = -1
        """Width of every residual block's output."""

        _: KW_ONLY

        stride: int = 1
        """Stride of the first block when `block` is a template."""

        blocks_per_stage: int = 2
        """Number of residual blocks when `block` is a template."""

        block: ResNetBlock.Config | list[ResNetBlock.Config] = field(
            default_factory=ResNetBlock.Config,
        )
        """Residual block template or explicit ordered block configurations."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            if isinstance(self.block, list):
                blocks = self.block
            else:
                blocks = [self.block.copy_tree() for _ in range(self.blocks_per_stage)]
                for block in blocks:
                    block.stride = 1
                blocks[0].stride = self.stride
            for index, block in enumerate(blocks):
                block.channels_in = (
                    self.channels_in if index == 0 else self.channels_out
                )
                block.channels_out = self.channels_out
            self.block = blocks
            return super().finalize()

        def output_grid(self, input_grid: tuple[int, ...]) -> tuple[int, ...]:
            """Return the spatial extents after every residual block."""
            assert isinstance(self.block, list)
            grid = input_grid
            for block in self.block:
                grid = block.output_grid(grid)
            return grid

    def __init__(self, config: Config) -> None:
        assert isinstance(config.block, list)
        super().__init__(*(block.make() for block in config.block))

    def reset_parameters(self) -> None:
        """Reset every residual block."""
        for block in self:
            if isinstance(block, HasResetParameters):
                block.reset_parameters()


class ResNet(nn.Module):
    """Stem, four residual stages, global average pooling and a linear head."""

    class Config(Fig["ResNet"]):
        channels_in: int = -1
        """Image channels entering the stem."""

        channels_out: int = -1
        """Logits leaving the head."""

        _: KW_ONLY

        stem: Conv2d.Config = field(
            default_factory=lambda: Conv2d.Config(
                channels_out=64,
                kernel_size=7,
                stride=2,
                padding=3,
                init_weight=partial(
                    nn.init.kaiming_normal_,
                    mode="fan_out",
                    nonlinearity="relu",
                ),
            ),
        )
        """Seven-by-seven stem convolution."""

        norm: BatchNorm2d.Config = field(
            default_factory=lambda: BatchNorm2d.Config(elementwise_affine=True),
        )
        """Stem normalization before rectification and max pooling."""

        channels_hidden: tuple[int, ...] = (64, 128, 256, 512)
        """Output widths of the four residual stages."""

        blocks_per_stage: tuple[int, ...] = (3, 4, 6, 3)
        """Basic blocks of each stage when `stage` is a template."""

        stage: ResNetStage.Config | list[ResNetStage.Config] = field(
            default_factory=ResNetStage.Config,
        )
        """Stage template, or explicit stages that own their blocks and strides.

        A template's first copy keeps stride one; later copies halve the grid.
        """

        proj_out: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True),
        )
        """Linear logits after adaptive average pooling."""

        activation: TensorFn = relu_inplace
        """Inplace stem rectification."""

        @override
        def finalize(self) -> Self:
            self.stem.channels_in = self.channels_in
            self.norm.channels_in = self.stem.channels_out
            self.proj_out.channels_in = self.channels_hidden[-1]
            self.proj_out.channels_out = self.channels_out
            templated = not isinstance(self.stage, list)
            stages = (
                self.stage
                if isinstance(self.stage, list)
                else [self.stage.copy_tree() for _ in self.channels_hidden]
            )
            if len(stages) != len(self.channels_hidden):
                raise ValueError("ResNet width and stage counts must match.")
            width = self.stem.channels_out
            for index, (stage, channels) in enumerate(
                zip(stages, self.channels_hidden, strict=True),
            ):
                stage.channels_in, stage.channels_out = width, channels
                if templated:
                    stage.blocks_per_stage = self.blocks_per_stage[index]
                    stage.stride = 2 if index else 1
                width = channels
            self.stage = stages
            return super().finalize()

    def __init__(self, config: Config) -> None:
        assert isinstance(config.stage, list)
        super().__init__()
        self.conv1 = config.stem.make()
        self.bn1 = config.norm.make()
        self.activation = config.activation
        self.stages = nn.ModuleList([stage.make() for stage in config.stage])
        self.fc = config.proj_out.make()

    def reset_parameters(self) -> None:
        """Reset the complete model state in place."""
        self.conv1.reset_parameters()
        self.bn1.reset_parameters()
        for stage in self.stages:
            stage.reset_parameters()
        self.fc.reset_parameters()

    @override
    def forward(self, x: Tensor) -> Tensor:
        hidden = functional.max_pool2d(
            self.activation(self.bn1(self.conv1(x))),
            3,
            stride=2,
            padding=1,
        )
        for stage in self.stages:
            hidden = stage(hidden)
        return self.fc(functional.adaptive_avg_pool2d(hidden, 1).flatten(1))

    def load_torchvision_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Load a complete torchvision-layout checkpoint, or this module's own names.

        The renaming is bijective and every name, shape and dtype is validated
        before any tensor is loaded.

        Args:
            state: Complete parameters and running statistics.

        Raises:
            ValueError: Two names collide, or names, shapes or dtypes differ.

        """
        mapped = remap_state_dict(state, _native_name)
        validate_state_dict(mapped, expected=self.state_dict())
        self.load_state_dict(mapped)


def _native_name(name: str) -> str:
    target = re.sub(
        r"^layer([1-4])\.",
        lambda match: f"stages.{int(match[1]) - 1}.",
        name,
    )
    if target.startswith("stages."):
        target = target.replace(".bn1.", ".norm1.").replace(".bn2.", ".norm2.")
    return target
