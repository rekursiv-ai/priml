"""CIFAR-style residual network with post-activation basic blocks.

The architecture family of the MLS-Bench vision tasks: a 3x3 stem, three
stages that double the width and halve the resolution, global average
pooling and a linear head. Depth is the number of blocks per stage, so
``(3, 3, 3)`` is ResNet-20 and ``(9, 9, 9)`` is ResNet-56.

Layers are registered in the order of the reference network. Registration
order fixes both the order the generator is consumed by initialization and
the order parameters are summed in, so reordering is not a refactor.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, field
from typing import Protocol, Self, cast, override, runtime_checkable

from configgle import Fig, Makeable
from configgle.walk import copy_tree
from torch import Tensor, nn
from torch.nn import functional

from priml.math.custom_types import TensorFn
from priml.model.custom_types import (
    ActivationFn,
    ChannelsIn,
    ChannelsOut,
    propagate_attr,
)
from priml.model.init import InitFn, call_init
from priml.model.swiglu import relu


class GlobalAvgPool(nn.Module):
    """Average every channel over its whole spatial grid: ``(B, C, H, W) -> (B, C)``."""

    class Config(Fig["GlobalAvgPool"]):
        """No parameters; a config so the pool is a slot a fork can fill."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return functional.adaptive_avg_pool2d(x, 1).flatten(1)


type NormFn = Callable[[int], nn.Module]
"""Builds a normalization layer for a channel count, such as ``nn.BatchNorm2d``."""


@runtime_checkable
class Positioned(Protocol):
    """A block template whose copies need fields that depend on the whole network."""

    def place(self, blocks: Sequence[Makeable[nn.Module]]) -> None:
        """Set fields on this template's sized copies, given in network order."""
        raise NotImplementedError


type ModelInitFn = Callable[[nn.Module], object]
"""Initializes a built network in place, from its whole structure."""


def keep_initialization(model: nn.Module) -> None:
    """Leave the network as the per-tensor initializers left it."""
    del model


def kaiming_normal_fan_out(w: Tensor) -> None:
    """Draw from a normal with variance ``2 / fan_out``, He's rule for ReLU convolutions.

    Args:
      w: Weight to overwrite in place.

    """
    nn.init.kaiming_normal_(w, mode="fan_out", nonlinearity="relu")


def kaiming_normal_fan_in(w: Tensor) -> None:
    """Draw from a normal with variance ``2 / fan_in``, He's rule for ReLU layers.

    Args:
      w: Weight to overwrite in place.

    """
    nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="relu")


class BasicBlock(nn.Module):
    """Two 3x3 convolutions and a skip connection, activated after the sum."""

    class Config(Fig["BasicBlock"]):
        """Width, stride and activation of one block."""

        channels_in: int = -1
        """Input channels (-1 to infer from channels_out)."""

        channels_out: int = -1
        """Output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        stride: int = 1
        """Stride of the first convolution and of the projection shortcut."""

        activation: ActivationFn = relu
        """Activation after the first normalization and after the sum."""

        norm: NormFn = nn.BatchNorm2d
        """Builds each normalization: after each convolution and in the projection."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            if self.channels_out == -1:
                self.channels_out = self.channels_in
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            config.channels_in,
            config.channels_out,
            3,
            stride=config.stride,
            padding=1,
            bias=False,
        )
        self.norm1 = config.norm(config.channels_out)
        self.conv2 = nn.Conv2d(
            config.channels_out,
            config.channels_out,
            3,
            padding=1,
            bias=False,
        )
        self.norm2 = config.norm(config.channels_out)
        # Before the shortcut, as upstream registers it: an activation with
        # parameters draws its initialization in this position.
        self.act = built_activation(config.activation)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(
                    config.channels_in,
                    config.channels_out,
                    1,
                    stride=config.stride,
                    bias=False,
                ),
                config.norm(config.channels_out),
            )
            if config.stride != 1 or config.channels_in != config.channels_out
            else nn.Identity()
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        h = self.act(cast(Tensor, self.norm1(self.conv1(x))))
        return self.act(cast(Tensor, self.norm2(self.conv2(h))) + self.shortcut(x))


class ResNet(nn.Module):
    """Residual network for small images, ending in a linear classifier."""

    class Config(Fig["ResNet"]):
        """Width, depth and initialization of the network."""

        channels_in: int = -1
        """Input image channels; the experiment sets it."""

        channels_out: int = -1
        """Output logits, one per class; the experiment sets it."""

        _: KW_ONLY

        channels_hidden: tuple[int, ...] = (16, 32, 64)
        """Width of each stage; the first also sizes the stem."""

        blocks_per_stage: tuple[int, ...] = (3, 3, 3)
        """Blocks in each stage, one entry per entry of ``channels_hidden``."""

        block: Makeable[nn.Module] = field(default_factory=BasicBlock.Config)
        """Block template, copied and sized per position.

        A template that is :class:`Positioned` then sees every sized copy in
        network order, to set what depends on a block's place in the network
        (stochastic depth's survival)."""

        activation: ActivationFn = relu
        """Activation of the stem and, pushed down, of every block."""

        norm: NormFn = nn.BatchNorm2d
        """Builds the stem's normalization and, pushed down, every block's."""

        pool: Makeable[nn.Module] = field(default_factory=GlobalAvgPool.Config)
        """Reduces the last stage's ``(B, C, H, W)`` to ``(B, C)`` for the head."""

        init_conv: InitFn = kaiming_normal_fan_out
        """Initializer for every convolution weight."""

        init_head: InitFn = kaiming_normal_fan_in
        """Initializer for the classifier weight."""

        init_bias: InitFn = nn.init.zeros_
        """Initializer for the classifier bias."""

        init: ModelInitFn = keep_initialization
        """Runs on the built network after the per-tensor initializers."""

        @override
        def finalize(self) -> Self:
            if len(self.blocks_per_stage) != len(self.channels_hidden):
                raise ValueError(
                    f"{len(self.blocks_per_stage)} stage depths for "
                    f"{len(self.channels_hidden)} stage widths.",
                )
            if min(self.blocks_per_stage, default=0) < 1:
                raise ValueError(
                    f"Every stage needs a block; got {self.blocks_per_stage}.",
                )
            return super().finalize()

        def head(self, channels_out: int) -> nn.Linear:
            """Build a linear classifier over the pooled features, ``channels_out`` wide."""
            return nn.Linear(self.channels_hidden[-1], channels_out)

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.stem = nn.Conv2d(
            config.channels_in,
            config.channels_hidden[0],
            3,
            padding=1,
            bias=False,
        )
        self.norm = config.norm(config.channels_hidden[0])
        self.act = built_activation(config.activation)
        self.stages = nn.Sequential(
            *(
                nn.Sequential(*(block.make() for block, _ in stage))
                for stage in sized_blocks(config)
            ),
        )
        # Registered between the stages and the head, as upstream's ``CustomPool``
        # is: a pool with parameters draws its initialization in this position.
        self.pool = config.pool.make()
        self.head = config.head(config.channels_out)
        # Construction above already drew torch's default initialization for every
        # layer. Those draws are overwritten here but stay in the stream: skipping
        # them, say by building on the meta device, moves every later draw and the
        # network no longer reproduces the reference from the same seed.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                call_init(config.init_conv, module.weight)
        call_init(config.init_head, self.head.weight)
        call_init(config.init_bias, cast(Tensor, self.head.bias))
        config.init(self)

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Classify a batch of images.

        Args:
          media: ``(B, channels_in, H, W)`` normalized images.

        Returns:
          logits: ``(B, channels_out)`` class scores.

        """
        return self.head(self.features(media))

    def features(self, media: Tensor) -> Tensor:
        """Return the pooled ``(B, channels_hidden[-1])`` features the head reads."""
        x = self.stages(self.act(cast(Tensor, self.norm(self.stem(media)))))
        return cast(Tensor, self.pool(x))


# An ``nn.Module`` activation satisfies ``TensorFn``; naming the callable type rather
# than the union keeps ``self.act(x)`` inferring ``Tensor``.
def built_activation(activation: ActivationFn) -> TensorFn:
    """Build an activation from a config, or pass a callable through."""
    if isinstance(activation, Makeable):
        # ``Makeable`` is runtime-checkable, so isinstance erases its type
        # parameter: ``make`` reads as returning ``object`` without the cast.
        return cast(TensorFn, activation.make())
    return activation


class Activation(nn.Module):
    """A plain activation function as a layer, so it can sit in ``nn.Sequential``."""

    def __init__(self, fn: TensorFn) -> None:
        super().__init__()
        self.fn = fn

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.fn(x)


def activation_layer(activation: ActivationFn) -> nn.Module:
    """Build one activation layer: a config's own module, or a function wrapped.

    Args:
      activation: The slot's value; a config is built afresh on every call, so
        an activation with parameters gets its own per position.

    Returns:
      layer: The activation as a module.

    """
    built = built_activation(activation)
    return built if isinstance(built, nn.Module) else Activation(built)


def init_layers(
    model: nn.Module,
    *,
    init_conv: InitFn,
    init_head: InitFn,
    init_bias: InitFn,
) -> None:
    """Re-initialize every convolution and linear layer in ``modules()`` order.

    Convolution biases keep torch's default draw; every linear layer's weight
    takes ``init_head`` and its bias ``init_bias``. One pass in registration
    order is the reference's ``initialize_weights``, so the draws interleave as
    its do.

    Args:
      model: A built network, changed in place.
      init_conv: Initializer for every convolution weight.
      init_head: Initializer for every linear weight.
      init_bias: Initializer for every linear bias.

    """
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            call_init(init_conv, module.weight)
        elif isinstance(module, nn.Linear):
            call_init(init_head, module.weight)
            if module.bias is not None:
                call_init(init_bias, module.bias)


# A shared template would be mutated once per block and every block would end up
# carrying the last stage's width, so each position gets its own copy.
def sized_blocks(config: ResNet.Config) -> list[list[tuple[Makeable[nn.Module], int]]]:
    """Size one copy of the block template per position and pair it with its stride.

    Args:
      config: The network.

    Returns:
      stages: Per stage, each position's block config and stride.

    """
    stages: list[list[tuple[Makeable[nn.Module], int]]] = []
    channels = config.channels_hidden[0]
    for index, (width, count) in enumerate(
        zip(config.channels_hidden, config.blocks_per_stage, strict=True),
    ):
        stage: list[tuple[Makeable[nn.Module], int]] = []
        for position in range(count):
            block = copy_tree(config.block)
            propagate_attr(block, "channels_in", channels, protocol=ChannelsIn)
            propagate_attr(block, "channels_out", width, protocol=ChannelsOut)
            channels = width
            # Each stage after the first halves the resolution once, on its
            # first block; 32x32 is already small enough to keep at full size.
            stride = 2 if index and not position else 1
            propagate_attr(block, "stride", stride)
            propagate_attr(block, "activation", config.activation)
            propagate_attr(block, "norm", config.norm)
            stage.append((block, stride))
        stages.append(stage)
    if isinstance(config.block, Positioned):
        config.block.place([block for stage in stages for block, _ in stage])
    return stages
