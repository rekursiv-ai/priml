"""Hyper-connections: a stack whose residual is several streams, each layer mixing them.

The residual is ``num_streams`` copies of the model width, stacked on the last
axis. Before each sublayer a :class:`HyperConnectionInjector` reads the
normalized streams and mixes them, per channel, into the sublayer's one input;
after it, the sublayer's output is added back into every stream, each with its
own learned weight. A plain :class:`HyperConnectionMixer`, without that
write-back, turns the last streams into the head's input in place of a final
norm. Qwen4's arithmetic, in Hugging Face's order.

References:
  https://arxiv.org/abs/2409.19606
    Hyper-Connections.
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
    ``Qwen4MoeTextGatedResidual`` and ``Qwen4MoeTextDecoderLayer``.

"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from typing import Protocol, Self, override, runtime_checkable

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import torch

from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DenseLinearProjection,
    DepthIndex,
    GroupSize,
    HasDepthIndex,
    HasResetParameters,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.linear import Linear
from priml.model.norm import GroupedCenteredRMSNorm


@runtime_checkable
class NumStreams(Protocol):
    """A config told how many residual streams it reads."""

    num_streams: int


def inherit_num_streams(config: object, num_streams: int) -> None:
    """Fill a child config's ``num_streams`` where it states none."""
    if isinstance(config, NumStreams) and config.num_streams == -1:
        config.num_streams = num_streams


class StreamMixer(HasResetParameters, Protocol):
    """Mixes the residual streams for a sublayer, and weighs its output back."""

    def mix(self, x: Tensor, /) -> tuple[Tensor, Tensor]:
        """Return the sublayer's input, and each stream's weight on its output."""
        ...


class HyperConnectionMixer(nn.Module):
    """Mix stacked residual streams into one.

    ``x`` is ``[..., num_streams * channels_in]``. Its normalized streams are
    mixed per channel by ``sigmoid(up(silu(down(n) / num_streams)))`` and
    averaged.
    """

    class Config(Fig["HyperConnectionMixer"], kw_only=False):
        channels_in: int = -1
        """One stream's width, the model width."""

        _: KW_ONLY

        num_streams: int = -1
        """Stacked residual streams; -1 takes the parent's."""

        rank: int = -1
        """Width of the low-rank map from the streams to the mixing weights; -1 takes
        one stream's."""

        norm: Makeable[TensorModule] = field(
            default_factory=GroupedCenteredRMSNorm.Config,
        )
        """Normalizes each stream; its width and group follow the streams."""

        proj_down: Makeable[DenseLinearProjection] = field(
            default_factory=Linear.Config,
        )
        """``num_streams * channels_in -> rank``."""

        proj_up: Makeable[DenseLinearProjection] = field(default_factory=Linear.Config)
        """``rank -> num_streams * channels_in``: one weight per stream channel."""

        @override
        def finalize(self) -> Self:
            if self.rank == -1:
                self.rank = self.channels_in
            width = self.num_streams * self.channels_in
            propagate_attr(self.norm, "channels_in", width, protocol=ChannelsIn)
            propagate_attr(
                self.norm,
                "group_size",
                self.channels_in,
                protocol=GroupSize,
            )
            for projection, channels_in, channels_out in (
                (self.proj_down, width, self.rank),
                (self.proj_up, self.rank, width),
            ):
                propagate_attr(
                    projection,
                    "channels_in",
                    channels_in,
                    protocol=ChannelsIn,
                )
                propagate_attr(
                    projection,
                    "channels_out",
                    channels_out,
                    protocol=ChannelsOut,
                )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.num_streams = config.num_streams
        self.channels_in = config.channels_in
        self.norm = config.norm.make()
        self.proj_down = config.proj_down.make()
        self.proj_up = config.proj_up.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (self.norm, self.proj_down, self.proj_up):
            module.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Mix the streams into one, ``[..., channels_in]``."""
        del kwargs
        return self._mixed(self.norm(x))

    def _mixed(self, normed: Tensor) -> Tensor:
        """Weigh and average the normalized streams, per channel."""
        weights = functional.silu(self.proj_down(normed) / self.num_streams)
        streams = (self.num_streams, self.channels_in)
        weights = torch.sigmoid(self.proj_up(weights)).unflatten(-1, streams)
        return (weights * normed.unflatten(-1, streams)).mean(dim=-2)


class HyperConnectionInjector(HyperConnectionMixer):
    """A mixer that also weighs a sublayer's output back into each stream.

    The weights are ``2 * sigmoid(inject(n) / num_streams)`` of the normalized
    streams ``n`` it mixes.
    """

    class Config(
        Makes["HyperConnectionInjector"],
        HyperConnectionMixer.Config,
        kw_only=False,
    ):
        _: KW_ONLY

        proj_inject: Makeable[DenseLinearProjection] = field(
            default_factory=Linear.Config,
        )
        """``num_streams * channels_in -> num_streams``: each stream's weight."""

        @override
        def finalize(self) -> Self:
            propagate_attr(
                self.proj_inject,
                "channels_in",
                self.num_streams * self.channels_in,
                protocol=ChannelsIn,
            )
            propagate_attr(
                self.proj_inject,
                "channels_out",
                self.num_streams,
                protocol=ChannelsOut,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.proj_inject = config.proj_inject.make()

    @override
    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        super().reset_parameters()
        self.proj_inject.reset_parameters()

    def mix(self, x: Tensor, /) -> tuple[Tensor, Tensor]:
        """Return the sublayer's input and the weights its output is added back with.

        Args:
          x: The streams, ``[..., num_streams * channels_in]``.

        Returns:
          mixed: ``[..., channels_in]``.
          inject: ``[..., num_streams]``.

        """
        normed = self.norm(x)
        mixed = self._mixed(normed)
        return mixed, 2 * torch.sigmoid(self.proj_inject(normed) / self.num_streams)


class HyperConnectionBlock(nn.Module):
    """A layer over stacked residual streams: an optional PLE, attention, then FFN.

    Each sublayer reads its mixer's mix of the streams; its output is added to
    every stream, weighted per stream. ``ple``, when set, adds to the streams
    before either.
    """

    class Config(Fig["HyperConnectionBlock"], kw_only=False):
        channels_in: int = -1
        """One stream's width, the model width."""

        channels_out: int = -1
        """Equal to ``channels_in``."""

        _: KW_ONLY

        num_streams: int = -1
        """Stacked residual streams, which the mixers and the PLE inherit; -1 takes the
        parent's."""

        attn: Makeable[TensorModule] = field(default_factory=Linear.Config)
        """Token mixer reading the attention mixer's output."""

        ffn: Makeable[TensorModule] = field(default_factory=Linear.Config)
        """Feed-forward reading the feed-forward mixer's output."""

        ple: Makeable[TensorModule] | None = None
        """Added to the streams before the attention; None adds nothing."""

        mix_attn: Makeable[StreamMixer] = field(
            default_factory=HyperConnectionInjector.Config,
        )
        """Mixes the streams for the attention, and weighs its output back."""

        mix_ffn: Makeable[StreamMixer] = field(
            default_factory=HyperConnectionInjector.Config,
        )
        """Mixes the streams for the feed-forward, and weighs its output back."""

        checkpoint: bool = False
        """Recompute this block's activations in the backward."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (empty = no scaling)."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            for part in (self.mix_attn, self.mix_ffn, self.ple):
                propagate_attr(
                    part,
                    "channels_in",
                    self.channels_in,
                    protocol=ChannelsIn,
                )
                inherit_num_streams(part, self.num_streams)
            for layer in (self.attn, self.ffn):
                propagate_attr(
                    layer,
                    "channels_in",
                    self.channels_in,
                    protocol=ChannelsIn,
                )
                propagate_attr(
                    layer,
                    "channels_out",
                    self.channels_in,
                    protocol=ChannelsOut,
                )
                if self.depth_index:
                    propagate_attr(
                        layer,
                        "depth_index",
                        self.depth_index,
                        protocol=HasDepthIndex,
                    )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.checkpoint = config.checkpoint
        self.depth_index = config.depth_index
        self.ple = None if config.ple is None else config.ple.make()
        self.mix_attn = config.mix_attn.make()
        self.attn = config.attn.make()
        self.mix_ffn = config.mix_ffn.make()
        self.ffn = config.ffn.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (self.ple, self.mix_attn, self.attn, self.mix_ffn, self.ffn):
            if module is not None:
                module.reset_parameters()

    @override
    def forward(self, x: Tensor, /, **kwargs: object) -> Tensor:
        """Update the streams ``x``, ``[..., num_streams * channels_in]``.

        Args:
          x: The streams.
          **kwargs: Messages for the PLE, the attention and the feed-forward.

        Returns:
          x: The updated streams.

        """
        if self.checkpoint and torch.is_grad_enabled():
            return torch_checkpoint(
                partial(self._forward, **kwargs),
                x,
                use_reentrant=False,
            )
        return self._forward(x, **kwargs)

    def _forward(self, x: Tensor, /, **kwargs: object) -> Tensor:
        if self.ple is not None:
            x = x + self.ple(x, **kwargs)
        for mixer, layer in ((self.mix_attn, self.attn), (self.mix_ffn, self.ffn)):
            mixed, inject = mixer.mix(x)
            output = layer(mixed, **kwargs)
            x = x + (output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        return x
