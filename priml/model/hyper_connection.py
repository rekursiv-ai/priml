"""Hyper-connections: a stack whose residual is several streams, each layer mixing them.

The residual is ``num_streams`` copies of the model width, stacked on the last
axis. Before each sublayer a :class:`HyperConnectionMixer` reads the normalized
streams and mixes them, per channel, into the sublayer's one input; after it,
the sublayer's output is added back into every stream, each with its own
learned weight. A last mixer, without that write-back, turns the streams into
the head's input in place of a final norm. Qwen4's arithmetic, in Hugging
Face's order.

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

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import torch

from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DenseLinearProjection,
    DepthIndex,
    HasDepthIndex,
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


class HyperConnectionMixer(nn.Module):
    """Mix stacked residual streams into one input; weigh an output back into each.

    ``x`` is ``[..., num_streams * channels_in]``. Its normalized streams are
    mixed per channel by ``sigmoid(up(silu(down(n) / num_streams)))`` and
    averaged. With ``proj_inject``, the weights a layer's output is added to the
    streams with are ``2 * sigmoid(inject(n) / num_streams)``.
    """

    class Config(Fig["HyperConnectionMixer"], kw_only=False):
        channels_in: int = -1
        """One stream's width, the model width."""

        _: KW_ONLY

        num_streams: int = 4
        """Stacked residual streams."""

        rank: int = 256
        """Width of the low-rank map from the streams to the mixing weights."""

        norm: Makeable[TensorModule] = field(
            default_factory=GroupedCenteredRMSNorm.Config,
        )
        """Normalizes each stream; its width and group follow the streams."""

        proj_down: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """``num_streams * channels_in -> rank``."""

        proj_up: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """``rank -> num_streams * channels_in``: one weight per stream channel."""

        proj_inject: Makeable[DenseLinearProjection] | None = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """``num_streams * channels_in -> num_streams``: each stream's weight on the
        layer's output; None for a stack's last mixer, which writes nothing back."""

        @override
        def finalize(self) -> Self:
            width = self.num_streams * self.channels_in
            propagate_attr(self.norm, "channels_in", width, protocol=ChannelsIn)
            if isinstance(self.norm, GroupedCenteredRMSNorm.Config):
                self.norm.group_size = self.channels_in
            for projection, channels_in, channels_out in (
                (self.proj_down, width, self.rank),
                (self.proj_up, self.rank, width),
                (self.proj_inject, width, self.num_streams),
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
        self.proj_inject = (
            None if config.proj_inject is None else config.proj_inject.make()
        )

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (self.norm, self.proj_down, self.proj_up, self.proj_inject):
            if module is not None:
                module.reset_parameters()

    def mix(self, x: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return the layer's input and the weights its output is added back with.

        Args:
          x: The streams, ``[..., num_streams * channels_in]``.

        Returns:
          mixed: ``[..., channels_in]``.
          inject: ``[..., num_streams]``; None without ``proj_inject``.

        """
        normed = self.norm(x)
        weights = functional.silu(self.proj_down(normed) / self.num_streams)
        weights = torch.sigmoid(self.proj_up(weights)).unflatten(
            -1,
            (self.num_streams, self.channels_in),
        )
        streams = normed.unflatten(-1, (self.num_streams, self.channels_in))
        mixed = (weights * streams).mean(dim=-2)
        if self.proj_inject is None:
            return mixed, None
        return mixed, 2 * torch.sigmoid(self.proj_inject(normed) / self.num_streams)

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Mix the streams into one, ``[..., channels_in]``."""
        del kwargs
        return self.mix(x)[0]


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

        num_streams: int = 4
        """Stacked residual streams; pushed into the mixers and the PLE."""

        attn: Makeable[TensorModule] = field(default_factory=Linear.Config)
        """Token mixer reading the attention mixer's output."""

        ffn: Makeable[TensorModule] = field(default_factory=Linear.Config)
        """Feed-forward reading the feed-forward mixer's output."""

        ple: Makeable[TensorModule] | None = None
        """Added to the streams before the attention; None adds nothing."""

        mix_attn: HyperConnectionMixer.Config = field(
            default_factory=HyperConnectionMixer.Config,
        )
        """Mixes the streams for the attention, and weighs its output back."""

        mix_ffn: HyperConnectionMixer.Config = field(
            default_factory=HyperConnectionMixer.Config,
        )
        """Mixes the streams for the feed-forward, and weighs its output back."""

        checkpoint: bool = False
        """Recompute this block's activations in the backward."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (empty = no scaling)."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            for config in (self.attn, self.ffn, self.mix_attn, self.mix_ffn, self.ple):
                propagate_attr(
                    config,
                    "channels_in",
                    self.channels_in,
                    protocol=ChannelsIn,
                )
                if config is self.attn or config is self.ffn:
                    propagate_attr(
                        config,
                        "channels_out",
                        self.channels_in,
                        protocol=ChannelsOut,
                    )
                    if self.depth_index:
                        propagate_attr(
                            config,
                            "depth_index",
                            self.depth_index,
                            protocol=HasDepthIndex,
                        )
            for mixer in (self.mix_attn, self.mix_ffn):
                mixer.num_streams = self.num_streams
            propagate_attr(
                self.ple,
                "num_streams",
                self.num_streams,
                protocol=NumStreams,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Build the sublayers.

        Raises:
          ValueError: A mixer has no ``proj_inject`` to weigh its layer's output.

        """
        if config.mix_attn.proj_inject is None or config.mix_ffn.proj_inject is None:
            raise ValueError("A block's mixers each need a proj_inject.")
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
            assert isinstance(inject, Tensor)
            output = layer(mixed, **kwargs)
            x = x + (output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        return x
