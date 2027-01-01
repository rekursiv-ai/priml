"""Transformer block."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from typing import TYPE_CHECKING, Self, cast, override

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import torch

from priml.model.attention.attention import Attention
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    Compiler,
    DepthIndex,
    HasDepthIndex,
    HeadGeometry,
    LayerCache,
    Shardable,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.norm import CenteredRMSNorm, RMSNorm
from priml.model.passthrough import attribute_target
from priml.model.swiglu import SwiGLU


if TYPE_CHECKING:
    from collections.abc import Callable


class TransformerBlock(nn.Module):
    """Transformer block with attention and FFN.

    Module names match sic convention for checkpoint compatibility:
    ``attn``, ``ffn``, and their corresponding ``norm1`` and ``norm2``.

    The attention reads the block's input alone. A stack forwards every message
    to every block, a ``memory`` too for the blocks that cross-attend to it, so
    this block keeps the memory from its attention: an ``Attention`` handed one
    would attend to it instead.
    """

    class Config(Fig["TransformerBlock"], kw_only=False):
        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        attn: Makeable[TensorModule] = field(default_factory=Attention.Config)
        """Attention module config."""

        ffn: Makeable[TensorModule] = field(default_factory=SwiGLU.Config)
        """Feed-forward module config."""

        norm1: Makeable[TensorModule] = field(default_factory=RMSNorm.Config)
        """Normalization applied around attention."""

        norm2: Makeable[TensorModule] = field(default_factory=RMSNorm.Config)
        """Normalization applied around the feed-forward."""

        prenorm: bool = True
        """Apply norm before (True) or after (False) each sublayer."""

        checkpoint: bool = False
        """Use activation checkpointing to trade compute for memory."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (empty = no scaling)."""

        compiler: Compiler | None = None
        """Compiles each residual add with the norm that reads it, into one
        kernel; None runs them apart."""

        @property
        def num_heads(self) -> int:
            """Return the attention sublayer's head count."""
            return cast(HeadGeometry, self.attn).num_heads

        @property
        def channels_head(self) -> int:
            """Return the attention sublayer's per-head channel width."""
            return cast(HeadGeometry, self.attn).channels_head

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            c = self.channels_in
            for cfg in (self.attn, self.ffn, self.norm1, self.norm2):
                if isinstance(cfg, ChannelsIn) and cfg.channels_in == -1:
                    propagate_attr(cfg, "channels_in", c, protocol=ChannelsIn)
                if isinstance(cfg, ChannelsOut) and cfg.channels_out == -1:
                    propagate_attr(cfg, "channels_out", c, protocol=ChannelsOut)
                target = attribute_target(cfg, "depth_index")
                if (
                    self.depth_index
                    and isinstance(target, HasDepthIndex)
                    and not target.depth_index
                ):
                    propagate_attr(
                        cfg,
                        "depth_index",
                        self.depth_index,
                        protocol=HasDepthIndex,
                    )
            # Tensor parallelism: the FFN shards over the tp dim (its block-
            # internal style handles the fused-gate split alignment). The
            # attention block's children self-declare their styles.
            if isinstance(self.ffn, Shardable) and self.ffn.shard is None:
                self.ffn.shard = "colwise"
            return super().finalize()

    def __init__(self, config: Config) -> None:
        # A one-channel FFN would silently broadcast across the residual stream.
        if (
            isinstance(config.ffn, ChannelsOut)
            and config.ffn.channels_out != config.channels_in
        ):
            raise ValueError(
                f"ffn.channels_out={config.ffn.channels_out} must equal "
                f"channels_in={config.channels_in} for TransformerBlock.",
            )
        if (
            isinstance(config.attn, ChannelsOut)
            and config.attn.channels_out != config.channels_in
        ):
            raise ValueError(
                f"attn.channels_out={config.attn.channels_out} must equal "
                f"channels_in={config.channels_in} for TransformerBlock.",
            )
        super().__init__()
        self.prenorm = config.prenorm
        self.checkpoint = config.checkpoint
        self.depth_index = config.depth_index
        self.attn = config.attn.make()
        self.ffn = config.ffn.make()
        self.norm1 = config.norm1.make()
        self.norm2 = config.norm2.make()
        self._join: Callable[..., tuple[Tensor, Tensor]] = (
            _join if config.compiler is None else config.compiler(_join)
        )

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for m in (self.attn, self.ffn, self.norm1, self.norm2):
            m.reset_parameters()

    @override
    def forward(
        self,
        x: Tensor,
        /,
        *,
        residual: Tensor | None = None,
        cache: LayerCache | None = None,
        **kwargs: object,
    ) -> tuple[Tensor, dict[str, Tensor | None]]:
        """Transform the stream ``x + residual``; send the skip it defers as ``residual``.

        A prenorm block leaves its last residual add to the next block, which
        adds it right before its first norm, where a compiler fuses the two.
        The end of a chain adds it back with ``stream``.

        Args:
          x: The previous block's output, or the stream itself.
          residual: The skip the previous block deferred; None when ``x`` is
            the stream.
          cache: Key-value cache for decoding.
          **kwargs: Messages for the norms, attention and feed-forward.

        Returns:
          y: The feed-forward output (prenorm), or the whole stream (postnorm).
          messages: ``residual``, what ``y`` is to be added to; None for
            postnorm, whose every add already sits before a norm.

        """
        if cache is not None:
            # In-place cache updates must not be checkpointed: backward
            # recomputation would append the same keys and values twice.
            return self._forward(x, residual, cache=cache, **kwargs)
        # Only a decoding call names a cache: a mixer without a cache slot (a
        # recurrent or value-gated layer) forwards its kwargs to a kernel that
        # rejects one.
        if self.checkpoint and torch.is_grad_enabled():
            # Checkpointing keeps its inputs, so it is handed the one stream.
            return torch_checkpoint(
                partial(self._forward, **kwargs),
                x if residual is None else x + residual,
                None,
                use_reentrant=False,
            )
        return self._forward(x, residual, **kwargs)

    def _forward(
        self,
        x: Tensor,
        residual: Tensor | None,
        /,
        **kwargs: object,
    ) -> tuple[Tensor, dict[str, Tensor | None]]:
        # Handed the memory a stack sends its cross-attending blocks, this
        # block's ``Attention`` would attend to it instead of to ``x``.
        kwargs.pop("memory", None)
        cache = kwargs.pop("cache", None)
        attn_kwargs = kwargs if cache is None else {**kwargs, "cache": cache}
        if self.prenorm:
            r, normed = (
                (x, self.norm1(x, **kwargs))
                if residual is None
                else self._join(self.norm1, x, residual, **kwargs)
            )
            attended = self.attn(normed, **attn_kwargs)
            r, normed = self._after_attn(attended, r, **kwargs)
            output = self._after_ffn(self.ffn(normed, **kwargs), **kwargs)
            return output, {"residual": r}
        r = x if residual is None else x + residual
        _, x = self._join(self.norm1, r, self.attn(r, **attn_kwargs), **kwargs)
        _, x = self._join(self.norm2, x, self.ffn(x, **kwargs), **kwargs)
        return x, {"residual": None}

    def _after_attn(
        self,
        attended: Tensor,
        residual: Tensor,
        /,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        """Return the stream with a prenorm block's attention added, and its norm."""
        return self._join(self.norm2, attended, residual, **kwargs)

    def _after_ffn(self, output: Tensor, /, **kwargs: object) -> Tensor:
        """Return what a prenorm block hands on of its feed-forward's output."""
        del kwargs
        return output


class DoubleNormBlock(TransformerBlock):
    """A prenorm block that also normalizes each sublayer's output, before its add.

    ``x + norm_attn(attn(norm1(x)))``, then the same around the feed-forward: Gemma 2's
    and Muse Glimmer's layer. The add reads a normalized update, where a postnorm
    block (``prenorm=False``) normalizes the sum.
    """

    class Config(Makes["DoubleNormBlock"], TransformerBlock.Config, kw_only=False):
        _: KW_ONLY

        norm_attn: Makeable[TensorModule] = field(
            default_factory=CenteredRMSNorm.Config,
        )
        """Normalizes the attention's output."""

        norm_ffn: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Normalizes the feed-forward's output."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            for norm in (self.norm_attn, self.norm_ffn):
                propagate_attr(
                    norm,
                    "channels_in",
                    self.channels_in,
                    protocol=ChannelsIn,
                )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Build the block; it has no postnorm form.

        Raises:
          ValueError: ``prenorm`` is False.

        """
        if not config.prenorm:
            raise ValueError("DoubleNormBlock normalizes before each sublayer too.")
        super().__init__(config)
        self.norm_attn = config.norm_attn.make()
        self.norm_ffn = config.norm_ffn.make()
        self._normed_join: Callable[..., tuple[Tensor, Tensor]] = (
            _normed_join if config.compiler is None else config.compiler(_normed_join)
        )
        self._norm: Callable[..., Tensor] = (
            _norm if config.compiler is None else config.compiler(_norm)
        )

    @override
    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        super().reset_parameters()
        self.norm_attn.reset_parameters()
        self.norm_ffn.reset_parameters()

    @override
    def _after_attn(
        self,
        attended: Tensor,
        residual: Tensor,
        /,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        return self._normed_join(
            self.norm_attn,
            self.norm2,
            attended,
            residual,
            **kwargs,
        )

    @override
    def _after_ffn(self, output: Tensor, /, **kwargs: object) -> Tensor:
        return self._norm(self.norm_ffn, output, **kwargs)


def _join(
    norm: nn.Module,
    x: Tensor,
    residual: Tensor,
    **kwargs: object,
) -> tuple[Tensor, Tensor]:
    """Return ``x + residual`` and its norm."""
    total = x + residual
    return total, cast(TensorModule, norm)(total, **kwargs)


def _normed_join(
    norm_update: nn.Module,
    norm: nn.Module,
    x: Tensor,
    residual: Tensor,
    **kwargs: object,
) -> tuple[Tensor, Tensor]:
    """Return ``norm_update(x) + residual`` and its norm."""
    return _join(norm, _norm(norm_update, x, **kwargs), residual, **kwargs)


def _norm(norm: nn.Module, x: Tensor, **kwargs: object) -> Tensor:
    """Run ``norm``: a function a compiler takes, one compile for every layer."""
    return cast(TensorModule, norm)(x, **kwargs)
