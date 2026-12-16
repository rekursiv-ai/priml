"""Self attention that mixes each layer's values with a reference value stream."""

from __future__ import annotations

from dataclasses import field
from typing import Self, override

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.attention.rope import RoPE
from priml.model.custom_types import ChannelsIn, TensorModule, propagate_attr
from priml.model.linear import Linear
from priml.model.norm import RMSNorm


def blend_values(v: Tensor, first: Tensor, weight: Tensor) -> Tensor:
    """Mix current and first-layer values in the reference's operation order."""
    return weight * first + (1.0 - weight) * v


class ValueResidualAttention(nn.Module):
    """QK normalized attention with 2D RoPE and a first-block value reference."""

    class Config(Fig["ValueResidualAttention"]):
        channels_in: int = -1
        """Input and output token width."""

        num_heads: int = -1
        """Attention heads."""

        proj_qkv: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """``channels_in -> 3 * channels_in``; torch's default draws (REG's)."""

        norm_qk: Makeable[TensorModule] | None = field(
            default_factory=lambda: RMSNorm.Config(eps=None, elementwise_affine=True),
        )
        """Query and key head norm, one built for each; None skips it."""

        proj_out: Linear.Config = field(
            default_factory=lambda: Linear.Config(bias=True, init_bias=None),
        )
        """``channels_in -> channels_in``; torch's default draws (REG's)."""

        value_residual: bool = True
        """Mix values with a supplied reference value stream."""

        reference_rope: bool = False
        """Use REG's unfused rotary multiplication order for backward parity."""

        @override
        def finalize(self) -> Self:
            self.proj_qkv.channels_in = self.proj_out.channels_in = self.channels_in
            self.proj_qkv.channels_out = 3 * self.channels_in
            self.proj_out.channels_out = self.channels_in
            if self.norm_qk is not None and self.num_heads > 0:
                propagate_attr(
                    self.norm_qk,
                    "channels_in",
                    self.channels_in // self.num_heads,
                    protocol=ChannelsIn,
                )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.channels_in % config.num_heads:
            raise ValueError("channels_in must be divisible by num_heads")
        self.heads = config.num_heads
        self.head_dim = config.channels_in // config.num_heads
        self.reference_rope = config.reference_rope
        # Registration order is REG's: qkv, the two norms, then the projection.
        self.qkv = config.proj_qkv.make()
        norm = config.norm_qk
        self.q_norm = nn.Identity() if norm is None else norm.make()
        self.k_norm = nn.Identity() if norm is None else norm.make()
        self.proj = config.proj_out.make()
        self.v1_lambda = (
            nn.Parameter(torch.tensor(0.5)) if config.value_residual else None
        )

    @override
    def forward(
        self,
        x: Tensor,
        rope_factors: tuple[Tensor, Tensor],
        v1: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        """Attend to image tokens and return the raw value stream for reuse."""
        batch, tokens, channels = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(batch, tokens, 3, self.heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        raw_v = v
        if v1 is not None and self.v1_lambda is not None:
            v = blend_values(v, v1, self.v1_lambda)
        cos, sin = rope_factors
        q, k = self.q_norm(q), self.k_norm(k)
        if self.reference_rope:
            cos = cos.transpose(1, 2).repeat_interleave(2, dim=-1).to(q.dtype)
            sin = sin.transpose(1, 2).repeat_interleave(2, dim=-1).to(q.dtype)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        else:
            q, k = RoPE.rotate(
                q.transpose(1, 2),
                k.transpose(1, 2),
                cos,
                sin,
                interleave=True,
            )
            q, k = q.transpose(1, 2), k.transpose(1, 2)
        output = functional.scaled_dot_product_attention(q, k, v)
        return self.proj(output.transpose(1, 2).reshape(batch, tokens, channels)), raw_v


def _rotate_half(heads: Tensor) -> Tensor:
    """Rotate interleaved channel pairs, ``(a, b) -> (-b, a)``."""
    return torch.stack((-heads[..., 1::2], heads[..., 0::2]), dim=-1).reshape_as(heads)
