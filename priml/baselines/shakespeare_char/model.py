"""nanoGPT's GPT: learned positions, pre-norm blocks, a head tied to the token table.

A port of karpathy/nanoGPT ``model.py`` at commit
3adf61e154c3fe3fca428ad6bc3818b27a3b8291 with ``bias=False``, as its
shakespeare_char recipe runs it. Every piece names the reference class it
reproduces; ``scripts/nanogpt_parity.py`` compares the two bit for bit.

Construction and registration order follow the reference's on purpose. Each
``nn.Linear`` and ``nn.Embedding`` draws its default initialization when built,
so building in another order would hand the GPT-2 initialization a different
generator state; and the parameter order is the order the gradient-norm clip
stacks per-tensor norms in, so a different order rounds the clipped update
differently.
"""

from __future__ import annotations

from dataclasses import field
from typing import Self, cast, override

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.cost import Cost, cost, elementwise_cost, matmul_cost
from priml.model.attention.kernel import attention_kernel_cost
from priml.model.norm import LayerNorm as PrimlLayerNorm


def _dropout_cost(
    rate: float,
    *,
    rows: int,
    width: int,
    dtype: torch.dtype | None,
) -> Cost:
    """Count one dropout: a mask draw and a scaled product each way, or nothing."""
    if rate <= 0.0:
        return Cost()
    return elementwise_cost(
        primal=2 * rows * width,
        adjoint=rows * width,
        channels=width,
        rows=rows,
        dtype=dtype,
    )


class LayerNorm(nn.Module):
    """nanoGPT's ``LayerNorm`` with ``bias=False``: a learned scale, eps 1e-5."""

    class Config(Fig["LayerNorm"]):
        """Width."""

        channels_in: int = -1
        """Normalized width; -1 takes the block's."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count priml's unscaled layer norm, then the learned scale.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation cost.

            """
            del kwargs
            rows = seq_len * batch_size
            width = self.channels_in
            unscaled = PrimlLayerNorm.Config(channels_in=width).cost(
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
            )
            scale = elementwise_cost(
                primal=rows * width,
                adjoint=2 * rows * width,
                channels=width,
                params=width,
                rows=rows,
                dtype=dtype,
            )
            return unscaled + scale

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(config.channels_in))

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return ``x`` normalized over its last axis and scaled."""
        return functional.layer_norm(x, self.weight.shape, self.weight, None, 1e-5)


class CausalSelfAttention(nn.Module):
    """nanoGPT's ``CausalSelfAttention``: fused q/k/v, causal SDPA, dropout twice."""

    class Config(Fig["CausalSelfAttention"]):
        """Width, heads, and dropout."""

        channels_in: int = -1
        """Width; -1 takes the block's."""

        num_heads: int = 6
        """Heads (``n_head``); must divide the width."""

        dropout: float = -1.0
        """Dropout on attention weights and on the output; -1 takes the model's."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the fused q/k/v and output products, the kernel, and the dropout.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation cost.

            """
            del kwargs
            rows = seq_len * batch_size
            c = self.channels_in
            return (
                matmul_cost(channels_in=c, channels_out=3 * c, rows=rows, dtype=dtype)
                + attention_kernel_cost(
                    seq_len=seq_len,
                    batch_size=batch_size,
                    dtype=dtype,
                    num_heads=self.num_heads,
                    channels_head=c // self.num_heads,
                    dropout_p=self.dropout,
                )
                + matmul_cost(channels_in=c, channels_out=c, rows=rows, dtype=dtype)
                + _dropout_cost(self.dropout, rows=rows, width=c, dtype=dtype)
            )

    def __init__(self, config: Config) -> None:
        if config.channels_in % config.num_heads:
            raise ValueError(
                f"{config.num_heads} heads do not divide width {config.channels_in}.",
            )
        super().__init__()
        c = config.channels_in
        self.proj_qkv = nn.Linear(
            c,
            3 * c,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.proj_out = nn.Linear(
            c,
            c,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.dropout_out = nn.Dropout(config.dropout)
        self.num_heads = config.num_heads
        self.dropout = config.dropout

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the attention output, ``[B, T, C]``."""
        b, t, c = x.size()
        q, k, v = self.proj_qkv(x).split(c, dim=2)
        k = k.view(b, t, self.num_heads, c // self.num_heads).transpose(1, 2)
        q = q.view(b, t, self.num_heads, c // self.num_heads).transpose(1, 2)
        v = v.view(b, t, self.num_heads, c // self.num_heads).transpose(1, 2)
        y = functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.dropout_out(self.proj_out(y))


class Mlp(nn.Module):
    """nanoGPT's ``MLP``: 4x width, exact GELU, dropout on the output."""

    class Config(Fig["Mlp"]):
        """Width and dropout."""

        channels_in: int = -1
        """Width; -1 takes the block's."""

        dropout: float = -1.0
        """Dropout on the output; -1 takes the model's."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count both products, the exact GELU between them, and the dropout.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation cost.

            """
            del kwargs
            rows = seq_len * batch_size
            c = self.channels_in
            # erf-based GELU: about eight operations forward, ten backward.
            gelu = elementwise_cost(
                primal=8 * rows * 4 * c,
                adjoint=10 * rows * 4 * c,
                channels=4 * c,
                rows=rows,
                dtype=dtype,
            )
            return (
                matmul_cost(channels_in=c, channels_out=4 * c, rows=rows, dtype=dtype)
                + gelu
                + matmul_cost(channels_in=4 * c, channels_out=c, rows=rows, dtype=dtype)
                + _dropout_cost(self.dropout, rows=rows, width=c, dtype=dtype)
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        self.proj_in = nn.Linear(
            c,
            4 * c,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.gelu = nn.GELU()
        self.proj_out = nn.Linear(
            4 * c,
            c,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.dropout = nn.Dropout(config.dropout)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the feed-forward output, ``[B, T, C]``."""
        return self.dropout(self.proj_out(self.gelu(self.proj_in(x))))


class Block(nn.Module):
    """nanoGPT's ``Block``: ``x + attn(norm1(x))``, then ``+ ffn(norm2(x))``.

    Not priml's ``TransformerBlock``, which computes the same update but
    registers its sublayers attention first; the reference registers each norm
    before the sublayer it feeds, and that order is the parameter order the
    gradient clip reduces over.
    """

    class Config(Fig["Block"]):
        """Width and the four sublayers, in the reference's order."""

        channels_in: int = -1
        """Width; -1 takes the model's."""

        dropout: float = -1.0
        """Pushed into both sublayers that take one; -1 takes the model's."""

        norm1: LayerNorm.Config = field(default_factory=LayerNorm.Config)
        """Norm before the attention (``ln_1``)."""

        attn: CausalSelfAttention.Config = field(
            default_factory=CausalSelfAttention.Config,
        )
        """Attention (``attn``)."""

        norm2: LayerNorm.Config = field(default_factory=LayerNorm.Config)
        """Norm before the feed-forward (``ln_2``)."""

        ffn: Mlp.Config = field(default_factory=Mlp.Config)
        """Feed-forward (``mlp``)."""

        @override
        def finalize(self) -> Self:
            for child in (self.norm1, self.attn, self.norm2, self.ffn):
                if child.channels_in == -1:
                    child.channels_in = self.channels_in
            for child in (self.attn, self.ffn):
                if child.dropout == -1.0:
                    child.dropout = self.dropout
            return super().finalize()

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the four sublayers and the two residual sums.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every sublayer.

            Returns:
              cost: Whole-invocation cost.

            """
            rows = seq_len * batch_size
            residual = elementwise_cost(
                primal=rows * self.channels_in,
                adjoint=0,
                channels=self.channels_in,
                rows=rows,
                dtype=dtype,
                inputs=2,
            )
            return sum(
                (
                    cost(
                        child,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        dtype=dtype,
                        **kwargs,
                    )
                    for child in (self.norm1, self.attn, self.norm2, self.ffn)
                ),
                residual + residual,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm1 = config.norm1.make()
        self.attn = config.attn.make()
        self.norm2 = config.norm2.make()
        self.ffn = config.ffn.make()

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the block's output, ``[B, T, C]``."""
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class NanoGpt(nn.Module):
    """nanoGPT's ``GPT``: token plus position embedding, blocks, tied head."""

    class Config(Fig["NanoGpt"]):
        """Vocabulary, window, depth, width, dropout, and the block template."""

        vocab_size: int = 65
        """Characters (``vocab_size``)."""

        max_seq_len: int = 256
        """Positions (``block_size``)."""

        num_layers: int = 6
        """Blocks (``n_layer``)."""

        channels_in: int = 384
        """Width (``n_embd``)."""

        dropout: float = 0.2
        """Dropout on the embedding sum, and pushed into every block (``dropout``)."""

        block: Block.Config = field(default_factory=Block.Config)
        """Template every one of ``num_layers`` blocks is built from."""

        @override
        def finalize(self) -> Self:
            if self.block.channels_in == -1:
                self.block.channels_in = self.channels_in
            if self.block.dropout == -1.0:
                self.block.dropout = self.dropout
            return super().finalize()

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the two lookups, the blocks, the final norm, and the tied head.

            The token table is the head's weight, so the head owns it and the
            lookup owns nothing.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every block.

            Returns:
              cost: Whole-invocation cost.

            """
            rows = seq_len * batch_size
            c = self.channels_in
            shape = {"seq_len": seq_len, "batch_size": batch_size, "dtype": dtype}
            lookups = elementwise_cost(
                primal=2 * rows * c,
                adjoint=2 * rows * c,
                channels=c,
                params=self.max_seq_len * c,
                rows=rows,
                dtype=dtype,
                inputs=2,
            )
            blocks = cost(self.block, **shape, **kwargs).tile(
                self.num_layers,
                copies=self.num_layers,
            )
            return (
                lookups
                + _dropout_cost(self.dropout, rows=rows, width=c, dtype=dtype)
                + blocks
                + LayerNorm.Config(channels_in=c).cost(
                    seq_len=seq_len,
                    batch_size=batch_size,
                    dtype=dtype,
                )
                + matmul_cost(
                    channels_in=c,
                    channels_out=self.vocab_size,
                    rows=rows,
                    dtype=dtype,
                )
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        self.embed = nn.Embedding(config.vocab_size, c)
        self.positions = nn.Embedding(config.max_seq_len, c)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [config.block.make() for _ in range(config.num_layers)],
        )
        self.norm_out = LayerNorm.Config(channels_in=c).make()
        self.lm_head = nn.Linear(
            c,
            config.vocab_size,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.embed.weight = self.lm_head.weight
        # The reference's ``self.apply(self._init_weights)``. Only leaves draw,
        # and pre-order and its post-order visit leaves in the same order; the
        # head comes last, so its draw is the one the tied table keeps.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # GPT-2's scaled initialization of each block's two residual projections.
        for name, parameter in self.named_parameters():
            if name.endswith("proj_out.weight"):
                std = cast(float, 0.02 / (2 * config.num_layers) ** 0.5)
                nn.init.normal_(parameter, mean=0.0, std=std)

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Return next-character logits, ``[B, T, V]``, for ids ``[B, T]``."""
        positions = torch.arange(
            0,
            media.size(1),
            dtype=torch.long,
            device=media.device,
        )
        x = self.dropout(self.embed(media) + self.positions(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm_out(x))
