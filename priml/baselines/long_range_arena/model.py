"""Long Range Arena's Transformer classifier, as its ListOps runs it.

A port of google-research/long-range-arena ``TransformerEncoder`` and
``TransformerBlock`` (``lra_benchmarks/models/transformer/transformer.py``) and
``AddPositionEmbs``, ``MlpBlock`` and ``classifier_head``
(``lra_benchmarks/models/layers/common_layers.py``) at commit
cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8 (Apache-2.0,
https://github.com/google-research/long-range-arena), with the Flax 0.3.6
layers they build on, written with torch's own layers: their formulas, in
their order. ``scripts/lra_parity.py`` compares the two.

Initialization follows their recipe per parameter, through ``torch.nn.init``:

| Parameter | Theirs | Here |
| embedding | ``normal(1.0)`` | ``normal_(std=1.0)`` |
| ``CLS`` | ``zeros`` | zeros |
| query, key, value, output | ``xavier_uniform`` | ``xavier_uniform_`` |
| MLP kernels | ``xavier_uniform`` | ``xavier_uniform_`` |
| MLP biases | ``normal(1e-6)`` | ``normal_(std=1e-6)`` |
| classifier kernels | ``lecun_normal``: truncated normal at +-2 std | ``trunc_normal_`` |
| classifier biases, norms | zeros, ones | zeros, ones |

The classifier reads the prepended ``CLS`` position.
"""

from __future__ import annotations

from typing import Final, cast, override

import math

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.cost import Cost, elementwise_cost, matmul_cost
from priml.model.attention.kernel import attention_kernel_cost
from priml.model.norm import LayerNorm
from priml.model.special import dropout_cost


MASKED: Final = -1e10
"""Attention bias of a padded key (their ``-1e10``)."""

TRUNCATED_STD: Final = 0.87962566103423978
"""Standard deviation of a standard normal truncated to (-2, 2): Flax's
``lecun_normal`` divides its target deviation by it."""


class LraTransformer(nn.Module):
    """Their ``TransformerEncoder`` with ``classifier=True`` and ``CLS`` pooling."""

    class Config(Fig["LraTransformer"]):
        """Vocabulary, length, widths, depth, classes, and dropout."""

        vocab_size: int = 17
        """Ids, padding and the unknown id included (``vocab_size``)."""

        max_seq_len: int = 2000
        """Ids per example before ``CLS`` (``max_len``)."""

        channels_in: int = 512
        """Width (``emb_dim``)."""

        heads: int = 8
        """Attention heads (``num_heads``)."""

        channels_head: int = 64
        """Width per head (``qkv_dim / num_heads``)."""

        channels_hidden: int = 1024
        """Width of each block's MLP and of the classifier's (``mlp_dim``)."""

        num_layers: int = 4
        """Blocks (``num_layers``)."""

        num_classes: int = 10
        """Output classes (``num_classes``)."""

        dropout: float = 0.1
        """Dropout on the embeddings, each update, and inside the MLP (``dropout_rate``)."""

        dropout_attention: float = 0.1
        """Dropout on the attention weights (``attention_dropout_rate``)."""

        eps: float = 1e-6
        """Epsilon of every layer norm (Flax's ``LayerNorm`` default)."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Count the lookup, the blocks, the final norm, and the classifier.

            Every block and the final norm see ``seq_len + 1`` positions, the
            prepended ``CLS`` included; the classifier sees only ``CLS``.

            Args:
              seq_len: Ids per example, before ``CLS``.
              batch_size: Examples per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation cost.

            """
            del kwargs
            t = seq_len + 1
            rows = t * batch_size
            c, m, hd = (
                self.channels_in,
                self.channels_hidden,
                self.heads * self.channels_head,
            )
            norm = LayerNorm.Config(channels_in=c, elementwise_affine=True).cost(
                seq_len=t,
                batch_size=batch_size,
                dtype=dtype,
            )
            lookup = elementwise_cost(
                primal=2 * rows * c,
                adjoint=2 * rows * c,
                channels=c,
                params=self.vocab_size * c + c,
                rows=rows,
                dtype=dtype,
                inputs=2,
            )
            attention = (
                matmul_cost(
                    channels_in=c,
                    channels_out=hd,
                    rows=rows,
                    dtype=dtype,
                ).tile(3, copies=3)
                + attention_kernel_cost(
                    seq_len=t,
                    batch_size=batch_size,
                    dtype=dtype,
                    num_heads=self.heads,
                    channels_head=self.channels_head,
                    dropout_p=self.dropout_attention,
                )
                + matmul_cost(channels_in=hd, channels_out=c, rows=rows, dtype=dtype)
            )
            gelu = elementwise_cost(
                primal=8 * rows * m,
                adjoint=10 * rows * m,
                channels=m,
                rows=rows,
                dtype=dtype,
            )
            mlp = (
                matmul_cost(
                    channels_in=c,
                    channels_out=m,
                    bias=True,
                    rows=rows,
                    dtype=dtype,
                )
                + gelu
                + dropout_cost(
                    self.dropout,
                    elements=rows * m,
                    masks=rows * m,
                    dtype=dtype,
                )
                + matmul_cost(
                    channels_in=m,
                    channels_out=c,
                    bias=True,
                    rows=rows,
                    dtype=dtype,
                )
            )
            residual = elementwise_cost(
                primal=rows * c,
                adjoint=0,
                channels=c,
                rows=rows,
                dtype=dtype,
                inputs=2,
            )
            update = dropout_cost(
                self.dropout,
                elements=rows * c,
                masks=rows * c,
                dtype=dtype,
            )
            block = (
                norm + attention + update + residual + norm + mlp + update + residual
            )
            relu = elementwise_cost(
                primal=batch_size * m,
                adjoint=batch_size * m,
                channels=m,
                rows=batch_size,
                dtype=dtype,
            )
            return (
                lookup
                + update
                + block.tile(self.num_layers, copies=self.num_layers)
                + norm
                + matmul_cost(
                    channels_in=c,
                    channels_out=m,
                    bias=True,
                    rows=batch_size,
                    dtype=dtype,
                )
                + relu
                + matmul_cost(
                    channels_in=m,
                    channels_out=self.num_classes,
                    bias=True,
                    rows=batch_size,
                    dtype=dtype,
                )
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        self.embed = nn.Embedding(config.vocab_size, c)
        nn.init.normal_(self.embed.weight, std=1.0)
        self.cls = nn.Parameter(torch.zeros(1, 1, c))
        self.positions: Tensor
        self.register_buffer(
            "positions",
            sinusoid(config.max_seq_len + 1, c),
            persistent=False,  # pragma: no mutate[truthiness] -- register_buffer tests only its truth.
        )
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.num_layers))
        self.norm_out = nn.LayerNorm(c, eps=config.eps)
        self.proj_hidden = lecun_linear(c, config.channels_hidden)
        self.proj_out = lecun_linear(config.channels_hidden, config.num_classes)

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Return class logits, ``[B, num_classes]``, for ids ``[B, T]``."""
        keep = (media > 0)[..., None]
        x = self.embed(media)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)
        keep = torch.cat([keep[:, :1], keep], dim=1)
        x = self.dropout(x + self.positions[:, : x.shape[1]])
        for block in self.blocks:
            x = block(x, keep)
        hidden = torch.relu(self.proj_hidden(self.norm_out(x)[:, 0]))
        return self.proj_out(hidden)


class Block(nn.Module):
    """Their ``TransformerBlock``: pre-norm attention, then a pre-norm MLP, each added."""

    def __init__(self, config: LraTransformer.Config) -> None:
        super().__init__()
        c = config.channels_in
        self.norm1 = nn.LayerNorm(c, eps=config.eps)
        self.attn = SelfAttention(config)
        self.dropout = nn.Dropout(config.dropout)
        self.norm2 = nn.LayerNorm(c, eps=config.eps)
        self.mlp = Mlp(config)

    @override
    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """Return the block's output, ``[B, T, C]``; ``keep`` marks real tokens ``[B, T, 1]``."""
        x = self.dropout(self.attn(self.norm1(x), keep)) + x
        return x + self.mlp(self.norm2(x))


class SelfAttention(nn.Module):
    """Flax's ``SelfAttention`` as theirs calls it: no biases, padding-masked, weight dropout."""

    def __init__(self, config: LraTransformer.Config) -> None:
        super().__init__()
        c, h, d = config.channels_in, config.heads, config.channels_head
        self.heads, self.channels_head = h, d
        # pragma: no mutate[truthiness] start -- nn.Linear tests only the truth of bias.
        self.query = nn.Linear(c, h * d, bias=False)
        self.key = nn.Linear(c, h * d, bias=False)
        self.value = nn.Linear(c, h * d, bias=False)
        self.out = nn.Linear(h * d, c, bias=False)
        # pragma: no mutate end
        for projection in (self.query, self.key, self.value, self.out):
            nn.init.xavier_uniform_(projection.weight)
        self.dropout = nn.Dropout(config.dropout_attention)

    @override
    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        """Return the attention output, ``[B, T, C]``."""
        b, t, _ = x.shape
        q, k, v = (
            p(x).reshape(b, t, self.heads, self.channels_head).transpose(1, 2)
            for p in (self.query, self.key, self.value)
        )
        scores = (q / cast(float, self.channels_head**0.5)) @ k.transpose(-1, -2)
        pair = keep & keep.transpose(-1, -2)
        scores = scores + torch.where(pair[:, None], 0.0, MASKED)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        y = (weights @ v).transpose(1, 2).reshape(b, t, -1)
        return self.out(y)


class Mlp(nn.Module):
    """Their ``MlpBlock``: dense, tanh ``gelu``, dropout, dense, dropout."""

    def __init__(self, config: LraTransformer.Config) -> None:
        super().__init__()
        c, m = config.channels_in, config.channels_hidden
        self.proj_in = nn.Linear(c, m)
        self.proj_out = nn.Linear(m, c)
        for projection in (self.proj_in, self.proj_out):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.normal_(projection.get_parameter("bias"), std=1e-6)
        self.dropout = nn.Dropout(config.dropout)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the MLP's output, ``[..., C]``."""
        x = self.dropout(functional.gelu(self.proj_in(x), approximate="tanh"))
        return self.dropout(self.proj_out(x))


def lecun_linear(channels_in: int, channels_out: int) -> nn.Linear:
    """Flax's ``Dense`` with ``lecun_normal`` kernels and zero biases.

    Args:
      channels_in: Input width; the fan the deviation is computed from.
      channels_out: Output width.

    Returns:
      layer: Its weight a normal of std ``fan_in**-0.5 / TRUNCATED_STD``
        truncated at two of those deviations; its bias zero.

    """
    layer = nn.Linear(channels_in, channels_out)
    std = cast(float, channels_in**-0.5) / TRUNCATED_STD
    nn.init.trunc_normal_(layer.weight, std=std, a=-2 * std, b=2 * std)
    nn.init.zeros_(layer.get_parameter("bias"))
    return layer


def sinusoid(length: int, channels: int) -> Tensor:
    """Their ``sinusoidal_init`` table: numpy's float64, stored as float32.

    Args:
      length: Positions (their ``max_len``).
      channels: Width; even, as theirs requires.

    Returns:
      table: ``[1, length, channels]``.

    """
    position = torch.arange(length)[:, None]
    div_term = torch.exp(
        torch.arange(0, channels, 2, dtype=torch.float64)
        * -(math.log(10000.0) / channels),
    )
    table = torch.zeros(length, channels)
    table[:, 0::2] = torch.sin(position * div_term)
    table[:, 1::2] = torch.cos(position * div_term)
    return table[None]
