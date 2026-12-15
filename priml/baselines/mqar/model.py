"""Zoology's ``LanguageModel`` with ``TransformerBlock`` blocks, as its paper runs it.

A port of HazyResearch/zoology ``zoology/model.py`` (``TokenEmbeddings``,
``_init_weights``, ``TransformerBlock``, ``LMBackbone``, ``LanguageModel``)
and ``zoology/mixers/attention.py`` (``SelfAttention``, ``MHA``) at commit
1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb (Apache-2.0,
https://github.com/HazyResearch/zoology). Each class names the one it ports;
``scripts/zoology_parity.py`` compares the two bit for bit.

Ported for the ``TransformerBlock`` model with learnable, tied word
embeddings and their default initialization: what their paper's attention
runs use. Their Mamba blocks, frozen or spherical embeddings, embedding
projection, and vocabulary padding are not.

Construction, registration, and nesting follow theirs on purpose. Every
``nn.Linear`` and ``nn.Embedding`` draws its default initialization when
built, and ``init_weights`` then redraws through ``Module.apply`` twice (once
from the backbone, once from the whole model), each ancestor redrawing every
residual projection beneath it; another order or nesting would hand each draw
a different generator state.
"""

from __future__ import annotations

from dataclasses import field
from functools import partial
from typing import Self, cast, override

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import numpy as np
import torch

from priml.model.custom_types import ChannelsIn, propagate_attr
from priml.model.special import Identity


class SelfAttention(nn.Module):
    """Their ``SelfAttention``: causal softmax by einsum, an additive -1e4 mask."""

    class Config(Fig["SelfAttention"]):
        """Dropout."""

        dropout: float = 0.0
        """Dropout on the attention weights in training (``attention_dropout``)."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.dropout = config.dropout

    @override
    def forward(self, qkv: Tensor) -> Tensor:
        """Return each head's output, ``[B, S, H, D]``, for ``qkv`` ``[B, S, 3, H, D]``."""
        seq_len = qkv.shape[1]
        q, k, v = qkv.unbind(dim=2)
        # Theirs is ``math.sqrt``, correctly rounded like ``np.sqrt`` (equal at
        # every integer to 10**6, measured); ``** 0.5`` differs at 891 of them.
        scale = 1.0 / float(cast(np.float64, np.sqrt(q.shape[-1])))
        scores = torch.einsum("bthd,bshd->bhts", q, k * scale)
        mask = torch.triu(
            torch.full((seq_len, seq_len), -10000.0, device=scores.device),
            1,
        )
        scores = scores + mask.to(dtype=scores.dtype)
        attention = torch.softmax(scores, dim=-1, dtype=v.dtype)
        # ``functional.dropout`` is called in eval too, with rate 0, as theirs is.
        dropped = functional.dropout(attention, self.dropout if self.training else 0.0)
        return torch.einsum("bhts,bshd->bthd", dropped, v)


class Mha(nn.Module):
    """Their ``MHA``: fused q/k/v with bias, :class:`SelfAttention`, an output projection."""

    class Config(Fig["Mha"]):
        """Width, heads, the q/k/v bias, and dropout."""

        channels_in: int = -1
        """Width (``d_model``); -1 takes the block's."""

        num_heads: int = 1
        """Heads (``num_heads``); must divide the width."""

        bias: bool = True
        """Whether the fused q/k/v projection has a bias (``bias``)."""

        dropout: float = 0.0
        """Dropout on the attention weights (``dropout``)."""

    def __init__(self, config: Config) -> None:
        if config.channels_in % config.num_heads:
            raise ValueError(
                f"{config.num_heads} heads do not divide width {config.channels_in}.",
            )
        super().__init__()
        c = config.channels_in
        self.channels_head = c // config.num_heads
        self.proj_qkv = nn.Linear(c, 3 * c, bias=config.bias)
        self.attend = SelfAttention.Config(dropout=config.dropout).make()
        self.proj_out = nn.Linear(c, c)

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return the attention output, ``[B, T, C]``."""
        qkv = self.proj_qkv(x)
        qkv = qkv.view(*qkv.shape[:-1], 3, -1, self.channels_head)
        context = self.attend(qkv)
        return self.proj_out(context.reshape(*context.shape[:-2], -1))


class DropPath(nn.Module):
    """torchvision's ``StochasticDepth`` in ``row`` mode: drop whole examples."""

    def __init__(self, rate: float) -> None:
        if rate < 0.0 or rate > 1.0:
            raise ValueError(f"drop_path {rate} must be in [0, 1].")
        super().__init__()
        self.rate = rate

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Return ``x``, each example zeroed with probability ``rate`` in training."""
        if not self.training or self.rate == 0.0:
            return x
        survival = 1.0 - self.rate
        noise = torch.empty(
            [x.shape[0]] + [1] * (x.ndim - 1),
            dtype=x.dtype,
            device=x.device,
        )
        noise = noise.bernoulli_(survival)
        if survival > 0.0:
            noise.div_(survival)
        return x * noise


class Block(nn.Module):
    """Their ``TransformerBlock``: dropout into the residual, norm, mixer; twice.

    It returns the stream after its state mixer and the residual it carries,
    as theirs does; the backbone adds the last block's output to that residual.
    """

    class Config(Fig["Block"]):
        """Width, position in the stack, dropouts, and the two mixers."""

        channels_in: int = -1
        """Width (``d_model``); -1 takes the model's."""

        depth: int = -1
        """This block's index in the stack; the first drops its input at
        ``dropout_embed``, every other at ``dropout_resid``."""

        dropout_embed: float = -1.0
        """Dropout on the first block's input (``embed_dropout``); -1 takes the model's."""

        dropout_resid: float = -1.0
        """Dropout on every other residual update (``resid_dropout``); -1 takes the model's."""

        drop_path: float = -1.0
        """Per-example drop rate of each residual update (``drop_path``); -1 takes the model's."""

        mixer: Makeable[nn.Module] = field(default_factory=Mha.Config)
        """Sequence mixer (``sequence_mixer``)."""

        ffn: Makeable[nn.Module] = field(default_factory=Identity.Config)
        """State mixer (``state_mixer``); the paper's attention runs use none."""

        @override
        def finalize(self) -> Self:
            propagate_attr(
                self.mixer,
                "channels_in",
                self.channels_in,
                protocol=ChannelsIn,
            )
            propagate_attr(
                self.ffn,
                "channels_in",
                self.channels_in,
                protocol=ChannelsIn,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        c = config.channels_in
        self.mixer = config.mixer.make()
        self.ffn = config.ffn.make()
        self.dropout1 = nn.Dropout(
            config.dropout_embed if config.depth == 0 else config.dropout_resid,
        )
        self.drop_path1 = DropPath(config.drop_path)
        self.norm1 = nn.LayerNorm(c)
        self.dropout2 = nn.Dropout(config.dropout_resid)
        self.drop_path2 = DropPath(config.drop_path)
        self.norm2 = nn.LayerNorm(c)

    @override
    def forward(self, x: Tensor, residual: Tensor | None) -> tuple[Tensor, Tensor]:
        """Return the state mixer's output and the residual, both ``[B, T, C]``."""
        dropped = self.drop_path1(self.dropout1(x))
        residual = dropped if residual is None else dropped + residual
        x = cast(
            Tensor,
            self.mixer(self.norm1(residual.to(dtype=self.norm1.weight.dtype))),
        )
        dropped = self.drop_path2(self.dropout2(x))
        residual = dropped + residual
        x = cast(
            Tensor,
            self.ffn(self.norm2(residual.to(dtype=self.norm2.weight.dtype))),
        )
        return x, residual


class TokenEmbeddings(nn.Module):
    """Their ``TokenEmbeddings``: a token table plus, when sized, a position table."""

    def __init__(self, *, vocab_size: int, channels: int, max_seq_len: int) -> None:
        super().__init__()
        self.word = nn.Embedding(vocab_size, channels)
        self.positions = (
            nn.Embedding(max_seq_len, channels) if max_seq_len > 0 else None
        )

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Return each token's embedding plus its position's, ``[B, T, C]``."""
        embeddings = self.word(media)
        if self.positions is None:
            return embeddings
        positions = torch.arange(media.shape[1], dtype=torch.long, device=media.device)
        return embeddings + self.positions(positions)


class Backbone(nn.Module):
    """Their ``LMBackbone``: embeddings, blocks, a last residual sum, a final norm."""

    def __init__(self, config: ZoologyLm.Config) -> None:
        super().__init__()
        self.embed = TokenEmbeddings(
            vocab_size=config.vocab_size,
            channels=config.channels_in,
            max_seq_len=config.max_seq_len,
        )
        self.blocks = nn.ModuleList()
        for depth in range(config.num_layers):
            block = config.block.copy_tree()
            block.depth = depth
            self.blocks.append(block.make())
        self.dropout_out = nn.Dropout(config.dropout_resid)
        self.norm_out = nn.LayerNorm(config.channels_in, eps=config.eps)
        self.apply(partial(init_weights, num_layers=config.num_layers))

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Return the normalized stream, ``[B, T, C]``."""
        x = self.embed(media)
        residual: Tensor | None = None
        for block in self.blocks:
            x, residual = cast(tuple[Tensor, Tensor], block(x, residual))
        dropped = self.dropout_out(x)
        residual = dropped if residual is None else dropped + residual
        return self.norm_out(residual.to(dtype=self.norm_out.weight.dtype))


class ZoologyLm(nn.Module):
    """Their ``LanguageModel``: the backbone, then a head tied to the token table."""

    class Config(Fig["ZoologyLm"]):
        """Vocabulary, positions, width, depth, dropouts, and the block template."""

        vocab_size: int = 8192
        """Tokens (``vocab_size``)."""

        max_seq_len: int = 64
        """Positions in the position table; 0 builds none (``max_position_embeddings``)."""

        channels_in: int = 128
        """Width (``d_model``)."""

        num_layers: int = 2
        """Blocks (``n_layers``)."""

        dropout_embed: float = 0.1
        """Dropout on the first block's input (``embed_dropout``)."""

        dropout_resid: float = 0.0
        """Dropout on every later residual update and the last (``resid_dropout``)."""

        drop_path: float = 0.0
        """Per-example drop rate of each residual update (``drop_path``)."""

        eps: float = 1e-5
        """Epsilon of the final norm (``layer_norm_epsilon``)."""

        block: Block.Config = field(default_factory=Block.Config)
        """Template every one of ``num_layers`` blocks is built from."""

        @override
        def finalize(self) -> Self:
            block = self.block
            if block.channels_in == -1:
                block.channels_in = self.channels_in
            if block.dropout_embed == -1.0:
                block.dropout_embed = self.dropout_embed
            if block.dropout_resid == -1.0:
                block.dropout_resid = self.dropout_resid
            if block.drop_path == -1.0:
                block.drop_path = self.drop_path
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.backbone = Backbone(config)
        self.lm_head = nn.Linear(
            config.channels_in,
            config.vocab_size,
            bias=False,
        )  # pragma: no mutate -- None is falsy: no bias either way.
        self.apply(partial(init_weights, num_layers=config.num_layers))
        self.lm_head.weight = self.backbone.embed.word.weight

    @override
    def forward(self, media: Tensor) -> Tensor:
        """Return next-token logits, ``[B, T, V]``, for ids ``[B, T]``."""
        return self.lm_head(self.backbone(media))


def init_weights(module: nn.Module, *, num_layers: int, std: float = 0.02) -> None:
    """Their ``_init_weights`` for a ``TransformerBlock`` model, on one module.

    Redraws a linear layer's weight and zeroes its bias, redraws an embedding,
    then redraws every attention output projection BENEATH ``module`` at the
    GPT-2 residual scale; their name test (``"out_proj.weight" in name``)
    matches what is named ``proj_out.weight`` here, and nothing else.

    Args:
      module: The module ``Module.apply`` visits.
      num_layers: Blocks in the stack (``n_layers``).
      std: Standard deviation of every draw but the residual ones
        (``initializer_range``).

    """
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=std)
    for name, parameter in module.named_parameters():
        if name.endswith("proj_out.weight"):
            # ``np.sqrt``, not ``** 0.5``: see SelfAttention.forward.
            residual = std / float(cast(np.float64, np.sqrt(2 * num_layers)))
            nn.init.normal_(parameter, std=residual)
