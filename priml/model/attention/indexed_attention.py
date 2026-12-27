"""Attention over the keys an indexer picks: whole blocks, scored, the best kept.

:class:`BlockSelector` scores each query against blocks of ``block_size``
consecutive keys, averaged, and keeps the ``budget // block_size`` best
complete blocks before it, plus the query's own unfinished block.
:class:`IndexedAttention` attends to those keys alone. Qwen4's sparse
attention, in Hugging Face's arithmetic; the selection has no gradient, so the
indexer is not trained through it.

References:
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
    ``Qwen4MoeTextQSAIndexer``, ``select_compression_indices``.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, field
from functools import partial
from typing import Self, cast, override

import itertools
import math

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE, rotated_head_major
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DenseLinearProjection,
    DepthIndex,
    HasDepthIndex,
    RotaryFactors,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNorm


def _rope() -> RoPE.Config:
    """Return Qwen4-35B-A3B's rotary: the first 64 of 256 channels, base 1e7."""
    rope = RoPE.Config()
    rope.channels_head = 64
    rope.frequencies = HuggingFaceFrequencies.Config(base=1e7)
    return rope


def _attention() -> GatedAttention.Config:
    """Return Qwen4-35B-A3B's gated attention: 16 query heads over 2 key heads."""
    attention = GatedAttention.Config()
    attention.num_heads = 16
    attention.num_heads_kv = 2
    attention.channels_head = 256
    attention.init_weight = partial(nn.init.normal_, std=0.02)
    attention.norm_qk = CenteredRMSNorm.Config()
    attention.rope = _rope()
    return attention


class BlockSelector(nn.Module):
    """Pick, per query, the keys of the best blocks before it and of its own block."""

    class Config(Fig["BlockSelector"], kw_only=False):
        channels_in: int = -1
        """Input channel width."""

        _: KW_ONLY

        num_heads: int = 4
        """Query heads the block scores sum over."""

        channels_head: int = 128
        """Width of each query head and of the one key head."""

        budget: int = 2048
        """Keys kept per query from complete blocks; a multiple of ``block_size``."""

        block_size: int = 4
        """Consecutive keys averaged into one scored block."""

        proj_qk: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """``channels_in -> (num_heads + 1) * channels_head``: queries, then the key."""

        norm_q: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Normalizes each query head."""

        norm_k: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Normalizes each averaged block key."""

        rope: Makeable[RotaryFactors] | None = field(default_factory=_rope)
        """Rotates each query at its position and each block key at its first."""

        @override
        def finalize(self) -> Self:
            propagate_attr(
                self.proj_qk,
                "channels_in",
                self.channels_in,
                protocol=ChannelsIn,
            )
            propagate_attr(
                self.proj_qk,
                "channels_out",
                (self.num_heads + 1) * self.channels_head,
                protocol=ChannelsOut,
            )
            for norm in (self.norm_q, self.norm_k):
                propagate_attr(
                    norm,
                    "channels_in",
                    self.channels_head,
                    protocol=ChannelsIn,
                )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Build the projection, norms and rotary.

        Raises:
          ValueError: ``budget`` is not a positive multiple of ``block_size``.

        """
        if (
            config.block_size < 1
            or config.budget < 1
            or config.budget % config.block_size
        ):
            raise ValueError(
                f"budget={config.budget} must be a positive multiple of "
                f"block_size={config.block_size}.",
            )
        super().__init__()
        self.num_heads = config.num_heads
        self.channels_head = config.channels_head
        self.budget = config.budget
        self.block_size = config.block_size
        self.proj_qk = config.proj_qk.make()
        self.norm_q = config.norm_q.make()
        self.norm_k = config.norm_k.make()
        self.rope = None if config.rope is None else config.rope.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (self.proj_qk, self.norm_q, self.norm_k):
            module.reset_parameters()

    @override
    def forward(self, x: Tensor, *, positions: Tensor, **kwargs: object) -> Tensor:
        """Return which keys each query attends to.

        Args:
          x: ``[batch, sequence, channels_in]``, one unpadded row per batch entry.
          positions: ``[sequence]`` text positions.
          **kwargs: Unused messages.

        Returns:
          selected: ``[batch, sequence, sequence]`` booleans, True where query
            ``i`` attends to key ``j``; only ``j <= i`` are ever selected.

        """
        del kwargs
        # Top-k indices carry no gradient, so nothing upstream would get one.
        with torch.no_grad():
            return self._selected(x, positions=positions)

    def _selected(self, x: Tensor, *, positions: Tensor) -> Tensor:
        batch, sequence = x.shape[0], x.shape[-2]
        size = self.block_size
        query, key = self.proj_qk(x).split(
            [self.num_heads * self.channels_head, self.channels_head],
            dim=-1,
        )
        query = self.norm_q(query.reshape(batch, sequence, -1, self.channels_head))
        blocks = math.ceil(sequence / size)
        # A block is averaged over its slots, an unfinished one's empty slots as 0:
        # never selected, it still sits at its column of the scores.
        keys = functional.pad(key, (0, 0, 0, blocks * size - sequence))
        key = self.norm_k(
            keys.unflatten(-2, (blocks, size)).float().mean(dim=-2).to(key.dtype),
        )
        if self.rope is not None:
            cos, sin = self.rope(positions)
            cos, sin = cos.to(x.dtype), sin.to(x.dtype)
            query = rotated_head_major(query, cos=cos, sin=sin)
            key = rotated_head_major(
                key.unsqueeze(-2),
                cos=cos[..., ::size, :, :],
                sin=sin[..., ::size, :, :],
            ).squeeze(-2)
        scores = torch.matmul(query.float(), key.transpose(-1, -2).float().unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / cast(float, self.channels_head**0.5)
        return self._selection(scores, sequence=sequence)

    def _selection(self, scores: Tensor, *, sequence: int) -> Tensor:
        """Turn ``[batch, sequence, blocks]`` scores into the selected keys."""
        size = self.block_size
        seen = torch.arange(1, sequence + 1, device=scores.device).unsqueeze(-1)
        complete = seen // size
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        scores = scores.masked_fill(candidates >= complete, float("-inf"))
        top, picked = scores.topk(min(self.budget // size, scores.shape[-1]), dim=-1)
        picked = picked.masked_fill(top == float("-inf"), -1)
        offsets = torch.arange(size, device=scores.device)
        keys = (picked.unsqueeze(-1) * size + offsets).flatten(-2).clamp_min(-1)
        # The query's own unfinished block, outside the budget.
        tail = complete * size + offsets[:-1]
        keys = torch.cat(
            (keys, tail.masked_fill(tail >= seen, -1).expand(*keys.shape[:-1], -1)),
            dim=-1,
        )
        valid = keys >= 0
        selected = torch.zeros(
            (*keys.shape[:-1], sequence + 1),
            dtype=torch.bool,
            device=scores.device,
        )
        selected.scatter_(-1, torch.where(valid, keys, sequence), True)
        return selected[..., :sequence]


class IndexedAttention(nn.Module):
    """Gated attention over only the keys a :class:`BlockSelector` picks.

    Each query attends to its picked keys, as an additive mask of 0 and the
    dtype's minimum hands them to ``attn``. Rows packed along the sequence by
    ``cu_seqlens`` are each selected and attended alone.
    """

    class Config(Fig["IndexedAttention"], kw_only=False):
        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        attn: GatedAttention.Config = field(default_factory=_attention)
        """The attention, handed the selection as its ``attn_mask``."""

        indexer: BlockSelector.Config = field(default_factory=BlockSelector.Config)
        """Picks each query's keys."""

        depth_index: DepthIndex = ()
        """Depth information for the attention's output projection."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            self.attn.channels_in = self.channels_in
            self.attn.channels_out = self.channels_out
            self.indexer.channels_in = self.channels_in
            propagate_attr(
                self.attn,
                "depth_index",
                self.depth_index,
                protocol=HasDepthIndex,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.attn = config.attn.make()
        self.indexer = config.indexer.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.attn.reset_parameters()
        self.indexer.reset_parameters()

    @override
    def forward(
        self,
        x: Tensor,
        *,
        positions: Tensor | None = None,
        cu_seqlens: Tensor | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Attend each query to its selected keys.

        Args:
          x: ``[batch, sequence, channels_in]``; with ``cu_seqlens``, one batch
            entry of rows packed along the sequence.
          positions: ``[sequence]`` text positions; each row's from 0 when absent.
          cu_seqlens: Row boundaries of a packed ``x``.
          **kwargs: Unused messages: the selection is the attention's whole mask.

        Returns:
          output: ``x``'s shape.

        Raises:
          ValueError: ``cu_seqlens`` packs more than one batch entry.

        """
        del kwargs
        if cu_seqlens is None:
            return self._attended(x, positions=positions)
        if x.shape[0] != 1:
            raise ValueError(
                f"cu_seqlens packs one row of rows; got x {tuple(x.shape)}.",
            )
        bounds = cast(Sequence[int], cu_seqlens.tolist())
        return torch.cat(
            [
                self._attended(
                    x[:, start:end],
                    positions=None if positions is None else positions[..., start:end],
                )
                for start, end in itertools.pairwise(bounds)
            ],
            dim=1,
        )

    def _attended(self, x: Tensor, *, positions: Tensor | None) -> Tensor:
        sequence = x.shape[-2]
        if positions is None:
            positions = torch.arange(sequence, device=x.device)
        positions = positions.reshape(sequence)
        selected = self.indexer(x, positions=positions)
        mask = torch.zeros(selected.shape, dtype=x.dtype, device=x.device).masked_fill(
            ~selected,
            torch.finfo(x.dtype).min,
        )
        # No cuDNN attention: it builds a graph per new row length, ~1.6 s each
        # (H200, torch 2.16, cuDNN 9.28), and rows rarely repeat a length. Only its
        # flag moves, so a caller's other choices (enable_determinism) stand.
        cudnn = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            return self.attn(x, positions=positions, attn_mask=mask.unsqueeze(1))
        finally:
            torch.backends.cuda.enable_cudnn_sdp(cudnn)
