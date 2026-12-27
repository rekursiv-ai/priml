"""Per-layer embedding (PLE): hashed token n-grams written into residual streams.

:class:`HashedNgramEmbedding` hashes each token's preceding bigram and trigram
(restarting after an end-of-text token and at each packed row) into heads of
one large table, each head its own prime-sized bucket range.
:class:`PerLayerEmbedding` projects those embeddings to a value and one key per
residual stream, gates the value per stream by its key against the normalized
stream, and adds a dilated causal convolution of the result. Qwen4's arithmetic,
in Hugging Face's order.

References:
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
    ``Qwen4MoeTextNGramEmbedding`` and ``Qwen4MoeTextPLELayer``.

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, field
from functools import partial
from typing import Final, Self, cast, override

import itertools
import math

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DenseLinearProjection,
    TensorModule,
    propagate_attr,
)
from priml.model.embedding import Embedding
from priml.model.init import InitFn
from priml.model.linear import Linear
from priml.model.norm import GroupedCenteredRMSNorm


MASK64: Final = (1 << 64) - 1
"""SplitMix64 works modulo 2^64."""


class HashedNgramEmbedding(nn.Module):
    """Embed each token's preceding n-grams, hashed into heads of one table.

    For order ``n`` in ``2..order`` the ids of the token and the ``n - 1``
    before it are multiplied by per-layer constants and XOR-ed; each of
    ``heads_per_order`` heads takes that hash modulo its own prime and offsets
    it into its range of the table. A token before the start of its segment --
    the row's start, or just after an end-of-text token -- reads as
    end-of-text. The heads' embeddings are concatenated.
    """

    class Config(Fig["HashedNgramEmbedding"], kw_only=False):
        channels_out: int = 2048
        """Concatenated width over every head."""

        _: KW_ONLY

        num_tokens: int = 248_320
        """The tokenizer's vocabulary, which bounds the hash multipliers."""

        order: int = 3
        """The longest n-gram; orders ``2..order`` are embedded."""

        heads_per_order: int = 8
        """Independently hashed heads for each order."""

        num_buckets: int = 10_000_000
        """Each head's prime bucket count is the next prime above this, in turn."""

        round_rows_to: int = 512
        """The table's row count is padded to a multiple of this."""

        seed: int = 1234
        """Seeds the hash multipliers."""

        layer: int = 0
        """Which PLE layer this is, among a model's: shifts its seed and primes."""

        eos: int = 248_044
        """The end-of-text token, after which an n-gram restarts."""

        table: Embedding.Config = field(
            default_factory=lambda: Embedding.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """The table; its rows and width follow from the heads."""

        table_shards: int = 128
        """Row chunks (``torch.chunk``) a Hugging Face checkpoint stores the table
        in; read by the weight maps alone."""

        offload_table: bool = False
        """Keep the table on the device and in the dtype ``table`` builds it with
        when the model moves: Qwen4's, 41 GB in bf16, stays in host memory while
        the rest runs on the GPU; each lookup crosses over."""

        @override
        def finalize(self) -> Self:
            heads = (self.order - 1) * self.heads_per_order
            self.table.channels_in = _padded_rows(self, heads=heads)
            self.table.channels_out = self.channels_out // heads
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Compute the multipliers and the heads' primes.

        Raises:
          ValueError: The heads do not divide the width, or no end-of-text token.

        """
        heads = (config.order - 1) * config.heads_per_order
        if config.order < 2 or heads < 1 or config.channels_out % heads:
            raise ValueError(
                f"{heads} heads must divide channels_out={config.channels_out}.",
            )
        if config.eos < 0:
            raise ValueError("eos must name the end-of-text token.")
        super().__init__()
        self.order = config.order
        self.heads_per_order = config.heads_per_order
        self.eos = config.eos
        self.offload_table = config.offload_table
        sizes = _head_sizes(config, heads=heads)
        self.layer_multipliers = nn.Buffer(_multipliers(config))
        self.head_sizes = nn.Buffer(torch.tensor(sizes, dtype=torch.long))
        self.head_offsets = nn.Buffer(
            torch.tensor([0, *itertools.accumulate(sizes)][:-1], dtype=torch.long),
        )
        self.table = config.table.make()

    def reset_parameters(self) -> None:
        """Initialize the table in place."""
        self.table.reset_parameters()

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        if not self.offload_table:
            return super()._apply(fn, recurse)
        # ``Module.to`` and its kin reach every child through ``_apply``.
        table = self._modules.pop("table")
        try:
            return super()._apply(fn, recurse)
        finally:
            self._modules["table"] = table

    @override
    def forward(
        self,
        tokens: Tensor,
        *,
        cu_seqlens: Tensor | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Return each token's n-gram embedding.

        Args:
          tokens: ``[batch, sequence]`` ids.
          cu_seqlens: Boundaries of rows packed along the sequence; each restarts.
          **kwargs: Unused messages.

        Returns:
          embedding: ``[batch, sequence, channels_out]``, on ``tokens``' device.

        """
        del kwargs
        if cu_seqlens is None:
            ids = self._ids(tokens.long())
        else:
            bounds = cast(Sequence[int], cu_seqlens.tolist())
            ids = torch.cat(
                [
                    self._ids(tokens[..., start:end].long())
                    for start, end in itertools.pairwise(bounds)
                ],
                dim=-2,
            )
        # The table may live elsewhere (host memory, too large for the device).
        device = self.table.weight.device
        return self.table(ids.to(device)).to(tokens.device).flatten(-2)

    def _ids(self, tokens: Tensor) -> Tensor:
        """Return each token's bucket per head, ``[batch, sequence, heads]``."""
        # Hugging Face prepends ``order - 1`` end-of-text tokens for its decode
        # cache; a shift past the row's start reads end-of-text without them.
        shifted = [self._shifted(tokens, shift) for shift in range(self.order)]
        blocks: list[Tensor] = []
        for order in range(2, self.order + 1):
            start = (order - 2) * self.heads_per_order
            heads = slice(start, start + self.heads_per_order)
            mixed = shifted[0] * self.layer_multipliers[0]
            for position in range(1, order):
                mixed = torch.bitwise_xor(
                    mixed,
                    shifted[position] * self.layer_multipliers[position],
                )
            ids = torch.remainder(mixed.unsqueeze(-1), self.head_sizes[heads])
            blocks.append(ids + self.head_offsets[heads])
        return torch.cat(blocks, dim=-1)

    def _shifted(self, tokens: Tensor, shift: int) -> Tensor:
        """Return the token ``shift`` back, end-of-text where that leaves the segment."""
        if shift == 0:
            return tokens
        batch, sequence = tokens.shape
        positions = torch.arange(sequence, device=tokens.device, dtype=torch.long)
        ends = torch.where(tokens == self.eos, positions, -1)
        last_end = torch.cummax(ends, dim=1).values
        before = torch.cat([ends.new_full((batch, 1), -1), last_end[:, :-1]], dim=1)
        in_segment = positions.unsqueeze(0) - (before + 1)
        source = positions - shift
        gathered = tokens.gather(
            dim=1,
            index=source.clamp_min(0).unsqueeze(0).expand(batch, -1),
        )
        # A segment starts at or after 0, so this also keeps ``source`` in the row.
        valid = in_segment >= shift
        return torch.where(valid, gathered, tokens.new_full((), self.eos))


class PerLayerEmbedding(nn.Module):
    """Add hashed n-gram features to every residual stream, gated per stream.

    ``value = proj_value(e)`` is added to stream ``s`` scaled by
    ``sigmoid(g_s)``, where ``g_s`` is the signed square root of the scaled dot
    product of ``norm_key(proj_key(e))_s`` and ``norm_query(x)_s``; a dilated
    depthwise causal convolution of the normalized result is added on top.
    """

    class Config(Fig["PerLayerEmbedding"], kw_only=False):
        channels_in: int = -1
        """One stream's width, the model width."""

        _: KW_ONLY

        num_streams: int = 4
        """Residual streams written to."""

        ngram: HashedNgramEmbedding.Config = field(
            default_factory=HashedNgramEmbedding.Config,
        )
        """The n-gram embeddings the features are read from."""

        proj_key: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """N-gram embedding -> one key per stream."""

        proj_value: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """N-gram embedding -> the value every stream is written."""

        norm_key: Makeable[TensorModule] = field(
            default_factory=GroupedCenteredRMSNorm.Config,
        )
        """Normalizes each stream's key."""

        norm_query: Makeable[TensorModule] = field(
            default_factory=GroupedCenteredRMSNorm.Config,
        )
        """Normalizes each stream, the gate's query."""

        norm_conv: Makeable[TensorModule] = field(
            default_factory=GroupedCenteredRMSNorm.Config,
        )
        """Normalizes each stream's gated value before the convolution."""

        conv_kernel_size: int = 4
        """Taps of the depthwise causal convolution."""

        conv_dilation: int = 3
        """Spacing of its taps: an n-gram's length."""

        init_conv_weight: InitFn = nn.init.zeros_
        """The convolution's initializer; zeros start it as the identity's add."""

        @override
        def finalize(self) -> Self:
            width = self.num_streams * self.channels_in
            embedding = self.ngram.channels_out
            for projection, channels_out in (
                (self.proj_key, width),
                (self.proj_value, self.channels_in),
            ):
                propagate_attr(
                    projection,
                    "channels_in",
                    embedding,
                    protocol=ChannelsIn,
                )
                propagate_attr(
                    projection,
                    "channels_out",
                    channels_out,
                    protocol=ChannelsOut,
                )
            for norm in (self.norm_key, self.norm_query, self.norm_conv):
                propagate_attr(norm, "channels_in", width, protocol=ChannelsIn)
                if isinstance(norm, GroupedCenteredRMSNorm.Config):
                    norm.group_size = self.channels_in
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.num_streams = config.num_streams
        self.channels_in = config.channels_in
        self.conv_dilation = config.conv_dilation
        self._init_conv_weight = config.init_conv_weight
        width = config.num_streams * config.channels_in
        self.ngram = config.ngram.make()
        self.proj_key = config.proj_key.make()
        self.proj_value = config.proj_value.make()
        self.norm_key = config.norm_key.make()
        self.norm_query = config.norm_query.make()
        self.norm_conv = config.norm_conv.make()
        self.conv_weight = nn.Parameter(torch.empty(width, 1, config.conv_kernel_size))
        self._init_conv_weight(self.conv_weight)

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        for module in (
            self.ngram,
            self.proj_key,
            self.proj_value,
            self.norm_key,
            self.norm_query,
            self.norm_conv,
        ):
            module.reset_parameters()
        with torch.no_grad():
            self._init_conv_weight(self.conv_weight)

    @override
    def forward(
        self,
        x: Tensor,
        *,
        input_ids: Tensor,
        cu_seqlens: Tensor | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Return what to add to the streams ``x``.

        Args:
          x: The streams, ``[batch, sequence, num_streams * channels_in]``.
          input_ids: ``[batch, sequence]`` token ids.
          cu_seqlens: Boundaries of rows packed along the sequence; each restarts.
          **kwargs: Unused messages.

        Returns:
          added: ``x``'s shape.

        """
        del kwargs
        embedding = self.ngram(input_ids, cu_seqlens=cu_seqlens)
        streams = (self.num_streams, self.channels_in)
        key = self.norm_key(self.proj_key(embedding)).unflatten(-1, streams)
        value = self.proj_value(embedding)
        query = self.norm_query(x).unflatten(-1, streams)
        gate = (key * query).sum(dim=-1, keepdim=True) / cast(
            float,
            self.channels_in**0.5,
        )
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        normed = self.norm_conv(gated.flatten(-2))
        gated = gated.flatten(-2)
        if cu_seqlens is None:
            return gated + self._convolved(normed)
        bounds = cast(Sequence[int], cu_seqlens.tolist())
        return gated + torch.cat(
            [
                self._convolved(normed[:, start:end])
                for start, end in itertools.pairwise(bounds)
            ],
            dim=1,
        )

    def _convolved(self, x: Tensor) -> Tensor:
        """Depthwise causal convolution over the sequence, then SiLU."""
        sequence = x.shape[-2]
        output = functional.conv1d(
            x.transpose(1, 2).to(self.conv_weight.dtype),
            weight=self.conv_weight,
            padding=(self.conv_weight.shape[-1] - 1) * self.conv_dilation,
            groups=x.shape[-1],
            dilation=self.conv_dilation,
        )[:, :, :sequence]
        return functional.silu(output).to(x.dtype).transpose(1, 2)


def _splitmix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
    return (value ^ (value >> 31)) & MASK64


def _multipliers(config: HashedNgramEmbedding.Config) -> Tensor:
    """Return the odd per-position hash multipliers of this PLE layer."""
    bound = max(1, ((1 << 63) - 1) // max(config.num_tokens, 1) // 2)
    seed = config.seed + 10_007 * config.layer
    return torch.tensor(
        [
            2
            * (_splitmix64((seed + 0x9E3779B97F4A7C15 * (index + 1)) & MASK64) % bound)
            + 1
            for index in range(config.order)
        ],
        dtype=torch.long,
    )


def _head_sizes(config: HashedNgramEmbedding.Config, *, heads: int) -> list[int]:
    """Return each head's prime bucket count: the primes after ``num_buckets``, in turn."""
    sizes: list[int] = []
    prime = config.num_buckets - 1
    # The layer's heads take the primes after the earlier layers' heads.
    for _ in range(config.layer * heads):
        prime = _next_prime(prime)
    for _ in range(heads):
        prime = _next_prime(prime)
        sizes.append(prime)
    return sizes


def _padded_rows(config: HashedNgramEmbedding.Config, *, heads: int) -> int:
    rows = sum(_head_sizes(config, heads=heads))
    return math.ceil(rows / config.round_rows_to) * config.round_rows_to


def _next_prime(value: int) -> int:
    value += 1
    while not _is_prime(value):
        value += 1
    return value


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))
