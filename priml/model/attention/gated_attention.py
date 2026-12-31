"""Gated grouped-query attention with native projections and explicit cache state."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from typing import TYPE_CHECKING, Self, override

import math

from configgle import Fig, Makeable
from torch import Tensor, nn

import torch

from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.kvcache import KVCache
from priml.model.attention.rope import rotate_activation_dtype
from priml.model.custom_types import (
    AttentionKernel,
    ChannelsIn,
    ChannelsOut,
    Compiler,
    DenseLinearProjection,
    DepthIndex,
    HasResetParameters,
    KeyValueStore,
    LayerCache,
    RotaryFactors,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.init import InitFn, kaiming_uniform
from priml.model.legacy_keys import absorb_legacy_keys
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNorm


if TYPE_CHECKING:
    from collections.abc import Callable


class GatedAttention(nn.Module):
    """Apply sigmoid output gating before the output projection."""

    class Config(Fig["GatedAttention"]):
        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        num_heads: int = 16
        """Query and gate head count."""

        num_heads_kv: int = 4
        """Key and value head count."""

        channels_head: int = 256
        """Width of each attention head."""

        bias: bool = False
        """Include bias in the projections an empty slot builds."""

        dropout: float = 0.0
        """Attention dropout during training."""

        window: int = -1
        """Previous keys each query reaches, plus itself; -1 for all."""

        scale_q: float = 1.0
        """Multiplies the normalized queries, so logits of unit-length heads can grow."""

        norm_qk: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Independent per-head query and key normalization."""

        rope: Makeable[RotaryFactors] | None = None
        """Rotary factors; their width determines the rotated prefix."""

        attn_kernel: Makeable[AttentionKernel] = field(default_factory=SdpaNaive.Config)
        """Kernel applied before sigmoid gating and the output projection."""

        compiler: Compiler | None = None
        """Compiles what runs before the kernel (q/k norms, rotation, cache write)
        and the gate after it, each into one function; None runs them eagerly. A
        cache that counts in Python, as ``KVCache`` does, recompiles every step."""

        proj_q: Makeable[DenseLinearProjection] | None = None
        """Optional query-and-gate projection; its config owns initialization."""

        proj_k: Makeable[DenseLinearProjection] | None = None
        """Optional key projection; its config owns initialization."""

        proj_v: Makeable[DenseLinearProjection] | None = None
        """Optional value projection; its config owns initialization."""

        proj_gate: Makeable[DenseLinearProjection] | None = None
        """Optional gate projection; None takes the gate from the queries' projection,
        interleaved with them head by head."""

        proj_qkv: Makeable[DenseLinearProjection] | None = None
        """Optional projection to all of ``proj_q``, ``proj_k`` and ``proj_v``, in their
        place, so a forward multiplies once; its config owns initialization."""

        proj_out: Makeable[DenseLinearProjection] | None = None
        """Optional output projection; its config owns initialization."""

        init_weight: InitFn = kaiming_uniform
        """Projection initializer."""

        depth_index: DepthIndex = ()
        """Depth information for the output projection initializer."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            if isinstance(self.norm_qk, ChannelsIn) and self.norm_qk.channels_in == -1:
                self.norm_qk.channels_in = self.channels_head
            # The heads fix every projection's widths; an injected one takes them.
            inner = self.num_heads * self.channels_head
            kv = self.num_heads_kv * self.channels_head
            q = inner if self.proj_gate else 2 * inner
            for projection, channels_in, channels_out in (
                (self.proj_q, self.channels_in, q),
                (self.proj_gate, self.channels_in, inner),
                (self.proj_k, self.channels_in, kv),
                (self.proj_v, self.channels_in, kv),
                (self.proj_qkv, self.channels_in, q + 2 * kv),
                (self.proj_out, inner, self.channels_out),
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
        if min(config.num_heads, config.num_heads_kv, config.channels_head) <= 0:
            raise ValueError("Attention head counts and widths must be positive.")
        if config.num_heads % config.num_heads_kv:
            raise ValueError("Query heads must be divisible by key/value heads.")
        if (
            not math.isfinite(config.dropout)
            or config.dropout < 0
            or config.dropout > 1
        ):
            raise ValueError("dropout must be finite and in [0, 1].")
        self.num_heads = config.num_heads
        self.num_heads_kv = config.num_heads_kv
        self.channels_head = config.channels_head
        self.depth_index = config.depth_index
        self.dropout = config.dropout
        self.window = config.window
        self.scale_q = config.scale_q
        inner = config.num_heads * config.channels_head
        kv = config.num_heads_kv * config.channels_head
        if config.proj_qkv and (config.proj_q or config.proj_k or config.proj_v):
            raise ValueError("proj_qkv takes the place of proj_q, proj_k and proj_v.")
        self.proj_qkv: DenseLinearProjection | None = (
            config.proj_qkv.make() if config.proj_qkv else None
        )
        if isinstance(self.proj_qkv, Linear):
            # The queries' rows hold the gate's too, unless ``proj_gate`` does.
            q = inner if config.proj_gate else 2 * inner
            self.proj_qkv.output_sizes = [q, kv, kv]
        if self.proj_qkv is None:
            self.proj_q: DenseLinearProjection = (
                config.proj_q
                or _projection(inner if config.proj_gate else 2 * inner, config=config)
            ).make()
            self.proj_k: DenseLinearProjection = (
                config.proj_k or _projection(kv, config=config)
            ).make()
            self.proj_v: DenseLinearProjection = (
                config.proj_v or _projection(kv, config=config)
            ).make()
        self.proj_gate: DenseLinearProjection | None = (
            config.proj_gate.make() if config.proj_gate else None
        )
        proj_out = Linear.Config()
        proj_out.channels_in = config.num_heads * config.channels_head
        proj_out.channels_out = config.channels_out
        proj_out.bias = config.bias
        proj_out.init_weight = config.init_weight
        proj_out.depth_index = config.depth_index
        self.proj_out: DenseLinearProjection = (config.proj_out or proj_out).make()
        self.norm_q = config.norm_qk.make()
        self.norm_k = config.norm_qk.make()
        self.rope = config.rope.make() if config.rope is not None else None
        absorb_legacy_keys(
            self,
            {
                "q_proj": "proj_q",
                "k_proj": "proj_k",
                "v_proj": "proj_v",
                "out_proj": "proj_out",
            },
        )
        self.attn_kernel = config.attn_kernel.make()
        self._prepare: Callable[
            [
                GatedAttention,
                tuple[Tensor, Tensor, Tensor, Tensor | None],
                Tensor | None,
                KeyValueStore | None,
            ],
            tuple[Tensor, Tensor, Tensor, Tensor],
        ] = _prepare if config.compiler is None else config.compiler(_prepare)
        self._gate: Callable[[Tensor, Tensor], Tensor] = (
            _gate if config.compiler is None else config.compiler(_gate)
        )

    def reset_parameters(self) -> None:
        """Reset projection and normalization parameters."""
        inputs = (
            (self.proj_q, self.proj_k, self.proj_v)
            if self.proj_qkv is None
            else (self.proj_qkv,)
        )
        gates = () if self.proj_gate is None else (self.proj_gate,)
        for module in (*inputs, *gates, self.proj_out, self.norm_q, self.norm_k):
            module.reset_parameters()
        if isinstance(self.rope, HasResetParameters):
            self.rope.reset_parameters()

    def alloc_kv_cache(
        self,
        *,
        batch: int | tuple[int, ...],
        max_seq: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        """Allocate an empty cache on the projection's device and dtype.

        Args:
          batch: Batch size or shape tuple.
          max_seq: Maximum number of cached tokens.
          device: Cache placement; defaults to the device of the queries' projection.
          dtype: Cache dtype; defaults to its dtype.

        Returns:
          cache: Empty key/value cache sized for this attention module.

        """
        weight = (self.proj_q if self.proj_qkv is None else self.proj_qkv).weight
        return KVCache.alloc(
            batch=batch,
            num_heads=self.num_heads_kv,
            max_seq=max_seq,
            channels_head=self.channels_head,
            device=weight.device if device is None else device,
            dtype=weight.dtype if dtype is None else dtype,
        )

    @override
    def forward(
        self,
        x: Tensor,
        *,
        cache: LayerCache | None = None,
        positions: Tensor | None = None,
        attn_mask: Tensor | None = None,
        window: int | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Attend causally, gating each value channel before projecting out.

        Args:
          x: Hidden states shaped [batch, sequence, channels].
          cache: Optional preallocated cache, updated in place without eviction.
          positions: Text positions as ``[sequence]`` or
            ``[batch..., sequence, 1]``. The axis-last form must match x's
            batch and sequence axes; multiple position axes are unsupported.
          attn_mask: Optional additive mask broadcastable to [batch, heads, Q, K].
          window: Previous keys each query reaches, plus itself, -1 for all; None
            uses the configured window.
          **kwargs: Messages for the injected attention kernel.

        Returns:
          output: Gated attention outputs with the input's batch and sequence axes.

        """
        window = self.window if window is None else window
        state = None if cache is None else cache[self.depth_index]
        if state is not None:
            assert isinstance(state, KeyValueStore)
        if isinstance(state, KVCache):
            _validate_cache_geometry(
                state,
                x=x,
                num_heads_kv=self.num_heads_kv,
                channels_head=self.channels_head,
            )
            if state.seen + x.shape[-2] > state.max_seq:
                raise ValueError("The full-attention cache capacity would be exceeded.")
        kwargs.pop("is_causal", None)
        if self.rope is not None:
            if positions is None:
                if state is not None and not isinstance(state, KVCache):
                    raise ValueError(
                        "Only a dense KVCache counts positions; pass positions "
                        "with any other cache.",
                    )
                offset = 0 if state is None else state.seen
                positions = torch.arange(offset, offset + x.shape[-2], device=x.device)
            elif not _is_text_positions(positions, x=x):
                raise ValueError(
                    "positions must be a text layout of [sequence] or "
                    "[batch..., sequence, 1].",
                )
        q, k, v, gate = self._prepare(self, self._inputs(x), positions, state)
        # A page pool's keys are every sequence's; its kernel reads the page table,
        # groups the heads, masks causally and windows itself, and refuses a mask.
        if state is not None and not isinstance(state, KVCache):
            output = self.attn_kernel(
                q,
                k,
                v,
                is_causal=True,
                attn_mask=attn_mask,
                dropout_p=self.dropout if self.training else 0.0,
                window=window,
                **kwargs,
            )
            return self.proj_out(self._gate(output, gate))
        # Grouped heads go to the kernel as they are; it groups them head-major, as
        # Hugging Face's ``repeat_kv`` does. A copy here, sequence-major, made a CPU
        # matmul's query gradient differ from the reference's in the last bit.
        if attn_mask is not None:
            # Mixing -inf into Qwen's finite mask changes fully masked rows,
            # breaking exact Hugging Face parity. Apply its finite causal bias here.
            attn_mask = _causal_bias(q, k, dtype=x.dtype, window=window) + attn_mask
        output = self.attn_kernel(
            q,
            k,
            v,
            # Without a mask the kernel applies causality and the window itself, within
            # each segment too, where a mask over the whole row would refuse segments.
            is_causal=attn_mask is None,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            window=window,
            **kwargs,
        )
        return self.proj_out(self._gate(output.contiguous(), gate))

    def _inputs(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Project x to its queries, keys, values and gate; None where q holds the gate."""
        if self.proj_qkv is None:
            q, k, v = self.proj_q(x), self.proj_k(x), self.proj_v(x)
            return q, k, v, None if self.proj_gate is None else self.proj_gate(x)
        qkv = self.proj_qkv(x)
        kv = self.num_heads_kv * self.channels_head
        width = qkv.shape[-1]
        q, k, v = qkv.tensor_split([width - 2 * kv, width - kv], dim=-1)
        return q, k, v, None if self.proj_gate is None else self.proj_gate(x)


def _projection(channels_out: int, *, config: GatedAttention.Config) -> Linear.Config:
    """Return the default input projection an empty slot builds."""
    projection = Linear.Config()
    projection.channels_in = config.channels_in
    projection.channels_out = channels_out
    projection.bias = config.bias
    projection.init_weight = config.init_weight
    return projection


def _prepare(
    attn: GatedAttention,
    heads: tuple[Tensor, Tensor, Tensor, Tensor | None],
    positions: Tensor | None,
    state: KeyValueStore | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Split off the gate, normalize and rotate q and k, and store k and v."""
    q, k, v, gate = heads
    width = attn.channels_head
    if gate is None:
        q, gate = q.reshape(*q.shape[:-1], -1, 2 * width).chunk(2, dim=-1)
    else:
        q, gate = (t.reshape(*t.shape[:-1], -1, width) for t in (q, gate))
    q = attn.norm_q(q)
    if attn.scale_q != 1:
        q = q * attn.scale_q
    k = attn.norm_k(k.reshape(*k.shape[:-1], -1, width))
    v = v.reshape(*v.shape[:-1], -1, width)
    if attn.rope is not None:
        assert isinstance(positions, Tensor)
        cos, sin = attn.rope(positions)
        q, k = rotate_activation_dtype(q, k, cos.to(q.dtype), sin.to(q.dtype))
    if state is not None:
        k, v = state.update(k.movedim(-3, -2), v.movedim(-3, -2))
        k, v = k.movedim(-3, -2), v.movedim(-3, -2)
    return q, k, v, gate


def _gate(output: Tensor, gate: Tensor) -> Tensor:
    """Scale each channel of the heads' outputs by its gate's sigmoid."""
    return output.flatten(-2) * gate.flatten(-2).sigmoid()


def _validate_cache_geometry(
    cache: KVCache,
    *,
    x: Tensor,
    num_heads_kv: int,
    channels_head: int,
) -> None:
    """Reject cache layouts that would broadcast or fail after mutation."""
    if (
        cache.k.shape[:-3] != x.shape[:-2]
        or cache.v.shape[:-3] != x.shape[:-2]
        or cache.k.shape[-3:-2] != (num_heads_kv,)
        or cache.v.shape[-3:-2] != (num_heads_kv,)
        or cache.k.shape[-2:-1] != cache.v.shape[-2:-1]
        or cache.k.shape[-1:] != (channels_head,)
        or cache.v.shape[-1:] != (channels_head,)
    ):
        raise ValueError(
            "Full-attention cache batch, head, and feature geometry must match "
            "the input and attention configuration.",
        )


def _is_text_positions(positions: Tensor, *, x: Tensor) -> bool:
    """Return whether positions use one supported single-axis text layout."""
    if positions.ndim == 1:
        return positions.shape[0] == x.shape[-2]
    return positions.shape[-1] == 1 and positions.shape[:-1] == x.shape[:-1]


# The finite twin of window._causal_bias: it exists only to add onto a
# caller-supplied finite mask (see the `forward` comment on why the two fills
# cannot mix).
def _causal_bias(
    q: Tensor,
    k: Tensor,
    *,
    dtype: torch.dtype,
    window: int = -1,
) -> Tensor:
    """Full additive causal mask, optionally windowed, finite-filled."""
    s, t = q.shape[-3], k.shape[-3]
    offset = torch.arange(t, device=q.device)
    offset = offset[t - s :, None] - offset[None, :]
    allowed = offset >= 0
    if window >= 0:
        allowed = allowed & (offset <= window)
    return torch.zeros_like(offset, dtype=dtype).masked_fill(
        ~allowed,
        torch.finfo(dtype).min,
    )
