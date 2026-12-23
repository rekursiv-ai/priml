"""Single-stream multi-head attention: self-attention, or cross-attention to a memory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, field
from typing import Self, override

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

import torch

from priml.model.attention.kernel import Sdpa
from priml.model.attention.kvcache import KVCache
from priml.model.attention.rope import RoPE
from priml.model.custom_types import (
    AttentionKernel,
    ChannelsIn,
    ChannelsOut,
    Compiler,
    DepthIndex,
    HasResetParameters,
    KeyValueStore,
    LayerCache,
    LinearProjection,
    RotaryFactors,
    RotaryRotation,
    TensorModule,
    infer_same_width,
)
from priml.model.init import InitFn, kaiming_uniform
from priml.model.linear import EnsembleLinear, Linear


class AttentionProjections(nn.Module):
    """Own attention projections, normalization and rotary encoding without a kernel.

    The configuration also declares attention policies, consumed by the owner
    applying these projections to either self-attention or joint attention.
    """

    class Config(Fig["AttentionProjections"], kw_only=False):
        """Set at least two of channels_in, num_heads and channels_head.

        The third is inferred.
        """

        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        num_heads: int = 8
        """Query-head count (-1 to infer from channels_in // channels_head)."""

        channels_head: int = -1
        """Per-head dimension (-1 to infer from channels_in // num_heads)."""

        num_heads_kv: int = -1
        """Key/value-head count for GQA (-1 = same as num_heads)."""

        bias: bool = False
        """Include bias in QKV and output projections."""

        dropout: float = 0.0
        """Attention dropout probability."""

        causal: bool = False
        """Apply causal (autoregressive) attention mask."""

        rope: Makeable[RotaryFactors] | None = None
        """Rotary position embedding (None = no positional encoding)."""

        rotate: (
            Callable[[Tensor, Tensor, Tensor, Tensor], tuple[Tensor, Tensor]] | None
        ) = None
        """Override rotation; otherwise use the owned rotary's method, then RoPE.rotate."""

        norm_qk: Makeable[TensorModule] | None = None
        """Optional norm applied to Q and K before attention."""

        share_qk_norm: bool = True
        """Reuse one ``norm_qk`` instance for both Q and K.

        When False, two independent modules are built from the same
        config -- required for HF-format Qwen3 (separate ``q_norm`` /
        ``k_norm`` weights). When True, a single instance is shared
        (legacy behavior, half the params).
        """

        norm_out: Makeable[TensorModule] | None = None
        """Optional norm applied to attention output before proj_out."""

        split_qkv_projection: bool = False
        """Run Q/K/V projections as separate matmuls.

        Keep this disabled for normal use: the fused projection is the
        loop-native path. The split path exists for HuggingFace parity tests,
        where matching HF's operation order avoids small floating-point drift.
        """

        proj_qkv: Makeable[LinearProjection] | None = None
        """Optional fused QKV projection; its config owns geometry and initialization."""

        proj_out: Makeable[LinearProjection] | None = None
        """Optional output projection; its config owns geometry and initialization."""

        init_weight: InitFn = kaiming_uniform
        """Weight initialization function."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (-1 = no scaling)."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = self.channels_out
            self.channels_in, self.num_heads, self.channels_head = _infer_head_dims(
                channels_in=self.channels_in,
                num_heads=self.num_heads,
                channels_head=self.channels_head,
            )
            if self.num_heads_kv == -1:
                self.num_heads_kv = self.num_heads
            if isinstance(self.norm_qk, ChannelsIn) and self.norm_qk.channels_in == -1:
                self.norm_qk.channels_in = self.channels_head  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if (
                isinstance(self.norm_out, ChannelsIn)
                and self.norm_out.channels_in == -1
            ):
                self.norm_out.channels_in = self.num_heads * self.channels_head  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            infer_same_width(self)
            if (
                isinstance(self.proj_qkv, ChannelsIn)
                and self.proj_qkv.channels_in == -1
            ):
                self.proj_qkv.channels_in = self.channels_in  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if (
                isinstance(self.proj_qkv, ChannelsOut)
                and self.proj_qkv.channels_out == -1
            ):
                self.proj_qkv.channels_out = (  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
                    self.num_heads + 2 * self.num_heads_kv
                ) * self.channels_head
            if (
                isinstance(self.proj_out, ChannelsIn)
                and self.proj_out.channels_in == -1
            ):
                self.proj_out.channels_in = self.num_heads * self.channels_head  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            if (
                isinstance(self.proj_out, ChannelsOut)
                and self.proj_out.channels_out == -1
            ):
                self.proj_out.channels_out = self.channels_out  # pyrefly: ignore[attribute-assign-on-never] -- pyrefly narrows isinstance(Optional, Protocol) to Never.
            return super().finalize()

    def __init__(self, config: Config) -> None:
        _validate_head_dims(
            channels_in=config.channels_in,
            num_heads=config.num_heads,
            channels_head=config.channels_head,
            num_heads_kv=config.num_heads_kv,
        )
        super().__init__()
        self.num_heads = config.num_heads
        self.channels_head = config.channels_head
        self.num_heads_kv = config.num_heads_kv
        self.kv_groups = config.num_heads // config.num_heads_kv
        self.dropout = config.dropout
        self.causal = config.causal
        self.depth_index = config.depth_index
        self.split_qkv_projection = config.split_qkv_projection

        c = config.channels_in
        # Residual width (c) is decoupled from attention inner width
        # (num_heads * channels_head): Qwen3 sets an explicit head_dim where
        # hidden != num_heads * head_dim. proj_qkv reads the residual stream;
        # proj_out maps the concatenated num_heads back to it.
        inner = config.num_heads * config.channels_head
        # Fused QKV: one EnsembleLinear, each head orthogonalized independently by Muon.
        self.proj_qkv: LinearProjection = (
            config.proj_qkv.make()
            if config.proj_qkv is not None
            else EnsembleLinear.Config(
                channels_in=c,
                channels_out=config.channels_head,
                num_ensemble=config.num_heads + 2 * config.num_heads_kv,
                bias=config.bias,
                depth_index=config.depth_index,
                init_weight=config.init_weight,
                shard="colwise",
            ).make()
        )
        self.proj_out: LinearProjection = (
            config.proj_out.make()
            if config.proj_out is not None
            else Linear.Config(
                channels_in=inner,
                channels_out=c,
                bias=config.bias,
                depth_index=config.depth_index,
                init_weight=config.init_weight,
                shard="rowwise",
            ).make()
        )

        if config.norm_qk is None:
            self.norm_q: TensorModule | None = None
            self.norm_k: TensorModule | None = None
        elif config.share_qk_norm:
            self.norm_q = self.norm_k = config.norm_qk.make()
        else:
            self.norm_q = config.norm_qk.make()
            self.norm_k = config.norm_qk.make()
        self.norm_out: TensorModule | None = (
            config.norm_out.make() if config.norm_out else None
        )
        self.rope = config.rope.make() if config.rope else None
        if config.rotate is not None:
            self.rotate = config.rotate
        elif isinstance(self.rope, RotaryRotation):
            self.rotate = self.rope.rotate
        else:
            self.rotate = RoPE.rotate

    def split_qkv(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Project Q/K/V separately while reusing the fused parameter layout.

        Args:
          x: Input tokens shaped [..., sequence, channels_in].

        Returns:
          q: Queries shaped [..., sequence, num_heads, channels_head].
          k: Keys shaped [..., sequence, num_heads_kv, channels_head].
          v: Values with the same shape as k.

        """
        c = self.channels_head
        q_end = self.num_heads
        k_end = q_end + self.num_heads_kv
        # Only a plain ensemble is its weight: an injected projection may compute more,
        # as LoRA's does, and reading the weight here would leave that out.
        if not isinstance(self.proj_qkv, EnsembleLinear):
            heads = self.proj_qkv(x).reshape(
                *x.shape[:-1],
                self.num_heads + 2 * self.num_heads_kv,
                c,
            )
            q, k, v = heads.split(
                [self.num_heads, self.num_heads_kv, self.num_heads_kv],
                dim=-2,
            )
            return q, k, v
        w = self.proj_qkv.weight.to(x.dtype)
        bias = self.proj_qkv.bias
        b = bias.to(x.dtype) if bias is not None else None
        q_w = w[:q_end].reshape(q_end * c, -1)
        k_w = w[q_end:k_end].reshape(self.num_heads_kv * c, -1)
        v_w = w[k_end:].reshape(self.num_heads_kv * c, -1)
        q = torch.matmul(x, q_w.T)
        k = torch.matmul(x, k_w.T)
        v = torch.matmul(x, v_w.T)
        if b is not None:
            q = q + b[:q_end].reshape(q_end * c)
            k = k + b[q_end:k_end].reshape(self.num_heads_kv * c)
            v = v + b[k_end:].reshape(self.num_heads_kv * c)
        q = q.reshape(*x.shape[:-1], self.num_heads, c)
        k = k.reshape(*x.shape[:-1], self.num_heads_kv, c)
        v = v.reshape(*x.shape[:-1], self.num_heads_kv, c)
        return q, k, v

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.proj_qkv.reset_parameters()
        self.proj_out.reset_parameters()
        if self.norm_q is not None:
            self.norm_q.reset_parameters()
        if self.norm_k is not None and self.norm_k is not self.norm_q:
            self.norm_k.reset_parameters()
        if self.norm_out is not None:
            self.norm_out.reset_parameters()
        if isinstance(self.rope, HasResetParameters):
            self.rope.reset_parameters()


# Only the inference contract, never a dimension's sign: torch raises on a negative
# extent when it builds the tensor, and re-checking here would add a second message for
# one fault (STYLE.md "Let the leaf complain").
def _validate_head_dims(
    *,
    channels_in: int,
    num_heads: int,
    channels_head: int,
    num_heads_kv: int,
) -> None:
    """Reject geometry that stayed unresolved after finalize."""
    if channels_head == -1 and channels_in != -1:
        raise ValueError(
            f"channels_in={channels_in} not divisible by "
            f"num_heads={num_heads}; set channels_head explicitly.",
        )
    if num_heads == -1 and channels_in != -1:
        raise ValueError(
            f"channels_in={channels_in} not divisible by "
            f"channels_head={channels_head}; set num_heads explicitly.",
        )
    if -1 in (channels_in, num_heads, channels_head):
        raise ValueError(
            f"Need at least two of channels_in={channels_in}, "
            f"num_heads={num_heads}, channels_head={channels_head}.",
        )
    # Zero key/value heads builds empty projections without complaint, so it is
    # checked here; the modulo would otherwise divide by it.
    if num_heads_kv == 0 or num_heads % num_heads_kv:
        raise ValueError(
            f"num_heads={num_heads} must be divisible by num_heads_kv={num_heads_kv}.",
        )


def _infer_head_dims(
    *,
    channels_in: int,
    num_heads: int,
    channels_head: int,
) -> tuple[int, int, int]:
    """Infer one missing boundary or uniform-head dimension."""
    if channels_in == -1 and num_heads > 0 and channels_head > 0:
        channels_in = num_heads * channels_head
    if (
        channels_head == -1
        and channels_in != -1
        and num_heads > 0
        and channels_in % num_heads == 0
    ):
        channels_head = channels_in // num_heads
    if (
        num_heads == -1
        and channels_in != -1
        and channels_head > 0
        and channels_in % channels_head == 0
    ):
        num_heads = channels_in // channels_head
    return channels_in, num_heads, channels_head


class Attention(AttentionProjections):
    """Multi-head attention with fused QKV and optional grouped-query heads.

    Self-attention by default. Given a ``memory``, it is cross-attention: the
    queries come from ``x`` and the keys and values from the memory, through
    the same ``proj_qkv`` (its first ``num_heads`` heads read ``x``, the rest
    the memory), so the memory has ``channels_in`` channels. Cross-attention
    is bidirectional over the memory and takes no window, rotary embedding or cache.
    The block that owns a cross-attention hands it the memory; a block whose
    attention is self-attention, as ``TransformerBlock``'s is, hands it none.
    """

    class Config(Makes["Attention"], AttentionProjections.Config, kw_only=False):
        _: KW_ONLY

        attn_kernel: Makeable[AttentionKernel] = field(default_factory=Sdpa.Config)
        """Attention kernel shared by all heads."""

        compiler: Compiler | None = None
        """Compiles what runs between the projection and the kernel (q/k norms,
        rotation, cache write) into one function; None runs it eagerly. A cache
        that counts in Python, as ``KVCache`` does, recompiles every step."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.attn_kernel = config.attn_kernel.make()
        self._prepare: Callable[
            [
                Attention,
                Tensor | tuple[Tensor, Tensor, Tensor],
                Tensor | None,
                tuple[Tensor, Tensor] | None,
                KeyValueStore | None,
            ],
            tuple[Tensor, Tensor, Tensor],
        ] = _prepare if config.compiler is None else config.compiler(_prepare)

    def assert_tensor_parallel_compatible(self) -> None:
        """Reject the fused flash kernel when this block is sharded.

        ``F.scaled_dot_product_attention`` dispatches to a flash kernel that
        has no DTensor sharding strategy, so it raises a cryptic deep-stack
        error on sharded q/k/v. ``SdpaNaive`` decomposes into matmul/softmax,
        which DTensor supports.
        """
        if isinstance(self.attn_kernel, Sdpa) and isinstance(
            self.proj_qkv.weight,
            DTensor,
        ):
            raise RuntimeError(  # noqa: TRY004 -- The invalid sharding configuration is a runtime capability error, not a custom exception type.
                "Tensor parallelism requires a DTensor-compatible attention "
                "kernel; set attn_kernel=SdpaNaive (the fused flash kernel has "
                "no DTensor sharding strategy).",
            )

    def alloc_kv_cache(
        self,
        *,
        batch: int | tuple[int, ...],
        max_seq: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        """Allocate a KV cache sized for this attention block.

        Args:
          batch: Batch size (int) or multi-batch shape tuple.
          max_seq: Maximum sequence length the cache holds.
          device: Torch device placement; None defers to block's device.
          dtype: Tensor dtype; None defers to block's dtype.

        Returns:
          cache: Allocated KVCache instance for this head config.

        """
        return KVCache.alloc(
            batch=batch,
            num_heads=self.num_heads_kv,
            max_seq=max_seq,
            channels_head=self.channels_head,
            device=self.proj_qkv.weight.device if device is None else device,
            dtype=self.proj_qkv.weight.dtype if dtype is None else dtype,
        )

    @override
    def forward(
        self,
        x: Tensor,
        *,
        memory: Tensor | None = None,
        cache: LayerCache | None = None,
        positions: Tensor | None = None,
        cos_sin: tuple[Tensor, Tensor] | None = None,
        dropout_p: float | None = None,
        is_causal: bool | None = None,
        attn_mask: Tensor | None = None,
        window: int = -1,
        **kwargs: object,
    ) -> Tensor:
        kv_cache: KeyValueStore | None = None
        if cache is not None:
            state = cache[self.depth_index]
            assert isinstance(state, KeyValueStore)
            kv_cache = state

        # proj_qkv: [..., S, C] -> [..., S, num_ensemble, channels_head].
        if memory is not None:
            # A block forwards its messages to every attention, so a window or a
            # causal call meant for self-attention reaches this one too.
            if (
                self.causal
                or is_causal is True
                or window != -1
                or self.rope is not None
                or cos_sin is not None
                or cache is not None
            ):
                raise ValueError(
                    "Attention to a memory takes no causal mask, window, rotary "
                    "embedding or cache.",
                )
            heads: Tensor | tuple[Tensor, Tensor, Tensor] = (
                self.project_queries(x),
                *self.project_memory(memory),
            )
        else:
            heads = self._projected(x)

        q, k, v = self._prepare(self, heads, positions, cos_sin, kv_cache)
        out = self.attn_kernel(
            q,
            k,
            v,
            dropout_p=(
                (self.dropout if self.training else 0.0)
                if dropout_p is None
                else dropout_p
            ),
            is_causal=self.causal if is_causal is None else is_causal,
            attn_mask=attn_mask,
            window=window,
            **kwargs,
        )
        return self.joined(out)

    def heads(
        self,
        x: Tensor,
        *,
        positions: Tensor | None = None,
        cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return what the kernel of an uncached self-attention reads.

        With :meth:`joined`, for a block that runs the kernel itself; with :meth:`stored`
        between them for one that caches, which must state ``positions`` or ``cos_sin``.

        Args:
          x: Tokens ``[..., S, channels_in]``.
          positions: As :meth:`forward` takes them.
          cos_sin: As :meth:`forward` takes them.

        Returns:
          q: Rotated queries ``[..., S, num_heads, channels_head]``.
          k: Rotated keys ``[..., S, num_heads_kv, channels_head]``.
          v: Values, shaped like ``k``.

        """
        return self._prepare(self, self._projected(x), positions, cos_sin, None)

    def stored(
        self,
        k: Tensor,
        v: Tensor,
        *,
        cache: LayerCache | None,
    ) -> tuple[Tensor, Tensor]:
        """Append what :meth:`heads` returned to this attention's cache.

        Args:
          k: Rotated keys ``[..., S, num_heads_kv, channels_head]``.
          v: Values, shaped like ``k``.
          cache: The stack's cache; None stores nothing.

        Returns:
          k: Every key the cache now holds, or the ones given without a cache.
          v: Their values.

        """
        if cache is None:
            return k, v
        state = cache[self.depth_index]
        assert isinstance(state, KeyValueStore)
        return _stored(state, k, v)

    def joined(self, out: Tensor) -> Tensor:
        """Project the kernel's output ``[..., S, num_heads, channels_head]`` back."""
        out = out.flatten(-2)
        if self.norm_out is not None:
            out = self.norm_out(out)
        return self.proj_out(out)

    def _projected(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Project self-attention's queries, keys and values, split or fused."""
        if self.split_qkv_projection:
            return self.split_qkv(x)
        if self.proj_qkv.weight.ndim == 2:
            return self.proj_qkv(x).reshape(
                *x.shape[:-1],
                self.num_heads + 2 * self.num_heads_kv,
                self.channels_head,
            )
        return self.proj_qkv(x)

    def project_queries(self, x: Tensor) -> Tensor:
        """Project queries through the first ``num_heads`` heads of ``proj_qkv``.

        Projection only: ``norm_q`` is the caller's to apply.

        Args:
          x: Tokens ``[..., S, channels_in]``.

        Returns:
          q: Queries ``[..., S, num_heads, channels_head]``.

        """
        if not isinstance(self.proj_qkv, EnsembleLinear):
            return self.proj_qkv(x).reshape(
                *x.shape[:-1],
                self.num_heads + 2 * self.num_heads_kv,
                self.channels_head,
            )[..., : self.num_heads, :]
        w = self.proj_qkv.weight.to(x.dtype)[: self.num_heads]
        q = torch.matmul(x, w.reshape(-1, w.shape[-1]).T)
        bias = self.proj_qkv.bias
        if bias is not None:
            q = q + bias.to(x.dtype)[: self.num_heads].reshape(-1)
        return q.reshape(*x.shape[:-1], *w.shape[:-1])

    def project_memory(self, memory: Tensor) -> tuple[Tensor, Tensor]:
        """Project keys and values through the remaining heads of ``proj_qkv``.

        Projection only: ``norm_k`` is the caller's to apply.

        Args:
          memory: Memory positions ``[..., M, channels_in]``.

        Returns:
          k: Keys ``[..., M, num_heads_kv, channels_head]``.
          v: Values, shaped like ``k``.

        """
        if not isinstance(self.proj_qkv, EnsembleLinear):
            kv = self.proj_qkv(memory).reshape(
                *memory.shape[:-1],
                self.num_heads + 2 * self.num_heads_kv,
                self.channels_head,
            )[..., self.num_heads :, :]
            k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=-2)
            return k, v
        w = self.proj_qkv.weight.to(memory.dtype)[self.num_heads :]
        kv = torch.matmul(memory, w.reshape(-1, w.shape[-1]).T)
        bias = self.proj_qkv.bias
        if bias is not None:
            kv = kv + bias.to(memory.dtype)[self.num_heads :].reshape(-1)
        kv = kv.reshape(*memory.shape[:-1], *w.shape[:-1])
        k, v = kv.split([self.num_heads_kv, self.num_heads_kv], dim=-2)
        return k, v


# One projection is split here, not before: handed its three views, a compiler
# writes keys and values to the cache in two kernels rather than one.
def _prepare(
    attn: Attention,
    heads: Tensor | tuple[Tensor, Tensor, Tensor],
    positions: Tensor | None,
    cos_sin: tuple[Tensor, Tensor] | None,
    kv_cache: KeyValueStore | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Normalize and rotate queries and keys; store keys and values in the cache."""
    q, k, v = (
        heads.split([attn.num_heads, attn.num_heads_kv, attn.num_heads_kv], dim=-2)
        if isinstance(heads, Tensor)
        else heads
    )
    if attn.norm_q is not None:
        q = attn.norm_q(q)
    if attn.norm_k is not None:
        k = attn.norm_k(k)
    if cos_sin is not None:
        cos, sin = cos_sin
        q, k = attn.rotate(q, k, cos, sin)
    elif attn.rope is not None:
        if positions is None:
            if kv_cache is None:
                offset = 0
            elif isinstance(kv_cache, KVCache):
                offset = kv_cache.seen
            else:
                raise ValueError(
                    "Only a dense KVCache counts positions; pass positions "
                    "with any other cache.",
                )
            length = q.shape[-3]
            positions = torch.arange(offset, offset + length, device=q.device)
        cos, sin = attn.rope(positions)
        q, k = attn.rotate(q, k, cos, sin)
    if kv_cache is not None:
        k, v = _stored(kv_cache, k, v)
    return q, k, v


# The cache stores [..., H, S, D]; the kernels take [..., S, H, D]. The kernel
# groups key heads and aligns causality and ``window`` to the end of the keys,
# so a cached chunk needs nothing built here.
def _stored(kv_cache: KeyValueStore, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    """Append keys and values to the cache; return all it holds."""
    k, v = kv_cache.update(k.movedim(-3, -2), v.movedim(-3, -2))
    return k.movedim(-3, -2), v.movedim(-3, -2)
