"""Attention kernels: ``Sdpa``, the one to use, and ``SdpaNaive``, the reference.

``SdpaPaged`` sets the launch sizes of ``Sdpa``'s decode over pages, and
``SdpaTorch`` is for matching the bits of a model that attends through torch.
``WithoutCudnn`` runs any of them with torch's cuDNN backend off.
Each takes ``[..., S, num_heads, channels_head]``, the layout every priml
projection emits, and keys and values may carry fewer heads than the queries,
a divisor of theirs; query head ``h`` reads key head ``h // groups``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import Literal, cast, override

import math

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.attention import flash
from priml.model.attention.paged_decode_kernel import PagedDecode
from priml.model.attention.window import causal_chunk_mask, combined_mask, segment_mask
from priml.model.custom_types import AttentionKernel


type Backend = Literal["sdpa", "segments", "gather", "flash"]
"""Where a call runs: torch SDPA over rows, SDPA under a segment mask, SDPA over
pages gathered per query, or FlashAttention (``flash``)."""


class Sdpa(nn.Module):
    """Attention through the fastest backend measured for the device and the call.

    A call attends rows, packed segments (``cu_seqlens``), or a ``PagedKVCache``
    pool (``page_table`` and ``seqused_k``). Packed and paged calls are causal
    and take no mask or dropout. Each call runs where it is fastest that can
    express it and, when autograd records it, get its gradients right:

    ==========  ======================  ==========================  ==========
    Call        SM90, SM100             SM120                       Elsewhere
    ==========  ======================  ==========================  ==========
    rows        FlashAttention 4        torch SDPA                  torch SDPA
    packed      FlashAttention 4        FA4; SDPA under a segment   SDPA under
                                        mask when recording         a segment
                                        gradients                   mask
    paged       Triton split-key        Triton split-key decode     SDPA over
                decode for one query a  for one query a sequence,   gathered
                sequence on SM90, FA4   FA4 otherwise               pages
                otherwise
    ==========  ======================  ==========================  ==========

    FlashAttention runs only half-precision, causal calls without a mask or
    dropout, with ``flash-attn-4`` installed; any other call takes the column's
    SDPA path. ``SdpaNaive`` is the reference every path matches.

    Attributes:
      backend: Where the last call ran.
      max_logit: For the last call that asked for it (``record_max_logit``):
        under SDPA, the largest scaled ``q·k`` the mask admitted; under
        FlashAttention, the largest log-normalizer of a query over its keys, an
        upper bound on that within ``log`` of its key count. Detached float32;
        None otherwise.
      decode: The Triton decode over pages, at ``PagedDecode``'s default sizes.

    """

    class Config(Fig["Sdpa"]):
        """No options: every choice comes from the device and the call."""

    def __init__(self, config: Config | None = None) -> None:
        del config
        super().__init__()
        self.backend: Backend = "sdpa"
        self.max_logit: Tensor | None = None
        self.decode = PagedDecode.Config().make()

    @override
    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        dropout_p: float = 0.0,
        is_causal: bool | None = None,
        attn_mask: Tensor | None = None,
        window: int = -1,
        scale: float | None = None,
        cu_seqlens: Tensor | None = None,
        seqused_k: Tensor | None = None,
        page_table: Tensor | None = None,
        max_seqlen_q: int = -1,
        decode_rows: int = 0,
        record_max_logit: bool = False,
        **kwargs: object,
    ) -> Tensor:
        """Attend over rows, within segments, or over each sequence's pages.

        Args:
          q: Queries ``[..., S, H, D]``.
          k: Keys ``[..., S, H_kv, D]``, or a pool ``[N, page_size, H_kv, D]``
            beside a ``page_table``; ``H_kv`` divides ``H``.
          v: Values, shaped like ``k``.
          dropout_p: Attention dropout; rows only.
          is_causal: Attend each query's earlier keys only, aligned to the end
            of the keys; None is causal within segments and pages and not over
            rows. Segments and pages are always causal.
          attn_mask: Boolean or additive mask; rows only.
          window: Previous keys each query reaches, plus itself; -1 for all.
          scale: Logit scale; None is ``D**-0.5``.
          cu_seqlens: Int32 segment boundaries of the flattened leading and
            ``S`` axes, none crossing a row; beside a ``page_table``, of each
            sequence's queries. Its last boundary must be the positions'
            count, which nothing checks: reading it would synchronize.
          seqused_k: Int32 ``[B]`` keys each sequence holds, beside a
            ``page_table``.
          page_table: Int32 ``[B, P]`` pages of each sequence, in order.
          max_seqlen_q: Most queries one sequence has, beside a ``page_table``;
            -1 bounds it by every query. A decode step passes 1.
          decode_rows: Beside a ``page_table``, leading sequences with one
            query each, which decode as a decode step's do.
          record_max_logit: Set ``max_logit``. Not over pages, and under SDPA
            over rows it is not formed.
          **kwargs: The rest of the bus, unread.

        Returns:
          out: ``[..., S, H, D]``.

        Raises:
          ValueError: A segmented or paged call asked for non-causal
            attention, a mask or dropout; pages came without all of
            ``seqused_k``, ``page_table`` and ``cu_seqlens``; or ``max_logit``
            was asked of pages or of SDPA over rows.

        """
        del kwargs
        if (seqused_k is None) != (page_table is None) or (
            page_table is not None and cu_seqlens is None
        ):
            raise ValueError("Pages need seqused_k, page_table and cu_seqlens.")
        packed = cu_seqlens is not None
        causal = packed if is_causal is None else is_causal
        if packed and (not causal or attn_mask is not None or dropout_p):
            raise ValueError(
                "Segments and pages attend causally, without a mask or dropout.",
            )
        self.backend = _backend(
            q,
            k,
            v,
            packed=packed,
            paged=page_table is not None,
            plain=causal and attn_mask is None and not dropout_p,
        )
        if record_max_logit and (page_table is not None or self.backend == "sdpa"):
            raise ValueError("Sdpa records no max_logit over pages or SDPA rows.")
        self.max_logit = None
        if seqused_k is not None and page_table is not None and cu_seqlens is not None:
            if self.backend == "flash":
                return flash.paged_attention(
                    q,
                    k,
                    v,
                    cu_seqlens=cu_seqlens,
                    seqused_k=seqused_k,
                    page_table=page_table,
                    max_seqlen_q=max_seqlen_q,
                    window=window,
                    scale=scale,
                    decode=self.decode,
                    decode_rows=decode_rows,
                )
            return _gathered(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                seqused_k=seqused_k,
                page_table=page_table,
                window=window,
                scale=scale,
            )
        if self.backend == "flash":
            out, lse = flash.attention(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                window=window,
                scale=scale,
            )
            if record_max_logit:
                self.max_logit = lse.detach().amax().float()
            return out
        if cu_seqlens is not None:
            out, max_logit = _segmented(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                window=window,
                scale=scale,
                record_max_logit=record_max_logit,
            )
            self.max_logit = max_logit
            return out
        return _rows(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=causal,
            attn_mask=attn_mask,
            window=window,
            scale=scale,
        )


class SdpaPaged(Sdpa):
    """``Sdpa`` whose Triton decode over pages launches at a config's sizes."""

    class Config(Makes["SdpaPaged"], Sdpa.Config):
        decode: PagedDecode.Config = field(default_factory=PagedDecode.Config)
        """How far a decode splits each sequence's keys, and how many it reads at once."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.decode = config.decode.make()


class SdpaTorch(nn.Module):
    """torch's own attention over rows, whichever other backends are installed.

    ``Sdpa`` moves a call to FlashAttention 4 where that is faster, and the two round
    apart. A checkpoint read for hidden states a second model was trained on wants the
    arithmetic of its reference, and Hugging Face's default is torch's.
    """

    class Config(Fig["SdpaTorch"]):
        """No options: every choice comes from the call."""

    def __init__(self, config: Config | None = None) -> None:
        del config
        super().__init__()

    @override
    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        attn_mask: Tensor | None = None,
        window: int = -1,
        scale: float | None = None,
        cu_seqlens: Tensor | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Attend over each row.

        Args:
          q: Queries ``[..., S, H, D]``.
          k: Keys ``[..., S, H_kv, D]``; ``H_kv`` divides ``H``.
          v: Values, shaped like ``k``.
          dropout_p: Attention dropout.
          is_causal: Attend each query's earlier keys only, aligned to the end of
            the keys.
          attn_mask: Boolean or additive mask.
          window: Previous keys each query reaches, plus itself; -1 for all.
          scale: Logit scale; None is ``D**-0.5``.
          cu_seqlens: Segment boundaries, which ``Sdpa`` takes and this refuses.
          **kwargs: The rest of the bus, unread.

        Returns:
          out: ``[..., S, H, D]``.

        Raises:
          ValueError: The rows hold segments.

        """
        del kwargs
        if cu_seqlens is not None:
            raise ValueError("SdpaTorch attends rows; Sdpa takes segments and pages.")
        return _rows(
            q,
            k,
            v,
            dropout_p=dropout_p,
            is_causal=is_causal,
            attn_mask=attn_mask,
            window=window,
            scale=scale,
        )


class WithoutCudnn(nn.Module):
    """Runs ``inner`` with torch's cuDNN attention off.

    cuDNN builds a graph per new row length, ~1.6 s each (H200, torch 2.16, cuDNN
    9.28), so rows that rarely repeat a length attend faster without it. Torch
    offers no choice per call, only one for the process: each call turns it off and
    back, and leaves the other backends' choices (``enable_determinism``) alone.
    """

    class Config(Fig["WithoutCudnn"]):
        inner: Makeable[AttentionKernel] = field(default_factory=Sdpa.Config)
        """The kernel run."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.inner = config.inner.make()

    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        """Attend through ``inner``, which takes every keyword."""
        cudnn = torch.backends.cuda.cudnn_sdp_enabled()
        torch.backends.cuda.enable_cudnn_sdp(False)
        try:
            return self.inner(q, k, v, **kwargs)
        finally:
            torch.backends.cuda.enable_cudnn_sdp(cudnn)


def multiply_by_inverse_root(logits: Tensor, channels_head: int) -> Tensor:
    """Scale ``q·k`` by ``channels_head**-0.5``, as torch and HF Llama do."""
    return logits * cast(float, channels_head**-0.5)


def divide_by_root(logits: Tensor, channels_head: int) -> Tensor:
    """Scale ``q·k`` by a division, as HF BERT and ViT do; the last bits differ."""
    return logits / math.sqrt(channels_head)  # noqa: TID251 -- The reference's correctly rounded root; ``** 0.5`` goes through ``pow``, which need not round the same.


class SdpaNaive(nn.Module):
    """Manual matmul+softmax attention (matches HF eager_attention_forward).

    Grouped key and value heads are copied head-major to the query count, as HF
    ``repeat_kv`` does. It is the reference ``Sdpa`` matches, and the kernel for
    tensors a fused kernel cannot shard.
    """

    class Config(Fig["SdpaNaive"]):
        """Every shape comes from ``q``, ``k`` and ``v``."""

        scale_logits: Callable[[Tensor, int], Tensor] = multiply_by_inverse_root
        """Scales ``q·k`` by the head width, unless the call gives a ``scale``."""

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self.scale_logits = (self.Config() if config is None else config).scale_logits

    @override
    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        attn_mask: Tensor | None = None,
        window: int = -1,
        scale: float | None = None,
        **kwargs: object,
    ) -> Tensor:
        del kwargs
        attn_mask, is_causal = combined_mask(
            q,
            k,
            is_causal=is_causal,
            attn_mask=attn_mask,
            window=window,
        )
        q, k, v = (t.movedim(-3, -2) for t in (q, k, v))
        groups = q.shape[-3] // k.shape[-3]
        if groups > 1:
            # Hugging Face's ``repeat_kv``, view for view: with one key head its
            # reshape keeps a stride-0 view, and a CPU matmul over another layout
            # rounds differently.
            k, v = (
                t.unsqueeze(-3)
                .expand(*t.shape[:-2], groups, *t.shape[-2:])
                .reshape(*t.shape[:-3], -1, *t.shape[-2:])
                for t in (k, v)
            )
        logits = torch.matmul(q, k.transpose(-2, -1))
        attn = (
            self.scale_logits(logits, q.shape[-1]) if scale is None else logits * scale
        )
        if is_causal:
            S, kS = q.shape[-2], k.shape[-2]
            mask = torch.ones(S, kS, dtype=torch.bool, device=q.device).tril(
                diagonal=kS - S,
            )
            attn = attn.masked_fill(~mask, float("-inf"))
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
        if dropout_p > 0.0:
            attn = functional.dropout(attn, p=dropout_p)
        return torch.matmul(attn, v).movedim(-3, -2)


# Measured on an RTX 5090 (SM120): FA4 refuses to split keys there and its key and
# value gradients are wrong, so rows stay on SDPA, which wins or ties, and a forward
# that records gradients never reaches FA4. ``flash.paged_attention`` sends a decode to
# the Triton decode there and on SM90.
def _backend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    packed: bool,
    paged: bool,
    plain: bool,
) -> Backend:
    """Pick where a call runs."""
    portable = "gather" if paged else "segments" if packed else "sdpa"
    found = flash.capability(q.device) if plain else None
    if found is None or q.dtype not in {torch.float16, torch.bfloat16}:
        return portable
    if flash.trains(found):
        return "flash"
    records = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v))
    return "flash" if packed and not records else portable


def _rows(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    dropout_p: float,
    is_causal: bool,
    attn_mask: Tensor | None,
    window: int,
    scale: float | None,
) -> Tensor:
    """Attend over each row through torch SDPA."""
    attn_mask, is_causal = combined_mask(
        q,
        k,
        is_causal=is_causal,
        attn_mask=attn_mask,
        window=window,
    )
    if is_causal and attn_mask is None and q.shape[-3] != k.shape[-3]:
        # SDPA's ``is_causal=True`` is top-left aligned when query and key
        # lengths differ, which is wrong for cached decode (the query chunk sits
        # at the end of the key cache). A lone query is the last position and
        # sees every key, so it needs no mask and keeps SDPA's flash backend; a
        # longer chunk gets a bottom-right causal mask.
        if q.shape[-3] == 1:
            is_causal = False
        else:
            attn_mask = causal_chunk_mask(q, k)
    q, k, v = (t.movedim(-3, -2) for t in (q, k, v))
    out = functional.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        # SDPA refuses an explicit mask together with is_causal.
        is_causal=is_causal and attn_mask is None,
        scale=scale,
        enable_gqa=q.shape[-3] != k.shape[-3],
    )
    return out.movedim(-3, -2)


def _segmented(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens: Tensor,
    window: int,
    scale: float | None,
    record_max_logit: bool,
) -> tuple[Tensor, Tensor | None]:
    """Attend causally within each segment under a dense ``S x S`` mask per row."""
    lead, length = q.shape[:-3], q.shape[-3]
    mask = segment_mask(
        cu_seqlens,
        rows=math.prod(lead),
        length=length,
        window=window,
    ).view(*lead, 1, length, length)
    q, k, v = (t.movedim(-3, -2) for t in (q, k, v))
    out = functional.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=mask,
        scale=scale,
        enable_gqa=True,
    )
    max_logit = None
    if record_max_logit:
        # SDPA never exposes its logits, so they are formed again.
        with torch.no_grad():
            keys = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)
            logit_scale = (
                float(cast(float, q.shape[-1] ** -0.5)) if scale is None else scale
            )
            logits = q @ keys.transpose(-1, -2) * logit_scale
            max_logit = logits.masked_fill(~mask, float("-inf")).amax().float()
    return out.movedim(-2, -3), max_logit


def _gathered(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    window: int,
    scale: float | None,
) -> Tensor:
    """Gather each query's pages and attend the keys at or before its position."""
    flat = q.reshape(-1, *q.shape[-2:])
    tokens = torch.arange(flat.shape[0], device=q.device)
    bounds = cu_seqlens.long()
    lengths = bounds.diff()
    sequence = torch.repeat_interleave(
        torch.arange(lengths.shape[0], device=q.device),
        lengths,
        output_size=flat.shape[0],
    )
    position = (seqused_k.long() - lengths)[sequence] + tokens - bounds[sequence]
    keys, values = (
        pool[page_table[sequence].long()].flatten(1, 2).movedim(-2, -3)
        for pool in (k, v)
    )
    offset = position[:, None] - torch.arange(keys.shape[-2], device=q.device)
    visible = (offset >= 0) & (offset <= window) if window >= 0 else offset >= 0
    out = functional.scaled_dot_product_attention(
        flat.unsqueeze(-2),
        keys,
        values,
        attn_mask=visible[:, None, None, :],
        scale=scale,
        enable_gqa=True,
    )
    return out.squeeze(-2).view(q.shape)
