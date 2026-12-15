"""Attention kernel implementations."""

from __future__ import annotations

from typing import cast, override

import math

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.attention.window import causal_chunk_mask, combined_mask, segment_mask


class SdpaFused(nn.Module):
    """Wraps F.scaled_dot_product_attention.

    Takes ``[..., S, num_heads, channels_head]`` -- the layout every priml
    projection emits and the one a fused kernel wants -- and transposes to
    SDPA's ``[..., num_heads, S, channels_head]`` internally. The transpose is a
    stride view rather than a copy, so a kernel that needs the other layout
    (FlashAttention-4) is a drop-in value in the same slot and pays nothing.
    """

    class Config(Fig["SdpaFused"]):
        """No options: every shape comes from ``q``, ``k`` and ``v``."""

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
        if is_causal and attn_mask is None and q.shape[-3] != k.shape[-3]:
            # SDPA's ``is_causal=True`` is top-left aligned when query and
            # key lengths differ, which is wrong for cached decode (the
            # query chunk sits at the end of the key cache), so an explicit
            # bottom-right causal mask is built instead.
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
        )
        return out.movedim(-3, -2)


class SdpaNaive(nn.Module):
    """Manual matmul+softmax attention (matches HF eager_attention_forward)."""

    class Config(Fig["SdpaNaive"]):
        """No options: every shape comes from ``q``, ``k`` and ``v``."""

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
        # A separate name, not a rebind: ``q`` comes back from the generator
        # unpacking above partially unknown, so assigning into the ``float |
        # None`` parameter widens it rather than narrowing it.
        logit_scale = q.shape[-1] ** -0.5 if scale is None else scale
        attn = torch.matmul(q, k.transpose(-2, -1)) * logit_scale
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


class SdpaVarlen(nn.Module):
    """Causal SDPA within packed segments under a dense mask: the portable varlen kernel.

    The layout is ``SdpaFused``'s, ``[..., S, num_heads, channels_head]``, and
    ``cu_seqlens`` bounds the segments of the flattened leading and ``S`` axes,
    none crossing a row (:func:`~priml.model.attention.window.segment_mask`).
    Keys and values may carry fewer heads than the queries, a divisor of
    theirs, which SDPA groups. It runs on any device and is the reference a
    varlen flash kernel must match, at the dense mask's ``S × S`` memory per row.

    Attributes:
      max_logit: The largest scaled ``q·k`` the mask admitted in the last
        forward that asked for it (``record_max_logit``), detached float32;
        None otherwise.

    """

    class Config(Fig["SdpaVarlen"]):
        """No options: the segments come from ``cu_seqlens`` at call time."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.max_logit: Tensor | None = None

    @override
    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens: Tensor,
        window: int = -1,
        is_causal: bool = True,
        attn_mask: Tensor | None = None,
        dropout_p: float = 0.0,
        scale: float | None = None,
        record_max_logit: bool = False,
        **kwargs: object,
    ) -> Tensor:
        """Attend causally within each segment.

        Args:
          q: Queries ``[..., S, H, D]``.
          k: Keys ``[..., S, H_kv, D]``; ``H_kv`` divides ``H``.
          v: Values, shaped like ``k``.
          cu_seqlens: Int32 segment boundaries of the flattened leading and
            ``S`` axes.
          window: Previous keys each query reaches, plus itself; -1 for all.
          is_causal: Must be True: segments attend causally.
          attn_mask: Must be None; the segments are the mask.
          dropout_p: Must be 0.
          scale: Logit scale; None is ``D**-0.5``.
          record_max_logit: Set ``max_logit``; it forms the logits a second
            time, ``H`` times the mask's memory.
          **kwargs: The rest of the bus, unread.

        Returns:
          out: ``[..., S, H, D]``.

        Raises:
          ValueError: Non-causal attention, a mask, or dropout was asked for.

        """
        del kwargs
        if not is_causal or attn_mask is not None or dropout_p:
            raise ValueError("SdpaVarlen is causal and takes no mask or dropout.")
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
        self.max_logit = None
        if record_max_logit:
            # SDPA never exposes its logits, so they are formed again.
            with torch.no_grad():
                keys = k.repeat_interleave(q.shape[-3] // k.shape[-3], dim=-3)
                logit_scale = (
                    float(cast(float, q.shape[-1] ** -0.5)) if scale is None else scale
                )
                logits = q @ keys.transpose(-1, -2) * logit_scale
                masked = logits.masked_fill(~mask, float("-inf"))
                self.max_logit = masked.amax().float()
        return out.movedim(-2, -3)
