"""Fused query/key RMS normalization and rotary embedding, as Triton kernels.

Triton parses source annotations as device code. Keep tuple annotations quoted
and omit future annotations, which makes the formatter remove those quotes.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from triton import language
    from triton.language.extra.cuda import libdevice
    from triton.runtime.autotuner import Autotuner

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")
    libdevice = lazy_import("triton.language.extra.cuda.libdevice")


def qk_forward_cuda(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> "tuple[Tensor, Tensor]":
    """Launch fused query/key RMS normalization and rotary embeddings.

    Args:
      q: Queries shaped ``[batch, tokens, heads, channels]``.
      k: Keys with the same shape.
      cos: Rotary cosine factors by position and half-channel.
      sin: Rotary sine factors matching ``cos``.

    Returns:
      queries: Contiguous normalized and rotated queries in the input dtype.
      keys: Contiguous normalized and rotated keys in the input dtype.

    """
    (q, k) = (q.contiguous(), k.contiguous())
    (b, t, h, d) = q.shape
    rows = b * t * h

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(rows, meta["block"]),)

    (qo, ko) = (torch.empty_like(q), torch.empty_like(k))
    _compiled_qk_forward()[grid](
        buffers=(q, k, cos.contiguous(), sin.contiguous(), qo, ko),
        n_rows=rows,
        geometry=(h, t),
        constants=(1.1920928955078125e-07, d // 2, rows % 32 == 0),
    )
    return (qo, ko)


def qk_backward_cuda(
    dq: Tensor,
    dk: Tensor,
    q: Tensor,
    k: Tensor,
    *,
    cos: Tensor,
    sin: Tensor,
) -> "tuple[Tensor, Tensor]":
    """Launch inverse rotation and recomputed RMS normalization gradients.

    Args:
      dq: Gradient of the rotated queries.
      dk: Gradient of the rotated keys.
      q: The forward's queries.
      k: The forward's keys.
      cos: The forward's rotary cosine factors.
      sin: The forward's rotary sine factors.

    Returns:
      grad_q: Gradient of ``q``, contiguous, in its dtype.
      grad_k: Gradient of ``k``, contiguous, in its dtype.

    """
    (q, k) = (q.contiguous(), k.contiguous())
    (b, t, h, d) = q.shape
    rows = b * t * h

    def grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(rows, meta["block"]),)

    (qo, ko) = (torch.empty_like(q), torch.empty_like(k))
    _compiled_qk_backward()[grid](
        buffers=(
            dq.contiguous(),
            dk.contiguous(),
            q,
            k,
            cos.contiguous(),
            sin.contiguous(),
            qo,
            ko,
        ),
        n_rows=rows,
        geometry=(h, t),
        constants=(1.1920928955078125e-07, d // 2, rows % 32 == 0),
    )
    return (qo, ko)


@lru_cache(maxsize=1)
def _compiled_qk_forward() -> "Autotuner":
    return triton.autotune(
        configs=[
            triton.Config({"block": b}, num_warps=w, num_stages=1)
            for b in (4, 8, 16, 32)
            for w in (2, 4, 8)
        ],
        key=["n_rows"],
    )(jit_kernel(_qk_norm_rope_fwd_triton))


def _qk_norm_rope_fwd_triton(
    buffers: "tuple[language.tensor, ...]",
    n_rows: int,
    geometry: "tuple[int, int]",
    constants: "tuple[float, language.constexpr, bool]",
    block: "language.constexpr",
) -> None:
    """Normalize and rotate query/key rows, loading each rotary half once."""
    q_ptr, k_ptr, cos_ptr, sin_ptr, qo_ptr, ko_ptr = buffers
    n_head, seq_len = geometry
    eps = constants[0]
    half: language.constexpr = constants[1]
    even: language.constexpr = constants[2]
    pid = language.program_id(0)
    rows = pid * block + language.arange(0, block)
    j = language.arange(0, half)
    base = rows[:, None] * (2 * half) + j[None, :]
    if even:
        q1 = language.load(q_ptr + base).to(language.float32)
        q2 = language.load(q_ptr + base + half).to(language.float32)
        k1 = language.load(k_ptr + base).to(language.float32)
        k2 = language.load(k_ptr + base + half).to(language.float32)
    else:
        m = (rows < n_rows)[:, None]
        q1 = language.load(q_ptr + base, mask=m, other=0.0).to(language.float32)
        q2 = language.load(q_ptr + base + half, mask=m, other=0.0).to(language.float32)
        k1 = language.load(k_ptr + base, mask=m, other=0.0).to(language.float32)
        k2 = language.load(k_ptr + base + half, mask=m, other=0.0).to(language.float32)
    inv_d = 1.0 / (2 * half)
    rq = libdevice.rsqrt(language.sum(q1 * q1 + q2 * q2, 1) * inv_d + eps)[:, None]
    rk = libdevice.rsqrt(language.sum(k1 * k1 + k2 * k2, 1) * inv_d + eps)[:, None]
    pos = rows // n_head % seq_len
    cs_off = pos[:, None] * half + j[None, :]
    if even:
        co = language.load(cos_ptr + cs_off).to(language.float32)
        si = language.load(sin_ptr + cs_off).to(language.float32)
    else:
        m = (rows < n_rows)[:, None]
        co = language.load(cos_ptr + cs_off, mask=m, other=0.0).to(language.float32)
        si = language.load(sin_ptr + cs_off, mask=m, other=0.0).to(language.float32)
    (q1n, q2n) = (q1 * rq, q2 * rq)
    (k1n, k2n) = (k1 * rk, k2 * rk)
    qo1 = q1n * co + q2n * si
    qo2 = q2n * co - q1n * si
    ko1 = k1n * co + k2n * si
    ko2 = k2n * co - k1n * si
    if even:
        language.store(qo_ptr + base, qo1)
        language.store(qo_ptr + base + half, qo2)
        language.store(ko_ptr + base, ko1)
        language.store(ko_ptr + base + half, ko2)
    else:
        m = (rows < n_rows)[:, None]
        language.store(qo_ptr + base, qo1, mask=m)
        language.store(qo_ptr + base + half, qo2, mask=m)
        language.store(ko_ptr + base, ko1, mask=m)
        language.store(ko_ptr + base + half, ko2, mask=m)


@lru_cache(maxsize=1)
def _compiled_qk_backward() -> "Autotuner":
    return triton.autotune(
        configs=[
            triton.Config({"block": b}, num_warps=w, num_stages=1)
            for b in (4, 8, 16, 32)
            for w in (2, 4, 8)
        ],
        key=["n_rows"],
    )(jit_kernel(_qk_norm_rope_bwd_triton))


def _qk_norm_rope_bwd_triton(
    buffers: "tuple[language.tensor, ...]",
    n_rows: int,
    geometry: "tuple[int, int]",
    constants: "tuple[float, language.constexpr, bool]",
    block: "language.constexpr",
) -> None:
    """Undo rotation and differentiate RMS normalization using saved projections."""
    dq_ptr, dk_ptr, q_ptr, k_ptr, cos_ptr, sin_ptr, dqo_ptr, dko_ptr = buffers
    n_head, seq_len = geometry
    eps = constants[0]
    half: language.constexpr = constants[1]
    even: language.constexpr = constants[2]
    pid = language.program_id(0)
    rows = pid * block + language.arange(0, block)
    j = language.arange(0, half)
    base = rows[:, None] * (2 * half) + j[None, :]
    if even:
        q1 = language.load(q_ptr + base).to(language.float32)
        q2 = language.load(q_ptr + base + half).to(language.float32)
        k1 = language.load(k_ptr + base).to(language.float32)
        k2 = language.load(k_ptr + base + half).to(language.float32)
        dq1 = language.load(dq_ptr + base).to(language.float32)
        dq2 = language.load(dq_ptr + base + half).to(language.float32)
        dk1 = language.load(dk_ptr + base).to(language.float32)
        dk2 = language.load(dk_ptr + base + half).to(language.float32)
    else:
        m = (rows < n_rows)[:, None]
        q1 = language.load(q_ptr + base, mask=m, other=0.0).to(language.float32)
        q2 = language.load(q_ptr + base + half, mask=m, other=0.0).to(language.float32)
        k1 = language.load(k_ptr + base, mask=m, other=0.0).to(language.float32)
        k2 = language.load(k_ptr + base + half, mask=m, other=0.0).to(language.float32)
        dq1 = language.load(dq_ptr + base, mask=m, other=0.0).to(language.float32)
        dq2 = language.load(dq_ptr + base + half, mask=m, other=0.0).to(
            language.float32,
        )
        dk1 = language.load(dk_ptr + base, mask=m, other=0.0).to(language.float32)
        dk2 = language.load(dk_ptr + base + half, mask=m, other=0.0).to(
            language.float32,
        )
    pos = rows // n_head % seq_len
    cs_off = pos[:, None] * half + j[None, :]
    if even:
        co = language.load(cos_ptr + cs_off).to(language.float32)
        si = language.load(sin_ptr + cs_off).to(language.float32)
    else:
        m = (rows < n_rows)[:, None]
        co = language.load(cos_ptr + cs_off, mask=m, other=0.0).to(language.float32)
        si = language.load(sin_ptr + cs_off, mask=m, other=0.0).to(language.float32)
    inv_d = 1.0 / (2 * half)
    rq = libdevice.rsqrt(language.sum(q1 * q1 + q2 * q2, 1) * inv_d + eps)[:, None]
    rk = libdevice.rsqrt(language.sum(k1 * k1 + k2 * k2, 1) * inv_d + eps)[:, None]
    (qh1, qh2) = (q1 * rq, q2 * rq)
    (kh1, kh2) = (k1 * rk, k2 * rk)
    gq1 = dq1 * co - dq2 * si
    gq2 = dq1 * si + dq2 * co
    gk1 = dk1 * co - dk2 * si
    gk2 = dk1 * si + dk2 * co
    sq = language.sum(qh1 * gq1 + qh2 * gq2, 1)[:, None]
    sk = language.sum(kh1 * gk1 + kh2 * gk2, 1)[:, None]
    dqr1 = (gq1 - qh1 * inv_d * sq) * rq
    dqr2 = (gq2 - qh2 * inv_d * sq) * rq
    dkr1 = (gk1 - kh1 * inv_d * sk) * rk
    dkr2 = (gk2 - kh2 * inv_d * sk) * rk
    if even:
        language.store(dqo_ptr + base, dqr1)
        language.store(dqo_ptr + base + half, dqr2)
        language.store(dko_ptr + base, dkr1)
        language.store(dko_ptr + base + half, dkr2)
    else:
        m = (rows < n_rows)[:, None]
        language.store(dqo_ptr + base, dqr1, mask=m)
        language.store(dqo_ptr + base + half, dqr2, mask=m)
        language.store(dko_ptr + base, dkr1, mask=m)
        language.store(dko_ptr + base + half, dkr2, mask=m)
