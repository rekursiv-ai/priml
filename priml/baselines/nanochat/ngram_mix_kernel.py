"""The fused n-gram table gather, its backward and the sink clear, as Triton kernels.

Triton parses source annotations as device code. Keep tuple annotations quoted
and omit future annotations, which makes the formatter remove those quotes.
"""

from functools import lru_cache
from typing import TYPE_CHECKING

import math

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from triton import language

    import triton
else:
    from wrapt import lazy_import

    # Triton adds 100 ms median on the benchmark host after torch (five fresh processes,
    # Python 3.14/Triton 3.6); CPU embeddings never need its CUDA kernels.
    triton = lazy_import("triton")
    language = lazy_import("triton.language")


def mix_forward_cuda(
    v: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
) -> Tensor:
    """Gather and mix up to two factored n-gram sources in one launch.

    Args:
      v: Contiguous values shaped ``[batch, tokens, heads, channels]``.
      gates: Per-head gate logits for one or two n-gram sources.
      weights: Two half-width embedding tables per source.
      indices: Flattenable int64 lookup indices for each table.

    Returns:
      values: Mixed values with the shape and dtype of ``v``.

    """
    (b, t, h, d) = v.shape
    half = h * d // 2
    tile = math.gcd(d, half)
    (g, w, i) = (
        gates if len(gates) == 2 else [gates[0], gates[0]],
        _pad_ngram_sources(weights, 4),
        _pad_ngram_sources(indices, 4),
    )
    out = torch.empty_like(v)
    _compiled_ngram_forward()[triton.cdiv(b * t, 16),](
        buffers=(v, out, g[0], g[1], *w, *i),
        n_rows=b * t,
        n_head=h,
        dimensions=(half, tile, h * d // tile, d, len(gates)),
        block=16,
        num_warps=4,
        num_stages=1,
    )
    return out


def mix_backward_cuda(
    dv: Tensor,
    gates: list[Tensor],
    weights: list[Tensor],
    indices: list[Tensor],
    sinks: list[Tensor],
    *,
    bitmaps: list[Tensor] | None = None,
) -> list[Tensor]:
    """Compute gate gradients, scatter table gradients, and optionally mark rows.

    Args:
      dv: Gradient of the mixed values.
      gates: The forward's gate logits.
      weights: The forward's tables.
      indices: The forward's lookup indices.
      sinks: FP32 gradient buffers the table gradients are added into.
      bitmaps: Row flags to mark, one tensor per table; None marks none.

    Returns:
      grads: Each gate's gradient, in its shape and dtype.

    """
    (b, t, h, d) = dv.shape
    half = h * d // 2
    tile = math.gcd(d, half)
    grads = [torch.empty_like(g) for g in gates]
    (g, w, i, s, dg) = (
        gates if len(gates) == 2 else [gates[0], gates[0]],
        _pad_ngram_sources(weights, 4),
        _pad_ngram_sources(indices, 4),
        _pad_ngram_sources(sinks, 4),
        grads if len(grads) == 2 else [grads[0], grads[0]],
    )
    mark = bitmaps is not None
    bm = _pad_ngram_sources(list(bitmaps), 4) if bitmaps is not None else s
    _compiled_ngram_backward()[triton.cdiv(b * t, 16),](
        buffers=(dv.contiguous(), g[0], g[1], *w, *i, dg[0], dg[1], *s, *bm),
        mark=mark,
        n_rows=b * t,
        n_head=h,
        dimensions=(half, tile, h * d // tile, d, len(gates)),
        block=16,
        num_warps=4,
        num_stages=1,
    )
    return grads


def clear_marked_sinks_cuda(
    sinks: list[Tensor],
    bitmaps: list[Tensor],
    rows_per_program: int = 8,
) -> None:
    """Clear marked rows in every fused table, replacing dense ``sink.zero_()``.

    Args:
      sinks: Persistent table-gradient buffers.
      bitmaps: One row-flag tensor per buffer, cleared with its rows.
      rows_per_program: Rows one program scans; it must divide each table's.

    Raises:
      ValueError: A table's rows are not a multiple of ``rows_per_program``.

    """
    for sink, bitmap in zip(sinks, bitmaps, strict=True):
        (rows, cols) = sink.shape
        if rows % rows_per_program:
            raise ValueError(
                f"{rows} rows is not divisible by {rows_per_program}; the clear omits a "
                "bounds mask and would read past the table",
            )
        _compiled_sink_clear()[rows // rows_per_program,](
            buffers=(sink, bitmap),
            n_cols=cols,
            block=triton.next_power_of_2(cols),
            rows_per_program=rows_per_program,
            num_warps=1,
        )


def _pad_ngram_sources(values: list[Tensor], length: int) -> list[Tensor]:
    return values + [values[0]] * (length - len(values))


@lru_cache(maxsize=1)
def _compiled_ngram_forward() -> "triton.JITFunction[..., object]":
    return jit_kernel(_ngram_mix_fwd_triton)


def _ngram_mix_fwd_triton(
    buffers: "tuple[language.tensor, ...]",
    n_rows: int,
    n_head: int,
    dimensions: "tuple[language.constexpr, ...]",
    block: "language.constexpr",
) -> None:
    """Gather factored n-gram tables and add gated values in one pass."""
    (
        v_ptr,
        out_ptr,
        gl0_ptr,
        gl1_ptr,
        w0_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,
        i0_ptr,
        i1_ptr,
        i2_ptr,
        i3_ptr,
    ) = buffers
    half: language.constexpr = dimensions[0]
    tile: language.constexpr = dimensions[1]
    nt: language.constexpr = dimensions[2]
    hd: language.constexpr = dimensions[3]
    ns: language.constexpr = dimensions[4]
    pid = language.program_id(0)
    rows = pid * block + language.arange(0, block)
    rmask = rows < n_rows
    j = language.arange(0, tile)
    rm2 = rmask[:, None]
    i0 = language.load(i0_ptr + rows, mask=rmask, other=0)
    i1 = language.load(i1_ptr + rows, mask=rmask, other=0)
    (i2, i3) = (i0, i1)
    if ns > 1:
        i2 = language.load(i2_ptr + rows, mask=rmask, other=0)
        i3 = language.load(i3_ptr + rows, mask=rmask, other=0)
    for t in language.static_range(nt):
        head = t * tile // hd
        tab = t * tile // half
        loc = t * tile - tab * half
        voff = rows[:, None] * (nt * tile) + (t * tile + j[None, :])
        acc = language.load(v_ptr + voff, mask=rm2, other=0.0).to(language.float32)
        g0 = language.load(gl0_ptr + rows * n_head + head, mask=rmask, other=0.0).to(
            language.float32,
        )
        gate0 = 2.0 * language.sigmoid(g0)
        idx0 = i0 if tab == 0 else i1
        wp0 = w0_ptr if tab == 0 else w1_ptr
        w0v = language.load(
            wp0 + (idx0[:, None] * half + (loc + j[None, :])),
            mask=rm2,
            other=0.0,
        )
        acc += gate0[:, None] * w0v.to(language.float32)
        if ns > 1:
            g1 = language.load(
                gl1_ptr + rows * n_head + head,
                mask=rmask,
                other=0.0,
            ).to(language.float32)
            gate1 = 2.0 * language.sigmoid(g1)
            idx1 = i2 if tab == 0 else i3
            wp1 = w2_ptr if tab == 0 else w3_ptr
            w1v = language.load(
                wp1 + (idx1[:, None] * half + (loc + j[None, :])),
                mask=rm2,
                other=0.0,
            )
            acc += gate1[:, None] * w1v.to(language.float32)
        language.store(out_ptr + voff, acc, mask=rm2)


@lru_cache(maxsize=1)
def _compiled_ngram_backward() -> "triton.JITFunction[..., object]":
    return jit_kernel(_ngram_mix_bwd_triton)


def _ngram_mix_bwd_triton(  # noqa: PLR0917 -- Triton JIT binds the kernel operands by position.
    buffers: "tuple[language.tensor, ...]",
    n_rows: int,
    n_head: int,
    dimensions: "tuple[language.constexpr, ...]",
    block: "language.constexpr",
    mark: "language.constexpr" = False,
) -> None:
    """Compute gate gradients and atomically scatter FP32 table gradients."""
    (
        dv_ptr,
        gl0_ptr,
        gl1_ptr,
        w0_ptr,
        w1_ptr,
        w2_ptr,
        w3_ptr,
        i0_ptr,
        i1_ptr,
        i2_ptr,
        i3_ptr,
        dg0_ptr,
        dg1_ptr,
        s0_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        b0_ptr,
        b1_ptr,
        b2_ptr,
        b3_ptr,
    ) = buffers
    half: language.constexpr = dimensions[0]
    tile: language.constexpr = dimensions[1]
    nt: language.constexpr = dimensions[2]
    hd: language.constexpr = dimensions[3]
    ns: language.constexpr = dimensions[4]
    pid = language.program_id(0)
    rows = pid * block + language.arange(0, block)
    rmask = rows < n_rows
    j = language.arange(0, tile)
    rm2 = rmask[:, None]
    subs: language.constexpr = hd // tile
    i0 = language.load(i0_ptr + rows, mask=rmask, other=0)
    i1 = language.load(i1_ptr + rows, mask=rmask, other=0)
    mark0a = rmask & (i0 != -1)
    mark0b = rmask & (i1 != -1)
    keep0a = language.broadcast_to(mark0a[:, None], [block, tile])
    keep0b = language.broadcast_to(mark0b[:, None], [block, tile])
    (i2, i3) = (i0, i1)
    (keep1a, keep1b) = (keep0a, keep0b)
    (mark1a, mark1b) = (mark0a, mark0b)
    if ns > 1:
        i2 = language.load(i2_ptr + rows, mask=rmask, other=0)
        i3 = language.load(i3_ptr + rows, mask=rmask, other=0)
        mark1a = rmask & (i2 != -1)
        mark1b = rmask & (i3 != -1)
        keep1a = language.broadcast_to(mark1a[:, None], [block, tile])
        keep1b = language.broadcast_to(mark1b[:, None], [block, tile])
    # Mark under the same row predicate as the gradient atomic, once before channel
    # loops.
    if mark:
        one_u8 = language.full((block,), 1, language.uint8)
        language.store(b0_ptr + i0, one_u8, mask=mark0a)
        language.store(b1_ptr + i1, one_u8, mask=mark0b)
        if ns > 1:
            language.store(b2_ptr + i2, one_u8, mask=mark1a)
            language.store(b3_ptr + i3, one_u8, mask=mark1b)
    for h in language.static_range(nt // subs):
        g0 = language.load(gl0_ptr + rows * n_head + h, mask=rmask, other=0.0).to(
            language.float32,
        )
        s0 = language.sigmoid(g0)
        gate0 = 2.0 * s0
        acc0 = language.zeros([block], language.float32)
        (s1, gate1, acc1) = (s0, gate0, acc0)
        if ns > 1:
            g1 = language.load(gl1_ptr + rows * n_head + h, mask=rmask, other=0.0).to(
                language.float32,
            )
            s1 = language.sigmoid(g1)
            gate1 = 2.0 * s1
            acc1 = language.zeros([block], language.float32)
        for sub in language.static_range(subs):
            t = h * subs + sub
            tab = t * tile // half
            loc = t * tile - tab * half
            voff = rows[:, None] * (nt * tile) + (t * tile + j[None, :])
            dv = language.load(dv_ptr + voff, mask=rm2, other=0.0).to(language.float32)
            idx0 = i0 if tab == 0 else i1
            wp0 = w0_ptr if tab == 0 else w1_ptr
            sp0 = s0_ptr if tab == 0 else s1_ptr
            k0 = keep0a if tab == 0 else keep0b
            woff0 = idx0[:, None] * half + (loc + j[None, :])
            w0v = language.load(wp0 + woff0, mask=rm2, other=0.0).to(language.float32)
            acc0 += language.sum(dv * w0v, 1)
            language.atomic_add(
                sp0 + woff0,
                dv * gate0[:, None],
                mask=k0,
                sem="relaxed",
            )
            if ns > 1:
                idx1 = i2 if tab == 0 else i3
                wp1 = w2_ptr if tab == 0 else w3_ptr
                sp1 = s2_ptr if tab == 0 else s3_ptr
                k1 = keep1a if tab == 0 else keep1b
                woff1 = idx1[:, None] * half + (loc + j[None, :])
                w1v = language.load(wp1 + woff1, mask=rm2, other=0.0).to(
                    language.float32,
                )
                acc1 += language.sum(dv * w1v, 1)
                language.atomic_add(
                    sp1 + woff1,
                    dv * gate1[:, None],
                    mask=k1,
                    sem="relaxed",
                )
        language.store(
            dg0_ptr + rows * n_head + h,
            acc0 * (2.0 * s0 * (1.0 - s0)),
            mask=rmask,
        )
        if ns > 1:
            language.store(
                dg1_ptr + rows * n_head + h,
                acc1 * (2.0 * s1 * (1.0 - s1)),
                mask=rmask,
            )


@lru_cache(maxsize=1)
def _compiled_sink_clear() -> "triton.JITFunction[..., object]":
    return jit_kernel(_clear_marked_sink_triton)


def _clear_marked_sink_triton(
    buffers: "tuple[language.tensor, ...]",
    n_cols: int,
    block: "language.constexpr",
    rows_per_program: "language.constexpr",
) -> None:
    """Clear marked rows with one warp; multiple warps can race on flag reset."""
    (sink_ptr, bitmap_ptr) = buffers
    pid = language.program_id(0)
    cols = language.arange(0, block)
    mask = cols < n_cols
    for k in language.static_range(rows_per_program):
        row = pid * rows_per_program + k
        if language.load(bitmap_ptr + row) != 0:
            language.store(sink_ptr + row * n_cols + cols, 0.0, mask=mask)
            language.store(bitmap_ptr + row, language.full((), 0, language.uint8))
