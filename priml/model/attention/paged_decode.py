"""Decode over a page pool: one query a sequence, its keys split across programs.

``flash.paged_attention`` runs every decode step here, one query a sequence. A
program attends one sequence's queries of one key head over one span of its keys,
all the query heads that share the key head at once; a second kernel joins the
spans by their log-sum-exps. Splitting the keys keeps the device busy when a
step has few sequences: one layer of a Qwen3-0.6B decode, ~850 keys on an RTX
5090, took 3.6 us at 1 sequence (torch's FA2 14.2, flash-attn 2 12.5) and
1,087 us at 512 (torch's FA2 1,104).

Triton is imported at first launch, so importing this module needs nothing.

References:
  https://crfm.stanford.edu/2023/10/12/flashdecoding.html
    Flash-Decoding: split the keys, then rescale and sum the partial outputs.

"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from triton import language

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")


@torch.library.custom_op("priml::paged_decode", mutates_args=())
def paged_decode(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    *,
    window: int,
    scale: float | None,
) -> Tensor:
    """Attend each sequence's one query over the keys its pages hold.

    Args:
      q: Queries ``[B, H, D]``, one a sequence; ``D`` a power of two of at least
        16.
      k: Key pool ``[N, page_size, H_kv, D]``; ``H_kv`` divides ``H``.
      v: Value pool, shaped like ``k``.
      seqused_k: Int32 ``[B]`` keys each sequence holds; one with none reads
        zeros.
      page_table: Int32 ``[B, P]`` pages of each sequence, in order.
      window: Previous keys each query reaches, plus itself; -1 for all.
      scale: Logit scale; None is ``D**-0.5``.

    Returns:
      out: ``[B, H, D]``.

    """
    return _launch(
        q,
        k,
        v,
        seqused_k=seqused_k,
        page_table=page_table,
        window=window,
        scale=scale,
        splits=_splits(q.shape[0], k.shape[2], q.device),
    )


@paged_decode.register_fake
def _paged_decode_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    *,
    window: int,
    scale: float | None,
) -> Tensor:
    del k, v, seqused_k, page_table, window, scale
    return torch.empty_like(q, memory_format=torch.contiguous_format)


# Measured on an RTX 5090 (170 processors, 8 key heads, ~850 keys a sequence): the
# fastest split count at 16-128 sequences, and within 7% of it at 1-8.
def _splits(rows: int, heads_kv: int, device: torch.device) -> int:
    """Split each sequence's keys until the programs fill eight per processor."""
    programs = 8 * torch.cuda.get_device_properties(device).multi_processor_count
    splits = 16
    while splits > 1 and rows * heads_kv * splits > programs:
        splits //= 2
    return splits


def _launch(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    seqused_k: Tensor,
    page_table: Tensor,
    window: int,
    scale: float | None,
    splits: int,
) -> Tensor:
    """Run the split kernel, and the join when the keys were split."""
    rows, heads, dim = q.shape
    heads_kv = k.shape[2]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    partial = q.new_empty((rows, heads, splits, dim), dtype=torch.float32)
    lse = q.new_empty((rows, heads, splits), dtype=torch.float32)
    _kernels()[0][(rows, heads_kv, splits)](
        q,
        k,
        v,
        seqused_k,
        page_table,
        out if splits == 1 else partial,
        lse,
        logit_scale=dim**-0.5 if scale is None else scale,
        window=window,
        q_b=q.stride(0),
        q_h=q.stride(1),
        kv_n=k.stride(0),
        kv_p=k.stride(1),
        kv_h=k.stride(2),
        table_b=page_table.stride(0),
        page_size=k.shape[1],
        groups=heads // heads_kv,
        groups_padded=max(16, triton.next_power_of_2(heads // heads_kv)),
        dim=dim,
        splits=splits,
        block_n=64,
    )
    if splits > 1:
        _kernels()[1][(rows * heads,)](partial, lse, out, dim=dim, splits=splits)
    return out


@cache
def _kernels() -> tuple[
    triton.JITFunction[..., object],
    triton.JITFunction[..., object],
]:
    """Jit both kernels once, on first use; importing needs no Triton."""
    return jit_kernel(_split_triton), jit_kernel(_join_triton)


# With one split it writes the output; with more, each span's normalized output and log-
# sum-exp, for the join.
def _split_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    q_ptr: language.tensor,
    k_ptr: language.tensor,
    v_ptr: language.tensor,
    seqused_ptr: language.tensor,
    table_ptr: language.tensor,
    out_ptr: language.tensor,
    lse_ptr: language.tensor,
    *,
    logit_scale: float,
    q_b: int,
    q_h: int,
    kv_n: int,
    kv_p: int,
    kv_h: int,
    table_b: int,
    window: language.constexpr,
    page_size: language.constexpr,
    groups: language.constexpr,
    groups_padded: language.constexpr,
    dim: language.constexpr,
    splits: language.constexpr,
    block_n: language.constexpr,
) -> None:
    """Attend one span of one sequence's keys for the query heads of one key head."""
    b = language.program_id(0)
    head_kv = language.program_id(1)
    split = language.program_id(2)
    used = language.load(seqused_ptr + b)
    first = language.maximum(used - 1 - window, 0) if window >= 0 else 0
    span = ((used - first + splits - 1) // splits + block_n - 1) // block_n * block_n
    start = first + split * span
    end = language.minimum(start + span, used)
    g = language.arange(0, groups_padded)
    d = language.arange(0, dim)
    heads = head_kv * groups + g
    live = g < groups
    q = language.load(
        q_ptr + b * q_b + heads[:, None] * q_h + d[None, :],
        mask=live[:, None],
        other=0.0,
    )
    m = language.full((groups_padded,), float("-inf"), dtype=language.float32)
    total = language.zeros((groups_padded,), dtype=language.float32)
    acc = language.zeros((groups_padded, dim), dtype=language.float32)
    for n0 in range(start, end, block_n):
        n = n0 + language.arange(0, block_n)
        held = n < end
        page = language.load(
            table_ptr + b * table_b + n // page_size,
            mask=held,
            other=0,
        )
        rows = page.to(language.int64) * kv_n + (n % page_size) * kv_p + head_kv * kv_h
        keys = language.load(
            k_ptr + rows[:, None] + d[None, :],
            mask=held[:, None],
            other=0.0,
        )
        logits = language.dot(q, language.trans(keys)) * logit_scale
        logits = language.where(held[None, :], logits, float("-inf"))
        m_new = language.maximum(m, language.max(logits, 1))
        p = language.exp(logits - m_new[:, None])
        alpha = language.exp(m - m_new)
        values = language.load(
            v_ptr + rows[:, None] + d[None, :],
            mask=held[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + language.dot(p.to(values.dtype), values)
        total = total * alpha + language.sum(p, 1)
        m = m_new
    # A span with no keys, a graph's padding row among them, writes zeros and an lse
    # of -inf, which the join weighs at zero. Dividing by its total of 0 and taking
    # its log would make NaN and -inf of the zeros.
    empty = total == 0
    total = language.where(empty, 1.0, total)
    out = acc / total[:, None]
    row = b * groups * language.num_programs(1) + heads
    if splits == 1:
        language.store(
            out_ptr + row[:, None] * dim + d[None, :],
            out,
            mask=live[:, None],
        )
    else:
        language.store(
            out_ptr + (row[:, None] * splits + split) * dim + d[None, :],
            out,
            mask=live[:, None],
        )
        language.store(
            lse_ptr + row * splits + split,
            language.where(empty, float("-inf"), m + language.log(total)),
            mask=live,
        )


def _join_triton(
    partial_ptr: language.tensor,
    lse_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    dim: language.constexpr,
    splits: language.constexpr,
) -> None:
    """Weigh one head's span outputs by their share of its keys' total."""
    row = language.program_id(0)
    s = language.arange(0, splits)
    d = language.arange(0, dim)
    lse = language.load(lse_ptr + row * splits + s)
    top = language.max(lse, 0)
    # A head with no keys has every lse -inf; -inf minus -inf would be NaN.
    weight = language.exp(lse - language.where(top == float("-inf"), 0.0, top))
    parts = language.load(partial_ptr + (row * splits + s[:, None]) * dim + d[None, :])
    total = language.sum(weight, 0)
    out = language.sum(parts * weight[:, None], 0) / language.where(
        total == 0,
        1.0,
        total,
    )
    language.store(out_ptr + row * dim + d, out)
