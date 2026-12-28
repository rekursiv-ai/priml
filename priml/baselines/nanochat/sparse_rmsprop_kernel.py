"""RMSProp over a table's marked rows, as Triton kernels.

Triton parses source annotations as device code. Keep tuple annotations quoted
and omit future annotations, which makes the formatter remove those quotes.
"""

from functools import lru_cache
from typing import TYPE_CHECKING, Final

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from triton import language
    from triton.language.extra.cuda import libdevice

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")
    libdevice = lazy_import("triton.language.extra.cuda.libdevice")


INACTIVE_BLOCK: Final = 1024
"""Rows per program in the inactive-moment kernel."""

SPARSE_WARPS: Final = 1
"""Warps per program for inactive-moment and active-row kernels."""

BITMAP_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int32)
"""Bitmap element types supported by the inactive-moment kernel."""


def sparse_rmsprop_rows_cuda(  # noqa: PLR0917 -- Each sparse kernel operand requires a positional argument.
    parameter: Tensor,
    gradient: Tensor,
    second_moment: Tensor,
    bitmap: Tensor,
    index: Tensor,
    count: Tensor,
    step: Tensor,
    lr: Tensor,
    beta2: Tensor,
    eps: Tensor,
    *,
    programs: int = 8192,
    block_w: int = 512,
) -> None:
    """Decay idle moments, then update compacted rows with a fixed reduction width.

    Args:
      parameter: Contiguous two-dimensional embedding table.
      gradient: Table gradients matching ``parameter``.
      second_moment: FP32 rowwise state shaped ``[rows, 1]``.
      bitmap: Zero-or-one active flag per row.
      index: The active rows, compacted.
      count: Scalar active-row count.
      step: Scalar update count, for the bias correction.
      lr: Scalar learning rate.
      beta2: Scalar second-moment decay.
      eps: Scalar denominator floor.
      programs: Programs sharing the active rows.
      block_w: Lanes per program; a row must fit in one block.

    Raises:
      ValueError: The bitmap's dtype or the table's width does not fit the kernels.

    """
    (rows, cols) = parameter.shape
    if bitmap.dtype not in BITMAP_DTYPES:
        raise ValueError(
            f"the inactive sweep LOADS the bitmap from a kernel, so its dtype must be "
            f"one of {BITMAP_DTYPES}, got {bitmap.dtype}",
        )
    if cols > block_w:
        raise ValueError(
            f"row width {cols} exceeds the {block_w}-lane block; one row must fit in "
            "one block because the kernel reduces a row per iteration",
        )
    # Use a shape-derived grid to avoid device synchronization and preserve graph
    # capture.
    _compiled_inactive_moment()[(rows + INACTIVE_BLOCK - 1) // INACTIVE_BLOCK,](
        buffers=(second_moment, bitmap, beta2),
        n_rows=rows,
        block=INACTIVE_BLOCK,
        num_warps=SPARSE_WARPS,
    )
    _compiled_sparse_rmsprop()[programs,](
        buffers=(
            parameter,
            gradient,
            second_moment,
            index,
            count,
            step,
            lr,
            beta2,
            eps,
        ),
        n_cols=cols,
        programs=programs,
        block_w=block_w,
        num_warps=SPARSE_WARPS,
    )


@lru_cache(maxsize=1)
def _compiled_inactive_moment() -> "triton.JITFunction[..., object]":
    return jit_kernel(_inactive_moment_rows_triton)


def _inactive_moment_rows_triton(
    buffers: "tuple[language.tensor[language.pointer_type], ...]",
    n_rows: int,
    block: "language.constexpr",
) -> None:
    """Decay idle row moments using stable lerp; preserve active moments."""
    (v_ptr, bitmap_ptr, beta2_ptr) = buffers
    pid = language.program_id(0)
    offs = pid * block + language.arange(0, block)
    mask = offs < n_rows

    beta2 = language.load(beta2_ptr)
    dirty = language.load(bitmap_ptr + offs, mask=mask, other=0)
    v_old = language.load(v_ptr + offs, mask=mask, other=0.0).to(language.float32)

    one = 1.0
    weight = one - beta2
    mean = 0.0
    take_end = language.abs(weight) >= 0.5
    start = language.where(take_end, mean, v_old)
    coeff = language.where(take_end, -(one - weight), weight)
    v_new = language.fma(coeff, mean - v_old, start)

    keep = dirty != 0
    language.store(v_ptr + offs, language.where(keep, v_old, v_new), mask=mask)


@lru_cache(maxsize=1)
def _compiled_sparse_rmsprop() -> "triton.JITFunction[..., object]":
    return jit_kernel(_sparse_rmsprop_rows_triton)


def _sparse_rmsprop_rows_triton(
    buffers: "tuple[language.tensor[language.pointer_type], ...]",
    n_cols: "language.constexpr",
    programs: "language.constexpr",
    block_w: "language.constexpr",
) -> None:
    """Update active moments and weights with bias correction and fused arithmetic."""
    (
        p_ptr,
        grad_ptr,
        v_ptr,
        index_ptr,
        count_ptr,
        step_ptr,
        lr_ptr,
        beta2_ptr,
        eps_ptr,
    ) = buffers
    pid = language.program_id(0)
    count = language.load(count_ptr)
    step = language.load(step_ptr)
    lr = language.load(lr_ptr)
    beta2 = language.load(beta2_ptr)
    eps = language.load(eps_ptr)
    offs = language.arange(0, block_w)
    mask = offs < n_cols

    slot = pid
    while slot < count:
        row = language.load(index_ptr + slot).to(language.int64)
        base = row * n_cols

        grad = language.load(grad_ptr + base + offs, mask=mask, other=0.0).to(
            language.float32,
        )
        v_old = language.load(v_ptr + row).to(language.float32)

        mean = language.sum(language.where(mask, grad * grad, 0.0), axis=0) / n_cols
        one = 1.0
        weight = one - beta2
        take_end = language.abs(weight) >= 0.5
        start = language.where(take_end, mean, v_old)
        coeff = language.where(take_end, -(one - weight), weight)
        v_new = language.fma(coeff, mean - v_old, start)

        bias2 = one - libdevice.pow(beta2, step.to(language.float32))
        denom = language.sqrt_rn(v_new / bias2) + eps
        term = grad / denom
        pv = language.load(p_ptr + base + offs, mask=mask, other=0.0).to(
            language.float32,
        )
        pv = language.fma(term, -lr, pv)

        language.store(p_ptr + base + offs, pv.to(p_ptr.dtype.element_ty), mask=mask)
        language.store(v_ptr + row, v_new)
        slot += programs
