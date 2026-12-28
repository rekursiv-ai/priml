"""Tests of the sparse RMSProp kernels against the CPU reference."""

from collections.abc import Callable
from unittest.mock import MagicMock, patch

import re

from torch import Tensor
from triton import language
from triton.language.extra.cuda import libdevice

import pytest
import torch

from priml.baselines.nanochat import optimizers, sparse_rmsprop_kernel
from priml.testing.triton_interpreter import triton_interpreter


def _unjitted(function: Callable[..., object]) -> Callable[..., object]:
    return function


def test_the_sparse_kernels_compile_their_own_triton_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sparse_rmsprop_kernel, "jit_kernel", _unjitted)
    for build in (
        sparse_rmsprop_kernel._compiled_inactive_moment,
        sparse_rmsprop_kernel._compiled_sparse_rmsprop,
    ):
        build.cache_clear()
    try:
        assert (
            sparse_rmsprop_kernel._compiled_inactive_moment()
            is sparse_rmsprop_kernel._inactive_moment_rows_triton
        )
        assert (
            sparse_rmsprop_kernel._compiled_sparse_rmsprop()
            is sparse_rmsprop_kernel._sparse_rmsprop_rows_triton
        )
    finally:
        sparse_rmsprop_kernel._compiled_inactive_moment.cache_clear()
        sparse_rmsprop_kernel._compiled_sparse_rmsprop.cache_clear()


def _interpreted_pow(
    base: language.tensor,
    exponent: language.tensor,
) -> language.tensor:
    return language.exp(exponent * language.log(base))


@pytest.mark.parametrize("beta2", [0.25, 0.9])
def test_the_sparse_kernels_match_the_cpu_reference_under_the_triton_interpreter(
    monkeypatch: pytest.MonkeyPatch,
    beta2: float,
) -> None:
    """Triton's CPU interpreter runs the launcher and both kernel bodies.

    Both sides of the kernels' ``lerp`` switch at one half are taken, two
    programs share three marked rows, and one lane of each block is masked.
    """
    # libdevice's ``pow`` has no twin in ``triton.language`` to interpret.
    monkeypatch.setattr(libdevice, "pow", _interpreted_pow)
    torch.manual_seed(41)
    parameter, gradient = torch.randn(5, 3), torch.randn(5, 3)
    # sparse_rmsprop_rows keeps one FP32 second moment per row: [rows, 1].
    moment = torch.rand(5, 1)
    bitmap = torch.tensor([1, 0, 1, 1, 0], dtype=torch.uint8)
    index = torch.zeros(5, dtype=torch.int32)
    count = torch.zeros((), dtype=torch.int32)
    scratch = torch.zeros(6, dtype=torch.int32)
    scalars = {
        name: torch.tensor(value, dtype=torch.float32)
        for name, value in (("step", 3), ("lr", 0.1), ("beta2", beta2), ("eps", 0.01))
    }
    expected_parameter, expected_moment = parameter.clone(), moment.clone()
    optimizers.sparse_rmsprop_rows(
        expected_parameter,
        gradient,
        expected_moment,
        bitmap,
        index,
        count,
        scratch,
        scalars,
    )
    with triton_interpreter(
        sparse_rmsprop_kernel._compiled_inactive_moment,
        sparse_rmsprop_kernel._compiled_sparse_rmsprop,
    ):
        sparse_rmsprop_kernel.sparse_rmsprop_rows_cuda(
            parameter,
            gradient,
            moment,
            bitmap,
            index,
            count,
            scalars["step"],
            scalars["lr"],
            scalars["beta2"],
            scalars["eps"],
            programs=2,
            block_w=4,
        )
    torch.testing.assert_close(parameter, expected_parameter)
    torch.testing.assert_close(moment, expected_moment)


def test_sparse_cuda_launcher_passes_all_buffers_and_fixed_grid() -> None:
    parameter = torch.ones(3, 512)
    gradient = torch.ones_like(parameter)
    moment = torch.zeros(3, 1)  # sparse_rmsprop_rows_cuda uses [rows, 1] moments.
    bitmap = torch.tensor([0, 1, 0], dtype=torch.uint8)
    index = torch.zeros(3, dtype=torch.int32)
    count = torch.zeros((), dtype=torch.int32)
    scalars = {name: torch.zeros(()) for name in ("step", "lr", "beta2", "eps")}
    inactive_launch = MagicMock()
    sparse_launch = MagicMock()
    inactive_grid = MagicMock(return_value=inactive_launch)
    sparse_grid = MagicMock(return_value=sparse_launch)
    inactive_kernel = MagicMock(__getitem__=inactive_grid)
    sparse_kernel = MagicMock(__getitem__=sparse_grid)
    with (
        patch.object(
            sparse_rmsprop_kernel,
            "_compiled_inactive_moment",
            return_value=inactive_kernel,
        ) as compiled_inactive,
        patch.object(
            sparse_rmsprop_kernel,
            "_compiled_sparse_rmsprop",
            return_value=sparse_kernel,
        ) as compiled_sparse,
    ):
        sparse_rmsprop_kernel.sparse_rmsprop_rows_cuda(
            parameter,
            gradient,
            moment,
            bitmap,
            index,
            count,
            scalars["step"],
            scalars["lr"],
            scalars["beta2"],
            scalars["eps"],
        )
    assert compiled_inactive.call_count == 1
    assert compiled_sparse.call_count == 1
    inactive_grid.assert_called_once_with((1,))
    inactive_launch.assert_called_once_with(
        buffers=(moment, bitmap, scalars["beta2"]),
        n_rows=3,
        block=sparse_rmsprop_kernel.INACTIVE_BLOCK,
        num_warps=sparse_rmsprop_kernel.SPARSE_WARPS,
    )
    sparse_grid.assert_called_once_with((8192,))
    sparse_launch.assert_called_once_with(
        buffers=(
            parameter,
            gradient,
            moment,
            index,
            count,
            scalars["step"],
            scalars["lr"],
            scalars["beta2"],
            scalars["eps"],
        ),
        n_cols=512,
        programs=8192,
        block_w=512,
        num_warps=sparse_rmsprop_kernel.SPARSE_WARPS,
    )


@pytest.mark.parametrize(("rows", "grid"), [(1024, 1), (1025, 2)])
def test_sparse_cuda_inactive_grid_covers_row_boundaries(rows: int, grid: int) -> None:
    parameter = torch.ones(rows, 2)
    inactive_grid = MagicMock()
    inactive_kernel = MagicMock(__getitem__=inactive_grid)
    sparse_kernel = MagicMock()
    with (
        patch.object(
            sparse_rmsprop_kernel,
            "_compiled_inactive_moment",
            return_value=inactive_kernel,
        ),
        patch.object(
            sparse_rmsprop_kernel,
            "_compiled_sparse_rmsprop",
            return_value=sparse_kernel,
        ),
    ):
        sparse_rmsprop_kernel.sparse_rmsprop_rows_cuda(
            parameter,
            torch.ones_like(parameter),
            torch.zeros(rows, 1),
            torch.zeros(rows, dtype=torch.uint8),
            torch.zeros(rows, dtype=torch.int32),
            torch.zeros((), dtype=torch.int32),
            *(torch.zeros(()) for _ in range(4)),
        )
    inactive_grid.assert_called_once_with((grid,))


@pytest.mark.parametrize(
    ("bitmap", "block_w", "message"),
    [
        (
            torch.zeros(3, dtype=torch.float32),
            512,
            (
                f"the inactive sweep LOADS the bitmap from a kernel, so its dtype must be "
                f"one of {sparse_rmsprop_kernel.BITMAP_DTYPES}, got torch.float32"
            ),
        ),
        (
            torch.zeros(3, dtype=torch.uint8),
            2,
            (
                "row width 4 exceeds the 2-lane block; one row must fit in one block "
                "because the kernel reduces a row per iteration"
            ),
        ),
    ],
)
def test_sparse_cuda_rejects_invalid_kernel_geometry(
    bitmap: Tensor,
    block_w: int,
    message: str,
) -> None:
    parameter = torch.ones(3, 4)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        sparse_rmsprop_kernel.sparse_rmsprop_rows_cuda(
            parameter,
            torch.ones_like(parameter),
            # sparse_rmsprop_rows_cuda takes one FP32 second moment per row.
            torch.zeros(3, 1),
            bitmap,
            torch.zeros(3, dtype=torch.int32),
            torch.zeros((), dtype=torch.int32),
            *(torch.zeros(()) for _ in range(4)),
            block_w=block_w,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
