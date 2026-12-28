"""Tests of the exact sums' kernels under Triton's CPU interpreter."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from torch import Tensor

import pytest
import torch

from priml.baselines.craftax.lib import exact_kernel
from priml.baselines.craftax.lib.compat import sum_squares
from priml.loss.policy_gradient import TorchPPO
from priml.testing.launches import RecordingKernel
from priml.testing.triton_interpreter import is_jit, triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Iterator


def test_the_sum_kernels_jit_their_bodies_once_with_the_shared_tree() -> None:
    kernels = exact_kernel._sum_squares_kernels()
    assert exact_kernel._sum_squares_kernels() is kernels
    for kernel, body in (
        (kernels.partials, exact_kernel._sum_squares_partials_triton),
        (kernels.total, exact_kernel._sum_squares_total_triton),
    ):
        assert kernel.fn.__code__ is body.__code__
        tree = cast(object, kernel.fn.__globals__["_halving_tree_triton"])
        assert is_jit(tree)
        assert tree.fn.__code__ is exact_kernel._halving_tree_triton.__code__
    ordered = exact_kernel._ordered_sum_kernel()
    assert exact_kernel._ordered_sum_kernel() is ordered
    assert ordered.fn.__code__ is exact_kernel._ordered_sum_triton.__code__


@pytest.mark.usefixtures("interpreted_kernels")
def test_the_interpreted_sum_of_squares_kernels_follow_the_torch_tree() -> None:
    # A second grid-stride pass needs over 65,536 values, 1.2 s interpreted; the
    # GPU test covers it.
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(300, generator=generator).to(torch.bfloat16)
    assert torch.equal(exact_kernel.sum_squares_cuda(values), sum_squares(values))


@pytest.mark.usefixtures("interpreted_kernels")
def test_the_interpreted_ordered_sum_adds_each_loss_over_the_blocks() -> None:
    partials = torch.zeros(3, len(TorchPPO.Config.LOSS_NAMES))
    partials[:, 0] = torch.tensor([16_777_216.0, 1.0, 1.0])
    partials[:, 1] = torch.tensor([1.0, 2.0, 4.0])
    losses = exact_kernel.ordered_sum_cuda(partials)
    # In block order each lone 1 is lost; the ones added first would give 2 more.
    assert losses.tolist() == [16_777_216.0, 7.0, *[0.0] * 6]


@pytest.mark.usefixtures("float64_default")
@pytest.mark.parametrize(
    ("count", "blocks", "passes"),
    [(256, 1, 1), (257, 2, 1), (65_536, 256, 1), (65_537, 256, 2)],
)
def test_the_sum_of_squares_launches_cover_the_count(
    monkeypatch: pytest.MonkeyPatch,
    count: int,
    blocks: int,
    passes: int,
) -> None:
    """On the meta device, which each buffer a launch makes must follow."""
    partials, total = RecordingKernel(), RecordingKernel()
    kernels = SimpleNamespace(partials=partials, total=total)
    monkeypatch.setattr(exact_kernel, "_sum_squares_kernels", lambda: kernels)
    values = torch.empty(count, dtype=torch.bfloat16, device="meta")
    result = exact_kernel.sum_squares_cuda(values)
    assert (result.shape, result.dtype) == ((), torch.float32)
    options = {"block": 256, "num_warps": 8, **exact_kernel.LAUNCH_OPTIONS}
    (partials_args, partials_options), (total_args, total_options) = (
        partials.calls[0],
        total.calls[0],
    )
    assert (partials.grids, total.grids) == ([(blocks,)], [(1,)])
    assert partials_args[2:] == (count, blocks * 256, passes)
    assert total_args[2:] == (blocks,)
    assert partials_options == total_options == options
    assert type(partials_options["num_warps"]) is int
    assert type(total_options["num_warps"]) is int
    for buffer, size in ((total_args[0], blocks), (total_args[1], 1)):
        assert isinstance(buffer, Tensor)
        assert (buffer.shape, buffer.dtype) == ((size,), torch.float32)
        assert buffer.device.type == "meta"


@pytest.mark.usefixtures("float64_default")
def test_the_ordered_sum_launches_one_program_over_every_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kernel = RecordingKernel()
    monkeypatch.setattr(exact_kernel, "_ordered_sum_kernel", lambda: kernel)
    losses = exact_kernel.ordered_sum_cuda(
        torch.empty(3, 8, dtype=torch.float64, device="meta"),
    )
    assert (losses.shape, losses.dtype) == ((8,), torch.float32)
    assert losses.device.type == "meta"
    assert kernel.grids == [(1,)]
    args, options = kernel.calls[0]
    assert args[2:] == (3,)
    assert options == {"num_losses": 8, "num_warps": 1, **exact_kernel.LAUNCH_OPTIONS}


@pytest.fixture
def float64_default() -> Iterator[None]:
    """Default to float64, so a buffer must name its own fp32."""
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(default)


@pytest.fixture
def interpreted_kernels() -> Iterator[None]:
    """Run the module's Triton kernels through Triton's CPU interpreter, uncached."""
    with triton_interpreter(
        exact_kernel._sum_squares_kernels,
        exact_kernel._ordered_sum_kernel,
    ):
        yield


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
