"""Tests of FusedMuon's kernel launches against its torch stages."""

from __future__ import annotations

from functools import partial
from types import FunctionType, SimpleNamespace
from typing import TYPE_CHECKING, cast

from torch import Tensor

import pytest
import torch

from priml.optimizers import muon_kernel
from priml.optimizers.fused_muon import apply_update, nesterov, normalize
from priml.optimizers.muon_kernel import MuonLaunches


if TYPE_CHECKING:
    from collections.abc import Callable


class _KernelLaunch:
    def __init__(self, run: Callable[..., object]) -> None:
        self.run = run

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., object]:
        return partial(self.run, grid=grid)


def test_fused_apply_requires_a_device_rate() -> None:
    parameter = torch.empty(2, 3, dtype=torch.bfloat16)
    master = torch.zeros(2, 3)
    update = torch.ones(2, 3, dtype=torch.bfloat16)
    launches = MuonLaunches(helpers={}, launch_options={})
    with pytest.raises(TypeError) as error:
        launches.apply(parameter, master, update, lr=0.01, scale=1.0)

    assert str(error.value) == "the fused update reads its rate from a device tensor"


def test_cuda_wrappers_execute_their_torch_reference_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def run_nesterov(*args: object, grid: tuple[int, ...], **kwargs: object) -> None:
        gradient, buffer, update, coefficient, momentum, count = cast(
            tuple[Tensor, Tensor, Tensor, Tensor, float, int],
            args,
        )
        block = cast(int, kwargs["block"])
        num_warps = cast(int, kwargs["num_warps"])
        assert kwargs == {"block": 1024, "num_warps": 4, "test_flag": True}
        assert grid == ((count + block - 1) // block,)
        assert (count, block, num_warps) == (gradient.numel(), 1024, 4)
        update.copy_(
            nesterov(gradient, buffer, coefficient=coefficient, momentum=momentum),
        )

    def run_normalize(*args: object, grid: tuple[int, ...], **kwargs: object) -> None:
        matrix, output, norm, eps, count = cast(
            tuple[Tensor, Tensor, Tensor, float, int],
            args,
        )
        block = cast(int, kwargs["block"])
        num_warps = cast(int, kwargs["num_warps"])
        assert kwargs == {"block": 1024, "num_warps": 4, "test_flag": True}
        assert grid == ((count + block - 1) // block,)
        assert (count, block, num_warps) == (matrix.numel(), 1024, 4)
        output.copy_(normalize(matrix, norm=norm, eps=eps))

    def run_apply(*args: object, grid: tuple[int, ...], **kwargs: object) -> None:
        update, master, parameter, lr, scale, count = cast(
            tuple[Tensor, Tensor, Tensor, Tensor, float, int],
            args,
        )
        block = cast(int, kwargs["block"])
        num_warps = cast(int, kwargs["num_warps"])
        scaled = cast(bool, kwargs["scaled"])
        assert kwargs == {
            "scaled": scale != 1.0,
            "block": 1024,
            "num_warps": 4,
            "test_flag": True,
        }
        assert grid == ((count + block - 1) // block,)
        assert (count, block, num_warps) == (update.numel(), 1024, 4)
        assert scaled is (scale != 1.0)
        apply_update(parameter, master, update, lr=lr, scale=scale)

    def fake_kernels(**helpers: Callable[..., object]) -> SimpleNamespace:
        del helpers
        return SimpleNamespace(
            nesterov=_KernelLaunch(run_nesterov),
            normalize=_KernelLaunch(run_normalize),
            apply=_KernelLaunch(run_apply),
        )

    monkeypatch.setattr(muon_kernel, "_kernels", fake_kernels)
    launches = MuonLaunches(helpers={}, launch_options={"test_flag": True})

    gradient = torch.ones(2, 3, dtype=torch.bfloat16)
    buffer = torch.zeros(2, 3)
    coefficient = torch.tensor(0.5)
    expected_buffer = buffer.clone()
    expected_update = nesterov(
        gradient,
        expected_buffer,
        coefficient=coefficient,
        momentum=0.5,
    )
    actual_update = launches.nesterov(
        gradient,
        buffer,
        coefficient=coefficient,
        momentum=0.5,
    )
    assert torch.equal(actual_update, expected_update)
    assert torch.equal(buffer, expected_buffer)

    norm = torch.linalg.vector_norm(actual_update, dtype=torch.float32)
    expected_normalized = normalize(actual_update, norm=norm, eps=1e-7)
    assert torch.equal(
        launches.normalize(actual_update, norm=norm, eps=1e-7),
        expected_normalized,
    )

    master = torch.zeros(2, 3)
    parameter = torch.empty(2, 3, dtype=torch.bfloat16)
    rate = torch.tensor(0.25)
    launches.apply(parameter, master, actual_update, lr=rate, scale=1.0)
    assert torch.equal(master, -actual_update.float() * rate)
    assert torch.equal(parameter, master.bfloat16())


def test_the_kernel_table_binds_an_injected_reciprocal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[tuple[str, tuple[str, ...]]] = []

    def record(kernel: Callable[..., object], **helpers: object) -> str:
        assert isinstance(kernel, FunctionType)
        name = kernel.__name__
        built.append((name, tuple(sorted(helpers))))
        return name

    def reciprocal_stub() -> None:
        """Stand in for the default reciprocal helper."""

    monkeypatch.setattr(muon_kernel, "jit_kernel", record)
    muon_kernel._kernels.cache_clear()
    try:
        kernels = muon_kernel._kernels(_reciprocal_triton=reciprocal_stub)
    finally:
        muon_kernel._kernels.cache_clear()
    assert ("reciprocal_stub", ()) in built
    assert ("_normalize_triton", ("_reciprocal_triton",)) in built
    assert (kernels.nesterov, kernels.apply) == ("_nesterov_triton", "_apply_triton")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
