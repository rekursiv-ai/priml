"""Tests for global gradient-norm clipping.

The distributed (DTensor/mesh) reduction needs a multi-rank process group and
is exercised by the training integration tests; here we verify the
single-process math: the global norm spans all parameters, clipping rescales
in-place to the cap, a norm under the cap is left untouched, and the
measure-only path reports the same norm without mutating grads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import math

from torch import Tensor
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

import pytest
import torch
import torch.distributed as dist

from priml.testing.golden import tensor_bits_equal
from priml.train.grad_clip import (
    GlobalNormClip,
    clip_grad_norm_,
    total_grad_norm,
    total_param_norm,
)


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def _test_device() -> torch.device:
    """Return the device these single-process tests run on (MPS on Apple silicon)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# MPS has no fused foreach kernels (``foreach=True`` raises there), so let
# PyTorch pick the per-device path when the tests run on MPS; keep the fast
# ``True`` path on CPU/CUDA. This is exactly the knob callers set per backend
# now that grad_clip no longer auto-sniffs the device.
_FOREACH: Final[bool | None] = None if torch.backends.mps.is_available() else True


def _params_with_grads(grads: list[Tensor]) -> list[torch.nn.Parameter]:
    device = _test_device()
    params: list[torch.nn.Parameter] = []
    for g in grads:
        g = g.to(device)  # noqa: PLW2901 -- The test rebinds the loop variable to assert clipping across stages.
        p = torch.nn.Parameter(torch.zeros_like(g))
        p.grad = g.clone()
        params.append(p)
    return params


def _close(actual: Tensor, expected: Tensor) -> None:
    """Compare on CPU so a result on the MPS test device matches a CPU literal."""
    torch.testing.assert_close(actual.cpu(), expected)


def test_total_norm_spans_all_parameters() -> None:
    """The norm equals the 2-norm of all grads concatenated."""
    a = torch.tensor([3.0, 0.0])
    b = torch.tensor([0.0, 4.0])
    params = _params_with_grads([a, b])
    # sqrt(3^2 + 4^2) = 5.
    norm = total_grad_norm(params, foreach=_FOREACH)
    _close(norm, torch.tensor(5.0))


def test_clip_rescales_to_cap_when_norm_exceeds() -> None:
    """A norm above max_norm is rescaled so the post-clip norm equals the cap."""
    params = _params_with_grads([torch.tensor([3.0, 4.0])])  # `norm` 5.
    returned = clip_grad_norm_(params, max_norm=1.0, foreach=_FOREACH)
    # Returned norm is the PRE-clip norm.
    _close(returned, torch.tensor(5.0))
    # Grads rescaled by 1/5 -> [0.6, 0.8], norm 1.0.
    clipped = params[0].grad
    assert clipped is not None
    _close(clipped, torch.tensor([0.6, 0.8]))
    _close(total_grad_norm(params, foreach=_FOREACH), torch.tensor(1.0))


def test_clip_leaves_grads_untouched_when_norm_within_cap() -> None:
    """A norm at or below max_norm does not rescale grads."""
    params = _params_with_grads([torch.tensor([0.3, 0.4])])  # `norm` 0.5.
    grad = params[0].grad
    assert grad is not None
    before = grad.clone()
    clip_grad_norm_(params, max_norm=1.0, foreach=_FOREACH)
    _close(grad, before.cpu())  # Clip mutates grad in place; grad is params[0].grad.


def test_total_grad_norm_does_not_mutate_grads() -> None:
    """Measure-only path reports the norm and leaves grads unchanged."""
    params = _params_with_grads([torch.tensor([3.0, 4.0])])
    grad = params[0].grad
    assert grad is not None
    before = grad.clone()
    norm = total_grad_norm(params, foreach=_FOREACH)
    _close(norm, torch.tensor(5.0))
    _close(grad, before.cpu())  # measure-only path leaves grad unmutated.


def test_single_tensor_input_is_accepted() -> None:
    """A bare parameter (not an iterable) is handled."""
    p = torch.nn.Parameter(torch.zeros(2, device=_test_device()))
    p.grad = torch.tensor([3.0, 4.0], device=_test_device())
    norm = clip_grad_norm_(p, max_norm=10.0, foreach=_FOREACH)
    _close(norm, torch.tensor(5.0))


def test_params_without_grad_are_skipped_in_norm() -> None:
    """Parameters with no gradient do not contribute to the norm."""
    device = _test_device()
    p_with = torch.nn.Parameter(torch.zeros(2, device=device))
    p_with.grad = torch.tensor([3.0, 4.0], device=device)
    p_without = torch.nn.Parameter(torch.zeros(2, device=device))  # `grad` stays None.
    norm = total_grad_norm([p_with, p_without], foreach=_FOREACH)
    _close(norm, torch.tensor(5.0))


def test_inf_norm_uses_max_abs_gradient() -> None:
    """norm_type=inf clips on the max absolute gradient component."""
    params = _params_with_grads([torch.tensor([-7.0, 4.0])])
    norm = total_grad_norm(params, norm_type=float("inf"), foreach=_FOREACH)
    _close(norm, torch.tensor(7.0))


def test_total_param_norm_spans_all_parameters() -> None:
    """The parameter norm is the global norm over values across all tensors."""
    device = _test_device()
    params = [
        torch.nn.Parameter(torch.tensor([3.0, 4.0], device=device)),
        torch.nn.Parameter(torch.tensor([12.0], device=device)),
    ]
    _close(total_param_norm(params), torch.tensor(13.0))


def test_total_param_norm_ignores_gradients() -> None:
    """Values drive the norm; a grad on the same parameter must not contribute."""
    device = _test_device()
    param = torch.nn.Parameter(torch.tensor([3.0, 4.0], device=device))
    param.grad = torch.tensor([100.0, 100.0], device=device)
    _close(total_param_norm(param), torch.tensor(5.0))


def test_total_param_norm_respects_norm_type_across_parameters() -> None:
    device = _test_device()
    params = [
        torch.nn.Parameter(torch.tensor([1.0, 2.0], device=device)),
        torch.nn.Parameter(torch.tensor([2.0, 2.0, 2.0], device=device)),
    ]
    _close(total_param_norm(params, norm_type=3.0), torch.tensor(33.0 ** (1 / 3)))


def test_total_param_norm_inf_uses_max_abs_value() -> None:
    """norm_type=inf reports the max absolute parameter component."""
    device = _test_device()
    param = torch.nn.Parameter(torch.tensor([-7.0, 4.0], device=device))
    _close(total_param_norm(param, norm_type=float("inf")), torch.tensor(7.0))


def test_total_grad_norm_accepts_a_single_tensor() -> None:
    p = torch.nn.Parameter(torch.zeros(2, device=_test_device()))
    p.grad = torch.tensor([3.0, 4.0], device=_test_device())
    _close(total_grad_norm(p, foreach=_FOREACH), torch.tensor(5.0))


def test_total_grad_norm_forwards_default_options(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[Tensor], float, bool, bool | None]] = []

    def get_total_norm(
        grads: list[Tensor],
        norm_type: float,
        error_if_nonfinite: bool,
        foreach: bool | None,
    ) -> Tensor:
        calls.append((grads, norm_type, error_if_nonfinite, foreach))
        return torch.tensor(5.0)

    monkeypatch.setattr(torch.nn.utils, "get_total_norm", get_total_norm)
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([3.0, 4.0])
    assert total_grad_norm(param) == torch.tensor(5.0)
    assert len(calls) == 1
    grads, norm_type, error_if_nonfinite, foreach = calls[0]
    assert len(grads) == 1
    assert norm_type == 2.0
    assert error_if_nonfinite is False
    assert foreach is True


def _random_grad_params(seed: int) -> list[torch.nn.Parameter]:
    """Two CPU parameters of distinct shapes, carrying gradients with norm ~10."""
    generator = torch.Generator().manual_seed(seed)
    params: list[torch.nn.Parameter] = []
    for shape in ((2, 3), (4,)):
        param = torch.nn.Parameter(torch.zeros(shape))
        param.grad = 3 * torch.randn(shape, generator=generator)
        params.append(param)
    return params


@pytest.mark.parametrize("foreach", [True, None])
def test_global_norm_clip_is_bitwise_torch_clip_grad_norm(foreach: bool | None) -> None:
    """A finite ceiling reproduces ``torch.nn.utils.clip_grad_norm_`` exactly."""
    config = GlobalNormClip.Config()
    config.max_norm = 1.5
    config.foreach = foreach
    clip = config.make()
    actual = _random_grad_params(seed=7)
    expected = _random_grad_params(seed=7)

    norm = clip(actual)
    expected_norm = torch.nn.utils.clip_grad_norm_(expected, 1.5, foreach=foreach)

    assert tensor_bits_equal(norm, expected_norm)
    assert float(norm) > 1.5
    for got, want in zip(actual, expected, strict=True):
        assert got.grad is not None
        assert want.grad is not None
        assert tensor_bits_equal(got.grad, want.grad)


def test_infinite_global_norm_clip_measures_without_clipping() -> None:
    """The default ceiling reports the pre-clip norm and leaves gradients alone."""
    clip = GlobalNormClip.Config().make()
    params = _random_grad_params(seed=3)
    before = [p.grad.clone() for p in params if p.grad is not None]

    norm = clip(params)

    assert tensor_bits_equal(norm, total_grad_norm(params))
    after = [p.grad for p in params if p.grad is not None]
    assert all(tensor_bits_equal(a, b) for a, b in zip(after, before, strict=True))


def test_zero_ceiling_zeroes_every_gradient() -> None:
    config = GlobalNormClip.Config()
    config.max_norm = 0.0
    params = _random_grad_params(seed=5)

    norm = config.make()(params)

    assert float(norm) > 0
    assert all(p.grad is not None and not p.grad.any() for p in params)


@pytest.mark.parametrize("max_norm", [-1.0, math.nan])
def test_global_norm_clip_rejects_a_negative_or_nan_ceiling(max_norm: float) -> None:
    config = GlobalNormClip.Config()
    config.max_norm = max_norm
    with pytest.raises(ValueError, match="max_norm must be nonnegative"):
        config.make()


@pytest.mark.parametrize("max_norm", [1.0, math.inf])
@pytest.mark.parametrize("requested", [None, False, True])
def test_global_norm_clip_forwards_foreach(
    monkeypatch: pytest.MonkeyPatch,
    max_norm: float,
    requested: bool | None,
) -> None:
    """The choice reaches torch on both paths, so MPS can run either one."""
    seen: list[bool | None] = []

    def get_total_norm(
        grads: list[Tensor],
        norm_type: float,
        error_if_nonfinite: bool,
        foreach: bool | None,
    ) -> Tensor:
        del grads, norm_type, error_if_nonfinite
        seen.append(foreach)
        return torch.tensor(5.0)

    monkeypatch.setattr(torch.nn.utils, "get_total_norm", get_total_norm)
    config = GlobalNormClip.Config()
    config.max_norm = max_norm
    config.foreach = requested

    config.make()(_random_grad_params(seed=1))

    assert seen == [requested]


@pytest.fixture
def single_rank_group(tmp_path: Path) -> Generator[None, None, None]:
    """Open a 1-rank gloo group over a file rendezvous, enough to build a DTensor."""
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


def _sharded_param(values: list[float], grad: list[float]) -> torch.nn.Parameter:
    """Build a CPU DTensor parameter sharded over a 1-rank mesh with a DTensor grad."""
    mesh = init_device_mesh("cpu", (1,))
    p = torch.nn.Parameter(distribute_tensor(torch.tensor(values), mesh, [Shard(0)]))
    p.grad = distribute_tensor(torch.tensor(grad), mesh, [Shard(0)])
    return p


def test_sharded_grads_reduce_to_a_plain_global_norm(single_rank_group: None) -> None:
    """A DTensor total norm is gathered to a plain tensor callers can ``.item()``."""
    del single_rank_group
    p = _sharded_param([0.0, 0.0], [3.0, 4.0])
    norm = total_grad_norm([p], foreach=True)
    assert not isinstance(norm, DTensor)
    _close(norm, torch.tensor(5.0))


def test_sharded_grads_are_clipped_against_the_global_norm(
    single_rank_group: None,
) -> None:
    del single_rank_group
    p = _sharded_param([0.0, 0.0], [3.0, 4.0])
    returned = clip_grad_norm_([p], max_norm=1.0, foreach=True)
    assert not isinstance(returned, DTensor)
    _close(returned, torch.tensor(5.0))
    grad = p.grad
    assert isinstance(grad, DTensor)
    _close(grad.full_tensor(), torch.tensor([0.6, 0.8]))


def test_sharded_param_norm_is_gathered_to_a_plain_tensor(
    single_rank_group: None,
) -> None:
    del single_rank_group
    p = _sharded_param([3.0, 4.0], [0.0, 0.0])
    norm = total_param_norm([p])
    assert not isinstance(norm, DTensor)
    _close(norm, torch.tensor(5.0))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
