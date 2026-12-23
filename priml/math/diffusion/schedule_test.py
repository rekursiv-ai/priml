from __future__ import annotations

from typing import TYPE_CHECKING

import functools
import math

from torch import Tensor

import pytest
import torch

from priml.math.diffusion.schedule import (
    compute_log_alpha,
    input_conditioning_identity,
    input_conditioning_rectified_flow,
    log_sigma_from_log_snr_per_rectified_flow,
    log_sigma_from_log_snr_per_variance_preserving,
    log_snr_from_log_sigma_per_rectified_flow,
    log_snr_from_log_sigma_per_variance_preserving,
    log_snr_from_log_time_per_linear,
    log_snr_from_log_time_per_logit,
    log_snr_from_log_time_per_logtan,
    log_snr_from_log_time_per_truncnormicdf,
    log_time_from_log_snr_per_linear,
    log_time_from_log_snr_per_logit,
    log_time_from_log_snr_per_logtan,
    log_time_from_log_snr_per_truncnormicdf,
)
from priml.testing.devices import fake_accelerator


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("f", "midpoint_rtol"),
    [
        (log_snr_from_log_time_per_logit, 1e-4),
        (log_snr_from_log_time_per_logtan, 1e-1),
        (log_snr_from_log_time_per_truncnormicdf, 1e-4),
    ],
)
def test_schedule_respects_bounds(
    f: Callable[..., Tensor],
    midpoint_rtol: float,
) -> None:
    shift, low, high = -2.0, -9.0, +7.0
    f = functools.partial(f, shift=shift, low=low, high=high)
    log_t = torch.tensor([1.0, 0.5, 0.0]).log()
    snrs = f(log_t)
    torch.testing.assert_close(snrs[0], torch.tensor(low), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(
        snrs[1],
        torch.tensor(shift),
        rtol=max(midpoint_rtol, 1e-3),
        atol=1e-3,
    )
    torch.testing.assert_close(snrs[2], torch.tensor(high), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "f",
    [
        log_snr_from_log_time_per_linear,
        log_snr_from_log_time_per_logit,
        log_snr_from_log_time_per_logtan,
        log_snr_from_log_time_per_truncnormicdf,
        log_time_from_log_snr_per_linear,
        log_time_from_log_snr_per_logit,
        log_time_from_log_snr_per_logtan,
        log_time_from_log_snr_per_truncnormicdf,
    ],
)
def test_a_schedule_bounds_a_cuda_tensor_by_python_numbers(
    f: Callable[..., Tensor],
) -> None:
    with fake_accelerator("a schedule") as device:
        assert f(torch.full((2, 3), -0.5, device=device)).device.type == "cuda"


@pytest.mark.parametrize(
    "f",
    [
        log_snr_from_log_time_per_logit,
        log_snr_from_log_time_per_logtan,
        log_snr_from_log_time_per_truncnormicdf,
        log_time_from_log_snr_per_logtan,
        log_time_from_log_snr_per_truncnormicdf,
    ],
)
def test_a_schedule_takes_a_python_number(f: Callable[..., Tensor]) -> None:
    assert torch.equal(f(-0.5), f(torch.tensor(-0.5)))


def test_the_logistic_normal_schedule_stays_within_its_bounds() -> None:
    f = log_snr_from_log_time_per_truncnormicdf
    ends = torch.tensor([-math.inf, 0.0])
    # Unbounded, both ends round to infinity.
    assert f(ends, low=-20, high=19).tolist() == [19.0, -20.0]
    log_t = torch.tensor([0.25, 0.5]).log()
    for beyond, bound in ((-5.0, -3.0), (6.0, 4.0)):
        assert torch.equal(
            f(log_t, shift=beyond, low=-3, high=4),
            f(log_t, shift=bound, low=-3, high=4),
        )


def test_variance_preserving_scaler() -> None:
    log_snr = torch.linspace(-3.0, 3.0, 12)
    log_sigma = log_sigma_from_log_snr_per_variance_preserving(log_snr)
    log_alpha = compute_log_alpha(log_snr, log_sigma)
    alpha, sigma = torch.exp(log_alpha), torch.exp(log_sigma)
    torch.testing.assert_close(alpha**2, 1 - sigma**2, rtol=1e-5, atol=1e-6)


def test_variance_preserving_inverse_with_sigma() -> None:
    sigma = torch.tensor([0.1, 0.5, 0.9])
    log_snr = log_snr_from_log_sigma_per_variance_preserving(sigma=sigma)
    log_sigma = log_sigma_from_log_snr_per_variance_preserving(log_snr)
    sigma_reconstructed = torch.exp(log_sigma)
    torch.testing.assert_close(sigma, sigma_reconstructed, rtol=1e-5, atol=1e-5)


def test_variance_preserving_inverse_with_log_sigma() -> None:
    log_sigma_in = torch.tensor([-2.0, -1.0, 0.0])
    log_snr = log_snr_from_log_sigma_per_variance_preserving(log_sigma=log_sigma_in)
    log_sigma = log_sigma_from_log_snr_per_variance_preserving(log_snr)
    torch.testing.assert_close(log_sigma_in, log_sigma, rtol=1e-5, atol=1e-5)


def test_variance_preserving_inverse_error() -> None:
    with pytest.raises(
        ValueError,
        match=r"^Exactly one of sigma, log_sigma must be provided\.$",
    ) as both:
        log_snr_from_log_sigma_per_variance_preserving(sigma=0.5, log_sigma=-1.0)
    assert both.value.args == ("Exactly one of sigma, log_sigma must be provided.",)

    with pytest.raises(
        ValueError,
        match=r"^Exactly one of sigma, log_sigma must be provided\.$",
    ) as neither:
        log_snr_from_log_sigma_per_variance_preserving()
    assert neither.value.args == ("Exactly one of sigma, log_sigma must be provided.",)


def test_linear_interpolation() -> None:
    log_snr = torch.linspace(-2.0, 4.0, 10)
    log_sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr)
    log_alpha = compute_log_alpha(log_snr, log_sigma)
    alpha, sigma = torch.exp(log_alpha), torch.exp(log_sigma)
    torch.testing.assert_close(alpha, 1 - sigma, rtol=1e-5, atol=1e-6)


def test_rectified_flow_inverse_with_sigma() -> None:
    sigma = torch.tensor([0.1, 0.5, 0.9])
    log_snr = log_snr_from_log_sigma_per_rectified_flow(sigma=sigma)
    log_sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr)
    sigma_reconstructed = torch.exp(log_sigma)
    torch.testing.assert_close(sigma, sigma_reconstructed, rtol=1e-5, atol=1e-5)


def test_rectified_flow_inverse_with_log_sigma() -> None:
    log_sigma_in = torch.tensor([-2.0, -1.0, -0.5])
    log_snr = log_snr_from_log_sigma_per_rectified_flow(log_sigma=log_sigma_in)
    log_sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr)
    torch.testing.assert_close(log_sigma_in, log_sigma, rtol=1e-5, atol=1e-5)


def test_rectified_flow_inverse_error() -> None:
    with pytest.raises(
        ValueError,
        match=r"^Exactly one of sigma, log_sigma must be provided\.$",
    ) as both:
        log_snr_from_log_sigma_per_rectified_flow(sigma=0.5, log_sigma=-1.0)
    assert both.value.args == ("Exactly one of sigma, log_sigma must be provided.",)

    with pytest.raises(
        ValueError,
        match=r"^Exactly one of sigma, log_sigma must be provided\.$",
    ) as neither:
        log_snr_from_log_sigma_per_rectified_flow()
    assert neither.value.args == ("Exactly one of sigma, log_sigma must be provided.",)


def test_log_snr_from_log_time_per_logtan_basic() -> None:
    log_t = torch.tensor([0.0, 0.5, 1.0]).log()
    log_snr = log_snr_from_log_time_per_logtan(log_t)
    assert torch.all(log_snr[:-1] >= log_snr[1:])


def test_log_snr_from_log_time_per_truncnormicdf_basic() -> None:
    log_t = torch.tensor([0.0, 0.5, 1.0]).log()
    log_snr = log_snr_from_log_time_per_truncnormicdf(log_t)
    assert torch.all(log_snr[:-1] >= log_snr[1:])


def test_input_conditioning_rectified_flow() -> None:
    x = torch.tensor(
        [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[2.0, 4.0, 6.0], [8.0, 10.0, 12.0]]],
    )
    log_snr = torch.tensor([[[0.0]], [[1.0]]])
    result = input_conditioning_rectified_flow(x, log_snr)
    log_sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr)
    log_alpha = compute_log_alpha(log_snr, log_sigma)
    expected = x * torch.exp(-0.5 * torch.logaddexp(2 * log_alpha, 2 * log_sigma))
    torch.testing.assert_close(result, expected)
    assert result.shape == (2, 2, 3)


def test_input_conditioning_identity() -> None:
    x = torch.randn(2, 3, 4)
    log_snr = torch.tensor([0.0, 1.0, -1.0])
    result = input_conditioning_identity(x, log_snr)
    torch.testing.assert_close(result, x)


@pytest.mark.parametrize("shift", [0.0, -3.0])
def test_log_snr_from_log_time_per_logit_roundtrip(shift: float) -> None:
    log_t = torch.linspace(0.01, 0.99, 10).log()
    log_snr = log_snr_from_log_time_per_logit(log_t, shift=shift, low=-100, high=100)
    log_t_recovered = log_time_from_log_snr_per_logit(log_snr, shift=shift)
    torch.testing.assert_close(log_t_recovered, log_t)


def test_unshifted_logit_schedule_makes_time_the_noise_level() -> None:
    log_t = torch.tensor([0.9, 0.5, 0.2]).log()
    log_snr = log_snr_from_log_time_per_logit(log_t)
    log_sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr)
    torch.testing.assert_close(log_sigma, log_t)
    torch.testing.assert_close(log_time_from_log_snr_per_logit(log_snr), log_t)


def test_logit_shift_is_the_flow_matching_time_shift() -> None:
    t = torch.tensor([0.9, 0.5, 0.2])
    ratio = 12.0
    log_snr = log_snr_from_log_time_per_logit(t.log(), shift=-2 * math.log(ratio))
    sigma = log_sigma_from_log_snr_per_rectified_flow(log_snr).exp()
    torch.testing.assert_close(sigma, ratio * t / (1 + (ratio - 1) * t))


def test_linear_schedule_makes_uniform_times_uniform_log_snr() -> None:
    t = torch.tensor([1.0, 0.75, 0.5, 0.0])
    log_snr = log_snr_from_log_time_per_linear(t.log(), low=-10, high=6)
    torch.testing.assert_close(log_snr, torch.tensor([-10.0, -6.0, -2.0, 6.0]))


def test_log_time_from_log_snr_per_linear_roundtrip() -> None:
    log_t = torch.linspace(0.01, 0.99, 10).log()
    log_snr = log_snr_from_log_time_per_linear(log_t)
    torch.testing.assert_close(log_time_from_log_snr_per_linear(log_snr), log_t)


def test_log_time_from_log_snr_per_logtan_roundtrip() -> None:
    log_t = torch.linspace(0.01, 0.99, 10).log()
    log_snr = log_snr_from_log_time_per_logtan(log_t, low=-100, high=100)
    log_t_recovered = log_time_from_log_snr_per_logtan(log_snr, low=-100, high=100)
    torch.testing.assert_close(log_t_recovered, log_t)


def test_log_time_from_log_snr_per_truncnormicdf_roundtrip() -> None:
    log_t = torch.linspace(0.01, 0.99, 10).log()
    log_snr = log_snr_from_log_time_per_truncnormicdf(log_t, low=-100, high=100)
    log_t_recovered = log_time_from_log_snr_per_truncnormicdf(
        log_snr,
        low=-100,
        high=100,
    )
    torch.testing.assert_close(log_t_recovered, log_t, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
