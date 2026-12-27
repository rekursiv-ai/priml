"""Tests for Lloyd-Max fitting and its starting levels."""

from __future__ import annotations

import math

from torch import Tensor

import pytest
import torch

from priml.math.quantization.lloyd_max import (
    gaussian_levels,
    high_resolution_levels,
    lloyd_max,
)
from priml.math.quantization.nearest import dequantize, midpoints, quantize


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("deterministic", [False, True])
def test_cuda_sample_can_be_fitted_and_coded_with_cpu_initial_levels(
    deterministic: bool,
) -> None:
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        values = torch.randn(512, device="cuda")
        initial = high_resolution_levels(values, num_levels=8)
        assert initial.device == values.device
        levels = lloyd_max(values, init=initial.cpu())
        assert levels.device == values.device
        indices = quantize(values[None], thresholds=midpoints(levels.cpu())[None])
        assert dequantize(indices, levels=levels.cpu()[None]).device == values.device
        assert torch.are_deterministic_algorithms_enabled() == deterministic
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


def test_gaussian_levels_reproduce_max_1960_table_for_four_levels() -> None:
    """Max (1960), Table I, N = 4: outputs 0.4528, 1.510; boundary 0.9816."""
    levels = gaussian_levels(4, num_points=1 << 16)
    assert levels.tolist() == pytest.approx([-1.510, -0.4528, 0.4528, 1.510], abs=5e-4)
    assert midpoints(levels)[2].item() == pytest.approx(0.9816, abs=5e-4)


def test_gaussian_levels_are_fitted_on_float64_quantiles() -> None:
    """With a level for every point, the levels are the points."""
    quantiles = torch.tensor([1 / 6, 1 / 2, 5 / 6], dtype=torch.float64)
    torch.testing.assert_close(
        gaussian_levels(3, num_points=3),
        torch.special.ndtri(quantiles),
        rtol=1e-14,
        atol=1e-15,
    )


def test_gaussian_levels_reproduce_max_1960_table_for_eight_levels() -> None:
    """Max (1960), Table I, N = 8: outputs 0.2451, 0.7560, 1.344, 2.152."""
    levels = gaussian_levels(8, num_points=1 << 16)
    assert levels[4:].tolist() == pytest.approx(
        [0.2451, 0.7560, 1.344, 2.152],
        abs=5e-4,
    )
    assert midpoints(levels)[4:].tolist() == pytest.approx(
        [0.5006, 1.050, 1.748],
        abs=5e-4,
    )


def test_gaussian_levels_approach_the_panter_dite_distortion() -> None:
    """At 256 levels the fit sits within 0.1 dB of ``(6 sqrt(3) pi / 12) / N**2``.

    Measured on a quantile grid OFFSET from the one fitted, so the check is not
    in-sample: scored on its own 2**16 fitting points the fit reads 0.14 dB
    better than the asymptote, which is overfitting, not accuracy.
    """
    count = 1 << 18
    points = torch.special.ndtri(
        (torch.arange(count, dtype=torch.float64) + 0.25) / count,
    )
    predicted = -10 * math.log10(6 * 3**0.5 * math.pi / 12 / 256**2)
    assert _snr_db(points, levels=gaussian_levels(256)) == pytest.approx(
        predicted,
        abs=0.1,
    )


def _snr_db(values: Tensor, levels: Tensor) -> float:
    decoded = levels[torch.searchsorted(midpoints(levels), values)]
    noise = float((decoded - values).pow(2).mean())
    return 10 * math.log10(float(values.var()) / noise)


def test_uniform_source_gets_uniform_levels() -> None:
    values = (torch.arange(4096, dtype=torch.float64) + 0.5) / 4096
    levels = lloyd_max(values, init=torch.tensor([0.1, 0.2, 0.3, 0.9]))
    assert levels.tolist() == pytest.approx([0.125, 0.375, 0.625, 0.875], abs=1e-3)


def test_fitting_never_raises_the_distortion() -> None:
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(4096, generator=generator, dtype=torch.float64)
    start = high_resolution_levels(values, num_levels=16)
    assert _snr_db(values, levels=lloyd_max(values, init=start)) >= _snr_db(
        values,
        levels=start,
    )


def test_empty_cells_are_moved_into_the_data() -> None:
    """Levels starting outside the sample end up coding part of it."""
    values = (torch.arange(1000, dtype=torch.float64) + 0.5) / 1000
    levels = lloyd_max(values, init=torch.tensor([-10.0, -9.0, 0.5, 20.0]))
    counts = torch.bincount(torch.searchsorted(midpoints(levels), values), minlength=4)
    assert bool((counts > 0).all())
    assert bool((levels[1:] >= levels[:-1]).all())


@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**-10])
def test_an_empty_cell_splits_the_worst_cell_at_its_median(scale: float) -> None:
    """The worst cell is the most spread out, not the one of largest values."""
    values = torch.tensor([30.0, 40.0, 50.0, 90.0, 1_000.0, 1_001.0, 1_002.0])
    init = torch.tensor([45.0, 1_001.0, 5_000.0])
    levels = lloyd_max(values * scale, init=init * scale, max_iterations=1)
    expected = sorted(level * scale for level in (35.0, 70.0, 1_001.0))
    assert levels.tolist() == pytest.approx(expected, rel=1e-12)


def test_an_empty_cell_splits_a_cell_of_two_values() -> None:
    values = torch.tensor([0.0, 8.0, 100.0, 101.0])
    levels = lloyd_max(values, init=torch.tensor([4.0, 100.5, 5_000.0]))
    assert levels.tolist() == [0.0, 8.0, 100.5]


@pytest.mark.parametrize(
    ("lower", "upper", "init"),
    [
        pytest.param([0.0, 1.0, 2.0], [3.0, 9.0], [0.0, 4.0], id="boundary_value"),
        pytest.param([0.0, 1.0, 2.0], [50.0], [1.0, 40.0], id="lone_value"),
    ],
)
def test_one_iteration_moves_each_level_to_the_mean_of_its_cell(
    lower: list[float],
    upper: list[float],
    init: list[float],
) -> None:
    levels = lloyd_max(
        torch.tensor(lower + upper),
        init=torch.tensor(init),
        max_iterations=1,
    )
    assert levels.tolist() == [sum(lower) / len(lower), sum(upper) / len(upper)]


def test_one_level_is_the_mean() -> None:
    values = torch.tensor([1.0, 2.0, 6.0])
    assert lloyd_max(values, init=torch.zeros(1)).tolist() == [3.0]


def test_the_fit_stops_once_an_iteration_gains_less_than_the_tolerance() -> None:
    values = torch.randn(4_096, generator=torch.Generator().manual_seed(4))
    init = torch.linspace(-3, 3, 32)
    stopped = lloyd_max(values, init=init, tolerance=1.0)
    assert torch.equal(stopped, lloyd_max(values, init=init, max_iterations=1))
    assert not torch.equal(stopped, lloyd_max(values, init=init))


def test_a_float32_sample_is_fitted_in_float64() -> None:
    values = torch.randn(1_000, generator=torch.Generator().manual_seed(5))
    init = torch.linspace(-2, 2, 8)
    for iterations in (0, 20):
        levels = lloyd_max(values, init=init, max_iterations=iterations)
        assert levels.dtype == torch.float64
        exact = lloyd_max(
            values.double(),
            init=init.double(),
            max_iterations=iterations,
        )
        assert torch.equal(levels, exact)


def test_high_resolution_levels_of_a_float32_sample_are_computed_in_float64() -> None:
    values = torch.randn(1_000, generator=torch.Generator().manual_seed(5))
    assert torch.equal(
        high_resolution_levels(values, num_levels=8),
        high_resolution_levels(values.double(), num_levels=8),
    )


def test_high_resolution_levels_follow_the_cube_root_of_each_bins_count() -> None:
    """Eight samples in the first bin and one in the second weigh 2 to 1."""
    values = torch.arange(8, dtype=torch.float64) / 100
    values = torch.cat([values, torch.tensor([0.2], dtype=torch.float64)])
    levels = high_resolution_levels(values, num_levels=3, bins=2)
    first, second = 2 / 3, 1 / 3
    expected = [
        0.1 * (1 / 6) / first,
        0.1 * (1 / 2) / first,
        0.1 + 0.1 * (5 / 6 - first) / second,
    ]
    assert levels.tolist() == pytest.approx(expected, rel=1e-12)


def test_a_sample_far_from_zero_fits_as_its_shift_does() -> None:
    """Prefix sums of raw values cancel in float64 far from zero.

    Integers on both sides of the shift, so values and starting levels are exact
    at ``2**40``; only the fit's own arithmetic can differ.
    """
    generator = torch.Generator().manual_seed(3)
    near = torch.randint(-2_000, 2_000, (4_096,), generator=generator).double()
    init = torch.linspace(-1_920, 1_920, 16, dtype=torch.float64).round()
    offset = 2.0**40
    far = lloyd_max(near + offset, init=init + offset)
    assert (far - offset).tolist() == pytest.approx(
        lloyd_max(near, init=init).tolist(),
        abs=1e-3,
    )


def test_fewer_distinct_values_than_levels_returns_the_values() -> None:
    values = torch.tensor([3.0, 1.0, 2.0, 1.0, 3.0])
    assert lloyd_max(values, init=torch.zeros(4)).tolist() == [1.0, 2.0, 3.0, 3.0]


def test_one_iteration_leaves_no_level_far_from_as_many_distinct_values() -> None:
    values = torch.arange(5, dtype=torch.float64).repeat_interleave(2)
    init = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0, 50.0], dtype=torch.float64)
    values = torch.cat([values, torch.tensor([4.0, 4.5])])
    levels = lloyd_max(values, init=init, max_iterations=1)
    assert levels[:4].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert levels[-1] < 50


@pytest.mark.parametrize("num_levels", [3, 4], ids=["exact", "padded"])
def test_a_level_for_every_distinct_value_returns_the_values(num_levels: int) -> None:
    """Exactly: a fit would round 0.1 away, for it centres the sample on 1e16."""
    values = torch.tensor([3e16, 0.1, 1e16, 0.1, 3e16], dtype=torch.float64)
    levels = lloyd_max(values, init=torch.zeros(num_levels))
    assert levels.tolist() == [0.1, 1e16, 3e16, 3e16][:num_levels]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("distinct", [3, 4, 100], ids=["padded", "exact", "fitted"])
def test_non_finite_samples_are_refused(distinct: int, bad: float) -> None:
    values = torch.arange(distinct, dtype=torch.float64)
    values[1] = bad
    with pytest.raises(ValueError, match="finite sample and finite initial levels"):
        _ = lloyd_max(values, init=torch.linspace(0, 99, 4))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_high_resolution_levels_refuse_a_non_finite_sample(bad: float) -> None:
    values = torch.tensor([0.0, bad, 1.0])
    with pytest.raises(ValueError, match="finite"):
        _ = high_resolution_levels(values, num_levels=4)


def test_samples_and_levels_must_be_nonempty_and_one_dimensional() -> None:
    with pytest.raises(ValueError, match="1-D"):
        _ = lloyd_max(torch.zeros(2, 3), init=torch.zeros(2))
    with pytest.raises(ValueError, match="nonempty"):
        _ = lloyd_max(torch.zeros(0), init=torch.zeros(2))
    with pytest.raises(ValueError, match="at least one level"):
        _ = lloyd_max(torch.zeros(3), init=torch.zeros(0))
    with pytest.raises(ValueError, match="nonempty 1-D"):
        _ = high_resolution_levels(torch.zeros(0), num_levels=2)


def test_an_empty_cell_stays_put_when_every_squared_error_underflows() -> None:
    values = torch.tensor([0.0, 1e-170, 2e-170], dtype=torch.float64)
    init = torch.tensor([0.0, 1.0], dtype=torch.float64)
    levels = lloyd_max(values, init=init, max_iterations=1)
    assert levels.tolist() == pytest.approx([1e-170, 1.0], rel=1e-12, abs=0)


def test_no_iterations_returns_the_sorted_start() -> None:
    values = torch.arange(10, dtype=torch.float64)
    init = torch.tensor([7.0, 1.0, 4.0], dtype=torch.float64)
    assert lloyd_max(values, init=init, max_iterations=0).tolist() == [1.0, 4.0, 7.0]


def test_a_budget_too_small_to_converge_stops_after_its_iterations() -> None:
    values = torch.randn(4096, generator=torch.Generator().manual_seed(4))
    init = torch.linspace(-3, 3, 32)
    one = lloyd_max(values, init=init, max_iterations=1, tolerance=0.0)
    two = lloyd_max(values, init=init, max_iterations=2, tolerance=0.0)
    assert one.tolist() != two.tolist()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("distinct", [3, 4, 100], ids=["padded", "exact", "fitted"])
def test_non_finite_initial_levels_are_refused(distinct: int, bad: float) -> None:
    values = torch.arange(distinct, dtype=torch.float64)
    with pytest.raises(ValueError, match="finite sample and finite initial levels"):
        _ = lloyd_max(values, init=torch.tensor([0.0, bad, 50.0, 99.0]))


def test_levels_carry_no_gradient_of_the_sample() -> None:
    values = torch.arange(8.0, requires_grad=True)
    start = high_resolution_levels(values, num_levels=3)
    levels = lloyd_max(values, init=start.clone().requires_grad_())
    assert not start.requires_grad
    assert not levels.requires_grad


def test_a_sample_whose_squared_error_overflows_is_refused() -> None:
    values = torch.arange(5, dtype=torch.float64) * 1e200
    with pytest.raises(ValueError, match="finite sample"):
        _ = lloyd_max(values, init=torch.zeros(2))


def test_high_resolution_start_puts_levels_inside_the_sample() -> None:
    generator = torch.Generator().manual_seed(1)
    values = torch.randn(10_000, generator=generator, dtype=torch.float64)
    levels = high_resolution_levels(values, num_levels=256)
    assert levels.min() >= values.min()
    assert levels.max() <= values.max()
    assert bool((levels[1:] >= levels[:-1]).all())


def test_high_resolution_start_follows_the_cube_root_density() -> None:
    """For N(0, 1), ``p ** (1 / 3)`` is N(0, 3): level k sits at ``sqrt(3) ndtri(t)``.

    Level 48 of 64 lands near 1.211; the equal-probability rule ``p`` would put
    it at 0.699, so a start that stopped taking the cube root fails here.
    """
    generator = torch.Generator().manual_seed(2)
    values = torch.randn(200_000, generator=generator, dtype=torch.float64)
    levels = high_resolution_levels(values, num_levels=64)
    expected = 3**0.5 * torch.special.ndtri(torch.tensor(48.5 / 64)).item()
    assert levels[48].item() == pytest.approx(expected, abs=0.03)


def test_constant_sample_places_every_level_on_the_constant() -> None:
    assert high_resolution_levels(torch.full((8,), 2.5), num_levels=3).tolist() == [
        2.5,
        2.5,
        2.5,
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
