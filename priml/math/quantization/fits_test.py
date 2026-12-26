"""Tests for the closed-form level choices."""

from __future__ import annotations

import math

import pytest
import torch

from priml.math.quantization.fits import (
    moment_matched_levels,
    quantile_levels,
    uniform_levels,
)
from priml.testing.devices import fake_accelerator


def test_uniform_levels_are_cell_centres_of_the_range() -> None:
    values = torch.linspace(-1.0, 1.0, 1001, dtype=torch.float64)
    levels = uniform_levels(values, num_levels=4)
    assert levels.tolist() == pytest.approx([-0.75, -0.25, 0.25, 0.75])


def test_uniform_levels_can_span_a_clipped_range() -> None:
    values = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float64)
    spread = float(values.std())
    levels = uniform_levels(values, num_levels=2, clip_sigmas=0.5)
    assert levels.tolist() == pytest.approx([-spread / 4, spread / 4])


@pytest.mark.parametrize("clip_sigmas", [0.0, -1.0, math.nan, math.inf])
def test_uniform_levels_refuse_a_clip_that_is_not_positive_and_finite(
    clip_sigmas: float,
) -> None:
    with pytest.raises(ValueError, match="clip_sigmas"):
        _ = uniform_levels(torch.zeros(2), num_levels=2, clip_sigmas=clip_sigmas)


def test_quantile_levels_sit_at_equal_probability() -> None:
    values = torch.arange(16, dtype=torch.float64)
    assert quantile_levels(values, num_levels=4).tolist() == [2.0, 6.0, 10.0, 14.0]
    pair = torch.tensor([7.0, 3.0])
    assert quantile_levels(pair, num_levels=4).tolist() == [3.0, 3.0, 7.0, 7.0]


def test_level_choices_keep_float64_precision_for_a_float16_sample() -> None:
    generator = torch.Generator().manual_seed(0)
    values = torch.randn(100, generator=generator, dtype=torch.float32).half()
    exact = values.double()
    unit = torch.tensor([-0.8, 0.8])
    assert torch.equal(
        uniform_levels(values, num_levels=3, clip_sigmas=2.0),
        uniform_levels(exact, num_levels=3, clip_sigmas=2.0),
    )
    assert torch.equal(
        moment_matched_levels(values, unit=unit),
        moment_matched_levels(exact, unit=unit),
    )


def test_moment_matched_levels_shift_and_scale_a_unit_table() -> None:
    values = torch.tensor([1.0, 3.0], dtype=torch.float64)
    unit = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    spread = float(values.std())
    levels = moment_matched_levels(values, unit=unit)
    assert levels.tolist() == pytest.approx([2 - spread, 2.0, 2 + spread])


def test_a_clipped_range_is_centred_on_the_mean() -> None:
    values = torch.tensor([2.0, 4.0, 6.0])
    levels = uniform_levels(values, num_levels=2, clip_sigmas=0.5)
    assert levels.mean() == values.mean()


def test_level_choices_are_float64_where_the_sample_lives() -> None:
    with fake_accelerator("a level choice") as device:
        values = torch.ones(8, dtype=torch.float16, device=device)
        for levels in (
            uniform_levels(values, num_levels=3),
            quantile_levels(values, num_levels=3),
            moment_matched_levels(values, unit=torch.zeros(3)),
        ):
            assert (levels.device.type, levels.dtype) == ("cuda", torch.float64)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
