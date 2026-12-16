"""Tests for the production runner of a capture's steps."""

from __future__ import annotations

from priml.baselines.mlsbench.dl.vision.sides import RunSides


def scaled(value: int, *, times: int = 2) -> int:
    """Return ``value`` times ``times``."""
    return value * times


def test_the_real_sides_run_each_step_itself_on_every_argument() -> None:
    sides = RunSides()
    assert sides(scaled, 3, times=5) == 15
    assert sides(scaled, 3) == 6


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
