"""Each geometry algorithm's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import geometry
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize("name", ["segments_intersect", "graham_scan", "jarvis_march"])
def test_probes_match_the_golden(name: str, regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        rendered=render(name, (4, 6), 4),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


@pytest.mark.parametrize(
    ("xs", "ys", "expected"),
    [
        ([0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], 1),
        ([0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0], 0),
        ([0.0, 2.0, 1.0, 3.0], [0.0, 0.0, 0.0, 1.0], 1),
        ([0.0, 2.0, 3.0, 1.0], [0.0, 0.0, 1.0, 0.0], 1),
        ([1.0, 3.0, 0.0, 2.0], [0.0, 1.0, 0.0, 0.0], 1),
        ([0.0, 2.0, 3.0, 1.0], [0.0, 2.0, 0.0, 1.0], 1),
    ],
)
def test_segments_intersect_counts_touching_endpoints(
    xs: list[float],
    ys: list[float],
    expected: int,
) -> None:
    probes = geometry.segments_intersect(np.array(xs), np.array(ys))
    assert probes.final["intersect"].tolist() == expected


def _meet(points: list[tuple[int, int]]) -> bool:
    """Whether segment 0-1 meets 2-3, by exact parameters, not orientations."""
    (ax, ay), (bx, by), (cx, cy), (dx, dy) = points
    rx, ry, sx, sy = bx - ax, by - ay, dx - cx, dy - cy
    denominator = rx * sy - ry * sx
    qx, qy = cx - ax, cy - ay
    if denominator != 0:
        t = Fraction(qx * sy - qy * sx, denominator)
        u = Fraction(qx * ry - qy * rx, denominator)
        return 0 <= t <= 1 and 0 <= u <= 1
    if qx * ry - qy * rx != 0 or qx * sy - qy * sx != 0:
        return False  # Parallel, on different lines.
    # On one line (or points): the segments' spans overlap on both axes.
    return all(
        max(min(p, q), min(r, s)) <= min(max(p, q), max(r, s))
        for p, q, r, s in ((ax, bx, cx, dx), (ay, by, cy, dy))
    )


# Undivided, no cross product falls between 0 and 1; divided by 4, none reaches 1. A
# wrong threshold on either side needs its own grid.
@pytest.mark.parametrize("divisor", [1, 4])
def test_segments_intersect_agrees_with_exact_parameters_on_a_grid(
    divisor: int,
) -> None:
    # Every crossing, touch, overlap, and degenerate point on a 3 x 3 grid,
    # sampled: each sign case of the orientation test is met many times.
    rng = np.random.RandomState(0)
    for _ in range(400):
        xs, ys = rng.randint(3, size=4), rng.randint(3, size=4)
        points = [(xs.item(k), ys.item(k)) for k in range(4)]
        probes = geometry.segments_intersect(xs / divisor, ys / divisor)
        assert probes.final["intersect"].tolist() == int(_meet(points)), points


def test_the_lowest_point_is_leftmost_among_ties_and_first_among_equals() -> None:
    xs = np.array([2.0, 0.0, 1.0, 0.0])
    ys = np.array([0.0, 0.0, 1.0, 0.0])
    assert geometry._lowest(xs, ys) == 1
    assert geometry._lowest(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == 0


@pytest.mark.parametrize(("x", "y"), [(3, 4), (4, 3)])
def test_segments_need_four_endpoints(x: int, y: int) -> None:
    with pytest.raises(ValueError, match="four endpoints"):
        geometry.segments_intersect(np.zeros(x), np.zeros(y))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
