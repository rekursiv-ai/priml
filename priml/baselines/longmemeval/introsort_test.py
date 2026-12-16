"""The port against ``np.argsort`` as NumPy 1.26.3 computes it without AVX-512.

``testdata/introsort.txt`` was written by NumPy 1.26.3 itself, in the
reference environment with ``NPY_DISABLE_CPU_FEATURES`` naming the AVX-512
features, from the arrays :func:`cases` builds; it is a reference recording,
never re-minted from this port. Each case renders its values too, so a change
to the arrays shows as a values mismatch, not an order mismatch.
"""

from __future__ import annotations

from typing import Final

import json
import math

import pytest

from priml.baselines.longmemeval import introsort
from priml.testing.golden import assert_text_golden


ADVERSARY_64: Final = [
    *[0, 57, 2, 56, 4, 55, 6, 54, 8, 53, 10, 52, 12, 51, 14, 50, 16, 49, 18, 48],
    *[20, 47, 22, 46, 24, 27, 63, 61, 62, 60, 59, 1, 3, 5, 7, 9, 11, 13, 15, 17],
    *[19, 21, 23, 25, 45, 44, 43, 42, 41, 40, 39, 38, 37, 36, 35, 34, 33, 32, 31],
    *[30, 29, 28, 58, 26],
]
"""A McIlroy adversary for this introsort: 38 of its slots end in heapsort."""

ADVERSARY_200: Final = [
    *[0, 129, 2, 128, 4, 127, 6, 126, 8, 125, 10, 124, 12, 123, 14, 122, 16, 121],
    *[18, 120, 20, 119, 22, 118, 24, 117, 26, 116, 28, 31, 199, 197, 198],
    *range(196, 130, -1),
    *range(1, 30, 2),
    *range(115, 31, -1),
    *[130, 30],
]
"""The same adversary at 200: 170 slots end in heapsort."""


def cases() -> dict[str, list[float]]:
    """Return every case: hand-picked, adversarial, and LCG-drawn tie-heavy arrays.

    Returns:
      values: Each case's keys by name.

    """
    found: dict[str, list[float]] = {
        "empty": [],
        "one": [2.5],
        "insertion": [3.0, 1.0, 2.0, 1.0, 0.0],
        "nan": [1.0, math.nan, 0.0, 1.0, math.nan, 2.0] * 4,
        "adversary64": [float(v) for v in ADVERSARY_64],
        "adversary64_ties": [float(v // 2) for v in ADVERSARY_64],
        "adversary200_ties": [float(v // 2) for v in ADVERSARY_200],
    }
    state = 12_345
    for prefix, size, modulus in (
        ("lcg", 17, 3),
        ("lcg", 40, 4),
        ("lcg", 300, 2),
        ("lcg", 300, 7),
        ("lcg", 2_000, 5),
        ("lcg", 2_000, 997),
        ("heapsort_lcg", 2, 2),
        ("heapsort_lcg", 3, 3),
        ("heapsort_lcg", 17, 3),
        ("heapsort_lcg", 40, 4),
        ("heapsort_lcg", 41, 41),
    ):
        values: list[float] = []
        for _ in range(size):
            state = (state * 1_103_515_245 + 12_345) % (1 << 31)
            values.append(float((state >> 8) % modulus))
        found[f"{prefix}{size}_mod{modulus}"] = values
    return found


def orders() -> dict[str, list[int]]:
    """Return each case's order: ``argsort``, or ``_heapsort`` over the whole array.

    Returns:
      orders: By case name; ``heapsort_*`` cases match ``kind="heapsort"``.

    """
    found: dict[str, list[int]] = {}
    for name, values in cases().items():
        if name.startswith("heapsort_"):
            order = list(range(len(values)))
            introsort._heapsort(values, order, 0, len(values))
            found[name] = order
        else:
            found[name] = introsort.argsort(values)
    return found


def test_argsort_matches_numpy_1_26_3_scalar_path(regenerate_golden: bool) -> None:
    found = orders()
    rendered = "\n".join(
        f"## {name}\n{json.dumps(values)}\n{json.dumps(found[name])}"
        for name, values in cases().items()
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="introsort",
        rendered=rendered,
    )


def test_the_adversaries_reach_heapsort(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []
    heapsort = introsort._heapsort

    def counting(v: list[float], tosort: list[int], start: int, n: int) -> None:
        sizes.append(n)
        heapsort(v, tosort, start, n)

    monkeypatch.setattr(introsort, "_heapsort", counting)
    found = cases()
    for name in ("adversary64", "adversary64_ties", "adversary200_ties"):
        introsort.argsort(found[name])
    assert sizes == [38, 38, 170]


def test_the_adversary_constants_are_permutations() -> None:
    assert sorted(ADVERSARY_64) == list(range(64))
    assert sorted(ADVERSARY_200) == list(range(200))


@pytest.mark.parametrize(
    ("a", "b", "result"),
    [
        (0.0, 1.0, True),
        (1.0, 0.0, False),
        (1.0, 1.0, False),
        (1.0, math.nan, True),
        (math.nan, 1.0, False),
        (math.nan, math.nan, False),
        (-0.0, 0.0, False),
    ],
)
def test_less_orders_nan_last(a: float, b: float, result: bool) -> None:
    assert introsort.less(a, b) is result


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
