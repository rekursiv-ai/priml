"""Kadane's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

import numpy as np

from priml.baselines.clrs.algorithms import divide_and_conquer
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


def test_probes_match_the_golden(regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="find_maximum_subarray_kadane",
        rendered=render("find_maximum_subarray_kadane", (2, 6), 4),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="ties_find_maximum_subarray_kadane",
        rendered=render_ties("find_maximum_subarray_kadane"),
    )


def test_the_best_subarray_is_found() -> None:
    keys = np.array([-1.0, 2.0, -0.5, 1.0, -3.0])
    probes = divide_and_conquer.find_maximum_subarray_kadane(keys)
    (_, (start, end), _) = probes.split_stages()
    assert start.data.argmax() == 1
    assert end.data.argmax() == 3


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
