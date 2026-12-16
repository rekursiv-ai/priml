"""Each dynamic program's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import dynamic_programming
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize("name", ["matrix_chain_order", "lcs_length", "optimal_bst"])
def test_probes_match_the_golden(name: str, regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        rendered=render(name, (3, 5), 6),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


def test_lcs_first_row_points_left_after_a_match() -> None:
    _, (b,), _ = dynamic_programming.lcs_length(
        np.array([0, 2]),
        np.array([0, 1]),
    ).split_stages()
    assert np.array_equal(b.data[0, 0, 3, ...], [0.0, 0.0, 1.0, 0.0])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
