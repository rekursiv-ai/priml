"""Each search's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import searching
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize("name", ["minimum", "binary_search", "quickselect"])
def test_probes_match_the_golden(name: str, regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        rendered=render(name, (2, 5), 4),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


def test_each_search_finds_its_answer() -> None:
    keys = np.array([0.5, 0.25, 0.75, 0.125])
    (_, (minimum,), _) = searching.minimum(keys.copy()).split_stages()
    assert minimum.data.tolist() == [[0, 0, 0, 1]]
    sorted_keys = np.sort(keys)
    (_, (found,), _) = searching.binary_search(0.3, sorted_keys).split_stages()
    assert found.data.tolist() == [[0, 0, 1, 0]]
    (_, (median,), _) = searching.quickselect(keys.copy()).split_stages()
    assert median.data.tolist() == [[1, 0, 0, 0]]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
