"""Each greedy algorithm's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

import pytest

from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize("name", ["activity_selector", "task_scheduling"])
def test_probes_match_the_golden(name: str, regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        rendered=render(name, (2, 6), 3),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
