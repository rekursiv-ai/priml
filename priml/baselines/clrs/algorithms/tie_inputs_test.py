"""The tie-laden inputs, against a golden; each category's tests pin the probes on them.

``scripts/clrs_parity.py ties`` proved every algorithm's probes on these
inputs equal to the reference's; a changed input would void that proof.
"""

from __future__ import annotations

import numpy as np

from priml.baselines.clrs.algorithms.tie_inputs import TIE_INPUTS, TIE_SEEDS, tie_inputs
from priml.baselines.clrs.specs import CLRS_30_ALGS
from priml.testing.golden import assert_text_golden


def test_inputs_match_the_golden(regenerate_golden: bool) -> None:
    lines = [
        f"{name} {seed} {[np.asarray(arg).tolist() for arg in tie_inputs(name, seed)]}"
        for name in CLRS_30_ALGS
        for seed in range(TIE_SEEDS)
    ]
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="tie_inputs",
        rendered="\n".join(lines),
    )


def test_every_algorithm_has_tie_inputs() -> None:
    assert set(TIE_INPUTS) == set(CLRS_30_ALGS)


def test_tie_inputs_hold_ties_and_embed_the_needle() -> None:
    (keys,) = tie_inputs("insertion_sort", 0)
    assert isinstance(keys, np.ndarray)
    assert len(np.unique(keys)) < len(keys)
    text, needle = tie_inputs("naive_string_matcher", 3)
    assert isinstance(text, np.ndarray)
    assert isinstance(needle, np.ndarray)
    windows = [text[s : s + len(needle)] for s in range(len(text) - len(needle) + 1)]
    assert any(np.array_equal(w, needle) for w in windows)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
