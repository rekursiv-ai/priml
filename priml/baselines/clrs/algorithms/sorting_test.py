"""Each sort's probes on sampled inputs, against a golden minted after the parity proof.

``scripts/clrs_parity.py`` proved every probe of every algorithm equal to the
reference's on run.py's batches; this golden pins those probes on small
inputs so a change to the port shows here without the reference.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import sorting
from priml.baselines.clrs.algorithms.tie_inputs import tie_inputs
from priml.baselines.clrs.samplers import ALGORITHMS, build_sampler
from priml.testing.golden import assert_text_golden


def render(name: str, lengths: tuple[int, ...], seeds: int) -> str:
    """Return every probe of ``name`` on ``seeds`` samples of each length, as text."""
    lines: list[str] = []
    for length in lengths:
        sampler = build_sampler(
            name,
            -1,
            seed=length,
            length=length,
            track_max_steps=False,
        )
        for _ in range(seeds):
            probes = ALGORITHMS[name][0](*sampler.sample())
            lines.extend(
                f"{name} n={length} {dp.name} {dp.data.dtype} {dp.data.tolist()}"
                for stage in probes.split_stages()
                for dp in stage
            )
    return "\n".join(lines)


TIE_SEEDS: Final = 8
"""Tie-laden inputs per algorithm, as ``clrs_parity.py ties`` draws them."""


def render_ties(name: str) -> str:
    """Return every probe of ``name``, then its arguments after, on each tie-laden input.

    ``scripts/clrs_parity.py ties`` proved these equal to the reference's.
    """
    lines: list[str] = []
    for seed in range(TIE_SEEDS):
        args = tie_inputs(name, seed)
        stages = ALGORITHMS[name][0](*args).split_stages()
        lines.extend(
            f"{seed} {stage} {dp.name} {dp.data.dtype} {dp.data.tolist()}"
            for stage, points in zip(
                ("inputs", "outputs", "hints"),
                stages,
                strict=True,
            )
            for dp in points
        )
        lines.extend(f"{seed} args {np.asarray(arg).tolist()}" for arg in args)
    return "\n".join(lines)


@pytest.mark.parametrize(
    "name",
    ["insertion_sort", "bubble_sort", "heapsort", "quicksort"],
)
def test_probes_match_the_golden(name: str) -> None:
    assert_text_golden(test_file=__file__, name=name, rendered=render(name, (2, 5), 3))
    assert_text_golden(
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


def test_sorting_sorts_and_records_the_order() -> None:
    keys = np.array([0.5, 0.25, 0.75])
    for algorithm in (
        sorting.insertion_sort,
        sorting.bubble_sort,
        sorting.heapsort,
        sorting.quicksort,
    ):
        probes = algorithm(keys.copy())
        _, (pred,), hints = probes.split_stages()
        # Node 1 is smallest, then 0, then 2: each points to its predecessor.
        assert pred.data.tolist() == [[1, 1, 0]]
        assert all(h.data.shape[1] == 1 for h in hints)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
