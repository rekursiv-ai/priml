"""Each graph search's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import graphs
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize(
    "name",
    [
        "dfs",
        "bfs",
        "topological_sort",
        "articulation_points",
        "bridges",
        "strongly_connected_components",
    ],
)
def test_probes_match_the_golden(name: str, regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        rendered=render(name, (4, 7), 4),
    )
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


@pytest.mark.parametrize(
    ("edges", "cuts"),
    [
        ([(0, 1), (1, 2)], [0, 1, 0]),  # Node 1 separates its child from the root.
        ([(0, 1), (0, 2)], [1, 0, 0]),  # The root has two children.
        # A cycle 1-2-3 hangs off 1: the cycle reaches back to 1 itself, not above.
        ([(0, 1), (1, 2), (2, 3), (3, 1)], [0, 1, 0, 0]),
    ],
)
def test_articulation_points_finds_cut_nodes(
    edges: list[tuple[int, int]],
    cuts: list[int],
) -> None:
    a = np.zeros((len(cuts), len(cuts)))
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    _, (is_cut,), _ = graphs.articulation_points(a).split_stages()
    assert is_cut.data.tolist() == [cuts]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
