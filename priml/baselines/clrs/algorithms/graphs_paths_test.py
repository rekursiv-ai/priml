"""Each path and tree algorithm's probes, against a golden minted after the parity proof."""

from __future__ import annotations

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import graphs_paths
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


@pytest.mark.parametrize(
    "name",
    [
        "mst_kruskal",
        "mst_prim",
        "bellman_ford",
        "dag_shortest_paths",
        "dijkstra",
        "floyd_warshall",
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


def test_kruskal_follows_both_trees_to_their_roots() -> None:
    # Edges by weight: (0, 1), (2, 4), (2, 3), (1, 2), (0, 3). Joining (2, 3)
    # walks 2 up to root 4, a larger root than 3's; (0, 3) closes a cycle.
    a = np.zeros((5, 5))
    for weight, (u, v) in enumerate([(0, 1), (2, 4), (2, 3), (1, 2), (0, 3)], start=1):
        a[u, v] = a[v, u] = weight
    _, (in_mst,), _ = graphs_paths.mst_kruskal(a).split_stages()
    # Nodes x nodes: mst_kruskal's in_mst marks each edge of the tree.
    expected = np.zeros((5, 5))
    for u, v in [(0, 1), (2, 4), (2, 3), (1, 2)]:
        expected[u, v] = expected[v, u] = 1
    assert np.array_equal(in_mst.data[0, ...], expected)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
