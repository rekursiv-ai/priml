"""Small inputs full of ties, for every CLRS-30 algorithm, from NumPy alone.

``run.py``'s samplers draw continuous keys and weights, so equal keys, equal
path costs, zero sums, and collinear points never occur there, and the
parity proof never sees which way an algorithm breaks a tie. These inputs
are drawn from a small integer range instead. The module imports only NumPy,
so the reference's interpreter loads this same file to record its probes on
them (``scripts/clrs_reference.py ties``).
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


type Inputs = tuple[float | np.ndarray, ...]
"""One call's positional arguments."""

NODES: Final = 5
"""Nodes, keys, or points per input."""

TIE_SEEDS: Final = 8
"""Tie-laden inputs per algorithm in the ties proof."""


def _keys(rng: np.random.RandomState) -> np.ndarray:
    return rng.randint(3, size=NODES).astype(np.float64)


def _undirected(rng: np.random.RandomState, high: int) -> np.ndarray:
    upper = np.triu(rng.randint(high, size=(NODES, NODES)), k=1)
    return (upper + upper.T).astype(np.float64)


def _directed(rng: np.random.RandomState, high: int) -> np.ndarray:
    edges = rng.randint(high, size=(NODES, NODES))
    np.fill_diagonal(edges, 0)
    return edges.astype(np.float64)


def _acyclic(rng: np.random.RandomState, high: int) -> np.ndarray:
    return np.triu(rng.randint(high, size=(NODES, NODES)), k=1).astype(np.float64)


def _searched(rng: np.random.RandomState) -> Inputs:
    keys = np.sort(_keys(rng))
    return rng.randint(6) / 2, keys


def _grid_points(rng: np.random.RandomState) -> Inputs:
    cells = rng.permutation(9)[:NODES]
    return (cells % 3).astype(np.float64), (cells // 3).astype(np.float64)


def _segments(rng: np.random.RandomState) -> Inputs:
    return (
        rng.randint(3, size=4).astype(np.float64),
        rng.randint(3, size=4).astype(np.float64),
    )


def _activities(rng: np.random.RandomState) -> Inputs:
    starts = _keys(rng)
    return starts, starts + rng.randint(1, 3, size=NODES)


def _tasks(rng: np.random.RandomState) -> Inputs:
    return rng.randint(1, NODES + 1, size=NODES), _keys(rng) + 1


def _strings(rng: np.random.RandomState) -> Inputs:
    # The needle is cut from the haystack: their naive matcher leaves a
    # no-match's probes unfinalized, as their sampler never draws one.
    text = rng.randint(2, size=6)
    start = rng.randint(4)
    return text, text[start : start + 3].copy()


TIE_INPUTS: Final[Mapping[str, Callable[[np.random.RandomState], Inputs]]] = (
    MappingProxyType(
        {
            "insertion_sort": lambda rng: (_keys(rng),),
            "bubble_sort": lambda rng: (_keys(rng),),
            "heapsort": lambda rng: (_keys(rng),),
            "quicksort": lambda rng: (_keys(rng),),
            "quickselect": lambda rng: (_keys(rng),),
            "minimum": lambda rng: (_keys(rng),),
            "binary_search": _searched,
            "find_maximum_subarray_kadane": lambda rng: (
                rng.randint(-2, 3, size=NODES).astype(np.float64),
            ),
            "matrix_chain_order": lambda rng: (_keys(rng) + 1,),
            "lcs_length": lambda rng: (rng.randint(2, size=4), rng.randint(2, size=3)),
            "optimal_bst": lambda rng: (
                rng.randint(1, 3, size=NODES - 1) / 8,
                rng.randint(1, 3, size=NODES) / 8,
            ),
            "activity_selector": _activities,
            "task_scheduling": _tasks,
            "dfs": lambda rng: (_directed(rng, 2),),
            "topological_sort": lambda rng: (_acyclic(rng, 2),),
            "strongly_connected_components": lambda rng: (_directed(rng, 2),),
            "articulation_points": lambda rng: (_undirected(rng, 2),),
            "bridges": lambda rng: (_undirected(rng, 2),),
            "bfs": lambda rng: (_undirected(rng, 2), rng.randint(NODES)),
            "mst_kruskal": lambda rng: (_undirected(rng, 3),),
            "mst_prim": lambda rng: (_undirected(rng, 3), rng.randint(NODES)),
            "bellman_ford": lambda rng: (_directed(rng, 3), rng.randint(NODES)),
            "dag_shortest_paths": lambda rng: (_acyclic(rng, 3), rng.randint(NODES)),
            "dijkstra": lambda rng: (_undirected(rng, 3), rng.randint(NODES)),
            "floyd_warshall": lambda rng: (_directed(rng, 3),),
            "naive_string_matcher": _strings,
            "kmp_matcher": _strings,
            "segments_intersect": _segments,
            "graham_scan": _grid_points,
            "jarvis_march": _grid_points,
        },
    )
)
"""Each algorithm's tie-laden arguments, drawn from a ``RandomState``."""


def tie_inputs(name: str, seed: int) -> Inputs:
    """Return ``name``'s tie-laden arguments for ``seed``.

    Args:
      name: The algorithm.
      seed: The ``RandomState`` seed.

    Returns:
      inputs: Its positional arguments.

    """
    return TIE_INPUTS[name](np.random.RandomState(seed))
