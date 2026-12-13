"""The CLRS-30 algorithm specs: every probe's stage, location, and type.

A port of google-deepmind/clrs ``clrs/_src/specs.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs).

An algorithm's spec names each of its probes: an ``input`` or ``output`` seen
once, or a ``hint``, one snapshot per step of the algorithm. Each lives on the
nodes, the edges, or the whole graph, and has a type that decides how it is
encoded, decoded, scored, and lost. Every algorithm has a ``pos`` input that
numbers its nodes.
"""

from __future__ import annotations

from enum import StrEnum
from types import MappingProxyType
from typing import Final


class Stage(StrEnum):
    """When a probe is seen: once before, once after, or at every step."""

    INPUT = "input"
    OUTPUT = "output"
    HINT = "hint"


class Location(StrEnum):
    """What a probe describes: each node, each ordered pair of nodes, or the graph."""

    NODE = "node"
    EDGE = "edge"
    GRAPH = "graph"


class Type(StrEnum):
    """How a probe's values are read."""

    SCALAR = "scalar"
    CATEGORICAL = "categorical"
    MASK = "mask"
    MASK_ONE = "mask_one"
    POINTER = "pointer"
    SHOULD_BE_PERMUTATION = "should_be_permutation"
    PERMUTATION_POINTER = "permutation_pointer"
    SOFT_POINTER = "soft_pointer"


POSITIVE: Final = 1
"""A class that holds (``OutputClass.POSITIVE``)."""

MASKED: Final = -1
"""A class that is not scored (``OutputClass.MASKED``)."""

type Spec = MappingProxyType[str, tuple[Stage, Location, Type]]
"""Each probe's name to its stage, location, and type, in the spec's order."""

CLRS_30_ALGS: Final = (
    "articulation_points",
    "activity_selector",
    "bellman_ford",
    "bfs",
    "binary_search",
    "bridges",
    "bubble_sort",
    "dag_shortest_paths",
    "dfs",
    "dijkstra",
    "find_maximum_subarray_kadane",
    "floyd_warshall",
    "graham_scan",
    "heapsort",
    "insertion_sort",
    "jarvis_march",
    "kmp_matcher",
    "lcs_length",
    "matrix_chain_order",
    "minimum",
    "mst_kruskal",
    "mst_prim",
    "naive_string_matcher",
    "optimal_bst",
    "quickselect",
    "quicksort",
    "segments_intersect",
    "strongly_connected_components",
    "task_scheduling",
    "topological_sort",
)
"""The benchmark's thirty algorithms, in the reference's order."""

NUM_SAMPLES_MULTIPLIER: Final = MappingProxyType(
    {
        "find_maximum_subarray_kadane": 32,
        "quickselect": 64,
        "minimum": 64,
        "binary_search": 64,
        "naive_string_matcher": 64,
        "kmp_matcher": 64,
        "segments_intersect": 64,
    },
)
"""Evaluation sample multipliers of algorithms scored on few signals; 1 elsewhere
(``CLRS_30_ALGS_SETTINGS``)."""

CATEGORIES: Final = MappingProxyType(
    {
        "heapsort": {"phase": 3},
        "lcs_length": {"key": 4, "b": 4, "b_h": 4},
        "dfs": {"color": 3},
        "topological_sort": {"color": 3},
        "strongly_connected_components": {"color": 3},
        "articulation_points": {"color": 3},
        "bridges": {"color": 3},
        "mst_kruskal": {"phase": 3},
        "dag_shortest_paths": {"color": 3},
        "naive_string_matcher": {"key": 4},
        "kmp_matcher": {"key": 4},
        "graham_scan": {"phase": 5},
        "jarvis_march": {"phase": 2},
    },
)
"""Classes of each algorithm's categorical probes; the last axis of their data."""

# Shorthand keeping the table below one probe per line.
_N: Final = Location.NODE
_E: Final = Location.EDGE
_G: Final = Location.GRAPH
_IN: Final = Stage.INPUT
_OUT: Final = Stage.OUTPUT
_H: Final = Stage.HINT
_SC: Final = Type.SCALAR
_CAT: Final = Type.CATEGORICAL
_M: Final = Type.MASK
_M1: Final = Type.MASK_ONE
_P: Final = Type.POINTER
_PERM: Final = Type.SHOULD_BE_PERMUTATION


def _spec(*probes: tuple[str, Stage, Location, Type]) -> Spec:
    return MappingProxyType({name: (stage, loc, t) for name, stage, loc, t in probes})


_SORT = (
    ("pos", _IN, _N, _SC),
    ("key", _IN, _N, _SC),
    ("pred", _OUT, _N, _PERM),
    ("pred_h", _H, _N, _P),
)
_DFS_STACK = (
    ("s_prev", _H, _N, _P),
    ("s", _H, _N, _M1),
    ("u", _H, _N, _M1),
    ("v", _H, _N, _M1),
    ("s_last", _H, _N, _M1),
)
_GRAPH_IN = (("pos", _IN, _N, _SC), ("A", _IN, _E, _SC), ("adj", _IN, _E, _M))
_SOURCE_IN = (
    ("pos", _IN, _N, _SC),
    ("s", _IN, _N, _M1),
    ("A", _IN, _E, _SC),
    ("adj", _IN, _E, _M),
)
_STRING_IN = (("string", _IN, _N, _M), ("pos", _IN, _N, _SC), ("key", _IN, _N, _CAT))
_GEOMETRY_IN = (("pos", _IN, _N, _SC), ("x", _IN, _N, _SC), ("y", _IN, _N, _SC))

SPECS: Final = MappingProxyType(
    {
        "insertion_sort": _spec(*_SORT, ("i", _H, _N, _M1), ("j", _H, _N, _M1)),
        "bubble_sort": _spec(*_SORT, ("i", _H, _N, _M1), ("j", _H, _N, _M1)),
        "heapsort": _spec(
            *_SORT,
            ("parent", _H, _N, _P),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
            ("largest", _H, _N, _M1),
            ("heap_size", _H, _N, _M1),
            ("phase", _H, _G, _CAT),
        ),
        "quicksort": _spec(
            *_SORT,
            ("p", _H, _N, _M1),
            ("r", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
        ),
        "quickselect": _spec(
            ("pos", _IN, _N, _SC),
            ("key", _IN, _N, _SC),
            ("median", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("p", _H, _N, _M1),
            ("r", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
            ("i_rank", _H, _G, _SC),
            ("target", _H, _G, _SC),
            ("pivot", _H, _N, _M1),
        ),
        "minimum": _spec(
            ("pos", _IN, _N, _SC),
            ("key", _IN, _N, _SC),
            ("min", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("min_h", _H, _N, _M1),
            ("i", _H, _N, _M1),
        ),
        "binary_search": _spec(
            ("pos", _IN, _N, _SC),
            ("key", _IN, _N, _SC),
            ("target", _IN, _G, _SC),
            ("return", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("low", _H, _N, _M1),
            ("high", _H, _N, _M1),
            ("mid", _H, _N, _M1),
        ),
        "find_maximum_subarray_kadane": _spec(
            ("pos", _IN, _N, _SC),
            ("key", _IN, _N, _SC),
            ("start", _OUT, _N, _M1),
            ("end", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("best_low", _H, _N, _M1),
            ("best_high", _H, _N, _M1),
            ("best_sum", _H, _G, _SC),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
            ("sum", _H, _G, _SC),
        ),
        "matrix_chain_order": _spec(
            ("pos", _IN, _N, _SC),
            ("p", _IN, _N, _SC),
            ("s", _OUT, _E, _P),
            ("pred_h", _H, _N, _P),
            ("m", _H, _E, _SC),
            ("s_h", _H, _E, _P),
            ("msk", _H, _E, _M),
        ),
        "lcs_length": _spec(
            *_STRING_IN,
            ("b", _OUT, _E, _CAT),
            ("pred_h", _H, _N, _P),
            ("b_h", _H, _E, _CAT),
            ("c", _H, _E, _SC),
        ),
        "optimal_bst": _spec(
            ("pos", _IN, _N, _SC),
            ("p", _IN, _N, _SC),
            ("q", _IN, _N, _SC),
            ("root", _OUT, _E, _P),
            ("pred_h", _H, _N, _P),
            ("root_h", _H, _E, _P),
            ("e", _H, _E, _SC),
            ("w", _H, _E, _SC),
            ("msk", _H, _E, _M),
        ),
        "activity_selector": _spec(
            ("pos", _IN, _N, _SC),
            ("s", _IN, _N, _SC),
            ("f", _IN, _N, _SC),
            ("selected", _OUT, _N, _M),
            ("pred_h", _H, _N, _P),
            ("selected_h", _H, _N, _M),
            ("m", _H, _N, _M1),
            ("k", _H, _N, _M1),
        ),
        "task_scheduling": _spec(
            ("pos", _IN, _N, _SC),
            ("d", _IN, _N, _SC),
            ("w", _IN, _N, _SC),
            ("selected", _OUT, _N, _M),
            ("pred_h", _H, _N, _P),
            ("selected_h", _H, _N, _M),
            ("i", _H, _N, _M1),
            ("t", _H, _G, _SC),
        ),
        "dfs": _spec(
            *_GRAPH_IN,
            ("pi", _OUT, _N, _P),
            ("pi_h", _H, _N, _P),
            ("color", _H, _N, _CAT),
            ("d", _H, _N, _SC),
            ("f", _H, _N, _SC),
            *_DFS_STACK,
            ("time", _H, _G, _SC),
        ),
        "topological_sort": _spec(
            *_GRAPH_IN,
            ("topo", _OUT, _N, _P),
            ("topo_head", _OUT, _N, _M1),
            ("topo_h", _H, _N, _P),
            ("topo_head_h", _H, _N, _M1),
            ("color", _H, _N, _CAT),
            *_DFS_STACK,
        ),
        "strongly_connected_components": _spec(
            *_GRAPH_IN,
            ("scc_id", _OUT, _N, _P),
            ("scc_id_h", _H, _N, _P),
            ("A_t", _H, _E, _M),
            ("color", _H, _N, _CAT),
            ("d", _H, _N, _SC),
            ("f", _H, _N, _SC),
            *_DFS_STACK,
            ("time", _H, _G, _SC),
            ("phase", _H, _G, _M),
        ),
        "articulation_points": _spec(
            *_GRAPH_IN,
            ("is_cut", _OUT, _N, _M),
            ("is_cut_h", _H, _N, _M),
            ("pi_h", _H, _N, _P),
            ("color", _H, _N, _CAT),
            ("d", _H, _N, _SC),
            ("f", _H, _N, _SC),
            ("low", _H, _N, _SC),
            ("child_cnt", _H, _N, _SC),
            *_DFS_STACK,
            ("time", _H, _G, _SC),
        ),
        "bridges": _spec(
            *_GRAPH_IN,
            ("is_bridge", _OUT, _E, _M),
            ("is_bridge_h", _H, _E, _M),
            ("pi_h", _H, _N, _P),
            ("color", _H, _N, _CAT),
            ("d", _H, _N, _SC),
            ("f", _H, _N, _SC),
            ("low", _H, _N, _SC),
            *_DFS_STACK,
            ("time", _H, _G, _SC),
        ),
        "bfs": _spec(
            *_SOURCE_IN,
            ("pi", _OUT, _N, _P),
            ("reach_h", _H, _N, _M),
            ("pi_h", _H, _N, _P),
        ),
        "mst_kruskal": _spec(
            *_GRAPH_IN,
            ("in_mst", _OUT, _E, _M),
            ("in_mst_h", _H, _E, _M),
            ("pi", _H, _N, _P),
            ("u", _H, _N, _M1),
            ("v", _H, _N, _M1),
            ("root_u", _H, _N, _M1),
            ("root_v", _H, _N, _M1),
            ("mask_u", _H, _N, _M),
            ("mask_v", _H, _N, _M),
            ("phase", _H, _G, _CAT),
        ),
        "mst_prim": _spec(
            *_SOURCE_IN,
            ("pi", _OUT, _N, _P),
            ("pi_h", _H, _N, _P),
            ("key", _H, _N, _SC),
            ("mark", _H, _N, _M),
            ("in_queue", _H, _N, _M),
            ("u", _H, _N, _M1),
        ),
        "bellman_ford": _spec(
            *_SOURCE_IN,
            ("pi", _OUT, _N, _P),
            ("pi_h", _H, _N, _P),
            ("d", _H, _N, _SC),
            ("msk", _H, _N, _M),
        ),
        "dag_shortest_paths": _spec(
            *_SOURCE_IN,
            ("pi", _OUT, _N, _P),
            ("pi_h", _H, _N, _P),
            ("d", _H, _N, _SC),
            ("mark", _H, _N, _M),
            ("topo_h", _H, _N, _P),
            ("topo_head_h", _H, _N, _M1),
            ("color", _H, _N, _CAT),
            ("s_prev", _H, _N, _P),
            ("u", _H, _N, _M1),
            ("v", _H, _N, _M1),
            ("s_last", _H, _N, _M1),
            ("phase", _H, _G, _M),
        ),
        "dijkstra": _spec(
            *_SOURCE_IN,
            ("pi", _OUT, _N, _P),
            ("pi_h", _H, _N, _P),
            ("d", _H, _N, _SC),
            ("mark", _H, _N, _M),
            ("in_queue", _H, _N, _M),
            ("u", _H, _N, _M1),
        ),
        "floyd_warshall": _spec(
            *_GRAPH_IN,
            ("Pi", _OUT, _E, _P),
            ("Pi_h", _H, _E, _P),
            ("D", _H, _E, _SC),
            ("msk", _H, _E, _M),
            ("k", _H, _N, _M1),
        ),
        "naive_string_matcher": _spec(
            *_STRING_IN,
            ("match", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("s", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
        ),
        "kmp_matcher": _spec(
            *_STRING_IN,
            ("match", _OUT, _N, _M1),
            ("pred_h", _H, _N, _P),
            ("pi", _H, _N, _P),
            ("is_reset", _H, _N, _M),
            ("k", _H, _N, _M1),
            ("k_reset", _H, _G, _M),
            ("q", _H, _N, _M1),
            ("q_reset", _H, _G, _M),
            ("s", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("phase", _H, _G, _M),
        ),
        "segments_intersect": _spec(
            *_GEOMETRY_IN,
            ("intersect", _OUT, _G, _M),
            ("i", _H, _N, _M1),
            ("j", _H, _N, _M1),
            ("k", _H, _N, _M1),
            ("dir", _H, _N, _SC),
            ("on_seg", _H, _N, _M),
        ),
        "graham_scan": _spec(
            *_GEOMETRY_IN,
            ("in_hull", _OUT, _N, _M),
            ("best", _H, _N, _M1),
            ("atans", _H, _N, _SC),
            ("in_hull_h", _H, _N, _M),
            ("stack_prev", _H, _N, _P),
            ("last_stack", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("phase", _H, _G, _CAT),
        ),
        "jarvis_march": _spec(
            *_GEOMETRY_IN,
            ("in_hull", _OUT, _N, _M),
            ("pred_h", _H, _N, _P),
            ("in_hull_h", _H, _N, _M),
            ("best", _H, _N, _M1),
            ("last_point", _H, _N, _M1),
            ("endpoint", _H, _N, _M1),
            ("i", _H, _N, _M1),
            ("phase", _H, _G, _CAT),
        ),
    },
)
"""Every algorithm's spec, keyed by algorithm name."""
