"""Graph searches: DFS, BFS, topological sort, articulation points, bridges, SCC.

A port of the depth- and breadth-first algorithms of google-deepmind/clrs
``clrs/_src/algorithms/graphs.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order. ``graphs_paths`` holds the rest of that file.

Each depth-first search keeps its stack as ``s_prev`` links from ``s_last``,
the top, as the reference does, and snapshots after discovering a node,
after following an edge, and after finishing a node.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.probing import Probes, array_cat, graph, mask_one
from priml.baselines.clrs.specs import MASKED, SPECS, Stage


if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from priml.baselines.clrs.probing import Floats, Ints, Value


def graph_inputs(a: Floats | Ints) -> dict[str, Value]:
    """Return a graph's inputs: positions, weights, and adjacency."""
    return {
        "pos": np.arange(a.shape[0]) / a.shape[0],
        "A": np.copy(a),
        "adj": graph(np.copy(a)),
    }


def stack_probe(
    color: NDArray[np.int32],
    s_prev: Ints,
    at: tuple[int, int, int, int],
) -> dict[str, Value]:
    """Return a depth-first search's stack snapshot.

    Args:
      color: Each node's color: unvisited, open, or done.
      s_prev: Each node's predecessor on the stack.
      at: ``(s, u, v, s_last)``.

    Returns:
      probes: The snapshot's stack probes.

    """
    n = len(color)
    s, u, v, s_last = at
    return {
        "color": array_cat(color, 3),
        "s_prev": np.copy(s_prev),
        "s": mask_one(s, n),
        "u": mask_one(u, n),
        "v": mask_one(v, n),
        "s_last": mask_one(s_last, n),
    }


def dfs(a: Floats | Ints) -> Probes:
    """Depth-first search (Moore, 1959).

    Args:
      a: The directed graph's adjacency.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["dfs"])
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    color = np.zeros(n, dtype=np.int32)
    pi = np.arange(n)
    d = np.zeros(n)
    f = np.zeros(n)
    s_prev = np.arange(n)
    time: float = 0

    def snapshot(at: tuple[int, int, int, int]) -> None:
        extra = {"pi_h": np.copy(pi), "d": np.copy(d), "f": np.copy(f), "time": time}
        probes.push(Stage.HINT, extra | stack_probe(color, s_prev, at))

    for s in range(n):
        if color[s] != 0:
            continue
        s_last = u = v = s
        snapshot((s, u, v, s_last))
        while True:
            if color[u] == 0 or d[u] == 0.0:
                time += 0.01
                d[u] = time
                color[u] = 1
                snapshot((s, u, v, s_last))
            for v in range(n):
                if a[u, v] != 0 and color[v] == 0:
                    pi[v] = u
                    color[v] = 1
                    s_prev[v] = s_last
                    s_last = v
                    snapshot((s, u, v, s_last))
                    break
            if s_last == u:
                color[u] = 2
                time += 0.01
                f[u] = time
                snapshot((s, u, v, s_last))
                if s_prev[u] == u:
                    break
                pr = s_prev.item(s_last)
                s_prev[s_last] = s_last
                s_last = pr
            u = s_last
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def bfs(a: Floats | Ints, s: int) -> Probes:
    """Breadth-first search (Moore, 1959).

    Args:
      a: The graph's adjacency.
      s: The source.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["bfs"])
    n = a.shape[0]
    probes.push(Stage.INPUT, {**graph_inputs(a), "s": mask_one(s, n)})
    reach = np.zeros(n)
    pi = np.arange(n)
    reach[s] = 1
    while True:
        prev_reach = np.copy(reach)
        probes.push(Stage.HINT, {"reach_h": np.copy(prev_reach), "pi_h": np.copy(pi)})
        for i in range(n):
            for j in range(n):
                if a[i, j] > 0 and prev_reach[i] == 1:
                    if pi[j] == j and j != s:
                        pi[j] = i
                    reach[j] = 1
        if np.array_equal(reach, prev_reach):
            break
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def topological_sort(a: Floats | Ints) -> Probes:
    """Topological sorting (Knuth, 1973).

    Args:
      a: The acyclic graph's adjacency.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["topological_sort"])
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    color = np.zeros(n, dtype=np.int32)
    topo = np.arange(n)
    s_prev = np.arange(n)
    topo_head = 0

    def snapshot(at: tuple[int, int, int, int]) -> None:
        extra = {"topo_h": np.copy(topo), "topo_head_h": mask_one(topo_head, n)}
        probes.push(Stage.HINT, extra | stack_probe(color, s_prev, at))

    for s in range(n):
        if color[s] != 0:
            continue
        s_last = u = v = s
        snapshot((s, u, v, s_last))
        while True:
            if color[u] == 0:
                color[u] = 1
                snapshot((s, u, v, s_last))
            for v in range(n):
                if a[u, v] != 0 and color[v] == 0:
                    color[v] = 1
                    s_prev[v] = s_last
                    s_last = v
                    snapshot((s, u, v, s_last))
                    break
            if s_last == u:
                color[u] = 2
                if color[topo_head] == 2:
                    topo[u] = topo_head
                topo_head = u
                snapshot((s, u, v, s_last))
                if s_prev[u] == u:
                    break
                pr = s_prev.item(s_last)
                s_prev[s_last] = s_last
                s_last = pr
            u = s_last
    probes.push(
        Stage.OUTPUT,
        {"topo": np.copy(topo), "topo_head": mask_one(topo_head, n)},
    )
    probes.finalize()
    return probes


def articulation_points(a: Floats | Ints) -> Probes:
    """Articulation points.

    Args:
      a: The undirected graph's adjacency.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["articulation_points"])
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    color = np.zeros(n, dtype=np.int32)
    pi = np.arange(n)
    d = np.zeros(n)
    f = np.zeros(n)
    s_prev = np.arange(n)
    time: float = 0
    low = np.zeros(n)
    child_cnt = np.zeros(n)
    is_cut = np.zeros(n)

    state = {
        "is_cut_h": is_cut,
        "pi_h": pi,
        "d": d,
        "f": f,
        "low": low,
        "child_cnt": child_cnt,
    }

    def snapshot(at: tuple[int, int, int, int]) -> None:
        probes.push(Stage.HINT, _search_probe(state, time, (color, s_prev), at))

    for s in range(n):
        if color[s] != 0:
            continue
        s_last = u = v = s
        snapshot((s, u, v, s_last))
        while True:
            if color[u] == 0 or d[u] == 0.0:
                time += 0.01
                d[u] = time
                low[u] = time
                color[u] = 1
                snapshot((s, u, v, s_last))
            for v in range(n):
                if a[u, v] == 0:
                    continue
                if color[v] == 0:
                    pi[v] = u
                    color[v] = 1
                    s_prev[v] = s_last
                    s_last = v
                    child_cnt[u] += 0.01
                    snapshot((s, u, v, s_last))
                    break
                if v != pi[u]:
                    low[u] = min(low.item(u), d.item(v))
                    snapshot((s, u, v, s_last))
            if s_last == u:
                color[u] = 2
                time += 0.01
                f[u] = time
                for v in range(n):
                    if pi[v] == u:
                        low[u] = min(low.item(u), low.item(v))
                        if pi[u] != u and low[v] >= d[u]:
                            is_cut[u] = 1
                if pi[u] == u and child_cnt[u] > 0.01:
                    is_cut[u] = 1
                snapshot((s, u, v, s_last))
                if s_prev[u] == u:
                    break
                pr = s_prev.item(s_last)
                s_prev[s_last] = s_last
                s_last = pr
            u = s_last
    probes.push(Stage.OUTPUT, {"is_cut": np.copy(is_cut)})
    probes.finalize()
    return probes


def bridges(a: Floats | Ints) -> Probes:
    """Bridges.

    Args:
      a: The undirected graph's adjacency.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["bridges"])
    adj = graph(np.copy(a))
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    color = np.zeros(n, dtype=np.int32)
    pi = np.arange(n)
    d = np.zeros(n)
    f = np.zeros(n)
    s_prev = np.arange(n)
    time: float = 0
    low = np.zeros(n)
    is_bridge = np.zeros((n, n)) + MASKED + adj

    state = {"is_bridge_h": is_bridge, "pi_h": pi, "d": d, "f": f, "low": low}

    def snapshot(at: tuple[int, int, int, int]) -> None:
        probes.push(Stage.HINT, _search_probe(state, time, (color, s_prev), at))

    for s in range(n):
        if color[s] != 0:
            continue
        s_last = u = v = s
        snapshot((s, u, v, s_last))
        while True:
            if color[u] == 0 or d[u] == 0.0:
                time += 0.01
                d[u] = time
                low[u] = time
                color[u] = 1
                snapshot((s, u, v, s_last))
            for v in range(n):
                if a[u, v] == 0:
                    continue
                if color[v] == 0:
                    pi[v] = u
                    color[v] = 1
                    s_prev[v] = s_last
                    s_last = v
                    snapshot((s, u, v, s_last))
                    break
                if v != pi[u]:
                    low[u] = min(low.item(u), d.item(v))
                    snapshot((s, u, v, s_last))
            if s_last == u:
                color[u] = 2
                time += 0.01
                f[u] = time
                for v in range(n):
                    if pi[v] == u:
                        low[u] = min(low.item(u), low.item(v))
                        if low[v] > d[u]:
                            is_bridge[u, v] = 1
                            is_bridge[v, u] = 1
                snapshot((s, u, v, s_last))
                if s_prev[u] == u:
                    break
                pr = s_prev.item(s_last)
                s_prev[s_last] = s_last
                s_last = pr
            u = s_last
    probes.push(Stage.OUTPUT, {"is_bridge": np.copy(is_bridge)})
    probes.finalize()
    return probes


def strongly_connected_components(a: Floats | Ints) -> Probes:
    """Kosaraju's strongly-connected components (Aho et al., 1974).

    Args:
      a: The directed graph's adjacency.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["strongly_connected_components"])
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    search = _SccSearch(a, probes)
    for s in range(n):
        if search.color[s] == 0:
            search.visit(s, phase=0)
    search.color = np.zeros(n, dtype=np.int32)
    search.s_prev = np.arange(n)
    for s in np.argsort(-search.f):
        if search.color[s] == 0:
            search.visit(s, phase=1)
    probes.push(Stage.OUTPUT, {"scc_id": np.copy(search.scc_id)})
    probes.finalize()
    return probes


class _SccSearch:
    """Kosaraju's two depth-first passes: on ``A``, then on its transpose."""

    def __init__(self, a: Floats | Ints, probes: Probes) -> None:
        n = a.shape[0]
        self.a = a
        self.a_t = np.transpose(a)
        self.probes = probes
        self.scc_id = np.arange(n)
        self.color = np.zeros(n, dtype=np.int32)
        self.d = np.zeros(n)
        self.f = np.zeros(n)
        self.s_prev = np.arange(n)
        self.time: float = 0

    def visit(self, s: int | np.integer, *, phase: int) -> None:
        """Search from ``s``: on ``A`` in phase 0; on its transpose, labelling, in 1.

        Args:
          s: The search's source.
          phase: 0 orders by finish time; 1 labels components.

        """
        edges = self.a if phase == 0 else self.a_t
        color, s_prev = self.color, self.s_prev
        s_last = u = v = s
        self.snapshot((s, u, v, s_last), phase)
        while True:
            if phase:
                self.scc_id[u] = s
            if color[u] == 0 or self.d[u] == 0.0:
                self.time += 0.01
                self.d[u] = self.time
                color[u] = 1
                self.snapshot((s, u, v, s_last), phase)
            for v in range(edges.shape[0]):
                if edges[u, v] != 0 and color[v] == 0:
                    color[v] = 1
                    s_prev[v] = s_last
                    s_last = v
                    self.snapshot((s, u, v, s_last), phase)
                    break
            if s_last == u:
                color[u] = 2
                self.time += 0.01
                self.f[u] = self.time
                self.snapshot((s, u, v, s_last), phase)
                if s_prev[u] == u:
                    break
                pr = s_prev.item(s_last)
                s_prev[s_last] = s_last
                s_last = pr
            u = s_last

    def snapshot(self, at: tuple[int | np.integer, ...], phase: int) -> None:
        """Push one snapshot.

        Args:
          at: ``(s, u, v, s_last)``.
          phase: The search's phase.

        """
        s, u, v, s_last = (int(x) for x in at)
        extra: Mapping[str, Value] = {
            "scc_id_h": np.copy(self.scc_id),
            "A_t": graph(np.copy(self.a_t)),
            "d": np.copy(self.d),
            "f": np.copy(self.f),
            "time": self.time,
            "phase": phase,
        }
        self.probes.push(
            Stage.HINT,
            {**extra, **stack_probe(self.color, self.s_prev, (s, u, v, s_last))},
        )


def _search_probe(
    state: Mapping[str, Floats | Ints],
    time: float,
    stack: tuple[NDArray[np.int32], Ints],
    at: tuple[int, int, int, int],
) -> dict[str, Value]:
    """Return a search's snapshot: copies of ``state``, ``time``, and its stack."""
    copies: dict[str, Value] = {name: np.copy(values) for name, values in state.items()}
    return copies | {"time": time} | stack_probe(*stack, at)
