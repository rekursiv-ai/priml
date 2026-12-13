"""Spanning trees and shortest paths, probed.

A port of the MST and shortest-path algorithms of
google-deepmind/clrs ``clrs/_src/algorithms/graphs.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order. ``graphs`` holds the searches.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.algorithms.graphs import graph_inputs, stack_probe
from priml.baselines.clrs.probing import Probes, graph, mask_one
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from priml.baselines.clrs.probing import Array, Floats, Ints, Value


def mst_kruskal(a: Floats | Ints) -> Probes:
    """Kruskal's minimum spanning tree (Kruskal, 1956).

    Args:
      a: The weighted undirected graph.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["mst_kruskal"])
    probes.push(Stage.INPUT, graph_inputs(a))
    n = a.shape[0]
    forest = _Kruskal(n, probes)
    lx: list[int] = []
    ly: list[int] = []
    wts: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            if a[i, j] > 0:
                lx.append(i)
                ly.append(j)
                wts.append(a.item(i, j))
    probes.push(
        Stage.HINT,
        {
            "in_mst_h": np.copy(forest.in_mst),
            "pi": np.copy(forest.pi),
            "u": mask_one(0, n),
            "v": mask_one(0, n),
            "root_u": mask_one(0, n),
            "root_v": mask_one(0, n),
            "mask_u": np.zeros(n),
            "mask_v": np.zeros(n),
            "phase": mask_one(0, 3),
        },
    )
    order = np.argsort(wts)
    for rank in range(len(wts)):
        ind = order.item(rank)
        forest.union(lx[ind], ly[ind])
    probes.push(Stage.OUTPUT, {"in_mst": np.copy(forest.in_mst)})
    probes.finalize()
    return probes


def mst_prim(a: Floats | Ints, s: int) -> Probes:
    """Prim's minimum spanning tree (Prim, 1957).

    Args:
      a: The weighted undirected graph.
      s: The tree's root.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["mst_prim"])
    n = a.shape[0]
    probes.push(Stage.INPUT, {**graph_inputs(a), "s": mask_one(s, n)})
    key = np.zeros(n)
    mark = np.zeros(n)
    in_queue = np.zeros(n)
    pi = np.arange(n)
    key[s] = 0
    in_queue[s] = 1
    state = {"pi_h": pi, "key": key, "mark": mark, "in_queue": in_queue}
    _queue_probe(probes, state, s)
    for _ in range(n):
        u = np.argsort(key + (1.0 - in_queue) * 1e9).item(0)
        if in_queue[u] == 0:
            break
        mark[u] = 1
        in_queue[u] = 0
        for v in range(n):
            if a[u, v] != 0 and mark[v] == 0 and (in_queue[v] == 0 or a[u, v] < key[v]):
                pi[v] = u
                key[v] = a[u, v]
                in_queue[v] = 1
        _queue_probe(probes, state, u)
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def bellman_ford(a: Floats | Ints, s: int) -> Probes:
    """Bellman-Ford's single-source shortest path (Bellman, 1958).

    Args:
      a: The weighted graph.
      s: The source.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["bellman_ford"])
    n = a.shape[0]
    probes.push(Stage.INPUT, {**graph_inputs(a), "s": mask_one(s, n)})
    d = np.zeros(n)
    pi = np.arange(n)
    msk = np.zeros(n)
    d[s] = 0
    msk[s] = 1
    while True:
        prev_d = np.copy(d)
        prev_msk = np.copy(msk)
        probes.push(
            Stage.HINT,
            {"pi_h": np.copy(pi), "d": np.copy(prev_d), "msk": np.copy(prev_msk)},
        )
        for u in range(n):
            for v in range(n):
                if prev_msk[u] == 1 and a[u, v] != 0:
                    if msk[v] == 0 or prev_d[u] + a[u, v] < d[v]:
                        d[v] = prev_d[u] + a[u, v]
                        pi[v] = u
                    msk[v] = 1
        if np.array_equal(d, prev_d):
            break
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def dijkstra(a: Floats | Ints, s: int) -> Probes:
    """Dijkstra's single-source shortest path (Dijkstra, 1959).

    Args:
      a: The weighted graph.
      s: The source.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["dijkstra"])
    n = a.shape[0]
    probes.push(Stage.INPUT, {**graph_inputs(a), "s": mask_one(s, n)})
    d = np.zeros(n)
    mark = np.zeros(n)
    in_queue = np.zeros(n)
    pi = np.arange(n)
    d[s] = 0
    in_queue[s] = 1
    state = {"pi_h": pi, "d": d, "mark": mark, "in_queue": in_queue}
    _queue_probe(probes, state, s)
    for _ in range(n):
        u = np.argsort(d + (1.0 - in_queue) * 1e9).item(0)
        if in_queue[u] == 0:
            break
        mark[u] = 1
        in_queue[u] = 0
        for v in range(n):
            if (
                a[u, v] != 0
                and mark[v] == 0
                and (in_queue[v] == 0 or d[u] + a[u, v] < d[v])
            ):
                pi[v] = u
                d[v] = d[u] + a[u, v]
                in_queue[v] = 1
        _queue_probe(probes, state, u)
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def dag_shortest_paths(a: Floats | Ints, s: int) -> Probes:
    """DAG shortest path: a topological sort from ``s``, then relaxation in its order.

    Args:
      a: The weighted acyclic graph.
      s: The source.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["dag_shortest_paths"])
    n = a.shape[0]
    probes.push(Stage.INPUT, {**graph_inputs(a), "s": mask_one(s, n)})
    pi = np.arange(n)
    d = np.zeros(n)
    mark = np.zeros(n)
    color = np.zeros(n, dtype=np.int32)
    topo = np.arange(n)
    s_prev = np.arange(n)
    topo_head = 0
    s_last = u = v = s

    state = {"pi_h": pi, "d": d, "mark": mark, "topo_h": topo}
    stack = (color, s_prev)

    def snapshot(phase: int) -> None:
        head = (topo_head, phase)
        probes.push(Stage.HINT, _dag_probe(state, stack, (s, u, v, s_last), head))

    snapshot(0)
    while True:
        if color[u] == 0:
            color[u] = 1
            snapshot(0)
        for v in range(n):
            if a[u, v] != 0 and color[v] == 0:
                color[v] = 1
                s_prev[v] = s_last
                s_last = v
                snapshot(0)
                break
        if s_last == u:
            color[u] = 2
            if color[topo_head] == 2:
                topo[u] = topo_head
            topo_head = u
            snapshot(0)
            if s_prev[u] == u:
                break
            pr = s_prev.item(s_last)
            s_prev[s_last] = s_last
            s_last = pr
        u = s_last
    d[topo_head] = 0
    mark[topo_head] = 1
    while topo[topo_head] != topo_head:
        i = topo_head
        mark[topo_head] = 1
        snapshot(1)
        for j in range(n):
            if a[i, j] != 0.0 and (mark[j] == 0 or d[i] + a[i, j] < d[j]):
                d[j] = d[i] + a[i, j]
                pi[j] = i
                mark[j] = 1
        topo_head = topo.item(topo_head)
    snapshot(1)
    probes.push(Stage.OUTPUT, {"pi": np.copy(pi)})
    probes.finalize()
    return probes


def floyd_warshall(a: Floats | Ints) -> Probes:
    """Floyd-Warshall's all-pairs shortest paths (Floyd, 1962).

    Args:
      a: The weighted graph.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["floyd_warshall"])
    n = a.shape[0]
    probes.push(Stage.INPUT, graph_inputs(a))
    big_d = np.copy(a)
    big_pi = np.zeros((n, n))
    msk = graph(np.copy(a))
    for i in range(n):
        for j in range(n):
            big_pi[i, j] = i
    for k in range(n):
        prev_d = np.copy(big_d)
        prev_msk = np.copy(msk)
        probes.push(
            Stage.HINT,
            {
                "Pi_h": np.copy(big_pi),
                "D": np.copy(prev_d),
                "msk": np.copy(prev_msk),
                "k": mask_one(k, n),
            },
        )
        for i in range(n):
            for j in range(n):
                if prev_msk[i, k] > 0 and prev_msk[k, j] > 0:
                    if msk[i, j] == 0 or prev_d[i, k] + prev_d[k, j] < big_d[i, j]:
                        big_d[i, j] = prev_d[i, k] + prev_d[k, j]
                        big_pi[i, j] = big_pi[k, j]
                    else:
                        big_d[i, j] = prev_d[i, j]
                    msk[i, j] = 1
    probes.push(Stage.OUTPUT, {"Pi": np.copy(big_pi)})
    probes.finalize()
    return probes


def _queue_probe(probes: Probes, state: Mapping[str, Array], u: int) -> None:
    """Push one Prim or Dijkstra snapshot: copies of ``state`` and the extracted node."""
    n = state["pi_h"].shape[0]
    probes.push(
        Stage.HINT,
        {**{k: np.copy(v) for k, v in state.items()}, "u": mask_one(u, n)},
    )


def _dag_probe(
    state: Mapping[str, Floats | Ints],
    stack: tuple[NDArray[np.int32], Ints],
    at: tuple[int, int, int, int],
    head: tuple[int, int],
) -> dict[str, Value]:
    """Return a ``dag_shortest_paths`` snapshot."""
    topo_head, phase = head
    n = stack[1].shape[0]
    copies: dict[str, Value] = {name: np.copy(values) for name, values in state.items()}
    return (
        copies
        | {"topo_head_h": mask_one(topo_head, n), "phase": phase}
        | stack_probe(*stack, at)
    )


class _Kruskal:
    """Kruskal's disjoint-set forest and the tree it grows (``mst_union``)."""

    def __init__(self, n: int, probes: Probes) -> None:
        self.pi = np.arange(n)
        self.in_mst = np.zeros((n, n))
        self.probes = probes

    def union(self, u: int, v: int) -> None:
        """Join the trees of an edge, compressing both paths to the roots.

        Args:
          u: The edge's first node.
          v: Its second.

        """
        pi, in_mst = self.pi, self.in_mst
        n = in_mst.shape[0]
        root_u, root_v = u, v
        mask_u, mask_v = np.zeros(n), np.zeros(n)
        mask_u[u] = 1
        mask_v[v] = 1
        masks = (mask_u, mask_v)
        self.snapshot((u, v, root_u, root_v), masks, 1)
        while pi[root_u] != root_u:
            root_u = pi.item(root_u)
            for i in range(n):
                if mask_u[i] == 1:
                    pi[i] = root_u
            mask_u[root_u] = 1
            self.snapshot((u, v, root_u, root_v), masks, 1)
        while pi[root_v] != root_v:
            root_v = pi.item(root_v)
            for i in range(n):
                if mask_v[i] == 1:
                    pi[i] = root_v
            mask_v[root_v] = 1
            self.snapshot((u, v, root_u, root_v), masks, 2)
        if root_u < root_v:
            in_mst[u, v] = in_mst[v, u] = 1
            pi[root_u] = root_v
        elif root_u > root_v:
            in_mst[u, v] = in_mst[v, u] = 1
            pi[root_v] = root_u
        self.snapshot((u, v, root_u, root_v), masks, 0)

    def snapshot(
        self,
        nodes: tuple[int, int, int, int],
        masks: tuple[Floats, Floats],
        phase: int,
    ) -> None:
        """Push one snapshot.

        Args:
          nodes: ``(u, v, root_u, root_v)``.
          masks: The nodes walked from ``u`` and from ``v``.
          phase: The union's phase.

        """
        n = self.pi.shape[0]
        u, v, root_u, root_v = nodes
        self.probes.push(
            Stage.HINT,
            {
                "in_mst_h": np.copy(self.in_mst),
                "pi": np.copy(self.pi),
                "u": mask_one(u, n),
                "v": mask_one(v, n),
                "root_u": mask_one(root_u, n),
                "root_v": mask_one(root_v, n),
                "mask_u": np.copy(masks[0]),
                "mask_v": np.copy(masks[1]),
                "phase": mask_one(phase, 3),
            },
        )
