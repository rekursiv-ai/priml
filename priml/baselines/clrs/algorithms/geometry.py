"""Segment intersection, Graham scan, and Jarvis' march, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/geometry.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order, and the same float64 arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import numpy as np

from priml.baselines.clrs.probing import Probes, array, mask_one
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats, Ints


def segments_intersect(xs: Floats, ys: Floats) -> Probes:
    """Segment intersection: does segment 0-1 meet segment 2-3.

    Args:
      xs: The four endpoints' x coordinates.
      ys: Their y coordinates.

    Returns:
      probes: The run's probes.

    Raises:
      ValueError: There are not four endpoints.

    """
    if xs.shape != (4,) or ys.shape != (4,):
        raise ValueError(f"Two segments have four endpoints, not {xs.shape}.")
    probes = Probes(SPECS["segments_intersect"])
    a_pos = np.arange(xs.shape[0])
    dirs = np.zeros(xs.shape[0])
    on_seg = np.zeros(xs.shape[0])
    probes.push(
        Stage.INPUT,
        {"pos": a_pos / a_pos.shape[0], "x": np.copy(xs), "y": np.copy(ys)},
    )
    _segments_probe(probes, (0, 0, 0), dirs, on_seg)
    for k, (i, j) in enumerate(((2, 3), (2, 3), (0, 1), (0, 1))):
        dirs[k] = _direction(xs, ys, i, j, k)
        on_seg[k] = _on_segment(xs, ys, i, j, k)
        _segments_probe(probes, (i, j, k), dirs, on_seg)
    ret = 0
    if (
        ((dirs[0] > 0 and dirs[1] < 0) or (dirs[0] < 0 and dirs[1] > 0))
        and ((dirs[2] > 0 and dirs[3] < 0) or (dirs[2] < 0 and dirs[3] > 0))
    ) or (
        (dirs[0] == 0 and on_seg[0])
        or (dirs[1] == 0 and on_seg[1])
        or (dirs[2] == 0 and on_seg[2])
        or (dirs[3] == 0 and on_seg[3])
    ):
        ret = 1
    probes.push(Stage.OUTPUT, {"intersect": ret})
    probes.finalize()
    return probes


def graham_scan(xs: Floats, ys: Floats) -> Probes:
    """Graham scan convex hull (Graham, 1972).

    Args:
      xs: The points' x coordinates.
      ys: Their y coordinates.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["graham_scan"])
    n = xs.shape[0]
    a_pos = np.arange(n)
    in_hull = np.zeros(n)
    stack_prev = np.arange(n)
    atans = np.zeros(n)
    probes.push(Stage.INPUT, {"pos": a_pos / n, "x": np.copy(xs), "y": np.copy(ys)})
    scan = (atans, in_hull, stack_prev)
    _graham_probe(probes, scan, (0, 0, 0), 0)
    best = _lowest(xs, ys)
    in_hull[best] = 1
    last_stack = best
    _graham_probe(probes, scan, (best, last_stack, best), 1)
    for i in range(n):
        if i != best:
            atans[i] = math.atan2(
                ys.item(i) - ys.item(best),
                xs.item(i) - xs.item(best),
            )
    atans[best] = -123_456_789
    ind = np.argsort(atans)
    atans[best] = 0
    _graham_probe(probes, scan, (best, last_stack, best), 2)
    for i in range(1, n):
        if i >= 3:
            while _clockwise_or_on(
                xs,
                ys,
                stack_prev.item(last_stack),
                last_stack,
                ind.item(i),
            ):
                prev_last = last_stack
                last_stack = stack_prev.item(last_stack)
                stack_prev[prev_last] = prev_last
                in_hull[prev_last] = 0
                _graham_probe(
                    probes,
                    scan,
                    (best, last_stack, a_pos.item(ind.item(i))),
                    3,
                )
        in_hull[ind[i]] = 1
        stack_prev[ind[i]] = last_stack
        last_stack = ind.item(i)
        _graham_probe(probes, scan, (best, last_stack, a_pos.item(ind.item(i))), 4)
    probes.push(Stage.OUTPUT, {"in_hull": np.copy(in_hull)})
    probes.finalize()
    return probes


def jarvis_march(xs: Floats, ys: Floats) -> Probes:
    """Jarvis' march convex hull (Jarvis, 1973).

    Args:
      xs: The points' x coordinates.
      ys: Their y coordinates.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["jarvis_march"])
    n = xs.shape[0]
    a_pos = np.arange(n)
    in_hull = np.zeros(n)
    probes.push(Stage.INPUT, {"pos": a_pos / n, "x": np.copy(xs), "y": np.copy(ys)})
    march = (a_pos, in_hull)
    _jarvis_probe(probes, march, (0, 0, 0, 0), 0)
    best = _lowest(xs, ys)
    in_hull[best] = 1
    last_point = best
    endpoint = 0
    _jarvis_probe(probes, march, (best, last_point, endpoint, 0), 1)
    while True:
        for i in range(n):
            if endpoint == last_point or (
                i not in (last_point, endpoint)
                and _clockwise_or_on(xs, ys, last_point, endpoint, i)
            ):
                endpoint = i
            _jarvis_probe(probes, march, (best, last_point, endpoint, i), 1)
        if in_hull[endpoint] > 0:
            break
        in_hull[endpoint] = 1
        last_point = endpoint
        endpoint = 0
        _jarvis_probe(probes, march, (best, last_point, endpoint, 0), 1)
    probes.push(Stage.OUTPUT, {"in_hull": np.copy(in_hull)})
    probes.finalize()
    return probes


def _direction(xs: Floats, ys: Floats, i: int, j: int, k: int) -> float:
    """Cross product of ``k - i`` with ``j - i`` (``direction``)."""
    x1, y1 = xs.item(k) - xs.item(i), ys.item(k) - ys.item(i)
    x2, y2 = xs.item(j) - xs.item(i), ys.item(j) - ys.item(i)
    return x1 * y2 - x2 * y1


def _on_segment(xs: Floats, ys: Floats, i: int, j: int, k: int) -> int:
    """Whether point ``k`` lies in the bounding box of ``i`` and ``j`` (``on_segment``)."""
    xi, xj, xk = xs.item(i), xs.item(j), xs.item(k)
    yi, yj, yk = ys.item(i), ys.item(j), ys.item(k)
    if min(xi, xj) <= xk <= max(xi, xj) and min(yi, yj) <= yk <= max(yi, yj):
        return 1
    return 0


def _segments_probe(
    probes: Probes,
    ijk: tuple[int, int, int],
    dirs: Floats,
    on_seg: Floats,
) -> None:
    """Push one ``segments_intersect`` snapshot."""
    i, j, k = ijk
    probes.push(
        Stage.HINT,
        {
            "i": mask_one(i, 4),
            "j": mask_one(j, 4),
            "k": mask_one(k, 4),
            "dir": np.copy(dirs),
            "on_seg": np.copy(on_seg),
        },
    )


def _lowest(xs: Floats, ys: Floats) -> int:
    """Return the lowest point, leftmost among ties."""
    best = 0
    for i in range(1, xs.shape[0]):
        if ys[i] < ys[best] or (ys[i] == ys[best] and xs[i] < xs[best]):
            best = i
    return best


def _clockwise_or_on(xs: Floats, ys: Floats, i: int, j: int, k: int) -> bool:
    """Whether ``i, j, k`` does not turn counter-clockwise (``counter_clockwise``)."""
    xi, xj, xk = xs.item(i), xs.item(j), xs.item(k)
    yi, yj, yk = ys.item(i), ys.item(j), ys.item(k)
    return (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi) <= 0


def _graham_probe(
    probes: Probes,
    scan: tuple[Floats, Floats, Ints],
    at: tuple[int, int, int],
    phase: int,
) -> None:
    """Push one ``graham_scan`` snapshot at ``(best, last_stack, i)``."""
    atans, in_hull, stack_prev = scan
    n = atans.shape[0]
    probes.push(
        Stage.HINT,
        {
            "best": mask_one(at[0], n),
            "atans": np.copy(atans),
            "in_hull_h": np.copy(in_hull),
            "stack_prev": np.copy(stack_prev),
            "last_stack": mask_one(at[1], n),
            "i": mask_one(at[2], n),
            "phase": mask_one(phase, 5),
        },
    )


def _jarvis_probe(
    probes: Probes,
    march: tuple[Ints, Floats],
    at: tuple[int, int, int, int],
    phase: int,
) -> None:
    """Push one ``jarvis_march`` snapshot at ``(best, last_point, endpoint, i)``."""
    a_pos, in_hull = march
    n = a_pos.shape[0]
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "in_hull_h": np.copy(in_hull),
            "best": mask_one(at[0], n),
            "last_point": mask_one(at[1], n),
            "endpoint": mask_one(at[2], n),
            "i": mask_one(at[3], n),
            "phase": mask_one(phase, 2),
        },
    )
