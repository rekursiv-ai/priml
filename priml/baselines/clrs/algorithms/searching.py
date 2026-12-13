"""Minimum, binary search, and quickselect, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/searching.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.probing import Probes, array, mask_one
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats, Ints


def minimum(a: Floats) -> Probes:
    """Minimum.

    Args:
      a: The keys.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["minimum"])
    a_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "key": np.copy(a)})
    probes.push(
        Stage.HINT,
        {"pred_h": array(np.copy(a_pos)), "min_h": mask_one(0, n), "i": mask_one(0, n)},
    )
    min_ = 0
    for i in range(1, n):
        if a[min_] > a[i]:
            min_ = i
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "min_h": mask_one(min_, n),
                "i": mask_one(i, n),
            },
        )
    probes.push(Stage.OUTPUT, {"min": mask_one(min_, n)})
    probes.finalize()
    return probes


def binary_search(x: float, a: Floats) -> Probes:
    """Binary search.

    Args:
      x: The target.
      a: The sorted keys.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["binary_search"])
    t_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": t_pos / n, "key": np.copy(a), "target": x})
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(t_pos)),
            "low": mask_one(0, n),
            "high": mask_one(n - 1, n),
            "mid": mask_one((n - 1) // 2, n),
        },
    )
    low = 0
    high = n - 1
    while low < high:
        mid = (low + high) // 2
        if x <= a[mid]:
            high = mid
        else:
            low = mid + 1
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(t_pos)),
                "low": mask_one(low, n),
                "high": mask_one(high, n),
                "mid": mask_one((low + high) // 2, n),
            },
        )
    probes.push(Stage.OUTPUT, {"return": mask_one(high, n)})
    probes.finalize()
    return probes


def quickselect(a: Floats) -> Probes:
    """Quickselect (Hoare, 1961): the element of rank ``len(a) // 2``.

    Args:
      a: The keys; partitioned in place.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["quickselect"])
    a_pos = np.arange(a.shape[0])
    probes.push(Stage.INPUT, {"pos": a_pos / a.shape[0], "key": np.copy(a)})
    p, r, i = 0, len(a) - 1, len(a) // 2
    while True:
        q = _partition(a, a_pos, (p, r), i, probes)
        k = q - p
        if i == k:
            break
        if i < k:
            r = q - 1
        else:
            p, i = q + 1, i - k - 1
    probes.push(Stage.OUTPUT, {"median": mask_one(a_pos.item(q), a.shape[0])})
    probes.finalize()
    return probes


def _partition(
    a: Floats,
    a_pos: Ints,
    pr: tuple[int, int],
    target: int,
    probes: Probes,
) -> int:
    """Partition ``a[p..r]`` around ``a[r]``; return the pivot's index (``partition``)."""
    p, r = pr
    n = a.shape[0]
    x = a.item(r)
    i = p - 1
    for j in range(p, r):
        if a[j] <= x:
            i += 1
            a[i], a[j] = a[j], a[i]
            a_pos[i], a_pos[j] = a_pos[j], a_pos[i]
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "p": mask_one(a_pos.item(p), n),
                "r": mask_one(a_pos.item(r), n),
                "i": mask_one(a_pos.item(i + 1), n),
                "j": mask_one(a_pos.item(j), n),
                "i_rank": (i + 1) / n,
                "target": target / n,
                "pivot": mask_one(a_pos.item(r), n),
            },
        )
    a[i + 1], a[r] = a[r], a[i + 1]
    a_pos[i + 1], a_pos[r] = a_pos[r], a_pos[i + 1]
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "p": mask_one(a_pos.item(p), n),
            "r": mask_one(a_pos.item(r), n),
            "i": mask_one(a_pos.item(i + 1), n),
            "j": mask_one(a_pos.item(r), n),
            "i_rank": (i + 1 - p) / n,
            "target": target / n,
            "pivot": mask_one(a_pos.item(i + 1), n),
        },
    )
    return i + 1
