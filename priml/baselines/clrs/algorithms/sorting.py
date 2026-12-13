"""Insertion sort, bubble sort, heapsort, and quicksort, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/sorting.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs import probing
from priml.baselines.clrs.probing import Probes, array, heap, mask_one
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats, Ints


def insertion_sort(a: Floats) -> Probes:
    """Sort by insertion.

    Args:
      a: The keys; sorted in place.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["insertion_sort"])
    a_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "key": np.copy(a)})
    probes.push(
        Stage.HINT,
        {"pred_h": array(np.copy(a_pos)), "i": mask_one(0, n), "j": mask_one(0, n)},
    )
    for j in range(1, n):
        key = a.item(j)
        i = j - 1
        while i >= 0 and a[i] > key:
            a[i + 1] = a[i]
            a_pos[i + 1] = a_pos[i]
            i -= 1
        a[i + 1] = key
        stor_pos = a_pos.item(i + 1)
        a_pos[i + 1] = j
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "i": mask_one(stor_pos, n),
                "j": mask_one(j, n),
            },
        )
    probes.push(Stage.OUTPUT, {"pred": array(np.copy(a_pos))})
    probes.finalize()
    return probes


def bubble_sort(a: Floats) -> Probes:
    """Bubble sort.

    Args:
      a: The keys; sorted in place.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["bubble_sort"])
    a_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "key": np.copy(a)})
    probes.push(
        Stage.HINT,
        {"pred_h": array(np.copy(a_pos)), "i": mask_one(0, n), "j": mask_one(0, n)},
    )
    for i in range(n - 1):
        for j in reversed(range(i + 1, n)):
            if a[j] < a[j - 1]:
                a[j], a[j - 1] = a[j - 1], a[j]
                a_pos[j], a_pos[j - 1] = a_pos[j - 1], a_pos[j]
            probes.push(
                Stage.HINT,
                {
                    "pred_h": array(np.copy(a_pos)),
                    "i": mask_one(a_pos.item(i), n),
                    "j": mask_one(a_pos.item(j), n),
                },
            )
    probes.push(Stage.OUTPUT, {"pred": array(np.copy(a_pos))})
    probes.finalize()
    return probes


def heapsort(a: Floats) -> Probes:
    """Heapsort (Williams, 1964).

    Args:
      a: The keys; sorted in place.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["heapsort"])
    a_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "key": np.copy(a)})
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "parent": heap(np.copy(a_pos), n),
            "i": mask_one(n - 1, n),
            "j": mask_one(n - 1, n),
            "largest": mask_one(n - 1, n),
            "heap_size": mask_one(n - 1, n),
            "phase": mask_one(0, 3),
        },
    )
    for i in reversed(range(n)):
        _max_heapify(a, a_pos, probes, i, heap_size=n, ind=i, phase=0)
    heap_size = n
    for i in reversed(range(1, n)):
        a[0], a[i] = a[i], a[0]
        a_pos[0], a_pos[i] = a_pos[i], a_pos[0]
        heap_size -= 1
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "parent": heap(np.copy(a_pos), heap_size),
                "i": mask_one(a_pos.item(0), n),
                "j": mask_one(a_pos.item(i), n),
                "largest": mask_one(0, n),
                "heap_size": mask_one(a_pos.item(heap_size - 1), n),
                "phase": mask_one(1, 3),
            },
        )
        _max_heapify(a, a_pos, probes, 0, heap_size=heap_size, ind=i, phase=2)
    probes.push(Stage.OUTPUT, {"pred": array(np.copy(a_pos))})
    probes.finalize()
    return probes


def quicksort(a: Floats) -> Probes:
    """Quicksort (Hoare, 1962).

    Args:
      a: The keys; sorted in place.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["quicksort"])
    a_pos = np.arange(a.shape[0])
    probes.push(Stage.INPUT, {"pos": a_pos / a.shape[0], "key": np.copy(a)})
    _quicksort(a, a_pos, 0, len(a) - 1, probes)
    probes.push(Stage.OUTPUT, {"pred": array(np.copy(a_pos))})
    probes.finalize()
    return probes


def _max_heapify(
    a: Floats,
    a_pos: Ints,
    probes: Probes,
    i: int,
    *,
    heap_size: int,
    ind: int,
    phase: int,
) -> None:
    """Sift ``a[i]`` down the heap, recording each level (``max_heapify``)."""
    left, right = 2 * i + 1, 2 * i + 2
    largest = left if left < heap_size and a[left] > a[i] else i
    if right < heap_size and a[right] > a[largest]:
        largest = right
    if largest != i:
        a[i], a[largest] = a[largest], a[i]
        a_pos[i], a_pos[largest] = a_pos[largest], a_pos[i]
    n = a.shape[0]
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "parent": heap(np.copy(a_pos), heap_size),
            "i": mask_one(a_pos.item(ind), n),
            "j": mask_one(a_pos.item(i), n),
            "largest": mask_one(a_pos.item(largest), n),
            "heap_size": mask_one(a_pos.item(heap_size - 1), n),
            "phase": mask_one(phase, 3),
        },
    )
    if largest != i:
        _max_heapify(
            a,
            a_pos,
            probes,
            largest,
            heap_size=heap_size,
            ind=ind,
            phase=phase,
        )


def _quicksort(a: Floats, a_pos: Ints, p: int, r: int, probes: Probes) -> None:
    """Sort ``a[p..r]`` in place (the reference's recursive ``quicksort``)."""
    if p < r:
        q = _partition(a, a_pos, p, r, probes)
        _quicksort(a, a_pos, p, q - 1, probes)
        _quicksort(a, a_pos, q + 1, r, probes)


def _partition(a: Floats, a_pos: Ints, p: int, r: int, probes: Probes) -> int:
    """Partition ``a[p..r]`` around ``a[r]``; return the pivot's index (``partition``)."""
    n = a.shape[0]
    x = a.item(r)
    i = p - 1
    for j in range(p, r):
        if a[j] <= x:
            i += 1
            a[i], a[j] = a[j], a[i]
            a_pos[i], a_pos[j] = a_pos[j], a_pos[i]
        _partition_probe(probes, a_pos, (p, r, i + 1, j), n)
    a[i + 1], a[r] = a[r], a[i + 1]
    a_pos[i + 1], a_pos[r] = a_pos[r], a_pos[i + 1]
    _partition_probe(probes, a_pos, (p, r, i + 1, r), n)
    return i + 1


def _partition_probe(
    probes: Probes,
    a_pos: Ints,
    slots: tuple[int, int, int, int],
    n: int,
) -> None:
    """Push one ``partition`` snapshot: ``p``, ``r``, ``i``, ``j`` at those slots."""
    p, r, i, j = slots
    probes.push(
        Stage.HINT,
        {
            "pred_h": probing.array(np.copy(a_pos)),
            "p": mask_one(a_pos.item(p), n),
            "r": mask_one(a_pos.item(r), n),
            "i": mask_one(a_pos.item(i), n),
            "j": mask_one(a_pos.item(j), n),
        },
    )
