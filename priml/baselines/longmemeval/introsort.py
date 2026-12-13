"""NumPy 1.26.3's float64 ``argsort``, element for element, on any host.

LongMemEval ranks BM25 scores with ``np.argsort(scores)[::-1]``
(``src/retrieval/run_retrieval.py:111`` of xiaowu0162/LongMemEval at
9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT). Scores tie often (every
document sharing no query word scores 0), and ``argsort``'s default kind is not
stable, so the order of tied documents -- and with it recall and NDCG at a
cutoff -- is whatever the sorting algorithm leaves. Measured on this AMD
AVX-512 host over 44 tie-heavy arrays: NumPy 1.26.3 with its AVX-512 kernel
and without it disagree on 40; NumPy 2.5.5 and 1.26.3 (both AVX-512) disagree
on 14. The reference is therefore pinned to NumPy 1.26.3's portable path
(``NPY_DISABLE_CPU_FEATURES`` naming the AVX-512 features), which is the
scalar introsort below, and this module reproduces it in plain Python so the
port's order is the same on every host and every NumPy.

The algorithm is ``aquicksort_`` of ``numpy/core/src/npysort/quicksort.cpp``
and ``aheapsort_`` of ``npysort_heapsort.h`` at NumPy v1.26.3 (BSD-3-Clause):
median-of-three quicksort down to partitions of 16, then insertion sort, with
heapsort once the depth budget of twice the bit length is spent. Comparisons
are ``DOUBLE_LT``, which orders NaN last.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import math


if TYPE_CHECKING:
    from collections.abc import Sequence


SMALL_QUICKSORT: Final = 15
"""NumPy's ``SMALL_QUICKSORT``: partitions of at most 16 go to insertion sort."""


def argsort(values: Sequence[float]) -> list[int]:
    """Return the indices that sort ``values`` ascending, as NumPy 1.26.3's scalar path.

    Args:
      values: The keys.

    Returns:
      order: A permutation of ``range(len(values))``; ties fall where
        NumPy 1.26.3's introsort leaves them.

    """
    v = list(values)
    tosort = list(range(len(v)))
    pl, pr = 0, len(v) - 1
    stack: list[tuple[int, int, int]] = []
    depth = max(len(v).bit_length() - 1, 0) * 2
    while True:
        if depth < 0:
            _heapsort(v, tosort, pl, pr - pl + 1)
        else:
            while pr - pl > SMALL_QUICKSORT:
                pi = _partition(v, tosort, pl, pr)
                depth -= 1
                # The larger side waits on the stack; the smaller is sorted next.
                if pi - pl < pr - pi:
                    stack.append((pi + 1, pr, depth))
                    pr = pi - 1
                else:
                    stack.append((pl, pi - 1, depth))
                    pl = pi + 1
            _insertion_sort(v, tosort, pl, pr)
        if not stack:
            return tosort
        pl, pr, depth = stack.pop()


def less(a: float, b: float) -> bool:
    """NumPy's ``DOUBLE_LT``: ``a < b``, with NaN after every number."""
    return a < b or (math.isnan(b) and not math.isnan(a))


def _partition(v: list[float], tosort: list[int], pl: int, pr: int) -> int:
    """Median-of-three partition of ``tosort[pl:pr + 1]``; return the pivot's slot."""
    pm = pl + ((pr - pl) >> 1)
    if less(v[tosort[pm]], v[tosort[pl]]):
        tosort[pm], tosort[pl] = tosort[pl], tosort[pm]
    if less(v[tosort[pr]], v[tosort[pm]]):
        tosort[pr], tosort[pm] = tosort[pm], tosort[pr]
    if less(v[tosort[pm]], v[tosort[pl]]):
        tosort[pm], tosort[pl] = tosort[pl], tosort[pm]
    vp = v[tosort[pm]]
    pi, pj = pl, pr - 1
    tosort[pm], tosort[pj] = tosort[pj], tosort[pm]
    while True:
        pi += 1
        while less(v[tosort[pi]], vp):
            pi += 1
        pj -= 1
        while less(vp, v[tosort[pj]]):
            pj -= 1
        if pi >= pj:
            break
        tosort[pi], tosort[pj] = tosort[pj], tosort[pi]
    tosort[pi], tosort[pr - 1] = tosort[pr - 1], tosort[pi]
    return pi


def _insertion_sort(v: list[float], tosort: list[int], pl: int, pr: int) -> None:
    """Insertion-sort ``tosort[pl:pr + 1]`` in place."""
    for pi in range(pl + 1, pr + 1):
        vi = tosort[pi]
        vp = v[vi]
        pj = pi
        while pj > pl and less(vp, v[tosort[pj - 1]]):
            tosort[pj] = tosort[pj - 1]
            pj -= 1
        tosort[pj] = vi


def _heapsort(v: list[float], tosort: list[int], start: int, n: int) -> None:
    """``aheapsort_`` on ``tosort[start:start + n]``, with its one-based heap."""
    base = start - 1
    for top in range(n >> 1, 0, -1):
        _sift(v, tosort, base=base, i=top, n=n, tmp=tosort[base + top])
    while n > 1:
        tmp = tosort[base + n]
        tosort[base + n] = tosort[base + 1]
        n -= 1
        _sift(v, tosort, base=base, i=1, n=n, tmp=tmp)


def _sift(
    v: list[float],
    tosort: list[int],
    *,
    base: int,
    i: int,
    n: int,
    tmp: int,
) -> None:
    """Sift ``tmp`` down from heap slot ``i`` of a heap of ``n``."""
    j = i << 1
    while j <= n:
        if j < n and less(v[tosort[base + j]], v[tosort[base + j + 1]]):
            j += 1
        if not less(v[tmp], v[tosort[base + j]]):
            break
        tosort[base + i] = tosort[base + j]
        i = j
        j += j
    tosort[base + i] = tmp
