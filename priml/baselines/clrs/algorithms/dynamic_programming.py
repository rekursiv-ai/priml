"""Matrix-chain order, longest common subsequence, and optimal BST, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/dynamic_programming.py``
at commit 67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs): the same steps, the same snapshot
at each, in the same order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.probing import (
    Probes,
    array,
    array_cat,
    strings_id,
    strings_pair,
    strings_pair_cat,
    strings_pos,
    strings_pred,
)
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats, Ints


def matrix_chain_order(p: Floats) -> Probes:
    """Matrix-chain multiplication.

    Args:
      p: The matrices' dimensions.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["matrix_chain_order"])
    a_pos = np.arange(p.shape[0])
    n = p.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "p": np.copy(p)})
    m = np.zeros((n, n))
    s = np.zeros((n, n))
    msk = np.zeros((n, n))
    for i in range(1, n):
        m[i, i] = 0
        msk[i, i] = 1
    while True:
        prev_m = np.copy(m)
        prev_msk = np.copy(msk)
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "m": np.copy(prev_m),
                "s_h": np.copy(s),
                "msk": np.copy(msk),
            },
        )
        for i in range(1, n):
            for j in range(i + 1, n):
                flag = prev_msk.item(i, j)
                for k in range(i, j):
                    if prev_msk[i, k] == 1 and prev_msk[k + 1, j] == 1:
                        msk[i, j] = 1
                        q = (
                            prev_m.item(i, k)
                            + prev_m.item(k + 1, j)
                            + p.item(i - 1) * p.item(k) * p.item(j)
                        )
                        if flag == 0 or q < m[i, j]:
                            m[i, j] = q
                            s[i, j] = k
                            flag = 1
        if np.array_equal(prev_m, m):
            break
    probes.push(Stage.OUTPUT, {"s": np.copy(s)})
    probes.finalize()
    return probes


def lcs_length(x: Ints, y: Ints) -> Probes:
    """Longest common subsequence.

    Args:
      x: The first string's characters.
      y: The second's.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["lcs_length"])
    x_pos = np.arange(x.shape[0])
    y_pos = np.arange(y.shape[0])
    b = np.zeros((x.shape[0], y.shape[0]))
    c = np.zeros((x.shape[0], y.shape[0]))
    probes.push(
        Stage.INPUT,
        {
            "string": strings_id(x_pos, y_pos),
            "pos": strings_pos(x_pos, y_pos),
            "key": array_cat(np.concatenate([np.copy(x), np.copy(y)]), 4),
        },
    )
    for i in range(x.shape[0]):
        if x[i] == y[0]:
            c[i, 0], b[i, 0] = 1, 0
        elif i > 0 and c[i - 1, 0] == 1:
            c[i, 0], b[i, 0] = 1, 1
        else:
            c[i, 0], b[i, 0] = 0, 1
    for j in range(y.shape[0]):
        if x[0] == y[j]:
            c[0, j], b[0, j] = 1, 0
        elif j > 0 and c[0, j - 1] == 1:
            c[0, j], b[0, j] = 1, 2
        else:
            c[0, j], b[0, j] = 0, 1
    while True:
        prev_c = np.copy(c)
        probes.push(
            Stage.HINT,
            {
                "pred_h": strings_pred(x_pos, y_pos),
                "b_h": strings_pair_cat(np.copy(b), 3),
                "c": strings_pair(prev_c),
            },
        )
        for i in range(1, x.shape[0]):
            for j in range(1, y.shape[0]):
                if x[i] == y[j]:
                    c[i, j], b[i, j] = prev_c[i - 1, j - 1] + 1, 0
                elif prev_c[i - 1, j] >= prev_c[i, j - 1]:
                    c[i, j], b[i, j] = prev_c[i - 1, j], 1
                else:
                    c[i, j], b[i, j] = prev_c[i, j - 1], 2
        if np.array_equal(prev_c, c):
            break
    probes.push(Stage.OUTPUT, {"b": strings_pair_cat(np.copy(b), 3)})
    probes.finalize()
    return probes


def optimal_bst(p: Floats, q: Floats) -> Probes:
    """Optimal binary search tree (Aho et al., 1974).

    Args:
      p: Each key's probability.
      q: Each gap's probability.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["optimal_bst"])
    n = q.shape[0]
    a_pos = np.arange(n)
    p_cpy = np.zeros(n)
    p_cpy[:-1] = np.copy(p)
    probes.push(Stage.INPUT, {"pos": a_pos / n, "p": np.copy(p_cpy), "q": np.copy(q)})
    e = np.zeros((n, n))
    w = np.zeros((n, n))
    root = np.zeros((n, n))
    msks = np.zeros((n, n))
    for i in range(n):
        e[i, i] = q[i]
        w[i, i] = q[i]
        msks[i, i] = 1
    _bst_probe(probes, a_pos, (root, e, w, msks))
    for length in range(1, p.shape[0] + 1):
        for i in range(p.shape[0] - length + 1):
            j = i + length
            e[i, j] = 1e9
            w[i, j] = w[i, j - 1] + p[j - 1] + q[j]
            for r in range(i, j):
                t = e.item(i, r) + e.item(r + 1, j) + w.item(i, j)
                if t < e[i, j]:
                    e[i, j] = t
                    root[i, j] = r
            msks[i, j] = 1
        _bst_probe(probes, a_pos, (root, e, w, msks))
    probes.push(Stage.OUTPUT, {"root": np.copy(root)})
    probes.finalize()
    return probes


def _bst_probe(
    probes: Probes,
    a_pos: Ints,
    tables: tuple[Floats, Floats, Floats, Floats],
) -> None:
    """Push one ``optimal_bst`` snapshot of its root, cost, weight, and mask tables."""
    root, e, w, msks = tables
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "root_h": np.copy(root),
            "e": np.copy(e),
            "w": np.copy(w),
            "msk": np.copy(msks),
        },
    )
