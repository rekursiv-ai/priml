"""Activity selection and task scheduling, probed.

A port of google-deepmind/clrs ``clrs/_src/algorithms/greedy.py`` at commit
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


def activity_selector(s: Floats, f: Floats) -> Probes:
    """Activity selection (Gavril, 1972).

    Args:
      s: Each activity's start.
      f: Each activity's finish.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["activity_selector"])
    a_pos = np.arange(s.shape[0])
    n = a_pos.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "s": np.copy(s), "f": np.copy(f)})
    selected = np.zeros(s.shape[0])
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "selected_h": np.copy(selected),
            "m": mask_one(0, n),
            "k": mask_one(0, n),
        },
    )
    ind = np.argsort(f)
    selected[ind[0]] = 1
    k = ind.item(0)
    _activity_probe(probes, a_pos, selected, (ind.item(0), k))
    for m in range(1, s.shape[0]):
        if s[ind[m]] >= f[k]:
            selected[ind[m]] = 1
            k = ind.item(m)
        _activity_probe(probes, a_pos, selected, (ind.item(m), k))
    probes.push(Stage.OUTPUT, {"selected": np.copy(selected)})
    probes.finalize()
    return probes


def task_scheduling(d: Ints, w: Floats) -> Probes:
    """Task scheduling (Lawler, 1985).

    Args:
      d: Each task's deadline.
      w: Each task's value.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["task_scheduling"])
    a_pos = np.arange(d.shape[0])
    n = a_pos.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / n, "d": np.copy(d), "w": np.copy(w)})
    selected = np.zeros(d.shape[0])
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "selected_h": np.copy(selected),
            "i": mask_one(0, n),
            "t": 0,
        },
    )
    ind = np.argsort(-w)
    selected[ind[0]] = 1
    t = 1
    _task_probe(probes, a_pos, selected, ind.item(0), t)
    for i in range(1, d.shape[0]):
        if t < d[ind[i]]:
            selected[ind[i]] = 1
            t += 1
        _task_probe(probes, a_pos, selected, ind.item(i), t)
    probes.push(Stage.OUTPUT, {"selected": np.copy(selected)})
    probes.finalize()
    return probes


def _task_probe(probes: Probes, a_pos: Ints, selected: Floats, i: int, t: int) -> None:
    """Push one ``task_scheduling`` snapshot: the selection, ``i``, and ``t``."""
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "selected_h": np.copy(selected),
            "i": mask_one(i, a_pos.shape[0]),
            "t": t,
        },
    )


def _activity_probe(
    probes: Probes,
    a_pos: Ints,
    selected: Floats,
    mk: tuple[int, int],
) -> None:
    """Push one ``activity_selector`` snapshot: the selection, ``m``, and ``k``."""
    n = a_pos.shape[0]
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "selected_h": np.copy(selected),
            "m": mask_one(mk[0], n),
            "k": mask_one(mk[1], n),
        },
    )
