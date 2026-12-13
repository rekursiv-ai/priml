"""Kadane's maximum subarray, probed.

A port of ``find_maximum_subarray_kadane`` from google-deepmind/clrs
``clrs/_src/algorithms/divide_and_conquer.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). Its recursive
``find_maximum_subarray`` is not one of the thirty and is not ported.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.probing import Probes, array, mask_one
from priml.baselines.clrs.specs import SPECS, Stage


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import Floats


def find_maximum_subarray_kadane(a: Floats) -> Probes:
    """Kadane's variant of maximum subarray (Bentley, 1984).

    Args:
      a: The values.

    Returns:
      probes: The run's probes.

    """
    probes = Probes(SPECS["find_maximum_subarray_kadane"])
    a_pos = np.arange(a.shape[0])
    n = a.shape[0]
    probes.push(Stage.INPUT, {"pos": a_pos / a_pos.shape[0], "key": np.copy(a)})
    probes.push(
        Stage.HINT,
        {
            "pred_h": array(np.copy(a_pos)),
            "best_low": mask_one(0, n),
            "best_high": mask_one(0, n),
            "best_sum": a[0],
            "i": mask_one(0, n),
            "j": mask_one(0, n),
            "sum": a[0],
        },
    )
    best_low = best_high = i = 0
    best_sum = sum_ = a.item(0)
    for j in range(1, n):
        x = a.item(j)
        if sum_ + x >= x:
            sum_ += x
        else:
            i = j
            sum_ = x
        if sum_ > best_sum:
            best_low = i
            best_high = j
            best_sum = sum_
        probes.push(
            Stage.HINT,
            {
                "pred_h": array(np.copy(a_pos)),
                "best_low": mask_one(best_low, n),
                "best_high": mask_one(best_high, n),
                "best_sum": best_sum,
                "i": mask_one(i, n),
                "j": mask_one(j, n),
                "sum": sum_,
            },
        )
    probes.push(
        Stage.OUTPUT,
        {"start": mask_one(best_low, n), "end": mask_one(best_high, n)},
    )
    probes.finalize()
    return probes
