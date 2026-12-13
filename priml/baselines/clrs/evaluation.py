"""CLRS scores: each output's accuracy or F1, and their mean.

A port of google-deepmind/clrs ``clrs/_src/evaluation.py`` (``evaluate``) and
``model.py``'s permutation fusing at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs), in NumPy as theirs is, so every
score is the same float.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from priml.baselines.clrs.specs import MASKED, Location, Type


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.baselines.clrs.probing import Array, DataPoint


def evaluate(
    outputs: tuple[DataPoint, ...],
    predictions: Mapping[str, DataPoint],
) -> dict[str, float]:
    """Score hard predictions against the outputs; ``score`` is their mean.

    Args:
      outputs: The true outputs, joined over the evaluation's batches.
      predictions: Each output's hard prediction, as ``postprocess(hard=True)``
        returns it, joined likewise.

    Returns:
      evals: Each output's score, and ``score``.

    Raises:
      KeyError: An output has no prediction.

    """
    evals: dict[str, float] = {}
    fused = _fused_predictions(predictions)
    for truth in _fused_outputs(outputs):
        if truth.name not in fused:
            raise KeyError(f"No prediction for output {truth.name}.")
        evals[truth.name] = float(
            _score(truth.type_, fused[truth.name].data, truth.data),
        )
    evals["score"] = sum(evals.values()) / len(evals)
    return evals


def fuse_perm_and_mask(perm: DataPoint, mask: DataPoint) -> DataPoint:
    """Return a permutation pointer as a pointer, its first node pointing to itself.

    Args:
      perm: A node permutation pointer, ``[..., N, N]``.
      mask: Its first node, ``[..., N]``.

    Returns:
      pointer: ``[..., N]`` pointers.

    Raises:
      ValueError: The two do not belong together.

    """
    if (
        perm.type_ != Type.PERMUTATION_POINTER
        or perm.location != Location.NODE
        or mask.name != f"{perm.name}_mask"
        or mask.type_ != Type.MASK_ONE
    ):
        raise ValueError(f"{mask.name} is not the first-node mask of {perm.name}.")
    data = np.where(
        mask.data > 0.5,
        np.arange(mask.data.shape[-1]),
        np.argmax(perm.data, axis=-1),
    )
    return replace(perm, type_=Type.POINTER, data=data)


def _fused_outputs(targets: tuple[DataPoint, ...]) -> list[DataPoint]:
    """Replace each permutation pointer and its mask by one pointer (``_reduce_permutations_tuple``)."""
    out: list[DataPoint] = []
    i = 0
    while i < len(targets):
        truth = targets[i]
        if truth.type_ != Type.PERMUTATION_POINTER:
            out.append(truth)
            i += 1
            continue
        out.append(fuse_perm_and_mask(truth, targets[i + 1]))
        i += 2
    return out


# Theirs also drops the masks; no fused output reads one, so ours keeps them.
def _fused_predictions(predictions: Mapping[str, DataPoint]) -> dict[str, DataPoint]:
    """Fuse each permutation prediction with its mask (``_reduce_permutations_dict``)."""
    return {
        name: (
            fuse_perm_and_mask(pred, predictions[f"{name}_mask"])
            if pred.type_ == Type.PERMUTATION_POINTER
            else pred
        )
        for name, pred in predictions.items()
    }


def _score(t: Type, pred: Array, truth: Array) -> float | np.floating:
    """One output's score by type (``_EVAL_FN``); no CLRS-30 output is a scalar."""
    if t == Type.MASK:
        return _mask_f1(pred, truth)
    if t in (Type.MASK_ONE, Type.CATEGORICAL):
        mask = np.all(np.not_equal(truth, MASKED), axis=-1)
        hits = np.logical_and(np.equal(np.argmax(pred, -1), np.argmax(truth, -1)), mask)
        return np.count_nonzero(hits) / np.count_nonzero(mask)
    return np.mean(np.equal(pred, truth).astype(np.float64))


def _mask_f1(pred: Array, truth: Array) -> float | np.floating:
    """F1 of thresholded masks, unscored entries ignored (``_mask_fn``)."""
    mask = np.not_equal(truth, MASKED)
    pred_pos, pred_neg = np.greater(pred, 0.5), np.less(pred, 0.5)
    true_pos, true_neg = np.greater(truth, 0.5), np.less(truth, 0.5)
    tp = np.sum(np.logical_and(pred_pos, true_pos).astype(np.float64) * mask)
    fp = np.sum(np.logical_and(pred_pos, true_neg).astype(np.float64) * mask)
    fn = np.sum(np.logical_and(pred_neg, true_pos).astype(np.float64) * mask)
    precision = tp / (tp + fp) if tp + fp > 0 else np.float32(1.0)
    recall = tp / (tp + fn) if tp + fn > 0 else np.float32(1.0)
    if precision + recall > 0.0:
        return 2.0 * precision * recall / (precision + recall)
    return np.float32(0.0)
