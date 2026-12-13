"""Tests for the CLRS scores: accuracy, F1, and permutation fusing."""

from __future__ import annotations

import numpy as np
import pytest

from priml.baselines.clrs.evaluation import evaluate, fuse_perm_and_mask
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.specs import Location, Type


def _point(
    name: str,
    t: Type,
    data: object,
    loc: Location = Location.NODE,
) -> DataPoint:
    return DataPoint(name=name, location=loc, type_=t, data=np.array(data))


def test_pointer_accuracy_and_the_mean_score() -> None:
    truth = _point("pi", Type.POINTER, [[0, 0, 1], [2, 2, 1]])
    pred = _point("pi", Type.POINTER, [[0, 0, 1], [2, 0, 1]])
    flag = _point("f", Type.MASK, [1.0, 0.0], Location.GRAPH)
    scores = evaluate((truth, flag), {"pi": pred, "f": flag})
    assert scores["pi"] == 5 / 6
    assert scores["f"] == 1.0
    assert scores["score"] == (5 / 6 + 1.0) / 2


def test_mask_f1_ignores_masked_entries() -> None:
    truth = _point("m", Type.MASK, [[1.0, 0.0, 1.0, -1.0]])
    # One true positive, one false positive, one false negative: F1 = 1 / 2.
    pred = _point("m", Type.MASK, [[1.0, 1.0, 0.0, 1.0]])
    assert evaluate((truth,), {"m": pred})["m"] == 0.5


@pytest.mark.parametrize(
    ("truth", "pred", "f1"),
    [
        ([[0.0, 0.0]], [[0.0, 0.0]], 1.0),  # Nothing to find, nothing found.
        ([[1.0, 0.0]], [[0.0, 1.0]], 0.0),  # Every guess wrong.
    ],
)
def test_mask_f1_edges(truth: list[object], pred: list[object], f1: float) -> None:
    assert (
        evaluate((_point("m", Type.MASK, truth),), {"m": _point("m", Type.MASK, pred)})[
            "m"
        ]
        == f1
    )


def test_mask_f1_counts_neither_side_of_one_half() -> None:
    # Entries at exactly 0.5 are neither positive nor negative, on either side.
    truth = [1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 1.0, 1.0, -1.0]
    pred = [0.5, 0.5, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    # Two true positives, one false positive, one false negative.
    scores = evaluate(
        (_point("m", Type.MASK, [truth]),),
        {"m": _point("m", Type.MASK, [pred])},
    )
    precision = recall = 2 / 3
    assert scores["m"] == 2 * precision * recall / (precision + recall)


@pytest.mark.parametrize(
    ("truth", "pred"),
    [
        ([[0.0, 0.0]], [[1.0, 0.0]]),  # One false positive, nothing to find.
        ([[1.0, 0.0]], [[0.0, 0.0]]),  # One false negative, nothing guessed.
    ],
)
def test_mask_f1_an_empty_side_scores_one_not_its_miss(
    truth: list[object],
    pred: list[object],
) -> None:
    # The empty side's ratio defaults to 1; the other side's is 0: F1 = 0.
    scores = evaluate(
        (_point("m", Type.MASK, truth),),
        {"m": _point("m", Type.MASK, pred)},
    )
    assert scores["m"] == 0.0


@pytest.mark.parametrize("t", [Type.MASK_ONE, Type.CATEGORICAL])
def test_one_hot_accuracy_skips_masked_rows(t: Type) -> None:
    truth = _point("c", t, [[0, 1, 0], [-1, -1, -1], [1, 0, 0]])
    pred = _point("c", t, [[0, 1, 0], [1, 0, 0], [0, 0, 1]])
    assert evaluate((truth,), {"c": pred})["c"] == 0.5


def test_one_hot_accuracy_reads_the_last_axis_of_a_batch() -> None:
    # [batch 2, nodes 3, classes 4]; one masked node, five scored, three right.
    truth = [
        [[0, 0, 1, 0], [1, 0, 0, 0], [-1, -1, -1, -1]],
        [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
    ]
    pred = [
        [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
        [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]],
    ]
    scores = evaluate(
        (_point("c", Type.CATEGORICAL, truth),),
        {"c": _point("c", Type.CATEGORICAL, pred)},
    )
    assert scores["c"] == 3 / 5


def _perm(data: list[object]) -> DataPoint:
    return _point("pred", Type.PERMUTATION_POINTER, data)


def test_permutations_are_scored_as_pointers() -> None:
    # Order 1 -> 0 -> 2: the permutation points 0 at 1, 2 at 0, and 1 (first) at 2.
    perm = _perm([[[0, 1, 0], [0, 0, 1], [1, 0, 0]]])
    mask = _point("pred_mask", Type.MASK_ONE, [[0, 1, 0]])
    fused = fuse_perm_and_mask(perm, mask)
    assert fused.type_ == Type.POINTER
    assert fused.data.tolist() == [[1, 1, 0]]
    wrong = _perm([[[0, 1, 0], [0, 0, 1], [0, 1, 0]]])
    scores = evaluate((perm, mask), {"pred": wrong, "pred_mask": mask})
    assert set(scores) == {"pred", "score"}
    assert scores["pred"] == 2 / 3


def test_fusing_reads_a_first_node_mask_above_one_half() -> None:
    perm = _perm([[[0, 1, 0], [0, 0, 1], [1, 0, 0]]])
    mask = _point("pred_mask", Type.MASK_ONE, [[0.5, 1.0, 0.0]])
    assert fuse_perm_and_mask(perm, mask).data.tolist() == [[1, 1, 0]]


def test_fusing_keeps_every_leading_axis() -> None:
    rows = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
    perm = _perm([[rows, rows]] * 2)
    mask = _point("pred_mask", Type.MASK_ONE, [[[0, 1, 0], [1, 0, 0]]] * 2)
    assert fuse_perm_and_mask(perm, mask).data.tolist() == [[[1, 1, 0], [0, 2, 0]]] * 2


def test_every_permutation_pair_is_fused_where_it_sits() -> None:
    # A pointer, two permutation pairs, then a mask output named like a pair's.
    first = _perm([[[0, 1, 0], [0, 0, 1], [1, 0, 0]]])
    first_mask = _point("pred_mask", Type.MASK_ONE, [[0, 1, 0]])
    second = _point("order", Type.PERMUTATION_POINTER, first.data)
    second_mask = _point("order_mask", Type.MASK_ONE, [[0, 1, 0]])
    pi = _point("pi", Type.POINTER, [[0, 0, 1]])
    flag = _point("pi_mask", Type.MASK_ONE, [[1, 0, 0]])
    outputs = (pi, first, first_mask, second, second_mask, flag)
    wrong = _point(
        "order",
        Type.PERMUTATION_POINTER,
        [[[0, 1, 0], [1, 0, 0], [0, 0, 1]]],
    )
    predictions = {
        "pred_mask": first_mask,
        "pi": pi,
        "pred": first,
        "order": wrong,
        "order_mask": second_mask,
        "pi_mask": _point("pi_mask", Type.MASK_ONE, [[0, 0, 1]]),
    }
    scores = evaluate(outputs, predictions)
    assert scores == {
        "pi": 1.0,
        "pred": 1.0,
        "order": 2 / 3,
        "pi_mask": 0.0,
        "score": (1.0 + 1.0 + 2 / 3 + 0.0) / 4,
    }


@pytest.mark.parametrize(
    ("perm", "mask"),
    [
        (
            _point("pred", Type.POINTER, [[0]]),
            _point("pred_mask", Type.MASK_ONE, [[1]]),
        ),
        (_perm([[[1]]]), _point("other_mask", Type.MASK_ONE, [[1]])),
        (_perm([[[1]]]), _point("pred_mask", Type.MASK, [[1]])),
        (
            _point("pred", Type.PERMUTATION_POINTER, [[[1]]], Location.EDGE),
            _point("pred_mask", Type.MASK_ONE, [[1]]),
        ),
    ],
)
def test_fusing_refuses_a_mismatched_pair(perm: DataPoint, mask: DataPoint) -> None:
    with pytest.raises(ValueError, match="is not the first-node mask"):
        fuse_perm_and_mask(perm, mask)


def test_an_output_without_a_prediction_is_an_error() -> None:
    truth = _point("pi", Type.POINTER, [[0]])
    with pytest.raises(KeyError, match="No prediction for output pi"):
        evaluate((truth,), {})


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
