from __future__ import annotations

import pytest

from priml.baselines.ruler.metrics import (
    Metric,
    postprocess_pred,
    string_match_all,
    string_match_part,
    task_score,
)


def test_a_prediction_is_stripped_and_its_control_characters_become_newlines() -> None:
    assert postprocess_pred(" \x01a\tb\x1fc\x7f \n") == "\na\nb\nc\x7f".strip()
    assert postprocess_pred("\x00x\x00") == "x"


def test_match_all_averages_the_fraction_of_references_found() -> None:
    preds = ["The KEY is 12 and 34", "nothing", "only 56"]
    refs = [["key", "12", "34"], ["9"], ["56", "78"]]
    # Per sample: 3/3, 0/1, 1/2; mean 1.5 / 3 = 50.0.
    assert string_match_all(preds, refs) == round((3 / 3 + 0 / 1 + 1 / 2) / 3 * 100, 2)


def test_match_part_counts_a_sample_once_any_reference_is_found() -> None:
    preds = ["Paris, France", "Lyon", "Rome"]
    refs = [["paris", "Berlin"], ["Marseille"], ["Milan", "ROME", "Rome"]]
    assert string_match_part(preds, refs) == round(2 / 3 * 100, 2)


def test_scores_round_to_two_decimals() -> None:
    assert string_match_all(["a", "b", "c"], [["a"], ["x"], ["x"]]) == 33.33
    assert string_match_part(["a", "b", "c"], [["a"], ["b"], ["x"]]) == 66.67


def test_a_task_score_cleans_predictions_and_counts_empty_ones() -> None:
    score, nulls = task_score(string_match_all, ["\x02 \t", " Ab "], [["a"], ["ab"]])
    assert (score, nulls) == (50.0, "1/2")


def test_nulls_count_the_empty_predictions() -> None:
    _, nulls = task_score(string_match_part, ["a", " ", "b"], [["a"], ["a"], ["a"]])
    assert nulls == "1/3"


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        (string_match_all, round(1 / 3 * 100, 2)),
        (string_match_part, round(1 / 3 * 100, 2)),
    ],
)
def test_extra_predictions_are_unmatched_but_counted(
    metric: Metric,
    expected: float,
) -> None:
    """Their ``zip`` stops at the shorter list; the mean still divides by predictions."""
    assert metric(["a", "b", "c"], [["a"]]) == expected


def test_a_task_without_samples_scores_zero() -> None:
    assert task_score(string_match_part, [], []) == (0.0, "0/0")


@pytest.mark.parametrize("metric", [string_match_all, string_match_part])
def test_every_metric_needs_a_prediction(metric: object) -> None:
    assert callable(metric)
    with pytest.raises(ZeroDivisionError):
        metric([], [])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
