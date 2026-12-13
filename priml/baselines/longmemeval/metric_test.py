"""The metrics against the reference's ``eval_utils`` and report scripts.

The ``float.hex`` literals were printed by the reference's own ``dcg``,
``evaluate_retrieval``, and ``evaluate_retrieval_turn2session`` under NumPy
1.26.3 in the reference environment; the averages are small enough to read.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import math

import numpy as np
import pytest

from priml.baselines.longmemeval import metric
from priml.baselines.longmemeval.testing import tiny_instances


if TYPE_CHECKING:
    from priml.baselines.longmemeval.metric import RetrievalScores


IDS: Final = ["s1", "answer_s2", "s3", "answer_s4", "s5"]
CORRECT: Final = ["answer_s2", "answer_s4"]
TURN_IDS: Final = ["s1_1", "s1_3", "answer_s2_1", "noans_s2_3", "s3_1", "answer_s4_2"]
EMPTY_MEAN: Final = [
    "Mean of empty slice",
    "invalid value encountered in scalar divide",
]
"""NumPy's warnings for the mean of nothing, which is NaN, as the reference's."""


def _hex(scores: RetrievalScores) -> list[str]:
    return [float(value).hex() for value in scores]


@pytest.mark.parametrize(
    ("relevances", "k", "expected"),
    [
        ([1, 0, 1, 1], 3, "0x1.a1849cc1a9a9fp+0"),
        ([0, 1], 5, "0x1.0000000000000p+0"),
        ([], 2, "0x0.0p+0"),
        ([1], 1, "0x1.0000000000000p+0"),
    ],
)
def test_dcg(relevances: list[int], k: int, expected: str) -> None:
    gain = metric.dcg(relevances, k)
    assert float(gain).hex() == expected
    assert type(gain) is (np.float64 if relevances else float)


def test_ndcg_cuts_the_ideal_ranking_at_k() -> None:
    # Two relevant items, one retrieved first: perfect at k=1, half-discounted at 2.
    assert metric.ndcg([1, 0, 2, 3], CORRECT, IDS, 1) == 1.0
    assert metric.ndcg([1, 0, 2, 3], CORRECT, IDS, 2) == 1 / 2


def test_session_id_drops_the_turn_number() -> None:
    assert metric._session_id("answer_s2_13") == "answer_s2"


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, ["0x0.0p+0", "0x0.0p+0", "0x0.0p+0"]),
        (2, ["0x1.0000000000000p+0", "0x0.0p+0", "0x1.0000000000000p-1"]),
        (3, ["0x1.0000000000000p+0", "0x0.0p+0", "0x1.0000000000000p-1"]),
        (5, ["0x1.0000000000000p+0", "0x1.0000000000000p+0", "0x1.6e40d1a4143ddp-1"]),
        (10, ["0x1.0000000000000p+0", "0x1.0000000000000p+0", "0x1.6e40d1a4143ddp-1"]),
    ],
)
def test_evaluate_retrieval(k: int, expected: list[str]) -> None:
    assert _hex(metric.evaluate_retrieval([2, 1, 0, 4, 3], CORRECT, IDS, k)) == expected


def test_nothing_relevant_recalls_all_and_scores_zero() -> None:
    scores = metric.evaluate_retrieval([0, 1], [], ["a", "b"], 1)
    assert _hex(scores) == ["0x0.0p+0", "0x1.0000000000000p+0", "0x0.0p+0"]
    assert metric.ndcg([0, 1], [], ["a", "b"], 1) == 0.0


@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (1, ["0x0.0p+0"] * 3),
        (2, ["0x0.0p+0"] * 3),
        (3, ["0x0.0p+0"] * 3),
        (4, ["0x1.0000000000000p+0", "0x0.0p+0", "0x1.b903469050f73p-3"]),
        (10, ["0x1.0000000000000p+0", "0x1.0000000000000p+0", "0x1.a293357f08d0ap-2"]),
    ],
)
def test_turn_rankings_score_at_session_level(k: int, expected: list[str]) -> None:
    correct = ["answer_s2_1", "answer_s4_2"]
    scores = metric.evaluate_retrieval_turn2session(
        [0, 1, 4, 3, 2, 5],
        correct,
        TURN_IDS,
        k,
    )
    assert _hex(scores) == expected


def _metrics(session: float, turn: float) -> dict[str, dict[str, float]]:
    return {"session": {"recall_all@5": session}, "turn": {"recall_all@5": turn}}


def test_averaged_skips_abstention_and_questions_without_user_evidence() -> None:
    q1, _, q3 = tiny_instances()
    q1_abs = tiny_instances()[0]
    q1_abs["question_id"] = "q1_abs"
    q4 = tiny_instances()[0]
    q4["question_id"] = "q4"
    for session in q4["haystack_sessions"]:
        for turn in session:
            if "has_answer" in turn:
                turn["has_answer"] = False
    results = [
        (q1, _metrics(1.0, 0.5)),
        (q1_abs, _metrics(9.0, 9.0)),
        (q3, _metrics(0.0, 0.25)),
        (q4, _metrics(7.0, 7.0)),
    ]
    assert metric.averaged(results) == {
        "session": {"recall_all@5": 0.5},
        "turn": {"recall_all@5": 0.375},
    }


def test_averaged_keeps_the_first_questions_keys_even_when_none_is_kept() -> None:
    _, q2_abs, _ = tiny_instances()
    empty: dict[str, float] = {}
    with pytest.warns(RuntimeWarning) as caught:
        means = metric.averaged(
            [(q2_abs, {"session": {"ndcg_any@1": 1.0}, "turn": empty})],
        )
    assert [str(w.message) for w in caught] == EMPTY_MEAN
    assert list(means) == ["session", "turn"]
    assert math.isnan(means["session"]["ndcg_any@1"])
    assert means["turn"] == {}
    assert metric.averaged([]) == {}


def test_every_question_keeps_abstention_and_no_evidence_questions() -> None:
    results = [_metrics(1.0, 0.5), _metrics(9.0, 9.0), _metrics(0.0, 0.25)]
    assert metric.every_question(results) == {
        "session": {"recall_all@5": 10 / 3},
        "turn": {"recall_all@5": 9.75 / 3},
    }
    assert metric.every_question([]) == {}


def test_printed_skips_only_abstention_and_needs_every_name() -> None:
    session: dict[str, float] = dict.fromkeys(metric.SESSION_REPORTED, 1.0)
    turn: dict[str, float] = dict.fromkeys(metric.TURN_REPORTED, 0.5)
    empty: dict[str, float] = {}
    results: list[tuple[str, dict[str, dict[str, float]]]] = [
        ("q1", {"session": session, "turn": empty}),
        (
            "q2_abs",
            {"session": dict.fromkeys(metric.SESSION_REPORTED, 9.0), "turn": empty},
        ),
        ("q3", {"session": dict.fromkeys(metric.SESSION_REPORTED, 0.0), "turn": turn}),
    ]
    assert metric.printed(results) == {
        "session": dict.fromkeys(metric.SESSION_REPORTED, 0.5),
    }
    both: list[tuple[str, dict[str, dict[str, float]]]] = [
        ("q1", {"session": session, "turn": turn}),
    ]
    assert metric.printed(both) == {"session": session, "turn": turn}


@pytest.mark.parametrize(
    ("response", "label"),
    [
        ("Yes.", True),
        (" YES, mostly", True),
        ("no", False),
        ("Eyes", True),
        ("", False),
    ],
)
def test_judge_label_is_yes_anywhere(response: str, label: bool) -> None:
    assert metric.judge_label(response) is label


def test_qa_metrics_per_type_task_average_overall_and_abstention() -> None:
    labels = [("q1", True), ("q2_abs", False), ("q3", True)]
    with pytest.warns(RuntimeWarning) as caught:
        metrics = metric.qa_metrics(labels, tiny_instances())
    assert [str(w.message) for w in caught] == EMPTY_MEAN * 3
    assert list(metrics.by_type) == list(metric.QUESTION_TYPES)
    assert metrics.by_type["single-session-user"] == 1.0
    assert metrics.by_type["multi-session"] == 0.0
    assert metrics.by_type["temporal-reasoning"] == 1.0
    assert math.isnan(metrics.by_type["knowledge-update"])
    assert math.isnan(metrics.task_averaged)
    assert metrics.overall == 2 / 3
    assert metrics.abstention == 0.0


def test_qa_metrics_over_every_type() -> None:
    instances = tiny_instances()
    labels: list[tuple[str, bool]] = []
    for index, name in enumerate(metric.QUESTION_TYPES):
        instance = tiny_instances()[0]
        instance["question_id"] = f"t{index}" + ("_abs" if index == 0 else "")
        instance["question_type"] = name
        instances.append(instance)
        labels.append((instance["question_id"], index % 2 == 0))
    metrics = metric.qa_metrics(labels, instances)
    assert metrics.task_averaged == 0.5
    assert metrics.overall == 0.5
    assert metrics.abstention == 1.0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
