"""LongMemEval's deterministic metrics: retrieval recall and NDCG, QA accuracy.

Ports of xiaowu0162/LongMemEval at 9e0b455f4ef0e2ab8f2e582289761153549043fc
(MIT): ``src/retrieval/eval_utils.py`` (every function), the averaging in
``src/retrieval/run_retrieval.py:385-407``, ``src/evaluation/
print_retrieval_metrics.py``, ``src/evaluation/print_qa_metrics.py``, and the
label rule of ``src/evaluation/evaluate_qa.py:113``.

Arithmetic stays in NumPy float64 as the reference's does, so each value is
the reference's to the bit. The one deviation is ``np.log2``: NumPy may serve
it from an AVX-512 kernel whose last bit differs by host, so the NDCG
discounts are ``math.log2`` (the C library's), which is what NumPy 1.26.3
calls on its portable path, the path the reference is pinned to (see
``introsort``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple, cast

import math

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

    from priml.baselines.longmemeval.data import Instance


KS: Final = (1, 3, 5, 10, 30, 50)
"""The cutoffs ``run_retrieval.py:316`` scores."""

QUESTION_TYPES: Final = (
    "single-session-user",
    "single-session-preference",
    "single-session-assistant",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)
"""The six types, in ``print_qa_metrics.py``'s order."""

SESSION_REPORTED: Final = ("recall_all@5", "ndcg_any@5", "recall_all@10", "ndcg_any@10")
"""What ``print_retrieval_metrics.py`` prints at session level."""

TURN_REPORTED: Final = (*SESSION_REPORTED, "recall_all@50", "ndcg_any@50")
"""What ``print_retrieval_metrics.py`` prints at turn level."""


class RetrievalScores(NamedTuple):
    """One question's retrieval quality at one cutoff."""

    recall_any: float
    """1.0 when any evidence item is retrieved, else 0.0."""

    recall_all: float
    """1.0 when every evidence item is retrieved, else 0.0 (1.0 for none)."""

    ndcg_any: float
    """NDCG with every evidence item relevant."""


class QaMetrics(NamedTuple):
    """``print_qa_metrics.py``'s report."""

    by_type: dict[str, float]
    """Accuracy per question type, NaN for a type with no question."""

    task_averaged: float
    """Mean of the per-type accuracies."""

    overall: float
    """Accuracy over every question."""

    abstention: float
    """Accuracy over the ``_abs`` questions."""


def dcg(relevances: Sequence[int], k: int) -> float:
    """Discounted cumulative gain of the first ``k`` relevances.

    Args:
      relevances: Gains in rank order.
      k: The cutoff.

    Returns:
      gain: The first gain plus each later gain over ``log2`` of its rank + 1.

    """
    gains = np.asarray(relevances, dtype=np.float64)[:k]
    if not gains.size:
        return 0.0
    discounts = np.array([math.log2(rank) for rank in range(2, gains.size + 1)])
    return cast(float, gains[0] + np.sum(gains[1:] / discounts))


def ndcg(
    rankings: Sequence[int],
    correct_docs: Collection[str],
    corpus_ids: Sequence[str],
    k: int,
) -> float:
    """Return the normalized DCG at ``k``, each item in ``correct_docs`` scoring 1.

    Args:
      rankings: Corpus indices, best first.
      correct_docs: Ids of the relevant items.
      corpus_ids: Each corpus item's id.
      k: The cutoff.

    Returns:
      score: DCG over the ideal DCG; 0.0 when nothing is relevant.

    """
    relevances = [1 if doc_id in correct_docs else 0 for doc_id in corpus_ids]
    ideal = dcg(sorted(relevances, reverse=True), k)
    actual = dcg([relevances[index] for index in rankings[:k]], k)
    if ideal == 0:
        return 0.0
    return actual / ideal


def evaluate_retrieval(
    rankings: Sequence[int],
    correct_docs: Collection[str],
    corpus_ids: Sequence[str],
    k: int,
) -> RetrievalScores:
    """Score the top ``k`` of a ranking.

    Args:
      rankings: Corpus indices, best first.
      correct_docs: Ids of the evidence items.
      corpus_ids: Each corpus item's id.
      k: The cutoff.

    Returns:
      scores: Recall of any and of all evidence, and NDCG.

    """
    recalled = {corpus_ids[index] for index in rankings[:k]}
    return RetrievalScores(
        recall_any=float(any(doc in recalled for doc in correct_docs)),
        recall_all=float(all(doc in recalled for doc in correct_docs)),
        ndcg_any=ndcg(rankings, correct_docs, corpus_ids, k),
    )


def evaluate_retrieval_turn2session(
    rankings: Sequence[int],
    correct_docs: Collection[str],
    corpus_ids: Sequence[str],
    k: int,
) -> RetrievalScores:
    """Score a turn ranking at session level: the top ``k`` distinct sessions.

    Args:
      rankings: Turn indices, best first.
      correct_docs: Ids of the evidence turns.
      corpus_ids: Each turn's id, ``<session id>_<turn number>``.
      k: Distinct sessions wanted.

    Returns:
      scores: :func:`evaluate_retrieval` over session ids, with the cutoff
        widened until the top holds ``k`` distinct sessions or every turn.

    """
    sessions = [_session_id(doc_id) for doc_id in corpus_ids]
    effective_k = k
    unique = {sessions[index] for index in rankings[:effective_k]}
    while effective_k <= len(sessions) and len(unique) < k:
        effective_k += 1
        unique = {sessions[index] for index in rankings[:effective_k]}
    correct = list({_session_id(doc_id) for doc_id in correct_docs})
    return evaluate_retrieval(rankings, correct, sessions, effective_k)


def averaged(
    results: Iterable[tuple[Instance, Mapping[str, Mapping[str, float]]]],
) -> dict[str, dict[str, float]]:
    """Average per-question metrics as ``run_retrieval.py`` reports them.

    Abstention questions are skipped, and so are questions in which no user
    turn holds evidence.

    Args:
      results: Each question and its metrics, ``{"session": {...}, "turn":
        {...}}``, every question with the same keys.

    Returns:
      means: The first question's structure holding means over the kept
        questions; NaN where none is kept.

    """
    pairs = list(results)
    kept = [
        metrics
        for instance, metrics in pairs
        if "_abs" not in instance["question_id"]
        and any(
            turn.get("has_answer", False)
            for session in instance["haystack_sessions"]
            for turn in session
            if turn["role"] == "user"
        )
    ]
    return {
        level: {
            name: float(np.mean([metrics[level][name] for metrics in kept]))
            for name in names
        }
        for level, names in (pairs[0][1].items() if pairs else ())
    }


def every_question(
    results: Iterable[Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, float]]:
    """Average per-question metrics over every question, as the paper's Table 9 does.

    Neither of the authors' report scripts prints this mean: both drop
    abstention questions, which Table 9's numbers include.

    Args:
      results: Each question's metrics, every question with the same keys.

    Returns:
      means: The first question's structure holding means over all questions.

    """
    kept = list(results)
    return {
        level: {
            name: float(np.mean([metrics[level][name] for metrics in kept]))
            for name in names
        }
        for level, names in (kept[0].items() if kept else ())
    }


def printed(
    results: Iterable[tuple[str, Mapping[str, Mapping[str, float]]]],
) -> dict[str, dict[str, float]]:
    """Average per-question metrics as ``print_retrieval_metrics.py`` prints them.

    Only abstention questions are skipped; the printed names are
    :data:`SESSION_REPORTED` and :data:`TURN_REPORTED`, rounded there to four
    places and here left whole.

    Args:
      results: Each question's id and metrics.

    Returns:
      means: Per level, the printed names present in every kept question.

    """
    kept = [metrics for question_id, metrics in results if "_abs" not in question_id]
    return {
        level: {
            name: float(np.mean([metrics[level][name] for metrics in kept]))
            for name in names
        }
        for level, names in (("session", SESSION_REPORTED), ("turn", TURN_REPORTED))
        if all(name in metrics[level] for metrics in kept for name in names)
    }


def judge_label(response: str) -> bool:
    """Whether a judge's response accepts the answer: ``yes`` anywhere, any case."""
    return "yes" in response.strip().lower()


def qa_metrics(
    labels: Iterable[tuple[str, bool]],
    instances: Iterable[Instance],
) -> QaMetrics:
    """Aggregate judge labels as ``print_qa_metrics.py`` does.

    Args:
      labels: Each judged question's id and label, in log order.
      instances: The reference file, for each question's type.

    Returns:
      metrics: Per-type, task-averaged, overall, and abstention accuracy.

    """
    types = {
        instance["question_id"]: instance["question_type"] for instance in instances
    }
    by_type: dict[str, list[int]] = {name: [] for name in QUESTION_TYPES}
    abstention: list[int] = []
    for question_id, label in labels:
        by_type[types[question_id]].append(1 if label else 0)
        if "_abs" in question_id:
            abstention.append(1 if label else 0)
    means = {name: float(np.mean(values)) for name, values in by_type.items()}
    return QaMetrics(
        by_type=means,
        task_averaged=float(np.mean(list(means.values()))),
        overall=float(np.mean([v for values in by_type.values() for v in values])),
        abstention=float(np.mean(abstention)),
    )


def _session_id(doc_id: str) -> str:
    """Return a turn id's session id: everything before the last underscore."""
    return "_".join(doc_id.split("_")[:-1])
