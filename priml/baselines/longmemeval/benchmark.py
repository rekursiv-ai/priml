"""One LongMemEval evaluation job for the priml launcher: retrieve, score, read, judge.

For each question in file order: index its history (``values``), rank the
items (``retriever``), and score the ranking at every cutoff, as
``run_retrieval.py`` does; then, when a reader is configured, prompt it and,
when a judge is configured, judge its answer, as ``run_generation.py`` and
``evaluate_qa.py`` do (xiaowu0162/LongMemEval at
9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT). Writes ``retrieval.jsonl``
(one record per question), ``qa.jsonl`` when reading, and ``metrics.json``.
"""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Self, TypedDict, override

import logging

from configgle import Fig, Makeable
from treekle import json_dumps

from priml.baselines.longmemeval.data import LongMemEval
from priml.baselines.longmemeval.judge import Judge, judge_prompt, judge_request
from priml.baselines.longmemeval.metric import (
    KS,
    averaged,
    every_question,
    judge_label,
    printed,
    qa_metrics,
)
from priml.baselines.longmemeval.reader import ReaderPrompt
from priml.baselines.longmemeval.retrieval import Bm25, Retriever
from priml.baselines.longmemeval.values import Sessions, Values, corpus
from priml.paths import resolve_working_dir, validated_output_path


if TYPE_CHECKING:
    from collections.abc import Sequence
    from io import TextIOWrapper

    from priml.baselines.longmemeval.data import Instance


class Retrieved(TypedDict):
    """One question's ranking and its metrics, a line of ``retrieval.jsonl``."""

    question_id: str
    """The question."""

    ranked_ids: list[str]
    """Every item's id, best first."""

    metrics: dict[str, dict[str, float]]
    """Per level (``session``, ``turn``), ``recall_any@k``, ``recall_all@k``,
    ``ndcg_any@k`` for each cutoff ``k``."""


class Judged(TypedDict):
    """One question's answer and label, a line of ``qa.jsonl``."""

    question_id: str
    """The question."""

    hypothesis: str
    """The reader's answer."""

    label: bool | None
    """The judge's verdict; None when no judge is configured."""


def retrieve(
    instance: Instance,
    *,
    values: Values,
    retriever: Retriever,
    ks: Sequence[int],
) -> Retrieved:
    """Index, rank, and score one question.

    Args:
      instance: The question and its history.
      values: How sessions become items.
      retriever: How items are ranked.
      ks: The cutoffs.

    Returns:
      record: The ranking and its metrics.

    """
    items = corpus(instance, values)
    rankings = retriever.rank(instance["question"], items)
    metrics: dict[str, dict[str, float]] = {"session": {}, "turn": {}}
    for k in ks:
        for level, scores in values.scores(rankings, items, k).items():
            metrics[level] |= {
                f"recall_any@{k}": float(scores.recall_any),
                f"recall_all@{k}": float(scores.recall_all),
                f"ndcg_any@{k}": float(scores.ndcg_any),
            }
    return {
        "question_id": instance["question_id"],
        "ranked_ids": [items.ids[index] for index in rankings],
        "metrics": metrics,
    }


class Benchmark:
    """Evaluate one memory system on one LongMemEval file."""

    class Config(Fig["Benchmark"]):
        """The data, the memory system, and where results go."""

        dataset: LongMemEval.Config = field(default_factory=LongMemEval.Config)
        """The released file."""

        values: Makeable[Values] = field(default_factory=Sessions.Config)
        """How a session becomes indexed items."""

        retriever: Makeable[Retriever] = field(default_factory=Bm25.Config)
        """How items are ranked for the question."""

        ks: list[int] = field(default_factory=lambda: list(KS))
        """Retrieval cutoffs scored."""

        reader: ReaderPrompt.Config | None = None
        """The reading stage; None stops after retrieval."""

        judge: Makeable[Judge] | None = None
        """The QA judge; None leaves answers unjudged."""

        base_dir: Path | str | None = "/opt/scratch"
        """Root the working directory is resolved beneath."""

        working_dir: Path | str = (
            "/artifacts/priml_baselines/{study_name}/{experiment_name}"
        )
        """Fresh directory for the results."""

        study_name: str = "longmemeval"
        """Study identity."""

        experiment_name: str = ""
        """Experiment identity, filled from the launched factory when unset."""

        doc: str = ""
        """Experiment hypothesis stamped by the priml launcher."""

        @override
        def finalize(self) -> Self:
            directory = self.working_dir
            if isinstance(directory, str):
                directory = directory.format(
                    study_name=self.study_name,
                    experiment_name=self.experiment_name,
                )
            self.working_dir = resolve_working_dir(self.base_dir, directory)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, *args: str) -> None:
        """Evaluate every question and write the results.

        Args:
          *args: Rejected; the config owns the run.

        Raises:
          ValueError: Arguments were given.

        """
        if args:
            raise ValueError("This benchmark accepts configuration fields only.")
        config = self.config
        directory = validated_output_path(config.working_dir)
        directory.mkdir(parents=True, exist_ok=False)
        data = config.dataset.make()
        values = config.values.make()
        retriever = config.retriever.make()
        reader = None if config.reader is None else config.reader.make()
        judge = None if config.judge is None else config.judge.make()
        results: list[tuple[Instance, Retrieved]] = []
        labels: list[tuple[str, bool]] = []
        with (
            (directory / "retrieval.jsonl").open("w") as retrieval_out,
            (directory / "qa.jsonl").open("w") as qa_out,
        ):
            for instance in data.instances:
                logging.getLogger(__name__).info("%s", instance["question_id"])
                record = retrieve(
                    instance,
                    values=values,
                    retriever=retriever,
                    ks=config.ks,
                )
                _write(retrieval_out, record)
                results.append((instance, record))
                if reader is not None:
                    judged = _read(instance, record, reader=reader, judge=judge)
                    _write(qa_out, judged)
                    if judged["label"] is not None:
                        labels.append((judged["question_id"], judged["label"]))
        summary = {
            "every_question": every_question(r["metrics"] for _, r in results),
            "run_retrieval": averaged((i, r["metrics"]) for i, r in results),
            "print_retrieval_metrics": printed(
                (r["question_id"], r["metrics"]) for _, r in results
            ),
            "qa": qa_metrics(labels, data.instances)._asdict() if labels else None,
        }
        (directory / "metrics.json").write_text(json_dumps(summary, indent=2))
        logging.getLogger(__name__).info("metrics: %s", summary)


def _read(
    instance: Instance,
    record: Retrieved,
    *,
    reader: ReaderPrompt,
    judge: Judge | None,
) -> Judged:
    """Prompt the reader with the history the ranking selects, then judge it."""
    hypothesis = reader.answer(reader.prompt(instance, record["ranked_ids"]))
    label = None
    if judge is not None:
        prompt = judge_prompt(
            instance["question_type"],
            instance["question"],
            instance["answer"],
            hypothesis,
            abstention="_abs" in instance["question_id"],
        )
        label = judge_label(judge(judge_request(prompt)))
    return {
        "question_id": instance["question_id"],
        "hypothesis": hypothesis,
        "label": label,
    }


def _write(out: TextIOWrapper, record: Retrieved | Judged) -> None:
    """Append one JSON line."""
    out.write(json_dumps(record) + "\n")
