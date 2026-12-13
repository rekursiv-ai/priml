"""BABILong scoring: an answer matches when its only task label is the target.

A port of ``babilong/metrics.py`` (``TASK_LABELS``, ``preprocess_output``,
``compare_answers``) and of the accuracy table of ``babilong/collect_results.py``
(``get_model_results``, ``get_results_table``, ``get_col_mean``), booydar/babilong
at commit 7a6efee29f5cac03c3c410e6799c80fd2ffe3610 (Apache-2.0,
https://github.com/booydar/babilong). ``scripts/babilong_parity.py`` scores
every published prediction file both ways and requires every row, every
file's accuracy, and every model's table to be identical.

An output is cut at its first ``.`` (and at ``<context>`` or ``<example>``,
where a model starts writing examples) and lowercased. The task's labels it
mentions, less those the question mentions, must be exactly the target; a
comma-separated target of more than three characters (qa8's lists) must be
exactly its parts. A file's accuracy is the percentage of matching rows; a
model's table keeps, per task, the prompt configuration with the highest
mean accuracy over lengths, and averages the first five tasks per length.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypedDict, cast


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")  # ~90 ms; only results_table sums with it.


TASK_LABELS: Final[dict[str, list[str]]] = {
    "qa1": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa2": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa3": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa4": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa5": ["Bill", "Fred", "Jeff", "Mary", "apple", "football", "milk"],
    "qa6": ["no", "yes"],
    "qa7": ["none", "one", "three", "two"],
    "qa8": ["apple", "football", "milk", "nothing"],
    "qa9": ["no", "yes"],
    "qa10": ["maybe", "no", "yes"],
    "qa11": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa12": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa13": ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"],
    "qa14": ["bedroom", "cinema", "kitchen", "office", "park", "school"],
    "qa15": ["cat", "mouse", "sheep", "wolf"],
    "qa16": ["gray", "green", "white", "yellow"],
    "qa17": ["no", "yes"],
    "qa18": ["no", "yes"],
    "qa19": [
        "e,e",
        "e,n",
        "e,s",
        "n,e",
        "n,n",
        "n,w",
        "s,e",
        "s,s",
        "s,w",
        "w,n",
        "w,s",
        "w,w",
    ],
    "qa20": ["bedroom", "bored", "garden", "hungry", "kitchen", "thirsty", "tired"],
}
"""Each task's possible answers (``TASK_LABELS``)."""

TABLE_TASKS: Final = [f"qa{n}" for n in range(1, 11)]
"""Tasks a model's table reads, in row order (``collect_results.TASKS``)."""

TABLE_LENGTHS: Final = [
    "0k",
    "1k",
    "2k",
    "4k",
    "8k",
    "16k",
    "32k",
    "64k",
    "128k",
    "256k",
    "512k",
    "1M",
    "2M",
    "10M",
]
"""Lengths a model's table reads, in column order (``collect_results.LENGTHS``)."""

AVERAGED_TASKS: Final = 5
"""The table's average row is over its first five tasks, qa1-qa5."""

MISSING: Final = -1.0
"""Accuracy of a task and length with no prediction file, and of an average
over a column holding one."""


def preprocess_output(output: str) -> str:
    """Lowercase ``output`` and keep its first sentence, before any example it starts.

    Args:
      output: A model's answer.

    Returns:
      kept: The text compared against the labels.

    """
    output = output.lower()
    output = output.split(".")[0]
    output = output.split("<context>")[0]
    # Theirs then also cuts at "Question", which a lowercased output never holds.
    return output.split("<example>")[0]


def compare_answers(
    target: str,
    output: str,
    question: str,
    task_labels: Sequence[str],
) -> bool:
    """Return whether ``output`` names exactly ``target`` among the task's labels.

    Args:
      target: The expected answer.
      output: The model's answer.
      question: The question asked; labels it mentions are ignored in ``output``.
      task_labels: The task's possible answers.

    Returns:
      correct: Whether the labels ``output`` mentions are exactly the target's.

    """
    output = preprocess_output(output)
    target = target.lower()
    labels = {label.lower() for label in task_labels}
    in_question = {label for label in labels if label in question.lower()}
    in_output = {label for label in labels if label in output} - in_question
    if "," in target and len(target) > 3:
        parts = target.split(",")
        return all(t in in_output for t in parts) and len(in_output) == len(parts)
    return target in in_output and len(in_output) == 1


def accuracy(correct: Sequence[bool]) -> float:
    """Return the percentage of ``True``; 0 for no rows."""
    return 100 * sum(correct) / len(correct) if correct else 0


class TableRow(TypedDict):
    """One task's row of a model's table: its best configuration's accuracies."""

    accuracies: list[float]
    """Per length, in table order; :data:`MISSING` where no file was scored."""

    mean: float
    """The mean over lengths, missing ones counted as -1 (``len_avg``)."""

    configuration: str
    """The prompt configuration chosen (``best_cfg``)."""


class Table(TypedDict):
    """A model's table: the best configuration per task, and the average row."""

    rows: dict[str, TableRow]
    """Per task, in table order."""

    average: list[float]
    """Per length, the mean over the first five tasks, or :data:`MISSING`."""


def results_table(
    results: Mapping[str, Sequence[Sequence[float]]],
    tasks: Sequence[str],
    lengths: Sequence[str],
) -> Table:
    """Build a model's table as ``get_results_table`` does.

    Args:
      results: Per prompt configuration, in the order theirs iterates them,
        the accuracy of each task (row) at each length (column).
      tasks: The rows' tasks.
      lengths: The columns' lengths.

    Returns:
      table: Each task's best configuration and the average row.

    """
    rows: dict[str, TableRow] = {}
    for configuration, accuracies in results.items():
        values = cast(
            "np.ndarray[tuple[int, int], np.dtype[np.float64]]",
            np.asarray(accuracies),
        )
        means = cast(list[float], (values.sum(axis=1) / values.shape[1]).tolist())
        for i, task in enumerate(tasks):
            if task not in rows or means[i] > rows[task]["mean"]:
                rows[task] = {
                    "accuracies": list(accuracies[i]),
                    "mean": means[i],
                    "configuration": configuration,
                }
    ordered = [rows[task]["accuracies"] for task in tasks[:AVERAGED_TASKS]]
    return {
        "rows": rows,
        "average": [
            _column_mean([row[j] for row in ordered]) for j in range(len(lengths))
        ],
    }


def _column_mean(column: list[float]) -> float:
    """Average a column, or :data:`MISSING` if it holds one or has under five rows."""
    if MISSING in column or len(column) < AVERAGED_TASKS:
        return MISSING
    # NumPy's sum, as pandas' ``mean`` takes it: Python 3.12+'s ``sum`` compensates
    # its rounding, so it lands one ULP from theirs on some columns.
    total = float(np.asarray(column).sum())
    return total / len(column)
