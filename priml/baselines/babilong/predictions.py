"""Prediction files: one model's outputs for one task, length, and prompt, as a CSV.

BABILong's ``scripts/run_model_on_babilong.py`` writes each run with pandas'
``to_csv`` as ``<task>_<length>_<configuration>.csv`` (an unnamed index, then
``target``, ``output``, ``question``), and ``babilong/collect_results.py``
reads it back with ``pd.read_csv`` (pandas 2.2.2, their pinned version)
before scoring: booydar/babilong at commit
7a6efee29f5cac03c3c410e6799c80fd2ffe3610 (Apache-2.0,
https://github.com/booydar/babilong). The read is part of the published
number: an output pandas reads as missing (``None``, ``NA``, ``null``, an
empty field, ...) scores as the empty string, and a file whose every output
is missing scores each as ``'nan'``, since pandas types that column as
floats and theirs prints it before filling. :func:`read_predictions`
reproduces that read; ``scripts/babilong_parity.py`` compares it, row for
row, with pandas over every published file. A column pandas would read as
numbers or booleans raises instead: no published file has one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, TypedDict

import csv
import io

from priml.baselines.babilong.metrics import (
    MISSING,
    TABLE_LENGTHS,
    TABLE_TASKS,
    TASK_LABELS,
    accuracy,
    compare_answers,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


NA_VALUES: Final = frozenset(
    {
        "",
        "#N/A",
        "#N/A N/A",
        "#NA",
        "-1.#IND",
        "-1.#QNAN",
        "-NaN",
        "-nan",
        "1.#IND",
        "1.#QNAN",
        "<NA>",
        "N/A",
        "NA",
        "NULL",
        "NaN",
        "None",
        "n/a",
        "nan",
        "null",
    },
)
"""Fields pandas 2.2.2's ``read_csv`` reads as missing (``STR_NA_VALUES``)."""

BOOLEAN_VALUES: Final = frozenset({"True", "TRUE", "true", "False", "FALSE", "false"})
"""Fields its boolean inference reads as a boolean."""


class Prediction(TypedDict):
    """One scored row, its fields as ``collect_results`` hands them to the metric."""

    target: str
    output: str
    question: str


class RunName(TypedDict):
    """The parts of a prediction file's name."""

    task: str
    length: str
    configuration: str


def run_name(path: Path) -> RunName:
    """Split ``<task>_<length>_<configuration>.csv`` as ``get_model_results`` does."""
    parts = path.stem.split("_")
    return {"task": parts[0], "length": parts[1], "configuration": "_".join(parts[2:])}


def read_predictions(path: Path) -> list[Prediction]:
    """Read a prediction file as ``read_csv`` and ``collect_results`` read it.

    Args:
      path: A CSV with ``target``, ``output``, and ``question`` columns.

    Returns:
      predictions: Each row; a missing output is ``''``, or ``'nan'`` when
        every output is missing.

    """
    # Read as bytes and split by ``csv`` alone: pandas keeps a quoted field's \r\n
    # and \r as written, which text mode would translate.
    header, *body = csv.reader(io.StringIO(path.read_bytes().decode()))
    target, output, question = (
        header.index(n) for n in ("target", "output", "question")
    )
    outputs = _output_column([row[output] for row in body])
    return [
        {"target": row[target], "output": outputs[i], "question": row[question]}
        for i, row in enumerate(body)
    ]


def file_accuracy(path: Path, task: str) -> tuple[list[bool], float]:
    """Score one prediction file.

    Args:
      path: The file.
      task: Its task, whose labels the metric reads.

    Returns:
      correct: Each row's match.
      percent: The file's accuracy.

    """
    correct = [
        compare_answers(p["target"], p["output"], p["question"], TASK_LABELS[task])
        for p in read_predictions(path)
    ]
    return correct, accuracy(correct)


def model_results(
    paths: Sequence[Path],
    configurations: Sequence[str],
    *,
    tasks: Sequence[str] = (),
    lengths: Sequence[str] = (),
) -> tuple[dict[str, list[list[float]]], list[str], list[str]]:
    """Score one model's files into a table per configuration (``get_model_results``).

    Args:
      paths: The model's prediction files.
      configurations: Their prompt configurations, in the order theirs iterates
        its set of them.
      tasks: Rows; empty takes :data:`TABLE_TASKS` that have files.
      lengths: Columns; empty takes :data:`TABLE_LENGTHS` that have files.

    Returns:
      results: Per configuration with a scored file, accuracy per task and length,
        :data:`MISSING` where no file is.
      tasks: The rows.
      lengths: The columns.

    """
    names = {path: run_name(path) for path in paths}
    present_tasks = {n["task"] for n in names.values()}
    present_lengths = {n["length"] for n in names.values()}
    tasks = list(tasks) or [t for t in TABLE_TASKS if t in present_tasks]
    lengths = list(lengths) or [n for n in TABLE_LENGTHS if n in present_lengths]
    by_name = {
        (n["task"], n["length"], n["configuration"]): p for p, n in names.items()
    }
    results: dict[str, list[list[float]]] = {}
    for configuration in configurations:
        table = [[MISSING] * len(lengths) for _ in tasks]
        for j, task in enumerate(tasks):
            for i, length in enumerate(lengths):
                path = by_name.get((task, length, configuration))
                if path is None:
                    continue
                table[j][i] = file_accuracy(path, task)[1]
                results[configuration] = table
    return results, tasks, lengths


def _output_column(values: list[str]) -> list[str]:
    """Return the output column as ``read_csv``, ``astype(str)``, and ``fillna`` leave it."""
    present = [v for v in values if v not in NA_VALUES]
    if not present:
        # Pandas reads an all-missing column as float64 NaN; ``astype(str)``
        # runs before ``fillna`` and prints each as "nan".
        return ["nan"] * len(values)
    if all(_is_number(v) or v in BOOLEAN_VALUES for v in present):
        raise ValueError(
            f"Every present output reads as a number or a boolean: {present}.",
        )
    return ["" if v in NA_VALUES else v for v in values]


def _is_number(text: str) -> bool:
    """Whether ``text`` reads as a number."""
    try:
        float(text)
    except ValueError:
        return False
    return True
