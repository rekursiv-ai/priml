"""Tests for reading and scoring prediction files."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import itertools
import json

import pytest

from priml.baselines.babilong.metrics import MISSING, TASK_LABELS, results_table
from priml.baselines.babilong.predictions import (
    file_accuracy,
    model_results,
    read_predictions,
    run_name,
)
from priml.testing.golden import assert_text_golden


HEADER: Final = ",target,output,question\n"

WORDS: Final = [
    "bathroom",
    "bedroom",
    "garden",
    "hallway",
    "kitchen",
    "office",
    "Bill",
    "Fred",
    "Jeff",
    "Mary",
    "apple",
    "football",
    "milk",
    "no",
    "yes",
    "none",
    "one",
    "three",
    "two",
    "nothing",
    "maybe",
    "cinema",
    "park",
    "school",
    "cat",
    "mouse",
    "sheep",
    "wolf",
    "gray",
    "green",
    "white",
    "yellow",
    "e,e",
    "n,w",
    "s,s",
    "w,s",
    "bored",
    "hungry",
    "thirsty",
    "tired",
]
"""Task labels spelled out rather than read from ``TASK_LABELS``."""


def _write(directory: Path, name: str, rows: list[str]) -> Path:
    path = directory / name
    path.write_text(HEADER + "".join(f"{i},{row}\n" for i, row in enumerate(rows)))
    return path


def test_the_name_splits_into_task_length_and_configuration() -> None:
    assert run_name(Path("m/qa1_4k_instruction_yes_examples_no.csv")) == {
        "task": "qa1",
        "length": "4k",
        "configuration": "instruction_yes_examples_no",
    }


def test_missing_outputs_read_as_empty_and_an_all_missing_column_as_nan(
    tmp_path: Path,
) -> None:
    # A quoted newline stays as written, as pandas keeps it.
    rows = ['kitchen,"The kitchen,\r\nyes",Where? ', "office,None,Where? ", "hall,,Q"]
    predictions = read_predictions(_write(tmp_path, "a.csv", rows))
    assert [p["output"] for p in predictions] == ["The kitchen,\r\nyes", "", ""]
    assert predictions[0]["question"] == "Where? "
    empty = read_predictions(_write(tmp_path, "b.csv", ["kitchen,,Q", "office,NA,Q"]))
    assert [p["output"] for p in empty] == ["nan", "nan"]


def test_an_output_column_pandas_would_retype_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reads as a number or a boolean"):
        read_predictions(_write(tmp_path, "c.csv", ["one,1,Q", "two,,Q", "x,True,Q"]))


def test_file_accuracy_scores_each_row(tmp_path: Path) -> None:
    path = _write(tmp_path, "qa1_0k_c.csv", ["kitchen,kitchen,Q", "office,garden,Q"])
    assert file_accuracy(path, "qa1") == ([True, False], 50)


def test_model_results_fill_missing_files_and_skip_empty_configurations(
    tmp_path: Path,
) -> None:
    paths = [
        _write(tmp_path, "qa1_0k_a.csv", ["kitchen,kitchen,Q"]),
        _write(tmp_path, "qa2_1k_a.csv", ["office,garden,Q"]),
        _write(tmp_path, "qa11_0k_a.csv", ["office,office,Q"]),
    ]
    results, tasks, lengths = model_results(paths, ["a", "none"])
    assert (tasks, lengths) == (["qa1", "qa2"], ["0k", "1k"])
    assert results == {"a": [[100.0, MISSING], [MISSING, 0.0]]}
    named, tasks, lengths = model_results(paths, ["a"], tasks=["qa11"], lengths=["0k"])
    assert (named, tasks, lengths) == ({"a": [[100.0]]}, ["qa11"], ["0k"])


def test_scores_of_every_task_match_the_golden(
    tmp_path: Path,
    regenerate_golden: bool,
) -> None:
    """Each task's rows scored, its file's accuracy, and the table they make.

    The outputs cover each rule: a label from the question ignored, a second
    label refused, a list target, an output cut at its first sentence, and a
    missing output. ``scripts/babilong_parity.py`` proves the same code equal
    to theirs on every published prediction.
    """
    paths: list[Path] = []
    for n in range(1, 21):
        task = f"qa{n}"
        first, second = TASK_LABELS[task][0], TASK_LABELS[task][-1]
        rows = [
            f"{first},{first}.,Where is {second}?",
            f'{first},"{first} or {second}",Where?',
            f"{first},{second}. {first},Where?",
            f"{first},{first}. {second},Where?",
            f"{first},,Where?",
            f'"{first},{second}","{second}, {first}",What?',
        ]
        # Every task's labels as literals, so a changed label shows.
        rows += [f'"{word}","{word} <example>",Q' for word in WORDS]
        rows += [f'"{a}","{b}",Q' for a, b in itertools.pairwise(WORDS)]
        paths.append(_write(tmp_path, f"{task}_{n % 3}k_cfg_yes.csv", rows))
        paths.append(_write(tmp_path, f"{task}_{n % 3}k_cfg_no.csv", rows[: n % 4 + 1]))
    rendered: dict[str, object] = {}
    for path in paths:
        correct, percent = file_accuracy(path, run_name(path)["task"])
        rendered[path.name] = ["".join("01"[c] for c in correct), percent]
    results, tasks, lengths = model_results(paths, ["cfg_yes", "cfg_no"])
    rendered["table"] = results_table(results, tasks, lengths)
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="predictions",
        rendered=json.dumps(rendered, indent=1),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
