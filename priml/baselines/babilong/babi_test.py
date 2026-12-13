"""Tests for bAbI's single-question samples."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from priml.baselines.babilong.babi import BabiTask, babi_samples


if TYPE_CHECKING:
    from pathlib import Path


TEXT: Final = """\
1 Mary moved to the bathroom.
2 John went to the hallway.
3 Where is Mary? \tbathroom\t1
4 Daniel went back to the hallway.
5 Where is Daniel? \thallway\t4
1 Sandra journeyed to the garden.
2 Is Sandra in the garden? \tyes\t1 2
"""


def test_each_question_takes_the_facts_of_its_story_before_it() -> None:
    first, second, third = babi_samples(TEXT)
    assert first == {
        "facts": ["Mary moved to the bathroom.", "John went to the hallway."],
        "question": "Where is Mary? ",
        "answer": "bathroom",
        "references": ["Mary moved to the bathroom."],
    }
    assert second["facts"] == [
        "Mary moved to the bathroom.",
        "John went to the hallway.",
        "Daniel went back to the hallway.",
    ]
    assert second["references"] == ["Daniel went back to the hallway."]
    # Theirs cites by line number over the sample's rows, its question among them.
    assert third == {
        "facts": ["Sandra journeyed to the garden."],
        "question": "Is Sandra in the garden? ",
        "answer": "yes",
        "references": ["Sandra journeyed to the garden.", "Is Sandra in the garden? "],
    }


def test_max_n_facts_counts_the_question_and_drops_longer_samples() -> None:
    kept = babi_samples(TEXT, max_n_facts=3)
    assert [s["answer"] for s in kept] == ["bathroom", "yes"]
    assert [s["answer"] for s in babi_samples(TEXT, max_n_facts=2)] == ["yes"]
    assert babi_samples(TEXT, max_n_facts=1) == []


def test_the_task_reads_a_file_and_its_size_is_one_short(tmp_path: Path) -> None:
    path = tmp_path / "qa1_train.txt"
    path.write_text(TEXT)
    task = BabiTask(path, max_n_facts=3)
    assert task.size == 1
    assert task[1]["question"] == "Is Sandra in the garden? "


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
