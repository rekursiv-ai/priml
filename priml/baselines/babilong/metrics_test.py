"""Tests for BABILong's answer matching and accuracy table."""

from __future__ import annotations

from priml.baselines.babilong.metrics import (
    MISSING,
    TASK_LABELS,
    accuracy,
    compare_answers,
    preprocess_output,
    results_table,
)


def test_output_keeps_its_first_sentence_before_any_example() -> None:
    assert preprocess_output("The Kitchen. Then hall") == "the kitchen"
    assert preprocess_output("garden <example> office") == "garden "
    assert preprocess_output("garden <context> office") == "garden "
    assert preprocess_output("Question: garden") == "question: garden"


def test_the_target_must_be_the_only_label_not_in_the_question() -> None:
    labels = TASK_LABELS["qa1"]
    assert compare_answers("kitchen", "The kitchen.", "Where is Mary?", labels)
    assert not compare_answers("kitchen", "kitchen or office", "Where is Mary?", labels)
    assert compare_answers(
        "kitchen",
        "In the office, then the kitchen",
        "Where was the apple before the office?",
        labels,
    )
    assert not compare_answers("kitchen", "hallway", "Where?", labels)


def test_a_list_target_must_be_exactly_its_parts() -> None:
    labels = TASK_LABELS["qa8"]
    assert compare_answers(
        "apple,milk",
        "Milk, apple",
        "What is Mary carrying?",
        labels,
    )
    assert not compare_answers("apple,milk", "apple", "What?", labels)
    assert not compare_answers("apple,milk", "apple, milk, football", "What?", labels)
    # qa19's "n,w" is three characters: one label, not a list.
    assert compare_answers("n,w", "n,w", "How do you go?", TASK_LABELS["qa19"])
    # Four characters with a comma is a list.
    assert compare_answers("n,ww", "n ww", "Q", ["n", "ww"])


def test_accuracy_is_a_percentage_and_zero_without_rows() -> None:
    assert accuracy([True, False, False, True]) == 50
    assert accuracy([]) == 0


def test_the_table_keeps_each_task_s_best_configuration_and_averages_five() -> None:
    tasks = ["qa1", "qa2", "qa3", "qa4", "qa5", "qa6"]
    first = [[10.0, 20.0]] * 6
    second = [[30.0, 2.0], [30.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]
    table = results_table({"a": first, "b": second}, tasks, ["0k", "1k"])
    assert table["rows"]["qa1"] == {
        "accuracies": [30.0, 2.0],
        "mean": 16.0,
        "configuration": "b",
    }
    # A tie keeps the configuration seen first.
    assert table["rows"]["qa2"]["configuration"] == "a"
    assert table["average"] == [(30 + 10 * 4) / 5, (2 + 20 * 4) / 5]


def test_an_average_over_a_missing_or_short_column_is_missing() -> None:
    table = results_table({"a": [[MISSING, 1.0]] * 5}, ["qa1"] * 5, ["0k", "1k"])
    assert table["average"] == [MISSING, 1.0]
    short = results_table({"a": [[1.0]] * 3}, ["qa1", "qa2", "qa3"], ["0k"])
    assert short["average"] == [MISSING]


def test_the_average_sums_as_numpy_does() -> None:
    # Python 3.12+'s compensated ``sum`` gives ...416 here; theirs ...417.
    column = [97.7, 63.76376376376376, 25.325325325325327, 46.046046046046044]
    column.append(85.68568568568568)
    tasks = ["qa1", "qa2", "qa3", "qa4", "qa5"]
    table = results_table({"a": [[v] for v in column]}, tasks, ["0k"])
    assert table["average"] == [63.70416416416417]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
