"""Indexing against the reference's ``process_item_flat_index``.

The expected corpora were printed by the reference's own function on
``tiny_instances`` in the reference environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from priml.baselines.longmemeval.testing import tiny_instances
from priml.baselines.longmemeval.values import Corpus, Sessions, Turns, corpus


if TYPE_CHECKING:
    from priml.baselines.longmemeval.data import Turn

SESSION_IDS: Final = {
    "q1": ["f_1", "answer_a1", "f_2"],
    "q2_abs": ["noans_b2", "f_3"],
    "q3": ["answer_c1_2", "answer_c1_1", "f_4", "f_5"],
}
TURN_IDS: Final = {
    "q1": ["f_1_1", "answer_a1_1", "noans_a1_3", "f_2_1"],
    "q2_abs": ["noans_b2_1", "f_3_1"],
    "q3": ["answer_c1_2_1", "answer_c1_1_1", "noans_c1_1_3", "f_4_1", "f_5_1"],
}


def test_sessions_index_user_text_and_rename_unlabelled_evidence() -> None:
    values = Sessions.Config().make()
    for instance in tiny_instances():
        items = corpus(instance, values)
        assert items.ids == SESSION_IDS[instance["question_id"]]
        assert items.timestamps == instance["haystack_dates"]
    q1, _, q3 = (corpus(i, values) for i in tiny_instances())
    assert q1.texts == [
        "What is the weather today?",
        "I adopted a cat, her name is Miso. My cat likes tuna.",
        "Suggest dog food brands.",
    ]
    assert q3.texts[1] == "Packing for Oslo  tomorrow. Thanks!"


def test_turns_index_each_user_turn_numbered_among_all_turns() -> None:
    values = Turns.Config().make()
    for instance in tiny_instances():
        assert corpus(instance, values).ids == TURN_IDS[instance["question_id"]]
    q3 = corpus(tiny_instances()[2], values)
    assert q3.texts == [
        "Back from Rome, the food was great.",
        "Packing for Oslo  tomorrow.",
        "Thanks!",
        "Recipe for bread?",
        "Tell me a joke.",
    ]
    assert q3.timestamps == [
        "2023/06/20 (Tue) 10:00",
        "2023/06/10 (Sat) 10:00",
        "2023/06/10 (Sat) 10:00",
        "2023/06/15 (Thu) 10:00",
        "2023/06/25 (Sun) 10:00",
    ]


def test_a_short_date_list_cuts_the_history_as_zip_does() -> None:
    q1 = tiny_instances()[0]
    q1["haystack_dates"] = q1["haystack_dates"][:2]
    assert corpus(q1, Sessions.Config().make()).ids == ["f_1", "answer_a1"]


def test_correct_items_are_the_ids_holding_answer() -> None:
    items = Corpus(
        texts=["a"] * 3,
        ids=["answer_x", "noans_y", "f"],
        timestamps=["d"] * 3,
    )
    assert items.correct == {"answer_x"}


@pytest.mark.parametrize("values", [Sessions.Config(), Turns.Config()])
def test_an_unlabelled_user_turn_in_an_evidence_session_is_refused(
    values: Sessions.Config | Turns.Config,
) -> None:
    session: list[Turn] = [
        {"role": "user", "content": "x", "has_answer": True},
        {"role": "user", "content": "y"},
    ]
    with pytest.raises(ValueError, match="has no label"):
        values.make().index(session, session_id="answer_s", timestamp="d")


def test_a_filler_session_needs_no_labels() -> None:
    session: list[Turn] = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "y"},
    ]
    assert Turns.Config().make().index(
        session,
        session_id="f",
        timestamp="d",
    ) == Corpus(texts=["x"], ids=["f_1"], timestamps=["d"])


def test_renaming_that_leaves_answer_is_refused() -> None:
    session: list[Turn] = [{"role": "user", "content": "x", "has_answer": False}]
    with pytest.raises(ValueError, match="left 'answer'"):
        Turns.Config().make().index(session, session_id="ansanswerwer", timestamp="d")


def test_scores_name_their_levels() -> None:
    items = Corpus(
        texts=["a"] * 4,
        ids=["s1_1", "answer_s2_1", "s3_1", "s3_2"],
        timestamps=["d"] * 4,
    )
    session_scores = Sessions.Config().make().scores([1, 0, 2, 3], items, 1)
    assert list(session_scores) == ["session"]
    assert session_scores["session"].recall_any == 1.0
    missed = Sessions.Config().make().scores([0, 1, 2, 3], items, 1)
    assert missed["session"].recall_any == 0.0
    turn_scores = Turns.Config().make().scores([0, 2, 3, 1], items, 1)
    assert list(turn_scores) == ["turn", "session"]
    assert turn_scores["turn"].recall_any == 0.0
    assert turn_scores["session"].recall_any == 0.0
    widened = Turns.Config().make().scores([0, 2, 3, 1], items, 3)
    assert widened["session"].recall_any == 1.0
    assert widened["turn"].recall_any == 0.0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
