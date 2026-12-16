from __future__ import annotations

import json

from priml.baselines.longmemeval.testing import tiny_instances
from priml.testing.golden import assert_text_golden


def test_the_instances_match_the_golden(regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="tiny_instances",
        rendered=json.dumps(tiny_instances(), indent=1, ensure_ascii=False),
    )


def test_the_instances_cover_the_pipeline_branches() -> None:
    q1, q2_abs, q3 = tiny_instances()
    assert [i["question_id"] for i in (q1, q2_abs, q3)] == ["q1", "q2_abs", "q3"]
    assert q2_abs["answer"] == 3
    assert q2_abs["haystack_sessions"][0][1] == {
        "role": "assistant",
        "content": "You walked three dogs.",
        "has_answer": True,
    }
    assert q1["haystack_sessions"][0][0] == {
        "role": "user",
        "content": "What is the weather today?",
    }
    assert q1["haystack_sessions"][0][1] == {
        "role": "assistant",
        "content": "Sunny and warm.",
    }
    assert q3["haystack_dates"] != sorted(q3["haystack_dates"])
    for instance in (q1, q2_abs, q3):
        sizes = {
            len(instance[key])
            for key in ("haystack_dates", "haystack_session_ids", "haystack_sessions")
        }
        assert len(sizes) == 1
    assert tiny_instances() == tiny_instances()
    assert tiny_instances()[0] is not tiny_instances()[0]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
