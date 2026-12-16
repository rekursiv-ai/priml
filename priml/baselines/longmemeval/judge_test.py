"""The judge prompts, and a golden of every template on every tiny question.

``testdata/judge.txt`` holds the judge request for each question type and
the abstention template, on each tiny question with three responses. It was
minted from this port after ``scripts/longmemeval_parity.py`` proved every
request equal to ``evaluate_qa.py``'s on all 500 questions of each staged file.
"""

from __future__ import annotations

import json

import pytest

from priml.baselines.longmemeval import judge
from priml.baselines.longmemeval.judge import judge_prompt, judge_request
from priml.baselines.longmemeval.testing import tiny_instances
from priml.testing.golden import assert_text_golden


def test_every_prompt_matches_the_golden(regenerate_golden: bool) -> None:
    text = ""
    for instance in tiny_instances():
        for kind in [*judge.TEMPLATES, "abstention"]:
            for response in ("Miso", "I don't know {x}.", "Ünïcödé ✓"):
                prompt = judge_prompt(
                    kind,
                    instance["question"],
                    instance["answer"],
                    response,
                    abstention=kind == "abstention",
                )
                text += f"## {instance['question_id']} {kind} {response!r}\n"
                text += json.dumps(judge_request(prompt), ensure_ascii=False) + "\n"
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="judge",
        rendered=text.removesuffix("\n"),
    )


def test_every_type_fills_question_answer_and_response_in_order() -> None:
    for name in judge.TEMPLATES:
        prompt = judge_prompt(name, "Q?", 7, "R {x}", abstention=False)
        assert prompt.index("Q?") < prompt.index("7") < prompt.index("R {x}")
        assert prompt.endswith("Answer yes or no only.")


def test_the_templates_differ_where_the_reference_does() -> None:
    user = judge_prompt("single-session-user", "q", "a", "r", abstention=False)
    assert judge_prompt("multi-session", "q", "a", "r", abstention=False) == user
    assert (
        judge_prompt("single-session-assistant", "q", "a", "r", abstention=False)
        == user
    )
    assert user == (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, "
        "answer no. If the response is equivalent to the correct answer or contains "
        "all the intermediate steps to get the correct answer, you should also answer "
        "yes. If the response only contains a subset of the information required by "
        "the answer, answer no. \n\nQuestion: q\n\nCorrect Answer: a\n\nModel "
        "Response: r\n\nIs the model response correct? Answer yes or no only."
    )
    temporal = judge_prompt("temporal-reasoning", "q", "a", "r", abstention=False)
    assert "do not penalize off-by-one errors" in temporal
    update = judge_prompt("knowledge-update", "q", "a", "r", abstention=False)
    assert "updated answer is the required answer.\n\nQuestion: q" in update
    preference = judge_prompt(
        "single-session-preference",
        "q",
        "a",
        "r",
        abstention=False,
    )
    assert "\n\nRubric: a\n\n" in preference


def test_abstention_uses_its_own_template_for_any_type() -> None:
    prompt = judge_prompt("no-such-type", "q", "why", "r", abstention=True)
    assert prompt.startswith("I will give you an unanswerable question")
    assert "\n\nExplanation: why\n\n" in prompt


def test_an_unknown_type_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="no-such-type"):
        judge_prompt("no-such-type", "q", "a", "r", abstention=False)


def test_the_request_is_greedy_ten_tokens_one_message() -> None:
    assert judge_request("p") == {
        "model": "gpt-4o-2024-08-06",
        "messages": [{"role": "user", "content": "p"}],
        "n": 1,
        "temperature": 0,
        "max_tokens": 10,
    }
    assert judge_request("p", model="m")["model"] == "m"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
