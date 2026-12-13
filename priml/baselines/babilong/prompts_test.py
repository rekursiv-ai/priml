"""Tests for BABILong's prompts."""

from __future__ import annotations

from priml.baselines.babilong.prompts import (
    CUSTOM_SYSTEM_PROMPTS,
    DEFAULT_PROMPTS,
    TaskPrompt,
    formatted_input,
)


def test_every_task_has_its_three_parts() -> None:
    assert list(DEFAULT_PROMPTS) == [f"qa{n}" for n in range(1, 21)]
    assert all(all(p.values()) for p in DEFAULT_PROMPTS.values())
    assert CUSTOM_SYSTEM_PROMPTS["LONGLORA_LLAMA2"].startswith("You are a helpful")


def test_the_prompt_frames_the_stripped_context_and_question() -> None:
    prompt: TaskPrompt = {
        "instruction": "Read.",
        "examples": "<example>e</example>",
        "post_prompt": "Be brief.",
    }
    assert formatted_input(" Mary went home. \n", "Where is Mary? ", prompt) == (
        "Read.\n\n<example>e</example>\n\nBe brief.\n\n"
        "<context>\nMary went home.\n</context>\n\nQuestion: Where is Mary?"
    )
    empty: TaskPrompt = {"instruction": "", "examples": "", "post_prompt": ""}
    assert (
        formatted_input("ctx", "Q?", empty)
        == "<context>\nctx\n</context>\n\nQuestion: Q?"
    )
    assert formatted_input("c", "q", empty, template="{context}|{question}") == "c|q"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
