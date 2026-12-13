"""The reader prompt: a golden over every reading setting, and its edge cases.

``testdata/reader.txt`` holds every prompt of :data:`SETTINGS` on
``tiny_instances``, ranked by exp000's and exp001's BM25. It was minted from
this port after ``scripts/longmemeval_parity.py`` proved the port equal to the
reference's ``prepare_prompt`` on the released files; the reference's own
``prepare_prompt`` on these instances and settings gives the same 222 prompts,
refusals, and note requests.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, cast, override
from unittest.mock import Mock

import json

from configgle import Fig, Makes

import pytest
import tiktoken

from priml.baselines.longmemeval.benchmark import retrieve
from priml.baselines.longmemeval.reader import (
    ChunkSource,
    EncodingBudget,
    ReaderPrompt,
    Tiktoken,
)
from priml.baselines.longmemeval.retrieval import Bm25
from priml.baselines.longmemeval.testing import tiny_instances
from priml.baselines.longmemeval.values import Sessions, Turns
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from priml.baselines.longmemeval.data import Instance
    from priml.baselines.longmemeval.judge import ChatRequest


SOURCES: Final[tuple[ChunkSource, ...]] = (
    "orig-session",
    "orig-turn",
    "oracle-session",
    "oracle-turn",
    "flat-session",
    "flat-turn",
    "no-retrieval",
)

SETTINGS: Final = [
    (source, form, useronly, cot, 2, False, 10**9)
    for source in SOURCES
    for form in ("json", "nl")
    for useronly in (False, True)
    for cot in (True, False)
] + [
    *[(source, "json", False, True, 1000, True, 10**9) for source in SOURCES],
    *[(source, "nl", False, True, 1000, True, 10**9) for source in SOURCES],
    ("orig-session", "json", False, True, 0, False, 10**9),
    ("flat-session", "json", False, True, 0, False, 10**9),
    ("orig-session", "json", False, True, 1000, False, 120),
    ("flat-turn", "nl", False, False, 5, False, 90),
]
"""(source, format, useronly, cot, topk, notes, budget): the reference's flags."""


class CodePoints:
    """A tiktoken-style encoding whose tokens are code points."""

    class Config(Fig["CodePoints"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        """Return each character's code point."""
        assert allowed_special == {"<|endoftext|>"}
        return [ord(character) for character in text]

    def decode(self, tokens: list[int]) -> str:
        """Return the characters of the code points."""
        return "".join(chr(token) for token in tokens)


class Notes:
    """A reader answering with the prompt's length and head; keeps each request."""

    class Config(Fig["Notes"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest) -> str:
        """Record ``request``; reply from its prompt."""
        self.requests.append(request)
        prompt = request["messages"][0]["content"]
        return f"  note {len(prompt)}: {prompt[:24]}  "


def builder(setting: tuple[str, str, bool, bool, int, bool, int]) -> ReaderPrompt:
    """Return our prompt builder for one of :data:`SETTINGS`.

    Args:
      setting: The reference's flags.

    Returns:
      prompts: The builder, with recorded notes and a code-point budget.

    """
    source, form, useronly, cot, topk, notes, budget = setting
    cfg = ReaderPrompt.Config()
    cfg.chunks = cast("ChunkSource", source)
    cfg.history_format = cast("Literal['json', 'nl']", form)
    cfg.useronly = useronly
    cfg.cot = cot
    cfg.topk_context = topk
    cfg.model = "reader-model"
    if notes:
        cfg.notes = Notes.Config()
    truncation = cfg.truncation = EncodingBudget.Config()
    truncation.max_tokens = budget
    truncation.encoding = CodePoints.Config()
    return cfg.make()


def rendered(instances: list[Instance]) -> str:
    """Return every prompt, refusal, and note request of :data:`SETTINGS`.

    Args:
      instances: The questions.

    Returns:
      text: One section per setting, one block per question.

    """
    ranked = {
        unit: {
            i["question_id"]: retrieve(
                i,
                values=values.make(),
                retriever=Bm25.Config().make(),
                ks=[1],
            )["ranked_ids"]
            for i in instances
        }
        for unit, values in (("session", Sessions.Config()), ("turn", Turns.Config()))
    }
    text = ""
    for setting in SETTINGS:
        prompts = builder(setting)
        text += f"## {setting}\n"
        for instance in instances:
            unit = setting[0].rsplit("-", 1)[-1]
            ids = ranked[unit][instance["question_id"]] if unit in ranked else []
            try:
                body = prompts.prompt(instance, ids)
            except (KeyError, TypeError, ValueError) as error:
                body = f"REFUSED {type(error).__name__}"
            notes = prompts.notes
            requests = notes.requests if isinstance(notes, Notes) else []
            # One JSON string per line: whitespace hooks would strip the prompts'
            # trailing spaces from a raw golden, and the golden would stop matching.
            lines = "".join(f"{json.dumps(line)}\n" for line in body.split("\n"))
            text += f"### {instance['question_id']}\n{lines}"
            text += f"### requests {json.dumps(requests)}\n"
            if isinstance(notes, Notes):
                notes.requests.clear()
    return text.removesuffix("\n")


def test_every_setting_matches_the_golden() -> None:
    assert_text_golden(
        test_file=__file__,
        name="reader",
        rendered=rendered(tiny_instances()),
    )


def test_turn_chunks_keep_their_labels_and_session_chunks_drop_them() -> None:
    q1 = tiny_instances()[0]
    turns = builder(("orig-turn", "json", False, True, 1000, False, 10**9))
    assert '"has_answer": true' in turns.prompt(q1)
    sessions = builder(("orig-session", "json", False, True, 1000, False, 10**9))
    assert "has_answer" not in sessions.prompt(q1)
    assert q1 == tiny_instances()[0]


def test_full_history_keeps_the_last_chunks_and_the_others_the_first() -> None:
    q3 = tiny_instances()[2]
    last = builder(("orig-session", "nl", False, False, 1, False, 10**9)).prompt(q3)
    assert "Tell me a joke." in last
    assert "food was great" not in last
    first = builder(("oracle-session", "nl", False, False, 1, False, 10**9)).prompt(q3)
    assert "food was great" in first
    assert "joke" not in first


def test_chunks_are_sorted_by_date_after_the_cut() -> None:
    q3 = tiny_instances()[2]
    prompt = builder(("orig-session", "nl", False, False, 1000, False, 10**9)).prompt(
        q3,
    )
    assert prompt.index("Oslo") < prompt.index("bread") < prompt.index("Rome")
    assert prompt.index("Rome") < prompt.index("joke")


def test_no_retrieval_asks_the_question_alone() -> None:
    q1 = tiny_instances()[0]
    plain = builder(("no-retrieval", "json", False, False, 2, False, 10**9))
    assert plain.prompt(q1) == "What is my cat named?"
    steps = builder(("no-retrieval", "json", False, True, 2, False, 10**9))
    assert steps.prompt(q1) == "What is my cat named?Answer step by step."


def test_a_ranking_with_nothing_readable_is_refused() -> None:
    q1 = tiny_instances()[0]
    prompts = builder(("flat-turn", "json", False, True, 5, False, 10**9))
    with pytest.raises(ValueError, match="No history for q1"):
        prompts.prompt(q1, ["missing_1", "f_1_9", "f_1_1_1"])


def test_rounds_follow_python_indexing_and_skip_what_the_reference_skips() -> None:
    q1 = tiny_instances()[0]
    prompts = builder(("flat-turn", "nl", False, False, 5, False, 10**9))
    prompt = prompts.prompt(q1, ["f_1_0", "noans_a1_3"])
    # Turn 0 reads the session's last turn, then wraps to its first.
    assert prompt.index("Sunny and warm.") < prompt.index("What is the weather")
    assert "My cat likes tuna." in prompt
    assert "Tuna is a fine treat." in prompt
    # Turn -1 of a two-turn session is its first; turn 3 is past its end.
    first = prompts.prompt(q1, ["f_1_3", "f_1_-1", "f_2_1"])
    assert first.count("What is the weather today?") == 1
    assert "Suggest dog food brands." in first


def test_rounds_and_sessions_read_a_short_history_as_zip_does() -> None:
    q1 = tiny_instances()[0]
    q1["haystack_dates"] = q1["haystack_dates"][:1]
    rounds = builder(("flat-turn", "nl", False, False, 5, False, 10**9))
    with pytest.raises(ValueError, match="No history"):
        rounds.prompt(q1, ["answer_a1_1"])
    whole = builder(("orig-session", "nl", False, False, 5, False, 10**9))
    assert "adopted" not in whole.prompt(q1)


def test_user_only_rounds_are_refused_as_the_reference_fails() -> None:
    q1 = tiny_instances()[0]
    prompts = builder(("flat-turn", "json", True, True, 5, False, 10**9))
    with pytest.raises(
        TypeError,
        match=r"^The reference indexes a round list by 'role'\.$",
    ):
        prompts.prompt(q1, ["f_1_1"])
    with pytest.raises(ValueError, match="No history"):
        prompts.prompt(q1, [])


def test_a_ranked_turn_id_reads_as_a_turn_chunk() -> None:
    q1 = tiny_instances()[0]
    prompts = builder(("flat-session", "nl", False, False, 5, False, 10**9))
    prompt = prompts.prompt(q1, ["f_1_1"])
    assert "Session Date: 2023/05/20 (Sat) 09:00\n" in prompt
    assert "user: What is the weather today?" in prompt
    filtered = builder(("flat-session", "nl", True, False, 5, False, 10**9))
    assert "assistant:" not in filtered.prompt(q1, ["f_1"])
    with pytest.raises(TypeError, match="names a turn"):
        filtered.prompt(q1, ["f_1_1"])


def test_notes_in_natural_language_fail_as_the_reference_does() -> None:
    prompts = builder(("orig-session", "nl", False, True, 1000, True, 10**9))
    with pytest.raises(KeyError, match="role"):
        prompts.prompt(tiny_instances()[0])


def test_the_budget_keeps_the_first_tokens() -> None:
    q1 = tiny_instances()[0]
    whole = builder(("orig-session", "json", False, False, 1000, False, 10**9))
    cut = builder(("orig-session", "json", False, False, 1000, False, 30))
    history = (
        whole.prompt(q1).split("History Chats:\n\n")[1].split("\n\nCurrent Date")[0]
    )
    assert cut.prompt(q1) == whole.prompt(q1).replace(history, history[:30])
    exact = builder(("orig-session", "json", False, False, 1000, False, len(history)))
    assert exact.prompt(q1) == whole.prompt(q1)


class Shouting(CodePoints):
    """Code points that decode upper-cased, so a decode shows in the text."""

    class Config(Makes["Shouting"], CodePoints.Config):
        """Takes no settings."""

    @override
    def decode(self, tokens: list[int]) -> str:
        """Return the characters of the code points, upper-cased."""
        return super().decode(tokens).upper()


def test_a_history_at_the_budget_is_not_decoded() -> None:
    budget = EncodingBudget.Config()
    budget.encoding = Shouting.Config()
    budget.max_tokens = 3
    truncate = budget.make()
    assert truncate("abc") == "abc"
    assert truncate("abcd") == "ABC"


def test_tiktoken_loads_its_encoding_by_name_and_reads_special_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny = tiktoken.Encoding(
        name="tiny",
        pat_str=r"\S+|\s+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={"<|endoftext|>": 256},
    )
    get_encoding = Mock(return_value=tiny)
    monkeypatch.setattr(tiktoken, "get_encoding", get_encoding)
    encoding = Tiktoken.Config().make()
    get_encoding.assert_called_once_with("o200k_base")
    tokens = encoding.encode("hi<|endoftext|>", allowed_special={"<|endoftext|>"})
    assert tokens == [*b"hi", 256]
    assert encoding.decode(tokens[:2]) == "hi"
    with pytest.raises(ValueError, match="disallowed special token"):
        encoding.encode("<|endoftext|>", allowed_special=set())


def test_a_budget_needs_an_encoding() -> None:
    with pytest.raises(
        ValueError,
        match=r"^EncodingBudget needs the reader's encoding\.$",
    ):
        EncodingBudget.Config().make()


def test_answer_sends_the_prompt_to_the_reader() -> None:
    cfg = ReaderPrompt.Config()
    with pytest.raises(ValueError, match=r"^No reader is configured\.$"):
        cfg.make().answer("p")
    cfg.reader = Notes.Config()
    cfg.model = "m"
    cfg.answer_tokens = 500
    prompts = cfg.make()
    assert prompts.answer("hello") == "  note 5: hello  "
    reader = prompts.reader
    assert isinstance(reader, Notes)
    assert reader.requests == [
        {
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "n": 1,
            "temperature": 0,
            "max_tokens": 500,
        },
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
