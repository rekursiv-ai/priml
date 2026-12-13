"""SagentChat: the ported requests reach a sagent provider unchanged."""

from __future__ import annotations

from dataclasses import field, replace
from typing import TYPE_CHECKING, override

import asyncio

from configgle import Fig
from sagent.journal.types import AssistantMessage, UserMessage
from sagent.model.exceptions import UnknownModelError
from sagent.model.scripted import ScriptedModel, ScriptedProvider, call, reply
from sagent.model.types import CallChunk, Request, Response, TextChunk
from sagent.providers.catalog import ModelCatalog
from sagent.providers.openai.compat import OpenAIModel
from sagent.providers.table import ModelTable

import pytest

from priml.baselines.longmemeval import judge
from priml.baselines.longmemeval.chat import (
    PinnedOpenAI,
    SagentChat,
    reply_text,
    sagent_request,
)
from priml.baselines.longmemeval.judge import JUDGE_MODEL, judge_prompt, judge_request
from priml.baselines.longmemeval.reader import ReaderPrompt
from priml.baselines.longmemeval.testing import tiny_instances


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sagent.providers.types import ProviderResources


class Scripted:
    """Catalogs whose ``scripted`` provider answers from a script, one reply each."""

    class Config(Fig["Scripted"]):
        """The replies, in order, and the one model served."""

        replies: list[str] = field(default_factory=list[str])
        """What each call answers."""

        model: str = "scripted-1.0"
        """The only model served."""

    def __init__(self, config: Config) -> None:
        self.replies = list(config.replies)
        self.model = config.model
        self.providers: list[ScriptedProvider] = []

    def __call__(self) -> ModelCatalog:
        """Return a catalog offering only ``scripted``."""
        return ModelCatalog(factories={"scripted": self._provider})

    @property
    def requests(self) -> list[Request]:
        """Every request every provider was sent."""
        return [request for p in self.providers for request in p.requests]

    def _provider(self, *, name: str, resources: ProviderResources) -> ScriptedProvider:
        """Build a provider holding the next reply."""
        row = ScriptedProvider().capability
        provider = ScriptedProvider(
            name=name,
            resources=resources,
            replies=[reply(self.replies.pop(0))],
            models=ModelTable(rows=(replace(row, model_id=self.model),)),
        )
        self.providers.append(provider)
        return provider


def scripted_chat(*replies: str) -> tuple[SagentChat, Scripted]:
    """Return a chat asking the scripted model, and its catalogs."""
    cfg = SagentChat.Config()
    cfg.provider = "scripted"
    cfg.model = "scripted-1.0"
    catalog = cfg.catalog = Scripted.Config()
    catalog.replies = list(replies)
    chat = cfg.make()
    assert isinstance(chat.catalog, Scripted)
    return chat, chat.catalog


def test_every_judge_request_reaches_the_provider_verbatim() -> None:
    requests = [
        judge_request(
            judge_prompt(
                kind,
                instance["question"],
                instance["answer"],
                "Ünïcödé {x} ✓",
                abstention=kind == "abstention",
            ),
        )
        for instance in tiny_instances()
        for kind in [*judge.TEMPLATES, "abstention"]
    ]
    chat, scripted = scripted_chat(*(f"yes {i}" for i in range(len(requests))))
    assert [chat(request) for request in requests] == [
        f"yes {i}" for i in range(len(requests))
    ]
    assert scripted.requests == [
        Request(
            records=(UserMessage(content=request["messages"][0]["content"]),),
            max_response_tokens=10,
        )
        for request in requests
    ]


def test_the_reader_asks_with_its_prompt_and_answer_budget() -> None:
    cfg = ReaderPrompt.Config()
    cfg.model = "scripted-1.0"
    chat = cfg.reader = SagentChat.Config()
    chat.provider = "scripted"
    chat.model = "scripted-1.0"
    catalog = chat.catalog = Scripted.Config()
    catalog.replies = ["Miso."]
    reader = cfg.make()
    assert isinstance(reader.reader, SagentChat)
    assert isinstance(reader.reader.catalog, Scripted)
    prompt = reader.prompt(tiny_instances()[0])
    assert reader.answer(prompt) == "Miso."
    assert reader.reader.catalog.requests == [
        Request(records=(UserMessage(content=prompt),), max_response_tokens=800),
    ]


def test_a_model_the_provider_does_not_serve_is_refused() -> None:
    chat, scripted = scripted_chat("yes")
    chat.model = "other-1.0"
    with pytest.raises(UnknownModelError, match=r"other-1\.0"):
        chat(judge_request("p"))
    assert scripted.requests == []


class Unfinished(ScriptedModel):
    """Writes a word, then ends its stream without a response."""

    @override
    async def stream(
        self,
        request: Request,
    ) -> AsyncIterator[TextChunk | CallChunk | Response]:
        del request
        yield TextChunk(text="ye")


class UnfinishedProvider(ScriptedProvider):
    """Serves ``Unfinished`` under any name."""

    @override
    def __getitem__(self, model: str) -> Unfinished:
        del model
        return Unfinished(
            provider=self,
            capability=self.capability,
            settings=self.capability.default,
        )


def test_a_stream_without_a_response_raises() -> None:
    chat, _ = scripted_chat()
    chat.catalog = lambda: ModelCatalog(factories={"scripted": UnfinishedProvider})
    with pytest.raises(
        RuntimeError,
        match=r"^The model's stream ended without a response\.$",
    ):
        chat(judge_request("p"))


@pytest.mark.parametrize(
    ("n", "messages"),
    [
        (2, [{"role": "user", "content": "p"}]),
        (1, [{"role": "system", "content": "p"}]),
        (1, [{"role": "user", "content": "p"}, {"role": "user", "content": "q"}]),
        (1, []),
    ],
)
def test_only_one_completion_of_one_user_message_is_sent(
    n: int,
    messages: list[judge.Message],
) -> None:
    request = judge_request("p")
    request["n"] = n
    request["messages"] = messages
    with pytest.raises(ValueError, match="One completion of one user message"):
        sagent_request(request)


def test_the_reply_is_every_assistant_message_joined() -> None:
    response = Response(
        records=(
            AssistantMessage(content="ye"),
            call("Read"),
            AssistantMessage(content=None),
            AssistantMessage(content="s"),
        ),
        stop_reason="end_turn",
    )
    assert reply_text(response) == "yes"


def test_the_default_sends_the_reference_judge_request_to_openai() -> None:
    chat = SagentChat.Config().make()
    request = sagent_request(judge_request("Is it? Ünïcödé"))

    async def body() -> dict[str, object]:
        async with chat.catalog() as catalog:
            model = catalog[chat.provider][chat.model]
            assert isinstance(model, OpenAIModel)
            assert model.provider.resources is catalog
            return model.provider.encode(request, model=model)

    sent = asyncio.run(body())
    del sent["prompt_cache_key"]
    assert sent == {
        "model": JUDGE_MODEL,
        "input": [{"role": "user", "content": "Is it? Ünïcödé"}],
        "instructions": "",
        "stream": True,
        "store": False,
        "max_output_tokens": 10,
        "temperature": 0.0,
    }


def test_the_pinned_row_keeps_the_shipped_limits() -> None:
    pinned = PinnedOpenAI.Config().make()
    [row] = pinned.models.rows
    assert row.model_id == "gpt-omni-4.0"
    assert row.wire_model_id == "gpt-4o-2024-08-06"
    assert row.limits.max_request_tokens > 0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
