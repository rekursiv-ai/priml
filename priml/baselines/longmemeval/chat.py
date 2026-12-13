"""A judge or reader that sends the ported request through any sagent provider.

``SagentChat`` fills ``Benchmark.Config.judge`` and ``ReaderPrompt.Config.reader``:
it turns the ``ChatRequest`` that ``judge_request`` or ``ReaderPrompt.request``
ports into a sagent ``Request`` (the one user message, the token cap) and
returns the reply's text. Which provider serves it, and how, is the
``catalog`` slot: ``PinnedOpenAI`` by default, the authors' judge
``gpt-4o-2024-08-06``, greedy; ``PartialConfig(ModelCatalog)`` for any provider
sagent offers.

Three fields of a ``ChatRequest`` do not travel, since a sagent ``Request``
carries none of them:

- ``model``: the reference's model name; ``Config.model`` names the model asked.
- ``temperature``: the provider's own. ``PinnedOpenAI``'s sends 0, the
  reference's; every other provider sends what its class sets.
- ``n``: one completion only; another count raises.

OpenAI is reached over its Responses API, where the reference called Chat
Completions; the prompt, token cap, and temperature are the same.
"""

from __future__ import annotations

from dataclasses import field, replace
from typing import TYPE_CHECKING, ClassVar, Protocol

import asyncio

from configgle import Fig, Makeable
from sagent.journal.types import AssistantMessage, UserMessage
from sagent.model.types import Request, Response
from sagent.providers.catalog import ModelCatalog
from sagent.providers.openai.api import OpenAI
from sagent.providers.table import ModelTable


if TYPE_CHECKING:
    from sagent.providers.types import ProviderResources

    from priml.baselines.longmemeval.judge import ChatRequest


class Catalogs(Protocol):
    """Opens a fresh catalog of providers."""

    def __call__(self) -> ModelCatalog:
        """Return a catalog, unopened; the caller closes it."""
        ...


class GreedyOpenAI(OpenAI):
    """OpenAI's API, sampling at temperature 0, as ``evaluate_qa.py`` asks."""

    temperature: ClassVar[float | None] = 0.0


class PinnedOpenAI:
    """A catalog whose ``openai`` serves one dated GPT-4o snapshot, greedily.

    sagent ships ``gpt-4o`` as an alias that OpenAI moves to newer snapshots;
    the pinned row keeps the shipped row's limits and prices and asks for the
    snapshot by its dated id.
    """

    class Config(Fig["PinnedOpenAI"]):
        """The snapshot and the shipped row it borrows."""

        snapshot: str = "gpt-4o-2024-08-06"
        """The dated model id sent to OpenAI."""

        row: str = "gpt-omni-4.0"
        """The shipped OpenAI row whose limits and prices the snapshot keeps."""

    def __init__(self, config: Config) -> None:
        self.models = ModelTable(
            rows=(replace(OpenAI.models()[config.row], wire_model_id=config.snapshot),),
        )

    def __call__(self) -> ModelCatalog:
        """Return a catalog serving the snapshot as provider ``openai``."""
        return ModelCatalog(factories={"openai": self._provider})

    def _provider(self, *, name: str, resources: ProviderResources) -> GreedyOpenAI:
        """Build the provider, serving only the pinned row."""
        return GreedyOpenAI(name=name, resources=resources, models=self.models)


class SagentChat:
    """Answers a ``ChatRequest`` with one sagent model call."""

    class Config(Fig["SagentChat"]):
        """The model asked, and the providers serving it."""

        provider: str = "openai"
        """The provider, as the catalog names it."""

        model: str = "gpt-4o-2024-08-06"
        """The model, as the provider names it."""

        catalog: Makeable[Catalogs] = field(default_factory=PinnedOpenAI.Config)
        """Opens the providers; each call opens and closes one."""

    def __init__(self, config: Config) -> None:
        self.provider = config.provider
        self.model = config.model
        self.catalog = config.catalog.make()

    def __call__(self, request: ChatRequest) -> str:
        """Send ``request`` and return the reply's text.

        Args:
          request: The ported request.

        Returns:
          text: Every assistant message of the reply, joined.

        """
        return asyncio.run(self._ask(sagent_request(request)))

    async def _ask(self, request: Request) -> str:
        """Stream one reply in a fresh catalog."""
        async with self.catalog() as catalog:
            async for event in catalog[self.provider][self.model].stream(request):
                if isinstance(event, Response):
                    return reply_text(event)
        raise RuntimeError("The model's stream ended without a response.")


def sagent_request(chat: ChatRequest) -> Request:
    """Return the sagent request asking what ``chat`` asks.

    Args:
      chat: The ported request: one user message, one completion.

    Returns:
      request: The message as the only record, capped at ``max_tokens``.

    Raises:
      ValueError: ``chat`` asks for other than one completion of one user
        message.

    """
    roles = [message["role"] for message in chat["messages"]]
    if chat["n"] != 1 or roles != ["user"]:
        raise ValueError(
            f"One completion of one user message only; asked for {chat['n']} of {roles}.",
        )
    return Request(
        records=(UserMessage(content=chat["messages"][0]["content"]),),
        max_response_tokens=chat["max_tokens"],
    )


def reply_text(response: Response) -> str:
    """Return the text of every assistant message in ``response``, joined."""
    return "".join(
        record.content or ""
        for record in response.records
        if isinstance(record, AssistantMessage)
    )
