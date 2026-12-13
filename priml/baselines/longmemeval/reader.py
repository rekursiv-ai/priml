"""The reader's prompt: history chunks chosen, cleaned, dated, framed, and asked.

A port of ``prepare_prompt`` and the requests of ``src/generation/
run_generation.py`` (xiaowu0162/LongMemEval at
9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT), for its default key setting
(``--merge_key_expansion_into_value none``). The merged and replaced key
expansions read LLM-written caches the authors distribute separately and are
not ported.

Four reference behaviours are kept because they change the text:

- ``has_answer`` is dropped from the turns of a session or round chunk, but a
  single-turn chunk (``orig-turn``, ``oracle-turn``) keeps it: the reference
  iterates the turn dict's keys there and finds no dict to clean.
- ``orig-*`` keeps the LAST ``topk_context`` chunks, so 0 keeps all of them;
  the others keep the first ones.
- A retrieved turn becomes its round: the turn and the one after it.
- Chunks are sorted by date, stably, after the cut.

The reader and the history's token budget belong to the reader model, which is
not chosen here: both are slots, empty by default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, Protocol

from configgle import Fig, Makeable
from treekle import json_dumps


if TYPE_CHECKING:
    from collections.abc import Sequence

    import tiktoken

    from priml.baselines.longmemeval.data import Instance, Turn
    from priml.baselines.longmemeval.judge import ChatRequest
else:
    from wrapt import lazy_import

    tiktoken = lazy_import("tiktoken")


type ChunkSource = Literal[
    "orig-session",
    "orig-turn",
    "oracle-session",
    "oracle-turn",
    "flat-session",
    "flat-turn",
    "no-retrieval",
]
"""``run_generation.py``'s ``--retriever_type``: where chunks come from, and their unit."""

type Chunk = list[Turn] | Turn | dict[str, str]
"""A session, a round (both lists of turns), a single turn, or a reading note."""

_ANSWER_COT: Final = (
    "I will give you several history chats between you and a user. Please answer "
    "the question based on the relevant chat history. Answer the question step by "
    "step: first extract all the relevant information, and then reason over the "
    "information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: "
    "{}\nQuestion: {}\nAnswer (step by step):"
)
_ANSWER: Final = (
    "I will give you several history chats between you and a user. Please answer "
    "the question based on the relevant chat history.\n\n\nHistory Chats:\n\n{}\n\n"
    "Current Date: {}\nQuestion: {}\nAnswer:"
)
NOTE_PROMPT: Final = (
    "I will give you a chat history between you and a user, as well as a question "
    "from the user. Write reading notes to extract all the relevant user "
    "information relevant to answering the answer. If no relevant information is "
    'found, just output "empty". \n\n\nChat History:\nSession Date: {}\nSession '
    "Content:\n{}\n\nQuestion Date: {}\nQuestion: {}\nExtracted note (information "
    "relevant to answering the question):"
)
"""Chain-of-Note's separate extraction prompt (``--con true``)."""


class Truncation(Protocol):
    """Fits a history string to the reader's token budget."""

    def __call__(self, history: str) -> str:
        """Return ``history``, cut to the budget when it exceeds it."""
        ...


class Reader(Protocol):
    """Answers a reader request with the model's text."""

    def __call__(self, request: ChatRequest) -> str:
        """Return the completion's message content."""
        ...


class Encoding(Protocol):
    """A tiktoken-style encoding."""

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        """Return the tokens of ``text``."""
        ...

    def decode(self, tokens: list[int]) -> str:
        """Return the text of ``tokens``."""
        ...


class Tiktoken:
    """A tiktoken encoding, by name."""

    class Config(Fig["Tiktoken"]):
        """The encoding."""

        name: str = "o200k_base"
        """What ``tiktoken.get_encoding`` loads; ``run_generation.py`` counts GPT
        readers' history in ``o200k_base``."""

    def __init__(self, config: Config) -> None:
        self.encoding = tiktoken.get_encoding(config.name)

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        """Return the tokens of ``text``, ``allowed_special`` read as special."""
        return self.encoding.encode(text, allowed_special=allowed_special)

    def decode(self, tokens: list[int]) -> str:
        """Return the text of ``tokens``."""
        return self.encoding.decode(tokens)


class EncodingBudget:
    """``run_generation.py``'s ``openai`` truncation: keep the first tokens."""

    class Config(Fig["EncodingBudget"]):
        """The budget and the encoding counting it."""

        max_tokens: int = 0
        """Tokens the history may take: the model's length, less 1,000 and the
        generation budget."""

        encoding: Makeable[Encoding] | None = None
        """The reader's encoding; required, and supplied with the reader."""

    def __init__(self, config: Config) -> None:
        if config.encoding is None:
            raise ValueError("EncodingBudget needs the reader's encoding.")
        self.encoding = config.encoding.make()
        self.max_tokens = config.max_tokens

    def __call__(self, history: str) -> str:
        """Decode the first ``max_tokens`` tokens when there are more.

        Args:
          history: The history string.

        Returns:
          history: Unchanged, or its first ``max_tokens`` tokens decoded.

        """
        tokens = self.encoding.encode(history, allowed_special={"<|endoftext|>"})
        if len(tokens) > self.max_tokens:
            return self.encoding.decode(tokens[: self.max_tokens])
        return history


class ReaderPrompt:
    """Builds the reader's prompt for one question."""

    class Config(Fig["ReaderPrompt"]):
        """``run_generation.py``'s reading flags."""

        chunks: ChunkSource = "orig-session"
        """Where chunks come from: the full history, the evidence, or a ranking."""

        topk_context: int = 50
        """Chunks kept: the last ones of a full history, else the first."""

        history_format: Literal["json", "nl"] = "json"
        """Chunks as JSON text (the reference's ``json.dumps``) or as ``role: content``
        lines."""

        useronly: bool = False
        """Keep only user turns."""

        cot: bool = True
        """Ask for step-by-step reading (``con``): the template and an 800-token
        answer instead of 500."""

        notes: Makeable[Reader] | None = None
        """When set, replace each chunk by this reader's note on it first
        (``con-separate``)."""

        truncation: Makeable[Truncation] | None = None
        """The reader's token budget for the history; None keeps it whole."""

        reader: Makeable[Reader] | None = None
        """The reader model; None builds prompts without answering."""

        model: str = ""
        """The reader model's name, sent in every request."""

        answer_tokens: int = 800
        """Longest answer: the reference's 800 with ``cot``, 500 without."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.notes = None if config.notes is None else config.notes.make()
        self.truncation = (
            None if config.truncation is None else config.truncation.make()
        )
        self.reader = None if config.reader is None else config.reader.make()

    def prompt(self, instance: Instance, ranked_ids: Sequence[str] = ()) -> str:
        """Return the reader prompt.

        Args:
          instance: The question and its history.
          ranked_ids: Retrieved item ids, best first, for ``flat-*``.

        Returns:
          prompt: The filled answer template.

        Raises:
          ValueError: No chunk survived for a setting that needs one.

        """
        config = self.config
        if config.chunks == "no-retrieval":
            return instance["question"] + ("Answer step by step." if config.cot else "")
        chunks = self._chunks(instance, ranked_ids)
        notes = self.notes
        if notes is not None:
            chunks = [
                (date, {"session_summary": self._note(notes, date, chunk, instance)})
                for date, chunk in chunks
            ]
        chunks.sort(key=_date)
        history = "".join(
            f"\n### Session {number}:\nSession Date: {date}\nSession Content:\n{self._format(chunk)}\n"
            for number, (date, chunk) in enumerate(chunks, start=1)
        )
        if not history:
            raise ValueError(f"No history for {instance['question_id']}.")
        if self.truncation is not None:
            history = self.truncation(history)
        template = _ANSWER_COT if config.cot else _ANSWER
        return template.format(history, instance["question_date"], instance["question"])

    def request(self, prompt: str, *, max_tokens: int) -> ChatRequest:
        """Return the reader request for ``prompt``: greedy, one completion.

        Args:
          prompt: The prompt.
          max_tokens: Longest completion.

        Returns:
          request: The call's keyword arguments.

        """
        return {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            "n": 1,
            "temperature": 0,
            "max_tokens": max_tokens,
        }

    def answer(self, prompt: str) -> str:
        """Ask the reader.

        Args:
          prompt: The reader prompt.

        Returns:
          hypothesis: The reader's answer.

        Raises:
          ValueError: No reader is configured.

        """
        if self.reader is None:
            raise ValueError("No reader is configured.")
        return self.reader(self.request(prompt, max_tokens=self.config.answer_tokens))

    def _chunks(
        self,
        instance: Instance,
        ranked_ids: Sequence[str],
    ) -> list[tuple[str, Chunk]]:
        """Choose the chunks, cut to ``topk_context``, labels cleaned from lists."""
        config = self.config
        source, unit = config.chunks.rsplit("-", 1)
        if source == "flat":
            chunks = (
                _rounds(instance, ranked_ids, useronly=config.useronly)
                if unit == "turn"
                else _sessions(instance, ranked_ids, useronly=config.useronly)
            )
        else:
            chunks = _history(instance, unit=unit, useronly=config.useronly)
        kept = (
            chunks[-config.topk_context :]
            if source == "orig"
            else chunks[: config.topk_context]
        )
        return [(date, _without_labels(chunk)) for date, chunk in kept]

    def _note(self, notes: Reader, date: str, chunk: Chunk, instance: Instance) -> str:
        """Ask the note reader for one chunk's reading note."""
        prompt = NOTE_PROMPT.format(
            date,
            json_dumps(chunk),
            instance["question_date"],
            instance["question"],
        )
        return notes(self.request(prompt, max_tokens=500)).strip()

    def _format(self, chunk: Chunk) -> str:
        """One chunk as ``json`` or ``nl`` text."""
        if self.config.history_format == "json":
            return "\n" + json_dumps(chunk)
        if isinstance(chunk, list):
            return "".join(
                "\n\n{}: {}".format(turn["role"], turn["content"].strip())
                for turn in chunk
            )
        return "{}: {}".format(chunk["role"], chunk["content"].strip())


def _date(chunk: tuple[str, Chunk]) -> str:
    """Return the sort key: a chunk's date."""
    return chunk[0]


def _history(
    instance: Instance,
    *,
    unit: str,
    useronly: bool,
) -> list[tuple[str, Chunk]]:
    """Every session (``unit`` session) or every turn, in history order."""
    chunks: list[tuple[str, Chunk]] = []
    for date, session in zip(
        instance["haystack_dates"],
        instance["haystack_sessions"],
        strict=False,
    ):
        turns = (
            [turn for turn in session if turn["role"] == "user"]
            if useronly
            else session
        )
        if unit == "session":
            chunks.append((date, turns))
        else:
            chunks += [(date, turn) for turn in turns]
    return chunks


def _sessions(
    instance: Instance,
    ranked_ids: Sequence[str],
    *,
    useronly: bool,
) -> list[tuple[str, Chunk]]:
    """Each retrieved session, in rank order."""
    dates, entries = _lookup(instance)
    chunks: list[tuple[str, Chunk]] = []
    for doc_id in ranked_ids:
        key = doc_id.replace("noans_", "answer_")
        entry = entries[key]
        if isinstance(entry, list):
            entry = (
                [turn for turn in entry if turn["role"] == "user"]
                if useronly
                else entry
            )
        elif useronly:
            raise TypeError(f"{key!r} names a turn, whose keys have no 'role'.")
        chunks.append((dates[key], entry))
    return chunks


# An id naming no session, or a turn past the session's end, is skipped, as the
# reference's ``try``/``except`` skips it; Python's negative indexing is kept, so turn 0
# reads the session's last turn.
def _rounds(
    instance: Instance,
    ranked_ids: Sequence[str],
    *,
    useronly: bool,
) -> list[tuple[str, Chunk]]:
    """Return each retrieved turn with the turn after it, in rank order."""
    dates, entries = _lookup(instance)
    chunks: list[tuple[str, Chunk]] = []
    for doc_id in ranked_ids:
        parts = doc_id.replace("noans_", "answer_").split("_")
        session_id, index = "_".join(parts[:-1]), int(parts[-1]) - 1
        session = entries.get(session_id)
        if (
            not isinstance(session, list)
            or index < -len(session)
            or index >= len(session)
        ):
            continue
        rounds = [session[index]]
        if index + 1 < len(session):
            rounds.append(session[index + 1])
        chunks.append((dates[session_id], rounds))
    if useronly and chunks:
        raise TypeError("The reference indexes a round list by 'role'.")
    return chunks


def _lookup(instance: Instance) -> tuple[dict[str, str], dict[str, list[Turn] | Turn]]:
    """``corpusid2date`` and ``corpusid2entry``: sessions and ``<id>_<n>`` turns."""
    dates: dict[str, str] = {}
    entries: dict[str, list[Turn] | Turn] = {}
    for date, session_id, session in zip(
        instance["haystack_dates"],
        instance["haystack_session_ids"],
        instance["haystack_sessions"],
        strict=False,
    ):
        dates[session_id] = date
        entries[session_id] = session
        for number, turn in enumerate(session, start=1):
            dates[f"{session_id}_{number}"] = date
            entries[f"{session_id}_{number}"] = turn
    return dates, entries


def _without_labels(chunk: Chunk) -> Chunk:
    """Drop ``has_answer`` from a list chunk's turns; return other chunks unchanged."""
    if not isinstance(chunk, list):
        return chunk
    return [{"role": turn["role"], "content": turn["content"]} for turn in chunk]
