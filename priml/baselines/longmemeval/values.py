"""The memory index of one question: its sessions or user turns as keyed values.

Ports ``process_item_flat_index`` and the corpus assembly of
``batch_get_retrieved_context_and_eval`` (``src/retrieval/run_retrieval.py``
lines 202-272 of xiaowu0162/LongMemEval at
9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT). Only user messages are
indexed. An item's id is its session id (``Sessions``) or ``<session id>_<turn
number>`` (``Turns``); an evidence session's item that holds no user evidence
has ``answer`` renamed ``noans``, so the evidence items are exactly the ids
containing ``answer``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from configgle import Fig

from priml.baselines.longmemeval.metric import (
    RetrievalScores,
    evaluate_retrieval,
    evaluate_retrieval_turn2session,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.baselines.longmemeval.data import Instance, Turn


@dataclass(frozen=True, slots=True, kw_only=True)
class Corpus:
    """A question's indexed items, in history order."""

    texts: list[str]
    """Each item's text: the key a retriever matches."""

    ids: list[str]
    """Each item's id."""

    timestamps: list[str]
    """Each item's session date."""

    @property
    def correct(self) -> set[str]:
        """The evidence items' ids."""
        return {doc_id for doc_id in self.ids if "answer" in doc_id}


class Values(Protocol):
    """How a session becomes indexed items, and how their ranking is scored."""

    def index(self, session: list[Turn], *, session_id: str, timestamp: str) -> Corpus:
        """Return one session's items."""
        ...

    def scores(
        self,
        rankings: Sequence[int],
        corpus: Corpus,
        k: int,
    ) -> dict[str, RetrievalScores]:
        """Score a ranking of the corpus at ``k``, per metric level."""
        ...


class Sessions:
    """Each session is one item: its user messages joined by spaces."""

    class Config(Fig["Sessions"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config

    def index(self, session: list[Turn], *, session_id: str, timestamp: str) -> Corpus:
        """Return the session as one item.

        Args:
          session: Its turns.
          session_id: Its id.
          timestamp: Its date.

        Returns:
          corpus: One item; an evidence session with no user evidence is
            ``noans``.

        """
        users = [turn for turn in session if turn["role"] == "user"]
        text = " ".join(turn["content"] for turn in users)
        doc_id = session_id
        if "answer" in session_id:
            # Every label is read before any is tested, so a missing one raises
            # even after a turn with evidence, as the reference's list does.
            labels = [_has_answer(turn) for turn in users]
            if not any(labels):
                doc_id = session_id.replace("answer", "noans")
        return Corpus(texts=[text], ids=[doc_id], timestamps=[timestamp])

    def scores(
        self,
        rankings: Sequence[int],
        corpus: Corpus,
        k: int,
    ) -> dict[str, RetrievalScores]:
        """Score the sessions' ranking at ``k``.

        Args:
          rankings: Item indices, best first.
          corpus: The items.
          k: The cutoff.

        Returns:
          scores: Session-level scores.

        """
        return {"session": evaluate_retrieval(rankings, corpus.correct, corpus.ids, k)}


class Turns:
    """Each user message is one item."""

    class Config(Fig["Turns"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config

    def index(self, session: list[Turn], *, session_id: str, timestamp: str) -> Corpus:
        """Return the session's user messages as items.

        Args:
          session: Its turns.
          session_id: Its id.
          timestamp: Its date.

        Returns:
          corpus: One item per user message, numbered by its place among all
            the session's turns from 1; in an evidence session a turn
            without evidence is ``noans``.

        Raises:
          ValueError: An evidence session's user turn names no evidence label,
            or renaming leaves ``answer`` in its id (the reference asserts both).

        """
        texts: list[str] = []
        ids: list[str] = []
        for number, turn in enumerate(session, start=1):
            if turn["role"] != "user":
                continue
            texts.append(turn["content"])
            doc_id = f"{session_id}_{number}"
            if "answer" in session_id and not _has_answer(turn):
                doc_id = doc_id.replace("answer", "noans")
                if "answer" in doc_id:
                    raise ValueError(f"Renaming left 'answer' in {doc_id!r}.")
            ids.append(doc_id)
        return Corpus(texts=texts, ids=ids, timestamps=[timestamp] * len(texts))

    def scores(
        self,
        rankings: Sequence[int],
        corpus: Corpus,
        k: int,
    ) -> dict[str, RetrievalScores]:
        """Score the turns' ranking at ``k``, and at session level.

        Args:
          rankings: Item indices, best first.
          corpus: The items.
          k: The cutoff.

        Returns:
          scores: Turn-level scores, and session-level ones over the top ``k``
            distinct sessions.

        """
        return {
            "turn": evaluate_retrieval(rankings, corpus.correct, corpus.ids, k),
            "session": evaluate_retrieval_turn2session(
                rankings,
                corpus.correct,
                corpus.ids,
                k,
            ),
        }


def corpus(instance: Instance, values: Values) -> Corpus:
    """Index every session of ``instance``, in history order.

    Args:
      instance: The question.
      values: How a session becomes items.

    Returns:
      corpus: Every session's items, concatenated.

    """
    texts: list[str] = []
    ids: list[str] = []
    timestamps: list[str] = []
    for session_id, session, timestamp in zip(
        instance["haystack_session_ids"],
        instance["haystack_sessions"],
        instance["haystack_dates"],
        strict=False,
    ):
        items = values.index(session, session_id=session_id, timestamp=timestamp)
        texts += items.texts
        ids += items.ids
        timestamps += items.timestamps
    return Corpus(texts=texts, ids=ids, timestamps=timestamps)


def _has_answer(turn: Turn) -> bool:
    """Return a turn's evidence label, which an evidence session's user turns carry."""
    if "has_answer" not in turn:
        raise ValueError(f"An evidence session's user turn has no label: {turn!r}.")
    return turn["has_answer"]
