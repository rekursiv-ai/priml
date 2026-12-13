"""Retrievers: rank a question's indexed items for its question.

Ports the ``flat-bm25`` and ``oracle`` branches of ``run_retrieval.py``
(``DenseRetrievalMaster.run_flat_retrieval`` lines 106-111 and
``batch_get_retrieved_context_and_eval`` lines 278-285 of
xiaowu0162/LongMemEval at 9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT).
The dense retrievers (Contriever, Stella, gte-Qwen2) need model weights and
are not ported; any of them fits the ``Retriever`` slot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

from configgle import Fig

from priml.baselines.longmemeval.bm25 import okapi_scores
from priml.baselines.longmemeval.introsort import argsort


if TYPE_CHECKING:
    from priml.baselines.longmemeval.values import Corpus


class Retriever(Protocol):
    """Orders a corpus for a query."""

    def rank(self, query: str, corpus: Corpus) -> list[int]:
        """Return every item's index, best first."""
        ...


class Bm25:
    """``rank_bm25.BM25Okapi`` over words split on single spaces."""

    class Config(Fig["Bm25"]):
        """BM25Okapi's constants, at the library defaults LongMemEval runs with."""

        k1: float = 1.5
        """Term-frequency saturation."""

        b: float = 0.75
        """Length normalization."""

        epsilon: float = 0.25
        """Floor of a negative IDF, as a fraction of the mean IDF."""

    def __init__(self, config: Config) -> None:
        self.k1 = config.k1
        self.b = config.b
        self.epsilon = config.epsilon

    def rank(self, query: str, corpus: Corpus) -> list[int]:
        """Rank by descending score, ties as ``np.argsort(scores)[::-1]`` leaves them.

        Args:
          query: The question.
          corpus: The items; each text is split on ``" "``.

        Returns:
          ranking: Every item's index, best first.

        """
        scores = okapi_scores(
            [text.split(" ") for text in corpus.texts],
            query.split(" "),
            k1=self.k1,
            b=self.b,
            epsilon=self.epsilon,
        )
        return argsort(cast(list[float], scores.tolist()))[::-1]


class Oracle:
    """Evidence items first, then the rest, each in corpus order."""

    class Config(Fig["Oracle"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config

    def rank(self, query: str, corpus: Corpus) -> list[int]:
        """Rank the evidence first.

        Args:
          query: Unused; the oracle reads the labels.
          corpus: The items.

        Returns:
          ranking: Evidence indices in order, then the others in order.

        """
        del query
        correct = corpus.correct
        hits = [i for i, doc_id in enumerate(corpus.ids) if doc_id in correct]
        misses = [i for i, doc_id in enumerate(corpus.ids) if doc_id not in correct]
        return hits + misses
