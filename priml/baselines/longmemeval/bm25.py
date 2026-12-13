"""Okapi BM25 scores as ``rank_bm25.BM25Okapi`` 0.2.2 computes them.

A port of ``BM25.__init__``/``_initialize``, ``BM25Okapi._calc_idf`` and
``BM25Okapi.get_scores`` of rank_bm25 0.2.2 (https://github.com/dorianbrown/rank_bm25,
Apache-2.0), the version LongMemEval pins (``requirements-full.txt`` of
xiaowu0162/LongMemEval at 9e0b455f4ef0e2ab8f2e582289761153549043fc, MIT).
The arithmetic is the library's, operation for operation: inverse document
frequencies summed in Python floats in first-seen order, negative ones raised
to ``epsilon`` times their mean, and each query word's term added to a
float64 NumPy vector. NumPy stays because each ufunc rounds once per element
on every host; only the tie order of NumPy's ``argsort`` does not, which
``introsort`` takes over.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def okapi_scores(
    documents: Sequence[Sequence[str]],
    query: Sequence[str],
    *,
    k1: float,
    b: float,
    epsilon: float,
) -> NDArray[np.float64]:
    """Score every document against ``query``.

    Args:
      documents: Each document's words.
      query: The query's words; a repeated word counts each time.
      k1: Term-frequency saturation.
      b: Length normalization.
      epsilon: Floor of a negative inverse document frequency, as a fraction
        of the mean.

    Returns:
      scores: One float64 score per document.

    """
    frequencies: list[dict[str, int]] = []
    found: dict[str, int] = {}
    words = 0
    for document in documents:
        words += len(document)
        counts: dict[str, int] = {}
        for word in document:
            counts[word] = counts.get(word, 0) + 1
        frequencies.append(counts)
        for word in counts:
            found[word] = found.get(word, 0) + 1
    average_length = words / len(documents)
    idf = _inverse_frequencies(found, size=len(documents), epsilon=epsilon)
    score = np.zeros(len(documents))
    lengths = np.array([len(document) for document in documents])
    for word in query:
        count = np.array([counts.get(word) or 0 for counts in frequencies])
        score += (idf.get(word) or 0) * (
            count * (k1 + 1) / (count + k1 * (1 - b + b * lengths / average_length))
        )
    return score


def _inverse_frequencies(
    found: dict[str, int],
    *,
    size: int,
    epsilon: float,
) -> dict[str, float]:
    """``BM25Okapi._calc_idf``: each word's IDF, negatives floored at the mean's share."""
    idf: dict[str, float] = {}
    total = 0.0
    negative: list[str] = []
    for word, frequency in found.items():
        value = math.log(size - frequency + 0.5) - math.log(frequency + 0.5)
        idf[word] = value
        total += value
        if value < 0:
            negative.append(word)
    floor = epsilon * (total / len(idf))
    for word in negative:
        idf[word] = floor
    return idf
