"""The BM25 port against ``rank_bm25.BM25Okapi`` 0.2.2.

Every expected score was printed (``float.hex``) by rank_bm25 0.2.2 under
NumPy 1.26.3 in the reference environment.
"""

from __future__ import annotations

from typing import Final, cast

import pytest

from priml.baselines.longmemeval.bm25 import okapi_scores


PLAIN: Final = [
    "the cat sat",
    "the dog ran far",
    "a cat and a cat",
    "",
    "dogs and cats",
]


@pytest.mark.parametrize(
    ("documents", "query", "constants", "expected"),
    [
        (
            PLAIN,
            "the cat",
            (1.5, 0.75, 0.25),
            [
                "0x1.6284b5e1f4904p-1",
                "0x1.35b4a78564c03p-2",
                "0x1.a0d80c8ae38d1p-2",
                "0x0.0p+0",
                "0x0.0p+0",
            ],
        ),
        (
            ["a b", "a c", "a d", "e"],
            "a e e zz",
            (1.5, 0.75, 0.25),
            ["0x1.e922a8c3c26cep-4"] * 3 + ["0x1.0cbc6323cfd27p+1"],
        ),
        (["x y", "x y", "x y"], "x", (1.5, 0.75, 0.25), ["-0x1.f2272ae325a58p-2"] * 3),
        (
            [*PLAIN, "a a a"],
            "a cat",
            (1.2, 0.5, 0.5),
            [
                "0x1.3154599d72206p-1",
                "0x0.0p+0",
                "0x1.7547fa17d8400p+0",
                "0x0.0p+0",
                "0x0.0p+0",
                "0x1.dc7fc22822976p-1",
            ],
        ),
        (
            ["a b", "a c", "d", "e"],
            "a d",
            (1.5, 0.75, 0.25),
            ["0x0.0p+0", "0x0.0p+0", "0x1.fe5f52dee7310p-1", "0x0.0p+0"],
        ),
    ],
    ids=["plain", "negative-idf", "every-idf-negative", "constants", "zero-idf"],
)
def test_scores_match_rank_bm25(
    documents: list[str],
    query: str,
    constants: tuple[float, float, float],
    expected: list[str],
) -> None:
    k1, b, epsilon = constants
    scores = okapi_scores(
        [document.split(" ") for document in documents],
        query.split(" "),
        k1=k1,
        b=b,
        epsilon=epsilon,
    )
    assert scores.dtype.name == "float64"
    hexes = [float(score).hex() for score in cast("list[float]", scores.tolist())]
    assert hexes == expected


def test_an_empty_corpus_divides_by_zero_as_the_library_does() -> None:
    with pytest.raises(ZeroDivisionError):
        okapi_scores([], ["a"], k1=1.5, b=0.75, epsilon=0.25)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
