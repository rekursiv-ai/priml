from __future__ import annotations

from priml.baselines.longmemeval.retrieval import Bm25, Oracle
from priml.baselines.longmemeval.values import Corpus


def _corpus(texts: list[str], ids: list[str]) -> Corpus:
    return Corpus(texts=texts, ids=ids, timestamps=["d"] * len(texts))


def test_bm25_ranks_as_reversed_numpy_argsort() -> None:
    texts = ["the cat sat", "the dog ran far", "a cat and a cat", "", "dogs and cats"]
    ranker = Bm25.Config().make()
    # rank_bm25 0.2.2 then np.argsort(...)[::-1] (NumPy 1.26.3, portable path);
    # the two zero scores stay in their reversed tie order.
    assert ranker.rank("the cat", _corpus(texts, list("abcde"))) == [0, 2, 1, 4, 3]


def test_bm25_splits_on_single_spaces_so_empty_words_count() -> None:
    texts = ["a b", "a  b", "c d", "e f"]
    ranker = Bm25.Config().make()
    # Measured with rank_bm25 0.2.2: the empty word between two spaces is a word.
    assert ranker.rank("b  e", _corpus(texts, list("abcd"))) == [3, 1, 2, 0]


def test_bm25_reads_its_constants() -> None:
    texts = ["the cat sat", "the dog ran far", "a cat and a cat", "", "dogs and cats"]
    config = Bm25.Config()
    config.k1 = 1.2
    config.b = 0.5
    config.epsilon = 0.5
    ranker = config.make()
    assert (ranker.k1, ranker.b, ranker.epsilon) == (1.2, 0.5, 0.5)
    corpus = _corpus([*texts, "a a a"], list("abcdef"))
    assert ranker.rank("a cat", corpus) == [2, 5, 0, 4, 3, 1]


def test_oracle_puts_evidence_first_in_corpus_order() -> None:
    ids = ["f_1", "answer_x_2", "noans_y", "answer_x_1", "f_2"]
    ranker = Oracle.Config().make()
    assert ranker.rank("ignored", _corpus(["t"] * 5, ids)) == [1, 3, 0, 2, 4]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
