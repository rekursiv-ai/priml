from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import json

from priml.baselines.ruler.data import PHI3_TEMPLATE, synthetic
from priml.baselines.ruler.freq_words import FreqWords, _Coder
from priml.baselines.ruler.generation import HfTokenizer, TokenCounter, stream
from priml.baselines.ruler.metrics import string_match_all
from priml.testing.golden import assert_text_golden, expect_golden_mismatch


if TYPE_CHECKING:
    import pytest


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def tokens() -> TokenCounter:
    tokenizer = HfTokenizer.Config()
    tokenizer.path = SMOKE / "tokenizer" / "tokenizer.json"
    return tokenizer.make()


class Probes:
    """The smoke tokenizer, recording each count it returns: the sizing's path."""

    def __init__(self) -> None:
        self.tokens = tokens()
        self.counts: list[int] = []

    def count(self, text: str) -> int:
        """Count ``text``'s tokens and record the count."""
        self.counts.append(self.tokens.count(text))
        return self.counts[-1]


class Scripted:
    """Token counts given in advance, one per call; each text's word count kept."""

    def __init__(self, counts: list[int]) -> None:
        self.counts = counts
        self.words: list[int] = []

    def count(self, text: str) -> int:
        """Return the next count, whatever ``text`` is."""
        self.words.append(len(text.split(" ")))
        return self.counts.pop(0)


def rendered(config: FreqWords.Config, *, seed: int = 42) -> str:
    """Two samples at 1024 tokens, one JSON line each, then the token counts asked."""
    probes = Probes()
    samples = config.make().generate(
        tokens=probes,
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=2,
        seed=seed,
    )
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    return "\n".join([*lines, json.dumps({"probes": probes.counts})])


def test_every_sample_matches_the_golden() -> None:
    """Pin OUR frequent-words samples, and the sizing's path, as text.

    Minted from this code after ``scripts/ruler_parity.py --smoke`` proved
    every field of every sample, and every draw count, equal to RULER's.
    """
    assert "fwe" in synthetic()  # codespell:ignore fwe
    assert_text_golden(
        test_file=__file__,
        name="fwe_1024",  # codespell:ignore fwe
        rendered=rendered(FreqWords.Config()),
    )


def test_the_golden_detects_another_seed() -> None:
    with expect_golden_mismatch("changed"):
        assert_text_golden(
            test_file=__file__,
            name="fwe_1024",  # codespell:ignore fwe
            rendered=rendered(FreqWords.Config(), seed=43),
        )


def test_a_given_vocabulary_size_is_used() -> None:
    config = FreqWords.Config()
    config.vocab_size = 3
    samples = config.make().generate(
        tokens=tokens(),
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=1,
        seed=42,
    )
    # Ranks 2 to 4 of three words: two answers.
    assert len(samples[0]["outputs"]) == 2


def test_the_default_vocabulary_is_a_word_per_50_budget_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """At 1,050 tokens less 50 reserved, 20 words; a 51-token rule gives 19."""
    sizes: list[tuple[int, int]] = []
    original = _Coder.input_output

    def spy(
        self: _Coder,
        max_len: int,
        *,
        vocab_size: int,
        num_words: int = -1,
    ) -> tuple[str, list[str], int]:
        sizes.append((max_len, vocab_size))
        return original(self, max_len, vocab_size=vocab_size, num_words=num_words)

    monkeypatch.setattr(_Coder, "input_output", spy)
    FreqWords.Config().make().generate(
        tokens=tokens(),
        model_template=PHI3_TEMPLATE,
        max_seq_length=1050,
        num_samples=1,
        seed=42,
    )
    assert sizes == [(1000, 20), (1000, 20)]


def test_the_task_is_scored_by_matching_all_references() -> None:
    assert FreqWords.Config().make().metric is string_match_all


def coder(
    config: FreqWords.Config,
    *,
    counter: TokenCounter | None = None,
    template: str = "{context}",
) -> _Coder:
    return _Coder(
        rng=stream(5),
        seed=42,
        tokens=counter or tokens(),
        template=template,
        config=config,
    )


def test_word_counts_follow_the_zeta_law_and_the_top_word_is_noise() -> None:
    text, answer, num_words = coder(FreqWords.Config()).input_output(
        400,
        vocab_size=8,
        num_words=200,
    )
    words = text.split(" ")
    # floor(200 k^-2 / zeta(2)) for k = 1..8: 121, 30, 13, 7, 4, 3, 2, 1.
    counts = sorted((words.count(w) for w in set(words)), reverse=True)
    assert counts == [121, 30, 13, 7, 4, 3, 2, 1]
    assert words.count("...") == 121
    assert [words.count(w) for w in answer] == [30, 13, 7]
    assert num_words == 200


def test_every_field_of_the_template_is_filled() -> None:
    text, _, _ = coder(FreqWords.Config(), template="{query}|{context}").input_output(
        400,
        vocab_size=8,
        num_words=200,
    )
    assert text.startswith("|")


def test_a_given_count_shrinks_only_while_the_text_exceeds_the_budget() -> None:
    """At exactly the budget the text fits; the step is 32 // 32 = 1 word."""
    fits = coder(FreqWords.Config(), counter=Scripted([32])).input_output(
        32,
        vocab_size=8,
        num_words=200,
    )
    assert fits[2] == 200
    counter = Scripted([33, 40, 32])
    shrunk = coder(FreqWords.Config(), counter=counter).input_output(
        32,
        vocab_size=8,
        num_words=200,
    )
    assert shrunk[2] == 198
    # Each count is of the text at its word count: 200 words floor to 181,
    # 199 and 198 to 180 (zeta law, as in the test above).
    assert counter.words == [181, 180, 180]


def test_a_count_of_one_is_given_and_zero_is_grown() -> None:
    given = coder(FreqWords.Config(), counter=Scripted([5])).input_output(
        32,
        vocab_size=8,
        num_words=1,
    )
    assert given[2] == 1
    # From 32 // 6 = 5 words, one at a time while under 32 tokens, then back one.
    grown = coder(FreqWords.Config(), counter=Scripted([10, 20, 32, 40])).input_output(
        32,
        vocab_size=8,
        num_words=0,
    )
    assert grown[2] == 6
    assert type(grown[2]) is int


def test_repeated_coded_words_are_redrawn_with_the_same_shape() -> None:
    """Two hundred two-letter words of 676 collide; each repeat is redrawn."""
    config = FreqWords.Config()
    config.coded_wordlen = 2
    text, _, _ = coder(config, counter=Scripted([0])).input_output(
        10,
        vocab_size=200,
        num_words=70_000,
    )
    words = set(text.split(" ")) - {"..."}
    assert len(words) == 199
    assert all(len(word) == 2 and word.isalpha() and word.islower() for word in words)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
