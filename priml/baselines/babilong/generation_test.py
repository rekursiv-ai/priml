"""Tests for BABILong sample generation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import json
import re

import numpy as np
import pytest

from priml.baselines.babilong.babi import BabiTask
from priml.baselines.babilong.babi_test import TEXT
from priml.baselines.babilong.generation import (
    PROMPT_TOKENS,
    NoiseInjector,
    NumpyDraws,
    NumpyShuffle,
    SentenceSampler,
    generate_length,
)
from priml.baselines.babilong.tokenizer_test import byte_level_tokenizer
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from priml.baselines.babilong.tokenizer import Gpt2Tokenizer


BOOKS: Final = [
    "Alpha beta gamma. Delta epsilon. Zeta eta theta. Iota kappa. Lambda mu nu.",
    "",
    "Xi omicron pi. Rho sigma tau. Upsilon phi. Chi psi omega. Ab cd ef gh.",
]
"""Background books. One byte per token, so a sentence of ``n`` characters is
``n + 1`` tokens with its leading space: 18, 15, 16, 12, 14; none; 15, 15, 13,
15, 13."""

FACTS: Final = len(" Mary moved to the bathroom.") + len(" John went to the hallway.")
"""Tokens of the first bAbI sample's two facts: 28 and 26."""


def split_sentences(text: str) -> list[str]:
    """Cut text after each period and space, a stand-in for Punkt."""
    return [s for s in re.split(r"(?<=\.) ", text) if s]


class ScriptedDraws:
    """Draws answered from a script, each ``index`` taking its value modulo ``n``."""

    def __init__(self, values: Sequence[int], uniforms: Sequence[float] = ()) -> None:
        self.values = list(values)
        self.uniforms = list(uniforms)
        self.calls: list[tuple[str, int]] = []
        self.candidates: list[list[int]] = []

    def index(self, n: int) -> int:
        self.calls.append(("index", n))
        return self.values.pop(0) % n

    def indices(self, candidates: Sequence[int], k: int) -> list[int]:
        self.calls.append(("indices", len(candidates)))
        self.candidates.append(list(candidates))
        return [candidates[self.values.pop(0) % len(candidates)] for _ in range(k)]

    def uniform(self) -> float:
        self.calls.append(("uniform", 0))
        return self.uniforms.pop(0)


@pytest.fixture
def tokenizer(tmp_path: Path) -> Gpt2Tokenizer:
    return byte_level_tokenizer(tmp_path / "tokenizer.json")


@pytest.fixture
def task(tmp_path: Path) -> BabiTask:
    path = tmp_path / "qa1.txt"
    path.write_text(TEXT)
    return BabiTask(path)


def _in_order(tokenizer: Gpt2Tokenizer) -> SentenceSampler:
    return SentenceSampler(
        BOOKS,
        tokenizer=tokenizer,
        splitter=split_sentences,
        draws=None,
        min_sentence_len=None,
        max_sentence_len=None,
    )


def test_in_order_sentences_within_bounds_fill_the_size_exactly(
    tokenizer: Gpt2Tokenizer,
) -> None:
    sampler = SentenceSampler(
        BOOKS,
        tokenizer=tokenizer,
        splitter=split_sentences,
        draws=None,
        min_sentence_len=13,
        max_sentence_len=15,
    )
    # 18 is over the max, 15 at it; 16 over; 12 under the min; 14 fills 29 exactly.
    first = sampler.sample(29)
    assert [tokenizer.decode(s) for s in first] == [" Delta epsilon.", " Lambda mu nu."]
    assert sampler.sentences == []
    # The empty book splits into nothing; the third's first sentence is cut to 3.
    assert [tokenizer.decode(s) for s in sampler.sample(3)] == [" Xi"]
    assert sampler.sentences == [
        "Rho sigma tau.",
        "Upsilon phi.",
        "Chi psi omega.",
        "Ab cd ef gh.",
    ]
    assert sampler.book == 0


def test_a_drawn_stretch_is_ten_characters_a_token_less_its_edges(
    tokenizer: Gpt2Tokenizer,
) -> None:
    draws = ScriptedDraws([0, 1, 0])
    sampler = SentenceSampler(
        ["", "A b. " * 20],
        tokenizer=tokenizer,
        splitter=split_sentences,
        draws=draws,
        min_sentence_len=None,
        max_sentence_len=None,
    )
    # An empty drawn book draws no start. 50 characters are ten sentences; less
    # the first and the last, eight; one fills the size.
    assert [tokenizer.decode(s) for s in sampler.sample(5)] == [" A b."]
    assert draws.calls == [("index", 2), ("index", 2), ("index", 100)]
    assert sampler.sentences == ["A b."] * 7


def test_facts_go_before_their_sentence_or_at_the_end(
    task: BabiTask,
    tokenizer: Gpt2Tokenizer,
) -> None:
    draws = ScriptedDraws([-1, 1])
    injector = NoiseInjector(
        task,
        _in_order(tokenizer),
        tokenizer=tokenizer,
        draws=draws,
        sample_size=FACTS + 33,
        window=None,
    )
    assert injector.size == 2
    sample = injector[0]
    assert [tokenizer.decode(s) for s in sample["background"]] == [
        " Alpha beta gamma.",
        " Delta epsilon.",
    ]
    # Three slots; the draws pick the last and the second, sorted.
    assert draws.candidates == [[0, 1, 2]]
    assert sample["fact_positions"] == [1, 2]
    assert tokenizer.decode(sample["input_tokens"]) == (
        " Alpha beta gamma. Mary moved to the bathroom. Delta epsilon."
        " John went to the hallway."
    )
    assert tokenizer.decode(sample["question_tokens"]) == "Where is Mary? "
    assert tokenizer.decode(sample["target_tokens"]) == "bathroom"
    assert sample["references"] == ["Mary moved to the bathroom."]


@pytest.mark.parametrize(
    ("window", "candidates"),
    [
        # Sentences start at 0, 18, 33, 49, 61, 75, 90, 105, 118, 133 of 146 tokens.
        # From 33 inclusive to 159 - 54 = 105 exclusive.
        ((33.4 / 200, 159.4 / 200), [2, 3, 4, 5, 6]),
        # From 34: the sentence at 33 is out.
        ((34.4 / 200, 159.4 / 200), [3, 4, 5, 6]),
    ],
)
def test_a_window_bounds_where_facts_may_start(
    task: BabiTask,
    tokenizer: Gpt2Tokenizer,
    window: tuple[float, float],
    candidates: list[int],
) -> None:
    draws = ScriptedDraws([0, 0])
    injector = NoiseInjector(
        task,
        _in_order(tokenizer),
        tokenizer=tokenizer,
        draws=draws,
        sample_size=200,
        window=window,
    )
    assert injector[0]["fact_positions"] == [candidates[0]] * 2
    assert draws.candidates == [candidates]


def test_a_window_with_no_sentence_start_raises(
    task: BabiTask,
    tokenizer: Gpt2Tokenizer,
) -> None:
    narrow = NoiseInjector(
        task,
        _in_order(tokenizer),
        tokenizer=tokenizer,
        draws=ScriptedDraws([]),
        sample_size=200,
        window=(0.5, 0.6),
    )
    with pytest.raises(
        IndexError,
        match=r"specified place: \(0.5, 0.6\).Total fact length: 54, sentences length: ",
    ):
        narrow[0]


def test_mixed_sizes_draw_one_unless_the_chance_picks_the_largest(
    task: BabiTask,
    tokenizer: Gpt2Tokenizer,
) -> None:
    draws = ScriptedDraws([2, 0, 0, 0, 0], uniforms=[0.75, 0.5])
    injector = NoiseInjector(
        task,
        _in_order(tokenizer),
        tokenizer=tokenizer,
        draws=draws,
        sample_size={"sizes": [90, 120, 70], "largest_ratio": 0.5},
        window=None,
    )
    assert len(injector[0]["input_tokens"]) == 70
    # A draw equal to the ratio takes the largest.
    assert len(injector[0]["input_tokens"]) == 120
    assert [c[0] for c in draws.calls] == [
        "uniform",
        "index",
        "indices",
        "uniform",
        "indices",
    ]


@pytest.mark.parametrize(
    ("length", "limit"),
    [(PROMPT_TOKENS, None), (PROMPT_TOKENS + 1, 0), (PROMPT_TOKENS + 9, 1)],
)
def test_the_fact_limit_is_an_eighth_of_the_message(
    task: BabiTask,
    tokenizer: Gpt2Tokenizer,
    length: int,
    limit: int | None,
) -> None:
    limits: list[int | None] = []

    def limited(given: int | None) -> BabiTask:
        limits.append(given)
        return task

    generate_length(
        limited,
        BOOKS,
        length=length,
        num_samples=0,
        tokenizer=tokenizer,
        splitter=split_sentences,
        draws=NumpyDraws,
        shuffle=NumpyShuffle(np.random.RandomState(0)),
    )
    assert limits == [limit]
    assert type(limits[0]) is type(limit)


def test_generate_length_draws_in_shuffled_order_and_decodes_records(
    tmp_path: Path,
    tokenizer: Gpt2Tokenizer,
) -> None:
    path = tmp_path / "qa1.txt"
    path.write_text(TEXT * 2)
    samples, records = generate_length(
        lambda limit: BabiTask(path, max_n_facts=limit),
        BOOKS,
        length=PROMPT_TOKENS + 96,
        num_samples=2,
        tokenizer=tokenizer,
        splitter=split_sentences,
        draws=NumpyDraws,
        shuffle=NumpyShuffle(np.random.RandomState(0)),
        seed_noise=3,
    )
    order = list(range(5))
    np.random.RandomState(0).shuffle(order)
    task = BabiTask(path, max_n_facts=12)
    assert [s["question"] for s in samples] == [task[i]["question"] for i in order[:2]]
    assert [len(s["input_tokens"]) for s in samples] == [96, 96]
    assert records[0] == {
        "input": tokenizer.decode(samples[0]["input_tokens"]).strip(),
        "question": samples[0]["question"],
        "target": samples[0]["answer"],
    }


def test_generated_samples_match_the_golden(
    tmp_path: Path,
    tokenizer: Gpt2Tokenizer,
) -> None:
    """Every sample and record ``generate_length`` makes at 0k and at 396 tokens.

    Seeded NumPy draws stand for theirs; ``scripts/babilong_parity.py`` proves
    the same code equal to theirs at every length.
    """
    path = tmp_path / "qa1.txt"
    path.write_text(TEXT)
    rendered: dict[str, object] = {}
    # Spaces before punctuation and contractions, for the decode to clean up.
    # Long enough that a stretch cut back by 10 characters per missing token
    # (theirs at 0k) keeps sentences.
    # " Ok, done." is 10 tokens, kept at the minimum of 10; " Hi." is 4, skipped.
    long_book = (
        "Who goes there ? A friend , sir ! It 's late , is n't it . Ok, done. Hi. "
    ) * 400
    # Lengths are 96, 24, and 120 tokens after the 300 set aside for the prompt;
    # 24 keeps samples of at most 3 lines.
    for length, books in (
        (0, [long_book]),
        (396, BOOKS),
        (324, [long_book]),
        (420, [long_book]),
    ):
        samples, records = generate_length(
            lambda limit: BabiTask(path, max_n_facts=limit),
            books,
            length=length,
            num_samples=5,
            tokenizer=tokenizer,
            splitter=split_sentences,
            draws=NumpyDraws,
            shuffle=NumpyShuffle(np.random.RandomState(11)),
            seed_noise=5,
        )
        rendered[str(length)] = {"samples": samples, "records": records}
    assert_text_golden(
        test_file=__file__,
        name="generation",
        rendered=json.dumps(rendered, indent=1),
    )


def test_numpy_draws_are_the_generator_s_calls() -> None:
    draws = NumpyDraws(7)
    generator = np.random.default_rng(7)
    assert draws.index(10) == generator.choice(10)
    assert draws.indices([4, 5, 6], 3) == generator.choice([4, 5, 6], 3).tolist()
    assert draws.uniform() == float(generator.random())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
