from __future__ import annotations

from typing import TYPE_CHECKING

import json

from treekle import ReadError

import pytest

from priml.baselines.ruler import common_words
from priml.baselines.ruler.common_words import CommonWords
from priml.baselines.ruler.data import PHI3_TEMPLATE, synthetic
from priml.baselines.ruler.generation import (
    HfTokenizer,
    TokenCounter,
    first_fitting,
    stream,
)
from priml.baselines.ruler.metrics import string_match_all
from priml.baselines.ruler.smoke import SMOKE, smoke_corpora
from priml.testing.golden import assert_text_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.fixture
def corpora(tmp_path: Path) -> Path:
    """Build the smoke corpora with their English word list."""
    return smoke_corpora(tmp_path / "smoke")


def config(corpora: Path) -> CommonWords.Config:
    cwe = CommonWords.Config()
    cwe.working_dir = corpora
    return cwe


def tokens() -> TokenCounter:
    tokenizer = HfTokenizer.Config()
    tokenizer.path = SMOKE / "tokenizer" / "tokenizer.json"
    return tokenizer.make()


class Probes:
    """The smoke tokenizer, recording each count it returns: the search's path."""

    def __init__(self) -> None:
        self.tokens = tokens()
        self.counts: list[int] = []

    def count(self, text: str) -> int:
        """Count ``text``'s tokens and record the count."""
        self.counts.append(self.tokens.count(text))
        return self.counts[-1]


class Returns:
    """A stand-in returning one value, whatever it is called with."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __call__(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return self.value


def rendered(corpora: Path, length: int, *, seed: int = 42) -> str:
    """Two samples at ``length``, one JSON line each, then the token counts asked."""
    probes = Probes()
    samples = (
        config(corpora)
        .make()
        .generate(
            tokens=probes,
            model_template=PHI3_TEMPLATE,
            max_seq_length=length,
            num_samples=2,
            seed=seed,
        )
    )
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    return "\n".join([*lines, json.dumps({"probes": probes.counts})])


# Below, at, and above 4096, where the repeats and the solved example change.
@pytest.mark.parametrize("golden", ["cwe_1024", "cwe_4096", "cwe_4200"])
def test_every_sample_matches_the_golden(
    golden: str,
    corpora: Path,
    regenerate_golden: bool,
) -> None:
    """Pin OUR cwe samples, and the search's path, as text.

    Minted from this code after ``scripts/ruler_parity.py --smoke`` proved
    every field of every sample, and every draw count, equal to RULER's.
    """
    task, length = golden.rsplit("_", 1)
    assert task in synthetic()
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=golden,
        rendered=rendered(corpora, int(length)),
    )


def test_the_golden_detects_another_seed(corpora: Path) -> None:
    with expect_golden_mismatch("changed"):
        assert_text_golden(
            regenerate=False,
            test_file=__file__,
            name="cwe_1024",
            rendered=rendered(corpora, 1024, seed=43),
        )


@pytest.mark.parametrize(("best", "first"), [(30, 30), (None, 10)])
def test_samples_start_at_the_best_size_or_the_step_and_shrink_by_ten(
    best: int | None,
    first: int,
    monkeypatch: pytest.MonkeyPatch,
    corpora: Path,
) -> None:
    calls: list[tuple[int, int]] = []

    def fitting(
        attempt: Callable[[int], tuple[tuple[str, list[str]], int]],
        *,
        size: int,
        incremental: int,
        budget: int,
    ) -> tuple[tuple[str, list[str]], int]:
        calls.append((size, incremental))
        return first_fitting(attempt, size=size, incremental=incremental, budget=budget)

    monkeypatch.setattr(common_words, "largest_fitting", Returns(best))
    monkeypatch.setattr(common_words, "first_fitting", fitting)
    config(corpora).make().generate(
        tokens=tokens(),
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=2,
        seed=42,
    )
    assert calls == [(first, 10), (first, 10)]


class Heavy:
    """A token counter giving each word a million tokens."""

    def count(self, text: str) -> int:
        """Return a million per word of ``text``."""
        return 10**6 * len(text.split())


def test_the_search_floors_at_20_words(
    monkeypatch: pytest.MonkeyPatch,
    corpora: Path,
) -> None:
    """No word fits, so the bound is 20."""
    bounds: list[tuple[int, int, int]] = []

    def largest(
        total_tokens: Callable[[int], int],
        *,
        lower: int,
        upper: int,
        budget: int,
    ) -> None:
        del total_tokens
        bounds.append((lower, upper, budget))

    prefix = CommonWords.Config().answer_prefix
    monkeypatch.setattr(common_words, "largest_fitting", largest)
    monkeypatch.setattr(
        common_words,
        "first_fitting",
        Returns(((f"q{prefix}", ["a"]), 9)),
    )
    config(corpora).make().generate(
        tokens=Heavy(),
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=2,
        seed=42,
    )
    assert bounds == [(10, 20, 1024)]


def test_english_words_must_map_names_to_words(tmp_path: Path) -> None:
    (tmp_path / "english_words.json").write_text('{"a": 1}')
    cwe = CommonWords.Config()
    cwe.working_dir = tmp_path
    with pytest.raises(ReadError):
        cwe.make()


def test_the_task_is_scored_by_matching_all_references(corpora: Path) -> None:
    assert config(corpora).make().metric is string_match_all


def test_a_prompt_follows_its_solved_examples_line_by_line(corpora: Path) -> None:
    """Every field of the template is filled; examples are joined by newlines."""
    cwe = config(corpora)
    cwe.num_fewshot = 2
    cwe.num_cw = 2
    task = cwe.make()
    words = [f"w{i}" for i in range(30)]
    text, answer = task._input_output(
        4,
        rng=stream(1),
        words=words,
        template="<{num_cw}|{query}|{context}>",
        seed=42,
        short=True,
    )
    lines = text.split("\n")
    assert len(lines) == 3
    assert all(line.startswith("<2||1. ") for line in lines)
    assert [line.endswith(">") for line in lines] == [False, False, True]
    assert len(answer) == 2


def test_a_list_repeats_common_words_and_numbers_every_entry(corpora: Path) -> None:
    task = config(corpora).make()
    words = ["w" + str(i) for i in range(12)]
    listed, common = task._example(12, 3, 1, rng=stream(1), words=words, seed=42)
    assert len(common) == 10
    entries = listed.split(" ")
    assert entries[0::2] == [f"{i + 1}." for i in range(len(entries) // 2)]
    counts = {w: entries[1::2].count(w) for w in words}
    assert sorted(counts.values()) == [1, 1] + [3] * 10
    assert all(counts[w] == 3 for w in common)


def test_a_list_longer_than_the_vocabulary_draws_english_words(corpora: Path) -> None:
    task = config(corpora).make()
    listed, _ = task._example(30, 1, 1, rng=stream(1), words=["only"], seed=42)
    assert set(listed.split(" ")[1::2]) <= set(task.english)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
