from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import json

from treekle import ReadError

import pytest

from priml.baselines.ruler import niah
from priml.baselines.ruler.data import PHI3_TEMPLATE, synthetic
from priml.baselines.ruler.generation import (
    HfTokenizer,
    RegexSentences,
    TokenCounter,
    first_fitting,
    stream,
)
from priml.baselines.ruler.metrics import string_match_all
from priml.baselines.ruler.niah import (
    DEPTHS,
    NEEDLE,
    NOISE,
    EssayHaystack,
    NeedleHaystack,
    Niah,
    NoiseHaystack,
    Numbers,
    Uuids,
    Words,
    adjective_nouns,
)
from priml.testing.golden import assert_text_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def tokens() -> TokenCounter:
    config = HfTokenizer.Config()
    config.path = SMOKE / "tokenizer" / "tokenizer.json"
    return config.make()


class Returns:
    """A stand-in returning one value, whatever it is called with."""

    def __init__(self, value: object) -> None:
        self.value = value

    def __call__(self, *args: object, **kwargs: object) -> object:
        del args, kwargs
        return self.value


class Probes:
    """The smoke tokenizer, recording each count it returns: the search's path."""

    def __init__(self) -> None:
        self.tokens = tokens()
        self.counts: list[int] = []

    def count(self, text: str) -> int:
        """Count ``text``'s tokens and record the count."""
        self.counts.append(self.tokens.count(text))
        return self.counts[-1]


def task(name: str) -> Niah.Config:
    """Their configuration ``name`` on the synthetic corpora."""
    config = synthetic()[name]
    assert isinstance(config, Niah.Config)
    for node in (config.haystack, config.key, config.value):
        if isinstance(node, (Words.Config, EssayHaystack.Config)):
            node.working_dir = SMOKE
        if isinstance(node, EssayHaystack.Config):
            node.splitter = RegexSentences.Config()
    return config


def rendered(config: Niah.Config, length: int, *, seed: int = 42) -> str:
    """Two samples at ``length``, one JSON line each, then the token counts asked."""
    probes = Probes()
    samples = config.make().generate(
        tokens=probes,
        model_template=PHI3_TEMPLATE,
        max_seq_length=length,
        num_samples=2,
        seed=seed,
    )
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    return "\n".join([*lines, json.dumps({"probes": probes.counts})])


# Below, at, and above 4096, where the noise and needle haystacks change step.
@pytest.mark.parametrize("length", ["1024", "4096", "4200"])
@pytest.mark.parametrize(
    "name",
    [
        "niah_single_1",
        "niah_single_2",
        "niah_single_3",
        "niah_multikey_1",
        "niah_multikey_2",
        "niah_multikey_3",
        "niah_multivalue",
        "niah_multiquery",
    ],
)
def test_every_sample_matches_the_golden(name: str, length: str) -> None:
    """Pin OUR samples of every niah task, and the haystack search's path, as text.

    Minted from this code after ``scripts/ruler_parity.py --smoke`` proved
    every field of every sample, and every draw count, equal to RULER's on
    the same corpora, tokenizer, template, and lengths.
    """
    assert_text_golden(
        test_file=__file__,
        name=f"{name}_{length}",
        rendered=rendered(task(name), int(length)),
    )


def test_the_goldens_are_every_niah_task_in_their_order() -> None:
    """The parametrized names above, as their suite lists them."""
    assert [name for name in synthetic() if name.startswith("niah")] == [
        "niah_single_1",
        "niah_single_2",
        "niah_single_3",
        "niah_multikey_1",
        "niah_multikey_2",
        "niah_multikey_3",
        "niah_multivalue",
        "niah_multiquery",
    ]


def test_the_golden_detects_another_seed() -> None:
    with expect_golden_mismatch("changed"):
        assert_text_golden(
            test_file=__file__,
            name="niah_single_1_1024",
            rendered=rendered(task("niah_single_1"), 1024, seed=43),
        )


@pytest.mark.parametrize(("best", "first"), [(7, 7), (None, 5)])
def test_samples_start_at_the_best_size_or_the_step_and_shrink_by_the_step(
    best: int | None,
    first: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search's size, or one step when nothing fit, starts each sample's retries."""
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

    monkeypatch.setattr(niah, "largest_fitting", Returns(best))
    monkeypatch.setattr(niah, "first_fitting", fitting)
    samples = (
        task("niah_single_1")
        .make()
        .generate(
            tokens=tokens(),
            model_template=PHI3_TEMPLATE,
            max_seq_length=1024,
            num_samples=2,
            seed=42,
        )
    )
    assert calls == [(first, 5), (first, 5)]
    assert samples[0]["input"].count(NOISE) == first


class Heavy:
    """A token counter giving each word a million tokens."""

    def count(self, text: str) -> int:
        """Return a million per word of ``text``."""
        return 10**6 * len(text.split())


def test_the_search_floors_at_two_steps_and_the_answer_is_found_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No line fits, so the bound is two steps; the answer's position is its first."""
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

    prefix = Niah.Config().answer_prefix
    monkeypatch.setattr(niah, "largest_fitting", largest)
    monkeypatch.setattr(
        niah,
        "first_fitting",
        Returns(((f"a b 7 c 7{prefix}", ["7"]), 9)),
    )
    samples = (
        task("niah_single_1")
        .make()
        .generate(
            tokens=Heavy(),
            model_template=PHI3_TEMPLATE,
            max_seq_length=1024,
            num_samples=2,
            seed=42,
        )
    )
    assert bounds == [(5, 10, 1024)]
    assert samples[0].get("token_position_answer") == Heavy().count("a b ")


def test_every_task_is_scored_by_matching_all_references() -> None:
    niah = [name for name in synthetic() if name.startswith("niah")]
    assert all(task(name).make().metric is string_match_all for name in niah)


def test_numbers_have_the_digit_count() -> None:
    config = Numbers.Config()
    config.digits = 3
    numbers = config.make()
    rng = stream(5)
    drawn = [numbers.draw(rng) for _ in range(40)]
    assert numbers.name == "numbers"
    assert all(len(d) == 3 for d in drawn)
    assert min(drawn) >= "100"


def test_one_digit_numbers_are_one_to_nine() -> None:
    config = Numbers.Config()
    config.digits = 1
    numbers, rng = config.make(), stream(6)
    assert {numbers.draw(rng) for _ in range(200)} == {str(d) for d in range(1, 10)}


def test_words_pair_each_adjective_with_each_noun_sorted(tmp_path: Path) -> None:
    (tmp_path / "wonderwords").mkdir()
    (tmp_path / "wonderwords" / "nounlist.txt").write_text("owl\nant\nowl\n")
    (tmp_path / "wonderwords" / "adjectivelist.txt").write_text("red\nbig\n")
    assert adjective_nouns(tmp_path / "wonderwords") == [
        "big-ant",
        "big-owl",
        "red-ant",
        "red-owl",
    ]
    config = Words.Config()
    config.working_dir = tmp_path
    words = config.make()
    assert words.name == "words"
    assert words.draw(stream(1)) in {"big-ant", "big-owl", "red-ant", "red-owl"}


def test_uuids_are_named_and_drawn() -> None:
    uuids = Uuids.Config().make()
    assert uuids.name == "uuids"
    assert uuids.draw(stream(3)) == uuids.draw(stream(3))


@pytest.mark.parametrize(
    ("haystack", "short", "long"),
    [(NoiseHaystack.Config(), 5, 25), (NeedleHaystack.Config(), 5, 25)],
)
def test_line_haystacks_step_by_5_below_4096_else_25(
    haystack: NoiseHaystack.Config | NeedleHaystack.Config,
    short: int,
    long: int,
) -> None:
    built = haystack.make()
    assert (built.incremental(4095), built.incremental(4096)) == (short, long)


def test_noise_lines_hold_the_needles_last_first() -> None:
    """Their loop puts the first needle at the largest drawn line index."""
    noise = NoiseHaystack.Config().make()
    text = noise.context(4, ["A", "B"], rng=stream(2), distractor=lambda: "D")
    lines = text.split("\n")
    assert len(lines) == 6
    assert [line for line in lines if line != NOISE] == ["B", "A"]


def test_distractor_lines_are_drawn_once_per_line() -> None:
    drawn = iter(["d1", "d2", "d3"])
    needle = NeedleHaystack.Config().make()
    text = needle.context(3, ["N"], rng=stream(2), distractor=lambda: next(drawn))
    assert sorted(text.split("\n")) == ["N", "d1", "d2", "d3"]


def test_an_essay_is_repeated_to_size_and_split_around_the_needles() -> None:
    config = EssayHaystack.Config()
    config.working_dir = SMOKE
    config.splitter = RegexSentences.Config()
    essay = config.make()
    assert essay.incremental(10) == essay.incremental(100_000) == 500
    # One word past two copies: a third copy is needed for its first word.
    size = 2 * len(essay.words) + 1
    text = essay.context(size, ["N1.", "N2."], rng=stream(4), distractor=str)
    assert len(text.split()) == size + 2
    assert text.split()[-1] in {essay.words[0], "N1.", "N2."}
    assert text.index("N1.") < text.index("N2.")
    short = essay.context(3, ["N."], rng=stream(4), distractor=str)
    assert sorted(short.split()) == sorted([*essay.words[:3], "N."])


def test_an_essay_s_words_are_split_on_single_spaces(tmp_path: Path) -> None:
    """Whitespace runs become one space; an edge space leaves an empty word."""
    (tmp_path / "PaulGrahamEssays.json").write_text('{"text": " One\\n two.\\t"}')
    config = EssayHaystack.Config()
    config.working_dir = tmp_path
    config.splitter = RegexSentences.Config()
    assert config.make().words == ["", "One", "two.", ""]


def test_an_essay_corpus_must_hold_text(tmp_path: Path) -> None:
    (tmp_path / "PaulGrahamEssays.json").write_text('{"text": 5}')
    config = EssayHaystack.Config()
    config.working_dir = tmp_path
    config.splitter = RegexSentences.Config()
    with pytest.raises(ReadError):
        config.make()


def test_an_essay_needs_a_splitter() -> None:
    config = EssayHaystack.Config()
    config.working_dir = SMOKE
    with pytest.raises(ValueError, match="needs a sentence splitter"):
        config.make()


def test_depths_are_their_forty_rounded_percentages() -> None:
    assert len(DEPTHS) == 40
    assert DEPTHS[:4] == [0, 3, 5, 8]
    assert DEPTHS[-1] == 100


def test_one_query_of_one_value_reads_in_the_singular() -> None:
    config = task("niah_single_1")
    text, answers = config.make()._input_output(
        5,
        rng=stream(9),
        template="Some {type_needle_v} are all here; answers are {query}{context}",
        seed=42,
    )
    assert text.startswith("A number is here; answer is ")
    assert len(answers) == 1


def test_two_queries_of_two_values_read_in_the_plural() -> None:
    config = task("niah_single_1")
    config.num_needle_q = 2
    config.num_needle_v = 2
    text, answers = config.make()._input_output(
        5,
        rng=stream(9),
        template="Some {type_needle_v} are: {query}|{context}",
        seed=42,
    )
    head = text.split("|", 1)[0]
    assert head.startswith("Some numbers are: ")
    assert head.count(", and ") == 1
    assert ", " not in head.split(", and ")[0]
    assert len(answers) == 4


def test_more_queries_than_keys_raise_the_keys_and_join_the_query() -> None:
    config = task("niah_single_1")
    config.num_needle_q = 3
    niah = config.make()
    assert niah.num_needle_k == 3
    text, answers = niah._input_output(
        5,
        rng=stream(9),
        template="{type_needle_v}|{query}|{context}",
        seed=42,
    )
    kind, query, context = text.split("|", 2)
    assert kind == "numbers"
    assert query.count(", ") == 2
    assert ", and " in query
    assert len(answers) == 3
    assert context.count(NEEDLE.split("{")[0]) == 3


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
