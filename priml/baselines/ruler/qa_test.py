from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import json

from treekle import ReadError

import pytest

from priml.baselines.ruler import qa as qa_module
from priml.baselines.ruler.data import PHI3_TEMPLATE, synthetic
from priml.baselines.ruler.generation import (
    HfTokenizer,
    TokenCounter,
    first_fitting,
    stream,
)
from priml.baselines.ruler.metrics import string_match_part
from priml.baselines.ruler.qa import HotpotQa, Qa, Squad
from priml.testing.golden import assert_text_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def task(source: Squad.Config | HotpotQa.Config) -> Qa.Config:
    source.working_dir = SMOKE
    qa = Qa.Config()
    qa.source = source
    return qa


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


def rendered(qa: Qa.Config, length: int, *, seed: int = 42) -> str:
    """Two samples at ``length``, one JSON line each, then the token counts asked."""
    probes = Probes()
    samples = qa.make().generate(
        tokens=probes,
        model_template=PHI3_TEMPLATE,
        max_seq_length=length,
        num_samples=2,
        seed=seed,
    )
    lines = [json.dumps(sample, ensure_ascii=False) for sample in samples]
    return "\n".join([*lines, json.dumps({"probes": probes.counts})])


# Short enough to sample distractors, and long enough to repeat every document.
@pytest.mark.parametrize("length", ["500", "1024", "4200"])
@pytest.mark.parametrize(
    ("name", "source"),
    [("qa_1", Squad.Config), ("qa_2", HotpotQa.Config)],
)
def test_every_sample_matches_the_golden(
    name: str,
    source: type[Squad.Config | HotpotQa.Config],
    length: str,
) -> None:
    """Pin OUR qa samples, and the search's path, as text.

    Minted from this code after ``scripts/ruler_parity.py --smoke`` proved
    every field of every sample, and every draw count, equal to RULER's.
    """
    assert_text_golden(
        test_file=__file__,
        name=f"{name}_{length}",
        rendered=rendered(task(source()), int(length)),
    )


def test_the_goldens_are_their_qa_tasks_and_sources() -> None:
    """The parametrized names and sources above, as their suite configures them."""
    sources = {
        name: type(config.source)
        for name, config in synthetic().items()
        if isinstance(config, Qa.Config)
    }
    assert sources == {"qa_1": Squad.Config, "qa_2": HotpotQa.Config}
    assert list(sources) == ["qa_1", "qa_2"]


def test_the_golden_detects_another_seed() -> None:
    with expect_golden_mismatch("changed"):
        assert_text_golden(
            test_file=__file__,
            name="qa_1_500",
            rendered=rendered(task(Squad.Config()), 500, seed=43),
        )


@pytest.mark.parametrize(("best", "first"), [(12, 12), (None, 10)])
def test_samples_start_at_the_best_size_or_the_step_and_shrink_by_ten(
    best: int | None,
    first: int,
    monkeypatch: pytest.MonkeyPatch,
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

    monkeypatch.setattr(qa_module, "largest_fitting", Returns(best))
    monkeypatch.setattr(qa_module, "first_fitting", fitting)
    samples = (
        task(Squad.Config())
        .make()
        .generate(
            tokens=tokens(),
            model_template=PHI3_TEMPLATE,
            max_seq_length=4200,
            num_samples=2,
            seed=42,
        )
    )
    assert calls == [(first, 10), (first, 10)]
    assert samples[1]["input"].count("Document ") == first


class Heavy:
    """A token counter giving each word a million tokens, keeping each text counted."""

    def __init__(self) -> None:
        self.texts: list[str] = []

    def count(self, text: str) -> int:
        """Return a million per word of ``text``."""
        self.texts.append(text)
        return 10**6 * len(text.split())


def test_the_search_sizes_question_0_and_floors_at_20_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No document fits, so the bound is 20; every size is measured on question 0."""
    bounds: list[tuple[int, int, int]] = []

    def largest(
        total_tokens: Callable[[int], int],
        *,
        lower: int,
        upper: int,
        budget: int,
    ) -> None:
        total_tokens(10)
        bounds.append((lower, upper, budget))

    prefix = Qa.Config().answer_prefix
    monkeypatch.setattr(qa_module, "largest_fitting", largest)
    monkeypatch.setattr(qa_module, "first_fitting", Returns(((f"q{prefix}", ["a"]), 9)))
    counted = Heavy()
    qa = task(Squad.Config()).make()
    qa.generate(
        tokens=counted,
        model_template=PHI3_TEMPLATE,
        max_seq_length=500,
        num_samples=2,
        seed=42,
    )
    assert bounds == [(10, 20, 500)]
    first, second = (question["query"] for question in qa.source.questions[:2])
    assert len(counted.texts) == 2
    assert all(first in text and second not in text for text in counted.texts)


def test_the_task_is_scored_by_matching_any_reference() -> None:
    assert task(Squad.Config()).make().metric is string_match_part


def test_squad_keeps_answerable_questions_and_their_article_s_documents() -> None:
    squad = task(Squad.Config()).make().source
    assert len(squad.documents) == len(set(squad.documents)) == 18
    assert squad.documents == sorted(squad.documents)
    assert len(squad.questions) == 18
    first = squad.questions[0]
    assert first["outputs"] == ["the harbor", "harbor"]
    assert len(first["more_context"]) == 11
    assert first["context"][0] not in first["more_context"]


def test_hotpot_documents_are_titles_over_joined_sentences() -> None:
    hotpot = task(HotpotQa.Config()).make().source
    first = hotpot.questions[0]
    assert first["outputs"] == ["Page 0"]
    assert first["more_context"] == []
    assert hotpot.documents[first["context"][0]].startswith(
        "Page 0\nItem 0 is near item 1. ",
    )


@pytest.mark.parametrize(
    ("name", "source"),
    [("squad.json", Squad.Config), ("hotpotqa.json", HotpotQa.Config)],
)
def test_a_set_of_the_wrong_shape_is_refused(
    name: str,
    source: type[Squad.Config | HotpotQa.Config],
    tmp_path: Path,
) -> None:
    (tmp_path / name).write_text('{"data": [{"paragraphs": 5}]}')
    config = source()
    config.working_dir = tmp_path
    with pytest.raises(ReadError):
        config.make()


def shown(num_docs: int, rng_seed: int = 1) -> tuple[list[str], int]:
    """Question 0 among ``num_docs`` documents: their order, and draws made."""
    qa = task(Squad.Config()).make()
    rng = stream(rng_seed)
    text, answers = qa._input_output(
        0,
        num_docs,
        rng=rng,
        template="{query}|{context}",
        seed=42,
    )
    query, context = text.split("|", 1)
    assert query == "What does paragraph 1 tell of?"
    assert answers == ["the harbor", "harbor"]
    documents = [part.split("\n", 1)[1] for part in context.split("\n\n")]
    # Each draw of a sample takes one 32-bit word; count the words taken.
    untouched = stream(rng_seed)
    draws = 0
    while untouched.getstate() != rng.getstate() and draws < 1000:
        untouched.getrandbits(32)
        draws += 1
    return documents, draws


@pytest.mark.parametrize("num_docs", [4, 11, 12, 13, 17])
def test_a_question_is_shown_with_its_article_then_other_documents(
    num_docs: int,
) -> None:
    """Twelve documents or fewer come from the article; more add random others."""
    documents, draws = shown(num_docs)
    assert len(documents) == num_docs
    assert any(doc.startswith("Paragraph 1 tells") for doc in documents)
    assert draws > 0


def test_every_document_shown_at_the_set_s_size_is_its_set_shuffled() -> None:
    documents, draws = shown(18)
    squad = task(Squad.Config()).make().source
    expected = list(squad.documents)
    stream(42).shuffle(expected)
    assert (documents, draws) == (expected, 0)


@pytest.mark.parametrize("num_docs", [37, 40])
def test_more_documents_than_the_set_repeat_it(num_docs: int) -> None:
    documents, draws = shown(num_docs)
    assert len(documents) == num_docs
    assert draws == 0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
