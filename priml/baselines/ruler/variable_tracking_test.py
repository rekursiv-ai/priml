from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import json

import numpy as np
import pytest

from priml.baselines.ruler import variable_tracking
from priml.baselines.ruler.data import PHI3_TEMPLATE, synthetic
from priml.baselines.ruler.generation import (
    HfTokenizer,
    TokenCounter,
    first_fitting,
    stream,
)
from priml.baselines.ruler.metrics import string_match_all
from priml.baselines.ruler.variable_tracking import NOISE, VariableTracking, _Streams
from priml.testing.golden import assert_text_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def tokens() -> TokenCounter:
    tokenizer = HfTokenizer.Config()
    tokenizer.path = SMOKE / "tokenizer" / "tokenizer.json"
    return tokenizer.make()


class Probes:
    """The smoke tokenizer, recording each count it returns: the searches' path."""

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


def streams(seed: int) -> _Streams:
    return _Streams(stream(seed), np.random.RandomState(seed))


def rendered(length: int, *, seed: int = 42) -> str:
    """Two samples at ``length``, one JSON line each, then the token counts asked."""
    probes = Probes()
    samples = (
        VariableTracking.Config()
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


# Below, at, and above 4096, where the noise step changes from 5 to 10.
@pytest.mark.parametrize("golden", ["vt_1024", "vt_4096", "vt_4200"])
def test_every_sample_matches_the_golden(golden: str) -> None:
    """Pin OUR vt samples, and both searches' paths, as text.

    Minted from this code after ``scripts/ruler_parity.py --smoke`` proved
    every field of every sample, and every draw count, equal to RULER's.
    """
    task, length = golden.rsplit("_", 1)
    assert task in synthetic()
    assert_text_golden(test_file=__file__, name=golden, rendered=rendered(int(length)))


def test_the_golden_detects_another_seed() -> None:
    with expect_golden_mismatch("changed"):
        assert_text_golden(
            test_file=__file__,
            name="vt_1024",
            rendered=rendered(1024, seed=43),
        )


@pytest.mark.parametrize(("best", "first"), [(7, 7), (None, 5)])
def test_both_searches_start_at_the_best_size_or_the_step(
    best: int | None,
    first: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The example's search and the samples' each start at their size, or one step."""
    calls: list[tuple[int, int, int]] = []

    def fitting(
        attempt: Callable[[int], tuple[tuple[str, list[str]], int]],
        *,
        size: int,
        incremental: int,
        budget: int,
    ) -> tuple[tuple[str, list[str]], int]:
        calls.append((size, incremental, budget))
        return first_fitting(attempt, size=size, incremental=incremental, budget=budget)

    monkeypatch.setattr(variable_tracking, "largest_fitting", Returns(best))
    monkeypatch.setattr(variable_tracking, "first_fitting", fitting)
    samples = (
        VariableTracking.Config()
        .make()
        .generate(
            tokens=tokens(),
            model_template=PHI3_TEMPLATE,
            max_seq_length=1024,
            num_samples=2,
            seed=42,
        )
    )
    assert calls == [(first, 5, 500), (first, 5, 1024), (first, 5, 1024)]
    # The example shows its five-name chain on noise lines; the sample its own.
    assert samples[0]["input"].count(NOISE) == 2 * first


class Constant:
    """A token counter giving every text the same count."""

    def __init__(self, tokens: int) -> None:
        self.tokens = tokens

    def count(self, text: str) -> int:
        """Return the count, whatever ``text`` is."""
        del text
        return self.tokens


@pytest.mark.parametrize(
    ("per_text", "uppers"),
    [
        # Five noise lines of 15 tokens: (500 / 3) * 3 and (1024 / 3) * 3 lines.
        (15, [500, 1024]),
        # Lines too heavy for any budget: the floors, 10 and twice the step.
        (10**6, [10, 10]),
    ],
)
def test_both_searches_are_bounded_and_reserve_their_answer_tokens(
    per_text: int,
    uppers: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The example's search reserves nothing within 500; the samples', 30 within 1024."""
    bounds: list[tuple[int, int, int]] = []
    reserved: list[int] = []

    def largest(
        total_tokens: Callable[[int], int],
        *,
        lower: int,
        upper: int,
        budget: int,
    ) -> None:
        del total_tokens
        bounds.append((lower, upper, budget))

    def fitting(
        attempt: Callable[[int], tuple[tuple[str, list[str]], int]],
        *,
        size: int,
        incremental: int,
        budget: int,
    ) -> tuple[tuple[str, list[str]], int]:
        del incremental, budget
        result, length = attempt(size)
        reserved.append(length - per_text)
        return result, length

    monkeypatch.setattr(variable_tracking, "largest_fitting", largest)
    monkeypatch.setattr(variable_tracking, "first_fitting", fitting)
    VariableTracking.Config().make().generate(
        tokens=Constant(per_text),
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=2,
        seed=42,
    )
    assert bounds == [(5, uppers[0], 500), (5, uppers[1], 1024)]
    assert reserved == [0, 30, 30]


def test_the_task_is_scored_by_matching_all_references() -> None:
    assert VariableTracking.Config().make().metric is string_match_all


def test_a_chain_binds_each_name_to_the_last_then_the_value() -> None:
    vt = VariableTracking.Config().make()
    names, chains = vt._chains(streams(1), icl=False)
    assert len(names) == len(chains) == 1
    assert [len(name) for name in names[0]] == [5] * 5
    assert chains[0][1:] == [
        f"VAR {names[0][j + 1]} = VAR {names[0][j]} " for j in range(4)
    ]
    value = int(chains[0][0].split("= ")[1])
    assert 10_000 <= value < 99_999


def test_two_chains_split_the_names_in_order() -> None:
    config = VariableTracking.Config()
    config.num_chains = 2
    names, chains = config.make()._chains(streams(1), icl=False)
    assert [len(group) for group in names] == [5, 5]
    assert [chain[1] for chain in chains] == [
        f"VAR {group[1]} = VAR {group[0]} " for group in names
    ]


@pytest.mark.parametrize(("icl", "count", "letters"), [(True, 11, 3), (False, 13, 5)])
def test_the_example_caps_its_hops_at_ten_and_uses_three_letters(
    icl: bool,
    count: int,
    letters: int,
) -> None:
    config = VariableTracking.Config()
    config.num_hops = 12
    names, chains = config.make()._chains(streams(1), icl=icl)
    assert len(names[0]) == count
    assert {len(name) for name in names[0]} == {letters}
    assert chains[0][0].endswith(" = 12345") == icl


def test_repeated_names_are_redrawn_with_the_same_shape() -> None:
    """Three hundred one-name chains of 3 letters collide; each repeat is redrawn."""
    config = VariableTracking.Config()
    config.num_chains = 300
    config.num_hops = 0
    names, _ = config.make()._chains(streams(0), icl=True)
    flat = [name for group in names for name in group]
    assert len(flat) > 300
    assert len(set(flat)) >= 300
    assert all(len(name) == 3 and name.isalpha() and name.isupper() for name in flat)


def test_repeated_names_overflow_a_short_chain() -> None:
    """Their dedup loop appends names past the chains, so a short chain follows.

    Fifty 11-name chains of 3 letters collide almost surely; the extra names
    make a group too short for its hops, which raises as theirs does.
    """
    config = VariableTracking.Config()
    config.num_chains = 50
    config.num_hops = 10
    with pytest.raises(IndexError):
        config.make()._chains(streams(0), icl=True)


def test_values_stay_below_their_exclusive_bound_of_99_999() -> None:
    """NumPy seed 65,806 first draws 99,999 when the bound admits it; theirs does not."""
    vt = VariableTracking.Config().make()
    _, chains = vt._chains(
        _Streams(stream(0), np.random.RandomState(65_806)),
        icl=False,
    )
    assert chains[0][0].endswith(" = 27616")
    redrawn = vt._randomized(
        "VAR A = 12345 B C D E F",
        _Streams(stream(0), np.random.RandomState(65_806)),
    )
    assert redrawn.startswith("VAR A = 27616 ")


def test_the_example_is_redrawn_for_each_sample() -> None:
    vt = VariableTracking.Config().make()
    shot = "VAR ABC = 12345\nVAR DEF = VAR ABC . Answer: ABC DEF GHI JKL MNO\n"
    redrawn = vt._randomized(shot, streams(2))
    assert "12345" not in redrawn
    assert "ABC" not in redrawn
    assert redrawn.count("VAR") == 3


def test_the_example_goes_before_the_first_copy_of_the_task_prompt() -> None:
    """The prompt's first 20 characters locate it; the 21st is a field."""
    config = VariableTracking.Config()
    config.template = "ABCDEFGHIJKLMNOPQRST{context} ABCDEFGHIJKLMNOPQRST"
    prompt = config.template.format(context="x")

    def render(size: int) -> tuple[str, list[str]]:
        del size
        return f"<|user|>{prompt}", ["X"]

    (text, _), _ = config.make()._with_shot(
        render,
        tokens(),
        streams(2),
        "SHOT 12345",
        3,
    )
    head, tail = text.split("\n", 1)
    assert head.startswith("<|user|>")
    assert "ABCDEFGHIJKLMNOPQRST" not in head
    assert tail == prompt


def test_noise_lines_hold_every_binding_in_order() -> None:
    vt = VariableTracking.Config().make()
    text, answer = vt._input_output(
        6,
        streams=streams(3),
        template="{num_v}|{query}|{context}",
    )
    num_v, query, context = text.split("|", 2)
    assert num_v == "5"
    lines = [line for line in context.split("\n") if line != NOISE]
    assert lines[0] == f"VAR {answer[0]} = {query}"
    assert len(lines) == 5


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
