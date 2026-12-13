"""Each string matcher's probes on sampled inputs, against a golden minted after the parity proof."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from priml.baselines.clrs.algorithms import strings
from priml.baselines.clrs.algorithms.sorting_test import render, render_ties
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.clrs.probing import Array, Probes


@pytest.mark.parametrize("name", ["naive_string_matcher", "kmp_matcher"])
def test_probes_match_the_golden(name: str) -> None:
    assert_text_golden(
        test_file=__file__,
        name=name,
        rendered=render(name, (5, 12, 20), 4),
    )
    assert_text_golden(
        test_file=__file__,
        name=f"ties_{name}",
        rendered=render_ties(name),
    )


@pytest.mark.parametrize("matcher", [strings.naive_string_matcher, strings.kmp_matcher])
def test_an_absent_needle_points_past_the_text(
    matcher: Callable[[Array, Array], Probes],
) -> None:
    text = np.array([0, 1, 0, 1, 2])
    (match,) = matcher(text, np.array([3, 3])).values["match"]
    assert np.argmax(match) == len(text)


def test_a_one_character_needle_matches() -> None:
    (_, (match,), _) = strings.kmp_matcher(
        np.array([2, 0, 1]),
        np.array([1]),
    ).split_stages()
    assert match.data.tolist() == [[0, 0, 1, 0]]


def test_kmp_falls_back_along_the_prefix_function() -> None:
    # "aabaaa": at q = 5 the prefix "aa" fails, falls back to pi[1] = 0, then
    # extends to 1; "b" resets, so pi[2] = 0.
    pattern = np.array([0, 0, 1, 0, 0, 0])
    probes = strings.kmp_matcher(np.array([2, 0, 0, 1, 0, 0, 0]), pattern)
    (_, (match,), hints) = probes.split_stages()
    assert match.data.tolist() == [[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    pi = next(h for h in hints if h.name == "pi").data[-1, 0, 7:].astype(np.int64) - 7
    assert pi.tolist() == [0, 0, 0, 0, 1, 1]
    # ``k`` and ``q`` index the pattern, which follows the 7-character text.
    for name in ("k", "q"):
        at = next(h for h in hints if h.name == name).data[:, 0].argmax(-1)
        assert bool(np.all((at >= 7) & (at < 13)))
        assert bool(np.any(at > 7))


def test_kmp_positions_always_index_the_pattern() -> None:
    # Binary strings fall back often, at every depth of the prefix function.
    rng = np.random.RandomState(0)
    deep = {"k": False, "q": False}
    for _ in range(30):
        text, pattern = rng.randint(2, size=8), rng.randint(2, size=6)
        (_, _, hints) = strings.kmp_matcher(text, pattern).split_stages()
        for name in deep:
            at = next(h for h in hints if h.name == name).data[:, 0].argmax(-1)
            assert bool(np.all((at >= 8) & (at < 14))), (text, pattern, name)
            deep[name] |= bool(np.any(at > 9))
    assert deep == {"k": True, "q": True}


def test_kmp_falls_back_while_scanning_the_text() -> None:
    # Text "aaab" against "aab": the third "a" fails after "aa" and falls back.
    (_, (match,), _) = strings.kmp_matcher(
        np.array([0, 0, 0, 1]),
        np.array([0, 0, 1]),
    ).split_stages()
    assert match.data.tolist() == [[0, 1, 0, 0, 0, 0, 0]]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
