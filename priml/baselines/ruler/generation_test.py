from __future__ import annotations

from pathlib import Path
from typing import Final

import uuid

import pytest

from priml.baselines.ruler.generation import (
    HfTokenizer,
    PunktSentences,
    RegexSentences,
    corpus_root,
    draw_uuid,
    first_fitting,
    largest_fitting,
    measured,
    split_answer_prefix,
    stream,
    word_list,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def test_the_tokenizer_counts_words_and_punctuation_without_special_tokens() -> None:
    config = HfTokenizer.Config()
    config.path = SMOKE / "tokenizer" / "tokenizer.json"
    tokens = config.make()
    assert tokens.count("Hi, there.  Bye") == 5
    assert tokens.count("") == 0


def test_regex_sentences_split_after_terminal_punctuation() -> None:
    split = RegexSentences.Config().make()
    assert split("One. Two!  Three? Four") == ["One.", "Two!", "Three?", "Four"]


def test_punkt_sentences_read_their_model_from_the_configured_directory(
    tmp_path: Path,
) -> None:
    """A model naming ``dr`` an abbreviation keeps ``Dr. Who`` in one sentence."""
    for name in ("collocations.tab", "sent_starters.txt", "ortho_context.tab"):
        (tmp_path / name).touch()
    # UTF-8 whatever the locale, and a CRLF line end read as one newline.
    (tmp_path / "abbrev_types.txt").write_bytes("dr\r\nmé\n".encode())
    config = PunktSentences.Config()
    config.model_dir = tmp_path
    split = config.make()
    assert split("Dr. Who left.  He waved. Mé. Bye") == [
        "Dr. Who left.",
        "He waved.",
        "Mé. Bye",
    ]
    (tmp_path / "abbrev_types.txt").write_text("")
    assert config.make()("Dr. Who left.") == ["Dr.", "Who left."]


def test_a_word_list_is_read_line_by_line_and_right_stripped(tmp_path: Path) -> None:
    path = tmp_path / "words.txt"
    # A lone carriage return ends a line too, as a text-mode read has it.
    path.write_bytes(b"alpha \r\nbeta\rdelta\n\ngamma")
    assert word_list(path) == ["alpha", "beta", "delta", "", "gamma"]


def test_the_corpus_root_is_required() -> None:
    assert corpus_root("/a/b") == Path("/a/b")
    with pytest.raises(ValueError, match="needs a working_dir"):
        corpus_root(None)


@pytest.mark.parametrize(("budget", "expected"), [(9, 4), (3, 1), (2, None), (100, 7)])
def test_the_binary_search_finds_the_largest_fitting_size(
    budget: int,
    expected: int | None,
) -> None:
    tried: list[int] = []

    def total(size: int) -> int:
        tried.append(size)
        return 2 * size + 1

    assert largest_fitting(total, lower=1, upper=7, budget=budget) == expected
    assert tried[0] == (1 + 7) // 2
    assert all(type(size) is int for size in tried)


@pytest.mark.parametrize("upper", [6, 9, 14])
def test_the_binary_search_agrees_with_a_scan_at_every_budget(upper: int) -> None:
    for budget in range(2 * upper + 3):
        fitting = [size for size in range(2, upper + 1) if 2 * size + 1 <= budget]
        found = largest_fitting(
            lambda size: 2 * size + 1,
            lower=2,
            upper=upper,
            budget=budget,
        )
        assert found == (fitting[-1] if fitting else None)


def test_a_sample_shrinks_until_it_fits_then_retries_at_the_floor() -> None:
    tried: list[int] = []
    lengths = iter([50, 40, 30, 30, 20, 9])

    def attempt(size: int) -> tuple[str, int]:
        tried.append(size)
        if size == 7 and len(tried) == 3:
            raise ValueError(size)
        return f"s{size}", next(lengths)

    assert first_fitting(attempt, size=15, incremental=4, budget=9) == ("s3", 9)
    # 15 -> 11 -> 7 (raises) -> 3, then 3 again until it fits: never below the floor.
    assert tried == [15, 11, 7, 3, 3, 3, 3]


def test_an_index_error_is_retried_too() -> None:
    tried: list[int] = []

    def attempt(size: int) -> tuple[str, int]:
        tried.append(size)
        if len(tried) == 1:
            raise IndexError(size)
        return "ok", 1

    assert first_fitting(attempt, size=2, incremental=5, budget=1) == ("ok", 1)
    assert tried == [2, 2]


def test_a_sample_at_the_step_is_retried_at_the_same_size() -> None:
    tried: list[int] = []
    lengths = iter([9, 1])

    def attempt(size: int) -> tuple[str, int]:
        tried.append(size)
        return f"s{size}", next(lengths)

    assert first_fitting(attempt, size=4, incremental=4, budget=5) == ("s4", 1)
    assert tried == [4, 4]


def test_a_measured_sample_adds_the_reserved_tokens() -> None:
    class Words:
        def count(self, text: str) -> int:
            return len(text.split())

    result = measured(lambda size: ("a b " * size, ["x"]), Words(), 4, 3)
    assert result == (("a b a b a b ", ["x"]), 2 * 3 + 4)


def test_the_answer_prefix_is_found_from_its_first_ten_characters() -> None:
    text = "Q: The answer is near. The answer is: 42 apples"
    assert split_answer_prefix(text, " The answer is: {n} apples") == (
        "Q: The answer is near.",
        " The answer is: 42 apples",
    )
    # The eleventh character is a field, so only ten locate the rendered prefix.
    assert split_answer_prefix("Q? 0123456789x", "0123456789{x}") == (
        "Q? ",
        "0123456789x",
    )


def test_a_stream_is_python_s_generator_seeded_with_the_seed() -> None:
    """CPython's ``random.Random(42)`` draws these first, on 3.12 and 3.14 alike."""
    rng = stream(42)
    assert [rng.getrandbits(32) for _ in range(3)] == [
        2_746_317_213,
        478_163_327,
        107_420_369,
    ]


def test_a_uuid_is_version_4_of_128_drawn_bits() -> None:
    drawn = draw_uuid(stream(7))
    bits = stream(7).getrandbits(128)
    assert drawn == str(uuid.UUID(int=bits, version=4))
    assert uuid.UUID(drawn).version == 4


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
