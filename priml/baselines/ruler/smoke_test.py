from __future__ import annotations

from typing import TYPE_CHECKING

from treekle import json_loads

from priml.baselines.ruler.smoke import SMOKE, smoke_corpora


if TYPE_CHECKING:
    from pathlib import Path


def test_the_corpora_add_an_english_list_too_large_to_store(tmp_path: Path) -> None:
    """More words than the 4,096 the smoke cwe renders, distinct and in order."""
    root = smoke_corpora(tmp_path / "s")
    assert root == tmp_path / "s"
    assert (root / "wonderwords" / "nounlist.txt").read_bytes() == (
        SMOKE / "wonderwords" / "nounlist.txt"
    ).read_bytes()
    english = json_loads((root / "english_words.json").read_text(), dict[str, str])
    assert len(english) == len(set(english.values())) == 4200
    assert list(english)[:2] == ["0", "1"]
    assert [english["0"], english["1"], english["5"], english["4199"]] == [
        "baba",
        "babe",
        "baca",
        "lezu",
    ]


def test_the_corpora_are_rewritten_in_place(tmp_path: Path) -> None:
    (tmp_path / "english_words.json").write_text("{}")
    smoke_corpora(tmp_path)
    assert (tmp_path / "english_words.json").stat().st_size > len("{}")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
