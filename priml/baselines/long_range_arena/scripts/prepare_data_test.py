from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import argparse
import hashlib
import sys

import pytest

from priml.baselines.long_range_arena import generator
from priml.baselines.long_range_arena.scripts import prepare_data
from priml.lib.testing.checks import assert_help_without_docstring


_SMALL: Final = {
    "num_train": 4,
    "num_valid": 3,
    "num_test": 2,
    "max_depth": 3,
    "max_args": 3,
    "min_length": 4,
    "max_length": 20,
}


def _digests(tmp_path: Path) -> dict[str, str]:
    """Return the small generation's digests, from files written apart."""
    splits = generator.generate(generator.seeded(prepare_data.SEED), **_SMALL)
    digests: dict[str, str] = {}
    for split, rows in splits.items():
        path = tmp_path / f"expected_{split}.tsv"
        generator.write_tsv(path, rows)
        digests[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def test_prepare_writes_the_three_checked_files_once(tmp_path: Path) -> None:
    digests = _digests(tmp_path)
    directory = tmp_path / "nested" / "listops"
    paths = prepare_data.prepare(directory, flags=_SMALL, digests=digests)
    assert [p.name for p in paths] == [
        "basic_train.tsv",
        "basic_val.tsv",
        "basic_test.tsv",
    ]
    stamps = [p.stat().st_mtime_ns for p in paths]
    again = prepare_data.prepare(directory, flags=_SMALL, digests=digests)
    assert again == paths
    assert [p.stat().st_mtime_ns for p in again] == stamps
    assert not list(directory.glob("*.partial"))


def test_a_wrong_or_missing_file_is_regenerated(tmp_path: Path) -> None:
    digests = _digests(tmp_path)
    paths = prepare_data.prepare(tmp_path, task_name="t", flags=_SMALL, digests=digests)
    paths[1].write_text("tampered")
    prepare_data.prepare(tmp_path, task_name="t", flags=_SMALL, digests=digests)
    assert hashlib.sha256(paths[1].read_bytes()).hexdigest() == digests["val"]


def test_a_digest_mismatch_is_refused_and_writes_nothing_final(tmp_path: Path) -> None:
    digests = _digests(tmp_path) | {"train": "0" * 64}
    with pytest.raises(ValueError, match="train has digest"):
        prepare_data.prepare(tmp_path / "out", flags=_SMALL, digests=digests)
    assert not (tmp_path / "out" / "basic_train.tsv").exists()
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["basic_train.tsv.partial"]


def test_the_directory_defaults_to_the_scratch_datasets() -> None:
    parser = argparse.ArgumentParser()
    prepare_data._add_arguments(parser)
    flags = cast(prepare_data.Flags, parser.parse_args([]))
    assert flags.directory == Path("/opt/scratch/datasets/long_range_arena/listops")


def test_help_shows_the_docstring_past_its_shell_lines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit) as raised:
        prepare_data.main()
    assert raised.value.code == 0
    out = capsys.readouterr().out
    assert "Generate ListOps' three files for the long_range_arena baseline." in out
    assert "Examples:\n  prepare_data.py\n" in out
    assert "exec uv" not in out


def test_help_works_without_a_module_docstring(monkeypatch: pytest.MonkeyPatch) -> None:
    assert_help_without_docstring(monkeypatch, prepare_data, prepare_data.main)


def test_the_recipe_is_their_default_flags() -> None:
    assert prepare_data.FLAGS == {
        "num_train": 96_000,
        "num_valid": 2_000,
        "num_test": 2_000,
        "max_depth": 10,
        "max_args": 10,
        "min_length": 500,
        "max_length": 2_000,
    }
    assert all(len(d) == 64 for d in prepare_data.SHA256.values())


def test_main_prints_each_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    digests = _digests(tmp_path)
    for split in digests:
        generator.write_tsv(tmp_path / f"basic_{split}.tsv", [])
    monkeypatch.setattr(
        prepare_data,
        "SHA256",
        dict.fromkeys(
            digests,
            hashlib.sha256((tmp_path / "basic_train.tsv").read_bytes()).hexdigest(),
        ),
    )
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        str(tmp_path / f"basic_{s}.tsv") for s in ("train", "val", "test")
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
