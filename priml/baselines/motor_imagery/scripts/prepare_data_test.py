"""Staging CLI argument handling, archive safety, and raw-data provenance."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import hashlib
import shutil
import subprocess
import sys
import zipfile

from treekle import json_loads

import pytest

from priml.baselines.motor_imagery.experiments import exp000
from priml.baselines.motor_imagery.scripts.prepare_data import main, stage_archive


@pytest.fixture(autouse=True)
def no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that starts the Kaggle command without a stand-in."""
    monkeypatch.setattr(subprocess, "run", _refuse_download)


def write_archive(path: Path) -> None:
    """Write both required raw recording directories for staging tests."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Training set/S002-001_eeg.csv", "Fz,Marker_val\n0,rest\n")
        archive.writestr(
            "Cross participant test set/S008_test_001_eeg.csv",
            "Fz,Marker_val\n0,cue_start\n",
        )


def test_staging_records_raw_files_without_preprocessing(tmp_path: Path) -> None:
    archive = tmp_path / "input.zip"
    write_archive(archive)
    output = tmp_path / "fresh" / "raw"
    stage_archive(archive, directory=output)
    manifest = json_loads((output / "manifest.json").read_text(), dict[str, str])
    assert manifest == {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in (
            "Cross participant test set/S008_test_001_eeg.csv",
            "Training set/S002-001_eeg.csv",
        )
    }
    assert (
        output / "Training set/S002-001_eeg.csv"
    ).read_text() == "Fz,Marker_val\n0,rest\n"


def test_archive_rejects_path_escape_and_missing_recordings(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("../escape.csv", "invalid")
    with pytest.raises(ValueError, match="escapes staging destination"):
        stage_archive(archive, directory=tmp_path / "raw")
    with zipfile.ZipFile(archive, "w") as source:
        source.writestr("unrelated.csv", "invalid")
    with pytest.raises(ValueError, match="no CSV recordings"):
        stage_archive(archive, directory=tmp_path / "missing")


@pytest.mark.parametrize("complete", [True, False])
def test_staging_refuses_to_merge_or_reuse_an_existing_population(
    tmp_path: Path,
    complete: bool,
) -> None:
    first = tmp_path / "first.zip"
    write_archive(first)
    output = tmp_path / "raw"
    stage_archive(first, directory=output)
    second = tmp_path / "second.zip"
    with zipfile.ZipFile(second, "w") as archive:
        archive.writestr("Training set/S001-001_eeg.csv", "new population")
        if complete:
            archive.writestr("Cross participant test set/S013_test.csv", "test")
    before = (output / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        stage_archive(second, directory=output)
    assert (output / "manifest.json").read_bytes() == before
    assert not (output / "Training set/S001-001_eeg.csv").exists()


def test_cli_prints_full_config_without_data(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--print-config"])
    assert main() == 0
    assert "max_epochs=18" in capsys.readouterr().out


def test_defaults_stage_where_training_reads_and_keep_the_archive_apart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        f"{main.__module__}.validated_output_path",
        partial(_beneath, tmp_path),
    )
    monkeypatch.setattr(subprocess, "run", _download_archive)
    monkeypatch.setattr(sys, "argv", ["prepare_data"])
    assert main() == 0
    trained_on = Path(exp000().finalized().validation.dataset.working_dir)
    assert (_beneath(tmp_path, trained_on) / "manifest.json").is_file()
    (archive,) = tmp_path.rglob("*.zip")
    assert archive.is_relative_to(_beneath(tmp_path, Path("/opt/scratch/caches")))


def _beneath(root: Path, path: Path) -> Path:
    """Return ``path`` moved under ``root``, unless it is there already."""
    return path if path.is_relative_to(root) else root / path.relative_to("/")


def _download_archive(argv: list[str], *, check: bool) -> None:
    """Write the competition's archive where the command's ``-c`` and ``-p`` say."""
    assert check
    *_, competition, _, directory = argv
    write_archive(Path(directory) / f"{competition}.zip")


def test_cli_stages_an_explicit_archive_without_downloading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged: list[tuple[Path, Path]] = []

    def stage(archive: Path, *, directory: Path) -> None:
        staged.append((archive, directory))

    monkeypatch.setattr(f"{main.__module__}.stage_archive", stage)
    archive = tmp_path / "input.zip"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_data",
            "--archive",
            str(archive),
            "--directory",
            str(tmp_path / "raw"),
            "--download-directory",
            str(tmp_path / "cache"),
        ],
    )
    assert main() == 0
    assert staged == [(archive, tmp_path / "raw")]


def test_cli_refuses_an_existing_stage_before_any_download(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "raw"
    output.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_data",
            "--directory",
            str(output),
            "--download-directory",
            str(tmp_path / "cache"),
        ],
    )
    with pytest.raises(FileExistsError, match="Refusing to merge"):
        main()


@pytest.mark.parametrize(
    ("installed", "command"),
    [({"kaggle": "/tools/kaggle"}, "/tools/kaggle"), ({}, "kaggle")],
    ids=["found", "missing"],
)
@pytest.mark.parametrize("reused", [False, True], ids=["new_cache", "reused_cache"])
def test_cli_download_uses_existing_auth_without_accepting_terms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    installed: dict[str, str],
    command: str,
    reused: bool,
) -> None:
    output = tmp_path / "raw"
    cache = tmp_path / "fresh" / "cache"
    if reused:
        cache.mkdir(parents=True)
    monkeypatch.setattr(shutil, "which", installed.get)
    downloads: list[list[str]] = []
    staged: list[tuple[Path, Path]] = []

    def download(argv: list[str], *, check: bool) -> None:
        assert check
        downloads.append(argv)

    def stage(archive: Path, *, directory: Path) -> None:
        staged.append((archive, directory))

    monkeypatch.setattr(subprocess, "run", download)
    monkeypatch.setattr(f"{main.__module__}.stage_archive", stage)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_data",
            "--directory",
            str(output),
            "--download-directory",
            str(cache),
        ],
    )
    assert main() == 0
    (argv,) = downloads
    assert cache.is_dir()
    assert argv == [
        command,
        "competitions",
        "download",
        "-c",
        "low-cost-motor-imagery-decoding-for-rehab-cross-subject",
        "-p",
        str(cache),
    ]
    assert staged == [
        (cache / "low-cost-motor-imagery-decoding-for-rehab-cross-subject.zip", output),
    ]


def _refuse_download(argv: list[str], *, check: bool) -> None:
    del check
    raise AssertionError(f"Unexpected download: {argv}.")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
