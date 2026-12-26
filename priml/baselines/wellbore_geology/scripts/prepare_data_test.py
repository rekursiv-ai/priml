"""Tests for the ROGII staging entry point."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import logging
import sys

import pytest

from priml.baselines.wellbore_geology.pipeline import WellboreStudy
from priml.baselines.wellbore_geology.scripts import prepare_data
from priml.lib.testing.checks import assert_help_without_docstring


def test_prepare_command_stages_the_release_at_the_named_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _release(tmp_path / "release")
    destination = tmp_path / "staged"
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare_data", "--source", str(source), "--directory", str(destination)],
    )
    with caplog.at_level(logging.INFO, logger=prepare_data.__name__):
        assert prepare_data.main() == 0
    assert caplog.messages == [
        f"Staged 2 training wells and 1 visible test wells at {destination}.",
    ]
    assert destination.is_dir()


def test_an_omitted_directory_is_where_the_study_reads_its_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = Path(WellboreStudy.Config().finalized().dataset_directory)
    staged = prepare_data.StagedData(directory=directory, train_wells=(), test_wells=())
    stage = Mock(return_value=staged)
    monkeypatch.setattr(prepare_data, "stage_data", stage)
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--source", str(tmp_path)])
    prepare_data.main()
    stage.assert_called_once_with(tmp_path, destination=directory)


def test_prepare_command_requires_a_source(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data"])
    with pytest.raises(SystemExit, match="2"):
        prepare_data.main()


def test_prepare_help_contains_description(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit, match="0"):
        prepare_data.main()
    text = capsys.readouterr().out
    assert "Stage the real ROGII CSV release" in text
    assert "The destination must not already exist." in text
    assert "exec uv" not in text


def test_prepare_help_survives_a_stripped_docstring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_help_without_docstring(monkeypatch, prepare_data, prepare_data.main)


def _release(root: Path, *, horizontal: str = "X,Y,MD\n1,10,0\n3,,1\n") -> Path:
    """Write a two-train-well, one-test-well release under ``root``; return it."""
    for split, wells in (("train", ("w2", "w1")), ("test", ("t1",))):
        (root / split).mkdir(parents=True)
        for well in wells:
            (root / split / f"{well}__horizontal_well.csv").write_text(horizontal)
            (root / split / f"{well}__typewell.csv").write_text("TVT,GR\n0,1\n")
    (root / "sample_submission.csv").write_text("id,tvt\n")
    return root


def test_staging_copies_each_pair_and_maps_each_training_well(tmp_path: Path) -> None:
    source = _release(tmp_path / "release")

    staged = prepare_data.stage_data(source, destination=tmp_path / "new" / "staged")

    assert (staged.train_wells, staged.test_wells) == (("w1", "w2"), ("t1",))
    assert sorted(
        path.relative_to(staged.directory).as_posix()
        for path in staged.directory.rglob("*.csv")
    ) == [
        "sample_submission.csv",
        "test/t1__horizontal_well.csv",
        "test/t1__typewell.csv",
        "train/w1__horizontal_well.csv",
        "train/w1__typewell.csv",
        "train/w2__horizontal_well.csv",
        "train/w2__typewell.csv",
        "train_png_typewell_map.csv",
    ]
    assert (staged.directory / "train_png_typewell_map.csv").read_bytes() == (
        b"well_id,horizontal_avg_X,horizontal_avg_Y\n"
        b"w1,2.000000,10.000000\n"
        b"w2,2.000000,10.000000\n"
    )


def test_staging_refuses_a_destination_that_already_exists(tmp_path: Path) -> None:
    source = _release(tmp_path / "release")
    destination = tmp_path / "staged"
    destination.mkdir()

    with pytest.raises(FileExistsError):
        _ = prepare_data.stage_data(source, destination=destination)

    assert not list(destination.iterdir())


def test_staging_refuses_a_destination_inside_its_source(tmp_path: Path) -> None:
    source = _release(tmp_path / "release")

    with pytest.raises(ValueError, match="must not overlap"):
        _ = prepare_data.stage_data(source, destination=source / "staged")

    assert not (source / "staged").exists()


@pytest.mark.parametrize(
    ("horizontal", "match"),
    [("X,Y\n", "is empty: w1"), ("X,Y\n,1\n", "centroid is missing: w1")],
)
def test_the_map_refuses_a_well_with_no_position(
    tmp_path: Path,
    horizontal: str,
    match: str,
) -> None:
    source = _release(tmp_path / "release", horizontal=horizontal)

    with pytest.raises(ValueError, match=match):
        _ = prepare_data.geographic_map(source / "train")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
