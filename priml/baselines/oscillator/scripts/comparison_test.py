"""Check the comparison CLI's outputs, refusals, and flags."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Final, cast

import argparse
import platform
import re
import shutil
import stat

from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.oscillator import experiments
from priml.baselines.oscillator.benchmark import ForecastStudy
from priml.baselines.oscillator.scripts import comparison
from priml.baselines.oscillator.train_step import DLinearForecast, RidgeCorrection


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_smoke_run_writes_configs_records_and_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(comparison, "_git", _fake_git)
    monkeypatch.setattr(ForecastStudy, "run", _canned_run)
    smoke = experiments.exp_smoke()
    assert isinstance(smoke.method, DLinearForecast.Config)
    smoke.method.updates = 1
    monkeypatch.setattr(experiments, "exp_smoke", lambda: smoke)
    directory = tmp_path / "nested" / "run"
    argv = ["--directory", str(directory), "--experiments", "exp_smoke", "--seeds", "7"]
    assert comparison.main(argv) == 0
    assert not directory.stat().st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    labels = [f"{case}-exp_smoke-7" for case in ("matched", "mismatched")]
    assert sorted(path.name for path in directory.iterdir()) == sorted(
        [f"{label}.{suffix}" for label in labels for suffix in ("json", "txt")]
        + ["comparison.json"],
    )
    report = json_loads((directory / "comparison.json").read_text(), dict[str, object])
    assert report["experiments"] == ["exp_smoke"]
    assert report["seeds"] == [7]
    assert report["python"] == platform.python_version()
    assert report["platform"] == platform.platform()
    assert report["torch"] == str(torch.__version__)
    assert report["torch_threads"] == torch.get_num_threads()
    assert report["git_head"] == "rev-parse HEAD"
    assert report["git_status"] == "status --short"
    runs = from_plain(report["runs"], list[dict[str, object]])
    assert [run["case"] for run in runs] == ["matched", "mismatched"]
    for run in runs:
        elapsed = run["elapsed_seconds"]
        assert isinstance(elapsed, float)
        assert 0 <= elapsed < 60
    assert "sample_seed=606" in (directory / f"{labels[1]}.txt").read_text()
    assert runs[0] == json_loads(
        (directory / f"{labels[0]}.json").read_text(),
        dict[str, object],
    )
    hashes = from_plain(report["source_sha256"], dict[str, str])
    assert "priml/baselines/oscillator/scripts/comparison.py" in hashes
    assert "priml/baselines/etth1/model.py" in hashes
    assert "priml/train/train_step.py" in hashes
    assert "priml/baselines/oscillator/scripts/prepare_assets.py" in hashes
    assert capsys.readouterr().out.splitlines() == [
        *(f"Finished {label}" for label in labels),
        str(directory / "comparison.json"),
    ]


@pytest.mark.cli_git
def test_git_reports_the_checkout_revision() -> None:
    git = shutil.which("git")
    assert git is not None
    head = comparison._git(git, "rev-parse", "HEAD", cwd=_CWD)
    assert re.fullmatch(r"[0-9a-f]{40}", head)


def test_every_case_seed_and_recipe_is_run_labelled_and_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The study itself is stubbed; this pins the loop around it."""
    calls: list[list[str]] = []
    # Only the module's own reference: ``platform.platform()`` runs ``uname`` through
    # the real ``subprocess`` on its first call on x86.
    monkeypatch.setattr(
        comparison,
        "subprocess",
        SimpleNamespace(check_output=partial(_record_git, calls=calls)),
    )
    monkeypatch.setattr(ForecastStudy, "run", _canned_run)
    directory = tmp_path / "run"
    argv = ["--directory", str(directory), "--experiments", "exp_smoke", "exp000"]
    assert comparison.main([*argv, "--seeds", "7", "8"]) == 0
    report = json_loads((directory / "comparison.json").read_text(), dict[str, object])
    runs = from_plain(report["runs"], list[dict[str, object]])
    assert [(run["case"], run["experiment"], run["seed"]) for run in runs] == [
        (case, name, seed)
        for case in ("matched", "mismatched")
        for seed in (7, 8)
        for name in ("exp_smoke", "exp000")
    ]
    assert all(run["reference_cubic"] == 0.0 for run in runs[:4])
    assert all(run["reference_cubic"] == 0.4 for run in runs[4:])
    assert report["git_head"] == "rev-parse HEAD"
    git = shutil.which("git")
    assert calls == [[git, "rev-parse", "HEAD"], [git, "status", "--short"]]
    assert "seed=8," in (directory / "mismatched-exp000-8.txt").read_text()


def test_a_nonzero_data_offset_names_its_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        comparison,
        "subprocess",
        SimpleNamespace(check_output=partial(_record_git, calls=[])),
    )
    monkeypatch.setattr(ForecastStudy, "run", _canned_run)
    directory = tmp_path / "run"
    argv = ["--directory", str(directory), "--experiments", "exp_smoke"]
    assert (
        comparison.main([*argv, "--seeds", "7", "--data-seed-offsets", "0", "1000"])
        == 0
    )
    assert sorted(path.name for path in directory.glob("*.txt")) == [
        "matched-exp_smoke-7-data1000.txt",
        "matched-exp_smoke-7.txt",
        "mismatched-exp_smoke-7-data1000.txt",
        "mismatched-exp_smoke-7.txt",
    ]


def _record_git(
    command: list[str],
    *,
    cwd: Path,
    text: bool,
    calls: list[list[str]],
) -> str:
    assert text
    assert (cwd / "priml/baselines/oscillator/scripts/comparison.py").is_file()
    calls.append(command)
    return f" {' '.join(command[1:])}\n"


def _canned_run(study: ForecastStudy) -> dict[str, object]:
    return {
        "experiment": study.config.experiment_name,
        "seed": study.config.seed,
        "reference_cubic": study.config.data.reference.cubic,
    }


def _split_seed_run(study: ForecastStudy) -> dict[str, object]:
    return {
        "experiment": study.config.experiment_name,
        "seed": study.config.seed,
        "split_seeds": [
            stream.seed for stream in comparison._splits(study.config.data)
        ],
    }


def test_cli_refuses_to_overwrite_a_run(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        comparison.main(["--directory", str(tmp_path)])


def test_cli_rejects_an_unnormalized_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="normalized"):
        comparison.main(["--directory", f"{tmp_path}/a/../run"])
    assert not (tmp_path / "run").exists()


def test_cli_requires_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", _no_executable)
    with pytest.raises(RuntimeError, match="Git"):
        comparison.main(["--directory", str(tmp_path / "run")])
    assert not (tmp_path / "run").exists()


def test_cli_rejects_a_non_study_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(experiments, "exp_ridge", RidgeCorrection.Config, raising=False)
    with pytest.raises(TypeError, match="oscillator study"):
        comparison.main(
            ["--directory", str(tmp_path / "run"), "--experiments", "exp_ridge"],
        )
    assert not (tmp_path / "run").exists()


def test_cli_defaults_name_the_pilot_recipes_and_seeds() -> None:
    parser = argparse.ArgumentParser()
    comparison._add_arguments(parser)
    flags = cast(comparison._Flags, parser.parse_args([]))
    assert flags.experiments == ["exp000", "exp001", "exp002"]
    assert flags.seeds == [2021, 2022, 2023]
    assert flags.data_seed_offsets == [0]
    assert flags.cases == ["matched", "mismatched"]
    assert flags.directory == Path("/opt/scratch/artifacts/oscillator/pilot")
    chosen = ["--directory", "run", "--cases", "matched"]
    flags = cast(comparison._Flags, parser.parse_args(chosen))
    assert (flags.directory, flags.cases) == (Path("run"), ["matched"])
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--cases", "other"])


def test_cli_can_run_only_the_requested_simulator_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comparison, "_git", _fake_git)
    monkeypatch.setattr(ForecastStudy, "run", _canned_run)
    smoke = experiments.exp_smoke()
    monkeypatch.setattr(experiments, "exp_smoke", lambda: smoke)
    destination = tmp_path / "run"
    comparison.main(
        [
            "--directory",
            str(destination),
            "--experiments",
            "exp_smoke",
            "--seeds",
            "7",
            "--cases",
            "mismatched",
        ],
    )
    report = json_loads(
        (destination / "comparison.json").read_text(),
        dict[str, object],
    )
    records = from_plain(report["runs"], list[dict[str, object]])
    assert report["cases"] == ["mismatched"]
    assert len(records) == 1
    assert records[0]["case"] == "mismatched"
    assert smoke.data.reference.cubic != smoke.data.cheap.cubic
    assert records[0]["reference_cubic"] == smoke.data.reference.cubic
    assert not (destination / "matched-exp_smoke-7.json").exists()


@pytest.mark.parametrize(
    "repeated",
    [
        ["--experiments", "exp_smoke", "exp_smoke"],
        ["--seeds", "7", "7"],
        ["--data-seed-offsets", "0", "0"],
        # Offset 101 gives its train split offset 0's validation seed, 202.
        ["--data-seed-offsets", "0", "101"],
        ["--cases", "matched", "matched"],
    ],
)
def test_repeated_values_fail_before_creating_output(
    tmp_path: Path,
    repeated: list[str],
) -> None:
    destination = tmp_path / "run"
    with pytest.raises(SystemExit) as result:
        comparison.main(["--directory", str(destination), *repeated])
    assert result.value.code == 2
    assert not destination.exists()


def test_data_offsets_are_saved_and_shift_every_split_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(comparison, "_git", _fake_git)
    monkeypatch.setattr(ForecastStudy, "run", _split_seed_run)
    smoke = experiments.exp_smoke()
    smoke.data.synthetic.count = 4
    assert isinstance(smoke.method, DLinearForecast.Config)
    smoke.method.updates = 1
    monkeypatch.setattr(experiments, "exp_smoke", lambda: smoke)
    destination = tmp_path / "run"
    comparison.main(
        [
            "--directory",
            str(destination),
            "--experiments",
            "exp_smoke",
            "--seeds",
            "7",
            "--data-seed-offsets",
            "0",
            "1000",
        ],
    )
    report = json_loads(
        (destination / "comparison.json").read_text(),
        dict[str, object],
    )
    assert report["data_seed_offsets"] == [0, 1000]
    records = from_plain(report["runs"], list[dict[str, object]])
    assert [record["data_seed_offset"] for record in records] == [0, 0, 1000, 1000]
    assert records[0]["split_seeds"] == [101, 202, 303, 404, 505]
    assert records[2]["split_seeds"] == [1101, 1202, 1303, 1404, 1505]
    assert (destination / "matched-exp_smoke-7.json").exists()
    assert (destination / "matched-exp_smoke-7-data1000.json").exists()
    config = (destination / "matched-exp_smoke-7-data1000.txt").read_text()
    for seed in (1101, 1202, 1303, 1404, 1505):
        assert f"seed={seed:_}" in config


def test_cli_help_and_unknown_flags() -> None:
    with pytest.raises(SystemExit) as help_result:
        comparison.main(["--help"])
    assert help_result.value.code == 0
    with pytest.raises(SystemExit) as bad_flag:
        comparison.main(["--unknown"])
    assert bad_flag.value.code == 2


def _fake_git(git: str, *args: str, cwd: Path) -> str:
    del git, cwd
    return " ".join(args)


def _no_executable(name: str) -> None:
    del name


def test_records_are_indented_json_with_a_final_newline_and_a_tagged_nan(
    tmp_path: Path,
) -> None:
    path = tmp_path / "record.json"
    comparison._write_json(path, value={"case": "matched", "mse": float("nan")})
    assert path.read_text() == (
        '{\n  "case": "matched",\n  "mse": {\n    "py/float": "nan"\n  }\n}\n'
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
