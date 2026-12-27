"""Check the report: the in-loop metric, the summary of every step, and the driver."""

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import NotRequired, TypedDict, cast

import argparse
import json
import math
import sys

from configgle import PartialConfig
from treekle import ReadError, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model import data
from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.batch import PackedBatch
from priml.baselines.craftax.world_model.data import StratifiedWindows
from priml.baselines.craftax.world_model.experiments import exp_smoke
from priml.baselines.craftax.world_model.metric import MODALITIES
from priml.baselines.craftax.world_model.model import WorldModel
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import (
    baselines,
    curves,
    data_eval,
    dream,
    engine_checks,
    report,
)
from priml.baselines.craftax.world_model.scripts.reports import (
    BaselinesReport,
    EngineChecks,
    TilesReport,
    WandbReport,
)
from priml.baselines.craftax.world_model.scripts.testing import help_text


SMOKE: str = "priml.baselines.craftax.world_model.experiments.exp_smoke"


def test_validation_metric_scores_a_seeds_windows_with_the_steps_scorer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _smoke_corpus(tmp_path)
    config = exp_smoke()
    config.base_dir = tmp_path
    config.step.target_nll_fn = PartialConfig(_action_nll)
    validation = config.dataset.validation
    assert isinstance(validation, StratifiedWindows.Config)
    validation.batches = 1
    finalized = config.copy_tree().finalize()
    placed: list[torch.device | str | None] = []
    monkeypatch.setattr(data, "get_device", partial(_placed_on_cpu, placed=placed))
    metrics, other = (
        report.validation_metric(
            _MODEL,
            finalized,
            device=torch.device("cpu"),
            sampler_seed=seed,
        )
        for seed in (0, 1)
    )
    assert all(key.startswith("val/") for key in metrics)
    assert {"val/nats_per_decision_natural", "val/zstd19_bpb"} <= set(metrics)
    assert other["val/bpb"] != metrics["val/bpb"]
    assert finalized.dataset.sampler_seed == exp_smoke().dataset.sampler_seed
    assert set(placed) == {torch.device("cpu")}


def test_summarize_reads_every_step_and_spreads_over_checkpoints(
    tmp_path: Path,
) -> None:
    for name, nats, own in (("a", 4.0, 0), ("b", 6.0, 1)):
        _write(tmp_path / f"baselines-{name}.json", _baselines(beats=name == "a"))
        _write(tmp_path / f"engine-checks-{name}.json", {"all_passed": True})
        _write(tmp_path / f"data-eval-{name}.json", _tiles(nats))
        for windows in (0, 1):
            shift = float(windows != own)
            _write(
                tmp_path / f"evalonly-{name}-on-v{windows}.json",
                _in_loop(nats + shift),
            )
    dreams = tmp_path / "dreams-a"
    dreams.mkdir()
    _write(dreams / "report.json", {"distance": {"action_tv": 0.25}, "run": {}})
    summary = report.summarize(tmp_path, names=["a", "b"], own=[0, 1], windows=[0, 1])
    assert summary["criterion_1_stable"] is None
    criterion3 = summary["criterion_3_beats_baselines"]["a"]
    assert criterion3 is not None
    assert criterion3["beats"]["cells"]
    assert summary["criterion_4_engine_checks"] == {"a": True, "b": True}
    assert summary["dreams"]["b"] is None
    sigma = summary["sigma"]
    assert "own_windows" in sigma
    assert "same_windows" in sigma
    assert "same_windows_pooled_seed_sd" in sigma
    assert "window_set_sd_of_means" in sigma
    assert "common_natural_tiles" in sigma
    own = sigma["own_windows"]["nats_per_decision_natural"]
    assert own["values"] == [4.0, 6.0]
    assert own["sd"] == pytest.approx(2**0.5)
    assert own["sd_over_mean"] == pytest.approx(2**0.5 / 5.0)
    assert sigma["same_windows"]["v0"]["nats_per_decision_natural"]["values"] == [
        4.0,
        7.0,
    ]
    assert sigma["same_windows_pooled_seed_sd"] == pytest.approx(cast(float, 2.5**0.5))
    assert sigma["window_set_sd_of_means"] == pytest.approx(0.0)
    board = sigma["common_natural_tiles"]["nll"]["board"]
    assert board["mean"] == pytest.approx(0.01 * 8 * math.log(2))
    text = report.render(summary, names=["a", "b"])
    assert "| 3. a beats the trivial baselines | pass |" in text
    assert "| 3. b beats the trivial baselines | FAIL |" in text
    assert "| 1. Training stable | not measured |" in text
    assert "| a | action_tv | 0.25 |" in text
    assert "| board | 0.055452 +- 0 | 0.055452 +- 0 |" in text


def test_a_single_window_set_has_no_spread_between_sets(tmp_path: Path) -> None:
    for name, nats in (("a", 4.0), ("b", 6.0)):
        _write(tmp_path / f"evalonly-{name}-on-v0.json", _in_loop(nats))
    summary = report.summarize(tmp_path, names=["a", "b"], own=[0, 1], windows=[0])
    sigma = summary["sigma"]
    assert "own_windows" not in sigma
    assert "same_windows" in sigma
    assert sigma["same_windows"]["v0"]["zstd19_bpb"] == 0.1
    assert sigma.get("same_windows_pooled_seed_sd") == pytest.approx(2**0.5)
    assert sigma.get("window_set_sd_of_means", 0.0) is None


def test_the_report_puts_each_number_under_its_column(tmp_path: Path) -> None:
    _write(tmp_path / "wandb-report.json", {"runs": [_training_run()]})
    _write(tmp_path / "baselines-b.json", _baselines(beats=True))
    _write(tmp_path / "engine-checks-b.json", {"all_passed": False})
    for name, nats in (("a", 4.0), ("b", 6.0)):
        _write(tmp_path / f"data-eval-{name}.json", _tiles(nats))
        for windows in (0, 1):
            path = tmp_path / f"evalonly-{name}-on-v{windows}.json"
            _write(path, _in_loop(nats + windows))
    names = ["a", "b"]
    summary = report.summarize(tmp_path, names=names, own=[0, 1], windows=[0, 1])
    lines = report.render(summary, names=names).splitlines()
    assert len([line for line in lines if line.startswith("#")]) == 6
    assert set(lines) >= {
        "| 1. Training stable | pass |",
        "| 2. Every modality's validation NLL fell | pass |",
        "| 4. b passes the engine checks | FAIL |",
        "| b | reward | 0.01 | 0.1 |",
        "| b | cells (copy baseline) | 0.99 | 0.8 |",
        "| abc | 9 | True | 0 | 5/5 | 1.5 | 30 | 99 |",
        "| own windows, natural mix | 4, 7 | 5.5 | 2.1213 |",
        "| windows v0, natural mix | 4, 6 | 5 | 1.4142 |",
        "| common tiles | 4, 6 | 5 | 1.4142 |",
        "| Modality | own windows | windows v0 | windows v1 | common tiles |",
        "same windows pooled seed sd: 1.4142",
        "window set sd of means: 0.70711",
    }


def test_summarize_needs_an_own_seed_for_each_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="shorter"):
        report.summarize(tmp_path, names=["a", "b"], own=[0], windows=[0])


@pytest.mark.parametrize(
    "step",
    [
        "wandb-report.json",
        "baselines-a.json",
        "engine-checks-a.json",
        "dreams-a/report.json",
        "data-eval-a.json",
    ],
)
def test_summarize_refuses_a_step_whose_file_lacks_what_it_reads(
    tmp_path: Path,
    step: str,
) -> None:
    (tmp_path / "dreams-a").mkdir()
    _write(tmp_path / step, {})
    with pytest.raises(ReadError):
        report.summarize(tmp_path, names=["a"], own=[0], windows=[0])


@pytest.mark.parametrize(
    "trends",
    [
        {m: m != "done" for m in MODALITIES},
        {m: True for m in MODALITIES if m != "done"},
    ],
    ids=["one_rose", "one_unlogged"],
)
def test_criterion_2_needs_every_modality_logged_and_fallen(
    tmp_path: Path,
    trends: dict[str, bool],
) -> None:
    trend = {m: {"decreased": d, "monotone": d} for m, d in trends.items()}
    runs = [_training_run() | {"modalities": trend}]
    _write(tmp_path / "wandb-report.json", {"runs": runs})
    summary = report.summarize(tmp_path, names=["a"], own=[0], windows=[0])
    assert summary["criterion_2_every_modality_decreased"] is False


def test_summarize_reads_the_training_criteria_from_wandb(tmp_path: Path) -> None:
    unread = report.summarize(tmp_path, names=["a"], own=[0], windows=[0])
    assert unread["criterion_2_every_modality_decreased"] is None
    run = _training_run()
    _write(tmp_path / "wandb-report.json", {"runs": [run]})
    summary = report.summarize(tmp_path, names=["a"], own=[0], windows=[0])
    assert summary["criterion_1_stable"] is True
    assert summary["criterion_2_every_modality_decreased"] is True
    text = report.render(summary, names=["a"])
    assert "| abc | 9 | True | 0 | 5/5 | 1.5 | 30 | 99 |" in text
    _write(tmp_path / "wandb-report.json", {"runs": [run | {"unrecovered_spikes": 1}]})
    unstable = report.summarize(tmp_path, names=["a"], own=[0], windows=[0])
    assert unstable["criterion_1_stable"] is False


def test_summarize_reads_the_names_and_seeds_of_the_runs_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: dict[str, object] = {
        "names": ["a", "b"],
        "sampler_seeds": "0,1",
        "windows": [0, 1],
    }
    _write(tmp_path / "settings.json", settings)
    for name, own in (("a", 0), ("b", 1)):
        for windows in (0, 1):
            nats = 4.0 if windows == own else 9.0
            _write(tmp_path / f"evalonly-{name}-on-v{windows}.json", _in_loop(nats))
    monkeypatch.setattr(
        sys,
        "argv",
        ["report.py", "--summarize", "--output", str(tmp_path)],
    )
    assert report.main() == 0
    summary = json_loads((tmp_path / "summary.json").read_text(), report.Summary)
    assert set(summary["criterion_4_engine_checks"]) == {"a", "b"}
    sigma = summary["sigma"]
    assert "own_windows" in sigma
    assert sigma["own_windows"]["nats_per_decision_natural"]["values"] == [4.0, 4.0]
    # Seeds on the command line would contradict the run's own.
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--sampler-seeds", "0,0"])
    with pytest.raises(SystemExit):
        report.main()


def test_a_run_given_no_seeds_is_summarized_on_seed_0s_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: dict[str, object] = {"names": ["a"], "sampler_seeds": "", "windows": [0]}
    _write(tmp_path / "settings.json", settings)
    _write(tmp_path / "evalonly-a-on-v0.json", _in_loop(4.0))
    argv = ["report.py", "--summarize", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert report.main() == 0
    summary = json_loads((tmp_path / "summary.json").read_text(), report.Summary)
    assert "own_windows" in summary["sigma"]
    _write(tmp_path / "settings.json", {"names": ["a"]})
    with pytest.raises(ReadError):
        report.main()


@pytest.mark.parametrize("flags", [(), ("--output", "out", "--skip", "everything")])
def test_main_needs_an_output_and_steps_it_has(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    monkeypatch.chdir(tmp_path)
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    _argv(monkeypatch, checkpoint, *flags, root=tmp_path)
    with pytest.raises(SystemExit):
        report.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(report.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


@pytest.mark.parametrize(
    "flags",
    [
        ("--names", "a,b"),
        ("--sampler-seeds", "0,1"),
        ("--wandb-runs", "x,y"),
        ("absent.pt",),
        ("--summarize",),
    ],
)
def test_main_refuses_flags_that_do_not_fit_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    checkpoint = tmp_path / "step.pt"
    checkpoint.write_bytes(b"")
    output = tmp_path / "report"
    monkeypatch.chdir(tmp_path)
    argv = ["report.py", str(checkpoint), *flags, "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        report.main()
    assert not output.exists()


def test_children_pass_flags_their_scripts_parse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(report, "_child", _recording(calls))
    parser = argparse.ArgumentParser()
    report._add_arguments(parser)
    flags = cast(
        "report.Flags",
        parser.parse_args(["c.pt", "--override", "a=1", "--output", str(tmp_path)]),
    )
    checkpoint = report.Checkpoint(name="s1", path=Path("c.pt"), sampler_seed=1)
    failed = report._children(
        checkpoint,
        flags=flags,
        corpus=Path("corpus.json"),
        output=tmp_path,
    )
    assert failed == []
    assert [script for script, _ in calls] == ["engine_checks.py", "dream.py"]
    checks_parser, dream_parser = argparse.ArgumentParser(), argparse.ArgumentParser()
    engine_checks._add_arguments(checks_parser)
    dream._add_arguments(dream_parser)
    checks = cast("engine_checks.Flags", checks_parser.parse_args(calls[0][1]))
    dreams = cast("dream.Flags", dream_parser.parse_args(calls[1][1]))
    for child in (checks, dreams):
        assert child.checkpoint == Path("c.pt")
        assert child.corpus == Path("corpus.json")
        assert child.override == ["a=1", "dataset.sampler_seed=1"]
        assert (child.experiment, child.device) == (flags.experiment, flags.device)
    assert checks.output == tmp_path / "engine-checks-s1.json"
    assert dreams.output == tmp_path / "dreams-s1"
    assert (dreams.rows, dreams.decisions, dreams.seed) == (256, 4_000, 0)


@pytest.mark.parametrize(("flags", "tile_seed"), [((), 0), (("--tile-seed", "3"), 3)])
def test_main_scores_a_checkpoint_and_writes_the_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
    tile_seed: int,
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    tiled: list[tuple[Path, int, int, int, int, int]] = []
    clock = [20.0]

    def tiles(
        model: WorldModel,
        corpus: Path,
        *,
        t_g: int,
        s_max: int,
        count: int,
        seed: int,
        cached_decisions: int,
    ) -> tuple[dict[str, object], int]:
        assert model is _MODEL
        tiled.append((corpus, t_g, s_max, count, seed, cached_decisions))
        clock[0] = 27.0
        return _tiles(5.0), 9

    def baseline(
        model: WorldModel,
        config: object,
        *,
        device: torch.device,
    ) -> tuple[dict[str, object], dict[str, object]]:
        assert (model, config, device) == (_MODEL, _CONFIG, torch.device("cpu"))
        return _baselines(beats=True), {"batches": 2}

    windows: list[int] = []

    def matrix(
        model: WorldModel,
        config: object,
        *,
        device: torch.device,
        sampler_seed: int,
    ) -> dict[str, object]:
        assert (model, config, device) == (_MODEL, _CONFIG, torch.device("cpu"))
        windows.append(sampler_seed)
        return _in_loop(4.0 + sampler_seed)

    monkeypatch.setattr(data_eval, "evaluate", tiles)
    monkeypatch.setattr(baselines, "evaluate", baseline)
    monkeypatch.setattr(report, "validation_metric", matrix)
    monkeypatch.setattr(report, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    output = tmp_path / "new" / "report"
    _argv(
        monkeypatch,
        checkpoint,
        "--skip",
        "engine",
        "--skip",
        "dreams",
        "--window-seeds",
        "0,1",
        *flags,
        "--output",
        str(output),
        root=tmp_path,
    )
    assert report.main() == 0
    names = {path.name for path in output.iterdir()}
    assert names == {
        "settings.json",
        "baselines-s0.json",
        "data-eval-s0.json",
        "evalonly-s0-on-v0.json",
        "evalonly-s0-on-v1.json",
        "summary.json",
        "report.md",
    }
    assert tiled == [(Path("corpora/smoke.json"), 32, 4, 4, tile_seed, 7)]
    assert windows == [0, 1]
    scored = json_loads((output / "data-eval-s0.json").read_text(), TilesReport)
    assert "run" in scored
    assert scored["run"]["overrides"] == [
        f"base_dir={tmp_path}",
        "dataset.sampler_seed=0",
    ]
    assert (scored["run"]["tiles_available"], scored["run"]["t_g"]) == (9, 32)
    assert scored["run"]["checkpoint"] == str(checkpoint)
    assert scored["run"]["experiment"] == SMOKE
    assert scored["run"]["corpus"] == "corpora/smoke.json"
    assert scored["run"]["seconds"] == 27.0 - 20.0
    baseline_artifact = json_loads(
        (output / "baselines-s0.json").read_text(),
        _BaselineArtifact,
    )
    assert baseline_artifact["run"] == {
        "checkpoint": str(checkpoint),
        "experiment": SMOKE,
        "overrides": [f"base_dir={tmp_path}", "dataset.sampler_seed=0"],
        "batches": 2,
    }
    summary = json_loads((output / "summary.json").read_text(), report.Summary)
    sigma = summary["sigma"]
    assert set(sigma) >= {"own_windows", "same_windows", "common_natural_tiles"}
    assert "own_windows" in sigma
    assert sigma["own_windows"]["nats_per_decision_natural"]["values"] == [4.0]
    (output / "summary.json").unlink()
    argv = ["report.py", "--summarize", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    assert report.main() == 0
    rebuilt = json_loads((output / "summary.json").read_text(), report.Summary)
    assert rebuilt == summary


@pytest.mark.cli_python_subprocess
def test_a_failed_child_is_named_and_the_summary_still_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "engine_checks.py").write_text("raise SystemExit(3)\n")
    monkeypatch.setattr(report, "_THIS", scripts / "report.py")
    output = tmp_path / "report"
    _argv(
        monkeypatch,
        checkpoint,
        *("--skip", "baselines", "--skip", "tiles", "--skip", "matrix"),
        *("--skip", "dreams", "--output", str(output)),
        root=tmp_path,
    )
    assert report.main() == 1
    printed = capsys.readouterr().out
    assert "Failed: s0 engine_checks.py." in printed
    summary = json_loads((output / "summary.json").read_text(), report.Summary)
    # The checks crashed: criterion 4 failed, it was not left unmeasured.
    assert summary["criterion_4_engine_checks"] == {"s0": False}
    report_md = (output / "report.md").read_text()
    assert "| 4. s0 passes the engine checks | FAIL |" in report_md


def test_main_reports_wandb_runs_and_names_a_crashed_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    monkeypatch.setattr(report, "_child", _crashing)
    projects: list[tuple[str, str]] = []
    monkeypatch.setattr(curves, "run_history", partial(_history, projects=projects))
    output = tmp_path / "report"
    _argv(
        monkeypatch,
        checkpoint,
        *("--skip", "baselines", "--skip", "tiles", "--skip", "matrix"),
        *("--skip", "dreams", "--wandb-runs", "abc", "--output", str(output)),
        root=tmp_path,
    )
    assert report.main() == 1
    assert projects == [("craftax-world-model", "abc")]
    assert "Failed: s0 engine_checks.py." in capsys.readouterr().out
    wandb = json_loads((output / "wandb-report.json").read_text(), dict[str, object])
    assert wandb["project"] == "craftax-world-model"
    checks = (output / "engine-checks-s0.json").read_text()
    assert json_loads(checks, dict[str, object]) == {
        "all_passed": False,
        "exit_status": 3,
    }
    summary = json_loads((output / "summary.json").read_text(), report.Summary)
    assert summary["training"]["abc"]["last_logged_step"] == 2
    assert summary["criterion_4_engine_checks"] == {"s0": False}


def test_child_runs_the_sibling_script_and_returns_its_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(report, "subprocess", _FakeSubprocess(commands, status=3))
    status = report._child("dream.py", ["c.pt", "--rows", "2"], name="s0", clock=0.0)
    assert status == 3
    script = str(Path(report.__file__).resolve().with_name("dream.py"))
    assert commands == [[sys.executable, script, "c.pt", "--rows", "2"]]
    assert "s0: dream.py (exit 3) done" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("engine", "engine_status", "dream_status", "verdict"),
    [(False, 0, 0, None), (False, 0, 3, None), (True, 0, 3, True), (True, 3, 0, False)],
)
def test_main_preserves_engine_verdict_and_finishes_after_child_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    engine: bool,
    engine_status: int,
    dream_status: int,
    verdict: bool | None,
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    output = tmp_path / "report"
    process = _ReportProcess(
        checkpoint=checkpoint,
        output=output,
        engine_status=engine_status,
        dream_status=dream_status,
    )
    monkeypatch.setattr(report, "subprocess", process)
    monkeypatch.setattr(report, "time", SimpleNamespace(monotonic=lambda: 100.0))
    _argv(
        monkeypatch,
        checkpoint,
        *("--skip", "baselines", "--skip", "tiles", "--skip", "matrix"),
        *([] if engine else ["--skip", "engine"]),
        "--output",
        str(output),
        root=tmp_path,
    )
    assert report.main() == int(bool(engine_status or dream_status))
    assert process.scripts == (["engine_checks.py"] if engine else []) + ["dream.py"]
    summary = json_loads((output / "summary.json").read_text(), report.Summary)
    assert summary["criterion_4_engine_checks"] == {"s0": verdict}
    assert summary["dreams"] == {
        "s0": None if dream_status else {"distance": {}, "run": {}},
    }
    assert (output / "report.md").read_text()
    checks_path = output / "engine-checks-s0.json"
    assert checks_path.exists() == engine
    if engine:
        checks = json_loads(checks_path.read_text(), _EngineArtifact)
        assert checks["all_passed"] == verdict
        if engine_status:
            assert checks.get("exit_status") == engine_status
        else:
            assert checks.get("checkpoint") == str(checkpoint)
            assert checks.get("corpus") == "corpora/smoke.json"
            assert "exit_status" not in checks


def test_main_persists_multiple_wandb_runs_and_the_applied_spike_rule(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _checkpoint(tmp_path, monkeypatch)
    projects: list[tuple[str, str]] = []
    monkeypatch.setattr(
        curves,
        "run_history",
        partial(_spike_history, projects=projects),
    )
    output = tmp_path / "report"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report.py",
            str(checkpoint),
            str(checkpoint),
            "--experiment",
            SMOKE,
            "--override",
            f"base_dir={tmp_path}",
            "--device",
            "cpu",
            *(flag for step in report.STEPS for flag in ("--skip", step)),
            "--wandb-runs",
            "abc,def",
            "--output",
            str(output),
        ],
    )
    assert report.main() == 0
    assert projects == [("craftax-world-model", "abc"), ("craftax-world-model", "def")]
    artifact = json_loads((output / "wandb-report.json").read_text(), _WandbArtifact)
    assert artifact["project"] == "craftax-world-model"
    assert artifact["rule"] == curves.SpikeRule(
        history=20,
        ratio=1.3,
        horizon=50,
        recovery=1.05,
    )
    assert [run["run"] for run in artifact["runs"]] == ["abc", "def"]
    assert [len(run["spikes"]) for run in artifact["runs"]] == [1, 1]
    assert [run["unrecovered_spikes"] for run in artifact["runs"]] == [1, 0]
    summary = json_loads((output / "summary.json").read_text(), report.Summary)
    assert set(summary["training"]) == {"abc", "def"}
    assert summary["training"]["abc"]["unrecovered_spikes"] == 1
    assert summary["training"]["def"]["unrecovered_spikes"] == 0
    assert summary["criterion_1_stable"] is False
    assert (output / "report.md").read_text()


class _BaselineRun(TypedDict):
    """Persisted baseline settings, including fields the summary omits."""

    checkpoint: str
    experiment: str
    overrides: list[str]
    batches: int


class _BaselineArtifact(BaselinesReport):
    """Baseline results together with their persisted provenance."""

    run: _BaselineRun


class _EngineArtifact(EngineChecks):
    """Engine measurements or the parent's crash report."""

    checkpoint: NotRequired[str]
    corpus: NotRequired[str]
    exit_status: NotRequired[int]


class _WandbArtifact(WandbReport):
    """Training results together with the rule that produced them."""

    project: str
    rule: curves.SpikeRule


class _ReportProcess:
    """Parse actual child commands without starting external model processes."""

    def __init__(
        self,
        *,
        checkpoint: Path,
        output: Path,
        engine_status: int,
        dream_status: int,
    ) -> None:
        self.scripts: list[str] = []
        self._checkpoint = checkpoint
        self._output = output
        self._engine_status = engine_status
        self._dream_status = dream_status

    def run(self, command: list[str], *, check: bool) -> "_Completed":
        assert not check
        assert command[0] == sys.executable
        script = Path(command[1])
        assert script.parent == Path(report.__file__).resolve().parent
        self.scripts.append(script.name)
        parser = argparse.ArgumentParser()
        flags: engine_checks.Flags | dream.Flags
        if script.name == "engine_checks.py":
            engine_checks._add_arguments(parser)
            flags = cast("engine_checks.Flags", parser.parse_args(command[2:]))
            assert flags.output == self._output / "engine-checks-s0.json"
            if self._engine_status == 0:
                _write(
                    flags.output,
                    {
                        "all_passed": True,
                        "checkpoint": str(flags.checkpoint),
                        "corpus": str(flags.corpus),
                    },
                )
            status = self._engine_status
        else:
            assert script.name == "dream.py"
            dream._add_arguments(parser)
            flags = cast("dream.Flags", parser.parse_args(command[2:]))
            assert flags.output == self._output / "dreams-s0"
            if self._dream_status == 0:
                flags.output.mkdir()
                _write(flags.output / "report.json", {"distance": {}, "run": {}})
            status = self._dream_status
        assert flags.checkpoint == self._checkpoint
        assert flags.corpus == Path("corpora/smoke.json")
        assert flags.experiment == SMOKE
        assert flags.device == "cpu"
        assert flags.override == [
            f"base_dir={self._checkpoint.parent}",
            "dataset.sampler_seed=0",
        ]
        return _Completed(status)


def _spike_history(
    project: str,
    run: str,
    *,
    projects: list[tuple[str, str]],
) -> list[dict[str, object]]:
    """Return separate recovered and unrecovered histories at the W&B boundary."""
    projects.append((project, run))
    losses = [1.0] * 20 + [1.4, 1.1 if run == "abc" else 1.0]
    return [{"_step": step, "train/loss": loss} for step, loss in enumerate(losses, 1)]


class _Completed:
    """Stand in for ``subprocess.CompletedProcess``."""

    def __init__(self, returncode: int) -> None:
        self.returncode = returncode


class _FakeSubprocess:
    """Stand in for ``subprocess``, recording each command it runs."""

    def __init__(self, commands: list[list[str]], *, status: int) -> None:
        self._commands = commands
        self._status = status

    def run(self, command: list[str], *, check: bool) -> _Completed:
        assert not check
        self._commands.append(command)
        return _Completed(self._status)


def _crashing(script: str, arguments: Sequence[str], *, name: str, clock: float) -> int:
    """Stand in for ``report._child``: every child crashes before writing."""
    del script, arguments, name, clock
    return 3


def _history(
    project: str,
    run: str,
    *,
    projects: list[tuple[str, str]],
) -> list[dict[str, object]]:
    """Stand in for ``curves.run_history`` with two finite updates."""
    projects.append((project, run))
    return [{"_step": 1, "train/loss": 2.0}, {"_step": 2, "train/loss": 1.0}]


def _recording(calls: list[tuple[str, list[str]]]) -> Callable[..., int]:
    """Return a stand-in for ``report._child`` that records each script and its flags."""

    def child(script: str, arguments: Sequence[str], *, name: str, clock: float) -> int:
        del clock
        assert name == "s1"
        calls.append((script, list(arguments)))
        return 0

    return child


def _argv(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: Path,
    *flags: str,
    root: Path,
) -> None:
    """Set ``sys.argv`` to score ``checkpoint`` as ``exp_smoke`` on the CPU."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "report.py",
            str(checkpoint),
            *("--experiment", SMOKE, "--override", f"base_dir={root}"),
            *("--device", "cpu", "--tiles", "4"),
            *flags,
        ],
    )


_MODEL = cast("WorldModel", torch.nn.Linear(1, 1))
"""The model the stand-in loader returns."""

_CONFIG = SimpleNamespace(
    dataset=SimpleNamespace(
        corpus="corpora/smoke.json",
        t_g=32,
        s_max=4,
        cached_decisions=7,
    ),
    step=SimpleNamespace(dtype_autocast=None),
)
"""The experiment config the stand-in loader returns, as much as the steps read."""


def _checkpoint(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write an empty checkpoint the stand-in for ``load_trained`` loads; return it."""
    path = root / "step.pt"
    path.write_bytes(b"")

    def load_trained(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: Sequence[str],
        device: torch.device,
    ) -> tuple[WorldModel, object]:
        assert (experiment, checkpoint, device) == (SMOKE, path, torch.device("cpu"))
        assert overrides[-1].startswith("dataset.sampler_seed=")
        return _MODEL, _CONFIG

    monkeypatch.setattr(report, "load_trained", load_trained)
    return path


def _placed_on_cpu(
    device: torch.device | str | None,
    *,
    placed: list[torch.device | str | None],
) -> torch.device:
    """Stand in for ``get_device``: record what was asked for; give the CPU."""
    placed.append(device)
    return torch.device("cpu")


def _action_nll(model: torch.nn.Module, media: object) -> torch.Tensor:
    """Stand in for ``craftax_target_nll``: each record's slots a tenth nat per action."""
    assert model is _MODEL
    assert isinstance(media, PackedBatch)
    assert torch.is_inference_mode_enabled()
    schema = craftax_schema()
    width = 1 + len(schema.prefix_names) + schema.frame_slots
    actions = media.action.flatten()[media.job_at.long()].float()
    return ((actions[:, None] + 1) / 10).expand(-1, width).flatten()


def _smoke_corpus(root: Path) -> None:
    """Publish one training and one validation shard where ``exp_smoke`` reads them."""
    archive = root / str(exp_smoke().dataset.working_dir).lstrip("/")
    entries: list[tuple[Path, ManifestLine]] = []
    for split, name in enumerate(("train", "val")):
        directory = archive / name / "arm0" / "w0"
        directory.mkdir(parents=True)
        episodes = [
            _episode(12 + 5 * i, seed=10 * split + i, split=split) for i in range(3)
        ]
        line = write_shard(directory, index=0, episodes=episodes, provenance={})
        entries.append((directory, line))
    write_corpus(archive / "corpora" / "smoke.json", entries=entries)


def _episode(decisions: int, *, seed: int, split: int) -> Episode:
    """Return an episode of random valid frames that ends in a death."""
    schema = craftax_schema()
    generator = torch.Generator().manual_seed(seed)
    cells = torch.stack(
        [
            torch.randint(0, field.valid, (decisions, 99), generator=generator)
            for field in schema.cell_fields
        ],
        dim=-1,
    )
    aux = torch.stack(
        [
            torch.randint(low - 155, high - 154, (decisions,), generator=generator)
            for low, high in schema.scalar_ranges
        ],
        dim=-1,
    )
    reward = torch.randint(0, 3, (decisions,), generator=generator).short()
    reward[-1] = -1
    return Episode(
        receipt=Receipt(
            world_seed=seed,
            sampling_seed=0,
            initial_state_hash=0,
            arm=0,
            split=split,
        ),
        actions=torch.randint(0, 43, (decisions,), generator=generator).byte(),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=cells.byte(),
        aux=aux.short(),
        reward=reward,
        done=torch.arange(decisions) == decisions - 1,
        summary={"death": 1, "timeout": 0},
    )


def _baselines(*, beats: bool) -> dict[str, object]:
    """Return a baselines report the model wins or loses throughout."""
    return {
        "beats": {"action": beats, "reward": beats, "done": beats, "cells": beats},
        "model_nll": {"action": 0.5, "reward": 0.01, "done": 0.0},
        "empirical_nll": {"action": 2.0, "reward": 0.1, "done": 0.002},
        "cell_accuracy": {"model": 0.99, "copy": 0.8},
    }


def _training_run() -> dict[str, object]:
    """Return run ``abc``'s W&B report: stable, every modality fallen."""
    return {
        "run": "abc",
        "last_step": 9,
        "eval_steps": [5, 9],
        "loss_finite": True,
        "grad_norm_finite": True,
        "unrecovered_spikes": 0,
        "spikes": [],
        "logged": {},
        "grad_norm_first_last_max": [2.0, 1.0, 2.0],
        "clip_fraction_last": 0.5,
        "max_attention_logit_max": 9.0,
        "modalities": {
            m: {"decreased": True, "monotone": m != "done"} for m in MODALITIES
        },
        "timing": {
            "dt_median_seconds": 1.5,
            "eval_total_seconds": 30.0,
            "runtime_seconds": 99.0,
        },
    }


def _in_loop(nats: float) -> dict[str, object]:
    """Return an in-loop evaluation scoring ``nats`` per decision in the natural mix."""
    return {
        "val/nats_per_decision_natural": nats,
        "val/bpb": nats / 1000,
        "val/zstd19_bpb": 0.1,
        **{f"val/bpb/{m}": 0.01 for m in MODALITIES},
    }


def _tiles(nats: float) -> dict[str, object]:
    """Return a data_eval report of ``nats`` per decision over 100 decisions."""
    metric = {"nats_per_decision": nats, "bpb": nats / 1000}
    return {"metric": metric | {f"bpb/{m}": 0.01 for m in MODALITIES}, "decisions": 100}


def _write(path: Path, value: dict[str, object]) -> None:
    """Write one step's JSON output."""
    path.write_text(json.dumps(value))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
