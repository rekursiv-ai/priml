"""Tests that evaluation reports preserve their checkpoint inputs."""

from pathlib import Path

import hashlib
import pickle
import sys

from configgle.launch import resolve_config
from torch import nn
from treekle import json_loads

import numpy as np
import pytest
import torch

from priml.baselines.etth1 import experiments
from priml.baselines.etth1.data_test import fixture_config
from priml.baselines.etth1.experiments import exp_smoke
from priml.baselines.etth1.model import ReferenceLinear
from priml.baselines.etth1.scripts import evaluation
from priml.baselines.etth1.train_step import Etth1TrainLoop


@pytest.mark.parametrize("alias", ["direct", "hardlink", "symlink"])
def test_output_cannot_replace_best_selector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
) -> None:
    cfg = exp_smoke()
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    cfg = cfg.copy_tree().finalize()
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    checkpoint = checkpoints / "step_00000000.pt"
    torch.save(
        {
            "step": {
                "model": cfg.step.model.make().state_dict(),
                "timer_step": {"global_count": 0},
            },
        },
        f=checkpoint,
    )
    selector = checkpoints / "best.json"
    selector.write_text('{"metric": "total_loss", "step": 0}\n')
    before = selector.read_bytes()
    output = selector
    if alias != "direct":
        output = tmp_path / "report.json"
        if alias == "hardlink":
            output.hardlink_to(selector)
        else:
            output.symlink_to(selector)
    monkeypatch.setattr(experiments, "exp000", lambda: cfg)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--directory",
            str(cfg.dataset.working_dir),
            "--checkpoint",
            str(checkpoints),
            "--output",
            str(output),
        ],
    )
    with pytest.raises(ValueError, match="protected input artifact"):
        evaluation.main()
    assert selector.read_bytes() == before


@pytest.mark.parametrize("name", ["exp000", "exp001", "exp004"])
def test_evaluation_uses_selected_recipe(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = resolve_config(f"{experiments.__name__}.{name}")
    assert isinstance(cfg, Etth1TrainLoop.Config)
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    cfg = cfg.copy_tree().finalize()
    model = cfg.step.model.make()
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"step": {"model": model.state_dict(), "timer_step": {"global_count": 17}}},
        f=checkpoint,
    )
    expected = evaluation.evaluate(model, batches=cfg.dataset.make().test_dataloader())
    monkeypatch.setattr(experiments, name, lambda: cfg)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--experiment", name, "--checkpoint", str(checkpoint)],
    )
    assert evaluation.main() == 0
    report = json_loads(capsys.readouterr().out, dict[str, object])
    csv = tmp_path / "data" / "ETTh1.csv"
    assert report == {
        "experiment": name,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "step": 17,
        **expected,
    }


def test_scores_pool_every_window_and_average_over_batches() -> None:
    media = torch.arange(6 * 3 * 4, dtype=torch.float32).reshape(6, 3, 4)
    batches = [
        {"media": media[:2], "label": media[:2] - 1},
        {"media": media[2:], "label": media[2:] + 3},
    ]
    assert evaluation.evaluate(nn.Identity(), batches=batches) == {
        "mse": pytest.approx((2 * 1 + 4 * 9) / 6),
        "mae": pytest.approx((2 * 1 + 4 * 3) / 6),
        "mean_batch_mse": (1 + 9) / 2,
        "mean_batch_mae": (1 + 3) / 2,
        "batches": 2,
        "windows": 6,
        "elements": 6 * 3 * 4,
    }


def test_output_report_matches_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg, checkpoint = _smoke_checkpoint(tmp_path)
    monkeypatch.setattr(experiments, "exp000", lambda: cfg)
    directory = tmp_path / "reports" / "etth1"
    for name in ("first.json", "second.json"):
        output = directory / name
        _set_argv(monkeypatch, "--checkpoint", str(checkpoint), "--output", str(output))
        assert evaluation.main() == 0
        assert output.read_text() == capsys.readouterr().out


def test_output_cannot_replace_the_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, checkpoint = _smoke_checkpoint(tmp_path)
    monkeypatch.setattr(experiments, "exp000", lambda: cfg)
    csv = tmp_path / "data" / "ETTh1.csv"
    before = csv.read_bytes()
    _set_argv(monkeypatch, "--checkpoint", str(checkpoint), "--output", str(csv))
    with pytest.raises(ValueError, match="protected input artifact"):
        evaluation.main()
    assert csv.read_bytes() == before


def test_a_checkpoint_holding_code_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, checkpoint = _smoke_checkpoint(tmp_path)
    torch.save({"step": Path("unpickled")}, f=checkpoint)
    monkeypatch.setattr(experiments, "exp000", lambda: cfg)
    _set_argv(monkeypatch, "--checkpoint", str(checkpoint))
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        evaluation.main()


def test_a_checkpoint_must_be_named(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_argv(monkeypatch)
    with pytest.raises(SystemExit, match="2"):
        evaluation.main()


def test_selector_must_name_validation_loss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, checkpoint = _smoke_checkpoint(tmp_path)
    (checkpoint.parent / "best.json").write_text('{"metric": "mae", "step": 0}\n')
    monkeypatch.setattr(experiments, "exp000", lambda: cfg)
    _set_argv(monkeypatch, "--checkpoint", str(checkpoint.parent))
    with pytest.raises(ValueError, match="total_loss"):
        evaluation.main()


def test_experiment_must_build_an_etth1_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(experiments, "exp000", ReferenceLinear.Config)
    _set_argv(monkeypatch, "--checkpoint", "unused.pt")
    with pytest.raises(TypeError, match="ETTh1 experiment"):
        evaluation.main()


def test_evaluate_rejects_an_empty_test_split() -> None:
    with pytest.raises(ValueError, match="No complete test batches"):
        evaluation.evaluate(nn.Identity(), batches=[])


def _smoke_checkpoint(tmp_path: Path) -> tuple[Etth1TrainLoop.Config, Path]:
    cfg = exp_smoke()
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    cfg = cfg.copy_tree().finalize()
    checkpoint = tmp_path / "checkpoints" / "step_00000000.pt"
    checkpoint.parent.mkdir(mode=0o755)
    torch.save(
        {
            "step": {
                "model": cfg.step.model.make().state_dict(),
                "timer_step": {"global_count": 0},
            },
        },
        f=checkpoint,
    )
    return cfg, checkpoint


def _set_argv(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["evaluate", *args])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
