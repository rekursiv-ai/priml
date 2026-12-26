"""Tests for the pretrain, unlearn and evaluate job.

``reference_test.py`` replays a whole run of each variant against the harness;
these pin the job's wiring and its refusals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import logging

import numpy as np
import pytest
import torch

from priml.baselines.mlsbench.tl.machine_unlearning import reference
from priml.baselines.mlsbench.tl.machine_unlearning.experiments import exp000, exp004
from priml.baselines.mlsbench.tl.machine_unlearning.metrics import (
    auc_from_scores,
    evaluate_accuracy,
)
from priml.baselines.mlsbench.tl.machine_unlearning.unlearning import (
    seed_like_the_reference,
)
from priml.runtime import best_device
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from pathlib import Path

    from priml.baselines.mlsbench.tl.machine_unlearning.methods import Batch


def test_the_dataset_resolves_beneath_the_jobs_base_dir() -> None:
    cfg = exp000()
    cfg.base_dir = "/root"
    assert (
        str(cfg.copy_tree().finalize().dataset.working_dir) == "/root/datasets/cifar10"
    )


def test_negative_unlearning_epochs_are_refused() -> None:
    cfg = exp000()
    cfg.unlearn_epochs = -1
    with pytest.raises(ValueError, match="unlearn_epochs"):
        cfg.make()


def test_zero_unlearning_epochs_are_allowed() -> None:
    cfg = exp000()
    cfg.unlearn_epochs = 0
    assert cfg.make().config.unlearn_epochs == 0


def test_seeding_is_torchs_own_unsalted_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    seed_like_the_reference(42)
    drawn = torch.rand(3)
    torch.manual_seed(42)
    assert torch.equal(drawn, torch.rand(3))
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark


def test_the_job_runs_on_the_best_device_unless_told_otherwise(tmp_path: Path) -> None:
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = None
    assert cfg.make().device == best_device()


@pytest.mark.parametrize(("own", "used"), [(None, "meta"), ("cpu", "cpu")])
def test_the_network_is_built_on_its_own_device_or_else_the_jobs(
    tmp_path: Path,
    own: str | None,
    used: str,
) -> None:
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = "meta"
    cfg.pretrain.parallelism = NoParallel.Config(device=own)
    model = cfg.make().build().model
    assert {p.device.type for p in model.parameters()} == {used}


class RecordingMethod:
    """A method that only notes when it is called and where its batches are."""

    def __init__(self) -> None:
        self.positions: list[tuple[int, int]] = []
        self.devices: set[str] = set()

    def unlearn_step(
        self,
        model: torch.nn.Module,
        retain_batch: Batch,
        forget_batch: Batch,
        optimizer: torch.optim.Optimizer,
        *,
        step: int,
        epoch: int,
    ) -> torch.Tensor:
        """Note the call and return a zero loss."""
        del model, optimizer
        self.positions.append((epoch, step))
        self.devices |= {t.device.type for t in (*retain_batch, *forget_batch)}
        return torch.zeros(())


def test_every_unlearning_batch_moves_to_the_jobs_device(tmp_path: Path) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = "meta"
    method = RecordingMethod()
    cfg.make().forget(torch.nn.Linear(2, 3), cfg.dataset.make(), method=method)
    assert method.devices == {"meta"}


def test_every_pretraining_batch_moves_to_the_jobs_device(tmp_path: Path) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = "meta"
    job = cfg.make()
    step = job.build()
    job.pretrain(step, cfg.dataset.make().full_loader())
    grads = [p.grad for p in step.model.parameters() if p.grad is not None]
    assert {grad.device.type for grad in grads} == {"meta"}


@pytest.mark.parametrize(("batch_size", "steps"), [(1, 2), (4, 1)])
def test_an_epoch_takes_as_many_steps_as_the_shorter_loader_has_batches(
    tmp_path: Path,
    batch_size: int,
    steps: int,
) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.dataset.batch_size = batch_size
    method = RecordingMethod()
    cfg.make().forget(torch.nn.Linear(2, 3), cfg.dataset.make(), method=method)
    assert method.positions == [
        (epoch, step)
        for epoch in range(reference.TINY_UNLEARN_EPOCHS)
        for step in range(steps)
    ]


def test_the_evaluation_reports_each_split_in_its_own_field(tmp_path: Path) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    data = cfg.dataset.make()
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 5))
    with torch.no_grad():
        model[1].get_parameter("bias")[0] = 9.0
    torch.manual_seed(1)
    report = cfg.make().evaluate(model, data)
    torch.manual_seed(1)
    list(data.retain_test_loader())
    cpu = torch.device("cpu")
    _, nonmember = evaluate_accuracy(model, data.forget_test_loader(), device=cpu)
    _, member = evaluate_accuracy(model, data.forget_train_eval_loader(), device=cpu)
    assert (report.retain_acc, report.forget_acc) == (0.0, 1.0)
    np.testing.assert_array_equal(report.forget_test_confidence, nonmember)
    np.testing.assert_array_equal(report.forget_train_confidence, member)
    assert report.forget_mia_auc == auc_from_scores(member, nonmember)


def test_a_whole_run_follows_the_networks_own_device(tmp_path: Path) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    expected = cfg.make().unlearn().metrics_line()
    cfg.device = "meta"
    cfg.pretrain.parallelism = NoParallel.Config(device="cpu")
    assert cfg.make().unlearn().metrics_line() == expected


def test_a_whole_run_follows_a_network_device_set_on_the_made_job(
    tmp_path: Path,
) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    expected = cfg.make().unlearn().metrics_line()
    cfg.device = "meta"
    job = cfg.make()
    job.config.pretrain.parallelism = NoParallel.Config(device="cpu")
    assert job.unlearn().metrics_line() == expected


def test_clearing_the_networks_device_returns_a_made_job_to_its_own(
    tmp_path: Path,
) -> None:
    reference.write_synthetic(tmp_path)
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = "meta"
    cfg.pretrain.parallelism = NoParallel.Config(device="cpu")
    job = cfg.make()
    assert job.build().device.type == "cpu"
    job.config.pretrain.parallelism = NoParallel.Config()
    assert job.build().device.type == "meta"
    method = RecordingMethod()
    job.forget(torch.nn.Linear(2, 3), cfg.dataset.make(), method=method)
    assert method.devices == {"meta"}


def test_an_invalid_job_device_is_refused_beside_a_valid_network_device(
    tmp_path: Path,
) -> None:
    cfg = reference.tiny_config(exp000, tmp_path)
    cfg.device = "nonsense"
    cfg.pretrain.parallelism = NoParallel.Config(device="cpu")
    with pytest.raises(RuntimeError, match="nonsense"):
        cfg.make()


def test_a_tiny_run_reports_the_reference_metrics_line(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reference.write_synthetic(tmp_path)
    job = reference.tiny_config(exp004, tmp_path).make()
    with caplog.at_level(logging.INFO):
        job.run()
    (line,) = [
        r.getMessage() for r in caplog.records if "TEST_METRICS" in r.getMessage()
    ]
    assert line.startswith("TEST_METRICS retain_acc=")
    assert "unlearn_score=" in line


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
