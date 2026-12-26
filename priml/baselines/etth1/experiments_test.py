"""Tests for the ETTh1 experiment setup and training loop."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import copy
import math

from configgle import PartialConfig
from torch import Tensor
from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.etth1.checkpointer import Etth1Checkpointer
from priml.baselines.etth1.data_test import fixture_config
from priml.baselines.etth1.experiments import (
    dlinear_type1,
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp_smoke,
)
from priml.baselines.etth1.projections import LowRankProjection
from priml.baselines.etth1.train_step import Etth1TrainLoop, Etth1TrainStep
from priml.testing.golden import assert_pprint_golden, mismatches


def test_canonical_config_golden(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


def test_exp001_changes_only_the_schedule(tmp_path: Path) -> None:
    base = exp000()
    fork = exp001()
    assert fork.experiment_name == "exp001"
    assert fork.step.lr_schedule != base.step.lr_schedule
    fork.base_dir = tmp_path
    resolved = fork.copy_tree().finalize()
    assert resolved.working_dir == tmp_path / "runs/etth1/exp001"
    assert not tmp_path.joinpath("runs").exists()
    fork.base_dir = base.base_dir
    fork.experiment_name = base.experiment_name
    fork.step.lr_schedule = base.step.lr_schedule.copy_tree()
    assert fork == base
    assert fork.copy_tree().finalize() == base.copy_tree().finalize()


@pytest.mark.parametrize(
    ("factory", "name", "learning_rate"),
    [(exp002, "exp002", 3e-4), (exp003, "exp003", 1e-3)],
)
def test_rate_experiments_change_only_the_starting_rate(
    factory: Callable[[], Etth1TrainLoop.Config],
    name: str,
    learning_rate: float,
) -> None:
    base = exp000()
    fork = factory()
    assert fork.experiment_name == name
    assert fork.step.optimizer == PartialConfig(torch.optim.Adam, lr=learning_rate)
    adam = fork.step.optimizer
    assert isinstance(adam, PartialConfig)
    adam.lr = 1e-4
    fork.experiment_name = base.experiment_name
    assert fork == base
    assert fork.copy_tree().finalize() == base.copy_tree().finalize()


@pytest.mark.parametrize(
    ("factory", "second_epoch_rate"),
    [(exp001, 1e-4 * (1 + math.cos(math.pi / 10)) / 2), (exp004, 1e-3)],
)
def test_fork_schedule_and_resume(
    tmp_path: Path,
    factory: Callable[[], Etth1TrainLoop.Config],
    second_epoch_rate: float,
) -> None:
    cfg = factory()
    cfg.base_dir = tmp_path
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    cfg.max_epochs = 2
    cfg.max_steps = 10
    cfg.checkpointer = None
    loop = cfg.make()
    assert isinstance(loop.step, Etth1TrainStep)
    try:
        for _ in range(5):
            loop._do_train_step(loop._get_next_batch())
            assert (
                loop.step.optimizer.param_groups[0]["lr"]
                == loop.step.optimizer.param_groups[0]["initial_lr"]
            )
        state = copy.deepcopy(loop.state_dict())
        loop.train()
        expected = copy.deepcopy(loop.step.model.state_dict())
        expected_rng = torch.get_rng_state()
    finally:
        loop.close()
    resumed = cfg.make()
    assert isinstance(resumed.step, Etth1TrainStep)
    try:
        resumed.load_state_dict(state)
        resumed.train()
        assert resumed.step.optimizer.param_groups[0]["lr"] == pytest.approx(
            second_epoch_rate,
        )
        assert resumed.validation_losses == loop.validation_losses
        assert len(resumed.validation_losses) == 2
        assert resumed.current_epoch == 2
        assert resumed.step.global_step == 10
        assert not mismatches(expected, resumed.step.model.state_dict())
        assert torch.equal(expected_rng, torch.get_rng_state())
    finally:
        resumed.close()


def test_compact_experiment_changes_only_the_projections() -> None:
    base = exp003()
    fork = exp004()
    assert fork.experiment_name == "exp004"
    assert fork.step.model.seasonal == LowRankProjection.Config()
    assert fork.step.model.trend == LowRankProjection.Config()
    resolved = fork.copy_tree().finalize().step.model.seasonal
    assert isinstance(resolved, LowRankProjection.Config)
    assert resolved.channels_hidden == 32
    fork.experiment_name = base.experiment_name
    fork.step.model.seasonal = base.step.model.seasonal.copy_tree()
    fork.step.model.trend = base.step.model.trend.copy_tree()
    assert fork == base
    assert fork.copy_tree().finalize() == base.copy_tree().finalize()


def test_geometry_and_seed_propagation_without_data(tmp_path: Path) -> None:
    cfg = exp000()
    cfg.base_dir = tmp_path
    cfg.dataset.seq_len = 5
    cfg.dataset.pred_len = 3
    cfg.dataset.channels = 4
    cfg.seed = 37
    resolved = cfg.copy_tree().finalize()
    assert resolved.dataset.working_dir == tmp_path / "datasets/etth1"
    assert resolved.step.model.seq_len == 5
    assert resolved.step.model.pred_len == 3
    assert resolved.step.model.channels == 4
    assert resolved.step.seed == 37
    assert cfg.step.seed is None
    assert not (tmp_path / "datasets").exists()
    assert cfg.max_steps == 10_260


def test_schedule_matches_source_epoch_boundaries() -> None:
    assert [dlinear_type1(epoch / 10) for epoch in range(10)] == [
        1,
        1,
        0.5,
        0.25,
        0.125,
        0.0625,
        0.03125,
        0.015625,
        0.0078125,
        0.00390625,
    ]
    assert dlinear_type1(1 / 10 - 1e-6) == 1
    assert dlinear_type1(2 / 10 - 1e-6) == 1


def test_smoke_shrinks_only_the_budget_and_geometry() -> None:
    smoke, base = exp_smoke(), exp000()
    assert smoke.experiment_name == "exp_smoke"
    assert (smoke.max_epochs, smoke.max_steps, smoke.num_steps_eval) == (1, 3, 3)
    assert smoke.eval_every_epoch is False
    assert smoke.checkpointer is None
    data = smoke.dataset
    assert (data.seq_len, data.pred_len) == (5, 3)
    assert (data.batch_size, data.eval_batch_size) == (2, 2)
    assert smoke.step == base.step


def test_smoke_runs_end_to_end(tmp_path: Path) -> None:
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    cfg.dataset = fixture_config(tmp_path / "datasets/etth1")
    cfg.dataset.base_dir = "/"
    loop = cfg.make()
    loop.train()
    assert loop.step.global_step == 3
    assert len(loop.validation_losses) == 1
    assert torch.isfinite(torch.tensor(loop.validation_losses)).all()


def test_early_stopping_ties_and_state_restore(tmp_path: Path) -> None:
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    loop = cfg.make()
    try:
        for value in (0.8, 0.7, 0.9, 0.7):
            loop._publish_eval_metrics(
                {"total_loss": value},
                eval_time=0,
                step=0,
                is_final=False,
            )
        assert loop.bad_validation_epochs == 0
        for value in (0.8, 0.9):
            loop._publish_eval_metrics(
                {"total_loss": value},
                eval_time=0,
                step=0,
                is_final=False,
            )
        state = loop.state_dict()
        loop.bad_validation_epochs = 0
        loop.load_state_dict(state)
        assert loop.bad_validation_epochs == 2
        loop._publish_eval_metrics(
            {"total_loss": 0.8},
            eval_time=0,
            step=0,
            is_final=False,
        )
        assert loop._should_stop_early()
        assert loop.best_validation_loss == 0.7
    finally:
        loop.close()


def test_mid_epoch_resume_replays_exact_next_update(tmp_path: Path) -> None:
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    cfg.dataset = fixture_config(tmp_path / "data")
    cfg.dataset.base_dir = "/"
    loop = cfg.make()
    try:
        first = loop._get_next_batch()
        loop._do_train_step(first)
        # Copy the state because state_dict values are live views.
        checkpoint = tmp_path / "resume.pt"
        torch.save(loop.state_dict(), checkpoint)
        batch = loop._get_next_batch()
        loop._do_train_step(batch)
        assert isinstance(loop.step, Etth1TrainStep)
        expected = {
            name: value.clone() for name, value in loop.step.model.state_dict().items()
        }
        expected_rng = torch.get_rng_state()
    finally:
        loop.close()
    resumed = cfg.make()
    try:
        resumed.load_state_dict(
            cast(dict[str, object], torch.load(checkpoint, weights_only=True)),
        )
        actual_batch = resumed._get_next_batch()
        assert not mismatches(
            from_plain(batch, dict[str, Tensor]),
            from_plain(actual_batch, dict[str, Tensor]),
        )
        resumed._do_train_step(actual_batch)
        assert isinstance(resumed.step, Etth1TrainStep)
        assert not mismatches(expected, resumed.step.model.state_dict())
        assert torch.equal(expected_rng, torch.get_rng_state())
        assert resumed.step.global_step == 2
    finally:
        resumed.close()


def epoch_config(directory: Path) -> Etth1TrainLoop.Config:
    cfg = exp000()
    cfg.base_dir = directory
    cfg.dataset = fixture_config(directory / "data")
    cfg.dataset.base_dir = "/"
    cfg.max_epochs = 2
    cfg.max_steps = float("inf")
    cfg.patience = 10
    cfg.checkpointer = None
    return cfg


@pytest.mark.parametrize("epochs", [1, 2])
def test_step_budget_validates_complete_epochs(tmp_path: Path, epochs: int) -> None:
    cfg = epoch_config(tmp_path)
    cfg.max_epochs = epochs
    control = cfg.make()
    control.train()
    assert isinstance(control.step, Etth1TrainStep)
    expected = copy.deepcopy(control.step.state_dict())
    expected_rng = torch.get_rng_state()
    cfg.max_steps = epochs * 5
    loop = cfg.make()
    loop.train()
    assert isinstance(loop.step, Etth1TrainStep)
    assert len(loop.validation_losses) == epochs
    assert loop.validation_losses == control.validation_losses
    assert loop.current_epoch == epochs
    assert not mismatches(expected["model"], loop.step.model.state_dict())
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_resume_after_last_batch_before_validation(tmp_path: Path) -> None:
    cfg = epoch_config(tmp_path)
    control = cfg.make()
    assert isinstance(control.step, Etth1TrainStep)
    for _ in range(5):
        control._do_train_step(control._get_next_batch())
    state = copy.deepcopy(control.state_dict())
    control.train()
    expected = copy.deepcopy(control.step.model.state_dict())
    expected_rng = torch.get_rng_state()
    resumed = cfg.make()
    assert isinstance(resumed.step, Etth1TrainStep)
    resumed.load_state_dict(state)
    resumed.train()
    assert len(resumed.validation_losses) == 2
    assert resumed.validation_losses == control.validation_losses
    assert not mismatches(expected, resumed.step.model.state_dict())
    assert torch.equal(expected_rng, torch.get_rng_state())


def test_restore_into_running_loop_rewinds_iterator(tmp_path: Path) -> None:
    cfg = epoch_config(tmp_path)
    loop = cfg.make()
    assert isinstance(loop.step, Etth1TrainStep)
    try:
        loop._do_train_step(loop._get_next_batch())
        state = copy.deepcopy(loop.state_dict())
        expected = loop._get_next_batch()
        loop._do_train_step(expected)
        expected_weights = copy.deepcopy(loop.step.model.state_dict())
        expected_rng = torch.get_rng_state()
        loop._do_train_step(loop._get_next_batch())
        loop.load_state_dict(state)
        actual = loop._get_next_batch()
        assert not mismatches(
            from_plain(expected, dict[str, Tensor]),
            from_plain(actual, dict[str, Tensor]),
        )
        loop._do_train_step(actual)
        assert not mismatches(expected_weights, loop.step.model.state_dict())
        assert torch.equal(expected_rng, torch.get_rng_state())
    finally:
        loop.close()


@pytest.mark.parametrize("resume", [False, True])
def test_terminal_step_saves_validated_checkpoint(tmp_path: Path, resume: bool) -> None:
    cfg = epoch_config(tmp_path)
    cfg.max_steps = 5
    cfg.checkpointer = Etth1Checkpointer.Config()
    cfg.checkpointer.base_dir = "/"
    cfg.checkpointer.working_dir = tmp_path / "checkpoints"
    cfg.checkpointer.best_metric = "total_loss"
    loop = cfg.make()
    if resume:
        for _ in range(5):
            loop._do_train_step(loop._get_next_batch())
        state = copy.deepcopy(loop.state_dict())
        loop.close()
        loop = cfg.make()
        loop.load_state_dict(state)
    loop.train()
    assert len(loop.validation_losses) == 1
    assert loop.step.global_step == 5
    assert loop.current_epoch == 1
    selector = json_loads(
        (tmp_path / "checkpoints" / "best.json").read_text(),
        dict[str, object],
    )
    assert selector["step"] == 5
    saved = cast(
        dict[str, object],
        torch.load(tmp_path / "checkpoints" / "step_00000005.pt", weights_only=True),
    )
    assert saved["validation_losses"] == loop.validation_losses
    assert saved["pending_epoch_completion"] is False


def test_partial_epoch_does_not_force_epoch_validation(tmp_path: Path) -> None:
    cfg = epoch_config(tmp_path)
    cfg.max_steps = 4
    loop = cfg.make()
    loop.train()
    assert loop.current_epoch == 0
    assert loop.validation_losses == []
    assert loop.step.global_step == 4


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
