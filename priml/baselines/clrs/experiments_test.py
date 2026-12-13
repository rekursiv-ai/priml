"""Tests for the CLRS experiments: exp000's tree, one-change forks, and the loop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

import logging

import numpy as np
import pytest

from priml.baselines.clrs import experiments
from priml.baselines.clrs.data import TASKS
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.specs import CATEGORIES, CLRS_30_ALGS, Location, Type
from priml.baselines.clrs.train_step import ClrsTrainStep
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent

FORKS: Final[list[Callable[[], experiments.ClrsLoop.Config]]] = [
    experiments.exp001,
    experiments.exp002,
    experiments.exp003,
    experiments.exp004,
    experiments.exp005,
    experiments.exp006,
    experiments.exp007,
    experiments.exp008,
    experiments.exp009,
    experiments.exp010,
    experiments.exp011,
    experiments.exp012,
    experiments.exp013,
    experiments.exp014,
    experiments.exp015,
    experiments.exp016,
    experiments.exp017,
    experiments.exp018,
    experiments.exp019,
    experiments.exp020,
    experiments.exp021,
    experiments.exp022,
    experiments.exp023,
    experiments.exp024,
    experiments.exp025,
    experiments.exp026,
    experiments.exp027,
    experiments.exp028,
    experiments.exp029,
]


def test_exp000_matches_the_pprint_golden() -> None:
    assert_pprint_golden(test_file=__file__, name="exp000", config=experiments.exp000())


def test_exp_smoke_matches_the_pprint_golden() -> None:
    assert_pprint_golden(
        test_file=__file__,
        name="exp_smoke",
        config=experiments.exp_smoke(),
    )


def test_forks_take_the_other_algorithms_in_benchmark_order() -> None:
    names = [fork().dataset.task.name for fork in FORKS]
    assert names == [n for n in CLRS_30_ALGS if n != "bfs"]


@pytest.mark.parametrize("index", range(1, len(CLRS_30_ALGS)))
def test_each_fork_changes_only_its_algorithm(index: int) -> None:
    base, config = experiments.exp000(), FORKS[index - 1]()
    assert config.experiment_name == f"exp{index:03d}"
    assert config.dataset.task == TASKS[config.dataset.task.name]
    if config.dataset.task.haystack:
        # create_samplers' own validation length: run.py's default crashes.
        assert config.dataset.val_length == 20
        config.dataset.val_length = base.dataset.val_length
    config.experiment_name = base.experiment_name
    config.dataset.task = base.dataset.task
    assert config == base


def test_finalize_wires_the_spec_and_categories_into_the_network() -> None:
    config = experiments.exp008().copy_tree().finalize()
    assert config.dataset.task.name == "dfs"
    assert config.step.model.categories == CATEGORIES["dfs"]
    assert "color" in config.step.model.spec


def _stage_test_set(base_dir: Path) -> None:
    """Three 3-node BFS test trajectories where ``main`` expects them."""
    directory = base_dir / "datasets" / "clrs"
    directory.mkdir(parents=True)
    count, n, steps = 3, 3, 2
    np.savez(
        directory / "bfs_test.npz",
        input_pos=np.tile(np.array([0.0, 1 / 3, 2 / 3]), (count, 1)),
        input_s=np.tile(np.array([1.0, 0.0, 0.0]), (count, 1)),
        input_A=np.tile(np.eye(n), (count, 1, 1)),
        input_adj=np.tile(np.eye(n), (count, 1, 1)),
        hint_pi_h=np.tile(np.arange(n, dtype=np.float64), (count, steps, 1)),
        hint_reach_h=np.zeros((count, steps, n)),
        output_pi=np.tile(np.arange(n, dtype=np.float64), (count, 1)),
        lengths=np.full(count, steps, dtype=np.float64),
    )


def _smoke_loop(base_dir: Path, **fields: object) -> experiments.ClrsLoop:
    _stage_test_set(base_dir)
    config = experiments.exp_smoke()
    config.base_dir = base_dir
    config.dataset.max_steps_samples = 3
    config.update(SimpleNamespace(**fields))
    loop = config.make()
    assert isinstance(loop, experiments.ClrsLoop)
    return loop


def test_exp_smoke_validates_from_the_first_update_and_tests_the_best(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    loop = _smoke_loop(tmp_path)
    with caplog.at_level(logging.INFO, logger=experiments.__name__):
        loop.train()
    messages = [r.getMessage() for r in caplog.records]
    prefixes = (
        "Validation after 1 updates: {'pi': ",
        "Validation after 3 updates: {'pi': ",
        "RESULT: test after 3 updates: {'pi': ",
    )
    assert len(messages) == len(prefixes)
    assert all(m.startswith(p) for m, p in zip(messages, prefixes, strict=True))
    assert loop.best_state is not None


def test_the_best_weights_are_the_first_then_only_better_ones(tmp_path: Path) -> None:
    loop = _smoke_loop(tmp_path)
    model = cast(ClrsTrainStep, loop.step).model
    loop.keep_if_best(1, 0.0)
    first = loop.best_state
    assert (loop.best_score, first is not None) == (0.0, True)
    loop.keep_if_best(3, 0.0)
    assert loop.best_state is first
    loop.keep_if_best(5, 0.5)
    assert loop.best_state is not first
    assert loop.best_score == 0.5
    assert loop.best_state is not None
    assert loop.best_state.keys() == model.state_dict().keys()


def test_any_score_beats_the_starting_best(tmp_path: Path) -> None:
    loop = _smoke_loop(tmp_path)
    assert loop.best_score == -1.0
    loop.keep_if_best(3, 0.0)
    assert loop.best_state is not None


def test_the_test_split_is_the_staged_set(tmp_path: Path) -> None:
    (batch, *_) = _smoke_loop(tmp_path).dataset_split("test")
    assert np.array_equal(batch.outputs[0].data, np.tile(np.arange(3.0), (3, 1)))


def test_joined_points_keep_the_first_ones_probe() -> None:
    first = DataPoint(
        name="pi",
        location=Location.EDGE,
        type_=Type.MASK,
        data=np.zeros((2, 3)),
    )
    joined = experiments._joined((first, replace(first, data=np.ones((4, 3)))))
    assert (joined.name, joined.location, joined.type_) == (
        "pi",
        Location.EDGE,
        Type.MASK,
    )
    assert np.array_equal(
        joined.data,
        np.concatenate([np.zeros((2, 3)), np.ones((4, 3))]),
    )


def test_without_updates_the_test_scores_the_initial_weights(tmp_path: Path) -> None:
    loop = _smoke_loop(tmp_path, max_steps=0)
    loop._maybe_eval(is_final=True)
    assert loop.best_state is None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
