"""Tests for the CLRS experiments: exp000's tree, one-change forks, and the loop."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, override
from unittest.mock import Mock

import logging

from configgle import PartialConfig
from torch import Tensor, nn

import numpy as np
import pytest
import torch

from priml.baselines.clrs import experiments
from priml.baselines.clrs.data import TASKS, as_batch
from priml.baselines.clrs.model import Pgn
from priml.baselines.clrs.net import ClrsNet
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.samplers import Features, Feedback
from priml.baselines.clrs.specs import CATEGORIES, CLRS_30_ALGS, Location, Type
from priml.baselines.clrs.train_step import ClrsTrainStep
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden, expect_golden_mismatch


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


def _small_exp000(*, lr: float | None = None) -> experiments.ClrsLoop.Config:
    """``exp000`` shrunk by size only; one 64-batch holds the 32-trajectory val split."""
    config = experiments.exp000()
    config.step.model.hidden_dim = 6
    processor = config.step.model.processor
    assert isinstance(processor, Pgn.Config)
    processor.nb_triplet_fts = 5
    config.dataset.train_lengths = [3, 4]
    config.dataset.val_length = 3
    config.dataset.batch_size = 2
    config.dataset.eval_batch_size = 64
    config.dataset.max_steps_samples = 3
    if lr is not None:
        optimizer = config.step.optimizer
        assert isinstance(optimizer, PartialConfig)
        optimizer.lr = lr
    return config.copy_tree().finalize()


class _Exp000(nn.Module):
    """exp000's dataloader, five updates, and one validation pass."""

    def __init__(self, config: experiments.ClrsLoop.Config, *, nudge: bool) -> None:
        super().__init__()
        self.step = config.step.make()
        self.dataset = config.dataset.make()
        self.nudge = nudge
        """Move the source-node encoder's first weight up one float32 ULP first."""

    @override
    def forward(self, placeholder: Tensor) -> Tensor:
        del placeholder
        step = self.step
        if self.nudge:
            model = step.model
            assert isinstance(model, ClrsNet)
            layer = model.encoder_layers["s"][0]
            weight = layer.weight.view(-1)
            # In NumPy: under the float64 upcast, torch's nextafter moves a float64 ULP.
            first = weight[:1].detach().numpy().astype(np.float32)
            up = np.nextafter(first, np.float32(np.inf)).astype(np.float32)
            with torch.no_grad():
                weight[0] = up.item(0)
        loader = self.dataset.train_dataloader()
        losses = [
            step.train_step(**step.preprocess_batch(next(loader)))["loss"]
            for _ in range(5)
        ]
        (validation,) = self.dataset.eval_dataloader("val")
        scores = experiments.score_pass(step, [validation])
        preds = step.predict(**step.preprocess_batch({**as_batch(validation)}))
        weights = [p.detach().flatten() for p in step.model.parameters()]
        return torch.cat(
            [
                *losses,
                *weights,
                *(torch.from_numpy(p.data).flatten() for p in preds.values()),
                torch.tensor(list(scores.values()), dtype=torch.float64),
            ],
        ).to(torch.float32)


def test_exp000_small_matches_the_golden(regenerate_b4b: bool) -> None:
    """Pin exp000 at small size: its data, five updates, and a validation pass."""
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="exp000",
        build_module=lambda: _Exp000(_small_exp000(), nudge=False),
        build_input=lambda: torch.zeros(()),
    )


@pytest.mark.parametrize(
    ("lr", "nudge"),
    [(1.0001e-3, False), (None, True)],
    ids=["learning-rate", "weight-one-ulp"],
)
def test_the_exp000_golden_detects_a_changed_recipe(
    *,
    lr: float | None,
    nudge: bool,
) -> None:
    with expect_golden_mismatch("bitwise comparison failed"):
        assert_bfb_against_golden(
            regenerate=False,
            golden_dir=_CWD / "testdata",
            golden_name="exp000",
            build_module=lambda: _Exp000(_small_exp000(lr=lr), nudge=nudge),
            build_input=lambda: torch.zeros(()),
        )


def test_the_small_exp000_differs_from_exp000_in_size_only() -> None:
    small, full = _small_exp000(), experiments.exp000()
    rows = small.udiff(full, mode="fields").splitlines()[1:]
    fields = {row.split()[0].split("[")[0] for row in rows}
    assert fields == {
        "step.model.hidden_dim",
        "step.model.processor.channels",
        "step.model.processor.nb_triplet_fts",
        "dataset.train_lengths",
        "dataset.val_length",
        "dataset.batch_size",
        "dataset.eval_batch_size",
        "dataset.max_steps_samples",
    }


def test_exp000_matches_the_pprint_golden(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=experiments.exp000(),
    )


def test_exp_smoke_matches_the_pprint_golden(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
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
    loop.keep_if_best(1, 0.25)
    assert loop.best_score == 0.25


def test_any_score_beats_the_starting_best(tmp_path: Path) -> None:
    loop = _smoke_loop(tmp_path)
    assert loop.best_score == -1.0
    loop.keep_if_best(3, 0.0)
    assert loop.best_state is not None


def test_the_test_split_is_the_staged_set(tmp_path: Path) -> None:
    (batch, *_) = _smoke_loop(tmp_path).dataset_split("test")
    assert np.array_equal(batch.outputs[0].data, np.tile(np.arange(3.0), (3, 1)))


def test_a_batch_missing_an_output_is_not_scored() -> None:
    pi = DataPoint(
        name="pi",
        location=Location.NODE,
        type_=Type.POINTER,
        data=np.zeros((2, 3)),
    )
    whole = Feedback(
        features=Features(inputs=(), hints=(), lengths=np.ones(2)),
        outputs=(pi, replace(pi, name="root")),
    )
    step = SimpleNamespace(
        preprocess_batch=Mock(return_value={}),
        predict=Mock(return_value={"pi": pi}),
    )
    with pytest.raises(ValueError, match="shorter"):
        experiments.score_pass(
            cast(ClrsTrainStep, step),
            batches=[whole, replace(whole, outputs=(pi,))],
        )


def test_joined_points_keep_the_first_ones_probe() -> None:
    first = DataPoint(
        name="pi",
        location=Location.EDGE,
        type_=Type.MASK,
        data=np.zeros((2, 3)),
    )
    joined = experiments.join_points((first, replace(first, data=np.ones((4, 3)))))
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
