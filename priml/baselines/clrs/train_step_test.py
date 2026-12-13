"""Tests for the CLRS update, and the bit-for-bit lock on exp000's recipe."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

from configgle import PartialConfig
from torch import Tensor, nn

import numpy as np
import pytest
import torch

from priml.baselines.clrs import experiments
from priml.baselines.clrs.data import TASKS, Clrs, as_batch, processed_spec
from priml.baselines.clrs.evaluation import evaluate
from priml.baselines.clrs.net import ClrsNet
from priml.baselines.clrs.net_test import COVER
from priml.baselines.clrs.samplers import (
    build_sampler,
    process_permutations,
    process_pred_as_input,
)
from priml.baselines.clrs.specs import CATEGORIES, Type
from priml.baselines.clrs.train_step import ClrsTrainStep
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import expect_golden_mismatch


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import DataPoint
    from priml.baselines.clrs.samplers import Feedback


_CWD: Final[Path] = Path(__file__).resolve().parent

UPDATES: Final = 5


def _step(*, lr: float | None = None) -> ClrsTrainStep:
    config = experiments.exp_smoke().copy_tree().finalize().step
    if lr is not None:
        optimizer = config.optimizer
        assert isinstance(optimizer, PartialConfig)
        optimizer.lr = lr
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    return step


class _Updates(nn.Module):
    """One update per training batch; the golden harness fills and replays it."""

    def __init__(self, step: ClrsTrainStep) -> None:
        super().__init__()
        self.step = step

    @override
    def forward(self, *batches: Feedback) -> Tensor:
        return torch.cat(
            [
                self.step.train_step(**self.step.preprocess_batch({**as_batch(batch)}))[
                    "loss"
                ]
                for batch in batches
            ],
        )


class _Predict(nn.Module):
    """The training forward on the first batch; every batch's predictions and scores."""

    def __init__(self, step: ClrsTrainStep, *, nudge: bool = False) -> None:
        super().__init__()
        self.step = step
        self.nudge = nudge
        """Move the source-node encoder's first weight up one float32 ULP before running."""

    @override
    def forward(self, *batches: Feedback) -> Tensor:
        if self.nudge:
            layer = cast(ClrsNet, self.step.model).encoder_layers["s"][0]
            weight = layer.weight.view(-1)
            # In NumPy: under the float64 upcast, torch's nextafter moves a float64 ULP.
            first = weight[:1].detach().numpy().astype(np.float32)
            up = np.nextafter(first, np.float32(np.inf)).astype(np.float32)
            with torch.no_grad():
                weight[0] = up.item(0)
        loss, outputs = self.step.loss_and_outputs(as_batch(batches[0]))
        values = [loss.detach().reshape(1)]
        values += [value.detach().flatten() for value in outputs.values()]
        for batch in batches:
            preds = self.step.predict(**self.step.preprocess_batch({**as_batch(batch)}))
            values += [torch.from_numpy(p.data).flatten() for p in preds.values()]
            scores = evaluate(batch.outputs, preds)
            values.append(torch.tensor(list(scores.values()), dtype=torch.float64))
        return torch.cat([value.to(torch.float32) for value in values])


LENGTHS: Final = (3, 4)
"""Graph sizes; long enough that trajectories end at different hint steps."""


def _batches(count: int) -> tuple[Feedback, ...]:
    """Fresh BFS batches of exp_smoke's batch size, ``LENGTHS`` in turn."""
    batch_size = experiments.exp_smoke().dataset.batch_size
    return tuple(
        build_sampler(
            "bfs",
            -1,
            seed=index,
            length=LENGTHS[index % len(LENGTHS)],
            track_max_steps=False,
        ).next(batch_size)
        for index in range(count)
    )


def test_the_batches_end_at_different_steps() -> None:
    for batch in _batches(2):
        assert batch.features.hints[0].data.shape[0] > 2
        assert np.unique(batch.features.lengths).size > 1


def test_five_updates_match_the_golden() -> None:
    """Pin exp000's five updates: losses, the clipped Adam, the final weights."""
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="train_step",
        build_module=lambda: _Updates(_step()),
        build_input=lambda: _batches(UPDATES),
    )


def test_the_update_golden_detects_a_changed_learning_rate() -> None:
    with expect_golden_mismatch("bitwise comparison failed"):
        assert_bfb_against_golden(
            golden_dir=_CWD / "testdata",
            golden_name="train_step",
            build_module=lambda: _Updates(_step(lr=1.0001e-3)),
            build_input=lambda: _batches(UPDATES),
        )


def test_forward_and_predictions_match_the_golden() -> None:
    """Pin exp000's loss, output logits, hard predictions, and validation scores."""
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="predict",
        build_module=lambda: _Predict(_step()),
        build_input=lambda: _batches(2),
    )


def test_the_forward_golden_detects_a_weight_one_ulp_off() -> None:
    with expect_golden_mismatch("bitwise comparison failed"):
        assert_bfb_against_golden(
            golden_dir=_CWD / "testdata",
            golden_name="predict",
            build_module=lambda: _Predict(_step(), nudge=True),
            build_input=lambda: _batches(2),
        )


def test_the_recipe_is_adam_at_one_thousandth_clipped_at_norm_one() -> None:
    step = _step()
    assert isinstance(step.optimizer, torch.optim.Adam)
    (group,) = step.optimizer.param_groups
    assert (group["lr"], group["betas"], group["eps"]) == (1e-3, (0.9, 0.999), 1e-8)
    assert step.gradient_clip_norm == 1.0


def test_predict_returns_hard_numpy_outputs() -> None:
    step = _step()
    (batch,) = _batches(1)
    preds = step.predict(**step.preprocess_batch({**as_batch(batch)}))
    (pi,) = preds.values()
    (truth,) = batch.outputs
    assert (pi.name, pi.location, pi.type_) == (truth.name, truth.location, truth.type_)
    assert pi.data.dtype == np.float32
    assert pi.data.shape == truth.data.shape
    assert set(np.unique(pi.data)) <= set(range(LENGTHS[0]))


def test_dropout_draws_in_the_training_loss_but_not_in_predict() -> None:
    config = experiments.exp_smoke().copy_tree().finalize().step
    config.model.dropout = 0.5
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    (batch,) = _batches(1)
    losses: list[float] = []
    preds: list[dict[str, DataPoint]] = []
    for seed in (0, 1):
        torch.manual_seed(seed)
        losses.append(step.loss_and_outputs(as_batch(batch))[0].item())
        torch.manual_seed(seed)
        preds.append(step.predict(**step.preprocess_batch({**as_batch(batch)})))
    assert losses[0] != losses[1]
    assert np.array_equal(preds[0]["pi"].data, preds[1]["pi"].data)


@pytest.mark.parametrize("name", COVER)
def test_every_probe_kind_has_a_finite_loss(name: str) -> None:
    data = Clrs.Config()
    data.task = TASKS[name]
    config = experiments.exp_smoke().copy_tree().finalize().step
    config.model.spec = processed_spec(data)
    config.model.categories = CATEGORIES.get(name, {})
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    sampler = build_sampler(name, -1, seed=0, length=4, track_max_steps=False)
    feedback = sampler.next(2)
    if TASKS[name].pred_as_input:
        feedback = process_pred_as_input(feedback)
    loss, _ = step.loss_and_outputs(as_batch(process_permutations(feedback)))
    assert bool(loss.isfinite())


def test_predict_hardens_a_permutation_into_one_hot_rows() -> None:
    data = Clrs.Config()
    data.task = TASKS["insertion_sort"]
    config = experiments.exp_smoke().copy_tree().finalize().step
    config.model.spec = processed_spec(data)
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    sampler = build_sampler(
        "insertion_sort",
        -1,
        seed=0,
        length=3,
        track_max_steps=False,
    )
    feedback = process_permutations(sampler.next(2))
    preds = step.predict(**step.preprocess_batch({**as_batch(feedback)}))
    perm = preds["pred"]
    assert perm.type_ == Type.PERMUTATION_POINTER
    assert np.array_equal(perm.data.sum(-1), np.ones((2, 3)))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
