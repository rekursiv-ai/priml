"""Tests for the CLRS update; ``experiments_test`` holds exp000's bit-for-bit lock."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from configgle import Fig
from torch import Tensor

import numpy as np
import pytest
import torch

from priml.baselines.clrs import experiments
from priml.baselines.clrs.data import TASKS, Clrs, as_batch, processed_spec
from priml.baselines.clrs.losses import ClrsLoss
from priml.baselines.clrs.net_test import COVER
from priml.baselines.clrs.samplers import (
    build_sampler,
    process_permutations,
    process_pred_as_input,
)
from priml.baselines.clrs.specs import CATEGORIES, Type
from priml.baselines.clrs.train_step import ClrsTrainStep
from priml.train.grad_clip import GlobalNormClip


if TYPE_CHECKING:
    from priml.baselines.clrs.model import Probe
    from priml.baselines.clrs.probing import DataPoint
    from priml.baselines.clrs.samplers import Feedback
    from priml.loss.custom_types import LossOutput


def _step() -> ClrsTrainStep:
    config = experiments.exp_smoke().copy_tree().finalize().step
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    return step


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


def test_the_recipe_is_adam_at_one_thousandth_clipped_at_norm_one() -> None:
    step = _step()
    assert isinstance(step.optimizer, torch.optim.Adam)
    (group,) = step.optimizer.param_groups
    assert (group["lr"], group["betas"], group["eps"]) == (1e-3, (0.9, 0.999), 1e-8)
    assert isinstance(step.clip, GlobalNormClip)
    assert step.clip.max_norm == 1.0


def test_an_update_returns_its_loss_and_moves_the_weights() -> None:
    (batch,) = _batches(1)
    torch.manual_seed(0)
    step = _step()
    before = {n: p.detach().clone() for n, p in step.model.named_parameters()}
    expected = step.loss_and_outputs(as_batch(batch))[0].detach()
    step.optimizer.zero_grad()
    result = step.train_step(**step.preprocess_batch({**as_batch(batch)}))
    assert torch.equal(result["loss"], expected.reshape(1))
    assert result["model"] is result["loss"]
    assert not result["loss"].requires_grad
    assert any(not torch.equal(p, before[n]) for n, p in step.model.named_parameters())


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


def test_the_default_loss_is_the_clrs_loss_and_the_update_reads_the_slot() -> None:
    class _Halved:
        """A loss slot: the CLRS loss, halved."""

        class Config(Fig["_Halved"]):
            """Nothing to configure."""

        def __init__(self, config: Config) -> None:
            del config
            self.inner = ClrsLoss.Config().make()

        def __call__(
            self,
            output: tuple[dict[str, Tensor], list[dict[str, Tensor]]],
            *,
            hints: tuple[Probe, ...],
            lengths: Tensor,
            outputs: tuple[Probe, ...],
            nb_nodes: int,
        ) -> LossOutput:
            loss = self.inner(
                output,
                hints=hints,
                lengths=lengths,
                outputs=outputs,
                nb_nodes=nb_nodes,
            )["loss"]
            return {"loss": loss / 2}

    (batch,) = _batches(1)
    torch.manual_seed(0)
    default_step = _step()
    assert isinstance(default_step.loss, ClrsLoss)
    default = default_step.loss_and_outputs(as_batch(batch))[0]
    config = experiments.exp_smoke().copy_tree().finalize().step
    config.loss = _Halved.Config()
    torch.manual_seed(0)
    step = config.make()
    assert isinstance(step, ClrsTrainStep)
    assert torch.equal(step.loss_and_outputs(as_batch(batch))[0], default / 2)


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
