"""Training is a function of its config: tiny CPU runs through the reference slots.

The GPU goldens pin the bits. These pin what makes them meaningful on any
host: two fresh runs agree bit for bit, and an evaluation between epochs moves
nothing the training reads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.env import WorldPool
from priml.baselines.craftax.testing import tiny_policy, tiny_train_step
from priml.baselines.craftax.train_step import AgentWindows
from priml.optimizers.fused_muon import FusedMuon


if TYPE_CHECKING:
    from torch import Tensor


@eager(world=tiny_world)
def _train(*, evaluate_between: bool) -> list[Tensor]:
    """Run two of the tiny pipeline's epochs; return the masters."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        config = tiny_train_step()
        config.env.num_envs = 2
        config.env.restart = WorldPool.Config(num_worlds=2)
        policy = tiny_policy(dtype=torch.float32)
        policy.channels_hidden = 3
        policy.num_layers = 1
        config.model = policy
        config.rollout.horizon = 2
        windows = config.learner
        assert isinstance(windows, AgentWindows.Config)
        windows.minibatch_size = 2 * config.env.num_envs
        torch.manual_seed(0)
        step = config.make()
        try:
            step.train_step()
            if evaluate_between:
                evaluation = step.make_evaluator()
                try:
                    evaluation.reset()
                    evaluation.collect()
                finally:
                    evaluation.close()
            step.train_step()
            assert isinstance(step.optimizer, FusedMuon)
            return [master.clone() for master in step.optimizer.master_weights]
        finally:
            step.close()


@pytest.fixture(scope="module")
def plain_run() -> list[Tensor]:
    """Return the masters of one run without an evaluation, for both comparisons."""
    return _train(evaluate_between=False)


@pytest.mark.parametrize("evaluate_between", [False, True])
def test_a_fresh_run_trains_identically_with_or_without_an_evaluation(
    plain_run: list[Tensor],
    evaluate_between: bool,
) -> None:
    trained = _train(evaluate_between=evaluate_between)
    assert all(torch.equal(a, b) for a, b in zip(plain_run, trained, strict=True))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
