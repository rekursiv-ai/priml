"""Tests for the cadence: endless ticks, the checkpoint, and the evaluation batches."""

from __future__ import annotations

from typing import cast

import itertools

import numpy as np
import pytest
import torch.distributed as dist

from priml.baselines.craftax.data import CraftaxRollouts
from priml.baselines.craftax.evaluation import Played
from priml.baselines.craftax.game.state import LOG_DTYPE
from priml.train.custom_types import TrainStepProtocol


def test_the_cadence_ticks_once_per_training_step_without_end() -> None:
    """More than experiments.exp010's 15,258 epochs: ``max_steps`` ends a run."""
    ticks = list(
        itertools.islice(CraftaxRollouts.Config().make().train_dataloader(), 20_000),
    )

    assert len(ticks) == 20_000
    assert all(tick == {"valid_count": 1} for tick in ticks)
    assert ticks[0] is not ticks[1]


def test_a_checkpoint_carries_the_pass_count_alone() -> None:
    rollouts = CraftaxRollouts.Config().make()
    rollouts.timer_epoch.global_count = 3
    resumed = CraftaxRollouts.Config().make()
    resumed.load_state_dict(rollouts.state_dict())

    assert list(rollouts.state_dict()) == ["timer_epoch"]
    assert resumed.timer_epoch.global_count == 3


class _Evaluator:
    def __init__(self, played: Played) -> None:
        self.played = played
        self.closed = False

    def play(self) -> Played:
        return self.played

    def close(self) -> None:
        self.closed = True


class _Step:
    """Hands out one evaluator per call, as a train step's ``make_evaluator`` does."""

    def __init__(self) -> None:
        self.made: list[_Evaluator] = []

    def make_evaluator(self) -> _Evaluator:
        evaluator = _Evaluator(
            Played(logs=np.zeros(1, dtype=LOG_DTYPE), rollouts=1, gameplay_seconds=0.0),
        )
        self.made.append(evaluator)
        return evaluator


def test_an_eval_is_one_fresh_evaluation_played_and_closed() -> None:
    rollouts = CraftaxRollouts.Config().make()
    step = _Step()
    rollouts.bind_step(cast(TrainStepProtocol, step))

    loader = rollouts.eval_dataloader()
    assert step.made == []
    batches = list(loader)

    (evaluator,) = step.made
    assert batches == [
        {"valid_count": 1, "metric_only": True, "played": evaluator.played},
    ]
    assert batches[0]["played"] is evaluator.played
    assert batches[0]["metric_only"] is True
    assert evaluator.closed


def test_a_rank_past_zero_plays_no_evaluation_and_yields_one_empty_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every replica holds rank 0's weights, so rank 0's evaluation is every rank's.

    The others yield one batch of no weight, so each rank draws as many batches
    as rank 0, and the loop's per-batch collectives pair up.
    """
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    rollouts = CraftaxRollouts.Config().make()
    step = _Step()
    rollouts.bind_step(cast(TrainStepProtocol, step))

    assert list(rollouts.eval_dataloader()) == [{"valid_count": 0, "metric_only": True}]
    assert step.made == []
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    assert len(list(rollouts.eval_dataloader())) == len(step.made) == 1


def test_evaluation_without_a_bound_step_fails_loudly() -> None:
    with pytest.raises(
        TypeError,
        match=r"^evaluation requires a bound step with make_evaluator\(\)$",
    ):
        CraftaxRollouts.Config().make().eval_dataloader()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
