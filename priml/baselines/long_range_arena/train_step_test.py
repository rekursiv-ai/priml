from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

from configgle import PartialConfig
from torch import nn

import pytest
import torch

from priml.baselines.long_range_arena.experiments import exp000
from priml.baselines.long_range_arena.model_test import (
    BATCH,
    CLASSES,
    tiny_media,
    tiny_model,
)
from priml.baselines.long_range_arena.train_step import (
    ListOpsTrainStep,
    RsqrtWarmup,
    metrics,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch, put_steps
from priml.train.parallelism import NoParallel


_CWD: Final[Path] = Path(__file__).resolve().parent

UPDATES: Final = 3
"""Updates the golden replays: a zero rate, the peak, and the rsqrt decay."""


def tiny_step() -> ListOpsTrainStep.Config:
    """exp000's step, with its optimizer, on the tiny model, on the CPU."""
    config = exp000().step.copy_tree()
    config.model = tiny_model()
    # One update of warmup, so three updates reach the rsqrt decay.
    schedule = config.lr_schedule
    assert isinstance(schedule, RsqrtWarmup.Config)
    schedule.warmup_steps = 1
    config.parallelism = NoParallel.Config(device="cpu")
    return config


def tiny_label() -> torch.Tensor:
    return torch.arange(BATCH) * 3 % CLASSES


def test_their_adam_step_is_adamw() -> None:
    """At t = 1 the corrected moments are g and g**2: their step is ``lr * g / (|g| + eps)``
    plus the decay ``lr * weight_decay * p`` of the weights before it.
    """
    p = nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float64))
    optimizer = exp000().step.optimizer.make()([p])
    (group,) = optimizer.param_groups
    lr, decay, eps = (cast(float, group[k]) for k in ("lr", "weight_decay", "eps"))
    grad = torch.tensor([0.5, -0.25], dtype=torch.float64)
    p.grad = grad
    optimizer.step()
    old = torch.tensor([1.0, -2.0], dtype=torch.float64)
    expected = old - lr * decay * old - lr * grad / (grad.abs() + eps)
    torch.testing.assert_close(p.detach(), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.0),
        (250, 0.05 * 0.25 / 1000**0.5),
        (1000, 0.05 / 1000**0.5),
        (4000, 0.05 / 4000**0.5),
    ],
)
def test_the_rate_warms_linearly_then_falls_as_rsqrt(
    step: int,
    expected: float,
) -> None:
    rate = RsqrtWarmup(RsqrtWarmup.Config())
    assert rate.learning_rate(0.05, step=step) == expected


def test_the_rate_needs_a_warmup() -> None:
    with pytest.raises(ValueError, match="warmup_steps 0 must be positive"):
        RsqrtWarmup(RsqrtWarmup.Config(warmup_steps=0))


def test_metrics_sum_the_loss_count_hits_and_count_examples() -> None:
    logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
    summed = metrics(logits, torch.tensor([1, 2]), num_classes=3)
    expected = -(torch.log_softmax(logits, -1)[[0, 1], [1, 2]]).sum()
    torch.testing.assert_close(summed["loss"], expected)
    assert summed["accuracy"].dtype == torch.int32
    assert summed["accuracy"].item() == 1
    assert summed["denominator"].item() == 2.0


def test_an_update_runs_at_its_scheduled_rate_on_the_mean_loss() -> None:
    step = tiny_step().make()
    rate = RsqrtWarmup(RsqrtWarmup.Config(warmup_steps=1))
    for update in range(3):
        result = step.train_step(media=tiny_media(), label=tiny_label())
        (group,) = step.optimizer.param_groups
        assert group["lr"] == rate.learning_rate(0.05, step=update)
        summed = cast(Mapping[str, torch.Tensor], result.get("metrics"))
        assert summed["denominator"].item() == BATCH
        torch.testing.assert_close(result["loss"], (summed["loss"] / BATCH).reshape(1))
    assert step.global_step == 3


def test_evaluation_scores_in_eval_mode_and_keeps_training_mode() -> None:
    step = tiny_step().make()
    step.model.train()
    result = step.eval_loss(media=tiny_media(), label=tiny_label())
    assert step.model.training
    step.model.eval()
    with torch.no_grad():
        logits = cast(torch.Tensor, step.model(tiny_media()))
    assert torch.equal(result["model"], logits)
    summed = cast(Mapping[str, torch.Tensor], result.get("metrics"))
    assert summed["accuracy"].dtype == torch.int32


def _record(config: ListOpsTrainStep.Config) -> dict[str, torch.Tensor]:
    """Record seeded updates, then an evaluation."""
    with host_agnostic_numerics(), torch.random.fork_rng():
        torch.manual_seed(0)
        step = config.make()
        steps: list[dict[str, torch.Tensor]] = []
        for _ in range(UPDATES):
            result = step.train_step(media=tiny_media(), label=tiny_label())
            steps.append(
                {
                    "loss": result["loss"],
                    "rate": torch.tensor(step.optimizer.param_groups[0]["lr"]),
                },
            )
        record: dict[str, torch.Tensor] = {}
        put_steps(record, "update", steps)
        optimizer = step.optimizer
        assert isinstance(optimizer, torch.optim.AdamW)
        for name, parameter in step.model.named_parameters():
            record[f"param/{name}"] = parameter.detach().clone()
            state = cast(dict[str, torch.Tensor], optimizer.state[parameter])
            record[f"exp_avg/{name}"] = state["exp_avg"]
            record[f"exp_avg_sq/{name}"] = state["exp_avg_sq"]
        _, summed = step.eval_metrics(media=tiny_media(), label=tiny_label())
        record |= {f"eval/{k}": summed[k] for k in ("loss", "accuracy", "denominator")}
    return record


def test_three_updates_and_an_evaluation_match_the_golden() -> None:
    """Pin OUR seeded initialization, loss, AdamW, rate, dropout, and evaluation."""
    assert_tensor_golden(_CWD / "testdata" / "train_step.pt", _record(tiny_step()))


def test_the_golden_detects_a_changed_beta() -> None:
    config = tiny_step()
    adam = config.optimizer
    assert isinstance(adam, PartialConfig)
    adam.betas = (0.9, 0.981)
    with expect_golden_mismatch("param/"):
        assert_tensor_golden(_CWD / "testdata" / "train_step.pt", _record(config))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
