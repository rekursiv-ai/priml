from __future__ import annotations

from collections.abc import Mapping
from typing import cast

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
    WeightedCrossEntropy,
    mean_over_examples,
    metrics,
)
from priml.loss.simple_loss import SimpleLoss, cross_entropy
from priml.testing.devices import fake_accelerator
from priml.train.parallelism import NoParallel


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
    logits = torch.tensor(
        [[0.0, 2.0, 1.0], [3.0, 0.0, 0.0], [0.0, 1.0, 4.0], [1.0, 2.0, 0.0]],
    )
    label = torch.tensor([1, 2, 2, 1])
    summed = metrics(logits, label, num_classes=3)
    expected = -torch.log_softmax(logits, -1)[torch.arange(4), label].sum()
    torch.testing.assert_close(summed["loss"], expected)
    assert summed["accuracy"].dtype == torch.int32
    assert summed["accuracy"].item() == 3
    assert summed["denominator"].dtype == logits.dtype
    assert summed["denominator"].item() == 4.0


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


def test_their_loss_is_the_summed_cross_entropy_over_its_count() -> None:
    logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 0.0]])
    label = torch.tensor([1, 2])
    per_example = WeightedCrossEntropy.Config().make()(logits, label=label)["loss"]
    expected = -torch.log_softmax(logits, dim=-1)[torch.arange(2), label]
    assert torch.equal(per_example, expected)
    summed = metrics(logits, label, num_classes=3)
    assert torch.equal(
        mean_over_examples(per_example),
        summed["loss"] / summed["denominator"],
    )


def test_their_loss_and_metrics_are_made_where_the_logits_live() -> None:
    with fake_accelerator("WeightedCrossEntropy and metrics") as device:
        logits = torch.zeros(BATCH, CLASSES, device=device)
        label = tiny_label().to(device)
        loss = WeightedCrossEntropy.Config().make()(logits, label=label)["loss"]
        summed = metrics(logits, label)
    made = [loss, summed["loss"], summed["accuracy"], summed["denominator"]]
    assert {t.device.type for t in made} == {"cuda"}


def test_both_passes_score_with_the_configured_loss() -> None:
    """The step calls its ``loss`` slot: a smoothed loss there is what both return."""
    config = tiny_step()
    smoothed = config.loss = SimpleLoss.Config(loss_fn=cross_entropy)
    smoothed.kwargs = {"reduction": "mean", "label_smoothing": 0.25}
    step = config.make()
    loss = smoothed.make()
    trained = step.train_step(media=tiny_media(), label=tiny_label())
    expected = loss(trained["model"], label=tiny_label())["loss"]
    assert torch.equal(trained["loss"], expected.reshape(1))
    evaluated = step.eval_loss(media=tiny_media(), label=tiny_label())
    expected = loss(evaluated["model"], label=tiny_label())["loss"]
    assert torch.equal(evaluated["loss"], expected.reshape(1))


def test_both_passes_score_a_model_of_any_class_count() -> None:
    """The one-hot width is the logits': seven classes, not their ten."""
    config = tiny_step()
    config.model.num_classes = 7
    step = config.make()
    label = tiny_label() % 7
    for result in (
        step.train_step(media=tiny_media(), label=label),
        step.eval_loss(media=tiny_media(), label=label),
    ):
        summed = cast(Mapping[str, torch.Tensor], result.get("metrics"))
        assert summed["denominator"].item() == BATCH
        torch.testing.assert_close(result["loss"], (summed["loss"] / BATCH).reshape(1))


def test_the_step_scores_with_their_loss() -> None:
    assert tiny_step().loss == WeightedCrossEntropy.Config()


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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
