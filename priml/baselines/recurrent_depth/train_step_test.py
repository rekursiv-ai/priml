from __future__ import annotations

from pathlib import Path
from typing import Final, cast

from torch import Tensor
from torch.nn import functional

import pytest
import torch

from priml.baselines.recurrent_depth.model_test import (
    BATCH,
    LENGTH,
    MEAN,
    VOCAB,
    tiny_model,
)
from priml.baselines.recurrent_depth.optimizer import EllisAdam
from priml.baselines.recurrent_depth.train_step import (
    RecurrentDepthTrainStep,
    Trapezoid,
)
from priml.loss.simple_loss import SimpleLoss, cross_entropy
from priml.math.probability import weyl_randint
from priml.optimizers.composite import CompositeOptimizer
from priml.train.parallelism import NoParallel


_CWD: Final[Path] = Path(__file__).resolve().parent


def tiny_step() -> RecurrentDepthTrainStep.Config:
    """``exp000``'s step on the tiny model, eager, on the CPU, in float32."""
    config = RecurrentDepthTrainStep.Config()
    config.model = tiny_model()
    config.compile = None
    config.dtype_autocast = None
    config.parallelism = NoParallel.Config(device="cpu")
    return config


def tiny_batch() -> dict[str, Tensor]:
    """Return a batch as their collate makes it: contiguous, shifted by one."""
    ids = weyl_randint(0, VOCAB, (BATCH, LENGTH + 1))
    return {"media": ids[:, :-1].contiguous(), "label": ids[:, 1:].contiguous()}


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 0.0),
        (1, 4e-5 * 1 / 4096),
        (4095, 4e-5 * 4095 / 4096),
        (4096, 4e-5),
        (238_418 - 4096, 4e-5),
        (238_418 - 4095, 4e-5 * 4095 / 4096),
        (238_418, 0.0),
        (238_419, 0.0),
    ],
)
def test_the_rate_is_their_trapezoid(step: int, expected: float) -> None:
    assert Trapezoid.Config().make().learning_rate(4e-5, step=step) == expected


def test_the_cooldown_stops_at_its_floor() -> None:
    config = Trapezoid.Config(warmup_steps=2, cooldown_steps=4, max_steps=10)
    config.min_lr = 1.0
    rates = [config.make().learning_rate(8.0, step=s) for s in (5, 6, 7, 9, 12)]
    assert rates == [8.0, 8.0, 6.0, 2.0, 1.0]


def test_the_plateau_holds_the_rate_itself_at_both_corners() -> None:
    # 0.1 * 3 / 3 rounds to 0.10000000000000002, so a ramp at a corner shows.
    config = Trapezoid.Config(warmup_steps=3, cooldown_steps=3, max_steps=9)
    rates = [config.make().learning_rate(0.1, step=s) for s in (3, 6)]
    assert rates == [0.1, 0.1]


def test_their_three_groups_route_the_table_and_spare_the_norms() -> None:
    step = tiny_step().make()
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    names = {id(p): n for n, p in step.model.named_parameters()}
    groups = [
        [
            names[id(p)]
            for g in member.param_groups
            for p in cast(list[Tensor], g["params"])
        ]
        for member in optimizer.optimizers
    ]
    weights, table, norms = groups
    assert table == ["embed.weight"]
    assert all("norm" in n or "bias" in n for n in norms)
    assert not any("norm" in n or "bias" in n or "embed" in n for n in weights)
    assert "adapter.weight" in weights
    assert len(weights) + len(table) + len(norms) == len(names)
    decays = [
        g["weight_decay"]
        for member in optimizer.optimizers
        for g in member.param_groups
    ]
    assert decays == [4e-5, 4e-5, 0.0]
    assert all(isinstance(m, EllisAdam) for m in optimizer.optimizers)


def test_the_first_step_skips_its_update_and_later_ones_take_theirs() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    before = {n: p.detach().clone() for n, p in step.model.named_parameters()}
    result = step.train_step(**batch)
    assert all(torch.equal(p, before[n]) for n, p in step.model.named_parameters())
    assert all(p.grad is None for p in step.model.parameters())
    assert (step.global_step, step.model.step) == (1, 1)
    for group in step.optimizer.param_groups:
        lr = cast(Tensor, group["lr"])
        assert (lr.dtype, lr.item()) == (
            torch.float32,
            torch.tensor(4e-5 / 4096).item(),
        )
    logits = result["model"]
    per_position = functional.cross_entropy(
        logits.view(-1, VOCAB),
        batch["label"].reshape(-1),
        reduction="none",
    )
    expected = per_position.double().sum() / per_position.numel()
    assert torch.equal(result["loss"], expected.float().reshape(1))
    step.train_step(**batch)
    changed = [
        n for n, p in step.model.named_parameters() if not torch.equal(p, before[n])
    ]
    assert "embed.weight" in changed
    assert (step.global_step, step.model.step) == (2, 2)


def test_a_non_finite_gradient_skips_the_update() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    step.train_step(**batch)
    before = {n: p.detach().clone() for n, p in step.model.named_parameters()}
    handle = step.model.adapter.weight.register_hook(lambda g: g * torch.inf)
    step.train_step(**batch)
    handle.remove()
    assert step.last_grad_norm is not None
    assert not bool(torch.isfinite(step.last_grad_norm))
    assert all(torch.equal(p, before[n]) for n, p in step.model.named_parameters())
    assert step.global_step == 2


def test_an_empty_clip_is_refused_since_the_skip_reads_its_norm() -> None:
    config = tiny_step()
    config.clip = None
    with pytest.raises(ValueError, match="clip must be set"):
        config.make()


def test_validation_scores_every_label_but_their_pad() -> None:
    config = tiny_step()
    config.pad_label = 2
    step = config.make()
    batch = tiny_batch()
    torch.manual_seed(0)
    # Not the mean depth, which the model runs when no depth is given.
    depth = MEAN + 1
    loss = step.validation_loss(batch["media"], batch["label"], depth=depth)
    assert step.model.training
    step.model.eval()
    torch.manual_seed(0)
    with torch.no_grad():
        logits = step.model(batch["media"], torch.as_tensor([depth, 0]))
    labels = batch["label"].reshape(-1)
    per_position = functional.cross_entropy(
        logits.view(-1, VOCAB),
        labels,
        ignore_index=2,
        reduction="none",
    )
    expected = per_position.double().sum() / (labels != 2).sum()
    assert bool((labels == 2).any())
    assert torch.equal(loss, expected.float())
    torch.manual_seed(0)
    result = step.eval_loss(**batch)
    torch.manual_seed(0)
    at_mean = step.validation_loss(batch["media"], batch["label"], depth=MEAN)
    assert torch.equal(result["loss"], at_mean.reshape(1))
    assert torch.equal(result["model"], result["loss"])


def test_the_loss_slots_are_their_cross_entropies_and_are_the_ones_called() -> None:
    config = RecurrentDepthTrainStep.Config()
    for slot in (config.loss, config.loss_eval):
        assert isinstance(slot, SimpleLoss.Config)
        assert (slot.loss_fn, slot.kwargs) == (cross_entropy, {"reduction": "none"})
    assert config.pad_label == -1
    batch = tiny_batch()
    losses: list[tuple[Tensor, Tensor]] = []
    for smoothing in (0.0, 0.25):
        config = tiny_step()
        for slot in (config.loss, config.loss_eval):
            assert isinstance(slot, SimpleLoss.Config)
            slot.kwargs["label_smoothing"] = smoothing
        torch.manual_seed(0)
        step = config.make()
        torch.manual_seed(1)
        trained = step.train_step(**batch)["loss"]
        torch.manual_seed(2)
        evaluated = step.eval_loss(**batch)["loss"]
        losses.append((trained, evaluated))
    (plain_train, plain_eval), (smooth_train, smooth_eval) = losses
    assert not torch.equal(plain_train, smooth_train)
    assert not torch.equal(plain_eval, smooth_eval)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
