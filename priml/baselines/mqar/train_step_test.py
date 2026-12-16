from __future__ import annotations

from pathlib import Path
from typing import Final, cast, override

from configgle import PartialConfig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.baselines.mqar.model_test import BATCH, LENGTH, VOCAB, tiny_model
from priml.baselines.mqar.train_step import MqarTrainStep
from priml.loss.simple_loss import SimpleLoss, cross_entropy
from priml.math.probability import weyl_randint
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import expect_golden_mismatch
from priml.train.parallelism import NoParallel


_CWD: Final[Path] = Path(__file__).resolve().parent

UPDATES: Final = 5


def tiny_step() -> MqarTrainStep.Config:
    """``exp000``'s step on the tiny model, on the CPU, its cosine over 7 epochs."""
    config = MqarTrainStep.Config()
    config.model = tiny_model()
    config.parallelism = NoParallel.Config(device="cpu")
    schedule = config.lr_schedule
    assert isinstance(schedule, RecursiveCosine.Config)
    schedule.T_max = 7
    return config


def tiny_batch() -> dict[str, Tensor]:
    """Weyl ids; every other label scored, the rest ``-100``."""
    media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    label = weyl_randint(0, VOCAB, (BATCH, LENGTH)).flip(0)
    label[:, ::2] = -100
    return {"media": media, "label": label}


def test_an_update_backpropagates_the_scored_mean_cross_entropy() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    before = {n: p.detach().clone() for n, p in step.model.named_parameters()}
    result = step.train_step(**batch)
    logits = result["model"]
    expected = functional.cross_entropy(
        logits.reshape(-1, VOCAB),
        batch["label"].flatten(),
        ignore_index=-100,
    )
    assert torch.equal(result["loss"], expected.reshape(1))
    assert step.global_step == 1
    moved = [
        n for n, p in step.model.named_parameters() if not torch.equal(p, before[n])
    ]
    assert moved == list(before)
    assert all(p.grad is None for p in step.model.parameters())


def test_the_default_loss_is_their_mean_cross_entropy() -> None:
    loss = MqarTrainStep.Config().loss
    assert loss == SimpleLoss.Config(
        loss_fn=cross_entropy,
        kwargs={"reduction": "none"},
    )


def test_both_passes_score_with_the_configured_loss() -> None:
    """The slot the config prints is the loss the step computes.

    Smoothing moves the loss only if the step reads the slot; the eval pass
    keeps the train pass's weights, so both compare against one forward each.
    """
    config = tiny_step()
    config.loss = SimpleLoss.Config(
        loss_fn=cross_entropy,
        kwargs={"reduction": "none", "label_smoothing": 0.25},
    )
    step = config.make()
    batch = tiny_batch()
    labels = batch["label"].flatten()

    def smoothed_mean(logits: Tensor) -> Tensor:
        per_position = functional.cross_entropy(
            logits.reshape(-1, VOCAB),
            labels,
            reduction="none",
            label_smoothing=0.25,
        )
        mean = per_position.double().sum() / (labels != -100).sum()
        return mean.float().reshape(1)

    trained = step.train_step(**batch)
    assert torch.equal(trained["loss"], smoothed_mean(trained["model"]))
    evaluated = step.eval_loss(**batch)
    assert torch.equal(evaluated["loss"], smoothed_mean(evaluated["model"]))


def test_the_rate_follows_the_cosine_by_completed_epochs() -> None:
    step = tiny_step().make()
    schedule = RecursiveCosine.Config(T_max=7).make()
    for epoch in (0, 0, 3):
        step.timer_epoch.global_count = epoch
        step.train_step(**tiny_batch())
        rates = {g["lr"] for g in step.optimizer.param_groups}
        assert rates == {schedule.learning_rate(1e-3, step=epoch)}
    step.apply_learning_rate(schedule_step=5)
    rates = {g["lr"] for g in step.optimizer.param_groups}
    assert rates == {schedule.learning_rate(1e-3, step=5)}


def test_the_optimizer_is_their_adamw() -> None:
    step = tiny_step().make()
    (group,) = step.optimizer.param_groups
    assert (group["weight_decay"], group["betas"], group["eps"]) == (
        0.1,
        (0.9, 0.999),
        1e-8,
    )
    params = cast(list[Tensor], group["params"])
    assert [id(p) for p in params] == [id(p) for p in step.model.parameters()]
    assert step.config.compile is None


def test_evaluation_is_their_compute_loss_in_eval_mode() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    result = step.eval_loss(**batch)
    model = step.model
    assert model.training
    model.eval()
    with torch.no_grad():
        logits = cast(Tensor, model(batch["media"]))
    labels = batch["label"].flatten()
    per_position = functional.cross_entropy(
        logits.reshape(-1, VOCAB),
        labels,
        reduction="none",
    )
    expected = per_position.double().sum() / (labels != -100).sum()
    assert torch.equal(result["model"], logits)
    assert torch.equal(result["loss"], expected.float().reshape(1))


class _Updates(nn.Module):
    """Runs ``UPDATES`` train steps; the golden harness fills and replays it.

    The harness fills parameters and compares ``state_dict`` before and after,
    so the step's model is registered as this module's own child.
    """

    def __init__(self, config: MqarTrainStep.Config) -> None:
        super().__init__()
        self.step = config.make()
        self.inner = self.step.model

    @override
    def forward(self, media: Tensor, label: Tensor) -> Tensor:
        losses: list[Tensor] = []
        for epoch in range(UPDATES):
            # Across epoch boundaries, so every update runs at its own rate.
            self.step.timer_epoch.global_count = epoch
            losses.append(self.step.train_step(media=media, label=label)["loss"])
        return torch.cat(losses)


def test_five_updates_match_the_golden(regenerate_b4b: bool) -> None:
    """Pin OUR loss, dropout draws, AdamW, and cosine over five updates, bit for bit.

    Minted from this code after ``scripts/zoology_parity.py`` proved five
    updates of exp000 equal to Zoology's; this compares with that snapshot only.
    """
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="train_step",
        build_module=lambda: _Updates(tiny_step()),
        build_input=tiny_batch,
        seed=42,
    )


def test_the_golden_detects_a_changed_weight_decay() -> None:
    def build() -> nn.Module:
        config = tiny_step()
        optimizer = config.optimizer
        assert isinstance(optimizer, PartialConfig)
        optimizer.weight_decay = 0.11
        return _Updates(config)

    with expect_golden_mismatch("bitwise comparison failed"):
        assert_bfb_against_golden(
            regenerate=False,
            golden_dir=_CWD / "testdata",
            golden_name="train_step",
            build_module=build,
            build_input=tiny_batch,
            seed=42,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
