from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import math

from configgle import Makeable, PartialConfig
from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.shakespeare_char.model import NanoGpt
from priml.baselines.shakespeare_char.model_test import BATCH, LENGTH, VOCAB, tiny_model
from priml.baselines.shakespeare_char.train_step import (
    Cycles,
    NanoGptRate,
    NanoGptTrainStep,
)
from priml.math.probability import weyl_randint
from priml.math.schedules import constant, cosine, one_cycle
from priml.optimizers.composite import CompositeOptimizer
from priml.testing.bfb import assert_bfb_against_golden
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent


def tiny_step() -> NanoGptTrainStep.Config:
    """``exp000``'s step on the tiny model, eager, on the CPU, in float32."""
    config = NanoGptTrainStep.Config()
    config.model = tiny_model()
    config.compile = None
    config.dtype_autocast = None
    config.parallelism = NoParallel.Config(device="cpu")
    return config


def tiny_batch() -> dict[str, Tensor]:
    ids = weyl_randint(0, VOCAB, (BATCH, LENGTH + 1))
    return {"media": ids[:, :-1], "label": ids[:, 1:]}


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (0, 1e-3 * 1 / 101),
        (99, 1e-3 * 100 / 101),
        (100, 1e-3),
        (2550, 1e-4 + 0.5 * (1.0 + math.cos(math.pi * 2450 / 4900)) * (1e-3 - 1e-4)),
        (5000, 1e-4),
        (5001, 1e-4),
    ],
)
def test_the_rate_is_get_lr(step: int, expected: float) -> None:
    rate = NanoGptRate.Config().make()
    assert rate.learning_rate(1e-3, step=step) == expected


def test_the_rate_needs_a_horizon_past_its_warmup() -> None:
    with pytest.raises(
        ValueError,
        match="decay_steps 100 must exceed warmup_steps 100",
    ):
        NanoGptRate.Config(decay_steps=100).make()


def test_weight_decay_falls_on_matrices_only() -> None:
    step = tiny_step().make()
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    decayed, plain = optimizer.optimizers
    model = step.model
    assert isinstance(model, NanoGpt)
    matrices = {id(p) for p in model.parameters() if p.ndim >= 2}
    vectors = {id(p) for p in model.parameters() if p.ndim < 2}
    groups = [
        {id(p) for g in member.param_groups for p in cast(list[Tensor], g["params"])}
        for member in (decayed, plain)
    ]
    assert groups == [matrices, vectors]
    for member, decay in ((decayed, 0.1), (plain, 0.0)):
        (group,) = member.param_groups
        assert (group["weight_decay"], group["betas"], group["fused"]) == (
            decay,
            (0.9, 0.99),
            True,
        )


def test_each_update_runs_at_its_scheduled_rate_on_the_mean_loss() -> None:
    step = tiny_step().make()
    batch = tiny_batch()
    rate = NanoGptRate.Config().make()
    for update in range(3):
        result = step.train_step(**batch)
        rates = {g["lr"] for g in step.optimizer.param_groups}
        assert rates == {rate.learning_rate(1e-3, step=update)}
        logits = result["model"]
        expected = functional.cross_entropy(
            logits.view(-1, VOCAB),
            batch["label"].reshape(-1),
        )
        torch.testing.assert_close(result["loss"], expected.reshape(1))
    assert step.global_step == 3


def test_evaluation_returns_the_forward_s_mean_cross_entropy() -> None:
    """The loss nanoGPT's ``model(X, Y)`` returns: the mean, reduced in-kernel."""
    step = tiny_step().make()
    batch = tiny_batch()
    result = step.eval_loss(**batch)
    model = step.model
    model.eval()
    with torch.no_grad():
        logits = cast(Tensor, model(batch["media"]))
        expected = functional.cross_entropy(
            logits.view(-1, VOCAB),
            batch["label"].reshape(-1),
            ignore_index=-1,
        )
    assert torch.equal(result["model"], logits)
    assert torch.equal(result["loss"], expected.reshape(1))
    model.train()
    step.eval_loss(**batch)
    assert model.training is True


def test_a_label_of_minus_one_is_not_scored() -> None:
    batch = tiny_batch()
    label = batch["label"].clone()
    label[:, 0] = -1
    result = tiny_step().make().eval_loss(media=batch["media"], label=label)
    expected = functional.cross_entropy(
        result["model"][:, 1:].reshape(-1, VOCAB),
        label[:, 1:].reshape(-1),
    )
    torch.testing.assert_close(result["loss"], expected.reshape(1))


@pytest.mark.parametrize(
    ("progress", "expected"),
    [
        (0.0, cosine(0.0)),
        (0.25, cosine(0.5)),
        (0.5, one_cycle(0.0, warmup_fraction=0.25, initial=0.0)),
        (0.5 + 0.25 / 4, one_cycle(0.125, warmup_fraction=0.25, initial=0.0)),
        (1.0, one_cycle(1.0, warmup_fraction=0.25, initial=0.0)),
    ],
)
def test_cycles_run_each_schedule_over_its_share_of_the_run(
    progress: float,
    expected: float,
) -> None:
    config = Cycles.Config()
    restart = PartialConfig(one_cycle, warmup_fraction=0.25, initial=0.0)
    config.schedules = [PartialConfig(cosine), restart]
    assert config.make()(progress) == expected


def test_cycles_need_a_schedule() -> None:
    with pytest.raises(ValueError, match="at least one schedule"):
        Cycles.Config().make()


def _constant_rate_step(
    optimizer: Makeable[Callable[..., torch.optim.Optimizer]] | None,
    reset_optimizer_at: list[int],
) -> NanoGptTrainStep:
    config = tiny_step()
    config.lr_schedule = PartialConfig(constant)
    config.reset_optimizer_at = reset_optimizer_at
    if optimizer is not None:
        config.optimizer = optimizer
    torch.manual_seed(0)
    step = config.make()
    assert isinstance(step, NanoGptTrainStep)
    return step


@pytest.mark.parametrize(
    "optimizer",
    [None, PartialConfig(torch.optim.AdamW, lr=1e-3)],
    ids=["composite", "plain"],
)
def test_an_optimizer_reset_takes_the_update_a_fresh_optimizer_takes(
    optimizer: Makeable[Callable[..., torch.optim.Optimizer]] | None,
) -> None:
    first, second = tiny_batch(), {k: v.flip(0) for k, v in tiny_batch().items()}
    reset = _constant_rate_step(optimizer, [1])
    reset.train_step(**first)
    after_first = {k: v.clone() for k, v in reset.model.state_dict().items()}
    # Every second update draws the same dropout masks.
    torch.manual_seed(1)
    reset.train_step(**second)

    fresh = _constant_rate_step(optimizer, [])
    fresh.model.load_state_dict(after_first)
    torch.manual_seed(1)
    fresh.train_step(**second)

    carried = _constant_rate_step(optimizer, [])
    carried.train_step(**first)
    torch.manual_seed(1)
    carried.train_step(**second)

    for name, weight in reset.model.state_dict().items():
        assert torch.equal(weight, fresh.model.state_dict()[name]), name
    name = "blocks.0.attn.proj_qkv.weight"
    assert not torch.equal(
        reset.model.state_dict()[name],
        carried.model.state_dict()[name],
    )


class _Recorded(nn.Module):
    """Stands in for ``torch.compile``'s wrapper: runs the model, counts calls."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.calls = 0

    @override
    def forward(self, media: Tensor) -> Tensor:
        self.calls += 1
        return cast(Tensor, self.model(media))


def test_evaluation_runs_the_compiled_model_as_estimate_loss_does() -> None:
    """train.py compiles ``model`` before ``estimate_loss`` scores through it."""
    config = tiny_step()
    config.compile = PartialConfig(_Recorded)
    step = config.make()
    batch = tiny_batch()
    step.train_step(**batch)
    compiled = step._compiled_model
    assert isinstance(compiled, _Recorded)
    result = step.eval_loss(**batch)
    assert compiled.calls == 2
    assert step.model.training
    step.model.eval()
    with torch.no_grad():
        logits = cast(Tensor, step.model(batch["media"]))
    assert torch.equal(result["model"], logits)


def test_three_updates_match_the_golden(regenerate_b4b: bool) -> None:
    """Pin OUR loss, optimizer, rate, and clip over three updates, bit for bit.

    Minted from this code after ``scripts/nanogpt_parity.py`` proved five
    updates equal to nanoGPT's; this test compares with that snapshot, not with
    nanoGPT.
    """
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="train_step",
        build_module=lambda: _TrainStepModule(tiny_step()),
        build_input=tiny_batch,
        seed=42,
    )


def test_the_golden_detects_a_changed_beta() -> None:
    def build() -> nn.Module:
        config = tiny_step()
        assert isinstance(config.optimizer, CompositeOptimizer.Config)
        for member in config.optimizer.optimizers:
            assert isinstance(member, PartialConfig)
            member.betas = (0.9, 0.991)
        return _TrainStepModule(config)

    with pytest.raises(AssertionError, match="bitwise comparison failed"):
        assert_bfb_against_golden(
            regenerate=False,
            golden_dir=_CWD / "testdata",
            golden_name="train_step",
            build_module=build,
            build_input=tiny_batch,
            seed=42,
        )


class _TrainStepModule(nn.Module):
    """Adapts a train step to the module the golden harness fills and replays.

    The harness fills parameters and compares ``state_dict`` before and after,
    so the step's model is registered here as this module's own child.
    """

    def __init__(self, config: NanoGptTrainStep.Config) -> None:
        super().__init__()
        self.step = config.make()
        self.inner = self.step.model

    @override
    def forward(self, media: Tensor, label: Tensor) -> Tensor:
        losses = [
            self.step.train_step(media=media, label=label)["loss"] for _ in range(3)
        ]
        return torch.cat(losses)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
