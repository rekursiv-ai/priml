from __future__ import annotations

from pathlib import Path
from typing import Final, cast, override

from torch import Tensor, nn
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
from priml.math.probability import weyl_randint
from priml.optimizers.composite import CompositeOptimizer
from priml.testing.bfb import assert_bfb_against_golden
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
    assert step.global_step == 1
    for group in step.optimizer.param_groups:
        lr = cast(Tensor, group["lr"])
        assert (lr.dtype, lr.item()) == (
            torch.float32,
            torch.tensor(4e-5 / 4096).item(),
        )
    logits = result["model"]
    expected = functional.cross_entropy(
        logits.view(-1, VOCAB),
        batch["label"].reshape(-1),
    )
    assert torch.equal(result["loss"], expected.reshape(1))
    step.train_step(**batch)
    changed = [
        n for n, p in step.model.named_parameters() if not torch.equal(p, before[n])
    ]
    assert "embed.weight" in changed
    assert step.global_step == 2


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


def test_validation_scores_every_label_but_their_pad() -> None:
    config = tiny_step()
    config.pad_id = 2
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
    expected = functional.cross_entropy(
        logits.view(-1, VOCAB),
        batch["label"].reshape(-1),
        ignore_index=2,
    )
    assert bool((batch["label"] == 2).any())
    assert torch.equal(loss, expected)
    torch.manual_seed(0)
    result = step.eval_loss(**batch)
    torch.manual_seed(0)
    at_mean = step.validation_loss(batch["media"], batch["label"], depth=MEAN)
    assert torch.equal(result["loss"], at_mean.reshape(1))
    assert torch.equal(result["model"], result["loss"])


def test_three_steps_match_the_golden() -> None:
    """Pin OUR loss, sampler, clip, rate, and ELLISAdam over three steps, bit for bit.

    Minted from this code after ``scripts/recpre_parity.py`` proved seven steps
    equal to theirs; this test compares with that snapshot, not with theirs.
    """
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="train_step",
        build_module=lambda: _TrainStepModule(tiny_step()),
        build_input=tiny_batch,
        seed=233,
    )


def test_the_golden_detects_a_changed_epsilon() -> None:
    def build() -> nn.Module:
        config = tiny_step()
        assert isinstance(config.optimizer, CompositeOptimizer.Config)
        for member in config.optimizer.optimizers:
            assert isinstance(member, EllisAdam.Config)
            member.eps = 2e-6
        return _TrainStepModule(config)

    with pytest.raises(AssertionError, match="bitwise comparison failed"):
        assert_bfb_against_golden(
            golden_dir=_CWD / "testdata",
            golden_name="train_step",
            build_module=build,
            build_input=tiny_batch,
            seed=233,
        )


class _TrainStepModule(nn.Module):
    """Adapts a train step to the module the golden harness fills and replays."""

    def __init__(self, config: RecurrentDepthTrainStep.Config) -> None:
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
