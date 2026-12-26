"""Tests for optimizer learning-rate utilities."""

from __future__ import annotations

from torch import nn
from treekle import ReadError

import pytest
import torch

from priml.optimizers.lr import (
    apply_lr_scale,
    apply_lr_schedule,
    cosine_warmup_lr,
    learning_rate,
    lr_scale,
    remember_initial_lrs,
    step_optimizers,
    zero_optimizers,
)


def test_lr_scale_warms_up_then_cosine_decays_and_clamps() -> None:
    assert lr_scale(0, 10, warmup_steps=2, min_ratio=0.1) == 0.0
    assert lr_scale(1, 10, warmup_steps=2, min_ratio=0.1) == 0.5
    assert lr_scale(2, 10, warmup_steps=2, min_ratio=0.1) == 1.0
    assert lr_scale(6, 10, warmup_steps=2, min_ratio=0.1) == pytest.approx(0.55)
    assert lr_scale(10, 10, warmup_steps=2, min_ratio=0.1) == 0.1
    assert lr_scale(12, 10, warmup_steps=2, min_ratio=0.1) == 0.1
    assert lr_scale(0, 0) == 1.0
    assert lr_scale(0, 0, warmup_steps=1) == 0.0
    assert lr_scale(-1, 4, warmup_steps=1) == -1.0
    assert lr_scale(3, 3, warmup_steps=2) == 0.0


def test_learning_rate_helpers_preserve_initial_rate_and_scale_groups() -> None:
    parameter = nn.Parameter(torch.zeros(2, 3))
    optimizer = torch.optim.SGD(
        [
            {"params": [parameter], "lr": 0.2},
            {"params": [nn.Parameter(torch.ones(3))], "lr": 0.4},
        ],
    )
    remember_initial_lrs([optimizer])
    optimizer.param_groups[0]["lr"] = 9.0
    optimizer.param_groups[1]["initial_lr"] = 0.8

    apply_lr_scale([optimizer], 0.25)

    assert [group["lr"] for group in optimizer.param_groups] == [0.05, 0.2]
    assert learning_rate(optimizer) == 0.05
    assert learning_rate(optimizer, group_index=1) == 0.2
    remember_initial_lrs([optimizer])
    assert [group["initial_lr"] for group in optimizer.param_groups] == [0.2, 0.8]


def test_learning_rate_requires_initial_rate_before_scaling() -> None:
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(2))], lr=0.3)
    with pytest.raises(KeyError, match="initial_lr"):
        apply_lr_scale([optimizer], 0.5)


def test_learning_rate_schedule_preserves_direct_warmup_operation_order() -> None:
    """A direct schedule keeps source multiply-then-divide rounding."""
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(2, 3))], lr=1e-2)
    remember_initial_lrs([optimizer])
    source_rate = (1e-2 * 3.0) / 2000.0

    apply_lr_schedule(
        [optimizer],
        lambda initial_rate: cosine_warmup_lr(
            initial_rate,
            step=3,
            total_steps=100,
            warmup_steps=2000,
        ),
    )

    assert optimizer.param_groups[0]["lr"] == source_rate
    apply_lr_scale([optimizer], 3.0 / 2000.0)
    assert optimizer.param_groups[0]["lr"] != source_rate


def test_cosine_warmup_rate_decays_after_warmup() -> None:
    """The direct schedule follows the cosine floor after linear warmup."""
    assert cosine_warmup_lr(
        0.2,
        step=6,
        total_steps=10,
        warmup_steps=2,
        min_ratio=0.1,
    ) == pytest.approx(0.11)


def test_cosine_warmup_rate_peaks_at_the_initial_rate_and_ends_at_zero() -> None:
    """The peak is the initial rate itself, not one rounded by the warmup ratio."""
    rates = [
        cosine_warmup_lr(0.1, step=step, total_steps=10, warmup_steps=3)
        for step in (3, 10)
    ]
    assert rates == [0.1, 0.0]


def test_learning_rate_rejects_a_non_numeric_group_value() -> None:
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(2))], lr=0.3)
    optimizer.param_groups[0]["lr"] = "invalid"

    with pytest.raises(ReadError):
        learning_rate(optimizer)


def test_optimizer_helpers_step_and_zero_gradients() -> None:
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    parameter.grad = torch.tensor([1.5, 2.0])

    step_optimizers([optimizer])
    assert torch.allclose(parameter, torch.tensor([2.85, 3.8]))
    zero_optimizers([optimizer])
    assert parameter.grad is None
    parameter.grad = torch.ones_like(parameter)
    zero_optimizers([optimizer], set_to_none=False)
    assert torch.equal(parameter.grad, torch.zeros_like(parameter))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
