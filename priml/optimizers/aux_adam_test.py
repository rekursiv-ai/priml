"""Tests for group-stepped AdamW used by sparse optimizer partitions."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

import math

from torch import Tensor, nn

import pytest
import torch

from priml.optimizers.aux_adam import AuxAdam


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_aux_adam_updates_gradient_parameters_and_advances_group(
    dtype: torch.dtype,
) -> None:
    """Correct each update by the group's counter, which a skipped gradient advances."""
    initial = torch.tensor([0.5, -1.25], dtype=dtype)
    gradients = {
        1: torch.tensor([0.375, -0.625], dtype=dtype),
        3: torch.tensor([1.125, 1.875], dtype=dtype),
    }
    idle = nn.Parameter(torch.ones(3))
    parameter = nn.Parameter(initial.clone())
    optimizer = AuxAdam.Config(
        lr=0.07,
        betas=(0.72, 0.91),
        eps=0.1,
        weight_decay=0.13,
    ).make()([idle, parameter])
    for step in (1, 2, 3):
        parameter.grad = gradients.get(step)
        optimizer.step()

    assert optimizer.param_groups[0]["step"] == 3
    assert idle not in optimizer.state
    expected = _longhand(
        initial,
        gradients=gradients,
        lr=0.07,
        beta1=0.72,
        beta2=0.91,
        eps=0.1,
        weight_decay=0.13,
    )
    torch.testing.assert_close(parameter.detach(), expected)


def _longhand(
    parameter: Tensor,
    *,
    gradients: dict[int, Tensor],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> Tensor:
    """Return the parameter after one documented update per ``step: gradient``."""
    first = torch.zeros_like(parameter)
    second = torch.zeros_like(parameter)
    for step, gradient in gradients.items():
        first = beta1 * first + (1 - beta1) * gradient
        second = beta2 * second + (1 - beta2) * gradient.square()
        correction = cast(float, (1 - beta2**step) ** 0.5 / (1 - beta1**step))
        update = first / (second.sqrt() + eps)
        parameter = parameter * (1 - lr * weight_decay) - lr * correction * update
    return parameter


def test_aux_adam_increments_the_group_without_any_gradient() -> None:
    """Keep group schedule state aligned on steps with absent gradients."""
    parameter = nn.Parameter(torch.tensor([0.5, -1.25]))
    optimizer = AuxAdam.Config().make()([parameter])
    initial = parameter.detach().clone()

    optimizer.step()

    group = optimizer.param_groups[0]
    assert group["step"] == 1
    assert parameter not in optimizer.state
    assert torch.equal(parameter, initial)


def test_aux_adam_defaults_keep_the_released_auxiliary_recipe() -> None:
    """Keep the default rate, moments, epsilon, and decay explicit."""
    config = AuxAdam.Config()
    optimizer = AuxAdam([nn.Parameter(torch.ones(2))])
    group = optimizer.param_groups[0]

    assert config.lr == 1e-4
    assert config.betas == (0.9, 0.95)
    assert config.eps == 1e-8
    assert config.weight_decay == 0.1
    assert group["lr"] == config.lr
    assert group["betas"] == config.betas
    assert group["eps"] == config.eps
    assert group["weight_decay"] == config.weight_decay


def test_aux_adam_closure_runs_once_with_grad_enabled() -> None:
    """Run an optimizer closure once and preserve its loss value."""
    parameter = nn.Parameter(torch.tensor([1.5, -2.0]))
    optimizer = AuxAdam.Config().make()([parameter])
    calls = 0

    def closure() -> Tensor:
        nonlocal calls
        calls += 1
        assert torch.is_grad_enabled()
        optimizer.zero_grad()
        loss = parameter.square().sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert calls == 1
    assert isinstance(loss, Tensor)
    assert loss.item() == 6.25
    assert optimizer.param_groups[0]["step"] == 1


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (partial(AuxAdam, lr=-1.0), "Learning rate"),
        (partial(AuxAdam, lr=math.nan), "Learning rate"),
        (partial(AuxAdam, betas=(1.0, 0.9)), "Betas"),
        (partial(AuxAdam, betas=(0.9, -0.1)), "Betas"),
        (partial(AuxAdam, betas=(math.nan, 0.9)), "Betas"),
        (partial(AuxAdam, eps=-1e-8), "Epsilon"),
        (partial(AuxAdam, eps=math.inf), "Epsilon"),
        (partial(AuxAdam, weight_decay=-0.1), "Weight decay"),
        (partial(AuxAdam, weight_decay=math.nan), "Weight decay"),
    ],
)
def test_aux_adam_rejects_invalid_hyperparameters(
    build: Callable[..., AuxAdam],
    message: str,
) -> None:
    """Reject invalid rates, moment coefficients, epsilon, and decay."""
    with pytest.raises(ValueError, match=message):
        build([nn.Parameter(torch.ones(2))])


def test_aux_adam_accepts_every_hyperparameter_at_zero() -> None:
    """With no memory, no floor and no decay the update is the gradient's sign."""
    parameter = nn.Parameter(torch.tensor([0.5, -1.25]))
    parameter.grad = torch.tensor([2.0, -4.0])
    AuxAdam([parameter], lr=0.25, betas=(0.0, 0.0), eps=0.0, weight_decay=0.0).step()
    assert torch.equal(parameter, torch.tensor([0.25, -1.0]))
    AuxAdam([parameter], lr=0.0).step()
    assert torch.equal(parameter, torch.tensor([0.25, -1.0]))


def test_aux_adam_rejects_sparse_gradients() -> None:
    """Reject sparse gradients before dense moment arithmetic."""
    parameter = nn.Parameter(torch.ones(3))
    optimizer = AuxAdam.Config().make()([parameter])
    parameter.grad = torch.ones(3).to_sparse()

    with pytest.raises(RuntimeError, match="does not support sparse gradients"):
        optimizer.step()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
