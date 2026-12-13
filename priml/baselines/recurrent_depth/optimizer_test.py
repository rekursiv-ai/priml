from __future__ import annotations

from typing import Final, cast

import pytest
import torch

from priml.baselines.recurrent_depth.optimizer import EllisAdam
from priml.math.probability import weyl_randn


ROWS: Final = 3
COLS: Final = 4
LR: Final = 4e-5
DECAY: Final = 4e-5
BETAS: Final = (0.9, 0.95)
EPS: Final = 1e-6


def _optimizer(param: torch.Tensor) -> EllisAdam:
    config = EllisAdam.Config()
    return config.make()([param])


def test_the_config_builds_their_defaults() -> None:
    param = torch.zeros(ROWS, COLS, requires_grad=True)
    (group,) = _optimizer(param).param_groups
    assert (group["init_lr"], group["betas"], group["eps"], group["weight_decay"]) == (
        LR,
        BETAS,
        EPS,
        DECAY,
    )
    lr = cast(torch.Tensor, group["lr"])
    assert (lr.dtype, lr.item()) == (torch.float32, torch.tensor(LR).item())


def test_the_rate_is_float32_whatever_the_default_dtype() -> None:
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        optimizer = _optimizer(torch.zeros(ROWS, COLS, requires_grad=True))
    finally:
        torch.set_default_dtype(default)
    (group,) = optimizer.param_groups
    assert cast(torch.Tensor, group["lr"]).dtype == torch.float32


def test_three_updates_follow_their_operation_order() -> None:
    param = weyl_randn(ROWS, COLS).requires_grad_()
    optimizer = _optimizer(param)
    expected = param.detach().clone().double()
    m = v = torch.zeros(0)
    for step, rate in enumerate((LR / 2, LR, LR / 4), start=1):
        # Growing gradients engage the clip; one tiny entry sits on the floor.
        grad = weyl_randn(ROWS, COLS, salt=step) * 10.0**step
        grad[0, 0] = 1e-7
        param.grad = grad.clone()
        (group,) = optimizer.param_groups
        group["lr"] = torch.tensor(rate, dtype=torch.float32)
        optimizer.step()
        g = grad.double()
        if step == 1:
            m, v = g.clone(), g.square()
        m = m + (g - m) * (1 - BETAS[0])
        v = v * BETAS[1] + g * g * (1 - BETAS[1])
        v = v.clamp(min=EPS**2)
        rms = (g.square() / v).mean().sqrt()
        assert (step == 1) == bool(rms <= 1.0)
        size = rate / rms.clamp(min=1.0) / (1 - BETAS[0] ** step)
        expected = expected * (1 - rate / LR * DECAY)
        correction = cast(float, (1 - BETAS[1] ** step) ** 0.5)
        update = torch.atan2(m, v.sqrt() / correction)
        expected = expected - size * update
        torch.testing.assert_close(
            param.detach().double(),
            expected,
            rtol=1e-5,
            atol=1e-12,
        )
        state = cast(dict[str, torch.Tensor], optimizer.state[param])
        assert int(state["step"]) == step
        torch.testing.assert_close(state["exp_avg"].double(), m, rtol=1e-5, atol=0)
        torch.testing.assert_close(state["exp_avg_sq"].double(), v, rtol=1e-5, atol=0)


def test_the_first_moments_are_the_first_gradient() -> None:
    param = weyl_randn(ROWS, COLS).requires_grad_()
    optimizer = _optimizer(param)
    grad = weyl_randn(ROWS, COLS, salt=3)
    param.grad = grad.clone()
    optimizer.step()
    state = cast(dict[str, torch.Tensor], optimizer.state[param])
    # Lerp of g toward g is g; the second moment is g^2 decayed toward itself.
    assert torch.equal(state["exp_avg"], grad)
    assert torch.equal(
        state["exp_avg_sq"],
        grad.square().mul(0.95).addcmul(grad, grad, value=1 - 0.95).clamp(min=EPS**2),
    )


def test_parameters_without_a_gradient_stay_put_and_the_closure_runs() -> None:
    param = weyl_randn(ROWS, COLS).requires_grad_()
    before = param.detach().clone()
    optimizer = _optimizer(param)
    calls: list[int] = []

    def closure() -> float:
        calls.append(1)
        assert torch.is_grad_enabled()
        return 2.5

    assert optimizer.step(closure) == pytest.approx(2.5)
    assert optimizer.step() is None
    assert calls == [1]
    assert torch.equal(param.detach(), before)
    assert not optimizer.state


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
