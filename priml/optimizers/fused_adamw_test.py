"""Tests for the fused AdamW step."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from torch import Tensor

import pytest
import torch

from priml.optimizers.fused_adamw import FusedAdamW, _adamw_update, _compiled_update


if TYPE_CHECKING:
    from collections.abc import Callable


# Independent of the implementation under test: it is the arithmetic the module claims
# to perform, so an error in the module cannot hide here.
def _reference(
    parameter: Tensor,
    gradients: list[Tensor],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> Tensor:
    """One AdamW step per gradient written out longhand, in the fused spelling."""
    first = torch.zeros_like(parameter)
    second = torch.zeros_like(parameter)
    for step, gradient in enumerate(gradients, start=1):
        first = first.lerp(gradient, 1 - beta1)
        second = second.lerp(gradient.square(), 1 - beta2)
        denominator = (second / float(1 - beta2**step)).sqrt() + eps
        update = first / denominator * float(lr / (1 - beta1**step))
        parameter = parameter * (1 - lr * weight_decay) - update
    return parameter


@pytest.mark.parametrize(
    ("steps", "eps", "weight_decay"),
    [(2, 0.1, 0.3), (1, 1e-10, 0.0)],
)
def test_the_steps_match_the_longhand_arithmetic(
    steps: int,
    eps: float,
    weight_decay: float,
) -> None:
    """The compiled kernel computes what the module says it computes.

    Compared with a tolerance rather than ``torch.equal``: the reference runs
    the operations one at a time while the kernel is fused, so the two round
    differently in the last bits by construction. Bit equality against the
    REFERENCE IMPLEMENTATION is a different claim, and lives in the parity test
    beside the baseline that makes it.
    """
    torch.manual_seed(0)
    initial = torch.randn(8, 4)
    gradients = [torch.randn(8, 4) for _ in range(steps)]

    parameter = initial.clone().requires_grad_(True)
    # Eager: this asserts the arithmetic, which is the same either way, and
    # Dynamo traces the step on first use for 10s that is never cached. What
    # compiling changes is the last bits, which the goldens pin.
    optimizer = FusedAdamW(
        [parameter],
        lr=0.6,
        betas=(0.8, 0.95),
        eps=eps,
        weight_decay=weight_decay,
        compile=False,
    )
    for gradient in gradients:
        parameter.grad = gradient.clone()
        optimizer.step()

    expected = _reference(
        initial,
        gradients,
        lr=0.6,
        beta1=0.8,
        beta2=0.95,
        eps=eps,
        weight_decay=weight_decay,
    )
    torch.testing.assert_close(parameter.detach(), expected, rtol=0, atol=1e-6)


def test_the_bias_correction_divides_before_the_root() -> None:
    """The spelling is the point: it must NOT equal torch's split form.

    ``sqrt(v / bias2)`` and ``sqrt(v) / sqrt(bias2)`` agree in exact arithmetic
    and differ in the last bits, so a run is bit-comparable with the reference
    only under the first. If this ever passes, the kernel has been rewritten
    into torch's form and every parity claim resting on it is void.
    """
    torch.manual_seed(0)
    initial = torch.randn(64, 32)
    gradient = torch.randn(64, 32)

    ours = initial.clone().requires_grad_(True)
    ours.grad = gradient.clone()
    FusedAdamW([ours], lr=0.6, betas=(0.8, 0.95), eps=1e-10, compile=False).step()

    theirs = initial.clone().requires_grad_(True)
    theirs.grad = gradient.clone()
    torch.optim.AdamW(
        [theirs],
        lr=0.6,
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=0.0,
    ).step()

    assert not torch.equal(ours.detach(), theirs.detach())
    # Close, though: the two are the same algorithm, so a large gap would mean
    # a real error rather than the rounding this test is about.
    assert torch.allclose(ours.detach(), theirs.detach(), atol=1e-5)


def test_decoupled_decay_shrinks_a_parameter_with_no_gradient() -> None:
    """Decay multiplies the weight, so it applies even at zero gradient."""
    parameter = torch.full((4,), 2.0, requires_grad=True)
    parameter.grad = torch.zeros(4)
    FusedAdamW([parameter], lr=0.1, weight_decay=0.5, compile=False).step()
    # 2 * (1 - 0.1 * 0.5); the update itself is zero because the gradient is.
    assert torch.allclose(parameter.detach(), torch.full((4,), 1.9))


def test_the_schedule_can_move_the_rate_between_steps() -> None:
    """A rate written into the group must reach the next step.

    The scalars are 0-D tensors precisely so a scheduler can change them
    without recompiling; if they were ever baked in, the second step would
    silently reuse the first step's rate.
    """
    torch.manual_seed(0)
    parameter = torch.randn(4, requires_grad=True)
    optimizer = FusedAdamW([parameter], lr=0.1, compile=False)
    parameter.grad = torch.ones(4)
    optimizer.step()

    before = parameter.detach().clone()
    optimizer.param_groups[0]["lr"] = 0.0
    parameter.grad = torch.ones(4)
    optimizer.step()
    assert torch.equal(parameter.detach(), before)


def test_step_returns_the_closure_loss_computed_with_grad_enabled() -> None:
    """The closure re-evaluates under grad mode, and its loss is returned."""
    parameter = torch.full((2,), 3.0, requires_grad=True)
    optimizer = FusedAdamW([parameter], lr=0.1, compile=False)

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = (parameter**2).sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert isinstance(loss, Tensor)
    assert loss.item() == 18.0
    # First Adam step moves each coordinate by exactly lr against the gradient sign.
    torch.testing.assert_close(parameter.detach(), torch.full((2,), 2.9))


def test_compile_wraps_the_update_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``compile=True`` compiles the eager step once, statically, and shares it.

    ``torch.compile`` is faked: importing Dynamo costs ~0.4s, and the claim here
    is which function gets compiled and how often, not what Dynamo emits.
    """
    compiled: list[tuple[object, object]] = []

    def fake_compile(fn: object, *, dynamic: object) -> Callable[..., None]:
        compiled.append((fn, dynamic))
        return _adamw_update

    monkeypatch.setattr(torch, "compile", fake_compile)
    _compiled_update.cache_clear()
    try:
        first = FusedAdamW([torch.zeros(2, requires_grad=True)])
        second = FusedAdamW([torch.zeros(3, requires_grad=True)])
    finally:
        _compiled_update.cache_clear()

    assert compiled == [(_adamw_update, False)]
    assert first._update is second._update


def test_an_eager_optimizer_compiles_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(fn: object, *, dynamic: object) -> Callable[..., None]:
        raise AssertionError((fn, dynamic))

    monkeypatch.setattr(torch, "compile", refuse)
    _compiled_update.cache_clear()

    FusedAdamW([torch.zeros(2, requires_grad=True)], compile=False)


def test_parameters_without_a_gradient_are_left_alone() -> None:
    """A parameter the loss never reached keeps its value and gets no state."""
    stepped = torch.ones(2, requires_grad=True)
    idle = torch.ones(3, requires_grad=True)
    optimizer = FusedAdamW([stepped, idle], lr=0.1, weight_decay=0.5, compile=False)
    stepped.grad = torch.ones(2)

    optimizer.step()

    assert torch.equal(idle.detach(), torch.ones(3))
    assert idle not in optimizer.state
    assert not torch.equal(stepped.detach(), torch.ones(2))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        # A partially-applied CONSTRUCTOR per case, not a kwargs dict: a dict
        # holding values of four different types widens to
        # ``dict[str, object]``, and splatting that loses every argument's type
        # at the call. ``partial`` keeps each keyword checked against the
        # signature, which a lambda would not.
        (partial(FusedAdamW, lr=-1.0), "Learning rate must be finite and nonnegative"),
        (partial(FusedAdamW, betas=(1.0, 0.9)), "Betas must be finite and lie in"),
        (partial(FusedAdamW, eps=-1e-8), "Epsilon must be finite and nonnegative"),
        (
            partial(FusedAdamW, weight_decay=-0.1),
            "Weight decay must be finite and nonnegative",
        ),
        (partial(FusedAdamW, lr=float("nan")), "Learning rate must be finite"),
        (partial(FusedAdamW, lr=float("inf")), "Learning rate must be finite"),
        (partial(FusedAdamW, betas=(float("nan"), 0.9)), "Betas must be finite"),
        (partial(FusedAdamW, betas=(float("inf"), 0.9)), "Betas must be finite"),
        (partial(FusedAdamW, eps=float("nan")), "Epsilon must be finite"),
        (partial(FusedAdamW, eps=float("inf")), "Epsilon must be finite"),
        (partial(FusedAdamW, weight_decay=float("nan")), "Weight decay must be finite"),
        (partial(FusedAdamW, weight_decay=float("inf")), "Weight decay must be finite"),
    ],
)
def test_invalid_hyperparameters_are_refused(
    build: Callable[[list[Tensor]], FusedAdamW],
    message: str,
) -> None:
    """Every hyperparameter is bounded at construction, not at the first step."""
    with pytest.raises(ValueError, match=message):
        build([torch.zeros(2, requires_grad=True)])


def test_the_constructor_defaults_are_the_configs() -> None:
    config = FusedAdamW.Config()
    config.compile = False
    parameters = [torch.zeros(2, requires_grad=True)]
    built = FusedAdamW(parameters, compile=False)
    assert built.defaults == config.make()(parameters).defaults


def test_every_hyperparameter_may_be_zero() -> None:
    """With no memory and no floor the update is the gradient's sign."""
    parameter = torch.tensor([0.5, -1.25], requires_grad=True)
    parameter.grad = torch.tensor([2.0, -4.0])
    FusedAdamW([parameter], lr=0.25, betas=(0.0, 0.0), eps=0.0, compile=False).step()
    assert torch.equal(parameter.detach(), torch.tensor([0.25, -1.0]))
    FusedAdamW([parameter], lr=0.0, compile=False).step()
    assert torch.equal(parameter.detach(), torch.tensor([0.25, -1.0]))


def test_the_step_ignores_the_global_default_dtype() -> None:
    """Built under a half-precision default, the rate still holds its fp32 value."""
    stepped: list[Tensor] = []
    for dtype in (torch.float32, torch.bfloat16):
        parameter = torch.tensor([0.5, -1.25], requires_grad=True)
        parameter.grad = torch.tensor([0.3, -0.7])
        original = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            optimizer = FusedAdamW([parameter], lr=0.123, compile=False)
        finally:
            torch.set_default_dtype(original)
        optimizer.step()
        stepped.append(parameter.detach())
    assert torch.equal(stepped[0], stepped[1])


def test_the_config_builds_a_constructor_awaiting_parameters() -> None:
    """``make()`` yields a constructor: a config tree has no parameters."""
    config = FusedAdamW.Config()
    config.compile = False
    config.lr = 0.02
    config.betas = (0.8, 0.95)
    build = config.make()
    optimizer = build([torch.zeros(2, requires_grad=True)])
    assert optimizer.param_groups[0]["lr"] == 0.02
    assert optimizer.param_groups[0]["betas"] == (0.8, 0.95)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
