"""Tests for the rule's Triton kernels: their refusal off CUDA, the kernels on a GPU.

The kernels are checked against the torch reference at tolerance: Triton's
``exp`` is the fast ``ex2.approx`` and its contractions round once where torch
rounds twice. The torch reference itself is pinned bit for bit by the portable
golden in ``policy_gradient_test.py``.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, ClassVar, cast, override

import numpy as np
import pytest
import torch

from priml.loss import policy_gradient_kernel
from priml.loss.policy_gradient import LogProbs, TorchPPO
from priml.loss.policy_gradient_kernel import RuleKernels, TritonPPO
from priml.testing.devices import fake_accelerator
from priml.testing.launches import DispatchLog, RecordingKernel
from priml.testing.policy_gradient import random_minibatch
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor


WIDTH = TritonPPO.Config.ADVANTAGE_WIDTH


def test_off_cuda_every_stage_is_refused() -> None:
    # The torch rule's precise ``exp`` lands a few ulp from the kernels', so a
    # fallback would give one config different bits on a CPU host.
    batch = random_minibatch(rows=2, horizon=WIDTH)
    rule = TritonPPO.Config().make()
    logprobs = (
        TorchPPO.Config()
        .make()
        .log_probs(batch["decoded"], batch["actions"], batch["action_mask"])
    )
    with pytest.raises(
        ValueError,
        match=r"^TritonPPO runs on a CUDA device, not cpu; select TorchPPO to run the rule elsewhere$",
    ):
        rule.log_probs(batch["decoded"], batch["actions"], batch["action_mask"])
    with pytest.raises(ValueError, match="TorchPPO"):
        rule.advantage(logprobs.values, batch["rewards"], batch["terminals"])
    with pytest.raises(ValueError, match="TorchPPO"):
        rule.loss(
            logprobs,
            decoded=batch["decoded"],
            actions=batch["actions"],
            old_logprobs=batch["old_logprobs"],
            advantages=batch["values"],
            values=batch["values"],
            returns=batch["values"],
        )


def test_invalid_horizon_is_refused_without_cuda() -> None:
    rule = TritonPPO.Config().make()
    with pytest.raises(ValueError, match="positive multiple"):
        rule.check_horizon(0)
    with pytest.raises(ValueError, match="positive multiple"):
        rule.check_horizon(WIDTH + 1)


def test_loss_sums_are_added_across_program_blocks() -> None:
    rule = TritonPPO.Config().make()
    partials = torch.tensor(
        [[1, 2, 3, 4, 5, 6, 7, 8], [10, 20, 30, 40, 50, 60, 70, 80]],
        dtype=torch.float32,
    )
    assert torch.equal(
        rule.sum_blocks(partials),
        torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.float32),
    )


def test_the_kernels_take_the_reference_rules_coefficients() -> None:
    config = TritonPPO.Config()
    config.entropy_coefficient = 0.25
    config.block = 128
    config.num_warps = 4
    rule = config.make()
    assert rule.entropy_coefficient == 0.25
    assert rule.block == 128
    assert rule.num_warps == 4


@pytest.mark.parametrize(("block", "num_warps"), [(100, 8), (256, 3)])
def test_a_launch_size_triton_cannot_tile_is_refused(
    block: int,
    num_warps: int,
) -> None:
    config = TritonPPO.Config()
    config.block = block
    config.num_warps = num_warps
    with pytest.raises(ValueError, match="power of two"):
        config.make()


@pytest.mark.parametrize("horizon", [0, WIDTH // 2, WIDTH + 1])
def test_a_horizon_the_advantage_kernel_cannot_tile_is_refused(horizon: int) -> None:
    rule = TritonPPO.Config().make()
    rule.check_horizon(2 * WIDTH)
    with pytest.raises(ValueError, match=f"multiple of {WIDTH}"):
        rule.check_horizon(horizon)


def test_the_rule_runs_its_own_ops_with_its_coefficients_on_cuda_tensors() -> None:
    """On a fake accelerator each stage reaches its op, which writes outputs it allocated.

    The ops run no kernel on fake tensors; the kernels' arithmetic is the
    interpreter test's and the GPU tests'.
    """
    batch = random_minibatch(rows=2, horizon=WIDTH, num_actions=3, seed=3)
    config = _distinct_coefficients()
    log = DispatchLog()
    with fake_accelerator("TritonPPO") as cuda:
        fake = {name: value.to(cuda) for name, value in batch.items()}
        rule = config.make()
        with log:
            logprobs = rule.log_probs(
                fake["decoded"],
                fake["actions"],
                fake["action_mask"],
            )
            advantages, returns = rule.advantage(
                logprobs.values,
                fake["rewards"].float(),
                fake["terminals"],
            )
            loss = rule.loss(
                logprobs,
                decoded=fake["decoded"],
                actions=fake["actions"],
                old_logprobs=fake["old_logprobs"],
                advantages=advantages,
                values=fake["values"],
                returns=returns,
            )
    prefix = f"priml_ppo::{TritonPPO.__module__.replace('.', '_')}_TritonPPO_"
    assert [
        (name.removeprefix(prefix), keywords)
        for name, keywords in log.calls
        if name.startswith("priml_ppo::")
    ] == [
        ("log_probs", {"block": 16, "num_warps": 1}),
        ("advantage", {"discount": 0.75, "trace_decay": 0.5}),
        (
            "loss",
            {
                "clip_epsilon": 0.125,
                "value_clip_epsilon": 0.375,
                "value_coefficient": 0.625,
                "entropy_coefficient": 0.0625,
                "block": 16,
                "num_warps": 1,
            },
        ),
    ]
    rows, horizon = batch["actions"].shape
    assert logprobs.values.dtype == batch["decoded"].dtype
    assert logprobs.logps.shape == (rows, horizon, 3)
    assert logprobs.new_lp.shape == (rows, horizon)
    assert (advantages.dtype, returns.shape) == (torch.float32, (rows, horizon))
    assert loss.grad_logits.shape == logprobs.logps.shape
    assert loss.grad_values.shape == (rows, horizon)
    assert loss.losses.shape == (len(TorchPPO.Config.LOSS_NAMES),)


def test_the_launches_hand_each_kernel_its_buffers_sizes_and_options() -> None:
    """Sixteen rows at a block of eight make two scoring and loss programs."""
    batch = random_minibatch(rows=2, horizon=WIDTH, num_actions=3, seed=3)
    rows, horizon = batch["actions"].shape
    scored = [
        torch.empty(rows, horizon, dtype=batch["decoded"].dtype),
        torch.empty(rows, horizon, 3),
        torch.empty(rows, horizon),
    ]
    scoring = [batch["decoded"], batch["actions"], batch["action_mask"]]
    policy_gradient_kernel._launch_log_probs(
        scoring,
        scored,
        rule=_RecordedPPO,
        block=8,
        num_warps=2,
    )
    walked = [torch.empty(rows, horizon), torch.empty(rows, horizon)]
    walking = [scored[0], batch["rewards"], batch["terminals"]]
    policy_gradient_kernel._launch_advantage(
        walking,
        walked,
        rule=_RecordedPPO,
        discount=0.75,
        trace_decay=0.5,
    )
    gradients = [torch.empty(rows, horizon, 3), torch.empty(rows, horizon)]
    partials = torch.empty(2, len(TorchPPO.Config.LOSS_NAMES))
    losing = [
        scored[1],
        scored[2],
        batch["decoded"],
        batch["actions"],
        batch["old_logprobs"],
        *walked,
        batch["values"],
    ]
    policy_gradient_kernel._launch_loss(
        losing,
        [*gradients, partials],
        rule=_RecordedPPO,
        block=8,
        num_warps=2,
        clip_epsilon=0.125,
        value_clip_epsilon=0.375,
        value_coefficient=0.625,
        entropy_coefficient=0.0625,
    )
    kernels = _recorded_kernels()
    options = {"enable_fp_fusion": False}
    for kernel, grid, buffers, rest, keywords in (
        (
            kernels.cache,
            (2,),
            [(*scoring, *scored)],
            (rows * horizon,),
            {"num_actions": 3, "block": 8, "num_warps": 2},
        ),
        (
            kernels.advantage,
            (1,),
            [tuple(walking), *walked],
            (rows, horizon, 0.75, 0.5),
            {"block": 64, "width": WIDTH, "num_warps": 2},
        ),
        (
            kernels.loss,
            (2,),
            [tuple(losing), (*gradients, partials)],
            (rows * horizon, 0.125, 0.375, 0.625, 0.0625),
            {"num_actions": 3, "block": 8, "num_warps": 2},
        ),
    ):
        assert isinstance(kernel, RecordingKernel)
        args, kwargs = kernel.calls[-1]
        assert kernel.grids[-1] == grid
        assert _identities(args[: len(buffers)]) == _identities(buffers)
        assert args[len(buffers) :] == rest
        assert kwargs == keywords | options


def test_a_65th_row_takes_a_second_advantage_program() -> None:
    policy_gradient_kernel._launch_advantage(
        [torch.empty(65, WIDTH) for _ in range(3)],
        [torch.empty(65, WIDTH) for _ in range(2)],
        rule=_RecordedPPO,
        discount=0.75,
        trace_decay=0.5,
    )
    kernel = _recorded_kernels().advantage
    assert isinstance(kernel, RecordingKernel)
    assert kernel.grids[-1] == (2,)


def test_the_kernels_match_the_torch_reference_under_the_triton_interpreter() -> None:
    """Triton's CPU interpreter runs each launch's kernel body on host tensors.

    A two-by-eight minibatch exercises every Triton stage with distinct axes.
    """
    # The logsumexp's ``where`` evaluates the rescale it discards, whose ``exp``
    # overflows to inf on a GPU as well; numpy would otherwise raise it.
    with (
        triton_interpreter(policy_gradient_kernel._kernels),
        np.errstate(over="ignore"),
    ):
        _assert_launches_match_reference()


def _assert_launches_match_reference() -> None:
    batch = random_minibatch(rows=2, horizon=WIDTH, num_actions=2, seed=3)
    reference = TorchPPO.Config().make()
    inputs = (batch["decoded"], batch["actions"], batch["action_mask"])
    expected = reference.log_probs(*inputs)
    actual = LogProbs(
        values=torch.empty_like(expected.values),
        logps=torch.empty_like(expected.logps),
        new_lp=torch.empty_like(expected.new_lp),
    )
    policy_gradient_kernel._launch_log_probs(
        list(inputs),
        [actual.values, actual.logps, actual.new_lp],
        rule=TritonPPO,
        block=16,
        num_warps=1,
    )
    assert torch.equal(actual.values, expected.values)
    torch.testing.assert_close(actual.logps, expected.logps, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(actual.new_lp, expected.new_lp, rtol=1e-5, atol=1e-4)

    expected_adv, expected_ret = reference.advantage(
        expected.values,
        batch["rewards"],
        batch["terminals"],
    )
    actual_adv, actual_ret = (
        torch.empty_like(expected_adv),
        torch.empty_like(expected_ret),
    )
    policy_gradient_kernel._launch_advantage(
        [expected.values.contiguous(), batch["rewards"], batch["terminals"]],
        [actual_adv, actual_ret],
        rule=TritonPPO,
        discount=reference.discount,
        trace_decay=reference.trace_decay,
    )
    torch.testing.assert_close(actual_adv, expected_adv)
    torch.testing.assert_close(actual_ret, expected_ret)

    expected_loss = reference.loss(
        expected,
        decoded=batch["decoded"],
        actions=batch["actions"],
        old_logprobs=batch["old_logprobs"],
        advantages=expected_adv,
        values=batch["values"],
        returns=expected_ret,
    )
    grad_logits = torch.empty_like(expected.logps)
    grad_values = torch.empty_like(expected.new_lp)
    partials = torch.empty(1, len(TorchPPO.Config.LOSS_NAMES))
    policy_gradient_kernel._launch_loss(
        [
            expected.logps,
            expected.new_lp,
            batch["decoded"],
            batch["actions"],
            batch["old_logprobs"],
            expected_adv,
            batch["values"],
            expected_ret,
        ],
        [grad_logits, grad_values, partials],
        rule=TritonPPO,
        block=16,
        num_warps=1,
        clip_epsilon=reference.clip_epsilon,
        value_clip_epsilon=reference.value_clip_epsilon,
        value_coefficient=reference.value_coefficient,
        entropy_coefficient=reference.entropy_coefficient,
    )
    torch.testing.assert_close(
        grad_logits,
        expected_loss.grad_logits,
        rtol=1e-3,
        atol=1e-7,
    )
    torch.testing.assert_close(
        grad_values,
        expected_loss.grad_values,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        partials.sum(0),
        expected_loss.losses,
        rtol=1e-3,
        atol=1e-5,
    )


def _cuda_batch(rows: int, horizon: int) -> dict[str, Tensor]:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    return random_minibatch(rows=rows, horizon=horizon, device="cuda", seed=3)


@pytest.mark.gpu_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_the_triton_kernels_match_the_torch_reference(dtype: torch.dtype) -> None:
    """Over a bf16 policy's fused rows, or an fp32 decoder's."""
    batch = _cuda_batch(128, 256)
    reference = TorchPPO.Config().make()
    triton_ppo = TritonPPO.Config().make()
    batch["decoded"] = batch["decoded"].to(dtype)
    inputs = (batch["decoded"], batch["actions"], batch["action_mask"])
    expected = reference.log_probs(*inputs)
    actual = triton_ppo.log_probs(*inputs)
    assert torch.equal(actual.values, expected.values)
    torch.testing.assert_close(actual.logps, expected.logps, rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(actual.new_lp, expected.new_lp, rtol=1e-5, atol=1e-4)

    expected_adv, expected_ret = reference.advantage(
        expected.values,
        batch["rewards"],
        batch["terminals"],
    )
    actual_adv, actual_ret = triton_ppo.advantage(
        expected.values,
        batch["rewards"],
        batch["terminals"],
    )
    # The kernel contracts ``decay * lastlam`` into its add; bf16 storage hides most
    # of that ulp, and torch's bf16 tolerance holds the rest.
    torch.testing.assert_close(actual_adv, expected_adv)
    torch.testing.assert_close(actual_ret, expected_ret)

    expected_loss = reference.loss(
        expected,
        decoded=batch["decoded"],
        actions=batch["actions"],
        old_logprobs=batch["old_logprobs"],
        advantages=expected_adv,
        values=batch["values"],
        returns=expected_ret,
    )
    actual_loss = triton_ppo.loss(
        LogProbs(values=actual.values, logps=expected.logps, new_lp=expected.new_lp),
        decoded=batch["decoded"],
        actions=batch["actions"],
        old_logprobs=batch["old_logprobs"],
        advantages=expected_adv,
        values=batch["values"],
        returns=expected_ret,
    )
    torch.testing.assert_close(
        actual_loss.grad_logits,
        expected_loss.grad_logits,
        rtol=1e-3,
        atol=1e-7,
    )
    torch.testing.assert_close(
        actual_loss.grad_values,
        expected_loss.grad_values,
        rtol=1e-5,
        atol=1e-7,
    )
    torch.testing.assert_close(
        actual_loss.losses,
        expected_loss.losses,
        rtol=1e-3,
        atol=1e-5,
    )


@pytest.mark.gpu_triton
def test_the_advantage_kernel_stores_the_dtype_its_inputs_promote_to() -> None:
    """fp32 rewards give fp32 advantages and returns: the reference's, to 1e-5.

    The tolerance leaves room for a contracted ``decay * lastlam``, one fp32
    ulp per step that the decay keeps from growing.
    """
    batch = _cuda_batch(128, 256)
    reference = TorchPPO.Config().make()
    triton_ppo = TritonPPO.Config().make()
    values, terminals = batch["values"], batch["terminals"]
    rewards = batch["rewards"].float() * 1.1
    expected = reference.advantage(values, rewards, terminals)
    actual = triton_ppo.advantage(values, rewards, terminals)
    rounded = triton_ppo.advantage(values, rewards.bfloat16(), terminals)
    for ours, theirs, low in zip(actual, expected, rounded, strict=True):
        assert ours.dtype == torch.float32
        assert low.dtype == torch.bfloat16
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-6)


def _distinct_coefficients() -> TritonPPO.Config:
    """Return a rule whose every coefficient and launch size differs from the others."""
    config = TritonPPO.Config()
    config.discount = 0.75
    config.trace_decay = 0.5
    config.clip_epsilon = 0.125
    config.value_clip_epsilon = 0.375
    config.value_coefficient = 0.625
    config.entropy_coefficient = 0.0625
    config.block = 16
    config.num_warps = 1
    return config


def _identities(values: Sequence[object]) -> list[object]:
    """Each tensor by identity, each tuple of them element by element."""
    return [
        tuple(map(id, cast("tuple[object, ...]", value)))
        if isinstance(value, tuple)
        else id(value)
        for value in values
    ]


class _RecordedPPO(TritonPPO):
    """A rule whose launches reach recording kernels, with a launch option of its own."""

    launch_options: ClassVar[dict[str, bool]] = {"enable_fp_fusion": False}

    @classmethod
    @override
    def kernels(cls) -> RuleKernels:
        return _recorded_kernels()


@cache
def _recorded_kernels() -> RuleKernels:
    """Return :class:`_RecordedPPO`'s kernels, one set for the process."""
    return RuleKernels(
        cache=RecordingKernel(),
        advantage=RecordingKernel(),
        loss=RecordingKernel(),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
