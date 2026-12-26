"""Unit tests for the source-faithful DPPO objective."""

from __future__ import annotations

import math

import pytest
import torch

from priml.baselines.tmax.objective import (
    INVALID_LOGPROB,
    binary_divergence,
    binary_kl,
    binary_total_variation,
    dppo_mask,
    dppo_token_loss,
    importance_ratio,
    mask_logprobs,
    masked_mean,
)


def test_importance_ratio_is_unclamped() -> None:
    """Keep the full probability ratio instead of applying PPO's clip."""
    ratio = importance_ratio(torch.tensor([-0.1, -10.0]), torch.tensor([-0.2, -10.5]))
    torch.testing.assert_close(ratio, torch.exp(torch.tensor([0.1, 0.5])))


def test_dppo_freezes_only_a_push_outside_the_region() -> None:
    """Freeze only tokens moving too far in the requested direction."""
    behavior = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    policy = torch.tensor([[-0.2, -2.0, -0.2, -2.0]])
    advantages = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    response_mask = torch.ones_like(policy, dtype=torch.bool)
    ratio = importance_ratio(policy, behavior)
    mask, divergence = dppo_mask(
        new_logprobs=policy,
        behavior_logprobs=behavior,
        advantages=advantages,
        ratio=ratio,
        response_mask=response_mask,
        divergence_threshold=0.1,
    )
    assert mask.tolist() == [[0.0, 1.0, 1.0, 0.0]]
    assert torch.all(divergence > 0.1)


def test_binary_kl_is_zero_for_equal_probabilities_and_masked_off_tokens() -> None:
    """Return zero for equal probabilities and excluded tokens."""
    values = torch.tensor([[-0.5, -1.0]])
    mask = torch.tensor([[True, False]])
    result = binary_divergence(
        behavior_logprobs=values,
        policy_logprobs=values,
        response_mask=mask,
        divergence_fn=binary_kl,
    )
    assert result[0, 0] == 0.0
    assert result[0, 1] == 0.0


def test_binary_divergences_match_their_closed_forms() -> None:
    """TV is ``|p - q|``; KL is the Bernoulli KL of the sampled token."""
    rollout = torch.tensor([0.5, 0.25])
    policy = torch.tensor([0.25, 0.5])
    torch.testing.assert_close(
        binary_total_variation(rollout, policy),
        torch.tensor([0.25, 0.25]),
    )
    expected = (
        rollout * (rollout / policy).log()
        + (1 - rollout) * ((1 - rollout) / (1 - policy)).log()
    )
    torch.testing.assert_close(binary_kl(rollout, policy), expected)


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_binary_kl_of_a_certain_token_is_log_two(dtype: torch.dtype) -> None:
    rollout = torch.tensor([1.0, 0.0], dtype=dtype)
    torch.testing.assert_close(
        binary_kl(rollout, torch.full_like(rollout, 0.5)),
        torch.full_like(rollout, math.log(2)),
        atol=max(1e-7, 4 * torch.finfo(dtype).eps),
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_binary_kl_treats_both_certainties_alike(dtype: torch.dtype) -> None:
    policy = torch.tensor([0.125, 0.25, 0.5, 0.75], dtype=dtype)
    torch.testing.assert_close(
        binary_kl(torch.ones_like(policy), policy),
        binary_kl(torch.zeros_like(policy), 1 - policy),
        atol=max(1e-7, 4 * torch.finfo(dtype).eps),
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_binary_kl_is_a_number_negative_only_by_rounding(dtype: torch.dtype) -> None:
    low = torch.tensor([0.0, 5e-10, 1e-9, 1e-7, 1e-3, 0.5], dtype=torch.float64)
    edges = torch.cat([low, 1 - low]).to(dtype)
    rollout, policy = torch.cartesian_prod(edges, edges).unbind(1)
    assert (binary_kl(rollout, policy) >= -torch.finfo(dtype).eps).all()


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_the_kl_mask_blocks_a_push_on_a_certain_token(dtype: torch.dtype) -> None:
    ratio = torch.tensor([[0.5]], dtype=dtype)
    mask, _ = dppo_mask(
        new_logprobs=ratio.log(),
        behavior_logprobs=torch.zeros_like(ratio),
        advantages=torch.tensor([[-1.0]], dtype=dtype),
        ratio=ratio,
        response_mask=torch.ones_like(ratio, dtype=torch.bool),
        divergence_threshold=0.68,
        divergence_fn=binary_kl,
    )
    assert mask.tolist() == [[0.0]]


def test_binary_divergence_reads_probabilities_from_bounded_logprobs() -> None:
    """The invalid marker reads as certainty; a tiny probability stays nonzero."""
    logprobs = torch.tensor([[INVALID_LOGPROB, -1.0, -50.0]])
    expected = torch.exp(torch.tensor([[0.0, -1.0, -30.0]]))
    for side in (_rollout_probability, _policy_probability):
        probability = binary_divergence(
            behavior_logprobs=logprobs,
            policy_logprobs=logprobs,
            response_mask=torch.ones_like(logprobs, dtype=torch.bool),
            divergence_fn=side,
        )
        torch.testing.assert_close(probability, expected, rtol=1e-6, atol=0.0)


def _rollout_probability(rollout: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
    del policy
    return rollout


def _policy_probability(rollout: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
    del rollout
    return policy


def test_the_mask_blocks_only_strict_pushes_past_the_threshold() -> None:
    """A token with no advantage, no movement, or exactly the threshold trains."""
    advantages = torch.tensor([[0.5, 0.5, 0.5, 0.0, 0.0, -0.5, -0.5, -0.5]])
    ratio = torch.tensor([[1.5, 1.0, 0.5, 1.5, 0.5, 1.5, 1.0, 0.5]])
    behavior = torch.zeros_like(ratio, dtype=torch.float64)
    for threshold, expected in (
        (0.25, [[0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0]]),
        (0.5, [[1.0] * 8]),
    ):
        mask, _ = dppo_mask(
            new_logprobs=behavior,
            behavior_logprobs=behavior,
            advantages=advantages,
            ratio=ratio,
            response_mask=torch.ones_like(ratio, dtype=torch.bool),
            divergence_threshold=threshold,
            divergence_fn=_half_divergence,
        )
        assert mask.dtype == torch.float64
        assert mask.tolist() == expected


def _half_divergence(rollout: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
    del policy
    return torch.full_like(rollout, 0.5)


def test_the_divergence_is_injected_into_the_mask() -> None:
    """The mask thresholds whichever divergence the caller supplies."""
    behavior = torch.tensor([[-1.0]])
    policy = torch.tensor([[-0.2]])
    mask, divergence = dppo_mask(
        new_logprobs=policy,
        behavior_logprobs=behavior,
        advantages=torch.tensor([[1.0]]),
        ratio=importance_ratio(policy, behavior),
        response_mask=torch.tensor([[True]]),
        divergence_threshold=0.1,
        divergence_fn=_no_divergence,
    )
    assert mask.tolist() == [[1.0]]
    assert divergence.tolist() == [[0.0]]


def _no_divergence(rollout: torch.Tensor, policy: torch.Tensor) -> torch.Tensor:
    del policy
    return torch.zeros_like(rollout)


def test_mask_logprobs_invalidates_unsampled_and_nan_positions() -> None:
    """Prompt, tool, and missing values all read as the invalid marker."""
    logprobs = torch.tensor([[-0.5, -1.0, float("nan"), -2.0]])
    response_mask = torch.tensor([[True, False, True, True]])
    masked = mask_logprobs(logprobs, response_mask)
    assert masked.tolist() == [[-0.5, INVALID_LOGPROB, INVALID_LOGPROB, -2.0]]


def test_dppo_token_loss_is_the_masked_advantage_weighted_ratio() -> None:
    """Eq. 11: ``-A * ratio`` per token, zero where the mask blocks it."""
    loss = dppo_token_loss(
        advantages=torch.tensor([[2.0, -3.0, 5.0]]),
        ratio=torch.tensor([[0.5, 2.0, 4.0]]),
        policy_mask=torch.tensor([[1.0, 1.0, 0.0]]),
    )
    assert loss.tolist() == [[-1.0, 6.0, -0.0]]


def test_masked_mean_uses_the_global_denominator() -> None:
    """Divide by the update's token count rather than the local mask count."""
    values = torch.tensor([1.0, 2.0, 3.0])
    mask = torch.tensor([True, False, True])
    assert masked_mean(values, mask, denominator=8.0).item() == 0.5
    assert masked_mean(values, mask, denominator=1.0).item() == 4.0


def test_masked_mean_is_zero_without_a_denominator() -> None:
    """An update with no tokens left to score contributes nothing."""
    values = torch.tensor([1.0, 2.0])
    mask = torch.tensor([True, True])
    assert masked_mean(values, mask, denominator=0.0).item() == 0.0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
