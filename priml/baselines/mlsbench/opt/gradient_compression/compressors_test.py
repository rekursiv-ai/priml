"""Tests for the gradient compressors, against values written out by hand."""

from __future__ import annotations

from unittest import mock

from configgle import PartialConfig

import pytest
import torch

from priml.baselines.mlsbench.opt.gradient_compression.compressors import (
    ErrorFeedback,
    identity,
    qsgd,
    scaled_sign,
    top_k,
)


def test_identity_returns_the_gradient_itself() -> None:
    grad = torch.arange(6.0).reshape(2, 3)
    assert identity(grad, name="w") is grad


def test_top_k_keeps_the_largest_magnitudes_and_at_least_one() -> None:
    grad = torch.tensor([[0.5, -3.0, 1.0], [2.0, -0.25, 0.0]])
    assert torch.equal(
        top_k(grad, name="w", ratio=0.34),
        torch.tensor([[0.0, -3.0, 0.0], [2.0, 0.0, 0.0]]),
    )
    assert torch.equal(
        top_k(grad, name="w", ratio=0.01),
        torch.tensor([[0.0, -3.0, 0.0], [0.0, 0.0, 0.0]]),
    )


def test_scaled_sign_counts_zero_as_positive() -> None:
    grad = torch.tensor([[1.0, -2.0], [0.0, 5.0], [-1.0, 1.0]])
    assert torch.equal(
        scaled_sign(grad, name="w"),
        torch.tensor([[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) * 10 / 6,
    )


def test_qsgd_rounds_up_exactly_when_the_draw_is_below_the_remainder() -> None:
    grad = torch.tensor([1.0, 1.0, -1.0, -1.0])
    draws = torch.tensor([0.5, 0.49, 0.51, 0.49])
    with mock.patch.object(torch, "rand_like", return_value=draws):
        out = qsgd(grad, name="w", levels=3, clip_norm=4.0)
    norm = 2.0
    assert torch.equal(out, norm / 3 * torch.tensor([1.0, 2.0, -1.0, -2.0]))


@pytest.mark.parametrize(
    ("draws", "steps"),
    [
        ([0.9, 0.9], [4.0, -6.0]),
        ([0.9, 0.0], [4.0, -7.0]),
        ([0.0, 0.9], [5.0, -6.0]),
        ([0.0, 0.0], [5.0, -7.0]),
    ],
)
def test_qsgd_clips_a_large_gradient_before_rounding_it(
    draws: list[float],
    steps: list[float],
) -> None:
    grad = torch.tensor([3.0, -4.0])
    with mock.patch.object(torch, "rand_like", return_value=torch.tensor(draws)):
        out = qsgd(grad, name="w", levels=8, clip_norm=1.0)
    clipped_norm = (grad * (1.0 / (grad.norm() + 1e-6))).norm()
    assert torch.equal(out, clipped_norm / 8 * torch.tensor(steps))


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
def test_qsgd_returns_one_dtype_whether_or_not_the_gradient_is_zero(
    dtype: torch.dtype,
) -> None:
    zero, one = (
        qsgd(grad, name="w", levels=4, clip_norm=1.0)
        for grad in (torch.zeros(3, dtype=dtype), torch.ones(3, dtype=dtype))
    )
    assert zero.dtype == one.dtype


def test_qsgd_returns_a_zero_gradient_without_drawing() -> None:
    before = torch.get_rng_state()
    out = qsgd(torch.zeros(2, 3), name="w", levels=4, clip_norm=1.0)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(out, torch.zeros(2, 3))


def test_error_feedback_carries_what_the_last_step_dropped() -> None:
    config = ErrorFeedback.Config()
    config.compressor = PartialConfig(top_k, ratio=0.5)
    feedback = config.make()
    first = feedback(torch.tensor([3.0, 1.0]), name="w")
    assert torch.equal(first, torch.tensor([3.0, 0.0]))
    assert torch.equal(feedback.residuals["w"], torch.tensor([0.0, 1.0]))
    second = feedback(torch.tensor([0.5, 1.0]), name="w")
    assert torch.equal(second, torch.tensor([0.0, 2.0]))
    assert torch.equal(feedback.residuals["w"], torch.tensor([0.5, 0.0]))
    assert torch.equal(
        feedback(torch.tensor([1.0, 0.0]), name="b"),
        torch.tensor([1.0, 0.0]),
    )


def test_error_feedback_weights_the_residual_by_beta() -> None:
    config = ErrorFeedback.Config()
    config.compressor = PartialConfig(top_k, ratio=0.5)
    config.beta = 0.5
    feedback = config.make()
    feedback(torch.tensor([3.0, 2.0]), name="w")
    assert torch.equal(
        feedback(torch.tensor([0.0, 0.0]), name="w"),
        torch.tensor([0.0, 1.0]),
    )


def test_error_feedback_names_the_parameter_to_the_compressor_it_wraps() -> None:
    inner = ErrorFeedback.Config()
    inner.compressor = PartialConfig(top_k, ratio=0.5)
    config = ErrorFeedback.Config()
    config.compressor = inner
    feedback = config.make()
    feedback(torch.tensor([3.0, 1.0]), name="w")
    feedback(torch.tensor([5.0, 2.0]), name="b")
    assert isinstance(feedback.compressor, ErrorFeedback)
    assert feedback.compressor.residuals.keys() == {"w", "b"}


def test_error_feedback_state_round_trips() -> None:
    feedback = ErrorFeedback.Config().make()
    feedback.residuals["w"] = torch.tensor([1.0, 2.0])
    restored = ErrorFeedback.Config().make()
    restored.load_state_dict(feedback.state_dict())
    assert torch.equal(restored.residuals["w"], torch.tensor([1.0, 2.0]))
    assert restored.residuals is not feedback.residuals


@pytest.mark.parametrize("shape", [(2, 3), (3,), (2, 3, 4)])
def test_every_compressor_keeps_the_shape(shape: tuple[int, ...]) -> None:
    grad = torch.arange(1.0, 1.0 + torch.Size(shape).numel()).reshape(shape)
    for out in (
        top_k(grad, name="w", ratio=0.5),
        scaled_sign(grad, name="w"),
        qsgd(grad, name="w", levels=4, clip_norm=1.0),
    ):
        assert out.shape == shape


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
