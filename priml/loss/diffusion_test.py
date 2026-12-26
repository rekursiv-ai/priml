"""Tests for diffusion loss module."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import functools

from torch import Tensor, nn

import pytest
import torch

from priml.loss.diffusion import DiffusionLoss
from priml.math.diffusion.schedule import (
    log_sigma_from_log_snr_per_variance_preserving,
    log_snr_from_log_time_per_logtan,
)
from priml.math.diffusion.target import TargetResult, target_eps, target_v, target_x
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from priml.math.custom_types import Tensorable


def test_diffusion_loss_forward_basic() -> None:
    """Test basic forward pass."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    # Simple denoiser that returns zeros.
    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return torch.zeros_like(x)

    # Input: [B, C, F, H, W].
    x0 = torch.randn(2, 3, 4, 5, 6)

    result = loss_fn(denoiser=denoiser, x0=x0)

    # Check output structure.
    assert "loss" in result
    assert "x_denoised" in result
    assert "eps_denoised" in result

    # Check shapes.
    assert result["loss"].shape == (2,)
    assert result["x_denoised"].shape == x0.shape
    assert result["eps_denoised"].shape == x0.shape


def test_diffusion_loss_forward_2d() -> None:
    """Test forward pass with 2D images."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x * 0.5

    # Input: [B, C, H, W].
    x0 = torch.randn(4, 3, 5, 6)

    result = loss_fn(denoiser=denoiser, x0=x0)

    assert result["loss"].shape == (4,)
    assert result["x_denoised"].shape == x0.shape


def test_diffusion_loss_forward_1d() -> None:
    """Test forward pass with 1D signals."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x

    # Input: [B, C, L].
    x0 = torch.randn(8, 16, 128)

    result = loss_fn(denoiser=denoiser, x0=x0)

    assert result["loss"].shape == (8,)
    assert result["x_denoised"].shape == x0.shape


def test_diffusion_loss_custom_logsnr() -> None:
    """The injected schedule maps the drawn log-time to the reported log-SNR."""
    logsnr = functools.partial(log_snr_from_log_time_per_logtan, shift=0)
    cfg = DiffusionLoss.Config()
    cfg.logsnr_fn = logsnr
    x0 = torch.randn(2, 3, 4, 5, 6)
    torch.manual_seed(0)
    result = cfg.make()(denoiser=_zero_denoiser, x0=x0)
    torch.manual_seed(0)
    # DiffusionLoss.forward draws one time per sample, broadcast over x0's axes.
    log_t = torch.rand(2, 1, 1, 1, 1).log()
    assert torch.equal(result["log_snr"], logsnr(log_t))
    assert not torch.equal(result["log_snr"], DiffusionLoss.Config().logsnr_fn(log_t))


def test_diffusion_loss_custom_target() -> None:
    """An x-target with a zero model scores every sample by its mean square."""
    cfg = DiffusionLoss.Config()
    cfg.target_fn = target_x
    x0 = torch.randn(2, 3, 4, 5, 6)
    result = cfg.make()(denoiser=_zero_denoiser, x0=x0)
    assert torch.equal(result["x_denoised"], torch.zeros_like(x0))
    torch.testing.assert_close(result["loss"], x0.square().mean(dim=(1, 2, 3, 4)))


def test_diffusion_loss_custom_corruption() -> None:
    """The injected corruption maps the reported log-SNR to the reported log-sigma."""
    cfg = DiffusionLoss.Config()
    cfg.corruption_fn = log_sigma_from_log_snr_per_variance_preserving
    result = cfg.make()(denoiser=_zero_denoiser, x0=torch.randn(2, 3, 4, 5, 6))
    log_snr = result["log_snr"]
    expected = log_sigma_from_log_snr_per_variance_preserving(log_snr)
    assert torch.equal(result["log_sigma"], expected)
    assert not torch.equal(
        result["log_sigma"],
        DiffusionLoss.Config().corruption_fn(log_snr),
    )


def test_diffusion_loss_variance_preserving() -> None:
    """Test variance preserving diffusion."""
    cfg = DiffusionLoss.Config()
    cfg.corruption_fn = log_sigma_from_log_snr_per_variance_preserving
    cfg.target_fn = target_v

    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return torch.randn_like(x) * 0.1

    x0 = torch.randn(4, 3, 5, 6)
    result = loss_fn(denoiser=denoiser, x0=x0)

    assert result["loss"].shape == (4,)
    assert torch.all(result["loss"] >= 0)


def test_diffusion_loss_eps_prediction() -> None:
    """Test epsilon prediction target."""
    cfg = DiffusionLoss.Config()
    cfg.target_fn = target_eps

    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return torch.randn_like(x)

    x0 = torch.randn(2, 3, 4, 5, 6)
    result = loss_fn(denoiser=denoiser, x0=x0)

    assert result["loss"].shape == (2,)


def test_diffusion_loss_deterministic() -> None:
    """Test that same seed produces same results."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x * 0.5

    x0 = torch.randn(2, 3, 4, 5, 6)

    # Run twice with same seed.
    torch.manual_seed(42)
    result1 = loss_fn(denoiser=denoiser, x0=x0)

    torch.manual_seed(42)
    result2 = loss_fn(denoiser=denoiser, x0=x0)

    torch.testing.assert_close(result1["loss"], result2["loss"])


def test_diffusion_loss_batch_independence() -> None:
    """Test that batch samples are independent."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x * 0.9

    x0 = torch.randn(4, 3, 2, 5, 6)

    result = loss_fn(denoiser=denoiser, x0=x0)

    # Each sample should have different loss.
    assert not torch.allclose(result["loss"][0], result["loss"][1])


def test_diffusion_loss_perfect_denoiser() -> None:
    """Test that perfect denoiser has finite and non-negative loss."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def perfect_denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        # This would require knowing the noise, so we can't make it perfect
        # But we can test the structure.
        del sigma
        return x

    x0 = torch.randn(2, 3, 4, 5, 6)
    result = loss_fn(denoiser=perfect_denoiser, x0=x0)

    # Loss should be finite and non-negative.
    assert torch.all(torch.isfinite(result["loss"]))
    assert torch.all(result["loss"] >= 0)


def test_diffusion_loss_gradient_flow() -> None:
    """Test that gradients flow through the loss."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    # Simple learnable denoiser.
    class LearnableDenoiser(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        @override
        def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
            del sigma
            return x * self.weight

    denoiser = LearnableDenoiser()
    x0 = torch.randn(2, 3, 4, 5, 6)

    result = loss_fn(denoiser=denoiser.forward, x0=x0)
    loss = result["loss"].mean()

    # Backward should work.
    loss.backward()
    assert denoiser.weight.grad is not None
    assert torch.any(denoiser.weight.grad != 0)


def test_diffusion_loss_different_dtypes() -> None:
    """Test with different data types."""
    cfg = DiffusionLoss.Config()
    loss_fn = cfg.make()

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x

    # Test with float32.
    x0_f32 = torch.randn(2, 3, 4, 5, 6, dtype=torch.float32)
    result_f32 = loss_fn(denoiser=denoiser, x0=x0_f32)
    assert result_f32["loss"].dtype == torch.float32

    # Test with float64.
    x0_f64 = torch.randn(2, 3, 4, 5, 6, dtype=torch.float64)
    result_f64 = loss_fn(denoiser=denoiser, x0=x0_f64)
    assert result_f64["loss"].dtype == torch.float64


def test_diffusion_loss_min_snr_gamma() -> None:
    """Test Min-SNR-γ weighting downweights high-SNR timesteps."""
    torch.manual_seed(42)

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x * 0.5

    x0 = torch.randn(64, 3, 5, 6)

    # Without Min-SNR.
    loss_fn_plain = DiffusionLoss.Config(snr_gamma=0.0).make()
    result_plain = loss_fn_plain(denoiser=denoiser, x0=x0)

    # With Min-SNR gamma=5.
    torch.manual_seed(42)
    loss_fn_snr = DiffusionLoss.Config(snr_gamma=5.0).make()
    result_snr = loss_fn_snr(denoiser=denoiser, x0=x0)

    # Min-SNR should reduce loss at high-SNR timesteps.
    # Overall mean loss with Min-SNR should be <= plain (weights ≤ 1).
    assert result_snr["loss"].mean() <= result_plain["loss"].mean()
    # Shapes should match.
    assert result_snr["loss"].shape == result_plain["loss"].shape
    # Weights are in [0, 1] so SNR loss should be non-negative.
    assert torch.all(result_snr["loss"] >= 0)


@pytest.mark.parametrize("gamma", [0.5, 5.0])
def test_min_snr_gamma_scales_each_sample_by_its_clipped_snr(gamma: float) -> None:
    x0 = torch.randn(16, 3, 4, dtype=torch.float64)
    torch.manual_seed(1)
    plain = DiffusionLoss.Config().make()(denoiser=_zero_denoiser, x0=x0)
    torch.manual_seed(1)
    weighted = DiffusionLoss.Config(snr_gamma=gamma).make()(
        denoiser=_zero_denoiser,
        x0=x0,
    )
    snr = plain["log_snr"].exp().reshape(16)
    assert snr.min() < gamma < snr.max()
    torch.testing.assert_close(
        weighted["loss"],
        plain["loss"] * snr.clamp(max=gamma) / snr,
    )


def test_diffusion_loss_hands_the_denoiser_the_corrupted_input_and_its_sigma() -> None:
    """``x_noisy = alpha x + sigma eps``; a perfect velocity has zero loss."""
    x0 = torch.randn(2, 3, 4, dtype=torch.float64)

    def perfect(x_noisy: Tensor, sigma: Tensor) -> Tensor:
        eps = (x_noisy - (1 - sigma) * x0) / sigma
        return eps - x0

    result = DiffusionLoss.Config().make()(denoiser=perfect, x0=x0)
    torch.testing.assert_close(result["loss"], torch.zeros_like(result["loss"]))
    torch.testing.assert_close(result["x_denoised"], x0)


def test_diffusion_loss_min_snr_gamma_gradient_flow() -> None:
    """Gradients flow through Min-SNR weighted loss."""

    class Denoiser(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(()))

        @override
        def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
            del sigma
            return x * self.w

    model = Denoiser()
    loss_fn = DiffusionLoss.Config(snr_gamma=5.0).make()
    result = loss_fn(denoiser=model.forward, x0=torch.randn(4, 3, 5, 6))
    result["loss"].mean().backward()
    assert model.w.grad is not None


def test_diffusion_loss_time_transform_moves_log_t_before_the_schedule() -> None:
    """A transform sending every ``log_t`` to ``0`` pins ``log_snr`` at its ``t = 1``."""
    config = DiffusionLoss.Config(time_transform=_to_zero_log_time)
    result = config.make()(denoiser=_zero_denoiser, x0=torch.randn(2, 3, 4))
    # log_t broadcasts over x0's (3, 4) feature dims, so the trailing dims are 1.
    expected = config.logsnr_fn(torch.zeros(2, 1, 1))
    assert torch.equal(result["log_snr"], expected)


@pytest.mark.parametrize("missing", ["target", "predict"])
def test_diffusion_loss_rejects_a_target_fn_without_target_or_prediction(
    missing: str,
) -> None:
    def target_partial(
        model: Tensor,
        x_noisy: Tensor,
        log_snr: Tensor,
        log_sigma: Tensor,
        *,
        x_original: Tensor | None = None,
        eps_original: Tensor | None = None,
    ) -> TargetResult:
        del x_noisy, log_snr, log_sigma, x_original, eps_original
        return TargetResult(
            None if missing == "target" else model,
            None if missing == "predict" else model,
            model,
            model,
        )

    loss_fn = DiffusionLoss.Config(target_fn=target_partial).make()
    with pytest.raises(ValueError, match=rf"^target_fn returned {missing}=None\.$"):
        loss_fn(denoiser=_zero_denoiser, x0=torch.randn(2, 3, 4))


def _to_zero_log_time(log_t: Tensorable) -> Tensor:
    return torch.zeros_like(torch.as_tensor(log_t))


def _zero_denoiser(x: Tensor, sigma: Tensor) -> Tensor:
    del sigma
    return torch.zeros_like(x)


def test_diffusion_loss_makes_its_tensors_where_its_inputs_live() -> None:
    scale = torch.ones((), requires_grad=True)

    def denoiser(x: Tensor, sigma: Tensor) -> Tensor:
        del sigma
        return x * scale

    def run(module: nn.Module, x0: Tensor) -> Tensor:
        assert isinstance(module, DiffusionLoss)
        return module(denoiser=denoiser, x0=x0)["loss"]

    assert_forward_placed(DiffusionLoss.Config().make(), torch.randn(2, 3, 4, 5), run)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
