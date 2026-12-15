"""Tests for LPIPSLoss."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, override
from unittest.mock import MagicMock, patch

from torch import Tensor, nn

import pytest
import torch

from priml.loss.lpips_loss import LPIPSLoss, _lpips
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from collections.abc import Callable


def _make_loss_with_mocked_lpips(
    side_effect: Callable[[Tensor, Tensor], Tensor],
    *,
    max_num_random_frames: int,
) -> LPIPSLoss:
    """Create ``LPIPSLoss`` with a patched LPIPS module boundary."""
    mock_criterion = MagicMock()
    mock_criterion.side_effect = side_effect
    mock_lpips = SimpleNamespace(LPIPS=MagicMock(return_value=mock_criterion))
    with patch("priml.loss.lpips_loss.lpips", mock_lpips):
        return LPIPSLoss.Config(max_num_random_frames=max_num_random_frames).make()


@pytest.fixture
def lpips_loss() -> LPIPSLoss:
    """Create LPIPSLoss with mocked lpips criterion."""
    return _make_loss_with_mocked_lpips(
        lambda x, _: torch.rand(x.shape[0], 2, 3, 4).mean(dim=(1, 2, 3)),
        max_num_random_frames=10,
    )


@pytest.mark.parametrize("pretrained", [True, False])
def test_lpips_factory_passes_exact_options(pretrained: bool) -> None:
    mock_criterion = MagicMock()
    mock_factory = MagicMock(return_value=mock_criterion)
    mock_lpips = SimpleNamespace(LPIPS=mock_factory)
    with (
        patch("priml.loss.lpips_loss.lpips", mock_lpips),
        patch("priml.loss.lpips_loss.warnings.filterwarnings") as filter_warnings,
    ):
        result = _lpips("alex", pretrained=pretrained)

    assert result is mock_criterion
    filter_warnings.assert_called_once_with(
        "ignore",
        category=UserWarning,
        module=r"torchvision\.models\._utils",
    )
    mock_factory.assert_called_once_with(
        net="alex",
        pretrained=pretrained,
        pnet_rand=not pretrained,
        verbose=False,
    )


def test_lpips_loss_builds_the_configured_pretrained_network() -> None:
    criterion = MagicMock()
    config = LPIPSLoss.Config()
    config.net = "alex"
    config.max_num_random_frames = 3
    with patch("priml.loss.lpips_loss._lpips", return_value=criterion) as build:
        loss = config.make()

    build.assert_called_once_with("alex", pretrained=True)
    assert loss.lpips_criterion is criterion
    assert loss.max_num_random_frames == 3


def test_lpips_loss_basic(lpips_loss: LPIPSLoss) -> None:
    """Test LPIPSLoss basic functionality."""
    x = torch.randn(2, 3, 4, 5, 6)
    xhat = torch.randn(2, 3, 4, 5, 6)
    dummy_model_output = torch.randn(2, 3, 4, 5, 6)

    result = lpips_loss(dummy_model_output, x=x, xhat=xhat)

    assert "loss" in result
    assert result["loss"].shape == (2,)


def test_lpips_loss_scalar(lpips_loss: LPIPSLoss) -> None:
    """Test LPIPSLoss returns per-sample losses."""
    x = torch.randn(2, 3, 4, 5, 6)
    xhat = torch.randn(2, 3, 4, 5, 6)
    dummy_model_output = torch.randn(2, 3, 4, 5, 6)

    result = lpips_loss(dummy_model_output, x=x, xhat=xhat)

    assert result["loss"].shape == (2,)
    assert (result["loss"] >= 0).all()


def test_lpips_loss_perfect_reconstruction() -> None:
    """Test LPIPSLoss with perfect reconstruction (mocked to return near-zero)."""
    loss = _make_loss_with_mocked_lpips(
        lambda x, _: torch.zeros(x.shape[0], 2, 3, 4).mean(dim=(1, 2, 3)),
        max_num_random_frames=2,
    )

    x = torch.randn(4, 3, 2, 5, 6)
    xhat = x.clone()
    dummy_model_output = x.clone()

    result = loss(dummy_model_output, x=x, xhat=xhat)

    assert result["loss"].shape == (4,)
    assert (result["loss"] < 0.01).all()


def test_lpips_loss_frame_sampling(lpips_loss: LPIPSLoss) -> None:
    """Test LPIPSLoss frame sampling."""
    x = torch.randn(2, 3, 10, 5, 6)
    xhat = torch.randn(2, 3, 10, 5, 6)
    dummy_model_output = torch.randn(2, 3, 10, 5, 6)

    result = lpips_loss(dummy_model_output, x=x, xhat=xhat)

    assert result["loss"].shape == (2,)


def test_lpips_loss_returns_one_loss_per_input_sample() -> None:
    """LOSSOPT-009: output is pointwise [B] over all input samples, not sliced."""
    loss = _make_loss_with_mocked_lpips(
        lambda x, _: torch.rand(x.shape[0], 2, 3, 4).mean(dim=(1, 2, 3)),
        max_num_random_frames=2,
    )

    x = torch.randn(4, 3, 2, 5, 6)
    xhat = torch.randn(4, 3, 2, 5, 6)
    dummy_model_output = torch.randn(4, 3, 2, 5, 6)

    result = loss(dummy_model_output, x=x, xhat=xhat)

    assert result["loss"].shape == (4,)


def test_lpips_loss_fewer_frames(lpips_loss: LPIPSLoss) -> None:
    """Test LPIPSLoss when video has fewer frames than max."""
    x = torch.randn(4, 3, 2, 5, 6)
    xhat = torch.randn(4, 3, 2, 5, 6)
    dummy_model_output = torch.randn(4, 3, 2, 5, 6)

    result = lpips_loss(dummy_model_output, x=x, xhat=xhat)

    assert result["loss"].shape == (4,)


@pytest.mark.parametrize("shape", [(5, 2, 4, 6), (2, 4, 5, 7), (2, 6, 8, 5)])
def test_lpips_loss_makes_its_tensors_where_its_inputs_live(
    shape: tuple[int, int, int, int],
) -> None:
    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, LPIPSLoss)
        return module(inputs[0], x=inputs[0], xhat=inputs[1])["loss"]

    b, t, h, w = shape
    with patch("priml.loss.lpips_loss._lpips", side_effect=_tiny_lpips):
        module = LPIPSLoss.Config(max_num_random_frames=4).make()
    assert_forward_placed(
        module,
        (
            torch.randn(b, 3, t, h, w, requires_grad=True),
            torch.randn(b, 3, t, h, w, requires_grad=True),
        ),
        run,
    )


def test_lpips_loss_refuses_a_batch_that_is_not_video(lpips_loss: LPIPSLoss) -> None:
    image = torch.zeros(2, 3, 4, 5)
    with pytest.raises(ValueError, match="5D"):
        _ = lpips_loss(image, x=image, xhat=image)


class _TinyTrunk(nn.Module):
    """One frozen convolutional stage with two channels."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.requires_grad_(False)

    @override
    def forward(self, x: Tensor) -> tuple[Tensor]:
        return (self.layers(x),)


class _TinyLPIPS(nn.Module):
    """Minimal two-branch perceptual network."""

    def __init__(self) -> None:
        super().__init__()
        self.net = _TinyTrunk()
        self.lins = nn.ModuleList(  # codespell:ignore lins
            [nn.Conv2d(2, 1, 1, bias=False)],
        )

    @override
    def forward(self, x: Tensor, xhat: Tensor) -> Tensor:
        a, b = self.net(x)[0], self.net(xhat)[0]
        a = a / (a.square().sum(dim=1, keepdim=True).sqrt() + 1e-10)
        b = b / (b.square().sum(dim=1, keepdim=True).sqrt() + 1e-10)
        head = self.lins[0]  # codespell:ignore lins
        return head((a - b).square()).mean(dim=(2, 3), keepdim=True)


def _tiny_lpips(net: str, *, pretrained: bool) -> _TinyLPIPS:
    """Replace heavyweight LPIPS construction."""
    del net, pretrained
    return _TinyLPIPS()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
