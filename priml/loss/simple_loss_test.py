"""Tests for SimpleLoss."""

from __future__ import annotations

from typing import Literal

from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.loss.custom_types import SimpleLossFn
from priml.loss.simple_loss import SimpleLoss, bce_with_logits, cross_entropy, l1, mse
from priml.loss.weighted_loss import WeightedSum
from priml.testing.devices import assert_forward_placed


class _StubLossFn:
    """Borrows the protocol's stub body, which computes nothing."""

    __call__ = SimpleLossFn.__call__


def test_simple_loss_fn_stub_computes_nothing() -> None:
    loss_fn: SimpleLossFn = _StubLossFn()
    assert loss_fn(torch.zeros(2), torch.zeros(2)) is None
    assert loss_fn(torch.zeros(2), torch.zeros(2), reduction="sum") is None


def test_simple_loss_basic():
    """Test SimpleLoss with default binary_cross_entropy_with_logits."""
    cfg = SimpleLoss.Config()
    loss = cfg.make()

    prediction = torch.randn(2, 3)
    batch = {"label": torch.randn(2, 3)}

    result = loss(prediction, **batch)

    assert "loss" in result
    assert result["loss"].shape == (2, 3)  # reduction="none"


def test_simple_loss_with_kwargs():
    """Test SimpleLoss with additional kwargs."""
    cfg = SimpleLoss.Config(
        kwargs={
            "reduction": "none",
            "pos_weight": torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0]),
        },
    )
    loss = cfg.make()

    prediction = torch.randn(4, 5)
    batch = {"label": torch.randn(4, 5)}

    result = loss(prediction, **batch)

    assert "loss" in result
    assert result["loss"].shape == (4, 5)


def test_simple_loss_custom_target_key():
    """Test SimpleLoss with custom target key."""
    cfg = SimpleLoss.Config(target_key="target")
    loss = cfg.make()

    prediction = torch.randn(3, 10)
    batch = {"target": torch.randn(3, 10)}

    result = loss(prediction, **batch)

    assert "loss" in result
    assert result["loss"].shape == (3, 10)


def test_simple_loss_missing_target():
    """Test SimpleLoss raises KeyError when target missing."""
    cfg = SimpleLoss.Config(target_key="label")
    loss = cfg.make()

    prediction = torch.randn(2, 3)
    batch = {"other": torch.tensor([0, 1])}

    with pytest.raises(KeyError) as exc_info:
        loss(prediction, **batch)
    assert "label" in str(exc_info.value)
    assert "Available keys" in str(exc_info.value)


def test_simple_loss_mse():
    """Test SimpleLoss with MSE loss function."""
    cfg = SimpleLoss.Config(loss_fn=functional.mse_loss, target_key="target")
    loss = cfg.make()

    prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    batch = {"target": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}

    result = loss(prediction, **batch)

    assert "loss" in result
    # Perfect match should have zero loss.
    assert torch.equal(result["loss"], torch.zeros(2, 2))


def test_simple_loss_reduction_mean():
    """Test SimpleLoss with reduction='mean' via kwargs."""
    cfg = SimpleLoss.Config(kwargs={"reduction": "mean"})
    loss = cfg.make()

    prediction = torch.randn(4, 5)
    batch = {"label": torch.randn(4, 5)}

    result = loss(prediction, **batch)

    assert "loss" in result
    assert result["loss"].ndim == 0  # Scalar.


def test_simple_loss_bce_with_logits_makes_its_tensors_where_its_inputs_live() -> None:
    """The loss rides inside a one-term ``WeightedSum``, which is an ``nn.Module``."""
    assert_forward_placed(
        WeightedSum.Config(fns=[SimpleLoss.Config()], weights=[1.0]).make(),
        (torch.randn(4, 3, requires_grad=True), torch.rand(4, 3)),
        lambda module, inputs: _loss(module, inputs[0], label=inputs[1]),
    )


def test_simple_loss_cross_entropy_makes_its_tensors_where_its_inputs_live() -> None:
    config = SimpleLoss.Config(loss_fn=cross_entropy, kwargs={"reduction": "mean"})
    assert_forward_placed(
        WeightedSum.Config(fns=[config], weights=[1.0]).make(),
        (torch.randn(4, 5, requires_grad=True), torch.randint(0, 5, (4,))),
        lambda module, inputs: _loss(module, inputs[0], label=inputs[1]),
    )


def test_the_stock_losses_are_torch_functionals() -> None:
    x = torch.tensor([0.5, -1.5])
    y = torch.tensor([1.0, 0.0])
    torch.testing.assert_close(
        bce_with_logits(x, y),
        functional.binary_cross_entropy_with_logits(x, y),
    )
    torch.testing.assert_close(mse(x, y), functional.mse_loss(x, y))
    torch.testing.assert_close(l1(x, y), functional.l1_loss(x, y))
    logits = torch.tensor([[0.5, -1.5, 2.0]])
    label = torch.tensor([2])
    torch.testing.assert_close(
        cross_entropy(logits, label),
        functional.cross_entropy(logits, label),
    )


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_the_stock_losses_pass_every_option_to_torch(
    reduction: Literal["none", "mean", "sum"],
) -> None:
    x = torch.tensor([[0.5, -1.5, 2.0], [1.0, 0.0, 0.0]])
    y = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    weight, pos_weight = torch.tensor([0.5, 3.0, 1.0]), torch.tensor([2.0, 4.0, 1.0])
    assert torch.equal(
        bce_with_logits(
            x,
            y,
            reduction=reduction,
            weight=weight,
            pos_weight=pos_weight,
        ),
        functional.binary_cross_entropy_with_logits(
            x,
            y,
            reduction=reduction,
            weight=weight,
            pos_weight=pos_weight,
        ),
    )
    assert torch.equal(
        mse(x, y, reduction=reduction),
        functional.mse_loss(x, y, reduction=reduction),
    )
    assert torch.equal(
        l1(x, y, reduction=reduction),
        functional.l1_loss(x, y, reduction=reduction),
    )


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_the_stock_cross_entropy_passes_every_option_to_torch(
    reduction: Literal["none", "mean", "sum"],
) -> None:
    logits = torch.tensor([[0.5, -1.5, 2.0], [1.0, 0.0, 0.0], [0.0, 3.0, 1.0]])
    label = torch.tensor([2, 7, 0])
    weight = torch.tensor([0.5, 1.0, 3.0])
    actual = cross_entropy(
        logits,
        label,
        reduction=reduction,
        weight=weight,
        ignore_index=7,
        label_smoothing=0.25,
    )
    expected = functional.cross_entropy(
        logits,
        label,
        reduction=reduction,
        weight=weight,
        ignore_index=7,
        label_smoothing=0.25,
    )
    assert torch.equal(actual, expected)


def _loss(module: nn.Module, prediction: Tensor, **batch: Tensor) -> Tensor:
    """Run the weighted-sum wrapper and return its ``loss`` tensor."""
    assert isinstance(module, WeightedSum)
    return module(prediction, **batch)["loss"]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
