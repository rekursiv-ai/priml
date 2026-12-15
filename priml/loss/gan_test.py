"""Tests for AdversarialLoss."""

from __future__ import annotations

from torch import Tensor, nn

import torch

from priml.loss.gan import AdversarialLoss
from priml.loss.weighted_loss import WeightedSum
from priml.testing.devices import assert_forward_placed


def test_adversarial_loss_is_pointwise_over_batch() -> None:
    loss = AdversarialLoss.Config(adversarial_weight=1.0, content_weight=2.0).make()
    fake_media = torch.zeros(2, 3, 4)
    result = loss(
        fake_media,
        # AdversarialLoss production BCE consumes one scalar logit per sample.
        fake_logits=torch.zeros(2, 1),
        fake_media=fake_media,
        real_media=torch.ones(2, 3, 4),
    )
    # BCE of a zero logit against one is log 2; L1 against ones is 1.
    torch.testing.assert_close(
        result["loss"],
        torch.full((2,), torch.tensor(2.0).log().item() + 2.0),
    )


def test_adversarial_loss_keeps_each_sample_its_own_two_terms() -> None:
    """BCE of logit ``z`` against one is ``softplus(-z)``; the L1 means are 1 and 3."""
    config = AdversarialLoss.Config()
    config.adversarial_weight = 0.5
    config.content_weight = 2.0
    # AdversarialLoss production BCE consumes one scalar logit per sample.
    fake_logits = torch.tensor([[0.0], [1.0]])
    fake_media = torch.zeros(2, 3, 4)
    real_media = torch.ones(2, 3, 4) * torch.tensor([1.0, 3.0]).view(2, 1, 1)
    result = config.make()(
        fake_media,
        fake_logits=fake_logits,
        fake_media=fake_media,
        real_media=real_media,
    )
    expected = 0.5 * nn.functional.softplus(-fake_logits[:, 0]) + 2.0 * torch.tensor(
        [1.0, 3.0],
    )
    torch.testing.assert_close(result["loss"], expected)


def test_adversarial_loss_makes_its_tensors_where_its_inputs_live() -> None:
    """The loss rides inside a one-term ``WeightedSum``, which is an ``nn.Module``."""

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, WeightedSum)
        fake_logits, fake_media, real_media = inputs
        return module(
            fake_media,
            fake_logits=fake_logits,
            fake_media=fake_media,
            real_media=real_media,
        )["loss"]

    assert_forward_placed(
        WeightedSum.Config(fns=[AdversarialLoss.Config()], weights=[1.0]).make(),
        (
            # AdversarialLoss production BCE consumes one scalar logit per sample.
            torch.randn(2, 1, requires_grad=True),
            torch.randn(2, 3, 4, requires_grad=True),
            torch.randn(2, 3, 4),
        ),
        run,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
