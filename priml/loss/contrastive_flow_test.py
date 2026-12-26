"""Tests for contrastive flow matching."""

from __future__ import annotations

import torch

from priml.loss.contrastive_flow import contrastive_flow_loss


def test_loss_rolls_targets_and_applies_broadcast_weight() -> None:
    prediction = torch.tensor([[2.0, 3.0], [5.0, 7.0]])
    target = torch.tensor([[1.0, 2.0], [4.0, 6.0]])
    weight = torch.tensor([[2.0], [3.0]])
    expected = -(((prediction - torch.roll(target, 1, 0)) ** 2) * weight).mean()
    assert contrastive_flow_loss(prediction, target, weight=weight) == expected


def test_loss_without_weight_scores_each_sample_against_the_one_before() -> None:
    prediction = torch.tensor([[2.0, 3.0], [5.0, 7.0], [1.0, 1.0]])
    target = torch.tensor([[1.0, 2.0], [4.0, 6.0], [0.0, 3.0]])
    errors = [2 - 0, 3 - 3, 5 - 1, 7 - 2, 1 - 4, 1 - 6]
    expected = torch.tensor(-sum(error**2 for error in errors) / len(errors))
    assert contrastive_flow_loss(prediction, target) == expected


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
