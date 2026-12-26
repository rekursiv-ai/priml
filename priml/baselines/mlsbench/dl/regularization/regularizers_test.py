"""Tests for the ``dl-regularization`` regularizers, against their closed forms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import functools
import math

from torch import nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.mlsbench.dl.regularization.regularizers import (
    confidence_penalty,
    orthogonal,
    spatial_coactivation,
    zero,
)
from priml.baselines.mlsbench.dl.vision.train_step import LossContext
from priml.optimizers.parameter_filter import everything, matching, with_ndim


if TYPE_CHECKING:
    from priml.baselines.mlsbench.dl.regularization.train_step import Regularizer


CONTEXT: Final = LossContext(num_classes=4, epoch=0, total_epochs=2)
"""What the context-free regularizers are told."""


def inputs() -> dict[str, torch.Tensor]:
    """Return the batch every regularizer receives: media, logits, labels."""
    return {
        "media": torch.zeros(2, 3, 4, 5),
        "logits": torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]),
        "label": torch.tensor([0, 3]),
    }


def test_zero_adds_nothing() -> None:
    assert torch.equal(
        zero(nn.Linear(2, 3), **inputs(), context=CONTEXT),
        torch.tensor(0.0),
    )


def test_confidence_penalty_is_minus_beta_times_the_mean_entropy() -> None:
    batch = inputs()
    value = confidence_penalty(
        nn.Linear(2, 3),
        **batch,
        context=CONTEXT,
        beta=0.5,
        eps=0.0,
    )
    p = functional.softmax(batch["logits"], dim=-1)
    entropy = -(p * p.log()).sum(-1).mean()
    assert value == pytest.approx(-0.5 * entropy.item())
    uniform = confidence_penalty(
        nn.Linear(2, 3),
        **(batch | {"logits": torch.zeros(2, 4)}),
        context=CONTEXT,
        beta=1.0,
        eps=0.0,
    )
    assert uniform == pytest.approx(-math.log(4))


def test_confidence_penalty_adds_eps_to_each_probability_inside_the_log() -> None:
    value = confidence_penalty(
        nn.Linear(2, 3),
        **(inputs() | {"logits": torch.zeros(2, 4)}),
        context=CONTEXT,
        beta=0.5,
        eps=0.25,
    )
    assert value.item() == pytest.approx(0.5 * math.log(1 / 4 + 0.25))


def test_orthogonal_is_zero_on_orthonormal_rows_and_skips_unselected() -> None:
    model = nn.Sequential(nn.Conv2d(2, 2, 1, bias=False), nn.Linear(3, 2))
    with torch.no_grad():
        # A 1x1 convolution's weight; identity rows are orthonormal.
        model[0].weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
        model[1].weight.fill_(1.0)
    value = orthogonal(
        model,
        **inputs(),
        context=CONTEXT,
        strength=1.0,
        select=with_ndim(everything, 4),
    )
    assert value.item() == 0
    linear = orthogonal(
        model,
        **inputs(),
        context=CONTEXT,
        strength=0.5,
        select=matching("1.weight"),
    )
    assert linear.item() == pytest.approx(0.5 * (2 * 2**2 + 2 * 3**2))


def test_spatial_coactivation_is_off_until_the_delay_then_ramps() -> None:
    model = nn.Sequential(nn.Conv2d(2, 3, 3), nn.Conv2d(3, 2, 1))
    with torch.no_grad():
        model[0].weight.fill_(2.0)

    def at(epoch: int) -> torch.Tensor:
        return spatial_coactivation(
            model,
            **inputs(),
            context=LossContext(num_classes=4, epoch=epoch, total_epochs=6),
            block_size=3,
            strength=1.0,
            delay=0.2,
        )

    assert at(0).item() == 0
    energy = 4 * (4 * 4 + 4 * 6 + 9) / 81
    assert at(5).item() == pytest.approx(energy)
    assert at(3).item() == pytest.approx((0.6 - 0.2) / 0.8 * energy)


@pytest.mark.parametrize("block_size", [2, 3])
def test_spatial_coactivation_is_the_mean_over_kernels_large_enough_both_ways(
    block_size: int,
) -> None:
    large = nn.Conv2d(2, 4, 3), nn.Conv2d(4, 2, (3, 5))
    model = nn.Sequential(large[0], nn.Conv2d(4, 4, (3, 1)), large[1])
    value = spatial_coactivation(
        model,
        **inputs(),
        context=LossContext(num_classes=4, epoch=1, total_epochs=2),
        block_size=block_size,
        strength=0.5,
        delay=0.0,
    )
    terms = [
        functional.pad(conv.weight.square().mean(dim=1), (1, 1, 1, 1))
        .unfold(1, block_size, 1)
        .unfold(2, block_size, 1)
        .mean()
        for conv in large
    ]
    assert value.item() == pytest.approx(0.5 * torch.stack(terms).mean().item())


def test_spatial_coactivation_of_a_net_without_large_kernels_is_zero() -> None:
    value = spatial_coactivation(
        nn.Conv2d(2, 3, 1),
        **inputs(),
        context=LossContext(num_classes=4, epoch=1, total_epochs=1),
        block_size=3,
        strength=1.0,
        delay=0.0,
    )
    assert value.item() == 0


@pytest.mark.parametrize("epoch", [0, 1])
@pytest.mark.parametrize(
    "regularizer",
    [
        zero,
        functools.partial(orthogonal, strength=1.0, select=matching("absent")),
        functools.partial(spatial_coactivation, block_size=3, strength=1.0, delay=0.5),
    ],
    ids=["zero", "orthogonal", "spatial_coactivation"],
)
def test_a_term_that_reads_no_parameter_is_on_the_logits_device(
    regularizer: Regularizer,
    epoch: int,
) -> None:
    term = regularizer(
        nn.Conv2d(2, 3, 1),
        **(inputs() | {"logits": torch.zeros(2, 4, device="meta")}),
        context=LossContext(num_classes=4, epoch=epoch, total_epochs=2),
    )
    assert term.device.type == "meta"


def test_orthogonal_makes_its_tensors_on_the_networks_device() -> None:
    penalty = orthogonal(
        nn.Linear(3, 2, device="meta"),
        **(inputs() | {"logits": torch.zeros(2, 4, device="meta")}),
        context=CONTEXT,
        strength=1.0,
        select=matching("weight"),
    )
    assert (penalty.device.type, penalty.shape) == ("meta", ())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
