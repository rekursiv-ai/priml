"""Tests for the ``dl-normalization`` layers, against their closed forms."""

from __future__ import annotations

from typing import Final, cast, override

from configgle import Fig
from torch import nn

import pytest
import torch

from priml.baselines.mlsbench.dl.normalization.norms import (
    BatchInstanceNorm,
    GroupNorm,
    SwitchableNorm,
)
from priml.baselines.mlsbench.dl.vision.model import NormFn, ResNet
from priml.cost import cost


SHAPE: Final = (2, 3, 4, 5)
"""Batch, channels, height and width of every test input."""


class Norm(nn.Module):
    """One norm from a builder, so a config can build and trace it."""

    class Config(Fig["Norm"]):
        """The builder and the channels it normalizes."""

        norm: NormFn = nn.BatchNorm2d
        """Builds the norm from a channel count."""

        channels: int = SHAPE[1]
        """Channels the norm normalizes."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.layer = config.norm(config.channels)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.layer(x))


def features() -> torch.Tensor:
    """Return a fixed input of shape ``SHAPE``."""
    return torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    ("channels", "groups"),
    [(3, 3), (32, 32), (33, 11), (64, 32), (100, 25)],
)
def test_group_norm_takes_the_most_groups_up_to_32_that_divide(
    channels: int,
    groups: int,
) -> None:
    assert GroupNorm(channels).num_groups == groups


def test_a_saturated_gate_gives_batch_or_instance_norm() -> None:
    x = features()
    layer = BatchInstanceNorm(SHAPE[1])
    with torch.no_grad():
        layer.rho.fill_(100.0)
        batch = layer(x)
        layer.rho.fill_(-100.0)
        instance = layer(x)
    torch.testing.assert_close(
        batch,
        torch.nn.functional.batch_norm(x, None, None, training=True),
    )
    torch.testing.assert_close(instance, torch.nn.functional.instance_norm(x))


def test_the_gate_blends_batch_and_instance_norm_per_channel() -> None:
    x = features()
    layer = BatchInstanceNorm(SHAPE[1])
    odds = torch.tensor([1.0, 3.0, 9.0])
    with torch.no_grad():
        layer.rho.copy_(odds.log())
        got = layer(x)
    gate = (odds / (1 + odds))[:, None, None]
    batch = torch.nn.functional.batch_norm(x, None, None, training=True)
    instance = torch.nn.functional.instance_norm(x)
    torch.testing.assert_close(got, gate * batch + (1 - gate) * instance)


@pytest.mark.parametrize("norm", [BatchInstanceNorm, SwitchableNorm])
def test_each_channel_is_scaled_by_its_weight_and_shifted_by_its_bias(
    norm: type[BatchInstanceNorm | SwitchableNorm],
) -> None:
    x = features()
    layer = norm(SHAPE[1])
    weight, bias = torch.tensor([2.0, 0.5, -3.0]), torch.tensor([1.0, -2.0, 0.25])
    with torch.no_grad():
        plain = layer(x)
        layer.weight.copy_(weight)
        layer.bias.copy_(bias)
        got = layer(x)
    expected = plain * weight[:, None, None] + bias[:, None, None]
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("statistic", [0, 1, 2])
def test_one_dominant_importance_picks_its_statistics(statistic: int) -> None:
    x = features()
    layer = SwitchableNorm(SHAPE[1])
    with torch.no_grad():
        for weights in (layer.mean_weight, layer.var_weight):
            weights.fill_(-100.0)
            weights[statistic] = 100.0
        got = layer(x)
    expected = [
        torch.nn.functional.instance_norm(x),
        torch.nn.functional.layer_norm(x, SHAPE[1:]),
        torch.nn.functional.batch_norm(x, None, None, training=True),
    ][statistic]
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(
    "norm",
    [nn.BatchNorm2d, GroupNorm, BatchInstanceNorm, SwitchableNorm],
    ids=["batch", "group", "batch_instance", "switchable"],
)
def test_every_norm_traces_and_makes_its_tensors_on_the_inputs_device(
    norm: NormFn,
) -> None:
    config = Norm.Config(norm=norm)
    x = torch.randn(SHAPE, requires_grad=True)
    layer = config.make()
    assert cost(config, x).params == sum(p.numel() for p in layer.parameters())


@pytest.mark.parametrize(
    "norm",
    [nn.BatchNorm2d, GroupNorm, BatchInstanceNorm, SwitchableNorm],
    ids=["batch", "group", "batch_instance", "switchable"],
)
def test_resnet_traces_whichever_norm_fills_its_slot(norm: NormFn) -> None:
    config = ResNet.Config(channels_in=3, channels_out=5, blocks_per_stage=(1, 1, 1))
    config.channels_hidden = (4, 6, 8)
    config.norm = norm
    x = torch.randn(SHAPE)
    model = config.make()
    assert cost(config, x).params == sum(p.numel() for p in model.parameters())


def test_parameters_register_in_the_reference_order() -> None:
    assert [n for n, _ in BatchInstanceNorm(SHAPE[1]).named_parameters()] == [
        "weight",
        "bias",
        "rho",
    ]
    assert [n for n, _ in SwitchableNorm(SHAPE[1]).named_parameters()] == [
        "weight",
        "bias",
        "mean_weight",
        "var_weight",
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
