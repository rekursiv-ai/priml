"""Compare both projection layouts with their complete native operations."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from torch import Tensor
from torch.nn import functional

import pytest
import torch

from priml.cost import cost
from priml.model.conv import Conv2d
from priml.model.linear import Linear
from priml.model.squeeze_excitation import SqueezeExcitation
from priml.model.swiglu import relu, sigmoid
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from priml.math.custom_types import TensorFn


def _temporal_squeeze(value: Tensor) -> Tensor:
    return value.mean(dim=-1).view(value.shape[0], value.shape[1])


def _spatial_expand(value: Tensor) -> Tensor:
    # SqueezeExcitation.forward broadcasts each channel gate over both spatial axes.
    return value.view(value.shape[0], value.shape[1], 1, 1)


@pytest.mark.parametrize("convolutional", [False, True])
@pytest.mark.parametrize("gate", [sigmoid, relu])
def test_squeeze_excitation_preserves_both_layouts_and_initialization(
    convolutional: bool,
    gate: TensorFn,
) -> None:
    config = SqueezeExcitation.Config()
    config.channels_in = 3
    config.channels_hidden = 2
    config.gate = gate
    reference_gate = torch.sigmoid if gate is sigmoid else functional.relu
    if convolutional:
        config.fc1 = Conv2d.Config(kernel_size=1, padding=0, bias=True)
        config.fc2 = Conv2d.Config(kernel_size=1, padding=0, bias=True)
        config.act = partial(functional.silu, inplace=True)
        shape = (2, 3, 4, 5)
    else:
        config.fc1 = Linear.Config(bias=True, init_bias=None)
        config.fc2 = Linear.Config(bias=True, init_bias=None)
        config.squeeze = _temporal_squeeze
        config.expand = _spatial_expand
        # motor_imagery.AttentionEEGNet.conv_s collapses H before this squeeze.
        shape = (2, 3, 1, 5)
    finalized = config.copy_tree().finalize()
    rendered = config.pformat(hide_default_values=False, mask_memory_addresses=True)
    for name in ("channels_hidden", "fc1", "fc2", "squeeze", "expand", "act", "gate"):
        assert f"{name}=" in rendered
    assert isinstance(finalized.fc1, (Linear.Config, Conv2d.Config))
    assert isinstance(finalized.fc2, (Linear.Config, Conv2d.Config))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        native = config.make()
        after = torch.get_rng_state()
        torch.manual_seed(11)
        fc1, fc2 = finalized.fc1.make(), finalized.fc2.make()
        assert torch.equal(torch.get_rng_state(), after)
        for name, value in native.state_dict().items():
            projection, key = name.split(".")
            assert torch.equal(
                value,
                (fc1 if projection == "fc1" else fc2).state_dict()[key],
            )
    assert list(native.state_dict()) == [
        "fc1.weight",
        "fc1.bias",
        "fc2.weight",
        "fc2.bias",
    ]
    source = (
        torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape) / 31
        - 1
    )
    left, right = source.clone().requires_grad_(), source.clone().requires_grad_()
    if convolutional:
        expected = right * reference_gate(
            fc2(functional.silu(fc1(right.mean((2, 3), keepdim=True)), inplace=True)),
        )
    else:
        # SqueezeExcitation.forward broadcasts each channel gate over both spatial axes.
        expected = right * reference_gate(
            fc2(functional.relu(fc1(right.mean(-1).view(2, 3)))),
        ).view(2, 3, 1, 1)
    actual = native(left, ignored=True)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert left.grad is not None
    assert right.grad is not None
    assert torch.equal(left.grad, right.grad)
    for got, want in zip(
        native.parameters(),
        [*fc1.parameters(), *fc2.parameters()],
        strict=True,
    ):
        assert got.grad is not None
        assert want.grad is not None
        assert torch.equal(got.grad, want.grad)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        native.reset_parameters()
        torch.manual_seed(13)
        fc1.reset_parameters()
        fc2.reset_parameters()
    for got, want in zip(
        native.parameters(),
        [*fc1.parameters(), *fc2.parameters()],
        strict=True,
    ):
        assert torch.equal(got, want)
    assert finalized.output_grid((4, 5)) == (4, 5)


@pytest.mark.parametrize("convolutional", [False, True])
def test_squeeze_excitation_is_placed_and_traces(convolutional: bool) -> None:
    config = SqueezeExcitation.Config()
    config.channels_in = 3
    config.channels_hidden = 2
    if convolutional:
        shape = (2, 3, 4, 5)
    else:
        config.fc1 = Linear.Config()
        config.fc2 = Linear.Config()
        config.squeeze = _temporal_squeeze
        config.expand = _spatial_expand
        # motor_imagery.AttentionEEGNet.conv_s collapses H before this squeeze.
        shape = (2, 3, 1, 5)
    module = config.make()
    inputs = torch.randn(shape, requires_grad=True)
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_squeeze_excitation_requires_explicit_positive_bottleneck() -> None:
    config = SqueezeExcitation.Config()
    config.channels_in = 3
    with pytest.raises(ValueError, match=r"^channels_hidden must be positive\.$"):
        config.make()
    # ``SqueezeExcitation.__init__`` puts its lower bound at one hidden channel.
    config.channels_hidden = 1
    bottleneck = config.make().fc1
    assert isinstance(bottleneck, Conv2d)
    assert bottleneck.out_channels == 1


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
