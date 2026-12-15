"""Tests for native average pooling."""

from __future__ import annotations

import pytest
import torch

from priml.cost import cost
from priml.model.pool import AvgPool2d
from priml.testing.devices import assert_forward_placed


@pytest.mark.parametrize("ceil_mode", [False, True])
@pytest.mark.parametrize("count_include_pad", [False, True])
@pytest.mark.parametrize("divisor_override", [None, 7])
def test_average_pool_matches_torch_complete_values_and_gradients(
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override: int | None,
) -> None:
    config = AvgPool2d.Config()
    config.kernel_size = (3, 2)
    config.stride = (2, 3)
    config.padding = (1, 1)
    config.ceil_mode = ceil_mode
    config.count_include_pad = count_include_pad
    config.divisor_override = divisor_override
    native = config.make()
    reference = torch.nn.AvgPool2d(
        (3, 2),
        (2, 3),
        (1, 1),
        ceil_mode,
        count_include_pad,
        divisor_override,
    )
    value = torch.arange(2 * 3 * 4 * 5, dtype=torch.float64).reshape(2, 3, 4, 5) / 31
    left, right = value.clone().requires_grad_(), value.clone().requires_grad_()
    actual, expected = native(left, ignored=True), reference(right)
    assert actual.dtype == expected.dtype
    assert torch.equal(actual, expected)
    assert torch.equal(
        torch.autograd.grad(actual.square().sum(), left)[0],
        torch.autograd.grad(expected.square().sum(), right)[0],
    )
    assert config.output_grid((4, 5)) == actual.shape[-2:]
    native.reset_parameters()
    assert native.state_dict() == {}


def test_pool_geometry_drops_a_ceil_window_starting_in_right_padding() -> None:
    config = AvgPool2d.Config()
    config.kernel_size = 2
    config.stride = 3
    config.padding = 1
    config.ceil_mode = True
    assert config.output_grid((3, 4)) == (2, 2)
    assert config.output_grid((4, 5)) == (2, 2)


def test_average_pool_traces_and_follows_its_input_device() -> None:
    config = AvgPool2d.Config()
    config.channels_in = 3
    image = torch.randn(2, 3, 4, 6, requires_grad=True)
    assert_forward_placed(config.copy_tree().finalize().make(), image)
    assert cost(config, image).params == 0


def test_average_pool_default_stride_and_invalid_rank() -> None:
    config = AvgPool2d.Config()
    config.kernel_size = 2
    assert config.output_grid((5, 7)) == (2, 3)
    with pytest.raises(
        ValueError,
        match=r"^Average pooling requires two spatial axes\.$",
    ):
        config.output_grid((5,))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
