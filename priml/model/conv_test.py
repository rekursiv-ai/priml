"""Tests for conv module."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import math

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.conv import (
    Conv1d,
    Conv2d,
    Conv3d,
    ConvTranspose2d,
    SequenceConv1d,
    conv_output_grid,
)
from priml.model.init import kaiming_uniform
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transpose_constructor_matches_torch_weight_layout_bias_and_rng(
    dtype: torch.dtype,
) -> None:
    # ConvTranspose2d's transposed weight layout gives this grouped fan-in352.
    config = ConvTranspose2d.Config(6, 176, kernel_size=2, groups=2, dtype=dtype)
    config.init_bias = None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        expected = torch.nn.ConvTranspose2d(6, 176, 2, stride=2, groups=2, dtype=dtype)
        after = torch.get_rng_state()
        torch.manual_seed(19)
        actual = config.make()
        assert list(actual.state_dict()) == ["weight", "bias"]
        assert actual.weight.shape == (6, 88, 2, 2)
        assert actual.bias is not None
        assert expected.bias is not None
        assert torch.equal(actual.weight, expected.weight)
        assert torch.equal(actual.bias, expected.bias)
        assert torch.equal(torch.get_rng_state(), after)
        torch.manual_seed(23)
        expected.reset_parameters()
        after = torch.get_rng_state()
        torch.manual_seed(23)
        actual.reset_parameters()
        assert torch.equal(actual.weight, expected.weight)
        assert torch.equal(actual.bias, expected.bias)
        assert torch.equal(torch.get_rng_state(), after)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transpose_complete_outputs_and_gradients_follow_torch_geometry(
    groups: int,
    dtype: torch.dtype,
) -> None:
    config = ConvTranspose2d.Config(4, 6)
    config.kernel_size = (2, 3)
    config.stride = (2, 3)
    config.padding = (1, 2)
    config.dilation = (2, 1)
    config.output_padding = (1, 2)
    config.groups = groups
    config.dtype = dtype
    actual = config.make()
    expected = torch.nn.ConvTranspose2d(
        4,
        6,
        (2, 3),
        (2, 3),
        (1, 2),
        (1, 2),
        groups,
        True,
        (2, 1),
        dtype=dtype,
    )
    expected.load_state_dict(actual.state_dict())
    value = torch.arange(2 * 4 * 3 * 5, dtype=dtype).reshape(2, 4, 3, 5) / 37 - 1
    left, right = value.clone().requires_grad_(), value.clone().requires_grad_()
    got, want = actual(left, ignored=True), expected(right)
    assert got.dtype == want.dtype
    assert torch.equal(got, want)
    assert config.output_grid((3, 5)) == got.shape[-2:]
    got.square().sum().backward()
    want.square().sum().backward()
    assert left.grad is not None
    assert right.grad is not None
    assert torch.equal(left.grad, right.grad)
    for first, second in zip(actual.parameters(), expected.parameters(), strict=True):
        assert first.grad is not None
        assert second.grad is not None
        assert torch.equal(first.grad, second.grad)
    assert torch.equal(
        actual(left.detach(), output_size=list(want.shape)),
        want.detach(),
    )


def test_transpose_injected_initializers_keep_depth_and_weight_then_bias_order() -> (
    None
):
    config = ConvTranspose2d.Config(channels_out=3)
    config.init_weight = torch.nn.init.ones_
    config.init_bias = torch.nn.init.zeros_
    native = config.make()
    assert native.in_channels == native.out_channels == 3
    assert torch.equal(native.weight, torch.ones_like(native.weight))
    assert native.bias is not None
    assert torch.equal(native.bias, torch.zeros_like(native.bias))
    config.channels_in = 2
    config.depth_index = ((3, 4),)
    config.init_weight = kaiming_uniform
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        native = config.make()
        after = torch.get_rng_state()
        torch.manual_seed(17)
        weight = torch.empty_like(native.weight)
        kaiming_uniform(weight, depth_index=config.depth_index)
        assert torch.equal(native.weight, weight)
        assert torch.equal(torch.get_rng_state(), after)

    calls: list[torch.Tensor] = []
    config.init_weight = calls.append
    config.init_bias = calls.append
    native = config.make()
    assert calls[0] is native.weight
    assert calls[1] is native.bias
    assert len(calls) == 2


def test_transpose_bias_free_leaf_infers_output_width_and_traces() -> None:
    config = ConvTranspose2d.Config(channels_in=3, bias=False)
    assert config.finalized().channels_out == 3
    native = config.make()
    assert native.bias is None
    assert list(native.state_dict()) == ["weight"]
    image = torch.randn(2, 3, 4, 5, requires_grad=True)
    assert cost(config, image).params == 3 * 3 * 4


def test_transpose_zero_output_fan_in_preserves_native_empty_draws() -> None:
    config = ConvTranspose2d.Config(3, 0, init_bias=None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        with pytest.warns(UserWarning, match="zero-element"):
            native = config.make()
        after = torch.get_rng_state()
        torch.manual_seed(13)
        with pytest.warns(UserWarning, match="zero-element"):
            reference = torch.nn.ConvTranspose2d(3, 0, 2, stride=2)
        assert torch.equal(torch.get_rng_state(), after)
        assert native.bias is not None
        assert reference.bias is not None
        assert torch.equal(native.bias, reference.bias)


def test_conv1d_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="conv1d",
        config=Conv1d.Config(2, channels_out=3),
    )


def test_conv1d_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="conv1d",
        build_module=lambda: Conv1d.Config(2, channels_out=3).make(),
        build_input=lambda: weyl_randn(3, 2, 4),
        seed=0,
    )


def test_conv2d_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="conv2d",
        config=Conv2d.Config(2, 3),
    )


def test_conv2d_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="conv2d",
        build_module=lambda: Conv2d.Config(2, 3).make(),
        build_input=lambda: weyl_randn(3, 2, 4, 5),
        seed=0,
    )


def test_conv3d_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="conv3d",
        config=Conv3d.Config(2, 3),
    )


def test_conv3d_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="conv3d",
        build_module=lambda: Conv3d.Config(2, 3).make(),
        build_input=lambda: weyl_randn(3, 2, 4, 5, 6),
        seed=0,
    )


@pytest.mark.parametrize(
    ("config", "grid"),
    [
        (Conv1d.Config(2, 3, kernel_size=2, stride=2, padding=0), (5,)),
        (Conv2d.Config(2, 3, kernel_size=2, stride=2, padding=0), (5, 6)),
        (Conv3d.Config(2, 3, kernel_size=2, stride=2, padding=0), (5, 6, 7)),
        (Conv1d.Config(2, 3, kernel_size=2, padding=0, dilation=3), (5,)),
        (Conv2d.Config(2, 3, kernel_size=2, padding=0, dilation=3), (5, 6)),
        (Conv3d.Config(2, 3, kernel_size=2, padding=0, dilation=3), (5, 6, 7)),
    ],
)
def test_declared_output_grid_matches_convolution(
    config: Conv1d.Config | Conv2d.Config | Conv3d.Config,
    grid: tuple[int, ...],
) -> None:
    layer = config.make()
    assert layer(torch.randn(4, 2, *grid)).shape[2:] == config.output_grid(grid)


def test_conv1d():
    m = Conv1d.Config(3, channels_out=16).make()
    x = torch.randn(2, 3, 32)
    assert m(x).shape == (2, 16, 32)


@pytest.mark.parametrize(
    ("kernel_size", "stride", "padding", "dilation"),
    [((2,), 1, 0, 1), (2, (1,), 0, 1), (2, 1, (0,), 1), (2, 1, 0, (1,))],
)
def test_conv_output_grid_rejects_incomplete_axis_tuples(
    kernel_size: int | tuple[int, ...],
    stride: int | tuple[int, ...],
    padding: int | tuple[int, ...],
    dilation: int | tuple[int, ...],
) -> None:
    """Reject per-axis tuple geometry that omits an input axis."""
    with pytest.raises(ValueError, match=r".+"):
        conv_output_grid(
            (7, 11),
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
        )


@pytest.mark.parametrize("output_padding", [(0,), (0, 0, 0)])
def test_conv_output_grid_rejects_output_padding_with_wrong_axis_count(
    output_padding: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="zip"):
        conv_output_grid(
            (5, 7),
            kernel_size=(2, 3),
            stride=(2, 3),
            padding=(0, 1),
            dilation=(1, 2),
            transposed=True,
            output_padding=output_padding,
        )


def test_conv_output_grid_rejects_jointly_truncated_geometry() -> None:
    with pytest.raises(ValueError, match="zip"):
        conv_output_grid(
            (5, 7),
            kernel_size=(2,),
            stride=2,
            padding=0,
            dilation=1,
            transposed=True,
            output_padding=(0,),
        )


def test_transpose_output_grid_defaults_to_zero_output_padding() -> None:
    assert conv_output_grid(
        (3, 5),
        kernel_size=(2, 3),
        stride=(2, 3),
        padding=(0, 1),
        dilation=(1, 2),
        transposed=True,
    ) == (6, 15)


def test_conv_output_grid_applies_tuple_geometry_per_axis() -> None:
    """Apply tuple geometry with floor((size + 2*pad - dil*(kernel-1)-1)/stride)+1."""
    assert conv_output_grid(
        (7, 11),
        kernel_size=(2, 3),
        stride=(2, 1),
        padding=(0, 1),
        dilation=(1, 2),
    ) == (3, 9)


def test_sequence_conv1d_crops_to_input_sequence_length() -> None:
    mixer = SequenceConv1d.Config(
        conv=Conv1d.Config(3, channels_out=3, kernel_size=2, padding=1, bias=True),
    ).make()
    inputs = torch.randn(2, 5, 3)

    output = mixer(inputs)

    expected = torch.nn.functional.silu(
        mixer.conv(inputs.transpose(-1, -2))[..., : inputs.shape[-2]],
    ).transpose(-1, -2)
    assert output.shape == inputs.shape
    assert torch.equal(output, expected)


def test_sequence_conv1d_rejects_a_convolution_shorter_than_the_input() -> None:
    module = SequenceConv1d.Config(
        conv=Conv1d.Config(3, channels_out=4, kernel_size=3, padding="valid"),
    ).make()
    inputs = torch.randn(2, 4, 3)

    with pytest.raises(
        ValueError,
        match=r"^SequenceConv1d convolution output length 2 is shorter than input length 4\.$",
    ):
        module(inputs)


def test_sequence_conv_accepts_an_unbatched_sequence_and_resets_its_child() -> None:
    config = SequenceConv1d.Config(
        conv=Conv1d.Config(3, channels_out=4, kernel_size=1, bias=True),
    )
    module = config.make()
    torch.manual_seed(31)
    module.reset_parameters()
    torch.manual_seed(31)
    expected = config.make()
    assert torch.equal(module.conv.weight, expected.conv.weight)
    assert module.conv.bias is not None
    assert expected.conv.bias is not None
    assert torch.equal(module.conv.bias, expected.conv.bias)
    sequence = torch.randn(7, 3)
    assert module(sequence).shape == (7, 4)


def test_sequence_conv_flattens_and_restores_arbitrary_leading_dimensions() -> None:
    """Each leading index is an independent Conv1d batch row."""
    module = SequenceConv1d.Config(
        conv=Conv1d.Config(5, channels_out=4, kernel_size=3, padding=1, bias=True),
    ).make()
    sequence = torch.randn(2, 3, 7, 5, requires_grad=True)
    flattened = sequence.reshape(6, 7, 5)

    actual = module(sequence)
    expected = module(flattened).reshape(2, 3, 7, 4)
    assert actual.shape == (2, 3, 7, 4)
    assert torch.equal(actual, expected)

    actual.sum().backward()
    actual_gradient = sequence.grad
    assert actual_gradient is not None
    sequence.grad = None
    expected.sum().backward()
    assert sequence.grad is not None
    assert torch.equal(actual_gradient, sequence.grad)


def test_sequence_conv1d_casts_to_child_dtype_and_restores_input_dtype() -> None:
    mixer = SequenceConv1d.Config(
        conv=Conv1d.Config(3, channels_out=3, kernel_size=2, padding=1, bias=True),
    ).make()
    inputs = torch.randn(2, 5, 3, dtype=torch.bfloat16)

    output = mixer(inputs)

    expected = (
        torch.nn.functional.silu(
            mixer.conv(inputs.float().transpose(-1, -2))[..., : inputs.shape[-2]],
        )
        .transpose(-1, -2)
        .to(inputs.dtype)
    )
    assert output.dtype is inputs.dtype
    assert torch.equal(output, expected)


def test_sequence_conv1d_config_adopts_explicit_child_widths() -> None:
    """Adopt explicit child widths into unset wrapper fields."""
    config = SequenceConv1d.Config()
    config.conv.channels_in = 3
    config.conv.channels_out = 4

    config.finalize()

    assert (config.channels_in, config.channels_out) == (3, 4)
    assert (config.conv.channels_in, config.conv.channels_out) == (3, 4)


@pytest.mark.parametrize(("channels_in", "channels_out"), [(3, -1), (-1, 3)])
def test_sequence_conv1d_pushes_one_wrapper_width_to_both_sides(
    channels_in: int,
    channels_out: int,
) -> None:
    config = SequenceConv1d.Config(channels_in, channels_out).finalize()

    assert (config.channels_in, config.channels_out) == (3, 3)
    assert (config.conv.channels_in, config.conv.channels_out) == (3, 3)


def test_sequence_conv1d_rejects_conflicting_wrapper_and_child_widths() -> None:
    """Reject explicit child widths that disagree with the wrapper."""
    config = SequenceConv1d.Config(
        channels_in=3,
        channels_out=4,
        conv=Conv1d.Config(3, channels_out=5, kernel_size=1),
    )

    with pytest.raises(ValueError, match="channels_out"):
        config.make()


def test_sequence_conv1d_traces_and_follows_its_input_device() -> None:
    config = SequenceConv1d.Config()
    config.channels_in = 3
    config.channels_out = 4
    config.conv.kernel_size = 2
    config.conv.padding = 1
    config.conv.bias = True
    sequence = torch.randn(2, 5, 3, requires_grad=True)
    assert cost(config, sequence).params == 4 * 3 * 2 + 4


def test_sequence_conv1d_finalize_keeps_explicit_wrapper_widths() -> None:
    config = SequenceConv1d.Config()
    config.channels_in = 3
    config.channels_out = 4
    config.conv.channels_in = 5
    config.conv.channels_out = 6

    config.finalize()

    assert (config.channels_in, config.channels_out) == (3, 4)
    assert (config.conv.channels_in, config.conv.channels_out) == (5, 6)


@pytest.mark.parametrize(
    ("channels_in", "channels_out"),
    [(1, 4), (-2, 4), (3, 1), (3, -2)],
)
def test_sequence_conv1d_treats_only_minus_one_as_an_unset_child_width(
    channels_in: int,
    channels_out: int,
) -> None:
    config = SequenceConv1d.Config()
    config.conv.channels_in = channels_in
    config.conv.channels_out = channels_out

    config.finalize()

    assert (config.channels_in, config.channels_out) == (channels_in, channels_out)


def test_conv1d_channels_infer():
    assert Conv1d.Config(channels_in=3).finalize().channels_out == 3


def test_conv1d_depthwise_group_sentinel_uses_finalized_width() -> None:
    config = Conv1d.Config(channels_out=4, groups=-1).finalize()
    assert config.channels_in == 4
    assert config.groups == 4


def test_conv1d_depthwise_group_sentinel_requires_matching_widths() -> None:
    with pytest.raises(
        ValueError,
        match=r"^Depthwise groups require matching input and output channels, "
        r"got 3 and 4\.$",
    ):
        Conv1d.Config(channels_in=3, channels_out=4, groups=-1).finalize()


def test_conv2d():
    m = Conv2d.Config(3, 16, kernel_size=3, padding=1).make()
    x = torch.randn(2, 3, 8, 12)
    assert m(x).shape == (2, 16, 8, 12)


def test_conv2d_channels_infer():
    assert Conv2d.Config(channels_out=16).finalize().channels_in == 16


def test_conv3d():
    m = Conv3d.Config(3, 16, kernel_size=3, padding=1).make()
    x = torch.randn(2, 3, 4, 5, 6)
    assert m(x).shape == (2, 16, 4, 5, 6)


def test_conv3d_channels_infer():
    assert Conv3d.Config(channels_in=3).finalize().channels_out == 3


def test_conv_forward_accepts_messages_and_rejects_positional_extras():
    m = Conv2d.Config(3, 16, kernel_size=3, padding=1).make()
    x = torch.randn(2, 3, 8, 12)
    assert m(x, key="val").shape == (2, 16, 8, 12)
    with pytest.raises(TypeError):
        m(x, "extra")


def test_conv_reset():
    for cls in (Conv1d, Conv2d, Conv3d):
        m = cls.Config(3, 16).make()
        m.reset_parameters()


@pytest.mark.parametrize(
    "config_type",
    [Conv1d.Config, Conv2d.Config, Conv3d.Config, ConvTranspose2d.Config],
)
def test_convolution_allocates_parameters_on_configured_device(
    config_type: type[
        Conv1d.Config | Conv2d.Config | Conv3d.Config | ConvTranspose2d.Config
    ],
) -> None:
    module = config_type(2, 3, bias=True, device="meta").make()
    assert module.weight.device.type == "meta"
    assert module.bias is not None
    assert module.bias.device.type == "meta"


@pytest.mark.parametrize(
    ("config_type", "given", "inferred"),
    [
        (Conv1d.Config, "channels_out", "channels_in"),
        (Conv2d.Config, "channels_in", "channels_out"),
        (Conv3d.Config, "channels_out", "channels_in"),
    ],
)
def test_conv_infers_either_width_from_the_other(
    config_type: type[Conv1d.Config | Conv2d.Config | Conv3d.Config],
    given: str,
    inferred: str,
) -> None:
    config = config_type()
    setattr(config, given, 5)
    config.finalize()
    assert getattr(config, inferred) == 5


@pytest.mark.parametrize(
    ("config_type", "ndim"),
    [(Conv1d.Config, 1), (Conv2d.Config, 2), (Conv3d.Config, 3)],
)
def test_conv_reset_draws_the_bias_with_its_own_initializer(
    config_type: type[Conv1d.Config | Conv2d.Config | Conv3d.Config],
    ndim: int,
) -> None:
    config = config_type(2, 3)
    config.bias = True
    config.init_bias = torch.nn.init.ones_
    module = config.make()
    assert module.bias is not None
    assert torch.equal(module.bias, torch.ones(3))
    assert module.weight.ndim == ndim + 2


@pytest.mark.parametrize(
    ("config_type", "reference_type", "ndim"),
    [
        (Conv1d.Config, torch.nn.Conv1d, 1),
        (Conv2d.Config, torch.nn.Conv2d, 2),
        (Conv3d.Config, torch.nn.Conv3d, 3),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_none_bias_initializer_matches_complete_torch_construction(
    config_type: type[Conv1d.Config | Conv2d.Config | Conv3d.Config],
    reference_type: type[torch.nn.Conv1d | torch.nn.Conv2d | torch.nn.Conv3d],
    ndim: int,
    dtype: torch.dtype,
) -> None:
    # A scalar ConvNd kernel repeats its axes; grouped fan-in 352 exposes rounding.
    channels_in = 2 * 352 // (1 << ndim)
    torch.manual_seed(19)
    expected = reference_type(
        channels_in,
        6,
        kernel_size=2,
        groups=2,
        bias=True,
        dtype=dtype,
    )
    expected_rng = torch.get_rng_state()
    config = config_type(
        channels_in,
        6,
        kernel_size=2,
        groups=2,
        bias=True,
        dtype=dtype,
    )
    config.init_bias = None
    torch.manual_seed(19)
    actual = config.make()
    assert torch.equal(actual.weight, expected.weight)
    assert actual.bias is not None
    assert expected.bias is not None
    assert torch.equal(actual.bias, expected.bias)
    assert torch.equal(torch.get_rng_state(), expected_rng)


@pytest.mark.parametrize(
    ("config_type", "channels_in", "channels_out"),
    [
        (Conv1d.Config, 0, 3),
        (Conv2d.Config, 0, 3),
        (Conv3d.Config, 0, 3),
        (ConvTranspose2d.Config, 3, 0),
    ],
)
def test_zero_fan_in_initializes_and_resets_bias_to_zero(
    config_type: type[
        Conv1d.Config | Conv2d.Config | Conv3d.Config | ConvTranspose2d.Config
    ],
    channels_in: int,
    channels_out: int,
) -> None:
    # ConvTranspose2d reverses the channel axes of the weight tensor.
    with pytest.warns(UserWarning, match="zero-element"):
        module = config_type(
            channels_in,
            channels_out,
            kernel_size=3,
            bias=True,
            init_bias=None,
        ).make()
    assert module.bias is not None
    assert torch.equal(module.bias, torch.zeros_like(module.bias))
    with torch.no_grad():
        module.bias.fill_(0.375)
    with pytest.warns(UserWarning, match="zero-element"):
        module.reset_parameters()
    assert torch.equal(module.bias, torch.zeros_like(module.bias))


@pytest.mark.parametrize(("config_type", "ndim"), [(Conv1d.Config, 1)])
def test_conv_reset_uses_torch_bias_draw_when_initializer_is_none(
    config_type: type[Conv1d.Config],
    ndim: int,
) -> None:
    """A missing custom bias initializer retains torch's fan-in uniform reset."""
    config = config_type(2, 3)
    config.bias = True
    config.init_bias = None
    module = config.make()
    module.reset_parameters()
    assert module.bias is not None
    fan_in = module.weight.shape[1] * math.prod(module.weight.shape[2:])
    bound = cast(float, fan_in**-0.5)

    assert module.weight.ndim == ndim + 2
    assert torch.all(module.bias >= -bound)
    assert torch.all(module.bias <= bound)
    assert torch.any(module.bias != 0)


def test_conv_output_grid_rejects_an_unknown_padding_string() -> None:
    with pytest.raises(TypeError, match=r"^Unsupported convolution padding: 'full'\.$"):
        conv_output_grid((4,), kernel_size=3, stride=1, padding="full", dilation=1)


@pytest.mark.parametrize(
    ("config", "shape"),
    [
        (Conv2d.Config(2, 3, kernel_size=(3, 5), bias=True), (5, 2, 4, 6)),
        (Conv1d.Config(4, channels_out=6, kernel_size=3, groups=2), (3, 4, 7)),
        (Conv3d.Config(2, 3, kernel_size=3), (6, 2, 3, 4, 5)),
    ],
    ids=["conv2d", "conv1d_grouped", "conv3d"],
)
def test_convolution_traces_and_follows_its_input_device(
    config: Conv1d.Config | Conv2d.Config | Conv3d.Config,
    shape: tuple[int, ...],
) -> None:
    module = config.make()
    image = torch.randn(*shape, requires_grad=True)
    assert cost(config, image).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize(
    ("config_type", "ndim"),
    [(Conv1d.Config, 1), (Conv2d.Config, 2), (Conv3d.Config, 3)],
)
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("geometry", [(1, 0, 1), (2, 1, 2)])
def test_convolution_geometry_traces_and_follows_its_input_device(
    config_type: type[Conv1d.Config | Conv2d.Config | Conv3d.Config],
    ndim: int,
    groups: int,
    geometry: tuple[int, int, int],
) -> None:
    config = config_type()
    config.channels_in = 4
    config.channels_out = 6
    config.groups = groups
    config.stride, config.padding, config.dilation = geometry
    module = config.make()
    image = torch.randn(2, 4, *(5, 7, 9)[:ndim], requires_grad=True)
    assert cost(config, image).params == sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
