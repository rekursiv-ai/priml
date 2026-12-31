"""Tests for ffn module."""

from __future__ import annotations

from collections.abc import Callable
from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

from configgle import Fig
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    RowwiseParallel,
)
from treekle import from_plain, to_plain

import pytest
import torch

from priml.cost import cost
from priml.math.linear import cast_parameters_to_input
from priml.math.probability import weyl_randn
from priml.model.conv import Conv1d, SequenceConv1d
from priml.model.custom_types import DenseLinearProjection
from priml.model.init import kaiming_uniform, unit_fan_in_uniform
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.special import Activation
from priml.model.swiglu import (
    SwiGLU,
    SwiGLUReluSquared,
    elu,
    gelu,
    gelu_tanh,
    relu,
    relu_squared,
    shifted_relu_squared,
    sigmoid,
    silu,
    softplus,
    tanh,
)
from priml.testing import golden
from priml.testing.bfb import assert_bfb_against_golden, host_agnostic_numerics
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from priml.math.custom_types import TensorFn


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_exact_gelu_keeps_native_values_and_gradients(dtype: torch.dtype) -> None:
    value = torch.tensor([-12.0, -3.0, -0.125, -0.0, 0.125, 2.0, 11.0], dtype=dtype)
    left, right = value.clone().requires_grad_(), value.clone().requires_grad_()
    got, want = gelu(left), nn.functional.gelu(right)
    assert got.dtype == want.dtype
    assert torch.equal(got, want)
    assert torch.equal(
        torch.autograd.grad(got.sum(), left)[0],
        torch.autograd.grad(want.sum(), right)[0],
    )
    assert from_plain(to_plain(gelu), object, allow_imports=True) is gelu


def test_tanh_gelu_matches_its_formula_and_gradient() -> None:
    value = torch.tensor([-3.0, -0.125, 0.0, 0.125, 2.0], dtype=torch.float64)
    left = value.clone().requires_grad_()
    scale = torch.tensor(2 / torch.pi, dtype=torch.float64).sqrt()
    squashed = torch.tanh(scale * (value + 0.044715 * value**3))
    got = gelu_tanh(left)
    torch.testing.assert_close(got, 0.5 * value * (1 + squashed))
    assert not torch.equal(got, gelu(value))
    slope = scale * (1 + 3 * 0.044715 * value**2)
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), left)[0],
        0.5 * ((1 + squashed) + value * (1 - squashed * squashed) * slope),
    )
    assert from_plain(to_plain(gelu_tanh), object, allow_imports=True) is gelu_tanh


def test_tanh_keeps_native_values_and_gradient() -> None:
    value = torch.tensor([-3.0, -0.125, 0.0, 2.0], dtype=torch.float64)
    left = value.clone().requires_grad_()
    got = tanh(left)
    assert torch.equal(got, torch.tanh(value))
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), left)[0],
        1 - torch.tanh(value) * torch.tanh(value),
    )


def test_softplus_keeps_native_values_and_gradient() -> None:
    """Above the threshold of twenty the map is the identity."""
    value = torch.tensor([-3.0, -0.125, 0.0, 2.0, 20.0, 25.0], dtype=torch.float64)
    left = value.clone().requires_grad_()
    got = softplus(left)
    exponential = torch.exp(value)
    linear = value > 20
    torch.testing.assert_close(
        got,
        torch.where(linear, value, torch.log1p(exponential)),
    )
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), left)[0],
        torch.where(linear, torch.ones_like(value), exponential / (exponential + 1)),
    )
    assert got[-1] == value[-1]
    assert got[-2] != value[-2]
    assert from_plain(to_plain(softplus), object, allow_imports=True) is softplus


@pytest.mark.parametrize("function", [gelu, gelu_tanh, tanh, silu, softplus])
def test_an_activation_module_traces_and_follows_its_input_device(
    function: TensorFn,
) -> None:
    config = Activation.Config()
    config.channels_in = 4
    config.act = function
    value = torch.randn(2, 3, 4, requires_grad=True)
    assert cost(config, value).params == 0


def test_elu_keeps_native_values() -> None:
    value = torch.tensor([-3.0, -0.125, 0.0, 2.0])
    assert torch.equal(elu(value), nn.functional.elu(value))


def test_activation_round_trips_as_an_imported_function() -> None:
    assert from_plain(to_plain(silu), object, allow_imports=True) is silu


def test_projection_slots_infer_each_boundary_and_middle_width() -> None:
    config = SwiGLU.Config(channels_in=3, channels_out=4, channels_hidden=5)
    config.up_proj = Linear.Config()
    config.down_proj = Linear.Config()
    config.middle = RMSNorm.Config()
    resolved = config.finalized()
    assert isinstance(resolved.up_proj, Linear.Config)
    assert isinstance(resolved.down_proj, Linear.Config)
    assert isinstance(resolved.middle, RMSNorm.Config)
    assert (resolved.up_proj.channels_in, resolved.up_proj.channels_out) == (3, 10)
    assert (resolved.down_proj.channels_in, resolved.down_proj.channels_out) == (5, 4)
    assert resolved.middle.channels_in == resolved.middle.channels_out == 5
    with pytest.raises(
        NotImplementedError,
        match=(
            r"^SwiGLU tensor parallelism does not support an injected middle "
            r"module \(its sequence/channel layout is not sharded\)\.$"
        ),
    ):
        config.make().tensor_parallel_style()


def test_shifted_squared_relu_preserves_complete_values_and_gradients() -> None:
    value = torch.tensor([-3.0, 0.5, 0.75, 2.0], requires_grad=True)
    actual = shifted_relu_squared(value, threshold=0.75)
    assert torch.equal(actual, torch.tensor([0.0, 0.0, 0.0, 1.25**2]))
    actual.sum().backward()
    assert value.grad is not None
    assert torch.equal(value.grad, torch.tensor([0.0, 0.0, 0.0, 2 * 1.25]))


@pytest.mark.parametrize("config_type", [SwiGLU.Config, SwiGLUReluSquared.Config])
def test_only_channel_boundaries_are_positional(
    config_type: type[SwiGLU.Config],
) -> None:
    config = config_type(4, 8)
    assert (config.channels_in, config.channels_out) == (4, 8)
    positional = [
        name
        for name, parameter in signature(config_type).parameters.items()
        if parameter.kind
        in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert positional == ["channels_in", "channels_out"]


def test_swiglu_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="swiglu",
        config=SwiGLU.Config(channels_in=4, channels_hidden=4),
    )


def test_swiglu_relu_squared_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="swiglu_relu_squared",
        config=SwiGLUReluSquared.Config(channels_in=4, channels_hidden=4),
    )


def test_swiglu_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="swiglu",
        build_module=lambda: SwiGLU.Config(channels_in=4, channels_hidden=4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_swiglu_relu_squared_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="swiglu_relu_squared",
        build_module=lambda: SwiGLUReluSquared.Config(
            channels_in=4,
            channels_hidden=4,
        ).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_ffn() -> None:
    m = SwiGLU.Config(channels_in=64).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


@pytest.mark.parametrize("gate", [True, False])
@pytest.mark.parametrize("norm", [False, True])
def test_the_compiler_runs_the_activation_and_changes_no_bit(
    *,
    gate: bool,
    norm: bool,
) -> None:
    """Between the projections one compiled function runs, once a forward."""
    calls: list[int] = []

    def compiler[FunctionT: Callable[..., object]](function: FunctionT, /) -> FunctionT:
        def counted(*args: object) -> object:
            calls.append(len(args))
            return function(*args)

        return cast(FunctionT, counted)

    config = SwiGLU.Config(channels_in=4, channels_hidden=6, gate=gate)
    if norm:
        config.norm = RMSNorm.Config()
    eager = config.make()
    nn.init.normal_(eager.down_proj.weight)
    config.compiler = compiler
    compiled = config.make()
    compiled.load_state_dict(eager.state_dict())
    x = torch.randn(2, 3, 4)
    assert torch.equal(compiled(x), eager(x))
    assert calls == [3]


def test_ffn_no_gate() -> None:
    m = SwiGLU.Config(channels_in=64, gate=False).make()
    assert m.channels_hidden == 4 * 64
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_ffn_custom_hidden() -> None:
    m = SwiGLU.Config(channels_in=64, channels_hidden=128).make()
    assert m.up_proj.out_features == 256


def test_swiglu_injects_projections_and_sequence_mixer() -> None:
    config = SwiGLU.Config(
        channels_in=3,
        channels_out=4,
        channels_hidden=5,
        up_proj=Linear.Config(3, 10, bias=True, linear_fn=cast_parameters_to_input),
        middle=SequenceConv1d.Config(
            conv=Conv1d.Config(
                5,
                channels_out=5,
                kernel_size=2,
                padding=1,
                groups=5,
                bias=True,
            ),
        ),
        down_proj=Linear.Config(5, 4, bias=True, linear_fn=cast_parameters_to_input),
    )
    module = config.make()
    inputs = torch.randn(2, 7, 3)
    assert module.middle is not None

    gate, value = module.up_proj(inputs).chunk(2, dim=-1)
    mixed = module.middle(module.act(gate) * value)
    expected = module.down_proj(mixed)

    assert torch.equal(module(inputs), expected)
    assert list(module.state_dict()) == [
        "up_proj.weight",
        "up_proj.bias",
        "middle.conv.weight",
        "middle.conv.bias",
        "down_proj.weight",
        "down_proj.bias",
    ]


@pytest.mark.parametrize(("gate", "up_width"), [(True, 10), (False, 5)])
def test_swiglu_finalize_sizes_injected_projections(
    *,
    gate: bool,
    up_width: int,
) -> None:
    config = SwiGLU.Config(
        channels_in=3,
        channels_out=4,
        channels_hidden=5,
        gate=gate,
        up_proj=Linear.Config(),
        down_proj=Linear.Config(),
    ).finalize()

    assert isinstance(config.up_proj, Linear.Config)
    assert isinstance(config.down_proj, Linear.Config)
    assert (config.up_proj.channels_in, config.up_proj.channels_out) == (3, up_width)
    assert (config.down_proj.channels_in, config.down_proj.channels_out) == (5, 4)


def test_swiglu_reset_reinitializes_the_middle_mixer() -> None:
    config = SwiGLU.Config(channels_in=3, channels_hidden=5)
    config.middle = SequenceConv1d.Config(conv=Conv1d.Config(kernel_size=1, padding=0))
    module = config.make()
    assert isinstance(module.middle, SequenceConv1d)
    weight = module.middle.conv.weight
    with torch.no_grad():
        weight.zero_()

    module.reset_parameters()

    assert torch.count_nonzero(weight)


def test_shifted_relu_squared_shifts_before_squaring() -> None:
    x = torch.tensor([-1.0, 0.5, 0.75, 2.0])
    actual = shifted_relu_squared(x, threshold=0.75)
    assert torch.equal(actual, torch.tensor([0.0, 0.0, 0.0, 1.5625]))


def test_swiglu_sequence_mixer_can_change_hidden_width() -> None:
    """Keep the downstream projection connected after width changes."""
    config = SwiGLU.Config(channels_in=2, channels_out=5, channels_hidden=3)
    config.middle = SequenceConv1d.Config(
        channels_out=4,
        conv=Conv1d.Config(kernel_size=1, padding=0),
    )
    config.down_proj = Linear.Config(channels_in=4, channels_out=5)

    module = config.make()
    assert isinstance(module.middle, SequenceConv1d)
    assert (module.middle.conv.in_channels, module.middle.conv.out_channels) == (3, 4)
    assert isinstance(module.down_proj, Linear)
    assert module.down_proj.in_features == 4
    assert module(torch.randn(4, 3, 2)).shape == (4, 3, 5)


def test_ffn_channels_infer() -> None:
    assert SwiGLU.Config(channels_in=64).finalize().channels_out == 64
    assert SwiGLU.Config(channels_out=32).finalize().channels_in == 32


def test_ffn_depth_scales_up_proj_init() -> None:
    """``depth`` propagates to projections, scaling init std by 1/sqrt(depth+1).

    Regression for MODEL-002: ``depth`` was stored on the SwiGLU config
    but never forwarded to the projection ``Linear.Config``, so
    depth-scaled init never ran.
    """
    torch.manual_seed(0)
    shallow = SwiGLU.Config(
        channels_in=256,
        channels_hidden=1024,
        depth_index=(),
        init_weight=kaiming_uniform,
        init_weight_out=kaiming_uniform,
    ).make()
    deep = SwiGLU.Config(
        channels_in=256,
        channels_hidden=1024,
        depth_index=((3, 4),),
        init_weight=kaiming_uniform,
        init_weight_out=kaiming_uniform,
    ).make()
    assert deep.up_proj.depth_index == ((3, 4),)
    assert deep.down_proj.depth_index == ((3, 4),)
    assert deep.depth_index == ((3, 4),)
    ratio = deep.up_proj.weight.std().item() / shallow.up_proj.weight.std().item()
    assert abs(ratio - 0.5) < 0.05


def test_ffn_reset() -> None:
    m = SwiGLU.Config(channels_in=64).make()
    m.reset_parameters()


def test_reset_includes_an_empty_norm() -> None:
    ffn = SwiGLU.Config(channels_in=3, channels_hidden=4).make()
    norm = _EmptyResettableNorm()
    assert len(norm) == 0
    ffn.norm = norm
    ffn.reset_parameters()
    assert norm.reset_count == 1


def test_ffn_forward_accepts_messages_and_rejects_positional_extras() -> None:
    m = SwiGLU.Config(channels_in=64).make()
    x = torch.randn(2, 8, 64)
    assert m(x, key="val").shape == (2, 8, 64)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_a_fresh_relu_squared_block_is_the_identity_on_its_residual_stream() -> None:
    """The output projection is zero-initialized, which is the recipe.

    A stack of these starts as shallow as the task needs and deepens as
    training proceeds; a nonzero init would make every layer contribute from
    step one and change what the schedule is tuned against.
    """
    ffn = SwiGLUReluSquared.Config(channels_in=8).make()
    assert torch.equal(ffn(torch.randn(2, 4, 8)), torch.zeros(2, 4, 8))


def test_the_relu_squared_nonlinearity_is_squared() -> None:
    """Squared, not plain: the square is what carries what a gate otherwise would.

    So a plain ReLU is a different model at the same parameter count.
    """
    torch.manual_seed(0)
    ffn = SwiGLUReluSquared.Config(channels_in=8).make()
    with torch.no_grad():
        ffn.down_proj.weight.normal_()
    x = torch.randn(2, 4, 8)
    hidden = torch.relu(ffn.up_proj(x))
    torch.testing.assert_close(ffn.down_proj(hidden.square()), ffn(x), rtol=0, atol=0)


def test_relu_squared_expansion_sets_the_hidden_width() -> None:
    """Ungated, so ``up_proj`` is one matrix wide, not two.

    The hidden width is the only knob, and ``round_to=1`` leaves it an exact multiple.
    """
    ffn = SwiGLUReluSquared.Config(channels_in=8, expansion=3, round_to=1).make()
    assert ffn.up_proj.weight.shape == (24, 8)
    assert ffn.down_proj.weight.shape == (8, 24)


def test_relu_squared_reset_reinitializes_both_projections() -> None:
    """Meta-device materialization drives init through this alone.

    A projection it skips would train on ``to_empty``'s garbage.
    """
    torch.manual_seed(0)
    ffn = SwiGLUReluSquared.Config(channels_in=8).make()
    with torch.no_grad():
        ffn.up_proj.weight.fill_(float("nan"))
        ffn.down_proj.weight.fill_(float("nan"))
    ffn.reset_parameters()
    assert not torch.isnan(ffn.up_proj.weight).any()
    assert not torch.isnan(ffn.down_proj.weight).any()


def test_ungated_silu_norm_uses_sigmoid_factor() -> None:
    config = SwiGLU.Config()
    config.channels_in = 3
    config.channels_hidden = 4
    config.gate = False
    config.init_weight_out = nn.init.ones_
    config.norm = RMSNorm.Config()
    ffn = config.make()
    assert ffn.act is sigmoid
    assert ffn.norm is not None
    x = torch.tensor([[-2.0, 0.5, 1.0], [1.0, -1.0, 2.0]], requires_grad=True)
    hidden = ffn.up_proj(x)
    expected = ffn.down_proj(torch.sigmoid(hidden) * ffn.norm(hidden))
    actual = ffn(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, *ffn.parameters())
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    actual_grads = torch.autograd.grad(actual.sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("gate", [False, True])
def test_a_norm_is_refused_against_an_unsupported_activation(gate: bool) -> None:
    """An activation without a supported factorization cannot place the norm."""
    with pytest.raises(KeyError, match="gelu"):
        SwiGLU.Config(
            channels_in=8,
            gate=gate,
            act=torch.nn.functional.gelu,
            norm=RMSNorm.Config(),
        ).make()


def test_gate_norm_width_reset_and_forward_contract() -> None:
    """The hidden width owns the norm, including initialization and arithmetic."""
    config = SwiGLU.Config(
        channels_in=4,
        channels_hidden=6,
        norm=RMSNorm.Config(elementwise_affine=True),
        init_weight_out=nn.init.ones_,
    )
    finalized = config.finalized()
    assert isinstance(finalized.norm, RMSNorm.Config)
    assert finalized.norm.channels_in == 6

    ffn = config.make()
    assert isinstance(config.norm, RMSNorm.Config)
    assert config.norm.channels_in == -1
    assert ffn.act is sigmoid
    assert isinstance(ffn.norm, RMSNorm)
    assert ffn.norm.normalized_shape == (6,)
    assert ffn.norm.weight is not None
    with torch.no_grad():
        ffn.norm.weight.zero_()
    ffn.reset_parameters()
    assert torch.equal(ffn.norm.weight, torch.ones(6))

    x = torch.randn(2, 3, 4)
    gate, hidden = ffn.up_proj(x).chunk(2, dim=-1)
    expected = ffn.down_proj(torch.sigmoid(gate) * ffn.norm(gate * hidden))
    torch.testing.assert_close(ffn(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("gate", "split"),
    [(False, False), (True, False), (True, True)],
)
def test_relu_squared_norm_forward_and_gradients(gate: bool, split: bool) -> None:
    config = SwiGLUReluSquared.Config()
    config.channels_in = 3
    config.channels_hidden = 4
    config.gate = gate
    config.split_gate_projection = split
    config.norm = RMSNorm.Config()
    config.norm.elementwise_affine = True
    config.init_weight_out = nn.init.ones_
    ffn = config.make()
    assert ffn.act is relu
    assert isinstance(ffn.norm, RMSNorm)
    assert ffn.norm.normalized_shape == (4,)
    assert ffn.norm.weight is not None
    with torch.no_grad():
        ffn.up_proj.weight.copy_(
            torch.arange(ffn.up_proj.weight.numel()).reshape_as(ffn.up_proj.weight)
            / ffn.up_proj.weight.numel()
            - 0.5,
        )
        ffn.norm.weight.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
    x = torch.tensor([[-2.0, 0.5, 1.0], [1.0, -1.0, 2.0]], requires_grad=True)
    projected = ffn.up_proj(x)
    if gate:
        g, hidden = projected.chunk(2, dim=-1)
        norm_input = g * hidden
    else:
        g = norm_input = projected
    expected = ffn.down_proj(torch.relu(g) * ffn.norm(norm_input))
    actual = ffn(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, *ffn.parameters())
    expected_grads = torch.autograd.grad(expected.sum(), inputs)
    actual_grads = torch.autograd.grad(actual.sum(), inputs)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    ffn.reset_parameters()
    assert torch.equal(ffn.norm.weight, torch.ones(4))


def test_swiglu_keeps_its_configured_shard_style() -> None:
    config = SwiGLU.Config()
    config.channels_in = 3
    config.channels_hidden = 4
    config.shard = "colwise"
    assert config.make().shard == "colwise"


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_split_gate_projection_casts_its_parameters_to_the_input(
    dtype: torch.dtype,
) -> None:
    """Split mode reads the fused weight and bias at the input's dtype.

    A wider input needs the weight cast up; a narrower one needs the bias
    cast down, or the sum promotes back to the bias's dtype.
    """
    config = SwiGLU.Config()
    config.channels_in = 4
    config.channels_hidden = 3
    config.channels_out = 5
    config.bias = True
    config.split_gate_projection = True
    config.down_proj = Linear.Config()
    config.down_proj.bias = True
    config.down_proj.linear_fn = cast_parameters_to_input
    ffn = config.make()
    x = torch.randn(2, 6, 4, dtype=dtype)
    weight = ffn.up_proj.weight.to(dtype)
    bias = ffn.up_proj.bias
    assert bias is not None
    with torch.no_grad():
        bias.copy_(torch.arange(1, 7) / 8)
    gate = nn.functional.linear(x, weight[:3], bias[:3].to(dtype))
    hidden = nn.functional.linear(x, weight[3:], bias[3:].to(dtype))
    expected = ffn.down_proj(ffn.act(gate) * hidden)
    actual = ffn(x)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_split_gate_projection_matches_its_separate_biased_matmuls() -> None:
    """Split mode must reuse each half of the fused weight and bias exactly."""
    ffn = SwiGLU.Config(
        channels_in=4,
        channels_hidden=3,
        bias=True,
        init_weight_out=nn.init.ones_,
        split_gate_projection=True,
    ).make()
    x = weyl_randn(5, 7, 4)
    weight = ffn.up_proj.weight
    bias = ffn.up_proj.bias
    assert bias is not None
    with torch.no_grad():
        weight.copy_(weyl_randn(6, 4, salt=1))
        bias.copy_(weyl_randn(6, salt=2))
    with host_agnostic_numerics():
        gate = nn.functional.linear(x, weight[:3], bias[:3])
        hidden = nn.functional.linear(x, weight[3:], bias[3:])
        expected = ffn.down_proj(ffn.act(gate) * hidden)
        assert torch.equal(ffn(x), expected)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            SwiGLU.Config(channels_in=4, split_gate_projection=True),
            "split_gate_projection",
        ),
        (SwiGLU.Config(channels_in=4, norm=RMSNorm.Config()), "gate norm"),
    ],
)
def test_tensor_parallel_style_refuses_unsupported_gate_paths(
    config: SwiGLU.Config,
    message: str,
) -> None:
    """TP must reject paths whose hidden-axis arithmetic cannot remain aligned."""
    with pytest.raises(NotImplementedError) as error:
        config.make().tensor_parallel_style()
    assert str(error.value) == (
        "SwiGLU tensor parallelism does not support "
        "split_gate_projection (it reads up_proj.weight directly)."
        if message == "split_gate_projection"
        else "SwiGLU tensor parallelism does not support a gate norm "
        "(it normalizes over the sharded hidden dim)."
    )


def test_tensor_parallel_style_preserves_the_logical_gate_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The up output stays sharded as a DTensor until the logical chunk."""
    calls: list[tuple[nn.Module, DeviceMesh, dict[str, ParallelStyle]]] = []

    def fake_parallelize_module(
        module: nn.Module,
        device_mesh: DeviceMesh,
        plan: dict[str, ParallelStyle],
    ) -> nn.Module:
        calls.append((module, device_mesh, plan))
        return module

    monkeypatch.setattr(
        "priml.model.swiglu.parallelize_module",
        fake_parallelize_module,
    )
    ffn = SwiGLU.Config(channels_in=4, channels_hidden=3).make()
    style = ffn.tensor_parallel_style()
    device_mesh = cast(DeviceMesh, object())
    apply_style = cast(
        Callable[[ParallelStyle, nn.Module, DeviceMesh], nn.Module],
        vars(type(style))["_apply"],
    )

    assert apply_style(style, ffn, device_mesh) is ffn
    assert len(calls) == 1
    module, called_mesh, plan = calls[0]
    assert module is ffn
    assert called_mesh is device_mesh
    assert set(plan) == {"up_proj", "down_proj"}
    assert isinstance(plan["up_proj"], ColwiseParallel)
    assert "output_layouts=(Shard(dim=-1),)" in repr(plan["up_proj"])
    assert "use_local_output=False" in repr(plan["up_proj"])
    assert isinstance(plan["down_proj"], RowwiseParallel)
    assert "input_layouts=(Shard(dim=-1),)" in repr(plan["down_proj"])


@pytest.mark.parametrize("recipe", ["base", "custom", "squared"])
def test_legacy_constructor_rng_and_forward_bfb(
    recipe: str,
    regenerate_b4b: bool,
) -> None:
    config = SwiGLUReluSquared.Config() if recipe == "squared" else SwiGLU.Config()
    config.channels_in = 2
    config.channels_hidden = 2
    config.bias = True
    config.depth_index = ((0, 1),)
    if recipe == "squared":
        config.round_to = 1
    else:
        config.init_weight = nn.init.normal_ if recipe == "custom" else kaiming_uniform
        config.init_weight_out = config.init_weight
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name=f"swiglu_constructor_{recipe}",
        build_module=nn.Identity,
        build_input=lambda: torch.zeros(2),
        run=lambda _module, _input: _constructor_rng_and_forward(config),
    )


def _constructor_rng_and_forward(config: SwiGLU.Config) -> Tensor:
    # Building inside the runner prevents golden loading from masking init changes.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        module = config.make()
        # The RNG fingerprint pins how many draws the init consumed, in 8 values
        # rather than the 5 KB state.
        values = [
            golden.joined(module.state_dict().values()),
            golden.rng_fingerprint().float(),
        ]
        x = torch.randn(2, 3, config.channels_in)
        values.extend([x, module(x).float()])
        return golden.joined(values)


@pytest.mark.parametrize("config_type", [SwiGLU.Config, SwiGLUReluSquared.Config])
@pytest.mark.parametrize("gate", [False, True])
@pytest.mark.parametrize("expansion", [-1, 3.0])
def test_new_default_expansion(
    config_type: type[SwiGLU.Config],
    gate: bool,
    expansion: float,
) -> None:
    config = config_type()
    config.channels_in = 3
    config.gate = gate
    config.expansion = expansion
    config.round_to = 1
    finalized = config.finalize()
    expected = (8 / 3 if gate else 4) if expansion == -1 else expansion
    assert finalized.expansion == expected
    assert finalized.channels_hidden == int(3 * expected)


@pytest.mark.parametrize("config_type", [SwiGLU.Config, SwiGLUReluSquared.Config])
def test_new_default_initializers(config_type: type[SwiGLU.Config]) -> None:
    config = config_type()
    config.channels_in = 3
    config.pprint(hide_default_values=False)
    finalized = config.finalize()
    assert finalized.init_weight is unit_fan_in_uniform
    assert finalized.init_weight_out is nn.init.zeros_


@pytest.mark.parametrize("config_type", [SwiGLU.Config, SwiGLUReluSquared.Config])
def test_new_default_rounded_width(config_type: type[SwiGLU.Config]) -> None:
    config = config_type()
    config.channels_in = 3
    finalized = config.finalized()
    assert finalized.round_to == 256
    assert finalized.channels_hidden == 256
    assert config.make().channels_hidden == 256


@pytest.mark.parametrize("config_type", [SwiGLU.Config, SwiGLUReluSquared.Config])
def test_new_default_projection_init_and_first_gradient(
    config_type: type[SwiGLU.Config],
) -> None:
    config = config_type()
    config.channels_in = 3
    config.channels_hidden = 4
    config.bias = True
    config.depth_index = ((2, 3),)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        module = config.make()
        torch.manual_seed(0)
        expected = torch.empty_like(module.up_proj.weight)
        unit_fan_in_uniform(expected)
        assert torch.equal(module.up_proj.weight, expected)
        assert torch.count_nonzero(module.down_proj.weight) == 0
        x = torch.randn(2, 4, 3, requires_grad=True)
        output = module(x)
        assert torch.equal(output, torch.zeros_like(output))
        output.sum().backward()
        assert x.grad is not None
        assert torch.count_nonzero(x.grad) == 0
        assert module.up_proj.weight.grad is not None
        assert torch.count_nonzero(module.up_proj.weight.grad) == 0
        assert module.down_proj.weight.grad is not None
        assert torch.count_nonzero(module.down_proj.weight.grad) > 0
        with torch.no_grad():
            module.up_proj.weight.fill_(float("nan"))
            module.down_proj.weight.fill_(float("nan"))
        torch.manual_seed(0)
        module.reset_parameters()
        assert torch.equal(module.up_proj.weight, expected)
        assert torch.count_nonzero(module.down_proj.weight) == 0


def test_the_negative_half_is_exactly_zero() -> None:
    """Rectification must preserve the sign distinction before squaring."""
    x = torch.tensor([-3.0, -1e-9, 0.0])
    assert torch.equal(relu_squared(x), torch.zeros(3))


def test_the_positive_half_is_the_square() -> None:
    x = torch.tensor([1e-9, 1.0, 3.0])
    torch.testing.assert_close(relu_squared(x), x.square(), rtol=0, atol=0)


def test_the_gradient_is_a_rectifier() -> None:
    """The squared rectifier's derivative is continuous at the origin."""
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], requires_grad=True)
    relu_squared(x).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, 2 * torch.relu(x.detach()), rtol=0, atol=0)


def test_a_gate_norm_needs_an_activation_that_factors() -> None:
    config = SwiGLU.Config(channels_in=4, channels_hidden=3)
    config.norm = RMSNorm.Config()
    config.act = gelu
    with pytest.raises(KeyError, match="gelu"):
        config.finalize().make()


@pytest.mark.parametrize(
    ("config", "shape"),
    [
        (SwiGLU.Config(16, channels_hidden=32, round_to=1), (3, 16)),
        (SwiGLUReluSquared.Config(16, channels_hidden=32, round_to=1), (3, 16)),
        (
            SwiGLU.Config(
                3,
                channels_hidden=4,
                channels_out=6,
                bias=True,
                split_gate_projection=True,
            ),
            (2, 5, 3),
        ),
        (
            SwiGLU.Config(
                16,
                channels_hidden=32,
                round_to=1,
                norm=RMSNorm.Config(elementwise_affine=True),
            ),
            (3, 16),
        ),
        (
            SwiGLU.Config(
                4,
                channels_hidden=3,
                channels_out=5,
                up_proj=Linear.Config(4, 6, bias=True),
                middle=SequenceConv1d.Config(
                    conv=Conv1d.Config(3, 3, kernel_size=2, padding=1, bias=True),
                ),
                down_proj=Linear.Config(3, 5, bias=True),
            ),
            (2, 3, 4),
        ),
    ],
    ids=["gated", "ungated", "split_gate", "gate_norm", "injected"],
)
def test_swiglu_traces_and_follows_its_input_device(
    config: SwiGLU.Config,
    shape: tuple[int, ...],
) -> None:
    module = config.make()
    tokens = torch.randn(*shape, requires_grad=True)
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


def test_finalize_sizes_a_middle_that_derives_no_width_of_its_own() -> None:
    class FixedWidth(nn.Module):
        """A mixer whose config takes both widths as given and derives neither."""

        class Config(Fig["FixedWidth"]):
            channels_in: int = -1
            """Width entering the mixer."""

            channels_out: int = -1
            """Width leaving the mixer."""

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()

        def reset_parameters(self) -> None:
            """Nothing to reset."""

        @override
        def forward(self, x: Tensor, **kwargs: object) -> Tensor:
            del kwargs
            return x

    config = SwiGLU.Config()
    config.channels_in = 3
    config.channels_hidden = 4
    config.middle = FixedWidth.Config()
    finalized = config.finalize()
    assert isinstance(finalized.middle, FixedWidth.Config)
    assert (finalized.middle.channels_in, finalized.middle.channels_out) == (4, 4)


class _EmptyResettableNorm(nn.Sequential):
    def __init__(self) -> None:
        super().__init__()
        self.reset_count = 0

    def reset_parameters(self) -> None:
        self.reset_count += 1

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


@pytest.mark.parametrize(("gate", "sizes"), [(True, [6, 6]), (False, [6])])
def test_swiglus_projection_carries_the_widths_of_its_gate_and_up(
    *,
    gate: bool,
    sizes: list[int],
) -> None:
    ffn = SwiGLU.Config(4, channels_hidden=6, gate=gate).make()
    assert isinstance(ffn.up_proj, Linear)
    assert ffn.up_proj.output_sizes == sizes


def test_a_split_projection_that_is_no_plain_linear_layer_runs_whole() -> None:
    class Doubled(nn.Module):
        def __init__(self, inner: nn.Linear) -> None:
            super().__init__()
            self.weight = inner.weight
            self.bias = inner.bias

        @override
        def forward(self, x: Tensor) -> Tensor:
            return 2 * nn.functional.linear(x, self.weight, self.bias)

    ffn = SwiGLU.Config(4, channels_hidden=6, split_gate_projection=True).make()
    assert isinstance(ffn.up_proj, nn.Linear)
    x = torch.randn(2, 3, 4)
    gate, up = ffn.up_proj(x).chunk(2, dim=-1)
    ffn.up_proj = cast(DenseLinearProjection, Doubled(ffn.up_proj))
    doubled = ffn._split_gate_projection(x)
    torch.testing.assert_close(doubled, (2 * gate, 2 * up))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
