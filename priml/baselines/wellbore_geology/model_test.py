"""Check the wellbore networks: spatial blocks, backbone and depth posterior."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Final

import random

from safetensors.torch import save_file
from torch import nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.wellbore_geology.model import (
    AddUp,
    Backbone,
    ConcatUp,
    ConvNormAct,
    DepthPosterior,
    ImageNorm,
    PosteriorUNet,
    ResidualBlock,
    SequenceModel,
    backbone_mlp,
    backbone_network,
    finalize_heads,
    mismatch_head,
    posterior_prediction,
)
from priml.baselines.wellbore_geology.testing import tiny_model_config
from priml.cost import cost
from priml.model.conv import Conv2d
from priml.model.convnext import ConvNeXtBlock, ConvNeXtStage
from priml.model.custom_types import ChannelsInOutConfig
from priml.model.linear import Linear
from priml.model.norm import BatchNorm, BatchNorm2d, LayerNorm, LayerNorm2d
from priml.model.pool import AvgPool2d
from priml.model.sequential import Sequential
from priml.model.special import Activation, Dropout
from priml.model.swiglu import SwiGLU, gelu
from priml.testing.bfb import host_agnostic_numerics, portable_half_precision
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_tensor_golden


if TYPE_CHECKING:
    from collections.abc import Generator

    from configgle import Fig


_CWD: Final[Path] = Path(__file__).resolve().parent


def negative(value: torch.Tensor) -> torch.Tensor:
    """Negate a tensor."""
    return torch.neg(value)


@pytest.mark.parametrize(
    "config",
    [Activation.Config(), Dropout.Config(p=0.0), ImageNorm.Config()],
)
def test_preserving_adapters_reject_contradictory_widths(
    config: Activation.Config | Dropout.Config | ImageNorm.Config,
) -> None:
    config = config.copy_tree()
    config.channels_in = 3
    config.channels_out = 5
    with pytest.raises(ValueError, match="must equal"):
        config.make()


@pytest.mark.parametrize(
    "config",
    [Activation.Config(), Dropout.Config(p=0.0), ImageNorm.Config()],
)
def test_preserving_adapters_declare_spatial_geometry(
    config: Activation.Config | Dropout.Config | ImageNorm.Config,
) -> None:
    config = config.copy_tree()
    config.channels_in = 3
    chain = Sequential.Config(elements=[config])
    assert chain.finalized().output_grid((5, 7)) == (5, 7)
    value = torch.randn(2, 3, 5, 7, requires_grad=True)
    module = chain.make()
    assert cost(chain, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


@pytest.mark.parametrize("kind", ["activation", "dropout", "norm", "conv", "residual"])
def test_spatial_compositions_trace_and_place_their_forward(kind: str) -> None:
    config = {
        "activation": Activation.Config(),
        "dropout": Dropout.Config(p=0.2),
        "norm": ImageNorm.Config(channels_in=3),
        "conv": ConvNormAct.Config(channels_in=3, channels_out=7),
        "residual": ResidualBlock.Config(
            channels_in=3,
            channels_out=7,
            skip=Conv2d.Config(kernel_size=1),
        ),
    }[kind]
    value = torch.randn(2, 3, 5, 11, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


@pytest.mark.parametrize("concatenate", [False, True])
def test_decoders_trace_rectangular_skip_geometry(concatenate: bool) -> None:
    config = (
        ConcatUp.Config(channels_in=3, channels_skip=7, channels_out=7)
        if concatenate
        else AddUp.Config(channels_in=3)
    )
    inputs = (
        torch.randn(2, 3, 5, 11, requires_grad=True),
        torch.randn(2, 7 if concatenate else 3, 13, 23, requires_grad=True),
    )
    module = config.make()
    assert cost(config, *inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("training", [False, True])
def test_image_norm_preserves_layout_and_float32_statistics(
    channels_last: bool,
    dtype: torch.dtype,
    training: bool,
) -> None:
    config = ImageNorm.Config()
    config.channels_in = 3
    config.channels_last = channels_last
    config.bn.eps = 0.003
    config.bn.momentum = 0.2
    layer = config.make().train(training)
    layer.bn.weight.data.copy_(torch.tensor([0.3, 0.7, 1.2]))
    layer.bn.bias.data.copy_(torch.tensor([-0.1, 0.2, 0.5]))
    value = torch.linspace(-2, 3, 2 * 3 * 4 * 5).reshape(2, 3, 4, 5).to(dtype)
    assert layer.bn.running_mean is not None
    assert layer.bn.running_var is not None
    assert layer.bn.num_batches_tracked is not None
    mean = layer.bn.running_mean.clone()
    variance = layer.bn.running_var.clone()
    expected = functional.batch_norm(
        value.float() if dtype != torch.float32 else value,
        mean,
        variance,
        layer.bn.weight,
        layer.bn.bias,
        training=training,
        momentum=0.2,
        eps=0.003,
    ).to(dtype)
    if channels_last:
        value = value.permute(0, 2, 3, 1)
        expected = expected.permute(0, 2, 3, 1)
    actual = layer(value)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)
    assert torch.equal(layer.bn.running_mean, mean)
    assert torch.equal(layer.bn.running_var, variance)
    assert int(layer.bn.num_batches_tracked) == int(training)
    layer.reset_parameters()
    assert torch.equal(layer.bn.weight, torch.ones(3))
    assert torch.equal(layer.bn.bias, torch.zeros(3))
    assert torch.equal(layer.bn.running_mean, torch.zeros(3))
    assert torch.equal(layer.bn.running_var, torch.ones(3))
    assert int(layer.bn.num_batches_tracked) == 0


@pytest.mark.parametrize("convolution", [False, True])
@pytest.mark.parametrize("custom_bias", [False, True])
def test_fan_in_initialization_matches_torch_constructor_draws(
    convolution: bool,
    custom_bias: bool,
) -> None:
    config = Conv2d.Config() if convolution else Linear.Config()
    config.init_bias = None
    config.channels_in = 3
    config.channels_out = 4
    config.bias = True
    if custom_bias:
        config.init_bias = nn.init.zeros_
    torch.manual_seed(37)
    actual = config.make()
    actual_rng = torch.get_rng_state()
    torch.manual_seed(37)
    expected = nn.Conv2d(3, 4, 3, padding=1) if convolution else nn.Linear(3, 4)
    assert torch.equal(actual.weight, expected.weight)
    assert actual.bias is not None
    assert expected.bias is not None
    if custom_bias:
        assert torch.equal(actual.bias, torch.zeros(4))
    else:
        assert torch.equal(actual.bias, expected.bias)
        assert torch.equal(actual_rng, torch.get_rng_state())


def test_injected_activation_and_dropout_follow_module_contract() -> None:
    config = Activation.Config()
    config.act = negative
    activation = config.make()
    dropout = Dropout.Config(p=0.0).make()
    value = torch.arange(2 * 3).reshape(2, 3).float().requires_grad_()
    actual = dropout(activation(value))
    assert torch.equal(actual, -value)
    actual.sum().backward()
    assert value.grad is not None
    assert torch.equal(value.grad, -torch.ones_like(value))
    activation.reset_parameters()
    dropout.reset_parameters()


def test_explicit_residual_skip_is_preserved() -> None:
    config = ResidualBlock.Config()
    config.channels_in = config.channels_out = 3
    config.activation = negative
    config.skip = Activation.Config(act=negative)
    layer = config.make().eval()
    value = torch.arange(2 * 3 * 4 * 5).reshape(2, 3, 4, 5).float() / 17
    expected = -(layer.drop(layer.bn2(layer.conv2(layer.conv1(value)))) - value)
    assert torch.equal(layer(value), expected)
    assert isinstance(layer.skip, Activation)
    assert layer.skip.act is negative


@pytest.mark.parametrize("configured", [False, True])
@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_narrow_norm_state_preserves_leaf_values_gradients_and_buffers(
    configured: bool,
    channels_last: bool,
    training: bool,
) -> None:
    config = ImageNorm.Config(channels_in=3)
    config.channels_last = channels_last
    if configured:
        config.bn.dtype = torch.bfloat16
    layer = config.make().train(training)
    if not configured:
        layer.bfloat16()
    reference = deepcopy(layer.bn)
    value = torch.linspace(-2, 3, 120).reshape(2, 3, 4, 5).bfloat16().requires_grad_()
    other = value.detach().clone().requires_grad_()
    expected = reference(other)
    actual = layer(value.permute(0, 2, 3, 1) if channels_last else value)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(
        actual,
        expected.permute(0, 2, 3, 1) if channels_last else expected,
    )
    actual.sum().backward()
    expected.sum().backward()
    assert value.grad is not None
    assert other.grad is not None
    assert torch.equal(value.grad, other.grad)
    for name, state in layer.bn.state_dict().items():
        assert torch.equal(state, reference.state_dict()[name])
    assert layer.bn.weight.grad is not None
    assert reference.weight.grad is not None
    assert torch.equal(layer.bn.weight.grad, reference.weight.grad)
    assert layer.bn.bias.grad is not None
    assert reference.bias.grad is not None
    assert torch.equal(layer.bn.bias.grad, reference.bias.grad)
    assert layer.bn.running_mean is not None
    assert layer.bn.running_mean.dtype == torch.bfloat16


def test_decoder_residual_rejects_singleton_grid_broadcast() -> None:
    config = ResidualBlock.Config(channels_in=3)
    config.conv1.conv.kernel_size = 4
    config.conv1.conv.stride = 4
    config.conv1.conv.padding = 0
    message = r"^Decoder residual branches must share their grid\.$"
    layer = config.make()
    with pytest.raises(ValueError, match=message):
        layer(torch.randn(2, 3, 4, 5))


@pytest.mark.parametrize("nested", [False, True])
def test_decoder_residual_accepts_matching_spatial_projection(nested: bool) -> None:
    config = ResidualBlock.Config(channels_in=3)
    config.conv1.conv.stride = 2
    config.conv1.conv.padding = 1
    config.skip = Conv2d.Config(kernel_size=1, stride=2, padding=0)
    if nested:
        config.skip = Sequential.Config(elements=[config.skip])
    value = torch.randn(2, 3, 4, 6)
    module = config.make()
    assert module(value).shape == (2, 3, 2, 3)
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


@pytest.mark.parametrize("axis", ["batch", "channels"])
def test_additive_skip_rejects_broadcastable_branch_shapes(axis: str) -> None:
    layer = AddUp.Config(channels_in=3).make().eval()
    with pytest.raises(ValueError, match=r"Additive skip.*shapes"):
        # Singleton batch/channel axes are the invalid broadcasting cases.
        layer(
            torch.randn(1 if axis == "batch" else 2, 3, 4, 5),
            torch.randn(2, 1 if axis == "channels" else 3, 6, 7),
        )


@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_transparent_adapters_preserve_composed_width_and_trace(
    dropout: bool,
    nested: bool,
) -> None:
    adapter = Dropout.Config(p=0.0) if dropout else Activation.Config()
    middle = Sequential.Config(elements=[adapter]) if nested else adapter
    config = Sequential.Config(channels_in=2, channels_out=1)
    config.elements = [Linear.Config(channels_out=3), middle, Linear.Config()]
    layer = config.make()
    assert layer(torch.randn(5, 2)).shape == (5, 1)
    value = torch.randn(5, 2, requires_grad=True)
    assert cost(config, value).params == sum(p.numel() for p in layer.parameters())
    assert_forward_placed(layer, value)


@pytest.mark.parametrize("convolution", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_fan_in_configs_have_finalized_value_equality(
    convolution: bool,
    override: bool,
) -> None:
    config = Conv2d.Config() if convolution else Linear.Config()
    config.init_bias = None
    config.channels_in, config.channels_out = 3, 5
    config.bias = True
    if override:
        config.init_bias = nn.init.ones_
    first, second = config.finalized(), config.finalized()
    assert first == second
    assert first == type(config).deserialize(first.serialize())
    assert config == config.copy_tree()


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_zero_input_linear_preserves_torch_output_and_constructor_rng(
    bias: bool,
    override: bool,
) -> None:
    config = Linear.Config(channels_in=0, channels_out=5, bias=bias, init_bias=None)
    if override:
        config.init_bias = nn.init.ones_
    torch.manual_seed(37)
    initial_rng = torch.get_rng_state()
    with pytest.warns(UserWarning, match="zero-element tensors"):
        actual = config.make()
    actual_rng = torch.get_rng_state()
    torch.manual_seed(37)
    with pytest.warns(UserWarning, match="zero-element tensors"):
        expected = nn.Linear(0, 5, bias=bias)
    expected_rng = torch.get_rng_state()
    if override and expected.bias is not None:
        nn.init.ones_(expected.bias)
    # Linear.__init__ explicitly supports zero input features.
    value = torch.empty(2, 0)
    assert torch.equal(actual(value), expected(value))
    assert actual(value).shape == (2, 5)
    assert torch.equal(actual_rng, initial_rng if override else expected_rng)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_zero_input_convolution_initializes_bias_and_preserves_empty_output(
    bias: bool,
    override: bool,
) -> None:
    config = Conv2d.Config(channels_in=0, channels_out=5, bias=bias, init_bias=None)
    if override:
        config.init_bias = nn.init.ones_
    with pytest.warns(UserWarning, match="zero-element tensors"):
        actual = config.make()
    assert actual.weight.shape == (5, 0, 3, 3)
    if bias:
        assert actual.bias is not None
        assert torch.equal(actual.bias, torch.full((5,), float(override)))
    else:
        assert actual.bias is None
    # Conv2d.forward returns zero channels for zero input channels.
    value = torch.empty(2, 0, 4, 6)
    assert actual(value).shape == (2, 0, 4, 6)


def test_narrow_image_norm_requires_running_statistics() -> None:
    norm = ImageNorm.Config(channels_in=3).make()
    norm.bn.running_mean = None
    with pytest.raises(ValueError, match="running_mean"):
        norm(torch.zeros(2, 3, 4, 5, dtype=torch.float16))


def test_source_backbone_uses_shared_leaves_at_small_depths() -> None:
    config = Backbone.Config().network
    assert config.blocks_per_stage == (3, 3, 27, 3)
    assert type(config.stem.conv) is Conv2d.Config
    assert isinstance(config.stage, ConvNeXtStage.Config)
    assert isinstance(config.stage.downsample, Sequential.Config)
    assert isinstance(config.stage.downsample.elements, list)
    assert type(config.stage.downsample.elements[1]) is Conv2d.Config
    assert isinstance(config.stage.block, ConvNeXtBlock.Config)
    assert type(config.stage.block.conv_dw) is Conv2d.Config
    assert type(config.stage.block.mlp) is SwiGLU.Config


def test_feedforward_traces_and_places_both_affine_projections() -> None:
    config = backbone_mlp(channels_in=3, channels_out=7)
    value = torch.randn(2, 5, 11, 3, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


def test_complete_pretrained_state_loads_before_norm_conversion(tmp_path: Path) -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (2, 3, 4, 5)
    config.network.blocks_per_stage = (1, 1, 1, 1)
    stage = config.network.stage
    assert isinstance(stage, ConvNeXtStage.Config)
    assert isinstance(stage.block, ConvNeXtBlock.Config)
    stage.block.conv_dw.kernel_size = 3
    stage.block.conv_dw.padding = 1
    stage.block = [stage.block]
    config.network.stage = [stage.copy_tree() for _ in range(4)]
    raw = config.copy_tree().finalize().network.make()
    with torch.no_grad():
        for index, parameter in enumerate(raw.parameters()):
            parameter.fill_(index / 100)
    original = raw.state_dict()
    state = {
        name.replace("stem.conv.", "stem.0.")
        .replace("stem.norm.", "stem.1.")
        .replace(".mlp.up_proj.", ".mlp.fc1.")
        .replace(".mlp.down_proj.", ".mlp.fc2."): value.contiguous()
        for name, value in original.items()
    }
    state["head.fc.weight"] = torch.zeros(3, 5)
    state["head.fc.bias"] = torch.zeros(3)
    config.checkpoint = tmp_path / "weights.safetensors"
    save_file(state, str(config.checkpoint))
    torch.manual_seed(27)
    loaded = config.make()
    after_load = torch.get_rng_state()
    config.checkpoint = None
    torch.manual_seed(27)
    config.make()
    assert torch.equal(torch.get_rng_state(), after_load)
    actual = loaded.stages.state_dict()
    for name, value in original.items():
        if not name.startswith("stages."):
            continue
        target = (
            name.removeprefix("stages.")
            .replace(".norm.", ".norm.bn.")
            .replace(".downsample.0.", ".downsample.0.bn.")
        )
        assert torch.equal(actual[target], value), name
    feedforward = loaded.stages[0].get_submodule("blocks.0.mlp")
    assert isinstance(feedforward, SwiGLU)
    before = feedforward.up_proj.weight.detach().clone()
    feedforward.reset_parameters()
    assert not torch.equal(feedforward.up_proj.weight, before)


def test_non_affine_backbone_norm_fails_before_replacement() -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (2, 3)
    config.network.blocks_per_stage = (1, 1)
    stage = ConvNeXtStage.Config()
    assert isinstance(stage.block, ConvNeXtBlock.Config)
    stage.block.norm = LayerNorm.Config(elementwise_affine=False)
    config.network.stage = stage
    with pytest.raises(ValueError, match=r"^Backbone normalization must be affine\.$"):
        config.make()


def test_backbone_keeps_injected_leaf_configuration() -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (4, 5)
    config.network.blocks_per_stage = (1, 1)
    config.network.stem.conv.dtype = torch.float64
    config.network.stem.conv.device = "cpu"
    assert isinstance(config.network.stage, ConvNeXtStage.Config)
    assert isinstance(config.network.stage.downsample, Sequential.Config)
    assert isinstance(config.network.stage.downsample.elements, list)
    projection = config.network.stage.downsample.elements[1]
    assert isinstance(projection, Conv2d.Config)
    projection.dtype = torch.float64
    assert isinstance(config.network.stage.block, ConvNeXtBlock.Config)
    config.network.stage.block.conv_dw.kernel_size = 3
    config.network.stage.block.conv_dw.padding = 1
    config.network.stage.block.mlp = Activation.Config(act=torch.neg)
    resolved = config.finalized()
    assert resolved.network.stem.conv.dtype == torch.float64
    assert resolved.network.stem.conv.device == "cpu"
    assert isinstance(resolved.network.stage, list)
    for stage in resolved.network.stage:
        if isinstance(stage.downsample, Sequential.Config):
            assert isinstance(stage.downsample.elements, list)
            projection = stage.downsample.elements[1]
            assert isinstance(projection, Conv2d.Config)
            assert projection.dtype == torch.float64
        assert isinstance(stage.block, list)
        for block in stage.block:
            assert block.conv_dw.kernel_size == 3
            assert block.conv_dw.padding == 1
            assert isinstance(block.mlp, Activation.Config)
            assert block.mlp.act is torch.neg


def test_factories_declare_the_source_geometry_and_identity_dropout() -> None:
    feedforward = backbone_mlp()
    assert not feedforward.gate
    assert type(feedforward.expansion) is float
    assert feedforward.expansion == 4
    assert feedforward.round_to == 1
    assert feedforward.act is gelu
    sized = backbone_mlp(channels_in=3, channels_out=7)
    assert (sized.channels_in, sized.channels_out) == (3, 7)
    network = backbone_network()
    stem = network.stem.conv
    assert (stem.kernel_size, stem.stride, stem.padding) == (4, 4, 0)
    assert isinstance(network.stage, ConvNeXtStage.Config)
    assert isinstance(network.stage.downsample, Sequential.Config)
    assert isinstance(network.stage.downsample.elements, list)
    down = network.stage.downsample.elements[1]
    assert isinstance(down, Conv2d.Config)
    assert (down.kernel_size, down.stride, down.padding) == (2, 2, 0)
    assert isinstance(network.stage.block, ConvNeXtBlock.Config)
    depthwise = network.stage.block.conv_dw
    assert (depthwise.kernel_size, depthwise.padding) == (7, 3)
    head = mismatch_head().elements
    assert isinstance(head, list)
    assert isinstance(head[3], Dropout.Config)
    assert head[3].p == 0


def test_posterior_prediction_moves_the_depth_axis_to_the_features() -> None:
    with torch.device("meta"):
        projection = Conv2d.Config()
        projection.channels_in = 3
        # posterior_prediction squeezes the projection's one logit channel.
        projection.channels_out = 1
        projection.kernel_size = 1
        projection.dtype = torch.bfloat16
        affine = Linear.Config()
        affine.channels_in = 3
        # posterior_prediction reshapes one mismatch value per row.
        affine.channels_out = 1
        affine.dtype = torch.bfloat16
        head = Sequential.Config()
        head.elements = [affine]
        features = torch.empty(2, 3, 4, 5, dtype=torch.bfloat16)
        logits, mismatch = projection.make(), head.make()
    prediction, extra = posterior_prediction(
        features,
        projection=logits,
        depth_axis=torch.linspace(-1, 1, 5),
        mismatch_head=mismatch,
    )
    assert prediction.shape == (2, 4)
    assert prediction.dtype == torch.bfloat16
    assert prediction.device.type == "meta"
    assert extra["unet_GR_RMSE_pred"].shape == (2, 4)


def test_checkpoint_without_classifier_keys_loads(tmp_path: Path) -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (2, 3)
    config.network.blocks_per_stage = (1, 1)
    raw = config.copy_tree().finalize().network.make()
    with torch.no_grad():
        for index, parameter in enumerate(raw.parameters()):
            parameter.fill_(index / 100)
    state = {
        name.replace("stem.conv.", "stem.0.")
        .replace("stem.norm.", "stem.1.")
        .replace(".mlp.up_proj.", ".mlp.fc1.")
        .replace(".mlp.down_proj.", ".mlp.fc2."): value.contiguous()
        for name, value in raw.state_dict().items()
    }
    config.checkpoint = tmp_path / "weights.safetensors"
    save_file(state, str(config.checkpoint))
    loaded = config.make()
    expected = raw.stages[0].state_dict()["blocks.0.conv_dw.weight"]
    assert torch.equal(
        loaded.stages[0].state_dict()["blocks.0.conv_dw.weight"],
        expected,
    )


def test_converted_norms_stay_on_their_layer_norm_s_device() -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (4, 5)
    config.network.blocks_per_stage = (1, 1)
    stage = config.network.stage
    assert isinstance(stage, ConvNeXtStage.Config)
    assert isinstance(stage.block, ConvNeXtBlock.Config)
    norm = stage.block.norm = LayerNorm.Config()
    norm.elementwise_affine = True
    norm.device = "meta"
    converted = [
        module.bn.weight.device.type
        for module in config.make().stages.modules()
        if isinstance(module, ImageNorm) and module.channels_last
    ]
    assert converted == ["meta", "meta"]


def test_backbone_declares_source_children_before_finalization() -> None:
    config = Backbone.Config()
    assert isinstance(config.network.stem.conv, Conv2d.Config)
    assert isinstance(config.network.stage, ConvNeXtStage.Config)
    assert isinstance(config.network.stage.downsample, Sequential.Config)
    assert isinstance(config.network.stage.downsample.elements, list)
    assert isinstance(config.network.stage.downsample.elements[1], Conv2d.Config)
    assert isinstance(config.network.stage.block, ConvNeXtBlock.Config)
    assert isinstance(config.network.stage.block.conv_dw, Conv2d.Config)
    assert isinstance(config.network.stage.block.mlp, SwiGLU.Config)


def test_feedforward_preserves_injected_affine_bias_and_precision() -> None:
    config = backbone_mlp(channels_in=3, channels_out=5)
    assert isinstance(config.up_proj, Linear.Config)
    assert isinstance(config.down_proj, Linear.Config)
    config.up_proj.bias = config.down_proj.bias = False
    config.up_proj.dtype = config.down_proj.dtype = torch.float64
    layer = config.make()
    assert layer.up_proj.bias is None
    assert layer.down_proj.bias is None
    assert layer.up_proj.weight.dtype == torch.float64
    assert layer.down_proj.weight.dtype == torch.float64
    value = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    assert cost(config, value).params == sum(p.numel() for p in layer.parameters())
    assert_forward_placed(layer, value)


def test_backbone_normalization_conversion_preserves_configured_precision() -> None:
    config = Backbone.Config()
    config.network.channels_hidden = (4, 5)
    config.network.blocks_per_stage = (1, 1)
    stage = config.network.stage
    assert isinstance(stage, ConvNeXtStage.Config)
    assert isinstance(stage.downsample, Sequential.Config)
    assert isinstance(stage.downsample.elements, list)
    stage.downsample.elements[0] = LayerNorm2d.Config(dtype=torch.float64, device="cpu")
    assert isinstance(stage.block, ConvNeXtBlock.Config)
    stage.block.norm = LayerNorm.Config(
        elementwise_affine=True,
        dtype=torch.float64,
        device="cpu",
    )
    for module in config.finalized().make().stages.modules():
        if isinstance(module, ImageNorm):
            assert module.bn.weight.dtype == torch.float64
            assert module.bn.weight.device.type == "cpu"
            assert module.bn.running_mean is not None
            assert module.bn.running_mean.dtype == torch.float64


@pytest.fixture(autouse=True)
def native_cpu_convolutions() -> Generator[None]:
    """Count complete CPU adjoints through Torch's portable convolution kernels."""
    # Keep strided-stem cost witnesses on the portable CPU convolution path.
    with portable_half_precision():
        yield


@pytest.mark.parametrize(
    "config",
    [
        backbone_mlp(),
        ConvNormAct.Config(),
        ResidualBlock.Config(skip=Conv2d.Config(kernel_size=1)),
        ConcatUp.Config(channels_skip=2),
        PosteriorUNet.Config(channels_hidden=(2, 3, 4, 5)),
    ],
)
@pytest.mark.parametrize(("channels_in", "channels_out"), [(3, -1), (-1, 5), (3, 7)])
def test_projection_configs_infer_only_missing_boundary_widths(
    config: Fig[object],
    channels_in: int,
    channels_out: int,
) -> None:
    copied: object = config.copy_tree()
    assert isinstance(copied, ChannelsInOutConfig)
    copied.channels_in, copied.channels_out = channels_in, channels_out
    resolved = copied.finalize()
    assert resolved.channels_in == (channels_out if channels_in == -1 else channels_in)
    assert resolved.channels_out == (
        channels_in if channels_out == -1 else channels_out
    )


@pytest.mark.parametrize(("channels_in", "channels_out"), [(3, -1), (-1, 3)])
def test_image_normalization_infers_either_width(
    channels_in: int,
    channels_out: int,
) -> None:
    resolved = ImageNorm.Config(
        channels_in=channels_in,
        channels_out=channels_out,
    ).finalize()
    assert resolved.channels_in == resolved.channels_out == resolved.bn.channels_in == 3


def test_image_normalization_rejects_an_explicit_width_change() -> None:
    with pytest.raises(ValueError, match="must equal"):
        ImageNorm.Config(channels_in=3, channels_out=5).make()


def test_injected_residual_projection_inherits_both_boundary_widths() -> None:
    config = ResidualBlock.Config(channels_in=3, channels_out=5)
    config.skip = Conv2d.Config(kernel_size=1)
    resolved = config.copy_tree().finalize()
    assert isinstance(resolved.skip, Conv2d.Config)
    assert resolved.skip.channels_in == 3
    assert resolved.skip.channels_out == 5
    block = config.make().eval()
    assert block(torch.randn(2, 3, 4, 7)).shape == (2, 5, 4, 7)


@pytest.mark.parametrize("grid", [(5, 7), (6, 8), (7, 11)])
@pytest.mark.parametrize("kernel", [(2, 4), (3, 2)])
@pytest.mark.parametrize("stride", [(3, 5), (2, 3)])
@pytest.mark.parametrize("padding", [0, 1])
@pytest.mark.parametrize("ceil", [False, True])
def test_pool_geometry_matches_torch_partial_and_padded_windows(
    grid: tuple[int, int],
    kernel: tuple[int, int],
    stride: tuple[int, int],
    padding: int,
    ceil: bool,
) -> None:
    pool = AvgPool2d.Config(
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        ceil_mode=ceil,
    )
    actual = pool.make()(torch.randn(2, 3, *grid))
    assert pool.output_grid(grid) == actual.shape[-2:]


def test_pool_geometry_rejects_a_missing_spatial_axis() -> None:
    with pytest.raises(ValueError, match="two spatial axes"):
        AvgPool2d.Config(kernel_size=(2, 4)).output_grid((5,))


@pytest.mark.parametrize("heads", [False, True])
def test_complete_model_and_unet_trace_and_place_their_forward(heads: bool) -> None:
    finalized = tiny_model_config(dropout=0).copy_tree().finalize()
    chosen = finalized if heads else finalized.unet
    value = torch.randn(2, 3, 16, 32, requires_grad=True)
    module = chosen.make()
    assert cost(chosen, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value, _all_outputs)


def test_whole_fresh_constructor_and_rng() -> None:
    # The nexus family keeps each decoder site's own dropout.
    config = tiny_model_config(dropout=-1)
    torch.manual_seed(27)
    random.seed(31)
    with host_agnostic_numerics():
        model = config.make()
        actual = {name: value.clone() for name, value in model.state_dict().items()}
        actual.update(
            {f"buffer/{name}": value.clone() for name, value in model.named_buffers()},
        )
        actual["rng/torch"] = torch.get_rng_state()
        actual["rng/python/version"] = torch.tensor(random.getstate()[0])
        actual["rng/python/keys"] = torch.tensor(
            random.getstate()[1],
            dtype=torch.int64,
        )
    assert_tensor_golden(_CWD / "testdata" / "constructor.pt", actual)


@pytest.mark.parametrize("dropout", [0.0, 0.05])
def test_tiny_model_keeps_every_stage_and_the_posterior_mean(dropout: float) -> None:
    config = tiny_model_config(dropout=dropout)
    with host_agnostic_numerics():
        model = config.make()
        assert sum(parameter.numel() for parameter in model.parameters()) == 1_121
        assert isinstance(model.get_submodule("proj_out"), Conv2d)
        assert isinstance(model.get_submodule("unet_gr_rmse_head.0"), Linear)
        assert isinstance(model.get_submodule("unet.stem.bn2"), BatchNorm2d)
        # The train-step records fix this complete two-well geometry.
        value = (torch.arange(2 * 3 * 16 * 32).reshape(2, 3, 16, 32) % 17).float() / 19
        prediction, extra = model(value)
        assert prediction.shape == (2, 16)
        assert extra["alignment_logits"].shape == (2, 16, 32)
        assert extra["unet_GR_RMSE_pred"].shape == prediction.shape
        assert extra["regression_logits"] is extra["alignment_logits"]
        assert config.target_stats is not None
        mean, std = config.target_stats
        axis = (torch.linspace(-100 + 100 / 32, 100 - 100 / 32, 32) - mean) / std
        # SequenceModel.forward broadcasts the fixed typewell axis across wells/rows.
        assert torch.equal(
            prediction,
            (extra["alignment_logits"].softmax(-1) * axis.reshape(1, 1, -1)).sum(-1),
        )
        prediction.sum().backward()
        assert model.get_parameter("proj_out.weight").grad is not None


def test_supplied_auxiliary_head_inherits_model_boundaries() -> None:
    config = SequenceModel.Config()
    config.channels_hidden = 4
    config.unet_gr_rmse_head.elements = [Linear.Config(channels_out=1)]
    head = config.finalized().unet_gr_rmse_head
    assert head.channels_in == 4
    assert head.channels_out == 1
    assert head.make()(torch.randn(6, 4)).shape == (6, 1)


def test_child_architecture_is_the_single_model_owner() -> None:
    config = SequenceModel.Config()
    config.unet.channels_hidden = (4, 5)
    config.unet.up_blocks = [ConcatUp.Config()]
    config.unet.backbone.network.blocks_per_stage = (1, 1)
    stage = config.unet.backbone.network.stage
    assert isinstance(stage, ConvNeXtStage.Config)
    assert isinstance(stage.block, ConvNeXtBlock.Config)
    stage.block.conv_dw.kernel_size = 3
    stage.block.conv_dw.padding = 1
    resolved = config.finalized()
    assert resolved.unet.channels_hidden == (4, 5)
    assert resolved.unet.backbone.network.blocks_per_stage == (1, 1)
    assert isinstance(resolved.unet.backbone.network.stage, list)
    for child in resolved.unet.backbone.network.stage:
        assert isinstance(child.block, list)
        assert child.block[0].conv_dw.kernel_size == 3


@pytest.mark.parametrize("stride", [1, 2])
def test_supplied_decoder_inherits_boundaries_and_traces(stride: int) -> None:
    config = PosteriorUNet.Config(channels_in=3, channels_out=4)
    config.channels_hidden = (4, 5)
    config.backbone.network.blocks_per_stage = (1, 1)
    up = ConcatUp.Config()
    up.proj.stride = stride
    up.proj.padding = 0
    config.up_blocks = [up]
    resolved = config.finalized()
    assert resolved.up_blocks[0].channels_in == 5
    assert resolved.up_blocks[0].channels_skip == 4
    assert resolved.up_blocks[0].channels_out == 4
    assert resolved.up_blocks[0].proj.stride == stride
    value = torch.randn(2, 3, 6, 20, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


@pytest.mark.parametrize("stride", [1, 2])
def test_unet_traces_from_the_executed_stem_grid(stride: int) -> None:
    config = PosteriorUNet.Config(channels_in=3, channels_out=4)
    config.channels_hidden = (4, 5)
    config.up_blocks = [ConcatUp.Config()]
    config.backbone.network.blocks_per_stage = (1, 1)
    config.stem.conv1.conv.stride = stride
    config.stem.conv1.conv.padding = 1
    config.stem.skip = Conv2d.Config(kernel_size=1, stride=stride, padding=0)
    value = torch.randn(2, 3, 12, 40, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value)


@pytest.mark.parametrize("stem_stride", [1, 2])
@pytest.mark.parametrize("alignment_stride", [1, 2])
def test_model_traces_with_independent_alignment_and_auxiliary_grids(
    stem_stride: int,
    alignment_stride: int,
) -> None:
    config = tiny_model_config(dropout=0)
    config.unet.channels_hidden = (4, 5)
    config.unet.up_blocks = [ConcatUp.Config()]
    config.unet.backbone.network.blocks_per_stage = (1, 1)
    config.unet.stem.conv1.conv.stride = stem_stride
    config.unet.stem.conv1.conv.padding = 0
    config.unet.stem.skip = Conv2d.Config(kernel_size=1, stride=stem_stride, padding=0)
    config.proj_out.stride = alignment_stride
    config.proj_out.padding = 0
    config.reference_columns = 32 // stem_stride // alignment_stride
    value = torch.randn(2, 3, 16, 32, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value, _all_outputs)


@pytest.mark.parametrize("nested", [False, True])
def test_auxiliary_head_traces_nested_running_state(nested: bool) -> None:
    config = tiny_model_config(dropout=0)
    config.unet.channels_hidden = (5,)
    config.unet.backbone.network.blocks_per_stage = (1,)
    config.unet.up_blocks = []
    config.reference_columns = 6
    config.unet_gr_rmse_head.elements = [
        Linear.Config(channels_out=4),
        BatchNorm.Config(elementwise_affine=True),
        Activation.Config(),
        Linear.Config(channels_in=4, channels_out=1),
    ]
    if nested:
        config.unet_gr_rmse_head.elements = [
            Sequential.Config(elements=config.unet_gr_rmse_head.elements),
        ]
    value = torch.randn(2, 3, 4, 6, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, value, _all_outputs)


def _all_outputs(module: torch.nn.Module, value: torch.Tensor) -> torch.Tensor:
    if isinstance(module, PosteriorUNet):
        return module(value)
    assert isinstance(module, SequenceModel)
    prediction, extra = module(value)
    return (
        prediction.sum()
        + extra["alignment_logits"].sum()
        + extra["unet_GR_RMSE_pred"].sum()
    )


def test_legacy_alignment_head_keys_load_through_the_output_projection() -> None:
    model = tiny_model_config(dropout=0).make()
    state = model.state_dict()
    legacy = {
        name.replace("proj_out.", "alignment_head."): value
        for name, value in state.items()
    }
    assert "alignment_head.weight" in legacy
    legacy["alignment_head.weight"] = torch.full_like(state["proj_out.weight"], 0.5)
    model.load_state_dict(legacy, strict=True)
    assert torch.equal(model.proj_out.weight, legacy["alignment_head.weight"])


def test_model_level_decoder_values_reach_every_site_only_when_declared() -> None:
    config = tiny_model_config(dropout=-1)
    config.kernel_size = -1
    resolved = config.finalized()
    blocks = [
        resolved.unet.stem,
        resolved.unet.full_up_block.block,
        resolved.unet.out,
        *(up.block for up in resolved.unet.up_blocks),
    ]
    assert len(blocks) == 6
    for block in blocks:
        assert block.conv1.conv.kernel_size == 3
        assert block.drop.p == 0.0
    config.kernel_size = 1
    config.dropout = 0.25
    resolved = config.finalized()
    blocks = [
        resolved.unet.stem,
        resolved.unet.full_up_block.block,
        resolved.unet.out,
        *(up.block for up in resolved.unet.up_blocks),
    ]
    for block in blocks:
        assert block.conv1.conv.kernel_size == block.conv2.kernel_size == 1
        assert block.drop.p == 0.25
        assert block.conv1.drop.p == 0.25
    head = resolved.unet_gr_rmse_head.elements
    assert isinstance(head, list)
    assert isinstance(head[3], Dropout.Config)
    assert head[3].p == 0.25


def test_zero_dropout_reaches_decoder_sites_and_a_zero_kernel_keeps_theirs() -> None:
    config = tiny_model_config(dropout=0.0)
    config.kernel_size = 0
    config.unet.stem.drop.p = config.unet.stem.conv1.drop.p = 0.3
    stem = config.finalized().unet.stem
    assert stem.drop.p == stem.conv1.drop.p == 0.0
    assert stem.conv1.conv.kernel_size == stem.conv2.kernel_size == 3


def test_unet_requires_one_decoder_block_per_skip_resolution() -> None:
    config = PosteriorUNet.Config(channels_in=3, channels_out=4)
    config.channels_hidden = (4, 5)
    config.backbone.network.blocks_per_stage = (1, 1)
    with pytest.raises(
        ValueError,
        match=r"^The U-Net requires one decoder block per skip resolution\.$",
    ):
        config.finalized().make()


def test_channel_layout_belongs_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    layouts: list[torch.memory_format] = []

    def record(
        self: nn.Module,
        *args: object,
        **kwargs: torch.memory_format,
    ) -> nn.Module:
        del args
        layouts.append(kwargs["memory_format"])
        return self

    monkeypatch.setattr(nn.Module, "to", record)
    for channels_last in (True, False):
        config = tiny_model_config(dropout=0)
        config.channels_last = channels_last
        model = config.make()
        model.format_backbone(torch.device("cpu"))
        model.format_backbone(torch.device("cuda"))
    assert layouts == [torch.channels_last]


def test_base_posterior_requires_features_and_has_no_backbone_layout() -> None:
    model = DepthPosterior()
    with pytest.raises(NotImplementedError):
        model.features(torch.zeros(2, 3, 4, 5))
    with pytest.raises(NotImplementedError):
        model(torch.zeros(2, 3, 4, 5))
    assert model.format_backbone(torch.device("cpu")) is None


def test_model_requires_its_reference_geometry_and_target_statistics() -> None:
    config = tiny_model_config(dropout=0)
    config.target_stats = None
    with pytest.raises(
        ValueError,
        match=r"^The model requires its target statistics\.$",
    ):
        config.make()
    config = tiny_model_config(dropout=0)
    config.reference_columns = -1
    with pytest.raises(
        ValueError,
        match=r"^The model requires its reference window geometry\.$",
    ):
        config.make()
    config = tiny_model_config(dropout=0)
    config.reference_window = -1.0
    with pytest.raises(ValueError, match="reference window geometry"):
        config.make()


def test_zero_reference_window_is_a_valid_flat_axis() -> None:
    config = tiny_model_config(dropout=0)
    config.reference_window = 0.0
    assert config.target_stats is not None
    mean, std = config.target_stats
    model = config.make()
    assert model.config.reference_window == 0.0
    assert torch.equal(
        model.typewell_tvt_axis,
        torch.full((config.reference_columns,), -mean / std),
    )


def test_typewell_axis_is_float32_on_cpu_whatever_the_construction_context() -> None:
    config = tiny_model_config(dropout=0)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.device("meta"):
            model = config.make()
    finally:
        torch.set_default_dtype(default)
    assert model.typewell_tvt_axis.dtype == torch.float32
    assert model.typewell_tvt_axis.device.type == "cpu"
    assert "typewell_tvt_axis" not in model.state_dict()
    assert "typewell_tvt_axis_raw" not in model.state_dict()


def test_axis_buffers_are_registered_non_persistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register = nn.Module.register_buffer
    seen: dict[str, object] = {}

    def record(
        module: nn.Module,
        name: str,
        tensor: torch.Tensor | None,
        persistent: bool = True,
    ) -> None:
        seen[name] = persistent
        register(module, name, tensor, persistent)

    monkeypatch.setattr(nn.Module, "register_buffer", record)
    tiny_model_config(dropout=0).make()
    assert seen["typewell_tvt_axis_raw"] is False
    assert seen["typewell_tvt_axis"] is False


@pytest.mark.parametrize("channels_last", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_channels_last_storage_applies_only_to_cuda_models_that_ask_for_it(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    channels_last: bool,
) -> None:
    config = tiny_model_config(dropout=0)
    config.channels_last = channels_last
    model = config.make()
    calls: list[object] = []

    def record(*, memory_format: torch.memory_format) -> nn.Module:
        calls.append(memory_format)
        return model.unet

    monkeypatch.setattr(model.unet, "to", record)
    model.format_backbone(torch.device(device))
    assert calls == (
        [torch.channels_last] if device == "cuda" and channels_last else []
    )


def test_a_single_linear_head_is_widened_like_the_first_of_a_list() -> None:
    config = SequenceModel.Config(channels_hidden=3)
    config.unet_gr_rmse_head = Sequential.Config(elements=Linear.Config())
    finalize_heads(config)
    head = config.unet_gr_rmse_head.elements
    assert isinstance(head, Linear.Config)
    assert head.channels_out == 6


def test_an_empty_head_is_sized_without_a_first_element() -> None:
    config = SequenceModel.Config(channels_hidden=3, dropout=0.5)
    config.unet_gr_rmse_head = Sequential.Config(elements=[])
    finalize_heads(config)
    assert config.unet_gr_rmse_head.channels_in == 3


def test_zero_dropout_reaches_every_head_dropout() -> None:
    config = SequenceModel.Config(dropout=0.0)
    config.unet_gr_rmse_head = mismatch_head()
    elements = config.unet_gr_rmse_head.elements
    assert isinstance(elements, list)
    drop = next(e for e in elements if isinstance(e, Dropout.Config))
    drop.p = 0.3
    finalize_heads(config)
    assert drop.p == 0.0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
