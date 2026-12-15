"""Tests for the CIFAR-10 networks."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from configgle import InlineConfig, Makeable
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.cifar10.model import (
    ConvBlock,
    ResidualBlock,
    ResNet,
    ScaledLinear,
    SpeedNet,
    _activation,
)
from priml.cost import cost
from priml.math.probability import weyl_randint, weyl_randn
from priml.model.init import dirac
from priml.model.swiglu import relu, silu
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent


def tiny_resnet() -> ResNet.Config:
    """Return the smallest ResNet that still exercises every code path."""
    config = ResNet.Config(channels_in=3, channels_out=2)
    config.channels_hidden = (2, 4)
    config.blocks_per_stage = 1
    return config


def tiny_speednet() -> SpeedNet.Config:
    """Return the smallest SpeedNet that still exercises every code path."""
    config = SpeedNet.Config(channels_in=3, channels_out=2)
    config.channels_hidden = (4,)
    block = config.block = ConvBlock.Config()
    block.num_convs = 1
    return config


def test_activation_builds_makeable_config() -> None:
    activation = _activation(InlineConfig(torch.nn.PReLU))
    assert isinstance(activation, torch.nn.PReLU)


def test_activation_returns_plain_callable_by_identity() -> None:
    assert _activation(torch.relu) is torch.relu


def test_resnet_forward_shape() -> None:
    model = tiny_resnet().make()
    assert model(torch.randn(2, 3, 4, 5)).shape == (2, 2)


def test_resnet_downsamples_once_per_stage_after_the_first() -> None:
    config = tiny_resnet()
    config.channels_hidden = (2, 3, 4)
    model = config.make()
    x = model.stem(torch.randn(2, 3, 31, 32))
    for stage in model.stages:
        x = cast(Tensor, stage(x))
    # Three stages, the first at full resolution: 32 -> 32 -> 16 -> 8.
    assert x.shape[-1] == 8


def test_resnet_residual_path_is_identity_when_shape_is_preserved() -> None:
    config = tiny_resnet()
    config.channels_hidden = (2,)
    block = config.make().stages[0]
    assert isinstance(block, ResidualBlock)
    assert isinstance(block.shortcut, torch.nn.Identity)


def test_resnet_rejects_empty_channels_hidden() -> None:
    config = tiny_resnet()
    config.channels_hidden = ()
    with pytest.raises(ValueError, match="at least one stage"):
        _ = config.make()


def test_resnet_rejects_zero_blocks() -> None:
    config = tiny_resnet()
    config.blocks_per_stage = 0
    with pytest.raises(ValueError, match="blocks_per_stage must be positive"):
        _ = config.make()


def test_speednet_forward_shape() -> None:
    model = tiny_speednet().make()
    model.init_whiten(torch.randn(6, 3, 7, 8))
    assert model(torch.randn(2, 3, 7, 8)).shape == (2, 2)


def test_speednet_whitening_weights_are_frozen() -> None:
    model = tiny_speednet().make()
    assert not model.whiten.weight.requires_grad


def test_speednet_forwards_the_injected_pca_decomposition() -> None:
    model = tiny_speednet().make()
    decomposed: list[Tensor] = []

    def decompose(centered: Tensor) -> tuple[Tensor, Tensor]:
        decomposed.append(centered)
        width = centered.shape[1]
        return torch.ones(width), torch.eye(width)

    model.init_whiten(torch.randn(2, 3, 7, 8), decompose=decompose)

    assert [matrix.shape for matrix in decomposed] == [(2 * 6 * 7, 12)]
    scale = torch.rsqrt(torch.tensor(1.0 + 5e-4))
    # SpeedNet's whitening kernel is the production 2x2 image kernel.
    expected = scale * torch.eye(12).reshape(12, 3, 2, 2)
    assert torch.equal(model.whiten.weight[:12], expected)


def test_speednet_whitening_is_rank_doubled() -> None:
    config = tiny_speednet()
    config.whiten_kernel = 2
    model = config.make()
    model.init_whiten(torch.randn(8, 3, 25, 26))
    kernel = model.whiten.weight.data
    half = kernel.shape[0] // 2
    # The layer emits each eigenvector and its negation, so a following
    # activation can respond to projections of either sign.
    assert torch.equal(kernel[:half], -kernel[half:])


def test_speednet_block_list_must_match_the_stage_count() -> None:
    config = tiny_speednet()
    config.block = [ConvBlock.Config(), ConvBlock.Config()]
    with pytest.raises(ValueError, match="block list must hold 1 configs"):
        _ = config.make()


def test_speednet_width_follows_channels_hidden() -> None:
    """The template is copied per stage, so each block gets its own width."""
    config = tiny_speednet()
    model = config.make()
    widths: list[int] = []
    for block in model.blocks:
        assert isinstance(block, ConvBlock)
        widths.append(block.convs[0].weight.shape[0])
    assert widths == list(config.channels_hidden)


def test_speednet_three_convs_add_a_residual() -> None:
    config = tiny_speednet()
    block = config.block = ConvBlock.Config()
    block.num_convs = 3
    model = config.make()
    model.init_whiten(torch.randn(6, 3, 7, 8))
    assert model(torch.randn(2, 3, 7, 8)).shape == (2, 2)


def test_speednet_two_convs_omit_the_residual() -> None:
    config = tiny_speednet()
    block = config.block = ConvBlock.Config()
    block.num_convs = 2
    model = config.make()
    model.init_whiten(torch.randn(6, 3, 7, 8))
    assert model(torch.randn(2, 3, 7, 8)).shape == (2, 2)


def test_speednet_rejects_invalid_num_convs() -> None:
    config = tiny_speednet()
    block = config.block = ConvBlock.Config()
    block.num_convs = 4
    with pytest.raises(ValueError, match="num_convs must be 1, 2, or 3"):
        _ = config.make()


def test_speednet_dirac_init_passes_input_through_each_block() -> None:
    config = tiny_speednet()
    config.channels_hidden = (2, 2, 2)
    config.init_conv = dirac
    model = config.make()
    block = model.blocks[1]
    assert isinstance(block, ConvBlock)
    # An identity kernel reproduces its input channel-for-channel, so a
    # freshly-initialized block is a no-op up to pooling and normalization.
    weight = block.convs[0].weight.data
    assert torch.equal(weight, torch.nn.init.dirac_(torch.empty_like(weight)))


def test_resnet_bfb() -> None:
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="resnet",
        build_module=tiny_resnet().make,
        build_input=lambda: weyl_randn(2, 3, 4, 5),
        seed=0,
    )


def test_speednet_bfb() -> None:
    # Whitening gives 6x7, the block pool gives 3x3, and the final 3x3 pool gives 1x1.
    # ``init_whiten`` is deliberately not called -- the harness overwrites every
    # parameter, the whitening kernel included, so the golden pins the forward
    # arithmetic rather than the PCA fit.
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="speednet",
        build_module=tiny_speednet().make,
        build_input=lambda: weyl_randint(0, 256, (2, 3, 7, 8), dtype=torch.uint8),
        seed=0,
        run=lambda module, image: cast(SpeedNet, module)(image.float()),
    )


@pytest.mark.parametrize(
    ("build", "shape"),
    [
        (partial(ScaledLinear.Config, channels_in=6, channels_out=4), (3, 6)),
        (
            partial(ResidualBlock.Config, channels_in=4, channels_out=6, stride=2),
            (2, 4, 6, 8),
        ),
        (partial(ResidualBlock.Config, channels_in=5, channels_out=5), (2, 5, 3, 4)),
        (
            partial(ConvBlock.Config, channels_in=4, channels_out=6, num_convs=3),
            (2, 4, 6, 8),
        ),
        (tiny_resnet, (2, 3, 6, 8)),
        (tiny_speednet, (2, 3, 7, 8)),
    ],
    ids=[
        "scaled_linear",
        "residual_strided",
        "residual_kept",
        "conv",
        "resnet",
        "speednet",
    ],
)
def test_module_traces_and_places_its_forward(
    build: Callable[[], Makeable[nn.Module]],
    shape: tuple[int, ...],
) -> None:
    config = build()
    media = torch.randn(shape, requires_grad=True)
    module = config.make()
    assert cost(config, media).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, media)


def test_speednet_head_refuses_a_grid_that_pools_past_one_position() -> None:
    """13x14 whitens to 12x13, the block pools to 6x6, the last pool to 2x2."""
    with pytest.raises(RuntimeError, match="shapes cannot be multiplied"):
        tiny_speednet().make()(torch.randn(2, 3, 13, 14))


@pytest.mark.parametrize(("stride", "channels_out"), [(1, 6), (2, 4)])
def test_residual_block_projects_the_skip_when_either_shape_changes(
    stride: int,
    channels_out: int,
) -> None:
    config = ResidualBlock.Config()
    config.channels_in = 4
    config.channels_out = channels_out
    config.stride = stride
    config.norm_momentum = 0.3
    block = config.make()
    assert isinstance(block.shortcut, torch.nn.Conv2d)
    assert (block.norm1.momentum, block.norm2.momentum) == (0.3, 0.3)


def test_networks_push_their_activation_and_momentum_into_every_block() -> None:
    residual = tiny_resnet()
    residual.activation = silu
    residual.norm_momentum = 0.3
    residual.proj_out = ScaledLinear.Config()
    model = residual.make()
    assert isinstance(model.head, ScaledLinear)
    assert model.norm.momentum == 0.3
    blocks = [stage for stage in model.stages if isinstance(stage, ResidualBlock)]
    assert len(blocks) == 2
    for block in blocks:
        assert block.act is silu
        assert block.norm1.momentum == 0.3
    speed = tiny_speednet()
    speed.activation = relu
    speed.norm_momentum = 0.3
    (conv_block,) = speed.make().blocks
    assert isinstance(conv_block, ConvBlock)
    assert conv_block.act is relu
    (norm,) = conv_block.norms
    assert (norm.momentum, norm.eps) == (0.3, 1e-12)


def test_scaled_linear_keeps_an_explicit_scale_and_bias() -> None:
    config = ScaledLinear.Config()
    config.channels_in = 4
    config.channels_out = 5
    assert config.make().scale == 1 / 4
    assert config.make().bias is None
    config.scale = 0.5
    config.bias = True
    scaled = config.make()
    assert scaled.scale == 0.5
    assert scaled.bias is not None


def test_dirac_init_writes_only_the_square_slice_of_a_widening_conv() -> None:
    config = tiny_speednet()
    config.channels_hidden = (2, 4)
    config.init_conv = dirac
    block = config.make().blocks[1]
    assert isinstance(block, ConvBlock)
    weight = block.convs[0].weight.data
    assert weight.shape == (4, 2, 3, 3)
    square = torch.nn.init.dirac_(torch.empty_like(weight[:2]))
    assert torch.equal(weight[:2], square)
    # The two channels past the square keep their random draw.
    assert bool(weight[2].any())
    assert bool(weight[3].any())


def test_scaled_linear_fills_an_unset_width_from_the_other() -> None:
    out_only = ScaledLinear.Config(channels_out=5).finalize()
    in_only = ScaledLinear.Config(channels_in=7).finalize()
    assert (out_only.channels_in, out_only.channels_out) == (5, 5)
    assert (in_only.channels_in, in_only.channels_out) == (7, 7)


def test_resnet_wires_an_explicit_output_projection() -> None:
    config = tiny_resnet()
    config.proj_out = ScaledLinear.Config()
    finalized = config.finalize()
    assert isinstance(finalized.proj_out, ScaledLinear.Config)
    assert finalized.proj_out.channels_in == config.channels_hidden[-1]
    assert finalized.proj_out.channels_out == config.channels_out


def test_speednet_rejects_empty_channels_hidden() -> None:
    config = tiny_speednet()
    config.channels_hidden = ()
    with pytest.raises(ValueError, match="at least one block"):
        _ = config.make()


def test_resnet_takes_one_config_per_block_from_a_list() -> None:
    config = tiny_resnet()
    stages, per_stage = len(config.channels_hidden), config.blocks_per_stage
    config.block = [ResidualBlock.Config() for _ in range(stages * per_stage)]
    model = config.make()
    assert model(torch.randn(2, 3, 8, 10)).shape == (2, 2)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
