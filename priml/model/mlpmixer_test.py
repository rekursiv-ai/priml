"""Tests for mlpmixer module."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, cast, override

import re

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.custom_types import DepthIndex
from priml.model.mlpmixer import MLPMixerBlock
from priml.model.norm import RMSNorm
from priml.model.swiglu import SwiGLU
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_mlp_mixer_block_prenorm():
    m = MLPMixerBlock.Config(channels_in=64, seq_len=8, prenorm=True).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_mlp_mixer_block_postnorm():
    m = MLPMixerBlock.Config(channels_in=64, seq_len=8, prenorm=False).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_mlp_mixer_block_reset():
    m = MLPMixerBlock.Config(channels_in=64, seq_len=8).make()
    m.reset_parameters()


def test_mlp_mixer_forward_accepts_messages_and_rejects_positional_extras():
    m = MLPMixerBlock.Config(channels_in=64, seq_len=8).make()
    x = torch.randn(2, 8, 64)
    assert m(x, key="val").shape == (2, 8, 64)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_mlp_mixer_block_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="mlp_mixer_block",
        config=MLPMixerBlock.Config(channels_in=4, seq_len=2),
    )


def test_mlp_mixer_block_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="mlp_mixer_block",
        build_module=lambda: MLPMixerBlock.Config(
            channels_in=4,
            seq_len=3,
            token_mixer=SwiGLU.Config(channels_hidden=4, round_to=1),
            channel_mixer=SwiGLU.Config(channels_hidden=4, round_to=1),
        ).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_mlp_mixer_block_traces_and_places_its_forward() -> None:
    config = MLPMixerBlock.Config(
        channels_in=4,
        seq_len=2,
        token_mixer=SwiGLU.Config(channels_hidden=3, round_to=1),
        channel_mixer=SwiGLU.Config(channels_hidden=5, round_to=1),
        norm_token=RMSNorm.Config(elementwise_affine=True),
    )
    x = torch.randn(3, 2, 4, requires_grad=True)
    module = config.make()
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())


class _Probe(nn.Module):
    """A child that infers nothing; it records the widths a parent pushes."""

    class Config(Fig["_Probe"]):
        channels_in: int = -1
        """Width a parent pushes in."""

        channels_out: int = -1
        """Width a parent pushes out."""

        depth_index: DepthIndex = ()
        """Stack position a parent pushes down."""

    def reset_parameters(self) -> None:
        pass

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return x


def test_mlp_mixer_block_keeps_its_depth_index() -> None:
    config = MLPMixerBlock.Config()
    config.channels_in = 4
    config.seq_len = 2
    config.depth_index = ((1, 3),)
    assert config.make().depth_index == ((1, 3),)


def test_mlp_mixer_finalize_sizes_token_children_by_tokens_and_the_rest_by_width() -> (
    None
):
    config = MLPMixerBlock.Config()
    config.channels_in = 4
    config.seq_len = 2
    config.depth_index = ((1, 3),)
    token = config.token_mixer = _Probe.Config()
    channel = config.channel_mixer = _Probe.Config()
    norm_token = config.norm_token = _Probe.Config()
    norm_channel = config.norm_channel = _Probe.Config()
    config.finalize()
    assert (token.channels_in, token.channels_out) == (2, 2)
    assert (norm_token.channels_in, norm_token.channels_out) == (2, -1)
    assert (channel.channels_in, channel.channels_out) == (4, 4)
    assert (norm_channel.channels_in, norm_channel.channels_out) == (4, 4)
    assert token.depth_index == channel.depth_index == ((1, 3),)
    assert norm_token.depth_index == norm_channel.depth_index == ()


@pytest.mark.parametrize(
    ("slot", "name", "protocol", "value"),
    [
        ("token_mixer", "channels_in", "ChannelsIn", 2),
        ("token_mixer", "channels_out", "ChannelsOut", 2),
        ("token_mixer", "depth_index", "HasDepthIndex", ((1, 3),)),
        ("norm_token", "channels_in", "ChannelsIn", 2),
        ("channel_mixer", "channels_in", "ChannelsIn", 4),
        ("channel_mixer", "channels_out", "ChannelsOut", 4),
        ("channel_mixer", "depth_index", "HasDepthIndex", ((1, 3),)),
    ],
)
def test_mlp_mixer_finalize_rejects_a_child_whose_declared_field_is_unset(
    slot: str,
    name: str,
    protocol: str,
    value: object,
) -> None:
    config = MLPMixerBlock.Config()
    config.channels_in = 4
    config.seq_len = 2
    config.depth_index = ((1, 3),)
    child = _Probe.Config()
    if name == "channels_in":
        del child.channels_in
    elif name == "channels_out":
        del child.channels_out
    else:
        del child.depth_index
    if slot == "token_mixer":
        config.token_mixer = child
    elif slot == "norm_token":
        config.norm_token = child
    else:
        config.channel_mixer = child
    message = (
        f" satisfies {protocol} but has no attribute {name!r}; "
        f"cannot propagate value {value!r}."
    )
    with pytest.raises(AttributeError, match=re.escape(message) + "$"):
        config.finalize()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
