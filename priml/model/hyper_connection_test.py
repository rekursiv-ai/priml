"""Hyper-connection mixers and blocks: Qwen4's arithmetic over stacked streams."""

from __future__ import annotations

from typing import Final, override

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.hyper_connection import HyperConnectionBlock, HyperConnectionMixer
from priml.model.linear import Linear
from priml.model.norm import GroupedCenteredRMSNorm
from priml.testing.bfb import fill_parameters


CHANNELS: Final = 3
"""One stream's width."""

STREAMS: Final = 2
"""Stacked streams."""

RANK: Final = 5
"""The mixer's low rank."""


def test_mixer_mixes_normalized_streams_and_weighs_the_write_back() -> None:
    mixer = _mixer().make()
    fill_parameters(mixer, std=0.5)
    x = weyl_randn(4 * STREAMS * CHANNELS).reshape(4, STREAMS * CHANNELS)
    mixed, inject = mixer.mix(x)
    normed = mixer.norm(x)
    weights = torch.sigmoid(
        mixer.proj_up(functional.silu(mixer.proj_down(normed) / STREAMS)),
    ).unflatten(-1, (STREAMS, CHANNELS))
    expected = (weights * normed.unflatten(-1, (STREAMS, CHANNELS))).mean(dim=-2)
    assert mixer.proj_inject is not None
    assert torch.equal(mixed, expected)
    assert inject is not None
    assert torch.equal(inject, 2 * torch.sigmoid(mixer.proj_inject(normed) / STREAMS))
    assert torch.equal(mixer(x), mixed)


def test_a_last_mixer_writes_nothing_back() -> None:
    config = _mixer()
    config.proj_inject = None
    mixer = config.make()
    mixed, inject = mixer.mix(torch.ones(4, STREAMS * CHANNELS))
    assert inject is None
    assert mixed.shape == (4, CHANNELS)


def test_a_block_refuses_a_mixer_that_cannot_write_back() -> None:
    config = _block()
    config.mix_ffn.proj_inject = None
    with pytest.raises(ValueError, match="each need a proj_inject"):
        config.make()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_a_block_adds_each_sublayer_to_every_stream_by_its_weight(
    checkpoint: bool,
) -> None:
    config = _block()
    config.checkpoint = checkpoint
    block = config.make()
    fill_parameters(block, std=0.5)
    x = weyl_randn(4 * STREAMS * CHANNELS).reshape(4, STREAMS * CHANNELS)
    x.requires_grad_(True)
    expected = x + 1
    for mixer, layer in ((block.mix_attn, block.attn), (block.mix_ffn, block.ffn)):
        mixed, inject = mixer.mix(expected)
        assert inject is not None
        output = layer(mixed)
        expected = expected + (output.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    actual = block(x)
    assert torch.equal(actual, expected)
    (gradient,) = torch.autograd.grad(actual.sum(), x)
    (reference,) = torch.autograd.grad(expected.sum(), x)
    assert torch.equal(gradient, reference)


def test_a_block_pushes_streams_widths_and_depth_into_its_parts() -> None:
    config = _block()
    config.num_streams = 3
    config.depth_index = ((1, 4),)
    config = config.copy_tree().finalize()
    assert config.mix_attn.num_streams == config.mix_ffn.num_streams == 3
    assert isinstance(config.ple, _AddOne.Config)
    assert config.ple.num_streams == 3
    assert config.ple.channels_in == CHANNELS
    assert isinstance(config.attn, Linear.Config)
    assert config.attn.channels_out == CHANNELS
    assert config.attn.depth_index == ((1, 4),)


def test_reset_parameters_resets_every_part() -> None:
    block = _block().make()
    fill_parameters(block, std=0.5)
    block.reset_parameters()
    for mixer in (block.mix_attn, block.mix_ffn):
        assert isinstance(mixer.norm, GroupedCenteredRMSNorm)
        assert not mixer.norm.weight.any()
    assert isinstance(block.ple, _AddOne)
    assert block.ple.resets == 1


class _AddOne(nn.Module):
    """A per-layer addition of one to every stream channel."""

    class Config(Fig["_AddOne"], kw_only=False):
        channels_in: int = -1
        """One stream's width."""

        num_streams: int = -1
        """Streams written to."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.resets = 0

    def reset_parameters(self) -> None:
        self.resets += 1

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return torch.ones_like(x)


def _mixer() -> HyperConnectionMixer.Config:
    config = HyperConnectionMixer.Config(CHANNELS)
    config.num_streams = STREAMS
    config.rank = RANK
    return config


def _block() -> HyperConnectionBlock.Config:
    config = HyperConnectionBlock.Config(CHANNELS)
    config.num_streams = STREAMS
    config.mix_attn.rank = config.mix_ffn.rank = RANK
    config.ple = _AddOne.Config()
    return config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
