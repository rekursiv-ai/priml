"""Hyper-connection mixers and blocks: Qwen4's arithmetic over stacked streams."""

from __future__ import annotations

from typing import Final, cast, override

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.hyper_connection import (
    HyperConnectionBlock,
    HyperConnectionInjector,
    HyperConnectionMixer,
    StreamMixer,
)
from priml.model.linear import Linear
from priml.model.norm import GroupedCenteredRMSNorm
from priml.testing.bfb import fill_parameters
from priml.testing.golden import assert_pprint_golden


CHANNELS: Final = 3
"""One stream's width."""

STREAMS: Final = 2
"""Stacked streams."""

RANK: Final = 5
"""The mixer's low rank."""


def test_hyper_connection_mixer_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="hyper_connection_mixer",
        config=_injector(),
    )


def test_hyper_connection_block_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="hyper_connection_block",
        config=_block(),
    )


def test_mixer_mixes_normalized_streams_and_weighs_the_write_back() -> None:
    mixer = _injector().make()
    fill_parameters(mixer, std=0.5)
    x = weyl_randn(4 * STREAMS * CHANNELS).reshape(4, STREAMS * CHANNELS)
    mixed, inject = mixer.mix(x)
    normed = mixer.norm(x)
    weights = torch.sigmoid(
        mixer.proj_up(functional.silu(mixer.proj_down(normed) / STREAMS)),
    ).unflatten(-1, (STREAMS, CHANNELS))
    expected = (weights * normed.unflatten(-1, (STREAMS, CHANNELS))).mean(dim=-2)
    assert torch.equal(mixed, expected)
    assert torch.equal(inject, 2 * torch.sigmoid(mixer.proj_inject(normed) / STREAMS))
    assert torch.equal(mixer(x), mixed)


def test_a_last_mixer_mixes_alike_and_writes_nothing_back() -> None:
    writing = _injector().make()
    fill_parameters(writing, std=0.5)
    config = HyperConnectionMixer.Config(CHANNELS)
    config.num_streams = STREAMS
    config.rank = RANK
    last = config.make()
    state = writing.state_dict()
    del state["proj_inject.weight"]
    last.load_state_dict(state)
    x = weyl_randn(4 * STREAMS * CHANNELS).reshape(4, STREAMS * CHANNELS)
    assert torch.equal(last(x), writing(x))


def test_a_block_refuses_a_mixer_that_cannot_write_back() -> None:
    config = _block()
    # The slot's type refuses it first.
    config.mix_ffn = cast(Makeable[StreamMixer], HyperConnectionMixer.Config())
    with pytest.raises(AttributeError, match="no attribute 'mix'"):
        config.make()(torch.ones(4, STREAMS * CHANNELS))


def test_a_mixer_without_a_rank_takes_one_streams_width() -> None:
    config = HyperConnectionMixer.Config(CHANNELS)
    config.num_streams = STREAMS
    assert config.copy_tree().finalize().rank == CHANNELS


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
    assert isinstance(config.mix_attn, HyperConnectionInjector.Config)
    assert isinstance(config.mix_ffn, HyperConnectionInjector.Config)
    assert config.mix_attn.num_streams == config.mix_ffn.num_streams == 3
    assert isinstance(config.ple, _AddOne.Config)
    assert config.ple.num_streams == 3
    assert config.ple.channels_in == CHANNELS
    assert isinstance(config.attn, Linear.Config)
    assert config.attn.channels_out == CHANNELS
    assert config.attn.depth_index == ((1, 4),)


def test_a_block_hands_every_part_the_messages_and_keeps_what_it_is_told() -> None:
    config = _block()
    config.checkpoint = True
    config.depth_index = ((1, 4),)
    config.attn = _AddOne.Config()
    config.ffn = _AddOne.Config()
    block = config.make()
    assert block.checkpoint is True
    assert block.depth_index == ((1, 4),)
    with torch.no_grad():
        block(torch.ones(4, STREAMS * CHANNELS), note="kept")
    for part in (block.ple, block.attn, block.ffn):
        assert isinstance(part, _AddOne)
        assert part.messages == [{"note": "kept"}]


def test_a_block_without_a_ple_adds_only_its_sublayers() -> None:
    config = _block()
    config.ple = None
    block = config.make()
    assert block.ple is None
    x = torch.ones(4, STREAMS * CHANNELS)
    assert block(x).shape == x.shape


def test_a_part_that_states_its_streams_keeps_them() -> None:
    config = _block()
    config.ple = _AddOne.Config(num_streams=5)
    config = config.copy_tree().finalize()
    assert isinstance(config.ple, _AddOne.Config)
    assert config.ple.num_streams == 5


def test_reset_parameters_resets_every_part() -> None:
    block = _block().make()
    fill_parameters(block, std=0.5)
    block.reset_parameters()
    for mixer in (block.mix_attn, block.mix_ffn):
        assert isinstance(mixer, HyperConnectionInjector)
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
        self.messages: list[dict[str, object]] = []

    def reset_parameters(self) -> None:
        self.resets += 1

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        self.messages.append(kwargs)
        return torch.ones_like(x)


def _injector() -> HyperConnectionInjector.Config:
    config = HyperConnectionInjector.Config(CHANNELS)
    config.num_streams = STREAMS
    config.rank = RANK
    return config


def _block() -> HyperConnectionBlock.Config:
    config = HyperConnectionBlock.Config(CHANNELS)
    config.num_streams = STREAMS
    config.mix_attn = HyperConnectionInjector.Config(rank=RANK)
    config.mix_ffn = HyperConnectionInjector.Config(rank=RANK)
    config.ple = _AddOne.Config()
    return config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
