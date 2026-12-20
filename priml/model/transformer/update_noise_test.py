"""Tests for noise on a transformer block's update."""

from __future__ import annotations

from typing import Final, override

from configgle import Fig, Makeable
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.custom_types import stream
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.update_noise import (
    NoisyUpdateBlock,
    UpdateDropout,
    UpdateNoise,
    UpdateScale,
    UpdateStochasticDepth,
)
from priml.testing.bfb import randomize_parameters
from priml.testing.golden import assert_pprint_golden


WIDTH: Final = 16
SEQ: Final = 5
BATCH: Final = 2


class Doubling(nn.Module):
    """Update noise that doubles the update, so its use is visible."""

    class Config(Fig["Doubling"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    @override
    def forward(self, update: Tensor) -> Tensor:
        return 2 * update


def _noisy(noise: Makeable[UpdateNoise]) -> NoisyUpdateBlock.Config:
    config = NoisyUpdateBlock.Config()
    config.update(_plain())
    config.noise = noise
    return config


def _plain() -> TransformerBlock.Config:
    config = TransformerBlock.Config(channels_in=WIDTH)
    config.attn = Attention.Config(num_heads=2, channels_head=8)
    config.attn.attn_kernel = SdpaNaive.Config()
    config.ffn = SwiGLU.Config(channels_hidden=24, round_to=1)
    return config


def test_noisy_update_block_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="noisy_update_block",
        config=_noisy(UpdateDropout.Config(dropout=0.1)),
    )


def _pair(noise: Makeable[UpdateNoise]) -> tuple[NoisyUpdateBlock, TransformerBlock]:
    noisy = _noisy(noise).make()
    assert isinstance(noisy, NoisyUpdateBlock)
    randomize_parameters(noisy, seed=1, std=0.3)
    plain = _plain().make()
    plain.load_state_dict(noisy.state_dict())
    return noisy, plain


def test_the_default_noise_is_the_plain_block_to_rounding() -> None:
    """``x + (block(x) - x)`` rounds twice, so it equals ``block(x)`` to an ulp, not bit for bit."""
    assert NoisyUpdateBlock.Config().noise == UpdateDropout.Config(dropout=0.0)
    noisy, plain = _pair(UpdateDropout.Config())
    x = torch.randn(BATCH, SEQ, WIDTH)
    torch.testing.assert_close(stream(noisy(x)), stream(plain(x)))


def test_a_noisy_block_returns_its_input_plus_the_noised_update() -> None:
    noisy, plain = _pair(Doubling.Config())
    x = torch.randn(BATCH, SEQ, WIDTH)
    torch.testing.assert_close(stream(noisy(x)), x + 2 * (stream(plain(x)) - x))


def test_the_block_s_train_and_eval_reach_its_noise() -> None:
    noisy, plain = _pair(UpdateDropout.Config(dropout=0.5))
    x = torch.randn(BATCH, SEQ, WIDTH)
    assert (stream(noisy(x)) - stream(plain(x))).abs().max() > 0.1
    noisy.eval()
    plain.eval()
    torch.testing.assert_close(stream(noisy(x)), stream(plain(x)))


def test_update_dropout_drops_elements_in_training_only() -> None:
    noise = UpdateDropout.Config(dropout=0.5).make()
    update = torch.ones(3, 4, 5)
    torch.manual_seed(4)
    dropped = noise(update)
    assert set(dropped.unique().tolist()) == {0.0, 2.0}
    per_sequence = dropped.flatten(1)
    assert ((per_sequence.min(1).values == 0) & (per_sequence.max(1).values == 2)).any()
    noise.eval()
    assert torch.equal(noise(update), update)


def test_stochastic_depth_drops_whole_sequences_in_training_only() -> None:
    noise = UpdateStochasticDepth.Config(dropout=0.5).make()
    update = torch.ones(8, 3, 4)
    torch.manual_seed(5)
    dropped = noise(update)
    kept = dropped[:, 0, 0]
    assert set(kept.tolist()) == {0.0, 2.0}
    assert torch.equal(dropped, kept[:, None, None].expand_as(update))
    noise.eval()
    assert torch.equal(noise(update), update)
    noise.train()
    noise.dropout = 0.0
    assert torch.equal(noise(update), update)


def test_an_update_scale_multiplies_in_both_modes() -> None:
    scale = UpdateScale.Config(scale=0.25).make()
    update = torch.arange(6.0).view(2, 3)
    assert torch.equal(scale(update), update / 4)
    scale.eval()
    assert torch.equal(scale(update), update / 4)


@pytest.mark.parametrize(
    "noise",
    [
        UpdateDropout.Config(dropout=0.1),
        UpdateStochasticDepth.Config(dropout=0.2),
        UpdateScale.Config(scale=0.5),
    ],
    ids=["dropout", "depth", "scale"],
)
def test_noise_and_its_block_trace_on_meta_and_place_on_the_accelerator(
    noise: UpdateDropout.Config | UpdateStochasticDepth.Config | UpdateScale.Config,
) -> None:
    x = torch.randn(BATCH, SEQ, WIDTH)
    for config in (noise, _noisy(noise)):
        module = config.make()
        assert cost(config, x).params == sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
