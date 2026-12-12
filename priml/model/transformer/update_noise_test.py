"""Tests for noise on a transformer block's update."""

from __future__ import annotations

from typing import Final, override

from configgle import Fig, Makeable
from torch import Tensor, nn

import pytest
import torch

from priml.cost import Cost, cost, elementwise_cost
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.special import dropout_cost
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
from priml.testing.cost import assert_cost_matches_torch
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


def test_noisy_update_block_config_pprint() -> None:
    assert_pprint_golden(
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
    torch.testing.assert_close(noisy(x), plain(x))


def test_a_noisy_block_returns_its_input_plus_the_noised_update() -> None:
    noisy, plain = _pair(Doubling.Config())
    x = torch.randn(BATCH, SEQ, WIDTH)
    torch.testing.assert_close(noisy(x), x + 2 * (plain(x) - x))


def test_the_block_s_train_and_eval_reach_its_noise() -> None:
    noisy, plain = _pair(UpdateDropout.Config(dropout=0.5))
    x = torch.randn(BATCH, SEQ, WIDTH)
    assert (noisy(x) - plain(x)).abs().max() > 0.1
    noisy.eval()
    plain.eval()
    torch.testing.assert_close(noisy(x), plain(x))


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
    ("noise", "expected"),
    [
        (
            UpdateDropout.Config(dropout=0.1),
            dropout_cost(
                0.1,
                elements=BATCH * SEQ * WIDTH,
                masks=BATCH * SEQ * WIDTH,
                dtype=None,
            ),
        ),
        (
            UpdateStochasticDepth.Config(dropout=0.2),
            dropout_cost(0.2, elements=BATCH * SEQ * WIDTH, masks=BATCH, dtype=None),
        ),
        (
            UpdateScale.Config(scale=0.5),
            elementwise_cost(
                primal=BATCH * SEQ * WIDTH,
                adjoint=BATCH * SEQ * WIDTH,
                channels=WIDTH,
                rows=BATCH * SEQ,
            ),
        ),
    ],
)
def test_a_noisy_block_costs_the_block_the_update_and_its_noise(
    noise: Makeable[UpdateNoise],
    expected: Cost,
) -> None:
    config = _noisy(noise)
    model_cost = assert_cost_matches_torch(
        config,
        build_input=lambda: torch.randn(BATCH, SEQ, WIDTH, requires_grad=True),
        seq_len=SEQ,
        batch_size=BATCH,
        dtype=None,
    )
    rows = BATCH * SEQ
    block = cost(
        _plain().copy_tree().finalize(),
        seq_len=SEQ,
        batch_size=BATCH,
        dtype=None,
    )
    difference_and_sum = elementwise_cost(
        primal=rows * 2 * WIDTH,
        adjoint=rows * 2 * WIDTH,
        channels=2 * WIDTH,
        rows=rows,
        inputs=2,
    )
    assert model_cost == block + difference_and_sum + expected
    assert expected != Cost()


def test_zero_dropout_costs_nothing() -> None:
    zero = UpdateDropout.Config().cost(
        seq_len=SEQ,
        batch_size=BATCH,
        dtype=None,
        channels=WIDTH,
    )
    assert zero == Cost()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
