"""Tests for the ``dl-residual-connection`` blocks, against their closed forms."""

from __future__ import annotations

from typing import Final, cast

import pytest
import torch

from priml.baselines.mlsbench.dl.normalization.norms import GroupNorm
from priml.baselines.mlsbench.dl.residual.blocks import (
    GatedResidualBlock,
    PreActivationBlock,
    StochasticDepthBlock,
)
from priml.baselines.mlsbench.dl.vision.model import BasicBlock, ResNet, sized_blocks
from priml.baselines.mlsbench.dl.vision.reference import seeded
from priml.cost import cost
from priml.testing.devices import assert_forward_placed


BATCH: Final = 2


def features(channels: int) -> torch.Tensor:
    """Return ``(BATCH, channels, 4, 6)`` signed features."""
    count = BATCH * channels * 4 * 6
    return ((torch.arange(count) * 7 % 23 - 11) / 8).reshape(BATCH, channels, 4, 6)


def test_pre_activation_scales_the_branch_and_projects_the_raw_input() -> None:
    config = PreActivationBlock.Config(channels_in=3, channels_out=5, stride=2)
    block = config.make()
    assert block.scale.item() == pytest.approx(0.1)
    x = features(3)
    branch = block.conv2(
        torch.relu(
            cast(
                torch.Tensor,
                block.norm2(
                    block.conv1(torch.relu(cast(torch.Tensor, block.norm1(x)))),
                ),
            ),
        ),
    )
    torch.testing.assert_close(block(x), block.shortcut(x) + 0.1 * branch)
    # A module's own parameters come before its children's, upstream's ``alpha`` too.
    assert [name for name, _ in block.named_parameters()] == [
        "scale",
        "norm1.weight",
        "norm1.bias",
        "conv1.weight",
        "norm2.weight",
        "norm2.bias",
        "conv2.weight",
        "shortcut.0.weight",
        "shortcut.1.weight",
        "shortcut.1.bias",
    ]


def test_pre_activation_infers_a_missing_width() -> None:
    block = PreActivationBlock.Config(channels_out=4).make()
    assert isinstance(block.shortcut, torch.nn.Identity)
    assert block.conv1.in_channels == 4


def test_pre_activation_infers_a_missing_input_width() -> None:
    config = PreActivationBlock.Config(channels_in=4).copy_tree().finalize()
    assert config.channels_out == 4
    assert config.channels_in == 4


def test_gated_block_starts_as_the_basic_block() -> None:
    config = GatedResidualBlock.Config(channels_in=3, channels_out=4)
    torch.manual_seed(0)
    gated = config.make()
    torch.manual_seed(0)
    basic = BasicBlock.Config(channels_in=3, channels_out=4).make()
    x = features(3)
    assert torch.equal(gated(x), basic(x))
    assert gated.gate.tolist() == [1.0]
    assert next(iter(dict(gated.named_parameters()))) == "gate"


def test_the_gate_multiplies_the_residual_branch_before_the_sum() -> None:
    config = GatedResidualBlock.Config(channels_in=3, channels_out=3, gate=0.25)
    block = config.make()
    x = features(3)
    h = torch.relu(cast(torch.Tensor, block.norm1(block.conv1(x))))
    branch = cast(torch.Tensor, block.norm2(block.conv2(h)))
    torch.testing.assert_close(block(x), torch.relu(x + 0.25 * branch))


def test_stochastic_depth_draws_once_per_training_forward_and_never_in_eval() -> None:
    config = StochasticDepthBlock.Config(channels_in=3, channels_out=3)
    config.depth, config.num_layers = 1, 2
    block = config.make()
    assert block.survival == 0.75
    x = features(3)
    block.eval()
    kept = cast(
        torch.Tensor,
        block.norm2(
            block.conv2(block.act(cast(torch.Tensor, block.norm1(block.conv1(x))))),
        ),
    )
    with seeded(1):
        draws = torch.rand(3)
    with seeded(1):
        for draw in draws:
            expected = block.act(kept + x) if draw.item() < 0.75 else block.act(x)
            # Training mode only for the draw; evaluation-mode norms keep it comparable.
            block.train()
            block.norm1.eval()
            block.norm2.eval()
            torch.testing.assert_close(block(x), expected)
        position = torch.get_rng_state()
        block.eval()
        torch.testing.assert_close(block(x), block.act(0.75 * kept + x))
        assert torch.equal(torch.get_rng_state(), position)
    assert {d.item() < 0.75 for d in draws} == {True, False}


@pytest.mark.parametrize(
    ("depth", "num_layers", "match"),
    [(0, 3, "depth"), (2, 0, "num_layers")],
)
def test_stochastic_depth_rejects_a_position_before_the_first_or_an_empty_schedule(
    depth: int,
    num_layers: int,
    match: str,
) -> None:
    config = StochasticDepthBlock.Config(channels_in=3, channels_out=3)
    config.depth, config.num_layers = depth, num_layers
    with pytest.raises(ValueError, match=match):
        config.make()


def placed(
    channels_hidden: tuple[int, ...],
    blocks_per_stage: tuple[int, ...],
    *,
    reset_width: int = 16,
) -> list[tuple[int, int]]:
    """Size a stochastic-depth template in a ResNet; return each copy's position."""
    model = ResNet.Config()
    model.channels_hidden = channels_hidden
    model.blocks_per_stage = blocks_per_stage
    template = model.block = StochasticDepthBlock.Config()
    template.reset_width = reset_width
    copies = [block for stage in sized_blocks(model) for block, _ in stage]
    assert all(isinstance(b, StochasticDepthBlock.Config) for b in copies)
    return [
        (b.depth, b.num_layers)
        for b in copies
        if isinstance(b, StochasticDepthBlock.Config)
    ]


def test_stochastic_depth_restarts_its_count_on_every_reset_width_block() -> None:
    assert placed((16, 32, 64), (3, 2, 2)) == [(1, 5)] * 3 + [
        (d, 5) for d in range(2, 6)
    ]


def test_resnet56_positions_are_upstreams() -> None:
    assert placed((16, 32, 64), (9, 9, 9)) == [(1, 19)] * 9 + [
        (d, 19) for d in range(2, 20)
    ]


def test_a_later_stage_at_the_reset_width_restarts_the_count_too() -> None:
    # The deepest position is the counter's last value, as upstream reads it,
    # even when an earlier block stands deeper.
    assert placed((4, 4), (2, 2), reset_width=4) == [(1, 1), (1, 1), (2, 1), (1, 1)]


def test_a_network_without_a_reset_width_block_counts_every_block() -> None:
    assert placed((4, 5, 6), (1, 1, 1)) == [(1, 3), (2, 3), (3, 3)]


def test_placing_leaves_the_template_and_its_survival_alone() -> None:
    model = ResNet.Config()
    model.blocks_per_stage = (2, 1, 1)
    template = model.block = StochasticDepthBlock.Config()
    template.survival_last = 0.25
    copies = [block for stage in sized_blocks(model) for block, _ in stage]
    assert (template.depth, template.num_layers) == (1, 1)
    assert {
        b.survival_last for b in copies if isinstance(b, StochasticDepthBlock.Config)
    } == {0.25}


@pytest.mark.parametrize(
    ("config", "params"),
    [
        (
            PreActivationBlock.Config(channels_in=3, channels_out=5, stride=2),
            5 * 3 * 9 + 5 * 5 * 9 + 5 * 3 + 2 * 3 + 2 * 2 * 5 + 1,
        ),
        (
            PreActivationBlock.Config(channels_in=4, channels_out=4),
            2 * (4 * 4 * 9) + 2 * (2 * 4) + 1,
        ),
        (
            PreActivationBlock.Config(channels_in=4, channels_out=4, stride=2),
            2 * (4 * 4 * 9) + 4 * 4 + 3 * (2 * 4) + 1,
        ),
        (
            PreActivationBlock.Config(
                channels_in=4,
                channels_out=6,
                stride=2,
                norm=GroupNorm,
            ),
            6 * 4 * 9 + 6 * 6 * 9 + 6 * 4 + 2 * 4 + 2 * 2 * 6 + 1,
        ),
        (
            GatedResidualBlock.Config(channels_in=3, channels_out=5, stride=2),
            5 * 3 * 9 + 5 * 5 * 9 + 5 * 3 + 3 * 2 * 5 + 1,
        ),
    ],
    ids=["projected", "identity", "strided_one_width", "group_norm", "gated"],
)
def test_a_block_traces_and_makes_its_tensors_on_the_inputs_device(
    config: PreActivationBlock.Config | GatedResidualBlock.Config,
    params: int,
) -> None:
    x = torch.randn(BATCH, config.channels_in, 4, 6, requires_grad=True)
    block = config.make()
    assert (
        cost(config, x).params == sum(p.numel() for p in block.parameters()) == params
    )


def test_stochastic_depth_traces_and_makes_its_tensors_on_the_inputs_device() -> None:
    config = StochasticDepthBlock.Config(channels_in=3, channels_out=5, stride=2)
    config.depth, config.num_layers = 2, 2
    config.survival_last = 1.0
    x = torch.randn(BATCH, 3, 4, 6, requires_grad=True)
    owned = sum(p.numel() for p in config.make().parameters())
    assert cost(config, x).params == owned

    def run(module: torch.nn.Module, input: torch.Tensor) -> torch.Tensor:
        """Run the deterministic evaluation forward, which scales the branch."""
        assert isinstance(module, StochasticDepthBlock)
        return module.eval().forward(input)

    assert_forward_placed(config.make(), x, run)


def test_a_one_block_schedule_is_valid_and_survives_at_the_last_rate() -> None:
    config = StochasticDepthBlock.Config(channels_in=3, channels_out=3)
    config.depth, config.num_layers = 1, 1
    config.survival_last = 0.25
    assert config.finalized().make().survival == 0.25


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
