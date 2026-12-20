"""Tests for Sequential and depth-based initialization."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Self, cast, override

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.attention import Attention
from priml.model.conv import Conv2d
from priml.model.convnext import ConvNeXt
from priml.model.init import mup_output
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.sequential import Sequential
from priml.model.special import Skip
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


class _Probe(nn.Module):
    """A width-less element whose config counts its finalizations."""

    class Config(Fig["_Probe"]):
        finalize_calls: int = 0
        """How often ``finalize`` ran on this config."""

        @override
        def finalize(self) -> Self:
            self.finalize_calls += 1
            return super().finalize()

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    def reset_parameters(self) -> None:
        """Nothing to reset."""

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return x


def test_finalize_skips_a_width_less_element_and_finalizes_it_once() -> None:
    """A width-less element takes no width and hands none to the next one."""
    config = Sequential.Config()
    config.channels_in = 4
    config.elements = [
        Linear.Config(channels_out=6),
        _Probe.Config(),
        Linear.Config(channels_out=5),
    ]
    finalized = config.finalize()
    assert isinstance(finalized.elements, list)
    first, probe, last = finalized.elements
    assert isinstance(first, Linear.Config)
    assert isinstance(probe, _Probe.Config)
    assert isinstance(last, Linear.Config)
    assert (first.channels_in, first.channels_out) == (4, 6)
    assert probe.finalize_calls == 1
    assert (last.channels_in, last.channels_out) == (5, 5)
    assert (finalized.channels_in, finalized.channels_out) == (4, 5)


def test_finalize_leaves_an_already_finalized_element_alone() -> None:
    config = Sequential.Config()
    config.elements = [_Probe.Config().finalize()]
    finalized = config.finalize()
    assert isinstance(finalized.elements, list)
    probe = finalized.elements[0]
    assert isinstance(probe, _Probe.Config)
    assert probe.finalize_calls == 1


def test_finalize_reads_each_width_after_the_element_before_derives_it() -> None:
    """A norm fills its output width in its own finalize; the next reads that."""
    config = Sequential.Config()
    config.channels_in = 4
    config.elements = [RMSNorm.Config(), Linear.Config(channels_out=6)]
    finalized = config.finalize()
    assert isinstance(finalized.elements, list)
    norm, linear = finalized.elements
    assert isinstance(norm, RMSNorm.Config)
    assert isinstance(linear, Linear.Config)
    assert (norm.channels_in, norm.channels_out) == (4, 4)
    assert (linear.channels_in, linear.channels_out) == (4, 6)


def test_finalize_pushes_the_output_width_into_the_last_element_only() -> None:
    config = Sequential.Config()
    config.channels_in = 4
    config.channels_out = 6
    config.elements = [Linear.Config(), Linear.Config()]
    finalized = config.finalize()
    assert isinstance(finalized.elements, list)
    first, last = finalized.elements
    assert isinstance(first, Linear.Config)
    assert isinstance(last, Linear.Config)
    assert (first.channels_in, first.channels_out) == (4, 4)
    assert (last.channels_in, last.channels_out) == (4, 6)


def test_finalize_keeps_its_own_boundary_widths_over_its_elements() -> None:
    config = Sequential.Config()
    config.channels_in = 4
    config.channels_out = 6
    config.elements = [Linear.Config(3, 5)]
    finalized = config.finalize()
    assert (finalized.channels_in, finalized.channels_out) == (4, 6)


def test_finalize_propagates_a_width_of_one() -> None:
    config = Sequential.Config()
    # ``Sequential.Config.finalize`` treats only -1 as unset; one is a width.
    config.channels_in = 1
    config.channels_out = 1
    config.elements = [Linear.Config(channels_out=3), Linear.Config()]
    finalized = config.finalize()
    assert isinstance(finalized.elements, list)
    first, last = finalized.elements
    assert isinstance(first, Linear.Config)
    assert isinstance(last, Linear.Config)
    assert (first.channels_in, first.channels_out) == (1, 3)
    assert (last.channels_in, last.channels_out) == (3, 1)


def test_a_global_pool_before_an_affine_traces_and_follows_its_input_device() -> None:
    config = Sequential.Config(
        channels_in=3,
        channels_out=7,
        elements=[
            ConvNeXt.Config(channels_in=3, channels_hidden=(5,), blocks_per_stage=(1,)),
            Linear.Config(5, 7),
        ],
    )
    module = config.make()
    image = torch.randn(2, 3, 12, 20, requires_grad=True)
    assert cost(config, image).params == sum(p.numel() for p in module.parameters())


def test_sequential_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="sequential",
        config=Sequential.Config(elements=Linear.Config(4, 4), repeat=2),
    )


def test_sequential_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="sequential",
        build_module=lambda: Sequential.Config(
            elements=Linear.Config(4, 4),
            repeat=2,
        ).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_single_layer():
    seq = Sequential.Config(elements=Linear.Config(64, 128)).make()
    assert len(seq) == 1
    layer = seq[0]
    assert isinstance(layer, Linear)
    assert layer.weight.shape == (128, 64)


def test_repeat():
    seq = Sequential.Config(
        elements=[Linear.Config(2, 3), Linear.Config(3, 2)],
        repeat=4,
    ).make()
    assert len(seq) == 8


def test_depth_index_propagation():
    """Each repeated layer gets a one-level global position."""
    seq = Sequential.Config(
        elements=[Linear.Config(2, 3), Linear.Config(3, 2)],
        repeat=4,
    ).make()
    for i, layer in enumerate(seq):
        assert isinstance(layer, Linear)
        assert layer.depth_index == ((i // 2, 4),), (
            f"layer {i} depth_index={layer.depth_index}"
        )


def test_depth_propagation_nested():
    """Depth propagates through inner Sequential to Linear."""
    block = Sequential.Config(elements=[Linear.Config(2, 3), Linear.Config(3, 2)])
    seq = Sequential.Config(elements=block, repeat=4).make()
    for i, inner in enumerate(seq):
        assert isinstance(inner, Sequential)
        linear = inner[0]
        assert isinstance(linear, Linear)
        assert linear.depth_index == ((i, 4),), (
            f"block {i} linear depth_index={linear.depth_index}"
        )


def test_nested_depth_index_appends_local_position() -> None:
    sequence = Sequential.Config(
        elements=[Linear.Config(2, 3), Linear.Config(3, 2)],
        repeat=2,
        depth_index=((1, 3),),
    ).make()

    first = sequence[0]
    last = sequence[1]
    assert isinstance(first, Linear)
    assert isinstance(last, Linear)
    assert first.depth_index == ((1, 3), (0, 2))
    assert last.depth_index == ((1, 3), (0, 2))


def test_repeat_isolates_nested_config_trees() -> None:
    repeated = Sequential.Config(
        elements=TransformerBlock.Config(
            channels_in=64,
            attn=Attention.Config(num_heads=4, channels_head=16),
        ),
        repeat=2,
    ).make()

    first = repeated[0]
    last = repeated[1]
    assert isinstance(first, TransformerBlock)
    assert isinstance(last, TransformerBlock)
    assert isinstance(first.attn, Attention)
    assert isinstance(last.attn, Attention)
    assert first.attn.depth_index == ((0, 2),)
    assert last.attn.depth_index == ((1, 2),)


def test_depth_based_init():
    """Later layers should have smaller weight std due to depth scaling."""
    torch.manual_seed(0)
    seq = Sequential.Config(
        elements=[Linear.Config(2, 3), Linear.Config(3, 2)],
        repeat=4,
    ).make()
    first = seq[0]
    last = seq[3]
    assert isinstance(first, Linear)
    assert isinstance(last, Linear)
    assert first.weight.std() > last.weight.std()


def test_mup_output_with_depth():
    """MuP output init composes with depth index."""
    seq = Sequential.Config(
        elements=[
            Linear.Config(2, 3, init_weight=mup_output),
            Linear.Config(3, 2, init_weight=mup_output),
        ],
        repeat=2,
    ).make()
    for i, layer in enumerate(seq):
        assert isinstance(layer, Linear)
        assert layer.depth_index == ((i // 2, 2),)


def test_transformer_stack():
    m = Sequential.Config(
        elements=TransformerBlock.Config(
            channels_in=64,
            attn=Attention.Config(num_heads=4, channels_head=16),
        ),
        repeat=3,
    ).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_skip_with_ffn():
    m = Skip.Config(inner=SwiGLU.Config(channels_in=64)).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)


def test_sequential_of_norms_and_linear():
    m = Sequential.Config(elements=[RMSNorm.Config(64), Linear.Config(64, 128)]).make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 128)


def test_sequential_reset():
    m = Sequential.Config(elements=[Linear.Config(2, 3), Linear.Config(3, 2)]).make()
    m.reset_parameters()


def test_the_last_element_takes_the_stacks_output_width() -> None:
    finalized = Sequential.Config(
        channels_in=4,
        channels_out=6,
        elements=[Linear.Config(channels_out=3), Linear.Config()],
    ).finalize()
    assert isinstance(finalized.elements, list)
    first, last = finalized.elements
    assert isinstance(first, Linear.Config)
    assert isinstance(last, Linear.Config)
    assert (first.channels_in, first.channels_out) == (4, 3)
    assert (last.channels_in, last.channels_out) == (3, 6)

    single = Sequential.Config(channels_in=4, channels_out=6, elements=Linear.Config())
    layer = single.make()[0]
    assert isinstance(layer, Linear)
    assert layer.weight.shape == (6, 4)


def test_output_grid_refuses_an_element_without_declared_geometry() -> None:
    config = Sequential.Config(elements=[SwiGLU.Config(channels_in=4)])
    with pytest.raises(
        TypeError,
        match=r"^Sequential requires declared spatial geometry\.$",
    ):
        config.output_grid((4, 5))


def test_output_grid_chains_declared_transformations() -> None:
    config = Sequential.Config(
        channels_in=3,
        elements=[
            Conv2d.Config(channels_out=5, kernel_size=2, stride=2, padding=0),
            Conv2d.Config(channels_out=7, kernel_size=2, stride=2, padding=0),
        ],
    ).finalize()
    assert config.output_grid((12, 20)) == (3, 5)


def test_a_repeated_stack_traces_and_follows_its_input_device() -> None:
    config = Sequential.Config(
        channels_in=4,
        elements=[RMSNorm.Config(elementwise_affine=True), Linear.Config(4, 4)],
        repeat=2,
    )
    module = config.make()
    tokens = torch.randn(3, 4, requires_grad=True)
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("nested", [False, True])
def test_a_projection_stack_traces_and_follows_its_input_device(nested: bool) -> None:
    first = Conv2d.Config(channels_out=5, kernel_size=2, stride=2, padding=0)
    second = Conv2d.Config(channels_out=7, kernel_size=2, stride=2, padding=0)
    tail = Sequential.Config(elements=[second]) if nested else second
    config = Sequential.Config(channels_in=3, elements=[first, tail])
    module = config.make()
    image = torch.randn(2, 3, 12, 20, requires_grad=True)
    assert cost(config, image).params == sum(p.numel() for p in module.parameters())


def test_elements_send_messages_down_the_bus_and_the_end_adds_the_residual() -> None:
    """Each element's messages reach the next; the residual left at the end is added.

    A prenorm block defers its last skip as ``residual``; a postnorm one consumes
    it and sends ``None``, so the block after it is not handed it twice.
    """
    model = Sequential.Config(
        elements=[
            TransformerBlock.Config(
                channels_in=6,
                attn=Attention.Config(num_heads=2),
                prenorm=prenorm,
            )
            for prenorm in (True, False, True)
        ],
    ).make()
    x = torch.randn(2, 3, 6)
    first, second, third = (cast(TransformerBlock, block) for block in model)
    y, messages = first(x)
    y, messages = second(y, **messages)
    y, messages = third(y, **messages)
    residual = messages["residual"]
    assert isinstance(residual, Tensor)
    assert torch.equal(model(x), y + residual)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
