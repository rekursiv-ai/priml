"""Tests for the convolutional feed-forward and the single-latent recurrence."""

from __future__ import annotations

from typing import override

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.arcagi.model import (
    ConvSwiGLU,
    PuzzleEmbedding,
    RotaryBlock,
    ShortConvFn,
    depthwise_conv,
    depthwise_shift,
)
from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.rope import RoPE
from priml.model.grid_embedding import GridEmbedding
from priml.model.grid_solver import GridSolver
from priml.model.norm import RMSNorm
from priml.model.recurrence import SingleLatentRecurrence
from priml.model.swiglu import SwiGLU
from priml.testing.devices import assert_forward_placed


def test_conv_swiglu_reset_initializes_its_convolution() -> None:
    """A reset after meta materialization must cover the convolution too."""
    ffn = ConvSwiGLU.Config(channels_in=4, channels_hidden=4).make()
    assert ffn.conv.bias is not None
    with torch.no_grad():
        ffn.conv.weight.fill_(float("nan"))
        ffn.conv.bias.fill_(float("nan"))
    ffn.reset_parameters()
    assert torch.isfinite(ffn.conv.weight).all()
    assert torch.isfinite(ffn.conv.bias).all()


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kernel_size", [2, 3])
@pytest.mark.parametrize("short_conv", [depthwise_conv, depthwise_shift])
def test_conv_swiglu_traces_and_places(
    short_conv: ShortConvFn,
    kernel_size: int,
    causal: bool,
) -> None:
    config = ConvSwiGLU.Config()
    config.channels_in = 4
    config.channels_hidden = 5
    config.channels_out = 6
    config.kernel_size = kernel_size
    config.causal = causal
    config.bias = True
    config.short_conv = short_conv
    x = torch.randn(2, 3, 4, requires_grad=True)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, x)
    assert cost(config, x).params == params


def test_conv_swiglu_initializes_both_projections_with_its_initializer() -> None:
    config = ConvSwiGLU.Config()
    config.channels_in = 4
    config.channels_hidden = 5
    config.channels_out = 6
    config.init_weight = nn.init.zeros_
    ffn = config.make()
    assert not ffn.up_proj.weight.any()
    assert not ffn.down_proj.weight.any()


def test_conv_swiglu_output_width_defaults_to_its_input_width() -> None:
    config = ConvSwiGLU.Config()
    config.channels_in = 4
    assert config.finalize().channels_out == 4


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kernel_size", [2, 3, 5])
@pytest.mark.parametrize("length", [1, 4])
def test_shifted_taps_match_the_convolution(
    causal: bool,
    kernel_size: int,
    length: int,
) -> None:
    """Both windows keep the sequence length, even past a one-token input."""
    conv = nn.Conv1d(4, 4, kernel_size, groups=4, bias=True).double()
    x = torch.randn(2, length, 4, dtype=torch.float64)
    shifted = depthwise_shift(conv, x, causal=causal)
    reference = depthwise_conv(conv, x, causal=causal)
    assert shifted.shape == x.shape
    torch.testing.assert_close(shifted, reference)


@pytest.mark.parametrize("causal", [False, True])
def test_depthwise_conv_casts_bfloat_weights_and_restores_input_dtype(
    causal: bool,
) -> None:
    """Use weight precision and return the input precision."""
    conv = nn.Conv1d(4, out_channels=4, kernel_size=3, groups=4, bias=True).to(
        torch.bfloat16,
    )
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4) / 7
    channel_first = x.transpose(1, 2)
    if causal:
        padded = nn.functional.pad(channel_first, (2, 0))
    else:
        padded = nn.functional.pad(channel_first, (1, 1))
    expected = (
        nn.functional.silu(conv(padded.to(conv.weight.dtype))[..., : x.shape[1]])
        .transpose(1, 2)
        .to(x.dtype)
    )

    actual = depthwise_conv(conv, x, causal=causal)

    assert actual.dtype is torch.float32
    assert actual.shape == x.shape
    assert torch.equal(actual, expected)


def test_shifted_taps_compute_at_weight_precision_and_return_the_input_dtype() -> None:
    """``y[t] = silu(w0 * x[t - 1] + w1 * x[t] + b)``, formed in bfloat16."""
    conv = nn.Conv1d(4, out_channels=4, kernel_size=2, groups=4, bias=True).to(
        torch.bfloat16,
    )
    assert conv.bias is not None
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4) / 7
    h = x.to(torch.bfloat16)
    previous = torch.cat((torch.zeros_like(h[:, :1]), h[:, :-1]), dim=1)
    out = h * conv.weight[:, 0, 1] + previous * conv.weight[:, 0, 0] + conv.bias
    actual = depthwise_shift(conv, x, causal=False)
    assert actual.dtype is torch.float32
    assert torch.equal(actual, nn.functional.silu(out.float()))
    assert not torch.equal(actual, depthwise_shift(conv.float(), x, causal=False))


def test_rotary_block_builds_its_factors_on_the_requested_device() -> None:
    """Heads 2 of width 4: RoPE rotates pairs, so the head width is even."""

    class PositionEcho(RoPE):
        """A rotary whose factors are the positions it was handed."""

        @override
        def forward(self, positions: Tensor, **kwargs: object) -> tuple[Tensor, Tensor]:
            del kwargs
            return positions, positions

    config = RotaryBlock.Config()
    config.channels_in = 8
    assert isinstance(config.attn, Attention.Config)
    config.attn.num_heads = 2
    config.attn.channels_head = 4
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_hidden = 5
    assert config.rope is not None
    config.rope.channels_head = 4
    block = config.make()
    block.rope = PositionEcho(config.rope)
    factors = block.factors(3, device=torch.device("meta"))
    assert factors is not None
    assert [factor.device.type for factor in factors] == ["meta", "meta"]
    assert factors[0].shape == (3,)


def test_the_gate_norm_changes_the_output() -> None:
    """With a norm the gate is ``sigmoid(g) * norm(g * u)``, not ``silu(g) * u``."""
    plain = ConvSwiGLU.Config(channels_in=4, channels_hidden=4).make()
    normed = ConvSwiGLU.Config(
        channels_in=4,
        channels_hidden=4,
        norm=RMSNorm.Config(),
    ).make()
    normed.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(2, 3, 4)
    assert not torch.equal(plain(x), normed(x))


@pytest.mark.parametrize("inner_grad_loops", [0, 2])
def test_single_latent_recurrence_leaves_the_other_latent_untouched(
    inner_grad_loops: int,
) -> None:
    config = GridSolver.Config(channels_in=8, num_layers=1, vocab_size=5)
    config.embedding = GridEmbedding.Config(grid_shape=(4,))
    config.block = SwiGLU.Config(channels_hidden=8, round_to=1)
    config.recurrence = SingleLatentRecurrence.Config(
        slow_cycles=1,
        fast_cycles=3,
        inner_grad_loops=inner_grad_loops,
    )
    model = config.make()
    tokens = torch.randint(0, 5, (2, 4))
    z_slow, z_fast = model.init_latents(2)
    out = model(tokens, z_slow, z_fast)
    assert not torch.equal(out.z_slow, z_slow)
    assert torch.equal(out.z_fast, z_fast)
    (out.logits.sum() + out.halt.sum()).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_inner_grad_loops_truncate_the_backward() -> None:
    """Passes before the last ``inner_grad_loops`` carry no gradient."""
    seen: list[bool] = []

    def mix(z: Tensor, cos_sin: tuple[Tensor, Tensor] | None) -> Tensor:
        del cos_sin
        seen.append(torch.is_grad_enabled())
        return z * 2.0

    recurrence = SingleLatentRecurrence.Config(fast_cycles=4, inner_grad_loops=1).make()
    x = torch.ones(2, 3, 4, requires_grad=True)
    recurrence.refine(mix, x, x, x, None)
    assert seen == [False, False, False, True]


def test_rotary_block_without_rope_uses_the_callers_cos_sin() -> None:
    config = RotaryBlock.Config(channels_in=4)
    assert isinstance(config.attn, Attention.Config)
    config.attn.num_heads = 2
    config.attn.channels_head = 2
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.round_to = 1
    assert config.rope is not None
    config.rope.channels_head = 2
    owned = config.make()
    bare_config = config.copy_tree()
    bare_config.rope = None
    bare = bare_config.make()
    bare.load_state_dict(owned.state_dict())
    x = torch.randn(2, 3, 4)
    cos_sin = owned.factors(3, device=x.device)
    assert cos_sin is not None
    assert bare.factors(3, device=x.device) is None
    with pytest.raises(ValueError, match="needs cos_sin"):
        bare(x)
    assert torch.equal(bare(x, cos_sin=cos_sin), owned(x))


def test_rotary_block_traces_and_places_through_a_naive_kernel() -> None:
    """Heads 2 of width 4: RoPE rotates pairs, so the head width is even."""
    config = RotaryBlock.Config()
    config.channels_in = 8
    assert isinstance(config.attn, Attention.Config)
    config.attn.num_heads = 2
    config.attn.channels_head = 4
    config.attn.attn_kernel = SdpaNaive.Config()
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_hidden = 5
    assert config.rope is not None
    config.rope.channels_head = 4
    x = torch.randn(6, 3, 8, requires_grad=True)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, x)
    assert cost(config, x).params == params


def test_puzzle_embedding_traces_and_places() -> None:
    def lookup(module: nn.Module, identifiers: Tensor) -> Tensor:
        assert isinstance(module, PuzzleEmbedding)
        return module(5, puzzle_identifiers=identifiers)

    config = PuzzleEmbedding.Config()
    config.num_puzzles = 7
    config.num_tokens = 2
    config.batch_size = 5
    config.channels_out = 4
    identifiers = torch.tensor([6, 1, 6, 0, 3], dtype=torch.int32)
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, identifiers, lookup)
    traced = cost(config, keywords={"batch_size": 5, "puzzle_identifiers": identifiers})
    assert traced.params == params


def test_conv_swiglu_infers_channels_in_from_channels_out() -> None:
    config = ConvSwiGLU.Config(channels_out=4, channels_hidden=6).finalize()
    assert config.channels_in == 4
    assert config.channels_out == 4


def test_conv_swiglu_rounds_the_inferred_hidden_width_up_to_the_grid() -> None:
    config = ConvSwiGLU.Config(channels_in=4, round_to=5).finalize()
    # 4 * 8/3 = 10.67 rounds up to the next multiple of 5.
    assert config.channels_hidden == 15


@pytest.mark.parametrize("training", [True, False])
def test_puzzle_embedding_returns_float32_rows_rounded_through_bfloat16(
    training: bool,
) -> None:
    config = PuzzleEmbedding.Config(num_puzzles=5, num_tokens=2, batch_size=3)
    config.channels_out = 4
    config.init_std = 1.0
    torch.manual_seed(0)
    module = config.make()
    module.train(training)
    identifiers = torch.tensor([4, 1, 4], dtype=torch.int32)
    out = module(3, puzzle_identifiers=identifiers)
    rows = module.weights[identifiers.long()]
    expected = rows.to(torch.bfloat16).float()
    assert out.dtype is torch.float32
    assert not torch.equal(rows, expected)
    assert torch.equal(out[:, 0], expected * module.embed_scale)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
