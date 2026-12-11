from __future__ import annotations

from pathlib import Path
from typing import Final

import math

from torch.nn import functional

import pytest
import torch

from priml.baselines.shakespeare_char.model import (
    Block,
    CausalSelfAttention,
    LayerNorm,
    Mlp,
    NanoGpt,
)
from priml.math.probability import weyl_randint, weyl_randn
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.cost import assert_cost_matches_torch
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


_CWD: Final[Path] = Path(__file__).resolve().parent

VOCAB: Final = 7
LENGTH: Final = 4
BATCH: Final = 3
WIDTH: Final = 10
HEADS: Final = 2
LAYERS: Final = 2


def tiny_model() -> NanoGpt.Config:
    """``exp000``'s model at small, distinct sizes: every piece still runs."""
    config = NanoGpt.Config()
    config.vocab_size = VOCAB
    config.max_seq_len = LENGTH
    config.num_layers = LAYERS
    config.channels_in = WIDTH
    config.block.attn.num_heads = HEADS
    return config


def _block() -> Block.Config:
    config = tiny_model().copy_tree().finalize().block
    config.attn.num_heads = HEADS
    return config


@pytest.mark.parametrize(
    "config",
    [
        LayerNorm.Config(channels_in=WIDTH),
        _block().attn,
        _block().ffn,
        Mlp.Config(channels_in=WIDTH, dropout=0.0),
        _block(),
    ],
    ids=["norm", "attention", "mlp", "mlp_without_dropout", "block"],
)
def test_each_piece_costs_what_torch_measures(
    config: LayerNorm.Config | CausalSelfAttention.Config | Mlp.Config | Block.Config,
) -> None:
    assert_cost_matches_torch(
        config,
        # Inside the model every piece's input carries a gradient.
        build_input=lambda: torch.randn(BATCH, LENGTH, WIDTH).requires_grad_(),
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )


def test_the_model_costs_what_torch_measures_with_its_head_tied() -> None:
    measured = assert_cost_matches_torch(
        tiny_model(),
        build_input=lambda: torch.randint(VOCAB, (BATCH, LENGTH)),
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )
    # The table is the head's: owned once, by the head.
    assert measured.params == sum(p.numel() for p in tiny_model().make().parameters())


def test_the_baseline_shape_counts_nanogpt_s_weights() -> None:
    with torch.device("meta"):
        model = NanoGpt.Config().make()
    c, layers = 384, 6
    blocks = layers * (2 * c + 12 * c * c)
    total = 65 * c + 256 * c + blocks + c
    assert sum(p.numel() for p in model.parameters()) == total == 10_745_088
    # The reference prints get_num_params(), which leaves out the position table.
    assert total - 256 * c == 10_646_784


def test_the_head_is_the_token_table() -> None:
    model = tiny_model().make()
    assert model.lm_head.weight is model.embed.weight
    names = [name for name, _ in model.named_parameters()]
    assert "embed.weight" in names
    assert "lm_head.weight" not in names


def test_parameters_register_in_the_reference_s_order() -> None:
    names = [name for name, _ in tiny_model().make().named_parameters()]
    block = ["norm1.weight", "attn.proj_qkv.weight", "attn.proj_out.weight"]
    block += ["norm2.weight", "ffn.proj_in.weight", "ffn.proj_out.weight"]
    expected = ["embed.weight", "positions.weight"]
    expected += [f"blocks.{i}.{name}" for i in range(LAYERS) for name in block]
    assert names == [*expected, "norm_out.weight"]


def test_the_model_propagates_width_and_dropout_into_its_blocks() -> None:
    config = tiny_model()
    config.dropout = 0.3
    final = config.copy_tree().finalize()
    block = final.block
    assert (block.channels_in, block.dropout) == (WIDTH, 0.3)
    for part in (block.norm1, block.attn, block.norm2, block.ffn):
        assert part.channels_in == WIDTH
    assert (block.attn.dropout, block.ffn.dropout) == (0.3, 0.3)
    config.block.dropout = 0.1
    config.block.attn.dropout = 0.0
    final = config.copy_tree().finalize()
    assert (final.block.dropout, final.block.attn.dropout, final.block.ffn.dropout) == (
        0.1,
        0.0,
        0.1,
    )


def test_initialization_and_forward_match_the_golden() -> None:
    """Pin OUR initialization and forward on the tiny model, bit for bit.

    Minted from this code after ``scripts/nanogpt_parity.py`` proved it equal to
    nanoGPT at full size; this test compares with that snapshot, not with
    nanoGPT.
    """
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        _ = torch.manual_seed(42)
        model = tiny_model().make().eval()
        record = {name: p.detach().clone() for name, p in model.named_parameters()}
        with torch.inference_mode():
            record["logits"] = model(weyl_randint(0, VOCAB, (BATCH, LENGTH)))
    assert_tensor_golden(_CWD / "testdata" / "model.pt", record)


def test_the_golden_detects_a_one_ulp_change() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        _ = torch.manual_seed(42)
        model = tiny_model().make().eval()
        record = {name: p.detach().clone() for name, p in model.named_parameters()}
        with torch.inference_mode():
            record["logits"] = model(weyl_randint(0, VOCAB, (BATCH, LENGTH)))
    record["norm_out.weight"] = torch.nextafter(
        record["norm_out.weight"],
        torch.full_like(record["norm_out.weight"], math.inf),
    )
    with expect_golden_mismatch("norm_out.weight"):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", record)


def test_initialization_is_gpt2_s() -> None:
    # Wide enough that each standard deviation is estimated to within 1%.
    config = NanoGpt.Config(max_seq_len=8, channels_in=64)
    config.block.attn.num_heads = 4
    with torch.random.fork_rng(devices=[]):
        _ = torch.manual_seed(0)
        model = config.make()
    projections = [
        p for n, p in model.named_parameters() if n.endswith("proj_out.weight")
    ]
    others = [
        p
        for n, p in model.named_parameters()
        if p.ndim == 2 and not n.endswith("proj_out.weight")
    ]
    assert len(projections) == 12
    std = torch.cat([p.flatten() for p in projections]).std().item()
    assert std == pytest.approx(0.02 / 12**0.5, rel=0.01)
    assert torch.cat([p.flatten() for p in others]).std().item() == pytest.approx(
        0.02,
        rel=0.01,
    )
    norms = [p for p in model.parameters() if p.ndim == 1]
    assert all(torch.equal(p, torch.ones_like(p)) for p in norms)


def test_layer_norm_scales_without_a_bias() -> None:
    norm = LayerNorm.Config(channels_in=WIDTH).make()
    with torch.no_grad():
        norm.weight.copy_(torch.arange(1.0, WIDTH + 1))
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    expected = (x - mean) / torch.sqrt(var + 1e-5) * norm.weight.double()
    torch.testing.assert_close(norm.double()(x), expected)


def test_attention_is_causal_multi_head_softmax() -> None:
    config = CausalSelfAttention.Config(channels_in=WIDTH, num_heads=HEADS, dropout=0.0)
    attention = config.make().double().eval()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    q, k, v = attention.proj_qkv(x).split(WIDTH, dim=2)
    head = WIDTH // HEADS
    mask = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
    outs: list[torch.Tensor] = []
    for h in range(HEADS):
        cols = slice(h * head, (h + 1) * head)
        scores = q[..., cols] @ k[..., cols].transpose(1, 2) / head**0.5
        weights = scores.masked_fill(~mask, -math.inf).softmax(-1)
        outs.append(weights @ v[..., cols])
    expected = attention.proj_out(torch.cat(outs, dim=-1))
    torch.testing.assert_close(attention(x), expected)


def test_attention_refuses_heads_that_do_not_divide_the_width() -> None:
    config = CausalSelfAttention.Config(channels_in=WIDTH, num_heads=3, dropout=0.0)
    with pytest.raises(ValueError, match="3 heads do not divide width 10"):
        config.make()


def test_the_mlp_is_four_times_wide_with_exact_gelu() -> None:
    mlp = Mlp.Config(channels_in=WIDTH, dropout=0.0).make().double().eval()
    assert mlp.proj_in.weight.shape == (4 * WIDTH, WIDTH)
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    expected = mlp.proj_out(functional.gelu(mlp.proj_in(x)))
    torch.testing.assert_close(mlp(x), expected)


def test_a_block_is_pre_norm_attention_then_mlp() -> None:
    config = Block.Config(channels_in=WIDTH, dropout=0.0)
    config.attn.num_heads = HEADS
    block = config.copy_tree().finalize().make().double().eval()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    h = x + block.attn(block.norm1(x))
    torch.testing.assert_close(block(x), h + block.ffn(block.norm2(h)))


def test_the_model_sums_token_and_position_then_reads_the_tied_head() -> None:
    model = tiny_model().make().double().eval()
    tokens = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    x = model.embed(tokens) + model.positions(torch.arange(LENGTH))
    for block in model.blocks:
        x = block(x)
    expected = model.norm_out(x) @ model.embed.weight.T
    torch.testing.assert_close(model(tokens), expected)


def test_dropout_acts_only_in_training() -> None:
    config = tiny_model()
    config.dropout = 0.5
    model = config.make()
    tokens = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    model.eval()
    torch.testing.assert_close(model(tokens), model(tokens))
    model.train()
    assert not torch.equal(model(tokens), model(tokens))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
