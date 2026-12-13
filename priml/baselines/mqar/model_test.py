from __future__ import annotations

from pathlib import Path
from typing import Final, TypedDict, cast

import math

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.mqar.model import (
    Block,
    DropPath,
    Mha,
    SelfAttention,
    TokenEmbeddings,
    ZoologyLm,
    init_weights,
)
from priml.cost import Cost, cost, elementwise_cost, matmul_cost
from priml.math.probability import weyl_randint, weyl_randn
from priml.model.attention.kernel import attention_kernel_cost
from priml.model.embedding import Embedding
from priml.model.norm import LayerNorm
from priml.model.special import dropout_cost
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.cost import assert_cost_matches_torch
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


_CWD: Final[Path] = Path(__file__).resolve().parent

VOCAB: Final = 11
LENGTH: Final = 5
BATCH: Final = 6
"""Not 3, the fused q/k/v axis it would meet in ``SelfAttention``."""

WIDTH: Final = 8
HEADS: Final = 2
LAYERS: Final = 2


def tiny_model() -> ZoologyLm.Config:
    """``exp000``'s model at small, distinct sizes: every piece still runs."""
    config = ZoologyLm.Config()
    config.vocab_size = VOCAB
    config.max_seq_len = LENGTH
    config.channels_in = WIDTH
    mixer = config.block.mixer = Mha.Config()
    mixer.num_heads = HEADS
    mixer.dropout = 0.1
    return config


def _record() -> dict[str, Tensor]:
    """Parameters after a seeded init, and logits in eval and in train mode."""
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        _ = torch.manual_seed(42)
        model = tiny_model().make()
        record = {name: p.detach().clone() for name, p in model.named_parameters()}
        tokens = weyl_randint(0, VOCAB, (BATCH, LENGTH))
        with torch.no_grad():
            record["eval"] = model.eval()(tokens)
            record["train"] = model.train()(tokens)
    return record


def test_initialization_and_forward_match_the_golden() -> None:
    """Pin OUR initialization and forward on the tiny model, bit for bit.

    Minted from this code after ``scripts/zoology_parity.py`` proved it equal
    to Zoology's at full size; this test compares with that snapshot only.
    """
    assert_tensor_golden(_CWD / "testdata" / "model.pt", _record())


def test_the_golden_detects_a_one_ulp_change() -> None:
    record = _record()
    weight = record["backbone.norm_out.weight"]
    record["backbone.norm_out.weight"] = torch.nextafter(
        weight,
        torch.full_like(weight, math.inf),
    )
    with expect_golden_mismatch("backbone.norm_out.weight"):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", record)


def _block(depth: int) -> Block.Config:
    config = tiny_model().copy_tree().finalize().block
    config.depth = depth
    config.dropout_resid = 0.2
    return config


@pytest.mark.parametrize(
    "config",
    [
        Mha.Config(channels_in=WIDTH, num_heads=HEADS, dropout=0.1),
        Mha.Config(channels_in=WIDTH, num_heads=HEADS, bias=False),
        _block(0),
        _block(1),
    ],
    ids=["mha", "mha_without_bias_or_dropout", "first_block", "later_block"],
)
def test_each_piece_costs_what_torch_measures(
    config: Mha.Config | Block.Config,
) -> None:
    def run(module: nn.Module, x: Tensor) -> Tensor:
        if isinstance(module, Mha):
            return module(x)
        assert isinstance(module, Block)
        out, residual = module(x, x * 2)
        return out + residual

    assert_cost_matches_torch(
        config,
        # Inside the model every piece's input carries a gradient.
        build_input=lambda: weyl_randn(BATCH, LENGTH, WIDTH).requires_grad_(),
        run=run,
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )


def test_the_kernel_costs_what_torch_measures() -> None:
    assert_cost_matches_torch(
        SelfAttention.Config(dropout=0.1),
        build_input=lambda: weyl_randn(
            BATCH,
            LENGTH,
            3,
            HEADS,
            WIDTH // HEADS,
        ).requires_grad_(),
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
        num_heads=HEADS,
        channels_head=WIDTH // HEADS,
    )


@pytest.mark.parametrize("positions", [LENGTH, 0], ids=["placed", "unplaced"])
def test_the_model_costs_what_torch_measures_with_its_head_tied(positions: int) -> None:
    config = tiny_model()
    config.max_seq_len = positions
    measured = assert_cost_matches_torch(
        config,
        build_input=lambda: weyl_randint(0, VOCAB, (BATCH, LENGTH)),
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )
    # The table is the head's: owned once, by the head.
    assert measured.params == sum(p.numel() for p in config.make().parameters())


ROWS: Final = BATCH * LENGTH
ELEMENTS: Final = ROWS * WIDTH


def _residual(dtype: torch.dtype | None) -> Cost:
    """One residual sum over the stream: two inputs, nothing back."""
    return elementwise_cost(
        primal=ELEMENTS,
        adjoint=0,
        channels=WIDTH,
        rows=ROWS,
        dtype=dtype,
        inputs=2,
    )


def _dropout(rate: float, *, masks: int, dtype: torch.dtype | None) -> Cost:
    return dropout_cost(rate, elements=ELEMENTS, masks=masks, dtype=dtype)


def _norm(dtype: torch.dtype | None) -> Cost:
    return LayerNorm.Config(channels_in=WIDTH, elementwise_affine=True).cost(
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=dtype,
    )


class _Shape(TypedDict):
    seq_len: int
    batch_size: int
    dtype: torch.dtype | None


def _shape(dtype: torch.dtype | None) -> _Shape:
    return {"seq_len": LENGTH, "batch_size": BATCH, "dtype": dtype}


RATES: Final = (0.1, 0.2, 0.3)
"""Embedding dropout, residual dropout, and drop path: nonzero and distinct."""


def _rated_block(depth: int, rates: tuple[float, float, float] = RATES) -> Block.Config:
    """Return a finalized block at ``depth`` with ``rates`` (see :data:`RATES`)."""
    config = tiny_model()
    config.dropout_embed, config.dropout_resid, config.drop_path = rates
    block = config.copy_tree().finalize().block
    block.depth = depth
    return block


def test_the_kernel_cost_is_both_products_the_scale_and_the_mask() -> None:
    dtype = torch.float64
    channels_head = WIDTH // HEADS
    expected = (
        attention_kernel_cost(
            seq_len=LENGTH,
            batch_size=BATCH,
            dtype=dtype,
            num_heads=HEADS,
            channels_head=channels_head,
            dropout_p=0.1,
        )
        # ``k * scale``: every key once, and its gradient once.
        + elementwise_cost(
            primal=ELEMENTS,
            adjoint=ELEMENTS,
            channels=WIDTH,
            rows=ROWS,
            dtype=dtype,
        )
        # The mask added to each of the heads x keys scores of every query.
        + elementwise_cost(
            primal=ROWS * HEADS * LENGTH,
            adjoint=0,
            channels=HEADS * LENGTH,
            rows=ROWS,
            dtype=dtype,
            inputs=2,
        )
    )
    measured = SelfAttention.Config(dropout=0.1).cost(
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=dtype,
        num_heads=HEADS,
        channels_head=channels_head,
    )
    assert measured == expected


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
def test_mha_cost_is_its_projections_around_the_kernel(*, bias: bool) -> None:
    dtype = torch.float64
    config = Mha.Config(channels_in=WIDTH, num_heads=HEADS, bias=bias, dropout=0.1)
    expected = (
        matmul_cost(
            channels_in=WIDTH,
            channels_out=3 * WIDTH,
            bias=bias,
            rows=ROWS,
            dtype=dtype,
        )
        + SelfAttention.Config(dropout=0.1).cost(
            **_shape(dtype),
            num_heads=HEADS,
            channels_head=WIDTH // HEADS,
        )
        # The output projection always has a bias.
        + matmul_cost(
            channels_in=WIDTH,
            channels_out=WIDTH,
            bias=True,
            rows=ROWS,
            dtype=dtype,
        )
    )
    assert config.cost(**_shape(dtype)) == expected


@pytest.mark.parametrize("depth", [0, 1], ids=["first", "later"])
@pytest.mark.parametrize(
    "rates",
    # A dropout's cost does not depend on a nonzero rate, so only a zero tells
    # which rate a term reads.
    [RATES, (0.0, 0.2, 0.0), (0.1, 0.0, 0.3)],
    ids=["all", "resid_only", "no_resid"],
)
@pytest.mark.parametrize("ffn", [False, True], ids=["no_ffn", "ffn"])
def test_block_cost_is_each_dropout_sum_norm_and_mixer(
    depth: int,
    rates: tuple[float, float, float],
    *,
    ffn: bool,
) -> None:
    """Drop path draws one mask per example; dropout one per value."""
    dtype = torch.float64
    config = _rated_block(depth, rates)
    if ffn:
        # Any priced state mixer; the paper's runs have none.
        config.ffn = Mha.Config(channels_in=WIDTH, num_heads=HEADS)
    embed, resid, path = rates
    drop_path = _dropout(path, masks=BATCH, dtype=dtype)
    expected = (
        _dropout(embed if depth == 0 else resid, masks=ELEMENTS, dtype=dtype)
        + drop_path
        + _norm(dtype)
        + cost(config.mixer, **_shape(dtype))
        + _dropout(resid, masks=ELEMENTS, dtype=dtype)
        + drop_path
        + _residual(dtype)
        + _norm(dtype)
        + cost(config.ffn, **_shape(dtype))
    )
    # The first block starts the residual from its input: no first sum.
    if depth > 0:
        expected += _residual(dtype)
    assert config.cost(**_shape(dtype)) == expected


@pytest.mark.parametrize("positions", [LENGTH, 0], ids=["placed", "unplaced"])
@pytest.mark.parametrize("resid", [0.2, 0.0], ids=["resid", "no_resid"])
def test_model_cost_is_lookups_blocks_and_the_tied_head(
    positions: int,
    resid: float,
) -> None:
    dtype = torch.float64
    config = tiny_model()
    config.max_seq_len = positions
    config.dropout_resid = resid
    config.drop_path = 0.3
    finalized = config.copy_tree().finalize()
    words = Embedding.Config(channels_in=VOCAB, channels_out=WIDTH)
    # The table is the head's, so the lookup owns no parameters.
    expected = Cost(cells=cost(words, **_shape(dtype)).cells)
    if positions:
        table = Embedding.Config(channels_in=positions, channels_out=WIDTH)
        # One row per position, broadcast over the batch by a residual sum.
        expected += cost(table, seq_len=LENGTH, batch_size=1, dtype=dtype)
        expected += _residual(dtype)
    for depth in range(LAYERS):
        block = finalized.block.copy_tree()
        block.depth = depth
        expected += cost(block, **_shape(dtype))
    expected += (
        _dropout(resid, masks=ELEMENTS, dtype=dtype)
        + _residual(dtype)
        + _norm(dtype)
        + matmul_cost(channels_in=WIDTH, channels_out=VOCAB, rows=ROWS, dtype=dtype)
    )
    assert finalized.cost(**_shape(dtype)) == expected


@pytest.mark.parametrize(
    "config",
    [
        Mha.Config(channels_in=WIDTH, num_heads=HEADS, dropout=0.1),
        _rated_block(0),
        _rated_block(1),
        tiny_model(),
    ],
    ids=["mha", "first_block", "later_block", "model"],
)
def test_cost_is_priced_at_its_dtype(
    config: Mha.Config | Block.Config | ZoologyLm.Config,
) -> None:
    finalized = config.copy_tree().finalize()
    single = cost(finalized, **_shape(torch.float32))
    double = cost(finalized, **_shape(torch.float64))
    # Every activation cell, products, sums, norms, dropouts, and lookups, moves
    # twice the bytes; the token ids stay int64 whatever the activations are.
    assert (
        double["bytes", torch.float64].sum() == 2 * single["bytes", torch.float32].sum()
    )
    assert double["bytes", torch.float32].sum() == 0
    assert double["bytes", torch.int64].sum() == single["bytes", torch.int64].sum()
    assert double["flops", torch.float64].sum() == single["flops"].sum()


def test_parameters_register_in_the_reference_s_order() -> None:
    names = [name for name, _ in tiny_model().make().named_parameters()]
    block = [
        "mixer.proj_qkv.weight",
        "mixer.proj_qkv.bias",
        "mixer.proj_out.weight",
        "mixer.proj_out.bias",
        "norm1.weight",
        "norm1.bias",
        "norm2.weight",
        "norm2.bias",
    ]
    expected = ["backbone.embed.word.weight", "backbone.embed.positions.weight"]
    expected += [f"backbone.blocks.{i}.{name}" for i in range(LAYERS) for name in block]
    assert names == [*expected, "backbone.norm_out.weight", "backbone.norm_out.bias"]


def test_the_head_is_the_token_table() -> None:
    model = tiny_model().make()
    assert model.lm_head.weight is model.backbone.embed.word.weight


def test_the_model_propagates_its_sizes_and_rates_into_every_block() -> None:
    config = tiny_model()
    config.dropout_embed = 0.3
    config.dropout_resid = 0.2
    config.drop_path = 0.4
    block = config.copy_tree().finalize().block
    assert (block.channels_in, block.dropout_embed, block.dropout_resid) == (
        WIDTH,
        0.3,
        0.2,
    )
    assert block.drop_path == 0.4
    mixer = block.mixer
    assert isinstance(mixer, Mha.Config)
    assert mixer.channels_in == WIDTH
    config.block.dropout_resid = 0.1
    assert config.copy_tree().finalize().block.dropout_resid == 0.1


def test_the_first_block_drops_its_input_at_the_embedding_rate() -> None:
    config = tiny_model()
    config.dropout_resid = 0.2
    blocks = config.make().backbone.blocks
    rates = [
        (block.dropout1.p, block.dropout2.p)
        for block in blocks
        if isinstance(block, Block)
    ]
    assert rates == [(0.1, 0.2), (0.2, 0.2)]


def test_initialization_scales_the_attention_output_by_depth() -> None:
    """Every linear and table at std 0.02; each output projection at 0.02 / 2."""
    config = ZoologyLm.Config()
    config.vocab_size = 64
    config.channels_in = 64
    with torch.random.fork_rng(devices=[]):
        _ = torch.manual_seed(0)
        model = config.make()
    outputs = [p for n, p in model.named_parameters() if n.endswith("proj_out.weight")]
    others = [
        p
        for n, p in model.named_parameters()
        if p.ndim == 2 and not n.endswith("proj_out.weight")
    ]
    assert len(outputs) == 2
    std = torch.cat([p.flatten() for p in outputs]).std().item()
    assert std == pytest.approx(0.02 / 2, rel=0.05)
    assert torch.cat([p.flatten() for p in others]).std().item() == pytest.approx(
        0.02,
        rel=0.05,
    )
    biases = [p for n, p in model.named_parameters() if n.endswith("proj_qkv.bias")]
    assert all(torch.equal(p, torch.zeros_like(p)) for p in biases)


def test_init_weights_redraws_only_the_module_it_visits_and_projections_beneath() -> (
    None
):
    """Their ``_init_weights``: a container redraws only its residual projections."""
    mixer = Mha.Config(channels_in=WIDTH, num_heads=HEADS).make()
    before = {n: p.detach().clone() for n, p in mixer.named_parameters()}
    init_weights(mixer, num_layers=LAYERS)
    after = dict(mixer.named_parameters())
    assert torch.equal(after["proj_qkv.weight"], before["proj_qkv.weight"])
    assert not torch.equal(after["proj_out.weight"], before["proj_out.weight"])
    assert torch.equal(after["proj_out.bias"], before["proj_out.bias"])
    linear = nn.Linear(WIDTH, 3)
    init_weights(linear, num_layers=LAYERS)
    assert linear.bias is not None
    assert torch.equal(linear.bias, torch.zeros(3))
    table = nn.Embedding(VOCAB, WIDTH)
    old = table.weight.detach().clone()
    init_weights(table, num_layers=LAYERS)
    assert not torch.equal(table.weight, old)


def test_attention_is_causal_softmax_with_their_additive_mask() -> None:
    attention = SelfAttention.Config(dropout=0.5).make().eval()
    qkv = weyl_randn(BATCH, LENGTH, 3, HEADS, WIDTH // HEADS).double()
    q, k, v = qkv.unbind(dim=2)
    scores = torch.einsum("bthd,bshd->bhts", q, k) / (WIDTH // HEADS) ** 0.5
    mask = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
    weights = scores.masked_fill(~mask, -math.inf).softmax(-1)
    expected = torch.einsum("bhts,bshd->bthd", weights, v)
    torch.testing.assert_close(attention(qkv), expected)


def test_attention_dropout_acts_only_in_training() -> None:
    attention = SelfAttention.Config(dropout=0.5).make()
    qkv = weyl_randn(BATCH, LENGTH, 3, HEADS, WIDTH // HEADS)
    assert not torch.equal(attention.train()(qkv), attention.eval()(qkv))
    torch.testing.assert_close(attention.eval()(qkv), attention.eval()(qkv))


def test_mha_splits_heads_from_one_fused_projection() -> None:
    mixer = Mha.Config(channels_in=WIDTH, num_heads=HEADS).make().double().eval()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    qkv = mixer.proj_qkv(x).view(BATCH, LENGTH, 3, HEADS, WIDTH // HEADS)
    context = mixer.attend(qkv).reshape(BATCH, LENGTH, WIDTH)
    torch.testing.assert_close(mixer(x), mixer.proj_out(context))
    assert mixer.proj_qkv.bias is not None
    assert Mha.Config(channels_in=WIDTH, bias=False).make().proj_qkv.bias is None


def test_mha_refuses_heads_that_do_not_divide_the_width() -> None:
    with pytest.raises(ValueError, match="3 heads do not divide width 8"):
        Mha.Config(channels_in=WIDTH, num_heads=3).make()


def test_drop_path_drops_whole_examples_and_rescales_survivors() -> None:
    drop = DropPath(0.5)
    x = torch.ones(BATCH + 5, LENGTH, WIDTH)
    torch.manual_seed(0)
    out = drop(x)
    kept = out.flatten(1).amax(dim=1)
    assert set(kept.tolist()) == {0.0, 2.0}
    assert torch.equal(out, kept[:, None, None].expand_as(out))
    assert drop.eval()(x) is x
    assert DropPath(0.0)(x) is x
    assert torch.equal(DropPath(1.0)(x), torch.zeros_like(x))


@pytest.mark.parametrize("rate", [-0.1, 1.1])
def test_drop_path_refuses_a_rate_outside_zero_to_one(rate: float) -> None:
    with pytest.raises(ValueError, match="must be in"):
        DropPath(rate)


def test_a_block_adds_each_mixer_to_the_residual_it_carries() -> None:
    config = Block.Config(channels_in=WIDTH, depth=1, dropout_embed=0.0)
    config.dropout_resid = config.drop_path = 0.0
    block = config.copy_tree().finalize().make().double().eval()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    carried = weyl_randn(BATCH, LENGTH, WIDTH).double() + 1
    residual = x + carried
    residual = cast(Tensor, block.mixer(block.norm1(residual))) + residual
    out, kept = block(x, carried)
    torch.testing.assert_close(kept, residual)
    torch.testing.assert_close(out, block.norm2(residual))
    first, kept = block(x, None)
    torch.testing.assert_close(kept, cast(Tensor, block.mixer(block.norm1(x))) + x)
    torch.testing.assert_close(first, block.norm2(kept))


def test_the_final_norm_takes_the_model_s_epsilon() -> None:
    config = tiny_model()
    config.eps = 1e-3
    assert config.make().backbone.norm_out.eps == 1e-3


def test_one_position_is_a_table() -> None:
    # 1 is the boundary under test: their table exists for any length above 0.
    table = TokenEmbeddings(vocab_size=VOCAB, channels=WIDTH, max_seq_len=1)
    assert table.positions is not None


def test_the_table_adds_positions_only_when_it_has_them() -> None:
    tokens = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    plain = TokenEmbeddings(vocab_size=VOCAB, channels=WIDTH, max_seq_len=0)
    assert plain.positions is None
    torch.testing.assert_close(plain(tokens), plain.word(tokens))
    placed = TokenEmbeddings(vocab_size=VOCAB, channels=WIDTH, max_seq_len=LENGTH)
    assert placed.positions is not None
    expected = placed.word(tokens) + placed.positions.weight
    torch.testing.assert_close(placed(tokens), expected)


def test_the_model_reads_the_tied_head_after_the_final_norm() -> None:
    model = tiny_model().make().double().eval()
    tokens = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    backbone = model.backbone
    first, second = (cast(Block, block) for block in backbone.blocks)
    x, residual = first(backbone.embed(tokens), None)
    x, residual = second(x, residual)
    stream = backbone.norm_out(x + residual)
    torch.testing.assert_close(model(tokens), stream @ backbone.embed.word.weight.T)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
