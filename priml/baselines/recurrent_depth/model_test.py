from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import math

from configgle import PartialConfig
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

import pytest
import torch

from priml.baselines.recurrent_depth.model import (
    Attention,
    GatedMlp,
    Linear,
    PoissonLognormalFilling,
    RecurrentGpt,
    RmsNorm,
    truncated_normal,
)
from priml.cost import cost, matmul_cost
from priml.math.probability import weyl_randint, weyl_randn
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.rope import rotation_cost
from priml.model.norm import RMSNorm
from priml.model.swiglu import silu
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.cost import assert_cost_matches_torch
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable

    from configgle import Makeable

    from priml.cost import Cost


_CWD: Final[Path] = Path(__file__).resolve().parent

VOCAB: Final = 7
LENGTH: Final = 5
BATCH: Final = 4
WIDTH: Final = 6
HEADS: Final = 3
HIDDEN: Final = 10
MEAN: Final = 2
BACKPROP: Final = 1
CORE: Final = 1


def tiny_model() -> RecurrentGpt.Config:
    """``exp_smoke``'s model at small, distinct sizes: every piece still runs.

    One block in each stack: a list of one still runs each stack's loop, and
    the core still runs ``n`` iterations without gradient and ``k`` with.
    """
    config = RecurrentGpt.Config()
    config.vocab_size = VOCAB
    config.channels_in = WIDTH
    config.num_layers_prelude = 1
    config.num_layers_core = CORE
    config.num_layers_coda = 1
    config.block.attn.num_heads = HEADS
    config.block.attn.num_heads_kv = HEADS
    config.block.ffn.channels_hidden = HIDDEN
    config.sampler.mean_recurrence = MEAN
    config.sampler.mean_backprop_depth = BACKPROP
    return config


def _sampler() -> PoissonLognormalFilling:
    config = PoissonLognormalFilling.Config()
    config.mean_recurrence = MEAN
    config.mean_backprop_depth = BACKPROP
    return config.make()


def test_the_sampler_fills_backprop_first_and_draws_one_float_from_torch() -> None:
    sampler = _sampler()
    seen: set[int] = set()
    for step in range(1, 40):
        torch.manual_seed(0)
        n, k = sampler(step, training=True)
        after = torch.get_rng_state()
        torch.manual_seed(0)
        torch.rand((1,))
        assert torch.equal(after, torch.get_rng_state())
        assert (n.shape, k.shape, n.dtype, k.dtype) == (
            (1,),
            (1,),
            torch.long,
            torch.long,
        )
        total = int(n) + int(k)
        assert int(k) == min(BACKPROP, total)
        assert int(n) == max(total - BACKPROP, 0)
        seen.add(total)
        again = sampler(step, training=True)
        assert torch.equal(again[0], n)
        assert torch.equal(again[1], k)
    # A Poisson around 3, plus one: shallow and deep draws both occur.
    assert min(seen) <= BACKPROP < max(seen)


def test_the_sampler_draws_their_counts_for_the_paper_s_run() -> None:
    sampler = PoissonLognormalFilling.Config().make()
    # Their sampler's (n, k) at steps 1-7, from recpre_reference.py's dump.
    theirs = [(21, 8), (21, 8), (25, 8), (44, 8), (32, 8), (8, 8), (27, 8)]
    drawn = [sampler(step, training=True) for step in range(1, 8)]
    assert [(int(n), int(k)) for n, k in drawn] == theirs
    # The seed wraps at 2^31 - 1, so a step that far on draws the same.
    wrapped = [sampler(step + 2**31 - 1, training=True) for step in range(1, 8)]
    assert [(int(n), int(k)) for n, k in wrapped] == theirs


def test_the_sampler_centers_on_the_backprop_depth_when_nothing_precedes_it() -> None:
    config = PoissonLognormalFilling.Config()
    config.mean_recurrence = config.mean_backprop_depth = BACKPROP + 2
    sampler = config.make()
    drawn: list[tuple[int, int]] = []
    expected: list[tuple[int, int]] = []
    for step in range(1, 9):
        n, k = sampler(step, training=True)
        drawn.append((int(n) + int(k), int(k)))
        generator = torch.Generator()
        generator.manual_seed(514_229 + step)
        # `t` = 0: tau ~ N(log(s) - sigma^2 / 2, sigma), r ~ Poisson(e^tau) + 1.
        rate = torch.zeros(1).log_normal_(
            mean=math.log(BACKPROP + 2) - 0.125,
            std=0.5,
            generator=generator,
        )
        total = int(torch.poisson(rate, generator=generator)) + 1
        expected.append((total, min(total, BACKPROP + 2)))
    assert drawn == expected


def test_the_sampler_outside_training_runs_the_mean_without_gradient() -> None:
    torch.manual_seed(0)
    n, k = _sampler()(5, training=False)
    after = torch.get_rng_state()
    torch.manual_seed(0)
    torch.rand((1,))
    assert torch.equal(after, torch.get_rng_state())
    assert (n.item(), k.item(), n.dtype, k.dtype) == (MEAN, 0, torch.long, torch.long)


def test_the_norm_divides_by_the_float32_rms_then_scales() -> None:
    norm = RmsNorm.Config(channels_in=WIDTH, eps=1e-3).make()
    with torch.no_grad():
        norm.weight.copy_(torch.arange(1.0, WIDTH + 1))
    x = weyl_randn(BATCH, LENGTH, WIDTH)
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-3) * norm.weight
    assert torch.equal(norm(x), expected)
    half = x.to(torch.bfloat16)
    wide = half.float()
    rounded = (wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + 1e-3)).to(
        torch.bfloat16,
    )
    assert torch.equal(norm(half), rounded * norm.weight)


def test_a_linear_draws_only_its_own_initializer() -> None:
    torch.manual_seed(0)
    before = torch.get_rng_state()
    layer = Linear(WIDTH, HIDDEN, init_weight=torch.nn.init.ones_)
    assert torch.equal(before, torch.get_rng_state())
    assert layer.bias is None
    assert torch.equal(layer.weight, torch.ones(HIDDEN, WIDTH))


def test_attention_is_causal_softmax_over_biased_interleaved_rotary_heads() -> None:
    config = Attention.Config(channels_in=WIDTH, num_heads=HEADS, num_heads_kv=HEADS)
    config.std = config.std_out = 0.5
    attention = config.make()
    with torch.no_grad():
        attention.bias_qk.copy_(weyl_randn(2, 1, HEADS, WIDTH // HEADS, salt=1))
    x = weyl_randn(BATCH, LENGTH, WIDTH)
    head = WIDTH // HEADS
    weight = attention.proj_qkv.weight.double()
    bias = attention.bias_qk.double()
    q, k, v = (x.double() @ weight.T).split(WIDTH, dim=-1)
    q = q.view(BATCH, LENGTH, HEADS, head) + bias[0]
    k = k.view(BATCH, LENGTH, HEADS, head) + bias[1]
    v = v.view(BATCH, LENGTH, HEADS, head)
    inv = 1.0 / 50_000.0 ** (torch.arange(0, head, 2).double() / head)
    angle = torch.arange(LENGTH).double()[:, None, None] * inv
    q, k = _rotate(q, angle), _rotate(k, angle)
    scores = torch.einsum("bshd,bthd->bhst", q, k) / head**0.5
    mask = torch.ones(LENGTH, LENGTH, dtype=torch.bool).tril()
    weights = scores.masked_fill(~mask, -math.inf).softmax(-1)
    y = torch.einsum("bhst,bthd->bshd", weights, v).reshape(BATCH, LENGTH, WIDTH)
    expected = y @ attention.proj_out.weight.double().T
    torch.testing.assert_close(attention(x).double(), expected, rtol=1e-5, atol=1e-6)


def test_fewer_key_heads_are_repeated_adjacently() -> None:
    config = Attention.Config(channels_in=8, num_heads=4, num_heads_kv=2)
    config.std = config.std_out = 0.5
    attention = config.make().double()
    assert attention.proj_qkv.weight.shape == (8 + 2 * 2 * 2, 8)
    x = weyl_randn(BATCH, LENGTH, 8).double()
    # Two kv heads repeated adjacently are four kv heads whose pairs share weights.
    wide = Attention.Config(channels_in=8, num_heads=4, num_heads_kv=4)
    wide.std = wide.std_out = 0.5
    full = wide.make().double()
    weight = attention.proj_qkv.weight
    q, k, v = weight.split([8, 4, 4], dim=0)
    repeat = [k[0:2], k[0:2], k[2:4], k[2:4]]
    repeat_v = [v[0:2], v[0:2], v[2:4], v[2:4]]
    with torch.no_grad():
        full.proj_qkv.weight.copy_(torch.cat([q, *repeat, *repeat_v]))
        full.proj_out.weight.copy_(attention.proj_out.weight)
        full.bias_qk.copy_(attention.bias_qk)
    torch.testing.assert_close(attention(x), full(x))


def _activations() -> Tensor:
    """Return a block's input, which carries gradient as a block's input does."""
    return weyl_randn(BATCH, LENGTH, WIDTH).requires_grad_()


def _priced(
    config: Makeable[nn.Module],
    *,
    build_input: Callable[[], Tensor] = _activations,
    run: Callable[[nn.Module, Tensor], Tensor] | None = None,
) -> Cost:
    """Return ``config``'s cost at the test sizes, once torch has agreed with it."""
    return assert_cost_matches_torch(
        config,
        build_input=build_input,
        run=run,
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )


# Costs are checked with the unfused kernel, as priml checks its own attention:
# the fused kernel shares the cost and its backward recomputes the scores, which
# the counter counts and the MFU convention does not.
def test_attention_s_cost_is_torch_s_products() -> None:
    analytical: list[Cost] = []
    # One key head of three repeated: the only divisor below HEADS.
    for num_heads_kv in (HEADS, 1):
        config = Attention.Config(
            channels_in=WIDTH,
            num_heads=HEADS,
            num_heads_kv=num_heads_kv,
        )
        config.std = config.std_out = 0.5
        config.kernel = SdpaNaive.Config()
        analytical.append(_priced(config))
    full, shared = analytical
    # The copy reads both kv heads' one head and writes all three; the adjoint
    # sums the copies back into the one.
    copied = BATCH * LENGTH * (2 * 2 + 2 * WIDTH) * 4
    for phase, kernel in (("primal", "elementwise"), ("adjoint", "reduction")):
        extra = (
            shared["bytes", phase, kernel].sum() - full["bytes", phase, kernel].sum()
        )
        assert extra == copied


def test_the_norm_and_mlp_cost_is_torch_s_products() -> None:
    norm = RmsNorm.Config(channels_in=WIDTH)
    assert _priced(norm).params == WIDTH
    mlp = GatedMlp.Config(channels_in=WIDTH, channels_hidden=HIDDEN)
    mlp.std = mlp.std_out = 0.5
    analytical = _priced(mlp)
    assert analytical["flops", "primal", "matmul"].sum() == 2 * BATCH * LENGTH * (
        WIDTH * 2 * HIDDEN + HIDDEN * WIDTH
    )


def test_a_block_s_cost_is_torch_s_products() -> None:
    block = tiny_model().copy_tree().finalize().block
    block.attn.kernel = SdpaNaive.Config()
    assert _priced(block).params == sum(p.numel() for p in block.make().parameters())


def test_the_model_s_cost_runs_the_mean_depth_without_then_with_gradient() -> None:
    config = tiny_model()
    config.block.attn.kernel = SdpaNaive.Config()
    analytical = _priced(
        config,
        build_input=lambda: weyl_randint(0, VOCAB, (BATCH, LENGTH)),
        # The sampler's mean: MEAN - BACKPROP iterations without gradient, then BACKPROP.
        run=lambda model, media: cast(RecurrentGpt, model)(
            media,
            torch.as_tensor([MEAN - BACKPROP, BACKPROP]),
        ),
    )
    one = _priced(config.copy_tree().finalize().block)
    rows = BATCH * LENGTH
    adapter = 2 * rows * 2 * WIDTH * WIDTH
    # Prelude and coda once each, both ways; the core MEAN times forward and
    # BACKPROP times back; the head's product, both ways.
    primal = one["flops", "primal", "matmul"].sum()
    adjoint = one["flops", "adjoint", "matmul"].sum()
    head = 2 * rows * WIDTH * VOCAB
    assert analytical["flops", "primal", "matmul"].sum() == (
        2 * primal + MEAN * CORE * primal + MEAN * adapter + head
    )
    assert analytical["flops", "adjoint", "matmul"].sum() == (
        2 * adjoint + BACKPROP * (CORE * adjoint + 2 * adapter) + 2 * head
    )


def _model() -> RecurrentGpt.Config:
    """Return the tiny model's config, finalized: every part priced at its sizes."""
    return tiny_model().copy_tree().finalize()


@pytest.mark.parametrize("name", ["norm", "attn", "ffn", "block", "model"])
def test_a_cost_is_priced_at_its_dtype(name: str) -> None:
    model = _model()
    config = {
        "norm": model.norm_out,
        "attn": model.block.attn,
        "ffn": model.block.ffn,
        "block": model.block,
        "model": model,
    }[name]
    single = cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=torch.float32)
    double = cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=torch.float64)
    # Every float cell, products, norms, gathers, and reductions alike, moves
    # twice the bytes; the rotary positions stay int64.
    floats = single["bytes", torch.float32].sum()
    assert floats > 0
    assert double["bytes", torch.float64].sum() == 2 * floats
    assert double["bytes", torch.float32].sum() == 0
    assert double["bytes", torch.int64] == single["bytes", torch.int64]
    assert double["flops", torch.float64].sum() == single["flops"].sum()


def _rest(total: Cost, *known: Cost) -> dict[tuple[object, ...], int]:
    """Return the cells of ``total`` that the ``known`` costs do not account for."""
    cells = dict(total.cells)
    for part in known:
        for key, value in part.cells.items():
            cells[key] = cells.get(key, 0) - value
    return {key: value for key, value in cells.items() if value}


_ROWS: Final = BATCH * LENGTH
_F32: Final = torch.float32
_BYTES: Final = 4


def _elementwise(
    phase: str,
    *,
    flops: int,
    elements: int,
) -> dict[tuple[object, ...], int]:
    """One elementwise cell pair: its operations and its float32 bytes."""
    return {
        ("flops", phase, "elementwise", _F32): flops,
        ("bytes", phase, "elementwise", _F32): _BYTES * elements,
    }


def test_the_norm_is_priml_s_affine_rms_norm() -> None:
    mine = cost(_model().norm_out, seq_len=LENGTH, batch_size=BATCH, dtype=None)
    priml = cost(
        RMSNorm.Config(channels_in=WIDTH, elementwise_affine=True),
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )
    assert mine == priml


def test_the_mlp_counts_its_gate_once_each_way() -> None:
    total = cost(_model().block.ffn, seq_len=LENGTH, batch_size=BATCH, dtype=None)
    elements = _ROWS * HIDDEN
    rest = _rest(
        total,
        matmul_cost(channels_in=WIDTH, channels_out=2 * HIDDEN, rows=_ROWS),
        matmul_cost(channels_in=HIDDEN, channels_out=WIDTH, rows=_ROWS),
        cost(silu, channels=elements, dtype=None),
    )
    # ``silu(gate) * value``: one product, read two and write one; back, two
    # products, read three and write two.
    assert rest == (
        _elementwise("primal", flops=elements, elements=3 * elements)
        | _elementwise("adjoint", flops=2 * elements, elements=5 * elements)
    )


def test_attention_counts_its_q_and_k_biases_and_its_rotation() -> None:
    config = _model().block.attn
    total = cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=None)
    head = WIDTH // HEADS
    rest = _rest(
        total,
        matmul_cost(channels_in=WIDTH, channels_out=3 * WIDTH, rows=_ROWS),
        matmul_cost(channels_in=WIDTH, channels_out=WIDTH, rows=_ROWS),
        cost(
            config.kernel,
            seq_len=LENGTH,
            batch_size=BATCH,
            dtype=None,
            num_heads=HEADS,
            channels_head=head,
        ),
        cost(config.rope, seq_len=LENGTH, batch_size=BATCH, dtype=None),
        rotation_cost(
            config.rope,
            rows=_ROWS,
            dtype=None,
            channels_head=head,
            heads=2 * HEADS,
        ),
    )
    # The q and k biases: 2C adds a row; their gradient sums the rows.
    biases = 2 * WIDTH
    assert rest == (
        _elementwise(
            "primal",
            flops=_ROWS * biases,
            elements=2 * _ROWS * biases + biases,
        )
        | {
            ("bytes", "adjoint", "elementwise", _F32): _BYTES
            * (3 * _ROWS * biases + biases),
            ("flops", "adjoint", "reduction", _F32): biases * (_ROWS - 1),
            ("bytes", "adjoint", "reduction", _F32): _BYTES * (_ROWS * biases + biases),
        }
    )


def test_a_block_counts_its_two_residual_adds() -> None:
    config = _model().block
    total = cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=None)
    children = [
        cost(child, seq_len=LENGTH, batch_size=BATCH, dtype=None)
        for child in (
            config.norm1,
            config.attn,
            config.norm2,
            config.ffn,
            config.norm3,
            config.norm4,
        )
    ]
    elements = _ROWS * WIDTH
    # Two adds: one operation an element, read two and write one; back, the
    # gradient is read once and written to both summands.
    assert _rest(total, *children) == (
        _elementwise("primal", flops=2 * elements, elements=2 * 3 * elements)
        | {("bytes", "adjoint", "elementwise", _F32): _BYTES * 2 * 3 * elements}
    )


def test_the_model_counts_its_table_state_and_concatenations() -> None:
    config = _model()
    total = cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=None)
    bus = {"seq_len": LENGTH, "batch_size": BATCH}
    block = cost(config.block, dtype=None, **bus)
    adapter = matmul_cost(channels_in=2 * WIDTH, channels_out=WIDTH, rows=_ROWS)
    head = matmul_cost(channels_in=WIDTH, channels_out=VOCAB, rows=_ROWS)
    without = MEAN - BACKPROP
    rest = _rest(
        total,
        # Prelude and coda, then the core's iterations with gradient.
        block.tile(2 + BACKPROP * CORE),
        block.only("primal").tile(without * CORE),
        adapter.tile(BACKPROP),
        adapter.only("primal").tile(without),
        cost(config.norm_out, dtype=None, **bus).tile(2),
        head,
    )
    elements = _ROWS * WIDTH
    table = VOCAB * WIDTH
    expected = {
        # The lookup gathers rows; back, it scatter-adds them into the table.
        ("bytes", "primal", "selection", _F32): _BYTES * 2 * elements,
        ("flops", "adjoint", "selection", _F32): elements,
        ("bytes", "adjoint", "selection", _F32): _BYTES * (2 * elements + table),
        # The embedding scale, one product each way; the state's draw, redraw,
        # and scale, primal only; then a concatenation an iteration.
        ("flops", "primal", "elementwise", _F32): 2 * elements,
        ("bytes", "primal", "elementwise", _F32): _BYTES
        * (2 * elements + 4 * elements + MEAN * 4 * elements),
        ("flops", "adjoint", "elementwise", _F32): elements,
        ("bytes", "adjoint", "elementwise", _F32): _BYTES * 3 * elements,
    }
    assert rest == expected


def test_the_mlp_gates_the_second_half_by_silu_of_the_first() -> None:
    config = GatedMlp.Config(channels_in=WIDTH, channels_hidden=HIDDEN)
    config.std = config.std_out = 0.5
    mlp = config.make().double()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    gate, value = mlp.proj_in(x).chunk(2, dim=-1)
    torch.testing.assert_close(mlp(x), mlp.proj_out(functional.silu(gate) * value))


def test_a_block_norms_each_sublayer_before_and_after_its_residual() -> None:
    block = tiny_model().copy_tree().finalize().block.make().double()
    x = weyl_randn(BATCH, LENGTH, WIDTH).double()
    h = block.norm2(block.attn(block.norm1(x)) + x)
    torch.testing.assert_close(block(x), block.norm4(block.ffn(block.norm3(h)) + h))


def test_the_init_scales_are_takase_over_the_unrolled_depth() -> None:
    final = tiny_model().copy_tree().finalize()
    depth = 1 + 1 + CORE * MEAN
    std = cast(float, (2 / (5 * WIDTH)) ** 0.5)
    assert final.block.std == pytest.approx(std, rel=1e-15)
    assert final.block.std_out == pytest.approx(std / (2 * depth) ** 0.5, rel=1e-15)
    for child in (final.block.attn, final.block.ffn):
        assert (child.std, child.std_out) == (final.block.std, final.block.std_out)
    for norm in (final.block.norm1, final.block.norm4, final.norm_out):
        assert norm.channels_in == WIDTH
    config = tiny_model()
    config.block.std, config.block.std_out = 0.25, 0.125
    config.block.attn.std = 0.5
    final = config.copy_tree().finalize()
    assert (final.block.std, final.block.std_out) == (0.25, 0.125)
    assert (final.block.attn.std, final.block.ffn.std) == (0.5, 0.25)


def test_parameters_register_in_their_order_with_the_head_tied() -> None:
    model = tiny_model().make()
    assert model.mean_recurrence == MEAN
    assert model.lm_head.weight is model.embed.weight
    names = [name for name, _ in model.named_parameters()]
    # A module's own parameters come before its children's, so the q/k bias
    # leads its attention, as theirs does.
    block = [
        "norm1.weight",
        "attn.bias_qk",
        "attn.proj_qkv.weight",
        "attn.proj_out.weight",
        "norm2.weight",
        "ffn.proj_in.weight",
        "ffn.proj_out.weight",
        "norm3.weight",
        "norm4.weight",
    ]
    expected = ["embed.weight"]
    expected += [f"prelude.0.{n}" for n in block]
    expected += ["adapter.weight"]
    expected += [f"core.{i}.{n}" for i in range(CORE) for n in block]
    expected += [f"coda.0.{n}" for n in block]
    assert names == [*expected, "norm_out.weight"]


def test_only_the_last_k_iterations_carry_gradient() -> None:
    model = tiny_model().make()
    media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    for counts, reaches in (([2, 0], False), ([2, 1], True)):
        model.zero_grad()
        logits = model(media, torch.as_tensor(counts))
        logits.sum().backward()
        adapter = model.adapter.weight.grad
        assert (adapter is not None and bool(adapter.abs().sum() > 0)) is reaches
        assert model.embed.weight.grad is not None


def test_the_truncated_normal_is_cut_at_three_std_on_both_sides() -> None:
    torch.manual_seed(0)
    # Enough draws past 2.5 std on both sides that a moved cut shows.
    w = torch.empty(64, 64)
    truncated_normal(w, std=2.0)
    assert -6.0 <= float(w.min()) < -5.0
    assert 5.0 < float(w.max()) <= 6.0
    assert abs(float(w.mean())) < 0.1


def test_recomputing_each_iteration_in_backward_changes_no_bit() -> None:
    media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    results: list[tuple[Tensor, list[Tensor | None]]] = []
    wrapped: list[int] = []

    def counted(
        function: Callable[..., Tensor],
        *args: Tensor,
        use_reentrant: bool,
        preserve_rng_state: bool,
    ) -> Tensor:
        wrapped.append(1)
        return checkpoint(
            function,
            *args,
            use_reentrant=use_reentrant,
            preserve_rng_state=preserve_rng_state,
        )

    for recompute in (None, PartialConfig(counted)):
        config = tiny_model()
        if recompute is not None:
            recompute.use_reentrant = False
            recompute.preserve_rng_state = False
        config.checkpoint = recompute
        torch.manual_seed(0)
        model = config.make()
        logits = model(media, torch.as_tensor([1, BACKPROP]))
        logits.square().sum().backward()
        results.append((logits, [p.grad for p in model.parameters()]))
    # Only the iterations with gradient are wrapped.
    assert len(wrapped) == BACKPROP
    (plain, plain_grads), (recomputed, recomputed_grads) = results
    assert torch.equal(plain, recomputed)
    for a, b in zip(plain_grads, recomputed_grads, strict=True):
        assert a is not None
        assert b is not None
        assert torch.equal(a, b)


def test_a_drawn_depth_is_the_sampler_s_after_the_state() -> None:
    model = tiny_model().make()
    media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    n, k = model.sampler(4, training=True)
    torch.manual_seed(1)
    drawn = model(media, step=4)
    torch.manual_seed(1)
    given = model(media, torch.stack([n.reshape(()), k.reshape(())]))
    assert torch.equal(drawn, given)
    model.eval()
    torch.manual_seed(1)
    evaluated = model(media)
    torch.manual_seed(1)
    assert torch.equal(evaluated, model(media, torch.as_tensor([MEAN, 0])))


def test_initialization_and_forward_match_the_golden() -> None:
    """Pin OUR initialization and forward on the tiny model, bit for bit.

    Minted from this code after ``scripts/recpre_parity.py`` proved it equal to
    theirs; this test compares with that snapshot, not with their code.
    """
    assert_tensor_golden(_CWD / "testdata" / "model.pt", _model_record())


def test_the_golden_detects_a_one_ulp_change() -> None:
    record = _model_record()
    record["norm_out.weight"] = torch.nextafter(
        record["norm_out.weight"],
        torch.full_like(record["norm_out.weight"], math.inf),
    )
    with expect_golden_mismatch("norm_out.weight"):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", record)


def _rotate(t: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate each consecutive channel pair by ``angle``."""
    even, odd = t[..., 0::2], t[..., 1::2]
    cos, sin = angle.cos(), angle.sin()
    return torch.stack([even * cos - odd * sin, odd * cos + even * sin], -1).flatten(-2)


def _model_record() -> dict[str, torch.Tensor]:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(233)
        model = tiny_model().make()
        record = {name: p.detach().clone() for name, p in model.named_parameters()}
        media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
        record["train_logits"] = model(media, step=1).detach()
        model.eval()
        with torch.inference_mode():
            record["eval_logits"] = model(media, torch.as_tensor([MEAN, 0]))
    return record


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
