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
from priml.cost import cost
from priml.math.probability import weyl_randint, weyl_randn
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import Unchecked, assert_forward_placed
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable

    from configgle import Makeable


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


def _assert_traced_and_placed(config: Makeable[nn.Module], *inputs: Tensor) -> None:
    """Trace ``config`` on ``inputs``, its forward and backward placed with them."""
    params = sum(p.numel() for p in config.make().parameters())
    assert cost(config, *inputs).params == params


def test_attention_traces_and_places() -> None:
    # One key head of three repeated: the only divisor below HEADS.
    for num_heads_kv in (HEADS, 1):
        config = Attention.Config(
            channels_in=WIDTH,
            num_heads=HEADS,
            num_heads_kv=num_heads_kv,
        )
        config.std = config.std_out = 0.5
        _assert_traced_and_placed(config, _activations())


def test_the_norm_and_mlp_trace_and_place() -> None:
    _assert_traced_and_placed(RmsNorm.Config(channels_in=WIDTH), _activations())
    mlp = GatedMlp.Config(channels_in=WIDTH, channels_hidden=HIDDEN)
    mlp.std = mlp.std_out = 0.5
    _assert_traced_and_placed(mlp, _activations())


def test_a_block_traces_and_places() -> None:
    _assert_traced_and_placed(tiny_model().copy_tree().finalize().block, _activations())


def test_the_model_traces_and_places_at_the_mean_depth() -> None:
    inputs = (
        weyl_randint(0, VOCAB, (BATCH, LENGTH)),
        # The sampler's mean: MEAN - BACKPROP iterations without gradient, then BACKPROP.
        torch.as_tensor([MEAN - BACKPROP, BACKPROP]),
    )
    _assert_traced_and_placed(tiny_model(), *inputs)
    assert_forward_placed(
        tiny_model().make(),
        inputs,
        unchecked=Unchecked(
            operation="aten::_local_scalar_dense",
            reason="Torch's trunc_normal_ draws the initial state and reads its bounds.",
        ),
    )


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
    assert model.step == 0
    media = weyl_randint(0, VOCAB, (BATCH, LENGTH))
    n, k = model.sampler(4, training=True)
    model.step = 4
    torch.manual_seed(1)
    drawn = model(media)
    torch.manual_seed(1)
    given = model(media, torch.stack([n.reshape(()), k.reshape(())]))
    assert torch.equal(drawn, given)
    model.eval()
    torch.manual_seed(1)
    evaluated = model(media)
    torch.manual_seed(1)
    assert torch.equal(evaluated, model(media, torch.as_tensor([MEAN, 0])))


@pytest.mark.parametrize(
    "function",
    [RecurrentGpt.recur, PoissonLognormalFilling.__call__],
    ids=["recur", "sampler"],
)
def test_the_depth_loop_and_its_sampler_run_outside_compilation(
    function: Callable[..., object],
) -> None:
    """Their ``iterate_forward`` and sampler are ``_dynamo.disable(recursive=False)``.

    The Python loop over a sampled depth and the step's seed stay out of the
    graph, so neither is a guard, while each iteration's blocks still compile.
    """
    assert vars(function)["_torchdynamo_disable"] is True
    assert vars(function)["_torchdynamo_disable_recursive"] is False


def test_initialization_and_forward_match_the_golden(regenerate_b4b: bool) -> None:
    """Pin OUR initialization and forward on the tiny model, bit for bit.

    Minted from this code after ``scripts/recpre_parity.py`` proved it equal to
    theirs; this test compares with that snapshot, not with their code.
    """
    assert_tensor_golden(
        _CWD / "testdata" / "model.pt",
        _model_record(),
        regenerate=regenerate_b4b,
    )


def test_the_golden_detects_a_one_ulp_change() -> None:
    record = _model_record()
    record["norm_out.weight"] = torch.nextafter(
        record["norm_out.weight"],
        torch.full_like(record["norm_out.weight"], math.inf),
    )
    with expect_golden_mismatch("norm_out.weight"):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", record, regenerate=False)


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
        model.step = 1
        record["train_logits"] = model(media).detach()
        model.eval()
        with torch.inference_mode():
            record["eval_logits"] = model(media, torch.as_tensor([MEAN, 0]))
    return record


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
