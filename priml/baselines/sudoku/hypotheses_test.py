"""Tests for winner-take-all training over several fast-latent hypotheses.

The staircase golden replays a trained hypothesis generator through the sieve;
these tests pin each piece's contract on a tiny model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import math

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.sudoku.act import AtomicPool
from priml.baselines.sudoku.hypotheses import (
    HypothesisRecursion,
    WinnerRecompute,
    WinnerTakeAll,
    equalize_alignment,
    hypothesis_losses,
    truncated_normal_,
    winner_metrics,
)
from priml.baselines.sudoku.latent_recursion import LatentRecursion, recipe_block
from priml.baselines.sudoku.losses import token_cross_entropy
from priml.model.prefix import SparsePuzzleEmbedding
from priml.model.special import Identity
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import rng_fingerprint


if TYPE_CHECKING:
    from priml.baselines.sudoku.routing import Routed


ROWS: Final = 3
"""Puzzles in a pool."""

CELLS: Final = 16
"""Grid cells: a 4x4 board."""

VOCAB: Final = 6
"""Pad, blank, and four digits."""


def tiny_config() -> HypothesisRecursion.Config:
    """Return a width-12 HypothesisRecursion over a 4x4 board.

    Width 12 with an FFN of hidden width 4: alignment projects on the FFN's
    top-10 subspace, which is the whole space at width 10 or less.
    """
    cfg = HypothesisRecursion.Config()
    cfg.vocab_size = VOCAB
    cfg.puzzle_grid_shape = (CELLS,)
    cfg.pos2d_grid_shape = (4, 4)
    cfg.pos2d_box_shape = (2, 2)
    cfg.channels_in = 12
    cfg.num_heads = 2
    cfg.num_layers = 1
    cfg.slow_cycles = 2
    cfg.fast_cycles = 1
    cfg.puzzle_emb = None
    cfg.compile = False
    cfg.dtype = None
    cfg.block = recipe_block()
    assert isinstance(cfg.block.ffn, SwiGLU.Config)
    cfg.block.ffn.round_to = 4
    cfg.block.ffn.channels_hidden = 4
    return cfg


def seated(model: HypothesisRecursion) -> AtomicPool:
    """Return a pool with every slot freshly seated from ``model``."""
    config = AtomicPool.Config()
    config.batch_size = ROWS
    config.max_steps = 2
    config.halting = None
    config.grid_len = CELLS
    config.seq_len = model.config.total_seq_len
    config.channels_hidden = model.config.channels_in
    config.dtype = torch.float32
    pool = config.make()
    generator = torch.Generator().manual_seed(3)
    pool.refill(
        model.init_z,
        media=torch.randint(1, VOCAB, (ROWS, CELLS), generator=generator),
        labels=torch.randint(2, VOCAB, (ROWS, CELLS), generator=generator),
        valid_count=ROWS,
        puzzle_ids=None,
        ignore_label_id=-100,
    )
    return pool


def test_truncated_normal_is_seeded_bounded_and_unit_variance() -> None:
    before = rng_fingerprint()
    first = truncated_normal_(
        torch.empty(4_096),
        generator=torch.Generator().manual_seed(5),
    )
    again = truncated_normal_(
        torch.empty(4_096),
        generator=torch.Generator().manual_seed(5),
    )
    other = truncated_normal_(
        torch.empty(4_096),
        generator=torch.Generator().manual_seed(6),
    )
    assert torch.equal(rng_fingerprint(), before)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)
    assert 2.0 < float(first.abs().max()) < 2.5
    assert abs(float(first.var()) - 1.0) < 0.1


def test_truncated_normal_reaches_two_truncated_deviations_and_no_further() -> None:
    samples = truncated_normal_(
        torch.empty(65_536, dtype=torch.float64),
        generator=torch.Generator().manual_seed(0),
    )
    deviation_of_a_unit_normal_cut_at_two = 0.879626
    bound = 2 / deviation_of_a_unit_normal_cut_at_two
    for tail in (samples, -samples):
        assert float(tail.max()) == pytest.approx(bound, abs=2e-3)
        assert int((tail == tail.max()).sum()) == 1
    assert float(samples.var()) == pytest.approx(1.0, abs=0.02)
    assert float(samples.mean()) == pytest.approx(0.0, abs=0.02)


@pytest.mark.parametrize("batched", [False, True])
def test_equalize_alignment_matches_every_row_to_row_zero(batched: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    shape = (4, 3, 5, 12) if batched else (3, 12)
    states = torch.randn(shape, generator=generator, dtype=torch.float64)
    states *= torch.linspace(0.5, 4.0, states[..., 0].numel()).reshape(*shape[:-1], 1)
    basis = torch.eye(12)[:, [1, 4, 7, 10]]
    before = states.clone()
    equalize_alignment(states, basis, batched=batched)

    top = basis.double()
    head = 1 if batched else 0
    fraction = (states @ top).norm(dim=-1) / states.norm(dim=-1)
    first = fraction.narrow(head, 0, 1).expand_as(fraction)
    torch.testing.assert_close(fraction, first)
    torch.testing.assert_close(states.norm(dim=-1), before.norm(dim=-1))
    assert torch.equal(states.select(head, 0), before.select(head, 0))
    for projector in (top @ top.T, torch.eye(12).double() - top @ top.T):
        moved, original = states @ projector, before @ projector
        cosine = nn.functional.cosine_similarity(moved, original, dim=-1)
        torch.testing.assert_close(cosine, torch.ones_like(cosine))


@pytest.mark.parametrize(("hidden", "rank"), [(4, 8), (12, 10)])
def test_the_ffn_subspace_spans_the_strongest_input_directions(
    hidden: int,
    rank: int,
) -> None:
    torch.manual_seed(0)
    config = tiny_config()
    assert config.block is not None
    assert isinstance(config.block.ffn, SwiGLU.Config)
    config.block.ffn.channels_hidden = hidden
    model = config.make().to(torch.float64)
    basis = model.ffn_subspace()
    assert (basis.shape, basis.dtype) == ((12, rank), torch.float64)
    torch.testing.assert_close(
        basis.T @ basis,
        torch.eye(rank, dtype=torch.float64),
        atol=1e-5,
        rtol=0,
    )
    block = model.reasoning[0]
    assert isinstance(block, TransformerBlock)
    assert isinstance(block.ffn, SwiGLU)
    weight = block.ffn.up_proj.weight.detach()
    lost = weight - weight @ basis @ basis.T
    strengths = torch.linalg.svdvals(weight)
    torch.testing.assert_close(
        lost.norm(),
        strengths[rank:].norm(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_a_model_built_on_meta_draws_its_rows_on_the_host() -> None:
    with torch.device("meta"):
        model = tiny_config().make()
    assert model.fast_init.shape == (2, 12)
    assert model.fast_init.device.type == "meta"


def test_hypothesis_recursion_keeps_the_deployed_row_and_the_ambient_stream() -> None:
    torch.manual_seed(0)
    plain = LatentRecursion.Config().update(tiny_config(), skip_missing=True).make()
    plain_rng = rng_fingerprint()
    torch.manual_seed(0)
    model = tiny_config().make()
    assert torch.equal(rng_fingerprint(), plain_rng)
    assert model.fast_init.shape == (2, 12)
    assert torch.equal(model.fast_init[0], plain.fast_init[0])
    assert torch.equal(model.state_dict()["fast_init"], model.fast_init)
    plain_state = plain.state_dict()
    for name, value in model.state_dict().items():
        if name != "fast_init":
            assert torch.equal(value, plain_state[name]), name
    other = tiny_config()
    other.hypothesis_seed = 1
    torch.manual_seed(0)
    assert not torch.equal(other.make().fast_init[1], model.fast_init[1])
    single = tiny_config()
    single.num_hypotheses = 1
    with pytest.raises(ValueError, match="num_hypotheses"):
        single.make()


def test_hypothesis_recursion_requires_a_swiglu_ffn_to_align_on() -> None:
    config = tiny_config()
    assert config.block is not None
    config.block.ffn = Identity.Config()
    with pytest.raises(TypeError, match="TransformerBlock with a SwiGLU FFN"):
        config.make()


def test_fresh_fast_states_are_seeded_per_draw() -> None:
    torch.manual_seed(0)
    model = tiny_config().make()
    before = rng_fingerprint()
    states = model.fresh_fast_states(ROWS, seed=4)
    assert torch.equal(rng_fingerprint(), before)
    assert states.shape == (ROWS, 2, model.config.total_seq_len, 12)
    assert torch.equal(states, model.fresh_fast_states(ROWS, seed=4))
    assert not torch.equal(states, model.fresh_fast_states(ROWS, seed=5))


def test_hypothesis_losses_average_only_scored_cells() -> None:
    labels = torch.tensor([[2, 3, -100], [4, -100, -100]])
    logits = torch.randn(2, 4, 3, VOCAB, generator=torch.Generator().manual_seed(1))
    losses = hypothesis_losses(
        logits,
        labels,
        lambda x, y: token_cross_entropy(x, y, label_smoothing=0.0, ignore_index=-100),
        ignore_index=-100,
    )
    expected = torch.stack(
        [
            torch.stack(
                [
                    nn.functional.cross_entropy(
                        logits[row, head][labels[row] >= 0],
                        labels[row][labels[row] >= 0],
                    )
                    for head in range(4)
                ],
            )
            for row in range(2)
        ],
    )
    assert losses.shape == (2, 4)
    assert torch.allclose(losses, expected)


def test_winner_metrics_count_only_active_slots() -> None:
    losses = torch.tensor([[1.0, 3.0], [4.0, 2.5], [9.0, 0.0]])
    winner = losses.argmin(dim=-1)
    active = torch.tensor([True, True, False])
    metrics = winner_metrics(losses, winner, active=active)
    assert float(metrics["hypothesis_max_win_fraction"]) == 0.5
    assert float(metrics["hypothesis_effective_heads"]) == pytest.approx(2.0)
    assert float(metrics["hypothesis_loss_gap"]) == pytest.approx((2.0 + 1.5) / 2)


def test_winner_metrics_share_wins_across_heads() -> None:
    losses = torch.tensor([[1.0, 3.0, 5.0], [2.0, 2.5, 4.0], [9.0, 8.0, 0.0]])
    winner = losses.argmin(dim=-1)
    metrics = winner_metrics(losses, winner, active=torch.ones(3, dtype=torch.bool))
    entropy = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    assert float(metrics["hypothesis_max_win_fraction"]) == pytest.approx(2 / 3)
    assert float(metrics["hypothesis_effective_heads"]) == pytest.approx(
        math.exp(entropy),
    )
    assert float(metrics["hypothesis_loss_gap"]) == pytest.approx((2 + 0.5 + 8) / 3)
    alone = winner_metrics(losses, winner, active=torch.tensor([False, True, False]))
    assert float(alone["hypothesis_max_win_fraction"]) == 1.0
    assert float(alone["hypothesis_effective_heads"]) == pytest.approx(1.0)
    assert float(alone["hypothesis_loss_gap"]) == pytest.approx(0.5)


def _route(
    routing: WinnerTakeAll,
    model: HypothesisRecursion,
    pool: AtomicPool,
) -> Tensor:
    """Seat, route, and return the trained logits."""
    routing.seat(model, pool, global_step=7)
    return _forward(routing, model, pool).logits


def _forward(
    routing: WinnerTakeAll,
    model: HypothesisRecursion,
    pool: AtomicPool,
) -> Routed:
    """Route a seated pool under the plain token loss."""
    return routing(
        model,
        pool,
        token_loss=lambda x, y: token_cross_entropy(
            x,
            y,
            label_smoothing=0.0,
            ignore_index=-100,
        ),
        ignore_index=-100,
    )


def _losses(logits: Tensor, pool: AtomicPool) -> Tensor:
    """Return each hypothesis's plain token loss on the pool's labels."""
    return hypothesis_losses(
        logits,
        pool.labels,
        lambda x, y: token_cross_entropy(x, y, label_smoothing=0.0, ignore_index=-100),
        ignore_index=-100,
    )


def test_winner_take_all_trains_the_lowest_loss_hypothesis() -> None:
    torch.manual_seed(0)
    model = tiny_config().make()
    pool = seated(model)
    routing = WinnerTakeAll(WinnerTakeAll.Config())
    routing.seat(model, pool, global_step=7)
    starts = routing._carried().clone()
    assert torch.equal(starts, model.fresh_fast_states(ROWS, seed=7 * 1_024))
    logits = _route(WinnerTakeAll(WinnerTakeAll.Config()), model, pool)
    every = torch.stack(
        [
            model(pool.inputs, pool.z_slow, starts[:, head])["logits"]
            for head in range(2)
        ],
        dim=1,
    )
    winner = _losses(every, pool).argmin(dim=-1)
    assert torch.equal(logits, every[torch.arange(ROWS), winner])
    logits.sum().backward()
    assert model.head.weight.grad is not None


@pytest.mark.parametrize("routing", [WinnerTakeAll, WinnerRecompute])
def test_routed_hypotheses_read_the_puzzle_table_and_the_feedback(
    routing: type[WinnerTakeAll],
) -> None:
    torch.manual_seed(0)
    config = tiny_config()
    table = config.puzzle_emb = SparsePuzzleEmbedding.Config()
    table.num_puzzles = 4
    table.num_tokens = 2
    table.batch_size = ROWS
    config.feedback_init_std = 1.0
    model = config.make().eval()
    assert model.puzzle_emb is not None
    with torch.no_grad():
        model.puzzle_emb.weights.normal_()
    pool = seated(model)
    pool.puzzle_ids = torch.tensor([3, 0, 2], dtype=torch.int32)
    feedback = pool.labels.flip(0)
    router = routing.Config().make()
    router.seat(model, pool, global_step=7)
    starts = model.fresh_fast_states(ROWS, seed=7 * 1_024)
    model.set_feedback(feedback)
    logits = _forward(router, model, pool).logits

    every = torch.stack(
        [
            model(pool.inputs, pool.z_slow, starts[:, head], pool.puzzle_ids, feedback)[
                "logits"
            ]
            for head in range(2)
        ],
        dim=1,
    )
    winner = _losses(every, pool).argmin(dim=-1)
    torch.testing.assert_close(logits, every[torch.arange(ROWS), winner])


def test_each_hypothesis_carries_its_own_latent_for_active_slots_only() -> None:
    torch.manual_seed(0)
    model = tiny_config().make()
    pool = seated(model)
    router = WinnerTakeAll.Config().make()
    router.seat(model, pool, global_step=7)
    starts = model.fresh_fast_states(ROWS, seed=7 * 1_024)
    pool.active = torch.tensor([True, False, True])
    _forward(router, model, pool)
    assert router.fast is not None
    assert torch.equal(router.fast[1], starts[1])
    for head in range(2):
        rolled = model(pool.inputs, pool.z_slow, starts[:, head])["z_fast"]
        torch.testing.assert_close(router.fast[[0, 2], head], rolled[[0, 2]])


def test_a_reseat_redraws_only_the_freshly_seated_slots() -> None:
    """Slots mid-rollout keep their carried hypotheses; none fresh redraws none."""
    torch.manual_seed(0)
    model = tiny_config().make()
    pool = seated(model)
    routing = WinnerTakeAll(WinnerTakeAll.Config())
    routing.seat(model, pool, global_step=7)
    carried = routing._carried().clone()
    pool.steps += 1
    routing.seat(model, pool, global_step=8)
    assert torch.equal(routing._carried(), carried)
    pool.steps[1] = 0
    routing.seat(model, pool, global_step=9)
    redrawn = model.fresh_fast_states(1, seed=9 * 1_024)
    expected = carried.clone()
    expected[1] = redrawn[0]
    assert torch.equal(routing._carried(), expected)


def test_winner_recompute_trains_the_same_winner() -> None:
    torch.manual_seed(0)
    model = tiny_config().make()
    with host_agnostic_numerics():
        full = _route(WinnerTakeAll(WinnerTakeAll.Config()), model, seated(model))
        recomputed = _route(
            WinnerRecompute(WinnerRecompute.Config()),
            model,
            seated(model),
        )
    assert torch.equal(full.float(), recomputed)


def test_routing_refuses_a_plain_recursion() -> None:
    torch.manual_seed(0)
    plain = LatentRecursion.Config().update(tiny_config(), skip_missing=True).make()
    with pytest.raises(
        TypeError,
        match=(
            r"^winner-take-all routing requires a HypothesisRecursion; "
            r"got LatentRecursion\.$"
        ),
    ):
        WinnerTakeAll(WinnerTakeAll.Config()).seat(
            plain,
            seated(tiny_config().make()),
            global_step=0,
        )
    with pytest.raises(RuntimeError, match="seat"):
        WinnerTakeAll(WinnerTakeAll.Config())._carried()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
