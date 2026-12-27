"""Check the fidelity suite: fixed spans, rule counts, HUD dynamics, and the report."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest import mock

import dataclasses
import functools
import hashlib
import itertools
import json
import math
import re
import socket
import sys
import time

from treekle import PlainTree, ReadError, from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.accelerator import cuda_calls_on
from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.batch import PackedBatch, Segment, pack_windows
from priml.baselines.craftax.world_model.dream import Rollout
from priml.baselines.craftax.world_model.metric import MODALITIES
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import fidelity
from priml.baselines.craftax.world_model.scripts.dream_eval import (
    Source,
    Step,
    choose_windows,
    read_source,
    window,
)
from priml.baselines.craftax.world_model.scripts.dream_eval_test import (
    dreamed,
    played_segment,
    stand_in_engine,
    without_decoding,
)
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.snapshots_test import replay_twin
from priml.baselines.craftax.world_model.testing import (
    random_segment,
    small_schema,
    tiny_model,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.baselines.craftax.world_model.engine import Engine, Prefix
    from priml.baselines.craftax.world_model.model import WorldModel, WorldModelLogits


FIELDS = craftax_schema().scalar_names


def test_score_span_scores_the_same_targets_at_any_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = small_schema()
    model = tiny_model(schema)
    windows: list[PackedBatch] = []
    logits = model.logits

    def spy(batch: PackedBatch) -> WorldModelLogits:
        windows.append(batch)
        return logits(batch)

    monkeypatch.setattr(model, "logits", spy)
    episode = _episode(random_segment(schema, 12, seed=0, terminal=True), index=0)
    for t_g, decisions, starts in ((16, 7, 0), (32, 9, 1)):
        sums = fidelity.score_span(model, episode, start=6, targets=3, t_g=t_g, s_max=4)
        assert _column(sums, "decisions") == 3, t_g
        assert _column(sums, "frames") == 3, t_g
        assert _column(sums, "cells") == 3 * schema.cell_slots, t_g
        assert _column(sums, "board") > 0, t_g
        assert int((~windows[-1].job_is_start).sum()) == decisions, t_g
        assert int(windows[-1].job_is_start.sum()) == starts, t_g
        assert len(windows[-1].cells) == decisions + 1, t_g


@pytest.mark.parametrize("origin", [b"", b"branch state"])
def test_score_span_sums_the_models_own_target_nll(origin: bytes) -> None:
    schema = small_schema()
    model = tiny_model(schema)
    real = random_segment(schema, 8, seed=1, terminal=True)
    sums = fidelity.score_span(
        model,
        dataclasses.replace(_episode(real, index=0), origin=origin),
        start=0,
        targets=5,
        t_g=16,
        s_max=4,
    )
    # From the episode start every scored target is one of the five decisions,
    # except the start job's first frame, which is history. A branch's first
    # decision continues its parent's episode, as training packs it: no start.
    segment = Segment(
        cells=real.cells[:6],
        aux=real.aux[:6],
        actions=real.actions[:5],
        reward=real.reward[:5],
        done=real.done[:5],
        starts_episode=not origin,
    )
    batch = pack_windows([[segment]], t_g=16, s_max=4)
    with torch.no_grad():
        terms = model.target_terms(batch, model.logits(batch))
    acts = ~batch.job_is_start
    expected = {
        "action": terms["action"][0].nll[terms["action"][1]].sum(),
        "reward": terms["reward"][0].nll[acts].sum(),
        "board": terms["board"][0].nll[acts].sum(),
        "hud": terms["hud"][0].nll[acts].sum(),
    }
    for name, value in expected.items():
        assert _column(sums, name) == pytest.approx(float(value), rel=1e-5), name
    assert _column(sums, "decisions") == 5


def test_score_span_counts_the_cells_a_copy_of_the_frame_gets_right() -> None:
    schema = small_schema()
    model = tiny_model(schema)
    moving = random_segment(schema, 8, seed=3, terminal=True)
    still = dataclasses.replace(
        moving,
        cells=moving.cells[:1].expand(8, -1, -1).clone(),
        aux=moving.aux[:1].expand(8, -1).clone(),
    )
    cells = 3 * schema.cell_slots
    for segment, copied in ((still, cells), (moving, 0)):
        sums = fidelity.score_span(
            model,
            _episode(segment, index=0),
            start=2,
            targets=3,
            t_g=32,
            s_max=4,
        )
        assert _column(sums, "cells") == cells
        assert _column(sums, "copy_correct") == copied
        assert 0 <= _column(sums, "model_correct") <= cells


def test_score_span_refuses_targets_that_do_not_fit_the_window() -> None:
    schema = small_schema()
    episode = _episode(random_segment(schema, 12, seed=0, terminal=True), index=0)
    with pytest.raises(ValueError, match="do not fit"):
        fidelity.score_span(
            tiny_model(schema),
            episode,
            start=0,
            targets=8,
            t_g=16,
            s_max=4,
        )


def test_score_span_stops_scoring_frames_at_the_death() -> None:
    schema = small_schema()
    model = tiny_model(schema)
    episode = _episode(random_segment(schema, 8, seed=2, terminal=True), index=0)
    sums = fidelity.score_span(model, episode, start=5, targets=3, t_g=32, s_max=4)
    assert _column(sums, "decisions") == 3
    assert _column(sums, "frames") == 2


def test_cell_accuracy_scores_the_argmax_against_the_next_frame() -> None:
    schema = small_schema()
    model = tiny_model(schema)
    batch = pack_windows([[random_segment(schema, 4, seed=3)]], t_g=16, s_max=4)
    jobs = batch.job_next >= 0
    # Logits whose per-field argmax is every job's next frame, which differs
    # from the frame it reads in every cell.
    upcoming = batch.cells[batch.job_next.clamp(min=0).long()].long()
    ids = model.cell_index[torch.arange(len(schema.cell_fields)), upcoming]
    local = torch.full((len(jobs), schema.local_slots, schema.vocab_size), -2.0)
    prefix = len(schema.prefix_ranges)
    local[:, prefix : prefix + schema.cell_slots].scatter_(-1, ids, -1.0)
    cells, model_correct, copy_correct = fidelity._cell_accuracy(
        model,
        batch,
        local,
        jobs=jobs,
    )
    assert int(cells) == 4 * schema.cell_slots
    assert int(model_correct) == int(cells)
    assert int(copy_correct) == 0


def test_teacher_forced_pools_spans_into_rates_and_bits_per_byte(
    tmp_path: Path,
) -> None:
    model = tiny_model(craftax_schema())
    sources = fidelity.validation_sources(validation_corpus(tmp_path, lengths=(9, 12)))
    spans = [
        fidelity.Span(source=sources[0], start=2, targets=2),
        fidelity.Span(source=sources[1], start=0, targets=3),
    ]
    result = fidelity.teacher_forced(
        model,
        spans,
        t_g=32,
        s_max=4,
        resamples=16,
        generator=torch.Generator().manual_seed(0),
    )
    assert from_plain(result["decisions"], int) == 5
    assert from_plain(result["frames"], int) == 5
    sums = [
        fidelity.score_span(
            model,
            read_source(span.source),
            start=span.start,
            targets=span.targets,
            t_g=32,
            s_max=4,
        )
        for span in spans
    ]
    modality = {name: sum(_column(s, name) for s in sums) for name in MODALITIES}
    total = sum(modality.values())
    nats = from_plain(result["nats_per_decision"], dict[str, object])
    assert from_plain(nats["value"], float) == pytest.approx(total / 5)
    bpb = from_plain(result["bpb"], dict[str, object])
    expected = total / (math.log(2) * (4 * 5 + 894 * 5))
    assert from_plain(bpb["value"], float) == pytest.approx(expected)
    fields = cast(dict[str, float], result["hud_fields"])
    assert list(fields) == list(FIELDS)
    assert sum(fields.values()) * 5 == pytest.approx(modality["hud"])
    assert result["spans"] == 2
    modalities = cast(dict[str, dict[str, object]], result["modalities"])
    size = {"action": 1, "reward": 2, "done": 1, "board": 99 * 8, "hud": 51 * 2}
    for name in MODALITIES:
        bits = modality[name] / math.log(2)
        assert modalities[name]["bpb"] == pytest.approx(bits / (5 * size[name])), name
    per_span = [
        from_plain(r, dict[str, object])
        for r in from_plain(result["per_span"], list[object])
    ]
    assert [r["targets"] for r in per_span] == [2, 3]
    assert [r["episode_decisions"] for r in per_span] == [9, 12]
    assert sum(
        from_plain(r["nats_per_decision"], float) * t
        for r, t in zip(per_span, (2, 3), strict=True)
    ) == pytest.approx(total)
    for name in MODALITIES:
        assert sum(
            from_plain(from_plain(r["modalities"], dict[str, object])[name], float) * t
            for r, t in zip(per_span, (2, 3), strict=True)
        ) == pytest.approx(modality[name]), name


def test_validation_sources_read_only_the_validation_split(tmp_path: Path) -> None:
    sources = fidelity.validation_sources(
        validation_corpus(tmp_path, lengths=(10, 400)),
    )
    assert [s.summary.decisions for s in sources] == [10, 400]
    assert {s.summary.receipt.split for s in sources} == {1}
    assert sources[1].name == "val/arm3/w0/shard-000000#1"


def test_validation_sources_of_a_replay_corpus_read_its_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = validation_corpus(tmp_path / "frames", lengths=(10, 400))
    replay_twin(tmp_path / "frames", tmp_path / "replay", monkeypatch)
    replayed = fidelity.validation_sources(
        tmp_path / "replay" / "corpora" / "test.json",
    )
    expected = fidelity.validation_sources(frames)
    assert [s.name for s in replayed] == [s.name for s in expected]
    for source, frame_source in zip(replayed, expected, strict=True):
        episode = read_source(source)
        want = read_source(frame_source)
        for name in ("actions", "cells", "aux", "reward", "done"):
            assert torch.equal(
                cast("torch.Tensor", getattr(episode, name)),
                cast("torch.Tensor", getattr(want, name)),
            ), name


def test_choose_spans_draws_episodes_by_length_and_fixes_them_by_seed(
    tmp_path: Path,
) -> None:
    sources = fidelity.validation_sources(
        validation_corpus(tmp_path, lengths=(10, 400)),
    )
    spans, again = (
        fidelity.choose_spans(
            sources,
            count=64,
            targets=20,
            generator=torch.Generator().manual_seed(0),
        )
        for _ in range(2)
    )
    assert spans == again
    lengths = [s.source.summary.decisions for s in spans]
    assert lengths.count(400) >= 56
    for span in spans:
        assert span.start + span.targets <= span.source.summary.decisions
        assert span.targets == min(20, span.source.summary.decisions)


def test_counts_find_no_violation_in_played_frames() -> None:
    segment = played_segment(terminal=True)
    for name in fidelity.FIDELITY_CHECKS:
        assert _count(segment, name) == 0, name
    assert _count(segment, "deaths") == 1
    assert _count(segment, "reward") == 4


def test_counts_bound_each_health_rise_by_its_action() -> None:
    base = _with_aux(played_segment(terminal=False), 3, health=50)
    assert _count(_with_aux(base, 4, health=70), "health_rise_over_bound") == 0
    assert _count(_with_aux(base, 4, health=90), "health_rise_over_bound") == 1
    potion = dataclasses.replace(
        base,
        actions=torch.tensor([5, 18, 11, 29], dtype=torch.uint8),
    )
    assert _count(_with_aux(potion, 4, health=230), "health_rise_over_bound") == 0
    assert _count(_with_aux(potion, 4, health=231), "health_rise_over_bound") == 1
    sleep, rest, read_book = 6, 17, 35
    for action, over in ((sleep, 0), (rest, 0), (read_book, 1)):
        acted = dataclasses.replace(
            base,
            actions=torch.tensor([5, 18, 11, action], dtype=torch.uint8),
        )
        healed = _with_aux(acted, 4, health=180)
        assert _count(healed, "health_rise_over_bound") == over, action


def test_counts_read_no_transition_past_the_last_observed_frame() -> None:
    segment = _with_aux(played_segment(terminal=False), 4, food=8)
    cut = dataclasses.replace(segment, cells=segment.cells[:4], aux=segment.aux[:4])
    assert (_count(segment, "food_down"), _count(cut, "food_down")) == (1, 0)


def test_counts_flag_a_living_frame_at_zero_health() -> None:
    segment = _with_aux(played_segment(terminal=False), 4, health=0)
    assert _count(segment, "alive_at_zero_health") == 1
    assert _count(played_segment(terminal=False), "alive_at_zero_health") == 0


def test_counts_allow_only_one_floor_per_ladder() -> None:
    segment = played_segment(terminal=False)
    for frame in (2, 3, 4):
        segment = _with_aux(segment, frame, floor=2)
    # Descending from floor 0 to 2 uses a ladder action but skips a floor.
    assert _count(segment, "floor_change_without_ladder") == 0
    assert _count(segment, "floor_change_invalid") == 1


@pytest.mark.parametrize(
    ("action", "floor", "invalid"),
    [(19, 0, 0), (18, 0, 1), (20, 0, 1), (18, 2, 0), (19, 2, 1), (19, 1, 0)],
)
def test_counts_match_each_floor_change_to_its_ladders_direction(
    action: int,
    floor: int,
    invalid: int,
) -> None:
    segment = dataclasses.replace(
        played_segment(terminal=False),
        actions=torch.tensor([5, 18, 11, action], dtype=torch.uint8),
    )
    moved = _with_aux(segment, 4, floor=floor)
    assert _count(moved, "floor_change_invalid") == invalid


def test_counts_refuse_an_ascent_of_two_floors() -> None:
    segment = dataclasses.replace(
        played_segment(terminal=False),
        actions=torch.tensor([5, 18, 11, 19], dtype=torch.uint8),
    )
    for frame, floor in ((1, 1), (2, 2), (3, 2), (4, 0)):
        segment = _with_aux(segment, frame, floor=floor)
    assert _count(segment, "floor_change_invalid") == 2


def test_counts_bound_the_return_by_the_budget() -> None:
    segment = dataclasses.replace(
        played_segment(terminal=False),
        reward=torch.tensor([200, 30, 10, 0], dtype=torch.int16),
    )
    assert _count(segment, "reward_over_budget") == 1
    assert _count(segment, "reward") == 240
    dipped = dataclasses.replace(
        segment,
        reward=torch.tensor([200, -1, 35, 0], dtype=torch.int16),
    )
    assert _count(dipped, "reward_over_budget") == 1
    full = dataclasses.replace(
        segment,
        reward=torch.tensor([200, 0, 34, 0], dtype=torch.int16),
    )
    assert _count(full, "reward_over_budget") == 0
    one_over = dataclasses.replace(
        segment,
        reward=torch.tensor([200, 34, 1, 0], dtype=torch.int16),
    )
    assert _count(one_over, "reward_over_budget") == 1


def test_counts_tally_need_decrements() -> None:
    segment = _with_aux(played_segment(terminal=False), 4, food=8, drink=7)
    assert _count(segment, "food_down") == 1
    assert _count(segment, "drink_down") == 1
    assert _count(segment, "energy_down") == 0


def test_counts_tell_a_death_from_a_timeout() -> None:
    dying = played_segment(terminal=True)
    timeout = dataclasses.replace(
        dying,
        reward=torch.tensor([1, 2, 1, 0], dtype=torch.int16),
    )
    assert _count(dying, "deaths") == 1
    assert _count(timeout, "deaths") == 0


def test_counts_tie_health_loss_and_deaths_to_needs_at_zero() -> None:
    hurt = _with_aux(played_segment(terminal=False), 3, health=160)
    assert _count(hurt, "health_down") == 1
    assert _count(hurt, "health_down_at_zero_need") == 0
    starving = _with_aux(_with_aux(hurt, 2, food=0), 3, food=0)
    starving = _with_aux(starving, 4, health=160)
    assert _count(starving, "health_down") == 1
    assert _count(starving, "health_down_at_zero_need") == 1
    assert _count(_with_aux(hurt, 3, food=0), "health_down_at_zero_need") == 0
    dying = played_segment(terminal=True)
    assert _count(dying, "deaths_at_zero_need") == 0
    assert _count(_with_aux(dying, 3, drink=0), "deaths_at_zero_need") == 1
    assert _count(_with_aux(dying, 2, energy=0), "deaths_at_zero_need") == 0


def test_segments_split_a_row_at_every_terminal() -> None:
    real = played_segment(terminal=False)
    starts = torch.tensor([False, False, True, False, False])
    done = torch.tensor([False, True, False, False])
    rollout = Rollout(
        cells=torch.stack([real.cells, real.cells]),
        aux=torch.stack([real.aux, real.aux]),
        starts=torch.stack([~starts, starts]),
        frame_logp=torch.zeros(2, 5, 150),
        invalid=torch.zeros(2, 5, 99, dtype=torch.bool),
        action=torch.stack([real.actions, real.actions]),
        reward=torch.stack([real.reward, real.reward]),
        done=torch.stack([~done, done]),
        action_logp=torch.zeros(2, 4),
        reward_logp=torch.zeros(2, 4),
        done_logp=torch.zeros(2, 4),
    )
    first, second = fidelity.segments(rollout, row=1)
    assert first.actions.tolist() == [5, 18]
    assert len(first.cells) == 2
    assert first.done.tolist() == [False, True]
    assert not first.starts_episode
    assert second.actions.tolist() == [11, 1]
    assert torch.equal(second.cells, real.cells[2:])
    assert second.starts_episode
    ended = dataclasses.replace(
        rollout,
        done=torch.tensor([[False] * 4, [False, True, False, True]]),
    )
    parts = fidelity.segments(ended, row=1)
    assert [(len(p.actions), len(p.cells)) for p in parts] == [(2, 2), (2, 2)]


def test_rates_are_per_thousand_decisions_pooled_over_units() -> None:
    result = fidelity.rates(
        torch.tensor([[1.0, 0.0], [3.0, 2.0]]),
        torch.tensor([100.0, 300.0]),
        names=("a", "b"),
        resamples=64,
        generator=torch.Generator().manual_seed(0),
    )
    a, b = (
        from_plain(result["a"], dict[str, object]),
        from_plain(result["b"], dict[str, object]),
    )
    assert from_plain(a["value"], float) == pytest.approx(10.0)
    assert from_plain(b["value"], float) == pytest.approx(5.0)
    assert from_plain(a["low"], float) <= 10.0 <= from_plain(a["high"], float)
    empty = fidelity.rates(
        torch.zeros(2, 3),
        torch.zeros(2),
        names=("a", "b", "c"),
        resamples=4,
        generator=torch.Generator().manual_seed(0),
    )
    for name in ("a", "b", "c"):
        assert from_plain(empty[name], dict[str, object])["value"] is None, name


def test_first_divergence_takes_the_median_with_never_last() -> None:
    firsts = {"frame": [3, None, 1], "board": [None, 2, None, 4], "hud": []}
    summary = fidelity._first_divergence({"first_divergence": firsts})
    frame = from_plain(summary["frame"], dict[str, object])
    assert frame["median"] == 3
    assert frame["diverged"] == pytest.approx(2 / 3)
    board = from_plain(summary["board"], dict[str, object])
    assert board["median"] == 4
    assert board["diverged"] == pytest.approx(1 / 2)
    assert from_plain(summary["hud"], dict[str, object]) == {
        "median": None,
        "diverged": 0.0,
    }


def test_frozen_repeats_the_first_frame_for_every_decision() -> None:
    real = played_segment(terminal=False)
    still = fidelity.frozen(real)
    assert still.cells.shape == real.cells.shape
    assert bool((still.cells == real.cells[0]).all())
    assert bool((still.aux == real.aux[0]).all())
    assert torch.equal(still.actions, real.actions)
    assert torch.equal(still.done, real.done)


def test_hud_dynamics_compare_decay_with_the_real_continuation() -> None:
    real = played_segment(terminal=False)
    for frame, food in enumerate((9, 8, 8, 8, 8)):
        real = _with_aux(real, frame, food=food)
    dreamed = real
    for frame, food in enumerate((9, 8, 7, 7, 6)):
        dreamed = _with_aux(dreamed, frame, food=food)
    result = fidelity.hud_dynamics(
        [dreamed],
        [real],
        checkpoints=(1, 4),
        resamples=16,
        generator=torch.Generator().manual_seed(0),
    )
    food = from_plain(result["food"], dict[str, object])
    down = from_plain(food["decrements_per_1000"], dict[str, object])
    assert from_plain(down["model"], dict[str, object])["value"] == pytest.approx(750.0)
    assert from_plain(down["real"], dict[str, object])["value"] == pytest.approx(250.0)
    assert from_plain(down["difference"], dict[str, object])["value"] == pytest.approx(
        500.0,
    )
    up = cast(dict[str, dict[str, object]], food["increments_per_1000"])
    for side in ("model", "real"):
        assert up[side]["value"] == 0.0, side
    error = from_plain(food["abs_error"], dict[str, object])
    at_four = from_plain(error["4"], dict[str, object])
    assert from_plain(at_four["model"], dict[str, object])["value"] == pytest.approx(
        2.0,
    )
    assert from_plain(at_four["frozen"], dict[str, object])["value"] == pytest.approx(
        1.0,
    )
    at_one = cast(dict[str, dict[str, object]], error["1"])
    assert at_one["model"]["value"] == 0.0
    assert at_one["frozen"]["value"] == 1.0
    first = from_plain(food["first_divergence"], dict[str, object])
    assert from_plain(first["model"], dict[str, object]) == {
        "median": 2,
        "diverged": 1.0,
    }
    assert from_plain(first["frozen"], dict[str, object]) == {
        "median": 1,
        "diverged": 1.0,
    }


def test_hud_dynamics_need_a_real_continuation_for_each_dreamed_one() -> None:
    real = played_segment(terminal=False)
    with pytest.raises(ValueError, match="longer"):
        fidelity.hud_dynamics(
            [real],
            [real, real],
            checkpoints=(1,),
            resamples=2,
            generator=torch.Generator().manual_seed(0),
        )


def test_hud_dynamics_have_no_error_at_a_step_no_real_continuation_holds() -> None:
    real = played_segment(terminal=False)
    result = fidelity.hud_dynamics(
        [real],
        [real],
        checkpoints=(8,),
        resamples=2,
        generator=torch.Generator().manual_seed(0),
    )
    food = cast(dict[str, object], result["food"])
    errors = cast(dict[str, dict[str, dict[str, object]]], food["abs_error"])
    for side in ("model", "frozen"):
        assert (errors["8"][side]["n"], errors["8"][side]["value"]) == (0, None)


def test_hud_dynamics_score_an_ended_continuation_at_its_worst() -> None:
    real = played_segment(terminal=False)
    ended = Segment(
        cells=real.cells[:2],
        aux=real.aux[:2],
        actions=real.actions[:2],
        reward=torch.tensor([1, -1], dtype=torch.int16),
        done=torch.tensor([False, True]),
        starts_episode=True,
    )
    result = fidelity.hud_dynamics(
        [ended],
        [real],
        checkpoints=(1, 2, 4),
        resamples=16,
        generator=torch.Generator().manual_seed(0),
    )
    food, health = (
        from_plain(result[name], dict[str, object]) for name in ("food", "health")
    )
    errors = cast(dict[str, dict[str, dict[str, object]]], food["abs_error"])
    assert errors["2"]["model"]["value"] == 9.0
    for field, worst in ((food, 9.0), (health, 180.0)):
        at_four = from_plain(
            from_plain(field["abs_error"], dict[str, object])["4"],
            dict[str, object],
        )
        model = from_plain(at_four["model"], dict[str, object])
        assert model["value"] == pytest.approx(worst)
        assert model["n"] == 1
        assert from_plain(at_four["frozen"], dict[str, object])[
            "value"
        ] == pytest.approx(0.0)
        first = from_plain(field["first_divergence"], dict[str, object])
        assert from_plain(first["model"], dict[str, object]) == {
            "median": 2,
            "diverged": 1.0,
        }
        assert from_plain(first["frozen"], dict[str, object]) == {
            "median": None,
            "diverged": 0.0,
        }


def test_hud_dynamics_count_changes_over_the_transitions_both_hold() -> None:
    real = played_segment(terminal=False)
    for frame, food in enumerate((9, 9, 8, 7, 6)):
        real = _with_aux(real, frame, food=food)
    ended = Segment(
        cells=real.cells[:2],
        aux=real.aux[:2],
        actions=real.actions[:2],
        reward=torch.tensor([1, -1], dtype=torch.int16),
        done=torch.tensor([False, True]),
        starts_episode=True,
    )
    result = fidelity.hud_dynamics(
        [ended],
        [real],
        checkpoints=(1,),
        resamples=16,
        generator=torch.Generator().manual_seed(0),
    )
    down = from_plain(
        from_plain(result["food"], dict[str, object])["decrements_per_1000"],
        dict[str, object],
    )
    for side in ("model", "real", "difference"):
        entry = from_plain(down[side], dict[str, object])
        assert entry["denominator"] == 1, side
        assert entry["value"] == 0.0, side


def test_dreams_rate_every_count_per_thousand_decisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(tmp_path, lengths=(9, 12, 10, 14, 11, 13), deaths=True)
    sources = fidelity.validation_sources(corpus)
    engine, step = stand_in_engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=16,
        seed=0,
        graphing=cuda_calls_on,
    )
    settings = fidelity.Settings(rows=2, decisions=3, real_episodes=3, resamples=8)
    result = fidelity._dreams(engine, step, sources=sources, settings=settings)
    dreamed, real = (
        from_plain(result[side], dict[str, object]) for side in ("dream", "real")
    )
    per_row = from_plain(result["per_row"], dict[str, object])
    for name in fidelity.COUNTS:
        entry = from_plain(dreamed[name], dict[str, object])
        assert entry["denominator"] == 6, name
        rows = from_plain(per_row[name], list[float])
        assert len(rows) == 2, name
        assert entry["numerator"] == pytest.approx(sum(rows)), name
        assert from_plain(real[name], dict[str, object])["denominator"] == 9, name
    totals = cast(dict[str, dict[str, float]], result["totals"])
    assert list(totals) == ["dream", "real"]
    for name in fidelity.COUNTS:
        for side, rated in (("dream", dreamed), ("real", real)):
            entry = cast(dict[str, object], rated[name])
            assert totals[side][name] == entry["numerator"], (side, name)
    assert (result["rows"], result["decisions"]) == (2, 3)
    assert (result["episodes_started"], result["real_episodes"]) == (2, 3)
    assert result["real_decisions"] == 9
    names = from_plain(result["real_names"], list[str])
    assert len(names) == 3
    assert set(names) != {s.name for s in sources[:3]}
    again = fidelity._dreams(engine, step, sources=sources, settings=settings)
    assert again["real_names"] == names


def test_continuations_score_model_and_frozen_on_the_same_windows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(tmp_path, lengths=(9, 12, 10, 14), deaths=True)
    windows = choose_windows(
        fidelity.validation_sources(corpus),
        count=4,
        prefix=2,
        decisions=3,
        generator=torch.Generator().manual_seed(0),
    )
    engine, step = stand_in_engine(
        tiny_model(small_schema()),
        rows=4,
        t_max=16,
        seed=0,
        graphing=cuda_calls_on,
    )
    settings = fidelity.Settings(rows=4, prefix=2, continuation=3, resamples=8)
    result = fidelity._continuations(engine, step, windows, settings=settings)
    at = functools.partial(fidelity._at, result)
    held = [w.real.cells for w in windows if len(w.real.cells) > 1]
    assert at("model", "board_mismatch", "1", "n") == len(held)
    assert at("frozen", "board_mismatch", "1", "n") == len(held)
    assert at("model", "ended", "1") is not None
    changed = [(cells[1] != cells[0]).any(-1) for cells in held]
    frozen = at("frozen", "board_mismatch", "1", "value")
    assert frozen == pytest.approx(float(torch.cat(changed).double().mean()))
    assert from_plain(frozen, float) > 0


def test_continuations_force_the_recorded_actions_then_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forced: list[torch.Tensor] = []
    started: list[Prefix | None] = []

    def spy(
        engine: Engine,
        step: Step,
        *,
        decisions: int,
        prefixes: Sequence[Prefix | None],
        actions: torch.Tensor,
    ) -> Rollout:
        forced.append(actions.clone())
        started.extend(prefixes)
        return dreamed(
            engine,
            step,
            decisions=decisions,
            prefixes=prefixes,
            actions=actions,
        )

    without_decoding(monkeypatch, fidelity)
    monkeypatch.setattr(fidelity, "rollout", spy)
    segment = random_segment(craftax_schema(), 6, seed=4, terminal=True)
    cut = window(
        _episode(segment, index=0),
        anchor=1,
        prefix=2,
        decisions=5,
        kind="k",
        name="e",
    )
    engine, step = stand_in_engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=16,
        seed=0,
        graphing=cuda_calls_on,
    )
    settings = fidelity.Settings(rows=2, prefix=2, continuation=8, resamples=8)
    result = fidelity._continuations(engine, step, [cut], settings=settings)
    real = cut.real.actions.long().tolist()
    assert len(real) == 3
    assert forced[0][0].tolist() == [*real, 0, 0, 0, 0, 0]
    assert forced[0][1].tolist() == [-1] * 8
    assert started == [cut.prefix, None]
    assert result["windows"] == [{"name": "e@1", "kind": "k", "real_decisions": 3}]
    assert (result["prefix"], result["decisions"]) == (2, 8)
    assert cast(dict[str, object], result["model"])["checkpoints"] == [1, 8]


def test_a_path_reads_the_number_at_its_keys_none_past_a_gap() -> None:
    report = {"a": {"b": 1.5, "c": None}, "d": 2}
    assert fidelity._at(report, "a", "b") == 1.5
    assert fidelity._at(report, "a", "c") is None
    assert fidelity._at(report, "a", "c", "e") is None
    with pytest.raises(ReadError, match="holding 'e'"):
        fidelity._at(report, "d", "e")


def test_flatten_keeps_numbers_under_slash_joined_keys() -> None:
    flat = fidelity.flatten(
        {"a": {"b": 1.0, "c": [1, 2], "d": None, "e": {"f": 2}, "g": True}},
    )
    assert flat == {"a/b": 1.0, "a/e/f": 2.0}


@pytest.mark.parametrize("decisions", [1, 3])
def test_measure_reports_every_part_on_a_tiny_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decisions: int,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(
        tmp_path,
        lengths=(9, 12, 10, 14),
        deaths=True,
        still=True,
    )
    settings = fidelity.Settings(
        spans=2,
        targets=2,
        rows=2,
        decisions=4,
        real_episodes=2,
        prefix=2,
        continuation=decisions,
        seed=5,
        resamples=4,
    )
    model = tiny_model(craftax_schema())
    engine = mock.Mock(wraps=stand_in_engine)
    monkeypatch.setattr(fidelity, "sampling_engine", engine)
    clock = itertools.count(7.0, 0.5)
    monkeypatch.setattr(fidelity, "time", SimpleNamespace(monotonic=clock.__next__))
    report = fidelity.measure(
        model,
        sources=fidelity.validation_sources(corpus),
        t_g=16,
        s_max=4,
        settings=settings,
        precision=nullcontext(),
    )
    engine.assert_called_once_with(
        model,
        rows=2,
        t_max=16,
        seed=5,
        graphing=cuda_calls_on,
    )
    assert from_plain(report["settings"], fidelity.Settings) == settings
    assert report["seconds"] == {
        **dict.fromkeys(("teacher_forced", "dreams", "continuations"), 0.5),
        "measured": 3 * 0.5,
    }
    nll = from_plain(report["teacher_forced"], dict[str, object])
    assert from_plain(nll["decisions"], int) == 4
    real = from_plain(
        from_plain(report["dreams"], dict[str, object])["real"],
        dict[str, object],
    )
    assert set(real) == set(fidelity.COUNTS)
    continuation = from_plain(report["continuations"], dict[str, object])
    keys = ("model", "frozen", "hud", "first_divergence", "violations")
    for key in (*keys, "real_violations"):
        assert key in continuation, key
    summary = from_plain(report["summary"], dict[str, object])
    nats = from_plain(nll["nats_per_decision"], dict[str, object])
    assert summary["nll/nats_per_decision"] == nats["value"]
    assert summary["nll/bpb"] == cast(dict[str, object], nll["bpb"])["value"]
    at = functools.partial(fidelity._at, report, "continuations")
    for side, key in (("model", "violations"), ("real", "real_violations")):
        for name, stat in (
            ("health_down", "value"),
            ("health_down_at_zero_need", "value"),
            ("deaths", "numerator"),
            ("deaths_at_zero_need", "numerator"),
        ):
            assert summary[f"continuation/{name}/{side}"] == at(key, name, stat), name
    assert at("frozen", "board_mismatch", "1", "value") == 0.0
    assert from_plain(at("model", "board_mismatch", "1", "value"), float) > 0
    assert summary["continuation/ended/1"] == at("model", "ended", "1")
    assert summary["continuation/board_mismatch/1/n"] == at(
        "model",
        "board_mismatch",
        "1",
        "n",
    )
    assert set(summary) >= {f"dream/{name}" for name in fidelity.HEADLINE}
    for stat in ("decrements_per_1000", "increments_per_1000", "abs_error_1"):
        assert f"continuation/food/{stat}/model" in summary, stat
    assert len(from_plain(continuation["windows"], list[object])) == 2
    json.dumps(report)


def test_the_summary_reads_hud_errors_at_decision_128(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(tmp_path, lengths=(140, 141), deaths=True)
    settings = fidelity.Settings(
        spans=1,
        targets=1,
        rows=2,
        decisions=1,
        real_episodes=1,
        prefix=2,
        continuation=128,
        resamples=2,
    )
    report = fidelity.measure(
        tiny_model(craftax_schema()),
        sources=fidelity.validation_sources(corpus),
        t_g=16,
        s_max=4,
        settings=settings,
        precision=nullcontext(),
    )
    summary = cast(dict[str, object], report["summary"])
    errors = {name.split("/")[2] for name in summary if "abs_error" in name}
    assert errors == {"abs_error_128"}


def test_the_seed_fixes_every_number_of_a_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(tmp_path, lengths=(9, 12, 10, 14, 11), deaths=True)
    sources = fidelity.validation_sources(corpus)
    settings = fidelity.Settings(
        spans=2,
        targets=2,
        rows=2,
        decisions=3,
        real_episodes=2,
        prefix=2,
        continuation=2,
        resamples=3,
    )
    model = tiny_model(craftax_schema())
    reports: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        report = fidelity.measure(
            model,
            sources=sources,
            t_g=16,
            s_max=4,
            settings=settings,
            precision=nullcontext(),
        )
        report.pop("seconds")
        summary = report["summary"]
        assert isinstance(summary, dict)
        summary.pop("seconds/measured")
        reports.append(report)
    assert reports[0] == reports[1]


class _CudaModel:
    """Stand in for a CUDA model: its device, and every cast asked of it."""

    def __init__(self) -> None:
        self.start = SimpleNamespace(device=torch.device("cuda"))
        self.casts: list[torch.dtype] = []

    def to(self, dtype: torch.dtype) -> _CudaModel:
        self.casts.append(dtype)
        return self


def test_measure_dreams_a_cuda_model_in_bfloat16_after_scoring_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    cuda = _CudaModel()
    casts_when_scored: list[list[torch.dtype]] = []

    def teacher_forced(
        model: WorldModel,
        spans: Sequence[fidelity.Span],
        *,
        t_g: int,
        s_max: int,
        resamples: int,
        generator: torch.Generator,
    ) -> dict[str, PlainTree]:
        del generator
        assert model is cast("WorldModel", cuda)
        assert (len(spans), t_g, s_max, resamples) == (2, 16, 4, 4)
        casts_when_scored.append(list(cuda.casts))
        # What the real scorer answered here on the tiny model, every value the summary
        # reads; the casts are the subject, and scoring the model cost half the test.
        return {
            "spans": 2,
            "decisions": 4,
            "frames": 3,
            "nats_per_decision": {"value": 1379.2836033552885},
            "bpb": {"value": 2.9501639948704743},
            "modalities": {
                name: {"nats_per_decision": {"value": value}}
                for name, value in (
                    ("action", 3.764044225215912),
                    ("reward", 5.439022660255432),
                    ("done", 0.6713297516107559),
                    ("board", 1269.5334906578064),
                    ("hud", 99.87571606040001),
                )
            },
            "cell_accuracy": {"model": {"value": 0.0}, "copy": {"value": 1.0}},
        }

    monkeypatch.setattr(fidelity, "teacher_forced", teacher_forced)
    corpus = validation_corpus(tmp_path, lengths=(9, 12, 10, 14), still=True)
    fidelity.measure(
        cast("WorldModel", cuda),
        sources=fidelity.validation_sources(corpus),
        t_g=16,
        s_max=4,
        settings=fidelity.Settings(
            spans=2,
            targets=2,
            rows=2,
            decisions=4,
            real_episodes=2,
            prefix=2,
            continuation=3,
            resamples=4,
        ),
        precision=nullcontext(),
    )
    assert casts_when_scored == [[]]
    assert cuda.casts == [torch.bfloat16]


def test_measure_refuses_episodes_too_short_to_continue(tmp_path: Path) -> None:
    corpus = validation_corpus(tmp_path, lengths=(9, 12))
    with pytest.raises(ValueError, match="long enough to continue"):
        fidelity.measure(
            tiny_model(craftax_schema()),
            sources=fidelity.validation_sources(corpus),
            t_g=16,
            s_max=4,
            settings=fidelity.Settings(
                spans=2,
                targets=3,
                rows=2,
                decisions=4,
                real_episodes=2,
                prefix=20,
                continuation=3,
                resamples=16,
            ),
            precision=nullcontext(),
        )


@pytest.mark.parametrize("flags", [(), ("--output", "f.json", "--wandb", "sometimes")])
def test_main_needs_an_output_and_a_mode_wandb_has(
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    monkeypatch.setattr(sys, "argv", ["fidelity.py", "step.pt", *flags])
    with pytest.raises(SystemExit):
        fidelity.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(fidelity.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


def test_main_writes_the_report_of_the_runs_measurement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = validation_corpus(tmp_path, lengths=(12, 17, 22))
    model = tiny_model(small_schema())
    config = SimpleNamespace(
        dataset=SimpleNamespace(corpus=str(corpus), t_g=16, s_max=4),
        step=SimpleNamespace(dtype_autocast=None),
    )
    measured: list[tuple[int, int, int, fidelity.Settings]] = []

    def load_trained(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: Sequence[str],
        device: torch.device,
    ) -> tuple[WorldModel, object]:
        assert (experiment, checkpoint, device) == (SMOKE, path, torch.device("cpu"))
        assert list(overrides) == ["base_dir=/b"]
        return model, config

    def measure(
        given: WorldModel,
        *,
        sources: Sequence[Source],
        t_g: int,
        s_max: int,
        settings: fidelity.Settings,
        precision: object,
    ) -> dict[str, PlainTree]:
        assert given is model
        assert isinstance(precision, nullcontext)
        measured.append((len(sources), t_g, s_max, settings))
        return {"summary": {"nll/nats_per_decision": 1.5}, "teacher_forced": {}}

    _Tracker.made.clear()
    monkeypatch.setattr(fidelity, "WandbTracker", _Tracker)
    monkeypatch.setattr(fidelity, "load_trained", load_trained)
    monkeypatch.setattr(fidelity, "measure", measure)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    path = tmp_path / "runs" / "smoke" / "checkpoints" / "step_00000004.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"checkpoint")
    output = tmp_path / "new" / "fidelity" / "smoke.json"
    settings = ["--spans", "2", "--targets", "4", "--rows", "2", "--decisions", "3"]
    settings += ["--real-episodes", "2", "--prefix", "2", "--continuation", "3"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fidelity.py",
            str(path),
            *("--experiment", SMOKE, "--override", "base_dir=/b", "--device", "cpu"),
            *("--resamples", "8", "--output", str(output), *settings),
        ],
    )
    clock = time.monotonic()
    assert fidelity.main() == 0
    elapsed = time.monotonic() - clock
    assert _Tracker.made == []
    assert measured == [
        (
            3,
            16,
            4,
            dataclasses.replace(
                fidelity.Settings(),
                spans=2,
                targets=4,
                rows=2,
                decisions=3,
                real_episodes=2,
                prefix=2,
                continuation=3,
                resamples=8,
            ),
        ),
    ]
    report = json_loads(output.read_text(), dict[str, object])
    assert report["schema"] == fidelity.SCHEMA
    assert report["summary"] == {"nll/nats_per_decision": 1.5}
    provenance = from_plain(report["provenance"], dict[str, object])
    load_seconds = provenance.pop("load_seconds")
    assert isinstance(load_seconds, float)
    assert 0 <= load_seconds < elapsed
    assert provenance == {
        "tag": "smoke-step_00000004",
        "checkpoint": str(path),
        "checkpoint_sha256": hashlib.sha256(b"checkpoint").hexdigest(),
        "experiment": SMOKE,
        "overrides": ["base_dir=/b"],
        "corpus": str(corpus),
        "validation_episodes": 3,
        "t_g": 16,
        "s_max": 4,
        "device": "cpu",
        "host": socket.gethostname(),
        "job": "",
        "command": sys.argv,
    }


class _Tracker:
    """Stand in for ``WandbTracker``: records its config, metrics, and close."""

    made: list[_Tracker] = []  # noqa: RUF012 -- The test reads the trackers main made.

    @dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
    class Config:
        project: str
        name: str
        group: str
        mode: str
        working_dir: str
        capture_console: bool
        run_config: dict[str, object]

        def make(self) -> _Tracker:
            tracker = _Tracker(self)
            _Tracker.made.append(tracker)
            return tracker

    def __init__(self, config: Config) -> None:
        self.config = config
        self.logged: list[tuple[dict[str, float], int]] = []
        self.closed = False

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        self.logged.append((metrics, step))

    def close(self) -> None:
        self.closed = True


def test_main_logs_every_number_to_wandb_when_asked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = validation_corpus(tmp_path, lengths=(12,))
    config = SimpleNamespace(
        dataset=SimpleNamespace(corpus=str(corpus), t_g=16, s_max=4),
        step=SimpleNamespace(dtype_autocast=None),
    )

    def load_trained(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: Sequence[str],
        device: torch.device,
    ) -> tuple[WorldModel, object]:
        del experiment, checkpoint, overrides, device
        return tiny_model(small_schema()), config

    def measure(model: WorldModel, **kwargs: object) -> dict[str, PlainTree]:
        del model, kwargs
        return {"summary": {"dream/x": 2.0, "label": "y"}, "flag": True}

    _Tracker.made.clear()
    monkeypatch.setattr(fidelity, "load_trained", load_trained)
    monkeypatch.setattr(fidelity, "measure", measure)
    monkeypatch.setattr(fidelity, "WandbTracker", _Tracker)
    monkeypatch.setattr(torch.cuda, "get_device_name", "name of {}".format)
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    path = tmp_path / "runs" / "r" / "checkpoints" / "step_9.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"c")
    output = tmp_path / "f.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fidelity.py",
            str(path),
            "--device",
            "cuda",
            "--output",
            str(output),
            "--wandb",
            "offline",
            "--tag",
            "t1",
        ],
    )
    assert fidelity.main() == 0
    (tracker,) = _Tracker.made
    assert (tracker.config.name, tracker.config.group) == ("fidelity-t1", "fidelity")
    assert tracker.config.mode == "offline"
    assert tracker.config.working_dir == str(output.parent / "wandb")
    assert tracker.config.project == "craftax-world-model"
    assert tracker.config.capture_console is False
    run_config = tracker.config.run_config
    assert (run_config["tag"], run_config["job"]) == ("t1", "77")
    assert run_config["device"] == "name of cuda"
    ((metrics, step),) = tracker.logged
    assert step == 0
    assert metrics["summary/dream/x"] == 2.0
    assert "flag" not in metrics
    assert "summary/label" not in metrics
    assert tracker.closed


def test_main_rejects_an_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "report.json"
    output.write_text("{}\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["fidelity.py", str(tmp_path / "c.pt"), "--output", str(output)],
    )
    with pytest.raises(FileExistsError, match=re.escape(str(output))):
        fidelity.main()


SMOKE: Final = "priml.baselines.craftax.world_model.experiments.exp_smoke"
"""The experiment the stand-in loader is asked for."""


def _column(sums: torch.Tensor, name: str) -> float:
    """Return one named column of ``score_span``'s sums."""
    return float(sums[fidelity.SPAN_COLUMNS.index(name)])


def _count(segment: Segment, name: str) -> int:
    """Return one named entry of ``counts``."""
    return int(fidelity.counts(segment)[fidelity.COUNTS.index(name)])


def _with_aux(segment: Segment, frame: int, **values: int) -> Segment:
    """Return ``segment`` with auxiliary fields of one frame replaced."""
    aux = segment.aux.clone()
    for name, value in values.items():
        aux[frame, FIELDS.index(name)] = value
    return dataclasses.replace(segment, aux=aux)


def validation_corpus(
    root: Path,
    *,
    lengths: tuple[int, ...],
    deaths: bool = False,
    still: bool = False,
    corpus: Path = Path("corpora/test.json"),
) -> Path:
    """Publish a training and a validation shard of ``lengths``; return the corpus.

    With ``deaths``, every other episode dies; with ``still``, every frame of an
    episode shows its first board.
    """
    entries: list[tuple[Path, ManifestLine]] = []
    for split, name in enumerate(("train", "val")):
        directory = root / name / "arm3" / "w0"
        directory.mkdir(parents=True)
        episodes: list[Episode] = []
        for index, decisions in enumerate(lengths):
            segment = random_segment(
                craftax_schema(),
                decisions,
                seed=10 * split + index,
                terminal=True,
            )
            reward = segment.reward.clamp(min=0)
            reward[-1] = -1 if deaths and index % 2 == 0 else 0
            cells = (
                segment.cells[:1].expand_as(segment.cells) if still else segment.cells
            )
            segment = dataclasses.replace(segment, reward=reward, cells=cells.clone())
            episodes.append(_episode(segment, index=index, split=split))
        line = write_shard(directory, index=0, episodes=episodes, provenance={})
        entries.append((directory, line))
    write_corpus(root / corpus, entries=entries)
    return root / corpus


def _episode(segment: Segment, *, index: int, split: int = 1) -> Episode:
    """Return an archived episode of a complete segment."""
    died = bool(segment.done[-1]) and int(segment.reward[-1]) == -1
    return Episode(
        receipt=Receipt(
            world_seed=index + 100 * split,
            sampling_seed=1,
            initial_state_hash=2,
            arm=3,
            split=split,
        ),
        actions=segment.actions,
        hashes=torch.zeros(1, dtype=torch.int64),
        cells=segment.cells,
        aux=segment.aux,
        reward=segment.reward,
        done=segment.done,
        summary={"death": int(died), "achievements": []},
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
