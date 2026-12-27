"""Tests for the capture environment: its records, their replay, and the v2 settings.

Every capture plays the game's kernels as Python (``eager``) on tiny worlds of
grass, whose clock runs out a few decisions after the reset, so an episode
is a few decisions long.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Final

import dataclasses

from treekle import from_plain

import numpy as np
import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game import step
from priml.baselines.craftax.game.state import (
    ACTION_OBS_SIZE,
    DEFAULT_MAX_TIMESTEPS,
    NUM_LEVELS,
    OBS_SIZE,
    SYMBOLIC_OBS_SIZE,
    Achievement,
    Action,
    env_state,
    env_stats,
)
from priml.baselines.craftax.game.step import Rules
from priml.baselines.craftax.rollout import Rollout, TorchPhiloxSampler
from priml.baselines.craftax.testing import tiny_policy
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import Episode, Receipt
from priml.baselines.craftax.world_model.capture.env import (
    EPSILON_STREAM,
    BranchStart,
    Captured,
    CaptureEnv,
    Schedule,
    _Open,
    _summary,
)
from priml.baselines.craftax.world_model.capture.seeds import (
    TRAIN,
    VALIDATION,
    episode_seed,
    splitmix64,
    world_split,
)
from priml.baselines.craftax.world_model.capture.source import RandomSource
from priml.baselines.craftax.world_model.index import FLOOR_AUX, floor_trace


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


_DECISIONS: Final = 3
"""Decisions an episode of ``_SHORT`` plays before its clock runs out."""

_SHORT: Final = partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - _DECISIONS)


@pytest.fixture(autouse=True)
def cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture as a host without CUDA does: unpinned buffers, no CUDA context to start.

    On a GPU host the first pinned buffer of a process starts the CUDA context,
    120 ms on the x86 host, which these tests of play and recording never use.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def short() -> Generator[None]:
    with eager(world=_SHORT):
        yield


def test_a_capture_without_buffers_is_refused() -> None:
    with pytest.raises(ValueError, match="num_buffers=0"):
        CaptureEnv(
            CaptureEnv.Config(num_envs=2, num_buffers=0),
            schedule=Schedule(budget=1),
        )


@pytest.mark.parametrize("chunk", [0, 100])
def test_a_chunk_off_the_hash_stride_is_refused(chunk: int) -> None:
    with pytest.raises(ValueError, match="multiple of 256"):
        CaptureEnv(
            CaptureEnv.Config(num_envs=2, chunk_decisions=chunk),
            schedule=Schedule(budget=1),
        )


def test_a_stall_limit_of_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="stall_limit=0"):
        CaptureEnv(
            CaptureEnv.Config(num_envs=2, stall_limit=0),
            schedule=Schedule(budget=1),
        )


@pytest.mark.parametrize(("name", "value"), [("epsilon_high", 1.0), ("stall_limit", 1)])
def test_a_setting_at_its_bound_is_accepted(
    short: None,
    name: str,
    value: float,
) -> None:
    del short
    config = CaptureEnv.Config(num_envs=2)
    setattr(config, name, value)
    env = CaptureEnv(config, schedule=Schedule(budget=1))
    assert env.failure == ""


def test_the_buffers_have_the_documented_shapes_and_types(short: None) -> None:
    del short
    config = CaptureEnv.Config(num_envs=2)
    config.rules.symbolic_observation = True
    env = CaptureEnv(config, schedule=Schedule(budget=1))
    buffers = (
        env.observations,
        env.action_mask,
        env.rewards,
        env.terminals,
        env.actions,
    )
    assert [(tuple(b.shape), b.dtype) for b in buffers] == [
        ((2, SYMBOLIC_OBS_SIZE), torch.float32),
        ((2, 43), torch.uint8),
        ((2,), torch.float32),
        ((2,), torch.float32),
        ((2, 1), torch.float32),
    ]
    assert env.rngs.dtype == np.uint32


def test_the_buffers_are_pinned_on_a_cuda_host(
    short: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del short
    zeros = _UnpinnedZeros(pins=[], zeros=torch.zeros)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "zeros", zeros)
    CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=1))
    assert zeros.pins == [True] * 5


def test_a_budget_counts_the_decisions_of_ended_episodes(short: None) -> None:
    del short
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=1),
        schedule=Schedule(budget=_DECISIONS + 1),
    )
    (first,) = _play(env, decisions=_DECISIONS)
    assert len(first.actions) == _DECISIONS
    assert env.receipt(0) is not None
    _play(env, decisions=_DECISIONS)
    assert env.finished()


def test_rules_replay_cannot_reproduce_are_refused() -> None:
    config = CaptureEnv.Config(num_envs=2)
    config.rules.collapse_sleep = False
    with pytest.raises(ValueError, match="rules replay reproduces"):
        CaptureEnv(config, schedule=Schedule(budget=1))


def test_an_episode_ending_at_the_necromancers_fall_records_and_replays_so() -> None:
    # A branch starts one hit from the boss's defeat, so its first NOOP ends it.
    with eager(world=_SHORT):
        states, rng = replay.reset_world(7)
        reset = replay.save(states, rng)
        env_state(states, 0).boss_progress = NUM_LEVELS - 1
        origin = replay.xor_bytes(replay.save(states, rng), right=reset)
        starts = _Starts(starts=[BranchStart(world_seed=7, origin=origin, point={})])
        config = CaptureEnv.Config(num_envs=1)
        config.rules.end_on_boss_defeat = True
        env = CaptureEnv(config, schedule=Schedule(budget=10**9), branches=starts)
        (episode,) = _play(env, decisions=1)
        played_on = dataclasses.replace(
            episode,
            receipt=dataclasses.replace(episode.receipt, end_on_boss_defeat=False),
        )
        statuses = [replay.verify(e) for e in (episode, played_on)]
    assert episode.receipt.end_on_boss_defeat
    assert len(episode.actions) == 1
    assert not episode.truncated
    assert statuses[0] == replay.MATCHED
    assert statuses[1] != replay.MATCHED


def test_a_world_split_capture_splits_each_episode_by_its_world() -> None:
    # Ordinals 0-3 are all training episodes by the ordinal's split.
    held = next(seed for seed in range(100) if world_split(seed) == VALIDATION)
    kept = next(seed for seed in range(100) if world_split(seed) == TRAIN)
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 1)):
        config = CaptureEnv.Config(
            num_envs=2,
            world_seeds=(held, kept),
            world_split=world_split,
        )
        env = CaptureEnv(config, schedule=Schedule(budget=4))
        episodes = _play(env, decisions=4)
    assert len(episodes) >= 4
    splits = {(e.receipt.world_seed, e.receipt.split) for e in episodes}
    assert splits == {(held, VALIDATION), (kept, TRAIN)}


def test_the_previous_action_layout_reads_none_after_a_reset(short: None) -> None:
    del short
    config = CaptureEnv.Config(num_envs=2)
    config.rules.previous_action = True
    env = CaptureEnv(config, schedule=Schedule(budget=1_000))
    assert env.observations.shape == (2, 844)
    assert env.observations[:, -1].tolist() == [43.0, 43.0]
    env.actions[:, 0] = torch.tensor([5.0, 7.0])
    env.step_buffer(0)
    assert env.observations[:, -1].tolist() == [5.0, 7.0]
    _play(env, decisions=_DECISIONS - 1)
    assert env.observations[:, -1].tolist() == [43.0, 43.0]


def test_each_buffer_steps_its_own_rows_alone(short: None) -> None:
    del short
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=6, num_buffers=3),
        schedule=Schedule(budget=10**9),
    )
    assert [env.buffer_slice(b) for b in range(3)] == [
        slice(0, 2),
        slice(2, 4),
        slice(4, 6),
    ]
    env.step_buffer(1)
    assert [env.decisions(row) for row in range(6)] == [0, 0, 1, 1, 0, 0]


@pytest.mark.parametrize("action", [-1.0, 43.0, float("nan")])
def test_an_action_outside_the_schema_stops_recording(
    short: None,
    action: float,
) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=1_000))
    env.actions[0, 0] = action
    env.step_buffer(0)
    assert "outside 0-42" in env.failure
    assert env.receipt(0) is None
    assert (env.decisions(0), env.returned(0), env.decisions(1)) == (0, 0.0, 1)
    assert env.in_flight() == 1
    _play(env, decisions=_DECISIONS)
    assert env.finished()
    assert env.decisions(1) == 0


def test_an_episode_past_max_decisions_is_dropped_and_stops_recording(
    short: None,
) -> None:
    del short
    config = CaptureEnv.Config(num_envs=2, max_decisions=1)
    env = CaptureEnv(config, schedule=Schedule(budget=10**9))
    env.actions[:, 0] = 0.0
    env.step_buffer(0)
    assert not env.failure
    assert env.decisions(0) == 1
    env.step_buffer(0)
    assert env.failure == "An episode exceeds 1 decisions."
    assert [env.receipt(row) for row in range(2)] == [None, None]
    assert env.in_flight() == 0
    assert env.finished()


def test_a_recording_row_reads_its_decisions_and_achievement_return(
    short: None,
) -> None:
    # The tiny world's tree stands above the start: facing it, DO collects wood.
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=1), schedule=Schedule(budget=10**9))
    for action in (Action.UP, Action.DO):
        env.actions[0, 0] = float(action.value)
        env.step_buffer(0)
    assert (env.decisions(0), env.returned(0)) == (2, 1.0)


@eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 1))
def test_random_play_records_what_replay_record_records() -> None:
    # Each action drawn among the legal ones by splitmix64 from the episode's
    # sampling seed, as replay.record draws; replay.record equals the reference
    # recordings (the parity suite checks it), so equal records here make this
    # capture the reference's. Two rounds of one-decision episodes: each row
    # resets into a second episode, its stream from its own seed.
    env = CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=10**9))
    streams = [0, 0]
    finished: list[Captured] = []
    while len(finished) < 4:
        for e in range(2):
            receipt = env.receipt(e)
            assert receipt is not None
            if not env.decisions(e):
                streams[e] = receipt.sampling_seed
            streams[e], draw = splitmix64(streams[e])
            legal = env.action_mask[e].nonzero().flatten()
            env.actions[e, 0] = float(legal[draw % len(legal)])
        env.step_buffer(0)
        finished += env.episodes()
    for episode in finished:
        receipt = episode.receipt
        recorded = replay.record(
            world_seed=receipt.world_seed,
            sampling_seed=receipt.sampling_seed,
            max_decisions=len(episode.actions),
        )
        assert recorded.receipt == dataclasses.replace(receipt, split=0)
        assert torch.equal(episode.actions, recorded.actions)
        assert torch.equal(episode.hashes, recorded.hashes)
        assert episode.floors == floor_trace(
            aux=recorded.aux,
            reward=recorded.reward,
            done=recorded.done,
        )


def test_a_full_chunk_moves_into_its_episode_and_hashes_keep_their_stride() -> None:
    # Two decisions on a world as a 256-decision chunk fills: the row is set as
    # if 255 decisions were recorded, so the first fills the chunk and the
    # second is decision 256, which takes a stride hash, and ends the episode.
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 2)):
        env = CaptureEnv(
            CaptureEnv.Config(num_envs=1, chunk_decisions=256),
            schedule=Schedule(budget=10**9),
        )
        rows = env._rows
        rows.fill[0] = rows.decisions[0] = 255
        rows.hash_fill[0] = 0
        env.actions[0, 0] = 2.0
        env.step_buffer(0)
        assert (rows.fill.item(0), rows.decisions.item(0)) == (0, 256)
        stride = replay.fnv1a_numba(env.states.view(np.uint8))
        # The row resets once its episode ends: its last State, played on a copy.
        after, rng, stats = env.states.copy(), env.rngs.copy(), rows.stats.copy()
        step.play_numba(env_state(after, 0), rng, env_stats(stats, 0), 1, Rules())
        final = replay.fnv1a_numba(after.view(np.uint8))
        env.actions[0, 0] = 1.0
        env.step_buffer(0)
        (episode,) = env.episodes()
    assert len(episode.actions) == 257
    assert episode.actions[-2:].tolist() == [2, 1]
    assert episode.hashes.numpy().view(np.uint64).tolist() == [stride, final]


def test_the_summary_counts_floors_and_achievements_from_the_episode(
    short: None,
) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=10**9))
    (episode, *_) = _play(env, decisions=_DECISIONS, episodes=1)
    frames = _replayed(episode)
    summary = episode.summary
    floors = from_plain(summary["floors"], list[dict[str, object]])
    decisions = [from_plain(f["decisions"], int) for f in floors]
    visited = frames.aux[:, FLOOR_AUX].bincount(minlength=9).tolist()
    assert decisions == visited == [_DECISIONS, *[0] * 8]
    assert from_plain(floors[0]["reached"], int) == 1
    assert from_plain(summary["episode"], int) == 0
    died = bool(frames.done[-1]) and int(frames.reward[-1]) == -1
    assert from_plain(summary["death"], int) == int(died)
    assert from_plain(summary["timeout"], int) == 1
    assert episode.floors.died == died
    assert "epsilon" not in summary
    assert "truncated" not in summary
    assert list(summary)[:5] == ["episode", "environment", "return", "death", "timeout"]
    assert floors[0]["kills"] == 0


def test_the_summary_holds_what_the_player_achieved(short: None) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=1), schedule=Schedule(budget=1))
    for action in (Action.UP, Action.DO, Action.NOOP):
        env.actions[0, 0] = float(action.value)
        env.step_buffer(0)
    (episode,) = env.episodes()
    assert episode.summary["achievements"] == [Achievement.COLLECT_WOOD.value]
    assert episode.summary["return"] == 1


@pytest.mark.parametrize(
    ("health", "died"),
    [(0.0, True), (0.97, False)],
    ids=["dead", "barely-alive"],
)
def test_an_episode_ends_in_death_only_once_health_runs_out(
    short: None,
    health: float,
    died: bool,
) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=1), schedule=Schedule(budget=1))
    env_state(env.states, 0).player_health = np.float32(health)
    (episode,) = _play(env, decisions=_DECISIONS)
    summary = episode.summary
    assert (summary["death"], summary["timeout"]) == (int(died), int(not died))
    assert episode.floors.died == died


def test_epsilon_one_replaces_every_action_by_a_legal_draw(short: None) -> None:
    # The policy plays NOOP; each decision the override draws once to pass its
    # epsilon of 1, then picks among the legal actions, from the sampling seed.
    del short
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=2, epsilon=1.0),
        schedule=Schedule(budget=10**9),
    )
    streams: list[int] = []
    for e in range(2):
        receipt = env.receipt(e)
        assert receipt is not None
        streams.append(receipt.sampling_seed)
    drawn: list[list[int]] = [[], []]
    finished: list[Captured] = []
    while len(finished) < 2:
        for e in range(2):
            streams[e], _ = splitmix64(streams[e])
            streams[e], pick = splitmix64(streams[e])
            legal = env.action_mask[e].nonzero().flatten()
            drawn[e].append(int(legal[pick % len(legal)]))
        env.actions[:, 0] = 0.0
        env.step_buffer(0)
        finished += env.episodes()
    for episode in finished:
        row = from_plain(episode.summary["environment"], int)
        assert episode.actions.tolist() == drawn[row]
        assert replay.verify(episode) == replay.MATCHED


def test_an_epsilon_range_draws_each_episodes_epsilon_into_its_summary(
    short: None,
) -> None:
    del short
    config = CaptureEnv.Config(num_envs=2, epsilon=0.25, epsilon_high=0.75)
    episodes = _play(
        CaptureEnv(config, schedule=Schedule(budget=10**9)),
        decisions=_DECISIONS,
        episodes=2,
    )
    drawn = [from_plain(e.summary["epsilon"], float) for e in episodes]
    assert all(0.25 <= value <= 0.75 for value in drawn)
    assert drawn[0] != drawn[1]
    for episode, value in zip(episodes, drawn, strict=True):
        _, draw = splitmix64(episode.receipt.sampling_seed ^ EPSILON_STREAM)
        assert value == pytest.approx(0.25 + 0.5 * draw / (1 << 64), rel=1e-6)


def test_the_stall_cap_truncates_training_episodes_that_replay() -> None:
    config = CaptureEnv.Config(num_envs=2, stall_limit=2)
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 10)):
        env = CaptureEnv(config, schedule=Schedule(budget=10**9))
        (episode, *_) = _play(env, decisions=10, episodes=1)
        frames = _replayed(episode)
        row = from_plain(episode.summary["environment"], int)
        assert env.receipt(row) is None
        env.step_buffer(0)
    assert episode.truncated
    assert not bool(frames.done[-1])
    assert episode.summary["truncated"] == 1
    assert (episode.summary["death"], episode.summary["timeout"]) == (0, 0)
    assert episode.receipt.split == TRAIN
    assert len(episode.actions) == 2
    assert bool((frames.reward <= 0).all())
    assert float(env.terminals[row]) == 1.0
    assert env.receipt(row) is not None


def test_a_budget_drains_the_capture(short: None) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=3), schedule=Schedule(budget=1))
    episodes = _play(env, decisions=2 * _DECISIONS)
    assert env.finished()
    ordinals = {from_plain(e.summary["episode"], int) for e in episodes}
    assert ordinals == {0, 1, 2}


@eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 1))
def test_a_budget_of_one_decision_records_one_episode_per_environment_on_its_world() -> (
    None
):
    # As a ghost pilot plays: rows reset in order at construction, so
    # environment ``i`` records ordinal ``i``, from world ``world_seeds[i]``,
    # whichever of the two buffers steps first. Episodes of one decision.
    config = CaptureEnv.Config(num_envs=4, num_buffers=2, world_seeds=tuple(range(16)))
    env = CaptureEnv(config, schedule=Schedule(arm=2, budget=1))
    episodes: list[Captured] = []
    for _ in range(2):
        for buffer in (1, 0):
            env.step_buffer(buffer)
        episodes += env.episodes()
    assert env.finished()
    rows = sorted(
        (
            from_plain(e.summary["episode"], int),
            from_plain(e.summary["environment"], int),
            e.receipt.world_seed,
        )
        for e in episodes
    )
    assert rows == [(i, i, i) for i in range(4)]


def test_without_fixed_worlds_every_episode_plays_its_own_seed(short: None) -> None:
    del short
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=3),
        schedule=Schedule(arm=2, worker=1, generation=3, budget=1),
    )
    episodes = _play(env, decisions=2 * _DECISIONS)
    assert len(episodes) == 3
    for episode in episodes:
        ordinal = from_plain(episode.summary["episode"], int)
        receipt = episode.receipt
        assert (receipt.split, receipt.world_seed) == episode_seed(
            ordinal,
            arm=2,
            worker=1,
            generation=3,
        )


# Random play on three rows over two worlds, one decision a poll, in episodes of one
# decision until 4 have ended, so rows reset into their next episodes mid-capture.
@eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 1))
def test_fixed_worlds_start_every_episode_from_its_worlds_state_and_stream(
    tmp_path: Path,
) -> None:
    worlds = (3, 11)
    config = RandomSource.Config(steps_per_poll=1)
    config.env.num_envs = 3
    config.env.world_seeds = worlds
    source = config.make()
    source.start(schedule=Schedule(budget=4), run_dir=tmp_path)
    env = source.env
    assert env is not None
    starts = {seed: replay.save(*replay.reset_world(seed)) for seed in worlds}
    started: list[int] = []
    episodes: list[Captured] = []
    while not source.finished():
        # A recorded row without a decision has just reset into its episode.
        for row in range(env.num_envs):
            receipt = env.receipt(row)
            if receipt is not None and not env.decisions(row):
                state = replay.save(env.states[row : row + 1], env.rngs[row : row + 1])
                assert state == starts[receipt.world_seed]
                started.append(receipt.world_seed)
        episodes += source.poll()
    ordinals = [from_plain(e.summary["episode"], int) for e in episodes]
    assert sorted(ordinals) == list(range(len(episodes)))
    assert sorted(started) == sorted(e.receipt.world_seed for e in episodes)
    assert len(episodes) > env.num_envs
    for episode, ordinal in zip(episodes, ordinals, strict=True):
        assert episode.receipt.world_seed == worlds[ordinal % len(worlds)]
        assert replay.verify(episode) == replay.MATCHED
    assert len({e.receipt.sampling_seed for e in episodes}) == len(episodes)


def test_a_branch_starts_from_its_parents_state_and_replays() -> None:
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 6)):
        parent = replay.record(world_seed=7, sampling_seed=11, max_decisions=6)
        decision = len(parent.actions) // 2
        origin = replay.origin(parent, decision=decision)
        starts = _Starts(
            starts=[
                BranchStart(world_seed=7, origin=origin, point={"decision": decision}),
            ],
        )
        env = CaptureEnv(
            CaptureEnv.Config(num_envs=2),
            schedule=Schedule(budget=10**9, generation=2),
            branches=starts,
        )
        assert env.receipt(1) is None
        (branch,) = _play(env, decisions=6)
        status = replay.verify(branch)
    assert env.finished()
    assert branch.origin == origin
    assert branch.receipt.world_seed == 7
    assert len(branch.actions) == len(parent.actions) - decision
    assert branch.summary["branch"] == {"decision": decision}
    assert status == replay.MATCHED


def test_every_environment_records_a_branch_until_the_pool_is_used_up(
    short: None,
) -> None:
    del short
    unchanged = bytes(replay.SNAPSHOT_BYTES)
    starts = _Starts(
        starts=[
            BranchStart(world_seed=seed, origin=unchanged, point={}) for seed in (3, 5)
        ],
    )
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=3),
        schedule=Schedule(budget=10**9),
        branches=starts,
    )
    receipts = [env.receipt(row) for row in range(3)]
    assert [r and r.world_seed for r in receipts] == [3, 5, None]


@eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - 1))
def test_the_ports_rollout_captures_episodes_that_replay() -> None:
    # One one-step rollout of a tiny policy: every row's one-decision episode ends.
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=2, num_buffers=2),
        schedule=Schedule(budget=10**9),
    )
    torch.manual_seed(0)
    config = Rollout.Config()
    config.horizon = 1
    config.num_slots = 1
    rollout = Rollout(
        config,
        policy=tiny_policy(dtype=torch.float32).make(),
        sampler=TorchPhiloxSampler.Config().make(),
        env=env,
        device=torch.device("cpu"),
    )
    try:
        rollout.collect(0)
    finally:
        rollout.close()
    finished = env.episodes()
    assert len(finished) == env.num_envs
    for episode in finished:
        assert replay.verify(episode) == replay.MATCHED
        frames = _replayed(episode)
        assert episode.floors == floor_trace(
            aux=frames.aux,
            reward=frames.reward,
            done=frames.done,
        )


def test_the_observation_size_follows_the_layout() -> None:
    config = CaptureEnv.Config()
    assert config.observation_size == OBS_SIZE
    config.rules.previous_action = True
    assert config.observation_size == ACTION_OBS_SIZE
    config.rules.previous_action = False
    config.rules.symbolic_observation = True
    assert config.observation_size == SYMBOLIC_OBS_SIZE


@pytest.mark.parametrize(
    ("name", "value"),
    [("epsilon", -0.25), ("epsilon_high", 1.5), ("max_decisions", 0)],
)
def test_an_epsilon_off_zero_to_one_or_no_decisions_is_refused(
    name: str,
    value: float,
) -> None:
    config = CaptureEnv.Config(num_envs=2)
    setattr(config, name, value)
    with pytest.raises(ValueError, match="max_decisions > 0"):
        CaptureEnv(config, schedule=Schedule(budget=1))


def test_a_drain_records_no_episode_after_the_ones_in_flight(short: None) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=10**9))
    env.drain()
    assert not env.finished()
    episodes = _play(env, decisions=2 * _DECISIONS)
    assert env.finished()
    assert len(episodes) == 2
    assert [env.receipt(row) for row in range(2)] == [None, None]


@pytest.mark.parametrize("reward", [-2.0, 0.5, 235.0])
def test_a_reward_outside_the_schema_drops_its_episode_and_stops(
    short: None,
    reward: float,
) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=2), schedule=Schedule(budget=10**9))
    env.actions[:, 0] = 0.0
    env.step_buffer(0)
    env._rows.chunk_rewards[0, 0] = reward
    episodes = _play(env, decisions=_DECISIONS)
    assert env.failure == "A reward lies outside the schema."
    assert [from_plain(e.summary["environment"], int) for e in episodes] == [1]
    assert env.finished()


def test_an_ordinal_past_the_seed_range_stops_recording_at_the_reset(
    short: None,
) -> None:
    del short
    env = CaptureEnv(
        CaptureEnv.Config(num_envs=2),
        schedule=Schedule(first_episode=20 * 10_000_000, budget=10**9),
    )
    assert "leaves the worker's seed range" in env.failure
    assert [env.receipt(row) for row in range(2)] == [None, None]
    assert env.finished()


@pytest.mark.parametrize(
    ("floors", "before", "killed", "kills", "decisions"),
    [([0, 0, 1, 1, 2, 2], 1, 8, 7, 1), ([0, 0, 1, 1, 2], 0, 9, 9, 0)],
    ids=["cleared-at-the-limit", "cleared-past-it-and-ended-on-arrival"],
)
def test_the_summary_counts_descents_clears_and_health_snaps(
    floors: list[int],
    before: int,
    killed: int,
    kills: int,
    decisions: int,
) -> None:
    episode = _Open(
        receipt=Receipt(
            world_seed=1,
            sampling_seed=2,
            initial_state_hash=3,
            arm=0,
            split=TRAIN,
        ),
        ordinal=5,
        environment=1,
        epsilon=np.float32(0.0),
        killed=np.array([0, before, 0, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        origin=b"",
        point=None,
    )
    summary = _summary(
        episode,
        floors=floors,
        killed=np.array([0, killed, 2, 0, 0, 0, 0, 0, 0], dtype=np.int64),
        achievements=[4, 7],
        returned=np.float32(1.5),
        health_snaps=3,
        death=False,
        timeout=False,
        truncated=False,
        ranged=False,
    )
    assert summary["health_snaps"] == 3
    assert summary["achievements"] == [4, 7]
    assert from_plain(summary["floors"], list[dict[str, int]])[:4] == [
        {"reached": 1, "decisions": 2, "kills": 0, "cleared": 0, "descended": 1},
        {"reached": 1, "decisions": 2, "kills": kills, "cleared": 1, "descended": 1},
        {
            "reached": 1,
            "decisions": decisions,
            "kills": 2,
            "cleared": 0,
            "descended": 0,
        },
        {"reached": 0, "decisions": 0, "kills": 0, "cleared": 0, "descended": 0},
    ]


def test_an_episodes_floor_trace_marks_every_change_of_floor(short: None) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=1), schedule=Schedule(budget=1))
    env.actions[0, 0] = float(Action.NOOP.value)
    for floor in (1, 2, 2):
        env_state(env.states, 0).player_level = floor
        env.step_buffer(0)
    (episode,) = env.episodes()
    assert episode.floors.changes == ((0, 1), (1, 2))


def test_the_summary_counts_the_decisions_with_health_off_its_token_grid(
    short: None,
) -> None:
    del short
    env = CaptureEnv(CaptureEnv.Config(num_envs=1), schedule=Schedule(budget=1))
    env_state(env.states, 0).player_health = np.float32(0.97)
    (episode,) = _play(env, decisions=_DECISIONS)
    assert episode.summary["health_snaps"] == _DECISIONS


@dataclasses.dataclass(slots=True, kw_only=True)
class _Starts:
    """Branch starts handed out in order, then none."""

    starts: list[BranchStart]

    def start(self, ordinal: int) -> BranchStart | None:
        return self.starts[ordinal] if ordinal < len(self.starts) else None


@dataclasses.dataclass(slots=True, kw_only=True)
class _UnpinnedZeros:
    """Stand in for ``torch.zeros`` on a host without CUDA, keeping each pin asked for."""

    pins: list[bool | None]
    zeros: Callable[..., torch.Tensor]

    def __call__(
        self,
        *size: int,
        dtype: torch.dtype | None = None,
        pin_memory: bool | None = None,
    ) -> torch.Tensor:
        self.pins.append(pin_memory)
        return self.zeros(*size, dtype=dtype)


def _replayed(episode: Captured) -> Episode:
    """Return a captured episode with the frames replay regenerates of it."""
    empty = torch.empty(0)
    return replay.replay(
        Episode(
            receipt=episode.receipt,
            actions=episode.actions,
            hashes=episode.hashes,
            cells=empty,
            aux=empty,
            reward=empty,
            done=empty,
            summary=episode.summary,
            origin=episode.origin,
            truncated=episode.truncated,
        ),
    )


def _play(env: CaptureEnv, *, decisions: int, episodes: int = 0) -> list[Captured]:
    """Step every environment with NOOP until ``episodes`` end, or it finishes."""
    finished: list[Captured] = []
    for _ in range(decisions):
        env.actions[:, 0] = 0.0
        env.step_buffer(0)
        finished += env.episodes()
        if (episodes and len(finished) >= episodes) or env.finished():
            break
    return finished


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
