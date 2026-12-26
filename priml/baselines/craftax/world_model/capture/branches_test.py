"""Tests for branch pools: point selection, the pool file, and the feeder."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import threading

import numpy as np
import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game.state import env_state
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    FloorTrace,
    Receipt,
    ReplayEpisode,
    write_replay_shard,
)
from priml.baselines.craftax.world_model.capture.branches import (
    BranchFeeder,
    BranchPoint,
    read_pool,
    select_points,
    write_pool,
)
from priml.lib import zstd_compat


if TYPE_CHECKING:
    from pathlib import Path


def test_points_are_first_entries_and_spaced_times_on_the_chosen_floors(
    tmp_path: Path,
) -> None:
    visits = ((0, 0), (100, 5), (3_000, 6), (3_500, 8))
    episodes = [
        _stored(10_000, visits),
        _stored(9_000, visits, split=1),
        _stored(8_000, visits, arm=0),
        _stored(7_000, visits, frames=b"not replayable"),
        _stored(6_000, ((0, 0), (10, 5), (20, 4), (5_000, 5))),
        _stored(5_000, visits, branch=True),
    ]
    line = write_replay_shard(
        tmp_path,
        index=4,
        episodes=episodes,
        stride=256,
        provenance={},
    )
    points = select_points(
        [(tmp_path, line)],
        arm=1,
        floors={5, 6, 8},
        spacing=1_000,
        windows={8: 2_000},
    )
    got = [(p.episode, p.decision, p.floor, p.kind) for p in points]
    assert got == [
        (0, 100, 5, "entry"),
        (0, 1_100, 5, "time"),
        (0, 2_100, 5, "time"),
        (0, 3_000, 6, "entry"),
        (0, 3_500, 8, "entry"),
        (0, 4_500, 8, "time"),
        (4, 10, 5, "entry"),
        (4, 5_990, 5, "time"),
    ]
    assert all((p.directory, p.shard) == (tmp_path, "shard-000004") for p in points)


def test_a_pool_round_trips_in_order(tmp_path: Path) -> None:
    points = [
        BranchPoint(
            directory=tmp_path / "train" / "arm0" / "w1",
            shard="shard-000002",
            episode=episode,
            decision=decision,
            floor=6,
            kind="time",
        )
        for episode, decision in ((3, 900), (0, 12), (3, 5))
    ]
    pool = tmp_path / "branch" / "pools" / "arm0-w1.jsonl"
    write_pool(pool, points[:1])
    write_pool(pool, points)
    assert read_pool(pool) == points


@eager(world=tiny_world)
def test_the_feeder_computes_each_start_once_and_none_past_its_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    origin = Mock(return_value=b"")
    monkeypatch.setattr(replay, "origin", origin)
    feeder = _feeder(tmp_path, ahead=2)
    try:
        assert feeder.start(0) is not None
        assert feeder.start(1) is not None
    finally:
        feeder.close()
    computed = [cast(int, call.kwargs["decision"]) for call in origin.call_args_list]
    assert computed in ([1, 2], [1, 2, 3])


@eager(world=tiny_world)
def test_the_feeder_replays_on_its_own_threads_until_closed(tmp_path: Path) -> None:
    before = set(threading.enumerate())
    feeder = _feeder(tmp_path, ahead=4)
    try:
        assert feeder.start(0) is not None
        replaying = set(threading.enumerate()) - before
    finally:
        feeder.close()
    assert len(replaying) == 1
    assert replaying.isdisjoint(threading.enumerate())


def _feeder(root: Path, *, ahead: int) -> BranchFeeder:
    """Return a one-thread feeder of four branches, before decisions 1 to 4."""
    parent, _ = _parent(world_seed=5)
    _write_branches(root, parents=(parent,), decisions=((0, 1), (0, 2), (0, 3), (0, 4)))
    config = BranchFeeder.Config(pools=root / "pools", ahead=ahead, threads=1)
    return BranchFeeder(config, arm=2, worker=1, first_episode=0)


def test_a_parent_missing_from_the_pools_node_is_named(tmp_path: Path) -> None:
    point = BranchPoint(
        directory=tmp_path / "train" / "arm2" / "w0",
        shard="shard-000000",
        episode=0,
        decision=3,
        floor=0,
        kind="time",
    )
    write_pool(tmp_path / "pools" / "arm2-w1.jsonl", [point])
    feeder = BranchFeeder(
        BranchFeeder.Config(pools=tmp_path / "pools", ahead=1, threads=1),
        arm=2,
        worker=1,
        first_episode=0,
    )
    try:
        with pytest.raises(FileNotFoundError, match="publishes no shard-000000"):
            feeder.start(0)
    finally:
        feeder.close()


@pytest.mark.parametrize(("ahead", "threads"), [(0, 1), (1, 0)])
def test_a_feeder_needs_a_start_ahead_and_a_thread(
    tmp_path: Path,
    ahead: int,
    threads: int,
) -> None:
    config = BranchFeeder.Config(pools=tmp_path, ahead=ahead, threads=threads)
    with pytest.raises(ValueError, match="must be positive"):
        BranchFeeder(config, arm=0, worker=0, first_episode=0)


def test_a_parent_that_is_itself_a_branch_is_refused(tmp_path: Path) -> None:
    shard = tmp_path / "train" / "arm2" / "w0"
    shard.mkdir(parents=True)
    parent = _stored(3, ((0, 0),), arm=2)
    branch = ReplayEpisode(
        receipt=parent.receipt,
        actions=parent.actions,
        hashes=parent.hashes,
        snapshots=parent.snapshots,
        floors=parent.floors,
        summary=parent.summary,
        origin=bytes(replay.SNAPSHOT_BYTES),
    )
    line = write_replay_shard(
        shard,
        index=0,
        episodes=[branch],
        stride=256,
        provenance={},
    )
    point = BranchPoint(
        directory=shard,
        shard=line.shard,
        episode=0,
        decision=1,
        floor=0,
        kind="time",
    )
    write_pool(tmp_path / "pools" / "arm2-w1.jsonl", [point])
    feeder = BranchFeeder(
        BranchFeeder.Config(pools=tmp_path / "pools"),
        arm=2,
        worker=1,
        first_episode=0,
    )
    try:
        with pytest.raises(ValueError, match="start at their reset"):
            feeder.start(0)
    finally:
        feeder.close()


def test_the_feeder_hands_out_each_parents_state_then_none(tmp_path: Path) -> None:
    with eager(world=tiny_world):
        first, snapshots = _parent(world_seed=5)
        second, _ = _parent(world_seed=6)
        points = _write_branches(
            tmp_path,
            parents=(first, second),
            decisions=((0, 2), (0, 3), (0, 257), (0, 513), (1, 3)),
        )
        config = BranchFeeder.Config(pools=tmp_path / "pools", ahead=2, threads=2)
        feeder = BranchFeeder(config, arm=2, worker=1, first_episode=1)
        try:
            starts = [feeder.start(ordinal) for ordinal in range(1, 6)]
        finally:
            feeder.close()
        origins = [
            replay.origin(first, decision=3),
            replay.origin(first, decision=257, snapshot=snapshots[0]),
            replay.origin(first, decision=513, snapshot=snapshots[1]),
            replay.origin(second, decision=3),
        ]
    *started, after = starts
    assert after is None
    assert [begun.world_seed for begun in started if begun is not None] == [5, 5, 5, 6]
    for begun, point, origin in zip(started, points[1:], origins, strict=True):
        assert begun is not None
        assert begun.point == point.to_json()
        assert begun.origin == origin


def _parent(*, world_seed: int) -> tuple[ReplayEpisode, list[replay.Snapshot]]:
    """Return an episode of 514 NOOPs and its snapshots before decisions 256 and 512."""
    states, rng = replay.reset_world(world_seed)
    start = replay.Snapshot(decision=0, state=replay.save(states, rng))
    snapshots: list[replay.Snapshot] = []
    for decision in (256, 512):
        env_state(states, 0).timestep = decision
        state = replay.save(states, rng)
        snapshots.append(replay.Snapshot(decision=decision, state=state))
    hashes = [*(_hash(snapshot) for snapshot in (start, *snapshots)), 0]
    parent = ReplayEpisode(
        receipt=Receipt(
            world_seed=world_seed,
            sampling_seed=3,
            initial_state_hash=_hash(start),
            arm=2,
            split=0,
        ),
        actions=torch.zeros(514, dtype=torch.uint8),
        hashes=torch.from_numpy(np.array(hashes, np.uint64).view(np.int64)),
        snapshots=b"".join(
            zstd_compat.compress(replay.xor_bytes(snapshot.state, right=start.state))
            for snapshot in snapshots
        ),
        floors=FloorTrace(changes=((0, 0),), died=False),
        summary={},
    )
    return parent, snapshots


def _write_branches(
    root: Path,
    *,
    parents: tuple[ReplayEpisode, ...],
    decisions: tuple[tuple[int, int], ...],
) -> list[BranchPoint]:
    """Write each parent to its own shard and the pool of ``(parent, decision)`` points."""
    directory = root / "train" / "arm2" / "w0"
    directory.mkdir(parents=True)
    lines = [
        write_replay_shard(
            directory,
            index=index,
            episodes=[parent],
            stride=256,
            provenance={},
        )
        for index, parent in enumerate(parents)
    ]
    points = [
        BranchPoint(
            directory=directory,
            shard=lines[parent].shard,
            episode=0,
            decision=decision,
            floor=0,
            kind="time",
        )
        for parent, decision in decisions
    ]
    write_pool(root / "pools" / "arm2-w1.jsonl", points)
    return points


def _hash(snapshot: replay.Snapshot) -> int:
    """Return the state hash of a snapshot's State."""
    states, _ = replay.load(snapshot.state)
    return int(replay.fnv1a_numba(states.view(np.uint8)))


def _stored(
    decisions: int,
    changes: tuple[tuple[int, int], ...],
    *,
    arm: int = 1,
    split: int = 0,
    frames: bytes = b"",
    branch: bool = False,
) -> ReplayEpisode:
    """Return a replay-shard episode of ``decisions`` NOOPs with a floor trace."""
    return ReplayEpisode(
        receipt=Receipt(
            world_seed=100_000_000 + decisions,
            sampling_seed=0,
            initial_state_hash=0,
            arm=arm,
            split=split,
        ),
        actions=torch.zeros(decisions, dtype=torch.uint8),
        hashes=torch.zeros(-(-decisions // 256) + 1, dtype=torch.int64),
        snapshots=b"",
        floors=FloorTrace(changes=changes, died=False),
        summary={"branch": {"decision": 100}} if branch else {},
        frames=frames,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
