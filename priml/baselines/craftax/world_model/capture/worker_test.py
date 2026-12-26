"""Tests for the capture worker: splits, the budget, resumption, halts and markers.

The worker plays ``RandomSource``: random legal play, its kernels run as
Python (``eager``) on tiny worlds whose clock runs out at the first decision
after the reset, or the second on a world of odd seed, so a test captures real
episodes in moments.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import dataclasses
import logging
import shutil
import time

from configgle import Fig
from treekle import from_plain

import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game import jit
from priml.baselines.craftax.game.jit import package_digest
from priml.baselines.craftax.game.state import DEFAULT_MAX_TIMESTEPS
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    Episode,
    FloorTrace,
    Receipt,
    ReplayEpisode,
    read_manifest,
    read_summaries,
    write_replay_shard,
    write_shard,
)
from priml.baselines.craftax.world_model.capture import worker as worker_module
from priml.baselines.craftax.world_model.capture.branches import BranchFeeder
from priml.baselines.craftax.world_model.capture.control import (
    CaptureHaltedError,
    completed,
    halt,
    started,
)
from priml.baselines.craftax.world_model.capture.env import Captured, Schedule
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.capture.source import (
    CaptureError,
    PolicySource,
    RandomSource,
)
from priml.baselines.craftax.world_model.capture.worker import (
    CaptureReport,
    CaptureWorker,
    shard_directory,
)
from priml.baselines.craftax.world_model.index import floor_trace
from priml.baselines.craftax.world_model.snapshots import replay_episodes


if TYPE_CHECKING:
    from collections.abc import Generator

    import numpy as np

    from priml.baselines.craftax.game.state import Array1, EnvState


_DECISIONS: Final = 1
"""Decisions an episode of an even world seed plays; an odd one plays twice as many."""


def _world(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill the tiny world, its clock running out after 1 decision, 2 on an odd seed."""
    tiny_world(
        state,
        rng,
        timestep=DEFAULT_MAX_TIMESTEPS - _DECISIONS * (1 + int(rng[0]) % 2),
    )


@pytest.fixture(autouse=True)
def cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture as a host without CUDA does: unpinned buffers, no CUDA context to start.

    On a GPU host the first pinned buffer of a process starts the CUDA context,
    120 ms on the x86 host, which these tests of play and recording never use.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(autouse=True)
def tiny() -> Generator[None]:
    with eager(world=_world):
        yield


def test_a_workers_shards_live_under_its_split_arm_and_index() -> None:
    root = Path("archive")
    assert shard_directory(root, split=TRAIN, arm=1, worker=2) == root / "train/arm1/w2"
    assert (
        shard_directory(root, split=VALIDATION, arm=3, worker=0) == root / "val/arm3/w0"
    )


def test_a_worker_publishes_replayable_shards_of_both_splits(tmp_path: Path) -> None:
    train = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    _publish(train, index=0, ordinals=(18,))
    report = _worker(tmp_path, decisions=_DECISIONS + 1).capture()
    ordinals: list[int] = []
    decisions = 0
    for split in (TRAIN, VALIDATION):
        directory = shard_directory(tmp_path, split=split, arm=1, worker=2)
        for line in read_manifest(directory)[split == TRAIN :]:
            assert line.snapshot_stride == 256
            assert line.provenance["policy"] == "uniform-legal"
            summaries = read_summaries(directory, line)
            assert {s.receipt.split for s in summaries} == {split}
            ordinals += [from_plain(s.summary["episode"], int) for s in summaries]
            decisions += line.decisions
            for episode in replay_episodes(directory, line, summaries=summaries):
                assert replay.verify(episode) == replay.MATCHED
    assert ordinals == [20, 19]
    assert (report.episodes, report.decisions) == (2, decisions)


def test_shards_close_at_the_first_episode_boundary_after_the_threshold(
    tmp_path: Path,
) -> None:
    threshold = _DECISIONS + 1
    _worker(tmp_path, decisions=3 * _DECISIONS, shard_decisions=threshold).capture()
    directory = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    lines = read_manifest(directory)
    assert len(lines) >= 2
    for line in lines[:-1]:
        summaries = read_summaries(directory, line)
        assert line.decisions - summaries[-1].decisions < threshold <= line.decisions


def test_resume_continues_shards_and_episode_ordinals(tmp_path: Path) -> None:
    first = _worker(tmp_path, decisions=1, shard_decisions=_DECISIONS).capture()
    budget = first.decisions + 1
    second = _worker(tmp_path, decisions=budget, shard_decisions=_DECISIONS).capture()
    assert second.decisions > 0
    directory = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    names = [line.shard for line in read_manifest(directory)]
    assert names == [f"shard-{i:06d}" for i in range(len(names))]
    assert len(names) > len(first.shards)
    ordinals = [
        from_plain(s.summary["episode"], int)
        for split in (TRAIN, VALIDATION)
        for directory in [shard_directory(tmp_path, split=split, arm=1, worker=2)]
        for line in read_manifest(directory)
        for s in read_summaries(directory, line)
    ]
    assert sorted(ordinals) == list(range(first.episodes + second.episodes))


def test_a_met_budget_starts_nothing_but_marks_the_launch_complete(
    tmp_path: Path,
) -> None:
    _worker(tmp_path, decisions=1).capture()
    again = _worker(tmp_path, decisions=1, launch="x").capture()
    assert again == CaptureReport(episodes=0, decisions=0, shards=())
    assert started(tmp_path, launch="x") == completed(tmp_path, launch="x") == 1


def test_a_budget_met_exactly_starts_no_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    _publish(train, index=0, ordinals=(0, 1))
    source = _Scripted([[]])
    monkeypatch.setattr(worker_module, "make_source", source.make)
    _worker(tmp_path, decisions=2).capture()
    assert not source.started


def test_every_worker_of_a_launch_is_counted_as_it_starts_and_completes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for count, (arm, worker) in enumerate(((0, 0), (0, 1), (1, 0)), start=1):
        monkeypatch.setattr(worker_module, "make_source", _Scripted([[]]).make)
        capture = _worker(tmp_path, decisions=1, launch="x")
        capture.config.arm, capture.config.worker = arm, worker
        capture.capture()
        marks = started(tmp_path, launch="x"), completed(tmp_path, launch="x")
        assert marks == (count, count)


def test_a_copy_of_a_workers_later_shard_is_not_resumed(tmp_path: Path) -> None:
    owner = shard_directory(tmp_path / "owner", split=TRAIN, arm=1, worker=2)
    _publish(owner, index=0, ordinals=(0,))
    _publish(owner, index=1, ordinals=(1,))
    copy = tmp_path / "copy"
    target = shard_directory(copy, split=TRAIN, arm=1, worker=2)
    shutil.copytree(owner, target)
    for path in target.glob("shard-000000.*"):
        path.unlink()
    with pytest.raises(ValueError, match="not the owning copy"):
        _worker(copy, decisions=10_000).capture()


def test_a_halted_archive_stops_capture_before_it_starts(tmp_path: Path) -> None:
    halt(tmp_path, shard="train/arm3/w0/shard-000000", reason="test")
    with pytest.raises(CaptureHaltedError, match="test"):
        _worker(tmp_path, decisions=1_000, launch="x").capture()
    assert not started(tmp_path, launch="x")


def test_a_failure_publishes_every_episode_taken_and_is_raised(tmp_path: Path) -> None:
    # Worlds 2 and 1 in turn: ordinal 1 plays an odd world past the cap, and
    # ordinals 0 and 2, on world 2, end within it before capture stops.
    worker = _worker(tmp_path, decisions=100_000, max_decisions=_DECISIONS)
    source = worker.config.source
    assert isinstance(source, RandomSource.Config)
    source.env.world_seeds = (2, 1)
    with pytest.raises(CaptureError, match=f"exceeds {_DECISIONS}"):
        worker.capture()
    published = [
        (from_plain(summary.summary["episode"], int), summary.decisions)
        for split in (TRAIN, VALIDATION)
        for directory in [shard_directory(tmp_path, split=split, arm=1, worker=2)]
        for line in read_manifest(directory)
        for summary in read_summaries(directory, line)
    ]
    assert sorted(published) == [(0, _DECISIONS), (2, _DECISIONS)]


class _BuiltError(Exception):
    """Raised by the patched ``RandomSource`` with the device it was built under."""


def test_a_source_left_at_no_device_is_built_on_the_best_accelerator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # ``meta`` is never the host's own best device, so only the worker's choice
    # can put the build there.
    monkeypatch.setattr(
        "priml.baselines.craftax.world_model.capture.source.best_device",
        lambda: torch.device("meta"),
    )
    monkeypatch.setattr(RandomSource, "__init__", _report_build_device)
    with pytest.raises(_BuiltError) as built:
        _worker(tmp_path, decisions=1_000).capture()
    assert built.value.args == (torch.device("meta"),)


def _report_build_device(self: RandomSource, config: RandomSource.Config) -> None:
    """Stand in for ``RandomSource.__init__``: raise the device it is built under."""
    del self, config
    raise _BuiltError(torch.get_default_device())


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("arm", -1, "arm"),
        ("arm", 4, "arm"),
        ("worker", -1, "worker"),
        ("worker", 4, "worker"),
        ("generation", -1, "generation"),
        ("generation", 10, "generation"),
        ("decisions", 0, "decisions"),
        ("shard_decisions", 0, "shard_decisions"),
        ("compressors", 0, "compressors"),
        ("buffer_decisions", 0, "buffer_decisions"),
        ("snapshot_stride", 0, "multiple of 256"),
        ("snapshot_stride", 100, "multiple of 256"),
    ],
)
def test_invalid_settings_are_rejected(
    tmp_path: Path,
    name: str,
    value: int,
    message: str,
) -> None:
    config = _worker(tmp_path, decisions=1).config
    setattr(config, name, value)
    with pytest.raises(ValueError, match=message):
        CaptureWorker(config)


def test_the_last_seed_range_and_the_smallest_sizes_are_accepted(
    tmp_path: Path,
) -> None:
    config = _worker(tmp_path, decisions=1, shard_decisions=1).config
    config.arm = config.worker = 3
    config.generation = 9
    config.compressors = config.buffer_decisions = 1
    assert CaptureWorker(config).config is config


def test_a_restarted_worker_schedules_the_rest_of_its_budget_past_every_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train, val = (
        shard_directory(tmp_path, split=split, arm=1, worker=2)
        for split in (TRAIN, VALIDATION)
    )
    for index, ordinal in enumerate((0, 7, 5)):
        _publish(train, index=index, ordinals=(ordinal,))
    for unpublished in ("shard-000003.bin.zst", "shard-000004.bin.zst"):
        (train / unpublished).write_bytes(b"")
    _publish(val, index=0, ordinals=(19,))
    worker = _worker(tmp_path, decisions=10, launch="launch-1")
    worker.config.generation = 3
    source = _Scripted([[_captured(ordinal=20, decisions=2)], []])
    monkeypatch.setattr(worker_module, "make_source", source.make)
    report = worker.capture()
    assert source.started == [
        (
            Schedule(arm=1, worker=2, generation=3, first_episode=20, budget=6),
            tmp_path / "runs/launch-1/arm1-w2",
        ),
    ]
    assert source.closed
    assert (report.episodes, report.decisions) == (1, 2)
    assert report.shards == (Path("train/arm1/w2/shard-000005"),)


def test_a_worker_that_waits_polls_again_after_its_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(time, "sleep", waits.append)
    worker = _worker(tmp_path, decisions=10)
    worker.config.poll_seconds = 0.25
    source = _Scripted([[], [_captured(ordinal=0, decisions=1)], [], []])
    monkeypatch.setattr(worker_module, "make_source", source.make)
    assert worker.capture().episodes == 1
    assert waits == [0.25, 0.25]


def test_a_shard_records_the_game_and_the_source_it_was_played_by(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _Scripted([[_captured(ordinal=0, decisions=1)], []])
    monkeypatch.setattr(worker_module, "make_source", source.make)
    _worker(tmp_path, decisions=1).capture()
    train = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    (line,) = read_manifest(train)
    assert line.provenance == {
        "played": "script",
        "game_sha1": package_digest(Path(jit.__file__).parent),
    }


def test_finalize_resolves_every_path_beneath_the_base(tmp_path: Path) -> None:
    config = CaptureWorker.Config()
    config.base_dir = tmp_path
    policy = config.source = PolicySource.Config()
    policy.checkpoint = Path("/runs/policy.pt")
    policy.branches = BranchFeeder.Config()
    policy.branches.pools = Path("/pools")
    config.finalize()
    assert config.root == tmp_path / "datasets/craftax/world-model/archive"
    assert config.run_root == tmp_path / "runs/craftax/world-model/capture"
    assert (policy.checkpoint, policy.branches.pools) == (
        tmp_path / "runs/policy.pt",
        tmp_path / "pools",
    )
    config = CaptureWorker.Config()
    config.base_dir = tmp_path
    random = config.source = RandomSource.Config()
    random.branches = BranchFeeder.Config()
    random.branches.pools = Path("/pools")
    config.finalize()
    assert random.branches.pools == tmp_path / "pools"


def test_finalize_leaves_a_source_without_checkpoint_or_branches(
    tmp_path: Path,
) -> None:
    config = CaptureWorker.Config()
    config.base_dir = tmp_path
    config.finalize()
    source = config.source
    assert isinstance(source, PolicySource.Config)
    assert (source.checkpoint, source.branches) == (None, None)


def test_run_logs_what_capture_published_and_refuses_arguments(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    worker = _worker(tmp_path, decisions=1)
    with pytest.raises(ValueError, match="--override"):
        worker.run("decisions=2")
    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        worker.run()
    lines = [
        line
        for split in (TRAIN, VALIDATION)
        for line in read_manifest(
            shard_directory(tmp_path, split=split, arm=1, worker=2),
        )
    ]
    (record,) = caplog.records
    assert record.getMessage() == (
        f"Capture published {sum(line.episodes for line in lines)} episodes, "
        f"{sum(line.decisions for line in lines)} decisions, {len(lines)} shards."
    )
    assert lines


def test_an_episode_of_another_arm_is_refused(tmp_path: Path) -> None:
    worker = _worker(tmp_path, decisions=1_000)
    worker.config.source = _OtherArm.Config()
    with pytest.raises(ValueError, match="this worker captures arm"):
        worker.capture()


def test_a_directory_of_frame_shards_is_not_resumed(tmp_path: Path) -> None:
    train = shard_directory(tmp_path, split=TRAIN, arm=1, worker=2)
    train.mkdir(parents=True)
    write_shard(
        train,
        index=0,
        episodes=[
            Episode(
                receipt=_receipt(ordinal=0),
                actions=torch.zeros(2, dtype=torch.uint8),
                hashes=torch.zeros(2, dtype=torch.int64),
                cells=torch.zeros(2, 99, 8, dtype=torch.uint8),
                aux=torch.zeros(2, 51, dtype=torch.int16),
                reward=torch.zeros(2, dtype=torch.int16),
                done=torch.tensor([False, True]),
                summary={"episode": 0},
            ),
        ],
        provenance={},
    )
    with pytest.raises(ValueError, match="holds frame shards"):
        _worker(tmp_path, decisions=1_000).capture()


class _OtherArm:
    """A source whose one episode belongs to arm 0, whatever arm captures it."""

    class Config(Fig["_OtherArm"]):
        """No settings."""

    def __init__(self, config: Config) -> None:
        del config

    def provenance(self) -> dict[str, str]:
        return {}

    def start(self, *, schedule: Schedule, run_dir: Path) -> None:
        del schedule, run_dir

    def poll(self) -> list[Captured]:
        return [
            Captured(
                receipt=dataclasses.replace(_receipt(ordinal=0), arm=0),
                actions=torch.zeros(1, dtype=torch.uint8),
                hashes=torch.zeros(2, dtype=torch.int64),
                floors=FloorTrace(changes=((0, 0),), died=False),
                summary={"episode": 0},
            ),
        ]

    def finished(self) -> bool:
        return False

    def close(self) -> None:
        pass


class _Scripted:
    """A source that hands over ``polls`` in turn and has finished at the last."""

    def __init__(self, polls: list[list[Captured]]) -> None:
        self.polls = polls
        self.started: list[tuple[Schedule, Path]] = []
        self.closed = False

    def make(self, config: object) -> _Scripted:
        """Stand in for ``make_source``: this source, whatever ``config`` names."""
        del config
        return self

    def provenance(self) -> dict[str, str]:
        return {"played": "script"}

    def start(self, *, schedule: Schedule, run_dir: Path) -> None:
        self.started.append((schedule, run_dir))

    def poll(self) -> list[Captured]:
        return self.polls.pop(0)

    def finished(self) -> bool:
        return len(self.polls) == 1

    def close(self) -> None:
        self.closed = True


def _captured(*, ordinal: int, decisions: int) -> Captured:
    """Return arm 1's episode ``ordinal``, its world seed's parity giving ``decisions``."""
    episode = replay.record(
        world_seed=2 * ordinal + decisions - 1,
        sampling_seed=ordinal,
        max_decisions=decisions,
    )
    assert len(episode.actions) == decisions
    return Captured(
        receipt=dataclasses.replace(episode.receipt, arm=1),
        actions=episode.actions,
        hashes=episode.hashes,
        floors=floor_trace(aux=episode.aux, reward=episode.reward, done=episode.done),
        summary={"episode": ordinal},
    )


def _receipt(*, ordinal: int) -> Receipt:
    """Return arm 1's training receipt of episode ``ordinal``."""
    return Receipt(
        world_seed=1,
        sampling_seed=ordinal,
        initial_state_hash=0,
        arm=1,
        split=TRAIN,
    )


def _worker(
    root: Path,
    *,
    decisions: int,
    shard_decisions: int = 10_000_000,
    launch: str = "",
    max_decisions: int = 100_000,
) -> CaptureWorker:
    """Return arm 1's worker 2 capturing random play on two rows into ``root``."""
    config = CaptureWorker.Config()
    config.root = root
    config.run_root = root / "runs"
    config.arm = 1
    config.worker = 2
    config.decisions = decisions
    config.shard_decisions = shard_decisions
    config.snapshot_stride = 256
    config.launch = launch
    config.compressors = 2
    # Random play steps its environments inside every poll, so the wait between
    # polls that end no episode only idles.
    config.poll_seconds = 0.0
    source = config.source = RandomSource.Config(steps_per_poll=_DECISIONS)
    source.env.num_envs = 2
    source.env.max_decisions = max_decisions
    return CaptureWorker(config)


def _publish(directory: Path, *, index: int, ordinals: tuple[int, ...]) -> None:
    """Publish a replay shard of one-decision episodes, as a worker that ran before."""
    directory.mkdir(parents=True, exist_ok=True)
    write_replay_shard(
        directory,
        index=index,
        episodes=[
            ReplayEpisode(
                receipt=_receipt(ordinal=ordinal),
                actions=torch.zeros(1, dtype=torch.uint8),
                hashes=torch.zeros(2, dtype=torch.int64),
                snapshots=b"",
                floors=FloorTrace(changes=((0, 0),), died=False),
                summary={"episode": ordinal},
            )
            for ordinal in ordinals
        ],
        stride=256,
        provenance={},
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
