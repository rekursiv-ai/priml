"""Tests for the episode sources: a trained policy's checkpoint, and random play.

Every source plays the game's kernels as Python (``eager``) on tiny worlds of
grass whose clock runs out a few decisions after the reset.
"""

from __future__ import annotations

from functools import partial
from pickle import UnpicklingError
from typing import TYPE_CHECKING, Final, cast

import hashlib

import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.env import WorldPool
from priml.baselines.craftax.experiments import exp016
from priml.baselines.craftax.game.state import DEFAULT_MAX_TIMESTEPS
from priml.baselines.craftax.game.step import Rules
from priml.baselines.craftax.rollout import TorchPhiloxSampler
from priml.baselines.craftax.testing import tiny_board_policy, tiny_policy
from priml.baselines.craftax.train_step import CraftaxTrainStep
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.capture.branches import BranchFeeder
from priml.baselines.craftax.world_model.capture.env import CaptureEnv, Schedule
from priml.baselines.craftax.world_model.capture.source import (
    TRAINING_ONLY,
    CaptureError,
    PolicySource,
    RandomSource,
    make_source,
    teacher_rules,
)


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from priml.baselines.craftax.world_model.capture.env import Captured


_DECISIONS: Final = 3
"""Decisions an episode plays before its clock runs out."""


@pytest.fixture(autouse=True)
def cpu_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture as a host without CUDA does: unpinned buffers, no CUDA context to start.

    On a GPU host the first pinned buffer of a process starts the CUDA context,
    120 ms on the x86 host, which these tests of play and recording never use.
    """
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture
def short() -> Generator[None]:
    with eager(world=partial(tiny_world, timestep=DEFAULT_MAX_TIMESTEPS - _DECISIONS)):
        yield


def test_a_policy_source_plays_its_checkpoints_policy(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = _policy_source(tmp_path, board=False)
    source = config.make()
    try:
        source.start(
            schedule=Schedule(arm=2, worker=1, budget=_DECISIONS),
            run_dir=tmp_path,
        )
        episodes = _poll(source)
    finally:
        source.close()
    assert source.provenance()["rollout_seed"] == str(73 + 1_000_000 * 9)
    assert config.checkpoint is not None
    assert (
        source.provenance()["checkpoint_sha256"]
        == hashlib.sha256(config.checkpoint.read_bytes()).hexdigest()
    )
    assert sum(len(e.actions) for e in episodes) >= _DECISIONS
    for episode in episodes:
        assert episode.receipt.arm == 2
        assert replay.verify(episode) == replay.MATCHED


def test_a_policy_source_writes_its_policys_observation_layout(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    source = _policy_source(tmp_path, board=True).make()
    try:
        source.start(schedule=Schedule(budget=1), run_dir=tmp_path)
        assert source.env is not None
        assert source.env.observations.shape[-1] == 844
        episodes = _poll(source)
    finally:
        source.close()
    assert len(episodes) == source.env.num_envs


def test_capture_plays_the_teachers_rules_without_its_training_options(
    short: None,
) -> None:
    del short
    # The teacher's own environment, shrunk to two worlds of a two-world pool.
    teacher = exp016().step.env
    teacher.num_envs = 2
    teacher.num_buffers = 1
    teacher.threads_per_buffer = 1
    teacher.spin_seconds = 0.0
    assert isinstance(teacher.restart, WorldPool.Config)
    teacher.restart.num_worlds = 2
    assert teacher.practice is not None
    teacher.practice.num_donors = 1
    played = teacher.make()
    trained = played._batch.rules
    played.close()
    env = CaptureEnv(
        teacher_rules(CaptureEnv.Config(num_envs=2), policy=exp016().step),
        schedule=Schedule(budget=1),
    )
    defaults = Rules()
    assert env.rules == trained._replace(
        **{name: getattr(defaults, name) for name in TRAINING_ONLY},
    )
    changed = {
        name
        for name in Rules._fields
        if getattr(trained, name) != getattr(env.rules, name)
    }
    assert changed == {
        "stall_limit",
        "uncapped_permille",
        "practice",
        "boss_fight_reward",
    }
    assert env.rules.end_on_boss_defeat


def test_policy_provenance_identifies_the_loaded_checkpoint(tmp_path: Path) -> None:
    config = _policy_source(tmp_path, board=False)
    source = config.make()
    try:
        assert source.provenance()["checkpoint"] == str(config.checkpoint)
    finally:
        source.close()


def test_a_policy_source_runs_on_its_configured_device(tmp_path: Path) -> None:
    config = _policy_source(tmp_path, board=False)
    config.device = "meta"
    with pytest.warns(UserWarning, match="non-meta parameter"):
        source = config.make()
    assert source.device == torch.device("meta")
    assert {p.device.type for p in source.policy.parameters()} == {"meta"}


def test_a_checkpoint_of_more_than_tensors_and_plain_containers_is_refused(
    tmp_path: Path,
) -> None:
    config = _policy_source(tmp_path, board=False)
    assert config.checkpoint is not None
    state = cast("dict[str, object]", torch.load(config.checkpoint))
    torch.save({**state, "written_to": tmp_path}, config.checkpoint)
    with pytest.raises(UnpicklingError, match="Weights only"):
        config.make()


def test_capture_plays_one_slot_without_a_bootstrap_whatever_training_used(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = _policy_source(tmp_path, board=False)
    config.policy.rollout.num_slots = 2
    config.policy.rollout.bootstrap = True
    source = config.make()
    try:
        source.start(schedule=Schedule(budget=1), run_dir=tmp_path)
        assert source.rollout is not None
        assert len(source.rollout.slots) == 1
        assert not source.rollout.bootstrap
        assert len(source.rollout.slots[0].actions) == _DECISIONS
    finally:
        source.close()


def test_a_policy_source_needs_its_checkpoint(tmp_path: Path) -> None:
    config = _policy_source(tmp_path, board=False)
    config.checkpoint = None
    with pytest.raises(ValueError, match="needs the arm's checkpoint"):
        config.make()


def test_random_play_draws_every_environment_from_its_own_stream(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = RandomSource.Config(steps_per_poll=_DECISIONS)
    config.env.num_envs = 2
    first, second = config.make(), config.make()
    for source in (first, second):
        source.start(schedule=Schedule(arm=1, budget=10**9), run_dir=tmp_path)
    assert first.streams == [1_000_000 * 4 + i for i in range(2)]
    played = [e.actions.tolist() for e in first.poll()]
    assert played == [e.actions.tolist() for e in second.poll()]
    assert len(played) == 2
    assert played[0] != played[1]


def test_random_play_names_its_policy_and_the_seed_start_derived(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = RandomSource.Config(action_seed=5)
    config.env.num_envs = 2
    source = config.make()
    assert source.provenance() == {"policy": "uniform-legal", "rollout_seed": "0"}
    source.start(schedule=Schedule(arm=1, worker=2, budget=1), run_dir=tmp_path)
    assert source.provenance() == {
        "policy": "uniform-legal",
        "rollout_seed": str(5 + 1_000_000 * (4 + 2)),
    }


def test_random_play_takes_one_step_per_poll_but_not_none() -> None:
    RandomSource.Config(steps_per_poll=1).make()
    with pytest.raises(ValueError, match="positive steps_per_poll"):
        RandomSource.Config(steps_per_poll=0).make()


def test_random_play_raises_a_failure_once_its_episodes_are_taken(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = RandomSource.Config(steps_per_poll=_DECISIONS)
    config.env.num_envs = 2
    config.env.max_decisions = _DECISIONS - 1
    source = config.make()
    source.start(schedule=Schedule(budget=10**9), run_dir=tmp_path)
    with pytest.raises(CaptureError, match=f"exceeds {_DECISIONS - 1}"):
        source.poll()


def test_a_source_polled_before_its_start_is_refused(tmp_path: Path) -> None:
    sources = [
        _policy_source(tmp_path, board=False).make(),
        RandomSource.Config().make(),
    ]
    for source in sources:
        assert not source.finished()
        with pytest.raises(ValueError, match=r"^Start first\.$"):
            source.poll()
        source.close()


def test_random_play_takes_action_0_where_no_action_is_legal(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    config = RandomSource.Config(steps_per_poll=1)
    config.env.num_envs = 2
    source = config.make()
    source.start(schedule=Schedule(budget=10**9), run_dir=tmp_path)
    try:
        env = source.env
        assert env is not None
        env.action_mask.zero_()
        env.actions.fill_(7)
        source.poll()
        assert env.actions[:, 0].tolist() == [0, 0]
    finally:
        source.close()


def test_an_empty_branch_pool_records_nothing_and_closes_its_feeder(
    tmp_path: Path,
    short: None,
) -> None:
    del short
    (tmp_path / "arm1-w2.jsonl").write_text("")
    policy = _policy_source(tmp_path, board=False)
    random = RandomSource.Config(steps_per_poll=1)
    random.env.num_envs = 2
    for config in (policy, random):
        config.branches = BranchFeeder.Config(pools=tmp_path)
    sources = [policy.make(), random.make()]
    for source in sources:
        source.start(schedule=Schedule(arm=1, worker=2, budget=10**9), run_dir=tmp_path)
        assert source.feeder is not None
        assert source.finished()
        assert source.poll() == []
        source.close()
        # A closed feeder's pool takes no more work.
        with pytest.raises(RuntimeError, match="shutdown"):
            source.feeder._replay.submit(int)


def test_make_source_builds_under_the_best_devices_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "priml.baselines.craftax.world_model.capture.source.best_device",
        lambda: torch.device("meta"),
    )
    init = RandomSource.__init__
    seen: list[torch.device] = []

    def noting(built: RandomSource, config: RandomSource.Config) -> None:
        seen.append(torch.empty(0).device)
        init(built, config)

    monkeypatch.setattr(RandomSource, "__init__", noting)
    built = make_source(RandomSource.Config(steps_per_poll=2))
    assert isinstance(built, RandomSource)
    assert built.config.steps_per_poll == 2
    assert seen == [torch.device("meta")]
    assert torch.empty(0).device == torch.device("cpu")


def _policy_source(directory: Path, *, board: bool) -> PolicySource.Config:
    """Return a policy source of a tiny float32 policy on the CPU, its checkpoint written."""
    step = CraftaxTrainStep.Config()
    step.model = (tiny_board_policy if board else tiny_policy)(dtype=torch.float32)
    step.env.rules.previous_action = board
    step.sampler = TorchPhiloxSampler.Config()
    step.rollout.horizon = _DECISIONS
    torch.manual_seed(0)
    path = directory / "policy.pt"
    torch.save({"step": {"model": step.model.make().state_dict()}}, path)
    config = PolicySource.Config()
    config.policy = step
    config.checkpoint = path
    config.env.num_envs = 1
    config.device = "cpu"
    return config


def _poll(source: PolicySource) -> list[Captured]:
    """Poll ``source`` until it has finished; return every episode it handed over."""
    episodes: list[Captured] = []
    for _ in range(10):
        finished = source.finished()
        episodes += source.poll()
        if finished:
            break
    return episodes


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
