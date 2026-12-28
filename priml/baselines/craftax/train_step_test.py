"""Unit tests for the learner minibatch and the pipeline at tiny sizes on the CPU.

Goldens freeze whole epochs of the tiny pipeline, the same bits on every CPU:
exp000's recipe in its torch forms from portable seed-73 masters (four epochs
that walk its whole cosine, which a resume after epoch 2 and a checkpoint
loaded two epochs later must reproduce), and experiments.exp009's from the
port's own init. On the GPU, host-keyed goldens freeze exp000's kernels at the
same tiny size: four epochs, the last three as captured learner graphs
(captured again after a load drops them), and three steps of its fused Muon.
The fp32 cosine's rate at every one of exp000's epochs is frozen on each
platform's libm.
"""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import fields, replace
from functools import cache, partial
from typing import TYPE_CHECKING, cast, override
from unittest.mock import Mock

import copy
import io
import math
import pickle
import time
import traceback

from configgle import Fig, Makes, PartialConfig
from torch import Tensor, nn
from treekle import from_plain

import numpy as np
import pytest
import torch

from priml.baselines.craftax.accelerator import HostAccelerator, accelerator
from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.env import BossFightReward, StallCap, WorldPool
from priml.baselines.craftax.experiments import exp000
from priml.baselines.craftax.game.state import ATN_DIM, OBS_SIZE
from priml.baselines.craftax.learners.imitation import BranchImitation
from priml.baselines.craftax.learners.practice import FrontierPractice
from priml.baselines.craftax.learners.update import ShuffledTransitions
from priml.baselines.craftax.model import DenseObservation, MinGRUPolicy, Policy
from priml.baselines.craftax.policies.pqn import GreedySampler
from priml.baselines.craftax.rollout import CAPTURE_LOCK, Rollout, TorchPhiloxSampler
from priml.baselines.craftax.sample_kernel import PhiloxSampler
from priml.baselines.craftax.testing import (
    FakeEnv,
    SmokeWeights,
    StoppingAccelerator,
    WaitedError,
    assert_golden,
    digest,
    fp32,
    host_agnostic_pipeline,
    optimizer_state,
    packed_observations,
    portable_checkpoint,
    portable_rollout,
    require_cuda,
    smoke_feature,
    tiny_board_policy,
    tiny_env,
    tiny_exp000_step,
    tiny_exp009_step,
    tiny_policy,
    tiny_train_step,
)
from priml.baselines.craftax.train_step import (
    AgentWindows,
    CraftaxTrainStep,
    LearnerRollout,
    ProgressSchedule,
    _check_recipe,
    _stored_contexts,
    cosine_annealing_fp32,
    learn_joint_minibatch,
    learn_minibatch,
    load_masters,
    minibatch_count,
    minibatch_offsets,
    replica_streams,
    score_minibatch,
)
from priml.baselines.craftax.world_model.context import ContextReplay, JointWorldModel
from priml.baselines.craftax.world_model.feature import (
    FeatureEngine,
    Sliding,
    TrainedWeights,
    WorldModelFeature,
)
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.testing import (
    context_reference,
    random_contexts,
    small_schema,
    tiny_model,
)
from priml.loss.policy_gradient import TorchPPO
from priml.loss.policy_gradient_kernel import TritonPPO
from priml.model.linear import Linear
from priml.model.min_gru_kernel import TritonScan
from priml.optimizers.fused_muon import FusedMuon
from priml.runtime import MultiProcess
from priml.train.parallelism import ManualDataParallel, NoParallel, SumGradients


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from pathlib import Path

    from torch.distributed.device_mesh import DeviceMesh

    from priml.baselines.craftax.accelerator import DeviceContext, Replay
    from priml.baselines.craftax.rollout import RolloutStorage
    from priml.distributed.testing import WarmPoolGetter
    from priml.train.custom_types import TrainStepOutput


@pytest.fixture(autouse=True)
def kernels(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Run the game's kernels as Python on tiny worlds."""
    with eager(world=tiny_world, monkeypatch=monkeypatch):
        yield


def test_exp000_learns_18_minibatches_wrapping_past_16() -> None:
    count = minibatch_count(
        agents=2048,
        horizon=256,
        minibatch_size=32_768,
        replay_ratio=1.17263889,
    )
    assert count == 18
    offsets = minibatch_offsets(agents=2048, rows=128, count=count)
    assert offsets[:3] == [0, 128, 256]
    assert offsets[15] == 1920
    assert offsets[16:] == [0, 128]


def _rollout(
    config: MinGRUPolicy.Config,
    *,
    agents: int,
    horizon: int,
    seed: int = 0,
) -> tuple[Tensor, ...]:
    generator = torch.Generator().manual_seed(seed)
    observations = packed_observations(config, batch=horizon, time=agents, seed=seed)
    actions = torch.randint(0, 43, (horizon, agents), generator=generator).float()
    logprobs = (-torch.rand(horizon, agents, generator=generator) * 3).bfloat16()
    rewards = (torch.randn(horizon, agents, generator=generator) * 2).bfloat16()
    terminals = (torch.rand(horizon, agents, generator=generator) < 0.1).bfloat16()
    values = torch.randn(horizon, agents, generator=generator).bfloat16()
    action_mask = torch.ones(horizon, agents, 43).bfloat16()
    initial_states = torch.randn(
        config.num_layers,
        agents,
        config.channels_hidden,
        generator=generator,
    ).bfloat16()
    branch_starts = (torch.rand(agents, generator=generator) < 0.5).to(torch.uint8)
    return (
        observations,
        actions,
        logprobs,
        rewards,
        terminals,
        values,
        action_mask,
        initial_states,
        branch_starts,
    )


def test_the_learner_rollout_is_agent_major_with_clamped_rewards() -> None:
    config = tiny_policy()
    buffers = _rollout(config, agents=4, horizon=5)
    features = torch.randn(5, 4, 3, generator=torch.Generator().manual_seed(1))
    rollout = LearnerRollout.from_time_major(
        *buffers,
        reward_scale=1.0,
        reward_clip=1.0,
        features=features.bfloat16(),
    )
    assert rollout.observations.shape == (4, 5, 843)
    assert rollout.features is not None
    assert torch.equal(rollout.features[1, 2], features[2, 1].bfloat16())
    assert rollout.actions.shape == (4, 5)
    assert rollout.action_mask.shape == (4, 5, 43)
    assert rollout.initial_states.shape == (2, 4, 8)
    assert rollout.branch_starts.shape == (4,)
    assert torch.equal(rollout.observations[1, 2], buffers[0][2, 1])
    assert rollout.rewards.abs().max() <= 1
    assert torch.equal(
        rollout.rewards,
        buffers[3].transpose(0, 1).float().clamp(-1, 1).bfloat16(),
    )
    assert not torch.equal(rollout.rewards, buffers[3].transpose(0, 1))
    for entry in fields(rollout):
        value = cast("torch.Tensor | None", getattr(rollout, entry.name))
        assert value is None or value.is_contiguous(), entry.name
    for rows, taken in ((2, slice(1, 3)), (3, slice(1, 4))):
        minibatch = rollout.minibatch(1, rows)
        assert torch.equal(minibatch.values, rollout.values[taken])
        assert torch.equal(minibatch.initial_states, rollout.initial_states[:, taken])
        assert torch.equal(minibatch.branch_starts, buffers[8][taken])
        assert minibatch.observations.is_contiguous()
        assert minibatch.features is not None
        assert torch.equal(minibatch.features, rollout.features[taken])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_reward_scale_of_an_eighth_is_exact_before_the_clamp(
    dtype: torch.dtype,
) -> None:
    """experiments.exp003's unclamped 0.125 is an exact power of two in either storage.

    With a clamp at 0.25 the scale comes first: 3 becomes 0.375, clamped to
    0.25, where clamping first would give 1/32.
    """
    buffers = list(_rollout(tiny_policy(), agents=4, horizon=5))
    rewards = buffers[3] = (buffers[3].float() * 4).to(dtype)
    scaled = LearnerRollout.from_time_major(
        *buffers,
        reward_scale=0.125,
        reward_clip=math.inf,
    )
    assert torch.equal(scaled.rewards, (rewards.transpose(0, 1).double() / 8).to(dtype))
    assert scaled.rewards.abs().max() > 1
    buffers[3] = torch.full_like(rewards, 3.0)
    clamped = LearnerRollout.from_time_major(
        *buffers,
        reward_scale=0.125,
        reward_clip=0.25,
    )
    assert torch.equal(clamped.rewards, torch.full((4, 5), 0.25, dtype=dtype))


def _take_gradients(policy: nn.Module) -> list[Tensor]:
    """Take every weight's gradient, leaving ``grad`` None for the next backward."""
    gradients: list[Tensor] = []
    for parameter in policy.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad)
        parameter.grad = None
    return gradients


def test_learn_minibatch_leaves_a_gradient_on_every_weight() -> None:
    config = tiny_policy()
    policy = config.make()
    rollout = LearnerRollout.from_time_major(
        *_rollout(config, agents=4, horizon=5),
        reward_scale=1.0,
        reward_clip=1.0,
    )
    losses, auxiliary_loss = learn_minibatch(
        policy,
        _objective(),
        rollout.minibatch(2, 2),
    )
    assert losses.shape == (len(TorchPPO.Config.LOSS_NAMES),)
    assert not losses.requires_grad
    assert float(auxiliary_loss) == 0.0
    gradients = _take_gradients(policy)
    for gradient, parameter in zip(gradients, policy.parameters(), strict=True):
        assert gradient.shape == parameter.shape
        assert gradient.dtype == parameter.dtype
        assert not torch.equal(gradient, torch.zeros_like(gradient))
    learn_minibatch(policy, _objective(), rollout.minibatch(0, 2))
    assert not torch.equal(_take_gradients(policy)[1], gradients[1])


def _objective() -> TorchPPO:
    """Return exp000's learning rule and coefficients, in torch for the CPU."""
    windows = exp000().step.learner
    assert isinstance(windows, AgentWindows.Config)
    assert isinstance(windows.objective, TorchPPO.Config)
    return TorchPPO(windows.objective)


def test_scoring_is_learning_without_the_backward() -> None:
    config = tiny_policy()
    policy = config.make()
    rollout = LearnerRollout.from_time_major(
        *_rollout(config, agents=4, horizon=5),
        reward_scale=1.0,
        reward_clip=1.0,
    )
    with torch.no_grad():
        total, scored, _ = score_minibatch(
            policy,
            _objective(),
            rollout.minibatch(0, 2),
        )
    assert all(parameter.grad is None for parameter in policy.parameters())
    learned, _ = learn_minibatch(policy, _objective(), rollout.minibatch(0, 2))
    assert torch.equal(scored, learned)
    assert torch.equal(total, scored[TorchPPO.Config.LOSS_NAMES.index("total_loss")])


def test_scoring_hands_the_policy_the_actions_its_auxiliary_loss_scores() -> None:
    config = tiny_board_policy()
    rollout = LearnerRollout.from_time_major(
        *_rollout(config, agents=4, horizon=5),
        reward_scale=1.0,
        reward_clip=1.0,
    )
    with torch.no_grad():
        _, _, auxiliary_loss = score_minibatch(
            config.make(),
            _objective(),
            rollout.minibatch(0, 2),
        )
    assert float(auxiliary_loss) > 0


def test_the_total_adds_the_policys_auxiliary_loss() -> None:
    policy = _LinearPolicy(_LinearPolicy.Config())
    rollout = LearnerRollout.from_time_major(
        *_rollout(tiny_policy(), agents=4, horizon=5),
        reward_scale=1.0,
        reward_clip=1.0,
    )
    total, losses, auxiliary_loss = score_minibatch(
        policy,
        _objective(),
        rollout.minibatch(0, 2),
    )
    rule = losses[TorchPPO.Config.LOSS_NAMES.index("total_loss")]
    assert torch.equal(auxiliary_loss, policy.head.weight.float().mean())
    assert torch.equal(total, rule + auxiliary_loss)


def test_an_extra_loss_joins_the_minibatchs_one_backward() -> None:
    """The extra loss is added to the total before its one backward, not after.

    The extra is built before the forward, as the windows build it: autograd
    adds a weight's gradients in the reverse of the order their nodes were
    built, so the order is part of the bits.
    """
    policy = _LinearPolicy(_LinearPolicy.Config())
    rollout = LearnerRollout.from_time_major(
        *_rollout(tiny_policy(), agents=4, horizon=5),
        reward_scale=1.0,
        reward_clip=1.0,
    )
    minibatch = rollout.minibatch(0, 2)
    extra_loss = policy.head.weight.sum() * 3
    total, losses, _ = score_minibatch(policy, _objective(), minibatch)
    (total + extra_loss).backward()
    (expected,) = _take_gradients(policy)
    joined, auxiliary_loss = learn_minibatch(
        policy,
        _objective(),
        minibatch,
        extra_loss=policy.head.weight.sum() * 3,
    )
    assert torch.equal(joined, losses)
    assert torch.equal(auxiliary_loss, policy.head.weight.float().mean())
    (gradient,) = _take_gradients(policy)
    assert torch.equal(gradient, expected)
    learn_minibatch(policy, _objective(), minibatch)
    assert not torch.equal(_take_gradients(policy)[0], expected)


def _train_step(config: CraftaxTrainStep.Config | None = None) -> CraftaxTrainStep:
    if config is None:
        config = _quick(tiny_train_step())
    torch.manual_seed(0)
    return config.make()


# An epoch of the tiny pipeline at a horizon of 4 in two windows took 25 ms on x86;
# here a one-step rollout is one window. The windows' tiling is checked by its own
# tests. Two environments in one buffer, from a pool of two worlds: each environment
# step runs the game as Python, and a second buffer's thread cost a quarter of a step's
# life. One layer of 3, distinct from the 2 agents.
def _quick(
    config: CraftaxTrainStep.Config,
    *,
    horizon: int = 1,
    envs: int = 2,
) -> CraftaxTrainStep.Config:
    """Learn each short rollout of ``envs`` environments as one window of every agent."""
    config.env.num_envs = envs
    config.env.num_buffers = 1
    model = config.model
    if isinstance(model, MinGRUPolicy.Config):
        model.channels_hidden = 3
        model.num_layers = 1
    pool = config.env.restart
    if isinstance(pool, WorldPool.Config):
        pool.num_worlds = 2
    config.rollout.horizon = horizon
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.minibatch_size = horizon * config.env.num_envs
    return config


def test_the_pipeline_boots_then_prefetches_one_rollout_ahead_of_the_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = tiny_train_step()
    config.env.num_envs = 2
    config.env.restart = WorldPool.Config(num_worlds=2)
    policy = tiny_policy(dtype=torch.float32)
    policy.channels_hidden = 3
    policy.num_layers = 1
    config.model = policy
    step = _train_step(_quick(config))
    try:
        initial = [p.detach().clone() for p in step.model.parameters()]
        assert isinstance(step.learner, AgentWindows)
        assert step.learner.offsets == [0]
        first = step.train_step()
        assert (step.global_step, step.ready, step.write) == (1, 1, 0)
        for actor, weight in zip(step.actor.parameters(), initial, strict=True):
            assert torch.equal(actor, weight)
        assert not all(
            torch.equal(parameter, weight)
            for parameter, weight in zip(step.model.parameters(), initial, strict=True)
        )
        assert first["model"].shape == (len(TorchPPO.Config.LOSS_NAMES),)
        assert torch.equal(
            first["loss"],
            first["model"][TorchPPO.Config.LOSS_NAMES.index("total_loss")],
        )
        assert "metrics" in first
        assert "learning_rate" in first["metrics"]
        assert first["metrics"]["agent_steps"] == step.config.rollout.horizon * 2
        step.train_step()
        assert (step.global_step, step.ready, step.write) == (2, 0, 1)
        last = step.train_step()
        assert (step.global_step, step.ready, step.write) == (3, 0, 1)
        assert "metrics" in last
        assert last["metrics"]["rollout_seconds"] == 0.0
        assert last["metrics"]["agent_steps"] == 3 * step.config.rollout.horizon * 2
        with pytest.raises(RuntimeError, match="spent"):
            step.train_step()
        assert float(last["metrics"]["learning_rate"]) < float(
            first["metrics"]["learning_rate"],
        )
        assert step.train_loss()["model"].shape == (len(TorchPPO.Config.LOSS_NAMES),)
        evaluator = step.make_evaluator()
        assert evaluator.env.num_envs == step.env.num_envs
        evaluator.close()
    finally:
        step.close()


def test_the_envs_are_readied_before_every_rollout_and_report_practice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three epochs run three rollouts: the boot and two prefetches.

    Each is readied with no rollout in flight, and each epoch reports the
    environments' practice metrics and the learner's own.
    """
    step = _train_step()
    try:
        in_flight: list[bool] = []
        monkeypatch.setattr(
            step.env,
            "prepare_rollout",
            lambda: in_flight.append(step._pending is not None),
        )
        monkeypatch.setattr(
            step.env,
            "practice_metrics",
            lambda: {"practice/fraction": 0.25},
        )
        results = [step.train_step() for _ in range(3)]
    finally:
        step.close()
    assert in_flight == [False, False, False]
    transitions = step.env.num_envs * step.config.rollout.horizon
    for result in results:
        metrics = result.get("metrics", {})
        assert metrics["practice/fraction"] == 0.25
        assert float(metrics["auxiliary_loss"]) == 0.0
        assert metrics["transitions_per_second"] == pytest.approx(
            transitions / float(metrics["epoch_seconds"]),
        )


def test_a_synchronous_epoch_times_its_rebuild_rollout_and_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _short_joint_step(num_slots=1, epochs=3)
    clock = [100.0]
    learner = Mock(side_effect=partial(_advance, clock, 16.0, _zero_terms()))
    rebuild = partial(_advance, clock, 4.0, None)
    collect = partial(_advance, clock, 8.0, None)
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(step, "learner", learner)
    monkeypatch.setattr(step.rollout, "rebuild_features", rebuild)
    monkeypatch.setattr(step.rollout, "collect", collect)
    try:
        epochs = [step.train_step(), step.train_step()]
        step.load_state_dict(step.state_dict())
        epochs.append(step.train_step())
    finally:
        step.close()
    parts = ("rebuild_seconds", "rollout_seconds", "learner_seconds", "epoch_seconds")
    assert [[epoch.get("metrics", {})[part] for part in parts] for epoch in epochs] == [
        [0.0, 8.0, 16.0, 24.0],
        [4.0, 8.0, 16.0, 28.0],
        [0.0, 8.0, 16.0, 24.0],
    ]
    last = epochs[-1].get("metrics", {})
    assert last["agent_steps"] == 3 * 2 * 4
    assert last["transitions_per_second"] == 2 * 4 / 24


def test_the_last_prefetching_epoch_reports_no_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _short_joint_step(num_slots=2, epochs=3)
    clock = [100.0]
    learner = Mock(side_effect=partial(_advance, clock, 16.0, _zero_terms()))
    rebuild = partial(_advance, clock, 4.0, None)
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(step, "learner", learner)
    monkeypatch.setattr(step.rollout, "rebuild_features", rebuild)
    monkeypatch.setattr(step.rollout, "collect", Mock())
    try:
        epochs = [step.train_step() for _ in range(3)]
    finally:
        step.close()
    rebuilds = [epoch.get("metrics", {})["rebuild_seconds"] for epoch in epochs]
    assert rebuilds == [0.0, 4.0, 0.0]


def test_the_optimizers_rates_live_on_the_steps_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _quick(tiny_train_step())
    config.parallelism = NoParallel.Config(device="meta")
    step = _train_step(config)
    monkeypatch.setattr(step, "learner", Mock(return_value=_zero_terms()))
    monkeypatch.setattr(step.rollout, "collect", Mock())
    try:
        step.train_step()
    finally:
        step.close()
    rates = [cast(Tensor, group["lr"]) for group in step.optimizer.param_groups]
    assert {rate.device.type for rate in rates} == {"meta"}


def _advance[T](clock: list[float], seconds: float, result: T, *args: object) -> T:
    """Return ``result`` after the time the call it stands for takes."""
    del args
    clock[0] += seconds
    return result


def test_a_joint_learner_reads_its_slots_contexts_agent_major(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = _short_joint_step(num_slots=1, epochs=1)
    learner = Mock(return_value=_zero_terms())
    monkeypatch.setattr(step, "learner", learner)
    try:
        step.train_step()
    finally:
        step.close()
    slot = step.rollout.slots[0]
    contexts = cast(LearnerRollout, learner.call_args.args[1]).contexts
    assert contexts is not None
    for read, stored in (
        (contexts.cells, slot.frame_cells),
        (contexts.aux, slot.frame_aux),
        (contexts.previous_actions, slot.previous_actions),
        (contexts.lengths, slot.context_decisions),
        (contexts.anchored, slot.context_anchored),
    ):
        assert stored is not None
        assert torch.equal(read, stored.transpose(0, 1))


def _short_joint_step(*, num_slots: int, epochs: int) -> CraftaxTrainStep:
    config = _joint_config()
    config.rollout.num_slots = num_slots
    config.train_budget_steps = epochs
    return _train_step(config)


def _zero_terms() -> tuple[Tensor, dict[str, Tensor]]:
    """Return what a learner reports of an epoch: its loss terms, and no metrics."""
    return torch.zeros(len(TorchPPO.Config.LOSS_NAMES)), {}


def test_the_episode_metrics_count_only_episodes_finished_since_the_last() -> None:
    """Each report differences the env's running log sums against the last read."""
    step = _train_step()
    try:
        logs = step.env.stats["log"]
        logs["n"][:2] = 2.0
        logs["perf"][:2] = (0.5, 1.5)
        first = step._episode_metrics()
        again = step._episode_metrics()
        logs["n"][0] += 1.0
        logs["perf"][0] += 0.25
        third = step._episode_metrics()
    finally:
        step.close()
    assert (first["env/n"], first["env/perf"]) == (4.0, 0.5)
    assert again == {}
    assert (third["env/n"], third["env/perf"]) == (1.0, 0.25)


def test_a_resumed_step_reports_only_the_episodes_after_the_resume() -> None:
    """The checkpoint carries the logs' running sums; they are the new baseline."""
    source, target = _train_step(), _train_step()
    try:
        source.env.stats["log"]["n"][:2] = 2.0
        source.env.stats["log"]["perf"][:2] = (0.5, 1.5)
        saved = io.BytesIO()
        torch.save(source.state_dict(), saved)
        target.load_state_dict(_read(saved))
        resumed = target._episode_metrics()
        target.env.stats["log"]["n"][0] += 1.0
        target.env.stats["log"]["perf"][0] += 0.25
        after = target._episode_metrics()
    finally:
        source.close()
        target.close()
    assert resumed == {}
    assert (after["env/n"], after["env/perf"]) == (1.0, 0.25)


def test_the_optimizer_holds_the_weights_in_parameters_order() -> None:
    step = _train_step()
    try:
        held = [
            id(parameter)
            for group in step.optimizer.param_groups
            for parameter in cast("list[Tensor]", group["params"])
        ]
        assert held == [id(parameter) for parameter in step.model.parameters()]
    finally:
        step.close()


def _masters_and_momentum(step: CraftaxTrainStep) -> list[Tensor]:
    muon = step.optimizer
    assert isinstance(muon, FusedMuon)
    return [value.clone() for value in (*muon.master_weights, *muon.momentum_buffers)]


# The carries and draw counts are the buffers' running state, not the slot's: they
# move on as the next rollout starts.
def _slot(step: CraftaxTrainStep, slot: int) -> list[Tensor]:
    """Return a copy of one slot's rollout: what it stores, the carries at its start."""
    return [
        value.clone()
        for name, value in step.rollout.state_dict(slot=slot).items()
        if name not in {"carry", "draws"}
    ]


def _read(saved: io.BytesIO) -> dict[str, object]:
    """Read back a step's state as the checkpointer's plain ``torch.save`` wrote it."""
    return cast(
        dict[str, object],
        torch.load(io.BytesIO(saved.getvalue()), weights_only=True),
    )


def test_a_resumed_run_equals_an_uninterrupted_one() -> None:
    """Two straight epochs against a checkpoint after the first and one more (CKPT-1).

    The resumed step's epoch learns from the saved slot and prefetches a
    rollout from the saved environments, streams and carries. Each saved part
    is needed: without the slot its losses and Muon's state differ, without
    the rest the rollout it prefetched does. Same-host numerics: the golden
    above holds the bits.
    """
    config = _quick(tiny_train_step())
    config.train_budget_steps = 3
    straight = _train_step(config)
    try:
        straight.train_step()
        saved = io.BytesIO()
        torch.save(straight.state_dict(), saved)
        loss = straight.train_step()["model"]
    finally:
        straight.close()
    expected = [
        loss,
        *_masters_and_momentum(straight),
        *_slot(straight, straight.ready),
    ]
    resumed = _train_step(config)
    try:
        resumed.load_state_dict(_read(saved))
        loss = resumed.train_step()["model"]
    finally:
        resumed.close()
    actual = [loss, *_masters_and_momentum(resumed), *_slot(resumed, resumed.ready)]
    assert len(actual) == len(expected)
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(ours, theirs), index


def test_a_loaded_state_restores_every_part_of_the_step() -> None:
    """Each part a checkpoint carries, changed on one step, lands on a fresh one.

    The weights, the optimizer's groups, the learner's archive, the epoch
    count, the worlds' streams, the pipeline's slots and carries, and which
    slot is ready.
    """
    config = tiny_train_step()
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    imitation = windows.auxiliary = BranchImitation.Config()
    imitation.rows = 3
    source, target = _train_step(config), _train_step(config)
    try:
        storage = source.rollout.slots[1]
        storage.branch_starts.fill_(1)
        storage.action_mask.fill_(1)
        storage.observations.add_(1)
        learner = source.learner
        assert isinstance(learner, AgentWindows)
        assert learner.auxiliary is not None
        learner.auxiliary.ingest(source._learner_rollout(storage))
        with torch.no_grad():
            for parameter in source.model.parameters():
                parameter.add_(1)
        source.optimizer.param_groups[0]["lr"] = 0.5
        for _ in range(2):
            with source.timer_step:
                pass
        source.env.rngs[0] += 1
        source.rollout.graphs[0][0].state.add_(1)
        source.ready, source.write, source._booted = 1, 0, True
        saved = io.BytesIO()
        torch.save(source.state_dict(), saved)
        target.load_state_dict(_read(saved))
        for ours, theirs in zip(
            target.model.parameters(),
            source.model.parameters(),
            strict=True,
        ):
            assert torch.equal(ours, theirs)
        assert target.optimizer.param_groups[0]["lr"] == 0.5
        assert target.global_step == 2
        assert target.env.rngs[0] == source.env.rngs[0]
        assert (target.ready, target.write, target._booted) == (1, 0, True)
        assert torch.equal(target.rollout.slots[1].observations, storage.observations)
        assert torch.equal(
            target.rollout.graphs[0][0].state,
            source.rollout.graphs[0][0].state,
        )
        restored = target.learner.state_dict()
        assert int(restored["count"]) == 3
        for name, value in learner.state_dict().items():
            assert torch.equal(restored[name], value), name
        partial_state = {
            key: value for key, value in source.state_dict().items() if key != "learner"
        }
        with pytest.raises(ValueError, match=r"\['learner'\] are missing"):
            target.load_state_dict(partial_state)
    finally:
        source.close()
        target.close()


def test_windows_without_an_auxiliary_refuse_another_recipes_state() -> None:
    windows = AgentWindows(AgentWindows.Config())
    assert windows.state_dict() == {}
    windows.load_state_dict({})
    with pytest.raises(ValueError, match=r"carry no state, not \['count'\]"):
        windows.load_state_dict({"count": torch.tensor(1)})


def test_the_step_starts_from_its_checkpoints_masters(tmp_path: Path) -> None:
    """The parameters take the file's fp32 masters rounded; Muon's take them exactly."""
    config = tiny_train_step()
    generator = torch.Generator().manual_seed(5)
    masters = {
        name: torch.randn(parameter.shape, generator=generator)
        for name, parameter in config.model.make().named_parameters()
    }
    torch.save(masters, tmp_path / "init.pt")
    config.checkpoint = tmp_path / "init.pt"
    step = _train_step(config)
    try:
        for name, parameter in step.model.named_parameters():
            assert torch.equal(parameter, masters[name].bfloat16()), name
        loaded = optimizer_state(step.model, step.optimizer, "master_weight")
        assert loaded.keys() == masters.keys()
        for name, master in loaded.items():
            assert torch.equal(master, masters[name]), name
    finally:
        step.close()


def test_a_joint_step_starts_its_policy_alone_from_a_checkpoint(tmp_path: Path) -> None:
    config = _joint_config()
    generator = torch.Generator().manual_seed(5)
    masters = {
        name: torch.randn(parameter.shape, generator=generator)
        for name, parameter in config.model.make().named_parameters()
    }
    torch.save(masters, tmp_path / "init.pt")
    config.checkpoint = tmp_path / "init.pt"
    step = _train_step(config)
    try:
        for name, parameter in step.model.named_parameters():
            assert torch.equal(parameter, masters[name].bfloat16()), name
        assert step.joint is not None
        for name, weight in step.joint.weights().items():
            assert torch.equal(weight, step.joint.source.get_parameter(name)), name
    finally:
        step.close()


def test_masters_refuse_an_optimizer_parameter_the_policy_does_not_name(
    tmp_path: Path,
) -> None:
    """Only the parameters named beside the policy's keep their own masters."""
    config = tiny_policy()
    model = config.make()
    torch.save(
        {name: p.detach().float() for name, p in model.named_parameters()},
        tmp_path / "masters.pt",
    )
    stray = nn.Parameter(torch.zeros(2, 3))
    optimizer = FusedMuon.Config().make()([*model.parameters(), stray])
    with pytest.raises(ValueError, match="does not name"):
        load_masters(model, optimizer, tmp_path / "masters.pt")
    load_masters(model, optimizer, tmp_path / "masters.pt", others=[stray])
    assert torch.equal(optimizer.master_weights[-1], stray)


def test_masters_load_from_a_runs_checkpoint_as_its_optimizer_held_them(
    tmp_path: Path,
) -> None:
    """A training loop's checkpoint gives the masters its step's optimizer saved."""
    config = tiny_policy()
    generator = torch.Generator().manual_seed(0)
    run = config.make()
    masters = {
        name: torch.randn(parameter.shape, generator=generator)
        for name, parameter in run.named_parameters()
    }
    torch.save(masters, tmp_path / "masters.pt")
    world_model = nn.Parameter(torch.zeros(2, 3))
    optimizer = FusedMuon.Config().make()([*run.parameters(), world_model])
    load_masters(run, optimizer, tmp_path / "masters.pt", others=[world_model])
    torch.save({"step": {"optimizer": optimizer.state_dict()}}, tmp_path / "run.pt")
    model = config.make()
    fresh = FusedMuon.Config().make()(model.parameters())
    load_masters(model, fresh, tmp_path / "run.pt")
    loaded = optimizer_state(model, fresh, "master_weight")
    assert loaded.keys() == masters.keys()
    for name, master in loaded.items():
        assert torch.equal(master, masters[name]), name


def test_masters_refuse_a_file_that_would_run_code(tmp_path: Path) -> None:
    model = tiny_policy().make()
    optimizer = FusedMuon.Config().make()(model.parameters())
    torch.save({"proj_in.weight": partial(print, "ran")}, tmp_path / "masters.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_masters(model, optimizer, tmp_path / "masters.pt")


def test_a_failed_rollout_still_releases_every_thread_on_close() -> None:
    step = _train_step()
    failed: Future[RolloutStorage] = Future()
    failed.set_exception(RuntimeError("the rollout failed"))
    step._pending = failed
    with pytest.raises(RuntimeError, match="rollout failed"):
        step.close()
    assert step.rollout.workers._shutdown
    assert step._prefetch._shutdown
    step.close()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("reward_clip", -1.0, "reward_clip"),
        ("reward_clip", 0.0, "reward_clip"),
        ("train_budget_steps", 0.0, "train_budget_steps"),
        ("reward_scale", 0.0, "reward_scale"),
        ("reward_scale", math.nan, "reward_scale"),
        ("reward_scale", math.inf, "reward_scale"),
        ("train_budget_steps", math.inf, "train_budget_steps"),
    ],
)
def test_the_step_refuses_a_recipe_it_would_run_wrongly(
    field: str,
    value: float,
    match: str,
) -> None:
    config = tiny_train_step()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=match):
        config.make()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("minibatch_size", 24, "tile the 4 environments"),
        ("minibatch_size", 10, "multiple of the horizon"),
        ("minibatch_size", 0, "multiple of the horizon"),
        ("replay_ratio", 0.1, "no minibatch"),
        ("replay_ratio", 0.0, "replay_ratio must be positive"),
        ("replay_ratio", math.inf, "replay_ratio must be positive"),
        ("replay_ratio", math.nan, "replay_ratio must be positive"),
    ],
)
def test_the_windows_refuse_a_geometry_that_does_not_tile_the_rollout(
    field: str,
    value: float,
    match: str,
) -> None:
    config = tiny_train_step()
    setattr(config.learner, field, value)
    with pytest.raises(ValueError, match=match):
        config.make()


def test_a_window_can_be_one_transition() -> None:
    config = _quick(tiny_train_step(), envs=3)
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.minibatch_size = 1
    learner = windows.make()
    learner.prepare(config)
    assert (learner.rows, learner.offsets) == (1, [0, 1, 2])


@pytest.mark.parametrize(
    ("num_episodes", "num_envs", "match"),
    [(0, 4, "num_episodes"), (10, 5, "multiple of num_buffers")],
)
def test_the_step_refuses_an_evaluation_it_could_not_play(
    num_episodes: int,
    num_envs: int,
    match: str,
) -> None:
    """Refused at construction, not when the final eval starts after training."""
    config = tiny_train_step()
    config.evaluation.num_episodes = num_episodes
    env = config.evaluation.env = tiny_env()
    env.num_envs = num_envs
    with pytest.raises(ValueError, match=match):
        config.make()


def test_a_world_model_feature_trains_through_the_pipeline_and_its_evaluation() -> None:
    """The learner reads the stored features; the evaluation steps engines of its own."""
    config = tiny_train_step()
    config.env.num_envs = 2
    _one_world(config)
    config = _quick(config, horizon=1)
    config.train_budget_steps = 2
    config.feature = _smoke_feature()
    model = config.model
    assert isinstance(model, MinGRUPolicy.Config)
    model.channels_hidden = 2
    model.num_layers = 1
    proj = model.proj_feature = Linear.Config()
    proj.channels_in = 36
    step = _train_step(config.copy_tree().finalize())
    try:
        result = step.train_step()
        assert "metrics" in result
        metrics = result["metrics"]
        assert step.rollout.slots[step.ready].features is not None
        assert float(metrics["feature/rms"]) > 0
        assert step.train_loss()["model"].isfinite().all()
        evaluator = step.make_evaluator()
        try:
            evaluator.collect()
            engines = evaluator._rollout.engines
            assert engines
            assert all(
                isinstance(engine, FeatureEngine) and engine.keys.numel()
                for engine in engines
            )
        finally:
            evaluator.close()
        assert step.feature is not None
        assert all(
            isinstance(engine, FeatureEngine) and engine.keys.numel()
            for engine in step.rollout.engines
        )
    finally:
        step.close()


def test_a_feature_is_refused_the_symbolic_view() -> None:
    """Refused before anything is built, the world model's weights included."""
    config = tiny_train_step()
    config.feature = _smoke_feature()
    config.env.rules.symbolic_observation = True
    model = config.model = MinGRUPolicy.Config()
    model.embedding = DenseObservation.Config()
    with pytest.raises(ValueError, match="symbolic view is refused"):
        config.make()


def test_the_step_accepts_a_feature_with_practice() -> None:
    """The recipe check passes practice restores beside a feature: the rollout owns their history."""
    config = tiny_train_step()
    config.feature = _smoke_feature()
    config.env.practice = FrontierPractice.Config()
    _check_recipe(config)


def test_the_joint_gradient_is_autograds_through_each_steps_own_context() -> None:
    """Two phases equal one autograd graph through the per-step training forward.

    ``learn_joint_minibatch`` recomputes the features, learns the policy from
    them as a leaf and hands their gradient to the world model's backward,
    measuring them against the stored ones, which it does not read. The
    reference is one graph: each step's context alone through the world
    model's training forward, the policy's loss, one backward. The policy
    reads the replay's values in both, the reference's carrying the training
    forward's graph, so both take the loss's gradient at one point. The loss
    is not smooth in the features: for 5 or 6 of these 24 samples inside the
    value clip, rounding alone picks its branch, and features a rounding apart,
    as the replay's and the training forward's are, moved the policy's
    gradients by up to 16% of their largest on x86 (measured). The
    policy's gradients are then equal, and every world-model gradient agrees
    within 1e-5 of its largest entry. Contexts restart (row 0) and slide (rows
    1 and 2).
    """
    config = tiny_policy(dtype=torch.float32)
    config.channels_hidden = 2
    config.num_layers = 1
    proj = config.proj_feature = Linear.Config()
    proj.channels_in = 36  # The tiny world model's width.
    policy = config.make()
    reference_policy = copy.deepcopy(policy)
    # The joint learner trains a copy of the model it is given, so the reference
    # takes the model itself.
    reference_model = tiny_model(small_schema(), global_layers=2).requires_grad_()
    contexts = random_contexts(
        torch.tensor(((1, 2), (2, 2), (1, 2))),
        torch.tensor(((1, 0), (0, 0), (1, 0))).bool(),
        schema=small_schema(),
        slots=2,
        counts=torch.tensor((0, 2, 0)),
        seed=3,
    )
    buffers = list(_rollout(config, agents=3, horizon=2))
    buffers[7] = buffers[7].float()
    traced = context_reference(reference_model, contexts, layers=2)
    # Scaled away from the replay's: the gradient must not read them; the gap must.
    stored = traced.detach() * 1.25
    minibatch = LearnerRollout.from_time_major(
        *buffers,
        reward_scale=1.0,
        reward_clip=1.0,
        features=stored.transpose(0, 1),
        contexts=contexts,
    )
    joint = JointWorldModel(reference_model, layers=2, replay=_small_bins().make())
    _, _, gap = learn_joint_minibatch(policy, _objective(), minibatch, joint)
    assert float(gap) == pytest.approx(0.2, abs=1e-6)
    replayed = joint.forward(contexts).features
    # The replay's values exactly, ``traced - traced`` being 0, and the training
    # forward's gradient.
    features = replayed + (traced - traced.detach())
    learn_minibatch(
        reference_policy,
        _objective(),
        replace(minibatch, features=features),
    )
    for (name, parameter), reference in zip(
        policy.named_parameters(),
        reference_policy.parameters(),
        strict=True,
    ):
        assert parameter.grad is not None, name
        assert reference.grad is not None, name
        assert torch.equal(parameter.grad, reference.grad), name
    pairs = [
        (name, leaf.grad, reference_model.get_parameter(name).grad)
        for name, leaf in zip(joint.weights(), joint.parameters(), strict=True)
    ]
    for name, got, want in pairs:
        assert got is not None, name
        assert want is not None, name
        torch.testing.assert_close(
            got.view(want.shape),
            want,
            rtol=0,
            atol=1e-5 * float(want.abs().max()),
            msg=name,
        )


def test_a_joint_step_optimizes_the_world_model_after_the_policy() -> None:
    """One group: the policy's parameters, then the trained world model's."""
    step = _joint_step()
    try:
        assert step.joint is not None
        held = [
            id(parameter)
            for group in step.optimizer.param_groups
            for parameter in cast("list[Tensor]", group["params"])
        ]
        assert held == [
            id(parameter)
            for parameter in (*step.model.parameters(), *step.joint.parameters())
        ]
        assert isinstance(step.feature, WorldModelFeature)
        assert step.joint.source is step.feature.model
        assert step.joint.guard is CAPTURE_LOCK
        assert step.joint.layers == _smoke_feature().layers
        assert not any(p.requires_grad for p in step.feature.model.parameters())
    finally:
        step.close()


def test_a_joint_steps_evaluation_shares_its_weights_and_stores_nothing() -> None:
    """No learner reads an evaluation: no frames in its engines, no inputs in its slot."""
    step = _joint_step()
    try:
        evaluator = step.make_evaluator()
        try:
            rollout = evaluator._rollout
            assert rollout.slots[0].prefix_cells is None
            assert rollout.slots[0].frame_cells is None
            assert rollout.engines
            for engine in rollout.engines:
                assert isinstance(engine, FeatureEngine)
                assert engine.cell_ring is None
                assert engine.ring == 4
            assert isinstance(rollout.feature, WorldModelFeature)
            assert isinstance(step.feature, WorldModelFeature)
            assert rollout.feature.model is step.feature.model
            assert step.feature.joint
        finally:
            evaluator.close()
    finally:
        step.close()


def test_a_joint_epoch_trains_both_and_its_checkpoint_carries_the_world_model() -> None:
    """The windows learn from contexts; reloaded after it moves on, the step holds them.

    The rollout is drawn, its contexts as the store will hold them, rather than
    played: the actor's side is ``rollout_test``'s. The source the actor reads
    keeps its weights until a publication, and a load publishes: after the
    step's trained weights, their publication and Muon's state all move, the
    checkpoint brings back each.
    """
    step = _joint_step()
    try:
        joint = step.joint
        assert joint is not None
        rollout = _drawn_rollout(step)
        before = {name: weight.clone() for name, weight in joint.weights().items()}
        policy = [parameter.detach().clone() for parameter in step.model.parameters()]
        losses, _ = step.learner(step, rollout)
        assert bool(losses.isfinite().all())
        assert not all(
            torch.equal(weight, before[name])
            for name, weight in joint.weights().items()
        )
        assert not all(
            torch.equal(parameter, old)
            for parameter, old in zip(step.model.parameters(), policy, strict=True)
        )
        for name, weight in before.items():
            assert torch.equal(joint.source.get_parameter(name), weight), name
        total, _ = step.learner.loss(step, rollout)
        assert bool(total.isfinite())
        assert rollout.features is not None
        stale = replace(rollout, features=torch.zeros_like(rollout.features))
        assert torch.equal(step.learner.loss(step, stale)[0], total)
        with pytest.raises(ValueError, match="stored context"):
            step.learner(step, replace(rollout, contexts=None))
        saved = io.BytesIO()
        torch.save(step.state_dict(), saved)
        trained = {name: weight.clone() for name, weight in joint.weights().items()}
        optimizer = _masters_and_momentum(step)
        muon = step.optimizer
        assert isinstance(muon, FusedMuon)
        with torch.no_grad():
            for value in (
                *joint.parameters(),
                *joint.source.parameters(),
                *muon.master_weights,
                *muon.momentum_buffers,
            ):
                value.add_(1)
        step.load_state_dict(_read(saved))
        for name, weight in joint.weights().items():
            assert torch.equal(weight, trained[name]), name
            assert torch.equal(joint.source.get_parameter(name), trained[name]), name
        for ours, theirs in zip(_masters_and_momentum(step), optimizer, strict=True):
            assert torch.equal(ours, theirs)
    finally:
        step.close()


def test_a_joint_and_a_frozen_step_refuse_each_others_checkpoints() -> None:
    """The trained world model is in the one checkpoint and not the other."""
    joint, frozen = _joint_step(), _train_step()
    try:
        with pytest.raises(ValueError, match="only there"):
            frozen.load_state_dict(joint.state_dict())
        with pytest.raises(ValueError, match="only there"):
            joint.load_state_dict(frozen.state_dict())
    finally:
        for step in (joint, frozen):
            step.close()


class _AgreementWindows(AgentWindows):
    """PufferLib's windows, measuring first the replayed features against the stored."""

    class Config(Makes["_AgreementWindows"], AgentWindows.Config):
        """PufferLib's windows' config."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.gaps: list[float] = []

    @override
    def __call__(
        self,
        step: CraftaxTrainStep,
        rollout: LearnerRollout,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Record the largest gap between the replay and the store, then learn."""
        assert step.joint is not None
        assert rollout.contexts is not None
        assert rollout.features is not None
        replayed = step.joint.forward(rollout.contexts).features
        self.gaps.append(float((replayed - rollout.features).abs().max()))
        return super().__call__(step, rollout)


@pytest.mark.parametrize("history", ["refill", "sliding"])
def test_a_joint_learner_replays_the_features_its_actor_read_at_the_same_weights(
    history: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every epoch's stored contexts replay to the stored features, after a rebuild.

    One slot, so each epoch learns from a rollout of the weights it starts
    with: published into the source, the actor's histories rebuilt under them
    for the second epoch. Within ``feature_test``'s 2e-6 of the engine's
    training forward, in float32 with masked attention, for both histories.
    Two agents in one buffer: each replays the full schema's frames.
    """
    config = tiny_train_step()
    config.env.num_envs = 2
    _one_world(config)
    config = _quick(config, horizon=1)
    config.train_budget_steps = 2
    feature = config.feature = _smoke_feature()
    if history == "sliding":
        window = feature.history = Sliding.Config()
        window.decisions = 4
    model = config.model
    assert isinstance(model, MinGRUPolicy.Config)
    model.dtype = model.state_dtype = model.output_dtype = torch.float32
    model.channels_hidden = 2
    model.num_layers = 1
    proj = model.proj_feature = Linear.Config()
    proj.channels_in = 36  # The smoke world model's width.
    config.feature_training = _small_bins()
    config.learner = _AgreementWindows.Config().update(
        config.learner,
        skip_missing=True,
    )
    config.rollout.num_slots = 1
    config.rollout.dtype = torch.float32
    step = _train_step(config)
    try:
        assert step.joint is not None
        rebuild = step.rollout.rebuild_features
        calls: list[int] = []
        monkeypatch.setattr(
            step.rollout,
            "rebuild_features",
            lambda: (calls.append(step.global_step), rebuild())[1],
        )
        before = {name: w.clone() for name, w in step.joint.weights().items()}
        results = [step.train_step() for _ in range(2)]
        learner = step.learner
        assert isinstance(learner, _AgreementWindows)
        assert len(learner.gaps) == 2
        assert max(learner.gaps) <= 2e-6, learner.gaps
        reported = [float(r.get("metrics", {})["joint/feature_gap"]) for r in results]
        assert max(reported) <= 1e-5, reported
        assert calls == [1]
        rebuilds = [float(r.get("metrics", {})["rebuild_seconds"]) for r in results]
        assert rebuilds[0] == 0.0
        assert rebuilds[1] > 0
        assert not all(
            torch.equal(weight, before[name])
            for name, weight in step.joint.weights().items()
        )
    finally:
        step.close()


def test_a_feature_is_joint_exactly_when_the_learner_trains_it() -> None:
    """A joint feature no learner trains would store inputs nothing reads."""
    config = tiny_train_step()
    config.feature = _smoke_feature()
    config.feature.joint = True
    frozen = config.copy_tree().finalize().feature
    assert isinstance(frozen, WorldModelFeature.Config)
    assert not frozen.joint
    config.feature_training = ContextReplay.Config()
    final = config.copy_tree().finalize()
    assert isinstance(final.feature, WorldModelFeature.Config)
    assert final.feature.joint


def test_the_evaluation_reads_the_trained_world_model() -> None:
    step = _joint_step()
    try:
        assert step.joint is not None
        with torch.no_grad():
            for leaf in step.joint.parameters():
                leaf.add_(1)
        evaluator = step.make_evaluator()
        try:
            for name, weight in step.joint.weights().items():
                assert torch.equal(step.joint.source.get_parameter(name), weight), name
        finally:
            evaluator.close()
    finally:
        step.close()


@pytest.mark.parametrize("missing", ["feature", "windows"])
def test_feature_training_needs_a_world_model_feature_and_whole_windows(
    missing: str,
) -> None:
    """Refused before anything is built."""
    config = tiny_train_step()
    config.feature_training = ContextReplay.Config()
    if missing == "windows":
        config.feature = _smoke_feature()
        config.learner = ShuffledTransitions.Config()
    match = "learner must be AgentWindows" if missing == "windows" else "reads no such"
    with pytest.raises(ValueError, match=match):
        config.make()


@pytest.mark.parametrize("refused", ["learner", "feature_training"])
def test_a_gradient_reduction_needs_agent_windows_and_no_trained_feature(
    refused: str,
) -> None:
    """Refused before anything is built: the reduction runs inside AgentWindows'
    windows, and on the policy's gradients alone.
    """
    config = tiny_train_step()
    config.gradient_reduction = SumGradients.Config()
    _check_recipe(config)
    if refused == "learner":
        config.learner = ShuffledTransitions.Config()
        match = "a gradient reduction runs in AgentWindows' windows"
    else:
        config.feature = _smoke_feature()
        config.feature_training = ContextReplay.Config()
        match = "the trained world model's gradients are not reduced"
    with pytest.raises(ValueError, match=match):
        _check_recipe(config)


@pytest.mark.parametrize("seed", [0, 11])
def test_each_replica_plays_its_own_slice_of_one_runs_streams(seed: int) -> None:
    """Rank ``r`` plays environments, buffers and archive stream ``r`` of one larger run.

    Rank 0 keeps the configured streams; the step's config is not touched.
    """
    config = tiny_train_step()
    config.env.seed = seed
    config.env.practice = FrontierPractice.Config()
    env, sampler = replica_streams(config, 0)
    assert env is config.env
    assert sampler is config.sampler
    env, sampler = replica_streams(config, 3)
    assert isinstance(sampler, TorchPhiloxSampler.Config)
    assert isinstance(config.sampler, TorchPhiloxSampler.Config)
    assert env.practice is not None
    assert config.env.practice is not None
    assert env.seed == config.env.seed + 3 * config.env.num_envs
    assert sampler.seed == config.sampler.seed + 3 * config.env.num_buffers
    assert env.practice.seed == config.env.practice.seed + 3
    assert (config.env.seed, config.sampler.seed) == (seed, 73)
    assert config.env.practice.seed == FrontierPractice.Config().seed


def test_a_replica_refuses_a_sampler_without_a_philox_seed() -> None:
    config = tiny_train_step()
    config.sampler = GreedySampler.Config()
    _, sampler = replica_streams(config, 0)
    assert sampler is config.sampler
    with pytest.raises(TypeError, match="sampler has no Philox seed"):
        replica_streams(config, 1)


def test_a_reduced_step_learns_eagerly_reducing_each_window_before_its_step() -> None:
    """Even on an accelerator that captures: the reduction reads to the host.

    Without a process group it reduces nothing, and the epochs are the eager
    run's bit for bit.
    """
    config = _four_epochs()
    config.accelerator = PartialConfig(_ScriptedAccelerator)
    config.gradient_reduction = _RecordingReduction.Config()
    step = _train_step(config)
    try:
        losses = [step.train_step()["model"] for _ in range(4)]
    finally:
        step.close()
    assert step.replicas == 1
    assert isinstance(step.accelerator, _ScriptedAccelerator)
    assert not any("capture" in event for event in step.accelerator.events)
    # One window an epoch, each reduced with every gradient in place.
    assert isinstance(step.gradient_reduction, _RecordingReduction)
    assert step.gradient_reduction.seen == [True] * 4
    expected_losses, expected_state = _eager_four_epochs()
    actual = [*losses, *_masters_and_momentum(step)]
    expected = [*expected_losses, *expected_state]
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(ours, theirs), index


def test_a_reduction_leaves_the_mean_over_the_replicas() -> None:
    config = _quick(tiny_train_step())
    config.gradient_reduction = _RecordingReduction.Config()
    step = _train_step(config)
    try:
        step.replicas = 4
        for parameter in step.model.parameters():
            parameter.grad = torch.full_like(parameter, 2.0)
        step.reduce_gradients()
        for parameter in step.model.parameters():
            assert parameter.grad is not None
            assert torch.equal(parameter.grad, torch.full_like(parameter, 2 / 4))
    finally:
        step.close()


class _RecordingReduction:
    """Reduces nothing; records whether every gradient was in place at each call."""

    class Config(Fig["_RecordingReduction"]):
        """Nothing to configure."""

    def __init__(self, config: Config) -> None:
        del config
        self.seen: list[bool] = []

    def __call__(self, model: nn.Module) -> None:
        self.seen.append(all(p.grad is not None for p in model.parameters()))


def _replica_config() -> CraftaxTrainStep.Config:
    config = tiny_train_step()
    config.parallelism = ManualDataParallel.Config()
    config.gradient_reduction = SumGradients.Config()
    return config


def _window_gradients(step: CraftaxTrainStep, window: LearnerRollout) -> list[Tensor]:
    """Return each weight's gradient from one window, learned from zeroed gradients."""
    windows = step.learner
    assert isinstance(windows, AgentWindows)
    step.optimizer.zero_grad()
    learn_minibatch(step.model, windows.objective, window)
    gradients: list[Tensor] = []
    for parameter in step.model.parameters():
        assert parameter.grad is not None
        gradients.append(parameter.grad)
    return gradients


def _weights(step: CraftaxTrainStep) -> dict[str, Tensor]:
    return {name: p.detach().clone() for name, p in step.model.named_parameters()}


def _replica_worker(root: Path, mesh: DeviceMesh) -> None:
    """Learn one epoch from this rank's rollout; save the weights before and after."""
    runtime = MultiProcess.Config(
        device="cpu",
        mesh_topology={"dp": 2, "pp": 1, "tp": 1},
    ).make()
    rank = mesh.get_rank()
    try:
        runtime.initialize()
        # Each rank draws its own weights; the strategy hands every rank rank 0's.
        torch.manual_seed(rank)
        with (
            pytest.MonkeyPatch.context() as patch,
            eager(world=tiny_world, monkeypatch=patch),
        ):
            step = _replica_config().make()
            try:
                record = {f"start/{k}": v for k, v in _weights(step).items()}
                step.learner(step, portable_rollout(step, seed=7 + rank))
                record |= {f"end/{k}": v for k, v in _weights(step).items()}
                record["replicas"] = torch.tensor(step.replicas)
                record["env_seed"] = torch.tensor(step.env._seed)
            finally:
                step.close()
        torch.save(record, root / f"replica_{rank}.pt")
    except (AssertionError, RuntimeError, ValueError, TypeError, KeyError):
        (root / f"replica_{rank}.txt").write_text(traceback.format_exc())
    finally:
        runtime.destroy()


@pytest.mark.compute_distributed
def test_two_replicas_learn_as_one_process_averaging_their_windows(
    tmp_path: Path,
    warm_pools: WarmPoolGetter,
) -> None:
    """Each window steps both ranks on the mean of their two gradients.

    The reference learns both ranks' rollouts in one process: each window's
    gradient from rank 0's rows, then from rank 1's, averaged, then the step.
    Both ranks end on its weights bit for bit, from rank 0's initial ones.
    """
    warm_pools({"dp": 2})(partial(_replica_worker, tmp_path))
    records: list[dict[str, Tensor]] = []
    for rank in range(2):
        failure = tmp_path / f"replica_{rank}.txt"
        assert not failure.is_file(), failure.read_text()
        records.append(
            cast(
                dict[str, Tensor],
                torch.load(tmp_path / f"replica_{rank}.pt", weights_only=True),
            ),
        )
    torch.manual_seed(0)
    step = tiny_train_step().make()
    try:
        expected = {f"start/{k}": v for k, v in _weights(step).items()}
        rollouts = [portable_rollout(step, seed=7 + rank) for rank in range(2)]
        windows = step.learner
        assert isinstance(windows, AgentWindows)
        assert windows.offsets == [0, 2]
        for offset in windows.offsets:
            first, second = (
                _window_gradients(step, rollout.minibatch(offset, windows.rows))
                for rollout in rollouts
            )
            for parameter, ours, theirs in zip(
                step.model.parameters(),
                first,
                second,
                strict=True,
            ):
                parameter.grad = (ours + theirs).div_(2)
            step.optimizer.step()
        expected |= {f"end/{k}": v for k, v in _weights(step).items()}
        num_envs = step.env.num_envs
    finally:
        step.close()
    for rank, record in enumerate(records):
        assert record.pop("replicas").item() == 2
        assert record.pop("env_seed").item() == rank * num_envs
        assert record.keys() == expected.keys()
        for name, value in expected.items():
            assert torch.equal(record[name], value), (rank, name)


@pytest.mark.parametrize("joint", [False, True], ids=["plain", "joint"])
def test_the_windows_average_their_terms_and_feed_the_auxiliary_to_one(
    joint: bool,
) -> None:
    """Two windows of one agent each, learned from weights a zero rate holds still.

    The epoch's terms are the mean of each window's, learned again after it;
    the auxiliary's loss joins one window's backward, and a joint step reports
    the first window's feature gap.
    """
    config = _joint_config() if joint else _quick(tiny_train_step(), horizon=4)
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.minibatch_size = config.rollout.horizon
    windows.auxiliary = _FixedAuxiliary.Config()
    optimizer = config.optimizer
    assert isinstance(optimizer, FusedMuon.Config)
    optimizer.lr = 0.0
    step = _train_step(config)
    try:
        learner = step.learner
        assert isinstance(learner, AgentWindows)
        assert learner.offsets == [0, 1]
        auxiliary = learner.auxiliary
        assert isinstance(auxiliary, _FixedAuxiliary)
        rollout = _drawn_rollout(step)
        losses, metrics = learner(step, rollout)
        assert auxiliary.fixed.grad is not None
        assert float(auxiliary.fixed.grad) == 1.0
        learned = [
            _learn_window(step, rollout.minibatch(offset, learner.rows))
            for offset in learner.offsets
        ]
    finally:
        step.close()
    first, second = learned
    assert not torch.equal(first[0], second[0])
    assert torch.equal(losses, (first[0] + second[0]) / 2)
    assert torch.equal(metrics["auxiliary_loss"], (first[1] + second[1]) / 2)
    assert metrics["fixed/loss"] is auxiliary.fixed
    if joint:
        assert not torch.equal(first[2], second[2])
        assert torch.equal(metrics["joint/feature_gap"], first[2])


def test_the_windows_report_the_mean_of_the_policys_own_loss() -> None:
    config = _quick(tiny_train_step(), horizon=4)
    config.model = _LinearPolicy.Config()
    config.optimizer = PartialConfig(torch.optim.SGD, lr=0.0)
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.minibatch_size = 4
    step = _train_step(config)
    try:
        assert isinstance(step.model, _LinearPolicy)
        rollout = LearnerRollout.from_time_major(
            *_rollout(tiny_policy(), agents=2, horizon=4),
            reward_scale=1.0,
            reward_clip=1.0,
        )
        _, metrics = step.learner(step, rollout)
        own = step.model.head.weight.detach().mean()
    finally:
        step.close()
    assert float(own) != 0.0
    assert torch.equal(metrics["auxiliary_loss"], own)


def test_a_step_on_another_device_acts_and_scores_there() -> None:
    config = _quick(tiny_train_step())
    config.parallelism = NoParallel.Config(device="meta")
    step = _train_step(config)
    try:
        assert {weight.device.type for weight in step.actor.parameters()} == {"meta"}
        logits = step.call_eval(torch.zeros(3, OBS_SIZE))
    finally:
        step.close()
    assert (logits.device.type, logits.shape) == ("meta", (3, ATN_DIM))


def test_an_epochs_sums_are_fp32_on_the_steps_device_whatever_the_default_dtype() -> (
    None
):
    config = _quick(tiny_train_step())
    config.parallelism = NoParallel.Config(device="meta")
    step = _train_step(config)
    try:
        rollout = step._learner_rollout(step.rollout.slots[0])
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            losses, metrics = step.learner(step, rollout)
        finally:
            torch.set_default_dtype(default)
    finally:
        step.close()
    for value in (losses, metrics["auxiliary_loss"]):
        assert (value.device.type, value.dtype) == ("meta", torch.float32)


def _learn_window(
    step: CraftaxTrainStep,
    minibatch: LearnerRollout,
) -> tuple[Tensor, ...]:
    """Learn one window as the step's windows learn it, without the auxiliary."""
    learner = step.learner
    assert isinstance(learner, AgentWindows)
    if step.joint is None:
        return learn_minibatch(step.model, learner.objective, minibatch)
    return learn_joint_minibatch(step.model, learner.objective, minibatch, step.joint)


# A joint step's adds the contexts the store would hold and features scaled away from
# what they replay to.
def _drawn_rollout(step: CraftaxTrainStep) -> LearnerRollout:
    """Return the step's 2 agents' rollout of 4 steps drawn rather than played."""
    model = step.config.model
    assert isinstance(model, MinGRUPolicy.Config)
    agents, horizon = step.env.num_envs, step.config.rollout.horizon
    buffers = _rollout(model, agents=agents, horizon=horizon)
    if step.joint is None:
        return LearnerRollout.from_time_major(
            *buffers,
            reward_scale=1.0,
            reward_clip=1.0,
        )
    features = torch.randn(
        horizon,
        agents,
        36,
        generator=torch.Generator().manual_seed(6),
    )
    return LearnerRollout.from_time_major(
        *buffers,
        reward_scale=1.0,
        reward_clip=1.0,
        features=features.bfloat16(),
        contexts=random_contexts(
            torch.tensor(((2, 3, 4, 1), (1, 2, 1, 2))),
            torch.tensor(((0, 0, 0, 1), (1, 1, 1, 1))).bool(),
            schema=craftax_schema(),
            slots=3,
            counts=torch.tensor((1, 0)),
            seed=5,
        ),
    )


class _FixedAuxiliary:
    """An auxiliary whose loss is a leaf of its own, reported as its metric."""

    class Config(Fig["_FixedAuxiliary"]):
        """Nothing to configure."""

    def __init__(self, config: Config) -> None:
        del config
        self.fixed = torch.tensor(5.0, requires_grad=True)

    def prepare(self, config: CraftaxTrainStep.Config) -> None:
        del config

    def ingest(self, rollout: LearnerRollout) -> None:
        del rollout

    def loss(self, policy: Policy) -> tuple[Tensor, dict[str, Tensor]]:
        del policy
        return self.fixed, {"fixed/loss": self.fixed}

    def state_dict(self) -> dict[str, Tensor]:
        return {}

    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        del state


def _joint_step() -> CraftaxTrainStep:
    """Return the tiny step on 2 agents, training the smoke world model's feature with its policy."""
    return _train_step(_joint_config())


def _joint_config() -> CraftaxTrainStep.Config:
    """Return :func:`_joint_step`'s config."""
    config = tiny_train_step()
    config.env.num_envs = 2
    _one_world(config)
    config.feature = _smoke_feature()
    model = config.model
    assert isinstance(model, MinGRUPolicy.Config)
    proj = model.proj_feature = Linear.Config()
    proj.channels_in = 36  # The smoke world model's width.
    config.feature_training = _small_bins()
    return config


# A pool's world takes 0.7 ms to generate on x86; these steps' tests read none apart.
def _one_world(config: CraftaxTrainStep.Config) -> None:
    """Shrink the step's world pool to one world."""
    pool = config.env.restart
    assert isinstance(pool, WorldPool.Config)
    pool.num_worlds = 1


def _smoke_feature() -> WorldModelFeature.Config:
    """Return ``smoke_feature`` whose weights are copies of one build of its model."""
    config = smoke_feature()
    config.weights = SmokeWeights.Config()
    return config


# The default micro-batches, 16,384 tokens of passes and 512 frames, are padded full:
# at these sizes nearly all of a replay's work.
def _small_bins() -> ContextReplay.Config:
    """Return the replay in micro-batches as small as tiny windows want."""
    config = ContextReplay.Config()
    config.bin_tokens = 1
    config.pass_tokens = 26
    config.frames_per_batch = 5
    return config


def test_a_checkpoint_needs_an_optimizer_that_keeps_masters(tmp_path: Path) -> None:
    config = tiny_train_step()
    config.optimizer = PartialConfig(torch.optim.SGD, lr=0.1)
    config.checkpoint = tmp_path / "init.pt"
    with pytest.raises(TypeError, match="masters"):
        config.make()


def test_the_step_refuses_a_geometry_its_rule_cannot_learn() -> None:
    config = tiny_train_step()
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.objective = TritonPPO.Config()
    assert config.rollout.horizon == 4
    with pytest.raises(ValueError, match="multiple of 8"):
        config.make()
    windows.objective = TorchPPO.Config()
    config.rollout.num_slots = 3
    with pytest.raises(ValueError, match="num_slots"):
        config.make()


def test_the_step_refuses_a_first_stage_that_does_not_read_the_env() -> None:
    """Refused from the configs alone, before the environments are built."""
    config = tiny_train_step()
    assert isinstance(config.model, MinGRUPolicy.Config)
    config.model.embedding = DenseObservation.Config()
    # Buffers for 2**40 environments cannot be allocated: building the env
    # first would fail on that, not on the width.
    config.env.num_envs = 2**40
    with pytest.raises(ValueError, match="843-float"):
        config.make()


def test_an_explicit_evaluation_env_sampler_and_horizon_survive_finalize() -> None:
    """Finalize fills only what the evaluation leaves unset (CFG-6).

    Measured on the base: exp000's step finalized an evaluation of 64
    environments into 2,048, its sampler seed 5 into 73 and its horizon 64
    into 256.
    """
    config = exp000().step
    env = config.evaluation.env = tiny_env()
    env.num_envs = 64
    sampler = config.evaluation.sampler = PhiloxSampler.Config()
    sampler.seed = 5
    rollout = config.evaluation.rollout = Rollout.Config()
    rollout.num_slots = 1
    rollout.horizon = 64
    final = config.copy_tree().finalize().evaluation
    assert final.env is not None
    assert final.env.num_envs == 64
    assert isinstance(final.sampler, PhiloxSampler.Config)
    assert final.sampler.seed == 5
    assert final.rollout is not None
    assert final.rollout.horizon == 64


def test_the_evaluation_copies_training_env_less_its_training_only_options() -> None:
    config = tiny_train_step()
    config.env.stall_cap = StallCap.Config()
    config.env.practice = FrontierPractice.Config()
    config.env.boss_fight_reward = BossFightReward.Config()
    config.env.rules.end_on_boss_defeat = True
    final = config.copy_tree().finalize()
    assert final.evaluation.env is not None
    assert final.evaluation.env.stall_cap is None
    assert final.evaluation.env.practice is None
    assert final.evaluation.env.boss_fight_reward is None
    assert final.evaluation.env.rules.end_on_boss_defeat
    assert final.env.stall_cap is not None
    assert final.env.practice is not None


@pytest.mark.parametrize(
    "name",
    [
        "loss",
        "lr_schedule",
        "compile",
        "ema",
        "clip",
        "accumulate_grad_batches",
        "dtype_autocast",
        "skip_step_on_nonfinite_grad",
        "objective",
        "minibatch_size",
        "replay_ratio",
    ],
)
def test_the_step_has_no_field_it_would_ignore(name: str) -> None:
    """A knob the step itself never reads is not in its config (CFG-7, CFG-8).

    On the base a custom ``loss`` built and was silently ignored, and the
    printed exp000 named a constant schedule and a BCE loss it never ran. The
    learning rule and the minibatches are the learner's own, so
    experiments.exp010's learner no longer carries exp000's unread PPO
    coefficients.
    """
    config = tiny_train_step()
    with pytest.raises(AttributeError):
        setattr(config, name, None)


def test_the_step_anneals_by_its_schedule_slot() -> None:
    """The rate each epoch comes from ``schedule``, called with the configured rate."""
    config = _quick(tiny_train_step())
    config.schedule = PartialConfig(_half_rate)
    step = _train_step(config)
    try:
        result = step.train_step()
        base = from_plain(
            cast("object", step.optimizer.param_groups[0]["initial_lr"]),
            float,
        )
    finally:
        step.close()
    assert "metrics" in result
    assert result["metrics"]["learning_rate"] == base / 2


def test_each_epoch_refills_the_one_rate_tensor_the_optimizer_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Epoch k's learner reads the schedule's rate after k - 1 epochs, written in place.

    A captured learner graph reads the tensor it was captured with, so a new
    tensor each epoch would replay every captured epoch at its capture's rate.
    The schedule is exp000's fp32 cosine over the budget, whose rate at every
    epoch the rates golden freezes.
    """
    config = tiny_train_step()
    config.train_budget_steps = 6662
    step = _train_step(config)
    try:
        (group,) = step.optimizer.param_groups
        read: list[Tensor] = []

        def learn(storage: RolloutStorage) -> tuple[Tensor, dict[str, Tensor]]:
            del storage
            read.append(from_plain(cast("object", group["lr"]), Tensor))
            return torch.zeros(len(TorchPPO.Config.LOSS_NAMES)), {}

        monkeypatch.setattr(step, "_learn_epoch", learn)
        for epoch in (1, 200):
            while step.global_step < epoch - 1:
                with step.timer_step:
                    pass
            _, _, rate = step._train_epoch(step.ready)
            assert rate == cosine_annealing_fp32(
                from_plain(cast("object", group["initial_lr"]), float),
                0.0,
                epoch - 1,
                6662,
            )
            assert float(read[-1]) == rate
    finally:
        step.close()
    assert read[0] is read[1]


def test_the_default_precision_learns_from_fp32_storage_and_an_fp32_carry() -> None:
    """The class defaults' precision end to end: fp32 carries, values and rollout rows."""
    config = _quick(tiny_train_step())
    model = config.model
    assert isinstance(model, MinGRUPolicy.Config)
    model.state_dtype = model.output_dtype = config.rollout.dtype = torch.float32
    step = _train_step(config)
    try:
        result = step.train_step()
        storage = step.rollout.slots[step.ready]
    finally:
        step.close()
    for value in (storage.initial_states, storage.logprobs, storage.rewards):
        assert value.dtype == torch.float32
    assert not torch.equal(storage.values, storage.values.bfloat16().float())
    assert storage.observations.dtype == torch.bfloat16
    assert bool(torch.isfinite(result["model"]).all())


def test_the_step_trains_with_an_optimizer_other_than_fused_muon() -> None:
    """The optimizer slot takes any optimizer the learner can drive (CFG-8)."""
    config = _quick(tiny_train_step())
    config.optimizer = PartialConfig(torch.optim.SGD, lr=0.1)
    step = _train_step(config)
    try:
        before = [p.detach().clone() for p in step.model.parameters()]
        step.train_step()
        after = list(step.model.parameters())
    finally:
        step.close()
    assert isinstance(step.optimizer, torch.optim.SGD)
    assert not all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


class _LinearPolicy(nn.Module):
    """A stateless policy: one projection from the observation to the fused row."""

    class Config(Fig["_LinearPolicy"]):
        """The observation's width."""

        observation_size: int = OBS_SIZE

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.dtype = torch.float32
        self.head = nn.Linear(config.observation_size, ATN_DIM + 1, bias=False)

    def initial_state(
        self,
        num_envs: int,
        *,
        device: torch.device | str = "cpu",
    ) -> Tensor:
        """Return an empty carry: nothing is threaded between steps."""
        # No layers and no width, as a feed-forward policy's carry.
        return torch.zeros(0, num_envs, 0, device=device)

    def forward_fused(
        self,
        observations: Tensor,
        state: Tensor,
        episode_start: Tensor | None,
        *,
        carry: Tensor | None = None,
        features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Score one step."""
        del episode_start, features
        return self(observations), state if carry is None else carry

    def forward_sequence(
        self,
        observations: Tensor,
        state: Tensor,
        episode_start: Tensor,
        *,
        actions: Tensor | None = None,
        features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Score a window; the auxiliary loss is the mean of the head's weight."""
        del episode_start, actions, features
        return self(observations), state, self.head.weight.float().mean()

    @override
    def forward(self, observations: Tensor) -> Tensor:
        return self.head(observations.to(self.dtype))


def test_the_model_slot_takes_any_policy_the_actor_and_learner_can_call() -> None:
    """A policy that is not a MinGRU, without a carry, trains through the pipeline."""
    config = _quick(tiny_train_step())
    config.model = _LinearPolicy.Config()
    step = _train_step(config)
    try:
        assert isinstance(step.model, _LinearPolicy)
        before = [p.detach().clone() for p in step.model.parameters()]
        result = step.train_step()
        after = list(step.model.parameters())
    finally:
        step.close()
    assert bool(torch.isfinite(result["model"]).all())
    assert not all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


class _FreshnessLearner:
    """PufferLib's windows, recording first whether the epoch's data is its weights'."""

    class Config(Fig["_FreshnessLearner"]):
        """Nothing to configure."""

    def __init__(self, config: Config) -> None:
        del config
        windows = AgentWindows.Config()
        windows.objective = TorchPPO.Config()
        windows.minibatch_size = 2
        self.windows = AgentWindows(windows)
        self.fresh: list[bool] = []
        self.begun: list[tuple[CraftaxTrainStep, int]] = []

    def prepare(self, config: CraftaxTrainStep.Config) -> None:
        """Place PufferLib's windows."""
        self.windows.prepare(config)

    def begin_epoch(self, step: CraftaxTrainStep, epoch: int) -> None:
        """Record the epoch."""
        self.begun.append((step, epoch))

    def loss(
        self,
        step: CraftaxTrainStep,
        rollout: LearnerRollout,
    ) -> tuple[Tensor, Tensor]:
        """Score as PufferLib's windows do."""
        return self.windows.loss(step, rollout)

    def state_dict(self) -> dict[str, Tensor]:
        """Return PufferLib's windows' state."""
        return self.windows.state_dict()

    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Restore PufferLib's windows' state."""
        self.windows.load_state_dict(state)

    def __call__(
        self,
        step: CraftaxTrainStep,
        rollout: LearnerRollout,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compare the rollout's values with the policy's now, then learn."""
        with torch.no_grad():
            decoded, _, _ = step.model.forward_sequence(
                rollout.observations,
                rollout.initial_states,
                rollout.terminals,
            )
        self.fresh.append(
            torch.allclose(decoded[..., -1], rollout.values, rtol=1e-5, atol=1e-6),
        )
        return self.windows(step, rollout)


@pytest.mark.parametrize(("num_slots", "fresh"), [(1, True), (2, False)])
def test_one_slot_learns_from_a_rollout_of_the_weights_it_updates(
    num_slots: int,
    fresh: bool,
) -> None:
    """One slot collects with the current weights; two learn one epoch stale.

    From the second epoch on, a prefetching pipeline's data is the previous
    weights'; a single slot's is always the weights the epoch starts from, and
    every epoch times its rollout.
    """
    config = _quick(tiny_train_step())
    config.model = _LinearPolicy.Config()
    config.learner = _FreshnessLearner.Config()
    # The fp32 policy's values, stored unrounded, so a fresh rollout's match it.
    config.rollout.dtype = torch.float32
    config.rollout.num_slots = num_slots
    step = _train_step(config)
    try:
        results = [step.train_step() for _ in range(3)]
        learner = step.learner
        assert isinstance(learner, _FreshnessLearner)
        assert learner.fresh == [True, fresh, fresh]
        assert learner.begun == [(step, epoch) for epoch in range(3)]
        assert len(step.rollout.slots) == num_slots
        horizon = config.rollout.horizon
        assert all(
            int(graph.draws[0]) == 3 * horizon for graph in step.rollout.graphs[0]
        )
        if num_slots == 1:
            assert step.ready == 0
            for result in results:
                assert "metrics" in result
                assert float(result["metrics"]["rollout_seconds"]) > 0.0
    finally:
        step.close()


def test_a_joint_minibatch_refuses_a_window_it_cannot_learn_from() -> None:
    """No context, no stored features, or a policy that ignores them: each is refused."""
    config = tiny_policy()
    rollout = LearnerRollout.from_time_major(
        *_rollout(config, agents=2, horizon=3),
        reward_scale=1.0,
        reward_clip=1.0,
        contexts=random_contexts(
            torch.tensor(((1, 2, 3), (1, 1, 2))),
            torch.tensor(((1, 1, 1), (0, 0, 0))).bool(),
            schema=small_schema(),
            slots=3,
            counts=torch.tensor((0, 1)),
            seed=7,
        ),
    )
    joint = JointWorldModel(
        tiny_model(small_schema(), global_layers=2),
        layers=2,
        replay=_small_bins().make(),
    )
    with pytest.raises(ValueError, match="stored context"):
        learn_joint_minibatch(
            config.make(),
            _objective(),
            replace(rollout, contexts=None),
            joint,
        )
    with pytest.raises(ValueError, match="none are stored"):
        learn_joint_minibatch(config.make(), _objective(), rollout, joint)
    stored = replace(rollout, features=torch.ones(2, 3, 36))
    with pytest.raises(ValueError, match="does not read the features"):
        learn_joint_minibatch(
            _LinearPolicy(_LinearPolicy.Config()),
            _objective(),
            stored,
            joint,
        )


def test_the_first_window_adds_the_auxiliary_loss_and_reports_its_metrics() -> None:
    """The auxiliary ingests the rollout, and its loss joins window 0's backward alone."""
    config = _quick(tiny_train_step(), envs=4)
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    imitation = windows.auxiliary = BranchImitation.Config()
    imitation.rows = 3
    step = _train_step(config)
    try:
        model = step.config.model
        assert isinstance(model, MinGRUPolicy.Config)
        rollout = LearnerRollout.from_time_major(
            *_rollout(model, agents=4, horizon=2),
            reward_scale=1.0,
            reward_clip=1.0,
        )
        rollout.action_mask.fill_(1)
        _, metrics = step.learner(step, rollout)
    finally:
        step.close()
    kept = int(rollout.branch_starts[:3].sum())
    assert kept > 0
    assert float(metrics["imitation/branches"]) == kept
    assert float(metrics["imitation/loss"]) > 0


def test_a_joint_learners_loss_refuses_a_rollout_without_contexts() -> None:
    step = _joint_step()
    try:
        model = step.config.model
        assert isinstance(model, MinGRUPolicy.Config)
        rollout = LearnerRollout.from_time_major(
            *_rollout(model, agents=2, horizon=step.config.rollout.horizon),
            reward_scale=1.0,
            reward_clip=1.0,
        )
        with pytest.raises(ValueError, match="stored context"):
            step.learner.loss(step, rollout)
    finally:
        step.close()


def test_a_trained_features_checkpoint_resolves_beneath_the_base_dir(
    tmp_path: Path,
) -> None:
    config = tiny_train_step()
    feature = config.feature = smoke_feature()
    weights = feature.weights = TrainedWeights.Config()
    weights.checkpoint = tmp_path.parent / "runs" / "wm.pt"
    config.base_dir = tmp_path
    final = config.copy_tree().finalize().feature
    assert isinstance(final, WorldModelFeature.Config)
    assert isinstance(final.weights, TrainedWeights.Config)
    assert final.weights.checkpoint == tmp_path / str(weights.checkpoint).lstrip("/")


def test_the_loops_batch_passes_through_and_eval_scores_as_train() -> None:
    step = _train_step()
    try:
        batch: dict[str, object] = {"tick": 3}
        assert step.preprocess_batch(batch) is batch
        evaluated = step.eval_loss()
        trained = step.train_loss()
        assert torch.equal(evaluated["model"], trained["model"])
        assert torch.equal(evaluated["loss"], trained["loss"])
    finally:
        step.close()


def test_call_eval_scores_observations_from_a_zero_carry() -> None:
    step = _train_step()
    try:
        observations = packed_observations(tiny_policy(), batch=3, seed=4)
        with torch.no_grad():
            decoded, _ = step.model.forward_fused(
                observations,
                step.model.initial_state(3),
                None,
            )
        positional = step.call_eval(observations)
        keyword = step.call_eval(observation=observations)
    finally:
        step.close()
    assert positional.shape == (3, ATN_DIM)
    assert torch.equal(positional, decoded[:, :-1])
    assert torch.equal(keyword, positional)


def test_waiting_with_no_rollout_in_flight_is_refused() -> None:
    step = _train_step()
    try:
        with pytest.raises(RuntimeError, match="no rollout is in flight"):
            step._rollout_finish()
    finally:
        step.close()


def test_the_step_refuses_a_horizon_that_is_not_positive() -> None:
    config = tiny_train_step()
    config.rollout.horizon = 0
    with pytest.raises(ValueError, match="horizon must be positive, not 0"):
        _check_recipe(config)


def test_a_slot_without_every_learner_input_yields_no_contexts() -> None:
    storage = Rollout(
        Rollout.Config(),
        policy=tiny_policy().make(),
        sampler=TorchPhiloxSampler.Config().make(),
        env=FakeEnv.make(num_envs=4, num_buffers=2, seed=0),
        device=torch.device("cpu"),
    )
    try:
        assert _stored_contexts(storage.slots[0]) is None
    finally:
        storage.close()


def test_the_defaults_are_pufferlibs_windows_and_the_triton_scan() -> None:
    config = CraftaxTrainStep.Config()
    assert isinstance(config.learner, AgentWindows.Config)
    assert isinstance(config.model, MinGRUPolicy.Config)
    assert isinstance(config.model.block.scan, TritonScan.Config)


def test_an_infinite_reward_clip_leaves_the_rewards_as_they_are() -> None:
    config = tiny_policy()
    buffers = _rollout(config, agents=4, horizon=5)
    rollout = LearnerRollout.from_time_major(
        *buffers,
        reward_scale=1.0,
        reward_clip=math.inf,
    )
    assert torch.equal(rollout.rewards, buffers[3].transpose(0, 1))
    assert rollout.rewards.abs().max() > 1


def test_the_default_schedule_is_primls_cosine_of_the_progress() -> None:
    schedule = CraftaxTrainStep.Config().schedule.make()
    assert schedule(0.5, step=0, total_steps=8) == 0.5
    assert schedule(0.5, step=4, total_steps=8) == pytest.approx(0.25)
    assert schedule(0.5, step=8, total_steps=8) == 0.0


def test_the_fp32_cosine_runs_from_the_fp32_base_to_the_minimum() -> None:
    base = 0.00472887093
    single = float(np.float32(base))
    assert cosine_annealing_fp32(base, 0.0, 0, 6662) == single
    # cos(pi / 2) is 6e-17, which fp32 rounds away: exactly half the base.
    assert cosine_annealing_fp32(base, 0.0, 3331, 6662) == single / 2
    assert cosine_annealing_fp32(base, 0.0, 6662, 6662) == 0.0
    assert [cosine_annealing_fp32(1.0, 0.25, step, 8) for step in (0, 4, 8)] == [
        1.0,
        0.625,
        0.25,
    ]


def test_the_fp32_cosine_is_not_the_default_schedule_rounded() -> None:
    # Over exp000's 6,662 epochs the two differ by an fp32 ulp at 2,836 of the
    # 6,663 boundaries (measured on macOS libm), the first at epoch 5.
    base = 0.00472887093
    standard = ProgressSchedule(ProgressSchedule.Config())
    ours = cosine_annealing_fp32(base, 0.0, 5, 6662)
    assert ours != float(np.float32(standard(base, step=5, total_steps=6662)))


def _half_rate(base: float, *, step: int, total_steps: int) -> float:
    """Return half the configured rate at every epoch: a schedule unlike the cosine."""
    del step, total_steps
    return base / 2


def test_the_tiny_steps_epoch_matches_its_golden(
    tmp_path: Path,
    regenerate_golden: bool,
) -> None:
    """The tiny step's epoch from portable seed-73 masters, frozen on every host.

    The whole pipeline in its torch forms: the boot rollout, the learner's
    window of every agent, Muon, and exp000's fp32 cosine at its base rate:
    the epoch's rate, mean losses and masters. One epoch of two-step rollouts,
    as host-agnostic numerics cost the pipeline 0.1 s an epoch on x86; the
    rollouts the epochs after it learn from are ``rollout_test``'s golden, and
    a resume and a reload are the tests above and below.
    """
    config = _quick(tiny_train_step(), horizon=2)
    config.train_budget_steps = 1
    with host_agnostic_pipeline():
        lines = _train_out(_from_portable_masters(config, tmp_path))
    assert_golden(
        test_file=__file__,
        name="train_step_tiny",
        lines=lines,
        regenerate=regenerate_golden,
    )


def test_a_checkpoint_loaded_into_a_step_that_moved_on_trains_as_it_did() -> None:
    """Epoch 1's checkpoint, loaded into the step after epoch 3: epoch 2 runs again.

    The load lands on a step whose optimizer state, slots, carries and
    environments have all moved on; the epoch after it must be epoch 2 as it
    ran: its losses, Muon's state, and the rollout it prefetched. On the GPU
    the load also drops captured learner epochs, which the GPU test below pins.
    """
    config = _quick(tiny_train_step())
    config.train_budget_steps = 4
    step = _train_step(config)
    try:
        step.train_step()
        saved = io.BytesIO()
        torch.save(step.state_dict(), saved)
        expected: list[Tensor] = [step.train_step()["model"]]
        expected += _masters_and_momentum(step)
        prefetched = step.ready
        # The third epoch learns from the second's rollout, so it is whole by now.
        step.train_step()
        expected += _slot(step, prefetched)
        step.load_state_dict(_read(saved))
        actual: list[Tensor] = [step.train_step()["model"]]
        actual += _masters_and_momentum(step)
    finally:
        step.close()
    actual += _slot(step, step.ready)
    assert len(actual) == len(expected)
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(ours, theirs), index


def test_captured_learner_epochs_train_as_the_eager_ones() -> None:
    """On an accelerator that captures: one eager warmup, each slot's next epoch captured.

    Every rollout waits on the device first; every epoch runs on the learner
    stream and waits for it alone. A capture records the epoch without
    training, and its replay trains, so the four epochs' losses and Muon's
    state are the eager run's bit for bit.
    """
    config = _four_epochs()
    config.accelerator = PartialConfig(_ScriptedAccelerator)
    step = _train_step(config)
    try:
        losses = [step.train_step()["model"] for _ in range(4)]
    finally:
        step.close()
    expected_losses, expected_state = _eager_four_epochs()
    actual = [*losses, *_masters_and_momentum(step)]
    expected = [*expected_losses, *expected_state]
    assert len(actual) == len(expected)
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(ours, theirs), index
    assert isinstance(step.accelerator, _ScriptedAccelerator)
    assert step.accelerator.events == [
        "wait device",
        "wait device",
        "enter",
        "synchronize stream",
        "wait device",
        "enter",
        "capture 0 into pool 1",
        "replay 0",
        "synchronize stream",
        "wait device",
        "enter",
        "capture 1 into pool 1",
        "replay 1",
        "synchronize stream",
        "enter",
        "replay 0",
        "synchronize stream",
    ]


def test_a_load_drops_the_captured_epochs_and_recaptures_in_a_new_pool() -> None:
    """Epoch 1's checkpoint, loaded after both slots captured: epochs 2 and 3 again.

    The load drops both graphs and releases their pool, then orders the learner
    stream after the device's; each slot's next epoch is captured anew into a
    new pool.
    """
    config = _four_epochs()
    config.accelerator = PartialConfig(_ScriptedAccelerator)
    step = _train_step(config)
    accelerated = step.accelerator
    assert isinstance(accelerated, _ScriptedAccelerator)
    try:
        step.train_step()
        saved = io.BytesIO()
        torch.save(step.state_dict(), saved)
        for _ in range(2):
            step.train_step()
        assert len(step._graphs) == 2
        accelerated.events.clear()
        step.load_state_dict(_read(saved))
        assert step._graphs == {}
        assert accelerated.events == ["release graphs", "follow device"]
        losses = [step.train_step()["model"] for _ in range(2)]
    finally:
        step.close()
    expected_losses, _ = _eager_four_epochs()
    for index, (ours, theirs) in enumerate(
        zip(losses, expected_losses[1:3], strict=True),
    ):
        assert torch.equal(ours, theirs), index
    assert accelerated.events == [
        "release graphs",
        "follow device",
        "wait device",
        "enter",
        "capture 2 into pool 2",
        "replay 2",
        "synchronize stream",
        "wait device",
        "enter",
        "capture 3 into pool 2",
        "replay 3",
        "synchronize stream",
    ]


def test_a_rollout_launches_after_the_step_waits_on_its_device() -> None:
    """The wait comes after the weight copies and before the launch.

    A wait that stops the step shows where it falls: the actor already holds
    the learner's weights, and no rollout is in flight.
    """
    config = _quick(tiny_train_step())
    config.accelerator = PartialConfig(StoppingAccelerator)
    step = _train_step(config)
    pairs = list(zip(step.actor.parameters(), step.model.parameters(), strict=True))
    try:
        assert not all(torch.equal(actor, learner) for actor, learner in pairs)
        with pytest.raises(WaitedError) as waited:
            step._boot()
        assert waited.value.device == step.device
        assert step._pending is None
        assert all(torch.equal(actor, learner) for actor, learner in pairs)
    finally:
        step.close()


def test_the_step_chooses_its_accelerator_from_its_device_by_default() -> None:
    assert CraftaxTrainStep.Config().accelerator == PartialConfig(accelerator)
    step = _train_step()
    try:
        assert isinstance(step.accelerator, HostAccelerator)
        assert step.accelerator.device == step.device
    finally:
        step.close()


def _four_epochs() -> CraftaxTrainStep.Config:
    config = _quick(tiny_train_step())
    config.env.num_envs = 2
    config.env.num_buffers = 1
    _one_world(config)
    model = config.model
    assert isinstance(model, MinGRUPolicy.Config)
    model.channels_hidden = 2
    model.num_layers = 1
    config.rollout.horizon = 1
    windows = config.learner
    assert isinstance(windows, AgentWindows.Config)
    windows.minibatch_size = 2
    config.train_budget_steps = 4
    return config


@cache
def _eager_four_epochs() -> tuple[list[Tensor], list[Tensor]]:
    """Return four eager epochs' losses, then Muon's masters and momentum after them."""
    step = _train_step(_four_epochs())
    try:
        losses = [step.train_step()["model"] for _ in range(4)]
    finally:
        step.close()
    return losses, _masters_and_momentum(step)


class _ScriptedReplay[T]:
    """A captured epoch that ran nothing: each replay runs it, as a graph's replay trains."""

    def __init__(self, events: list[str], index: int, run: Callable[[], T]) -> None:
        self.events = events
        self.index = index
        self.run = run

    def replay(self) -> T:
        self.events.append(f"replay {self.index}")
        return self.run()


class _ScriptedAccelerator(HostAccelerator):
    """An accelerator that captures, on the host, recording its calls in one event list."""

    captures = True

    def __init__(self, device: torch.device) -> None:
        super().__init__(device)
        self.events: list[str] = []
        self.graphs = 0
        self.pool = 1

    @override
    def synchronize(self) -> None:
        self.events.append("wait device")

    @override
    def stream(self) -> DeviceContext:
        self.events.append("enter")
        return nullcontext()

    @override
    def synchronize_stream(self) -> None:
        self.events.append("synchronize stream")

    @override
    def follow_device(self) -> None:
        self.events.append("follow device")

    @override
    def capture[T](self, run: Callable[[], T]) -> Replay[T]:
        self.events.append(f"capture {self.graphs} into pool {self.pool}")
        self.graphs += 1
        return _ScriptedReplay(self.events, self.graphs - 1, run)

    @override
    def release_graphs(self) -> None:
        self.events.append("release graphs")
        self.pool += 1


@pytest.mark.gpu_triton
def test_a_checkpoint_loaded_after_the_capture_trains_as_the_uninterrupted_run(
    tmp_path: Path,
) -> None:
    """Epoch 2's checkpoint, loaded into the step that went on to epoch 4, then 3 and 4.

    exp000's step at test size from portable seed-73 masters, whose epochs the
    craftax parity golden holds against PufferLib. By epoch 4 both slots'
    learner epochs are captured graphs, and the load puts new tensors in the
    optimizer's state; epochs 3 and 4 must still be the uninterrupted run's.
    """
    require_cuda()
    uninterrupted = _train_out(_from_portable_masters(tiny_exp000_step(), tmp_path))
    step = _from_portable_masters(tiny_exp000_step(), tmp_path)
    lines = _reloaded_epochs(step, tmp_path / "checkpoint.pt")
    assert lines == [line for line in uninterrupted if int(line.split()[1]) > 2]


@pytest.fixture
def exp009_step() -> Generator[CraftaxTrainStep]:
    """Own the fresh-world pipeline's initialization and worker lifetime."""
    config = _quick(tiny_exp009_step(), horizon=2)
    config.train_budget_steps = 1
    with host_agnostic_pipeline():
        step = _train_step(config)
        try:
            yield step
        finally:
            step.close()


def test_exp009s_epoch_matches_its_golden(
    exp009_step: CraftaxTrainStep,
    regenerate_golden: bool,
) -> None:
    """exp009 at test size from the policy's own init under torch seed 0, frozen.

    From scratch, so the golden moves with the init's draws: their order,
    their distributions, or torch's generator. The env plays exp009's rules
    in fresh worlds and writes the dense symbolic view. One epoch of two-step
    rollouts, as the tiny step's golden above.
    """
    lines = ["# from-scratch: the policy's own init under torch seed 0"]
    lines += _epochs(exp009_step)
    assert_golden(
        test_file=__file__,
        name="train_step_exp009_tiny",
        lines=lines,
        regenerate=regenerate_golden,
    )


def _from_portable_masters(
    config: CraftaxTrainStep.Config,
    tmp_path: Path,
) -> CraftaxTrainStep:
    """Build ``config``'s step, started from portable seed-73 masters."""
    assert isinstance(config.model, MinGRUPolicy.Config)
    config.checkpoint = str(
        portable_checkpoint(config.model, tmp_path / "masters.pt", seed=73),
    )
    return _train_step(config)


def _train_out(step: CraftaxTrainStep) -> list[str]:
    """Train to the budget and close; digest each epoch."""
    try:
        return _epochs(step)
    finally:
        step.close()


def _reloaded_epochs(step: CraftaxTrainStep, checkpoint: Path) -> list[str]:
    """Train 2 epochs, save, train to the budget, load the save, train again; close."""
    try:
        for _ in range(2):
            step.train_step()
        torch.save(step.state_dict(), checkpoint)
        while step.global_step < step.total_steps:
            step.train_step()
        step.load_state_dict(
            cast(dict[str, object], torch.load(checkpoint, weights_only=True)),
        )
        return _epochs(step)
    finally:
        step.close()


def _epochs(step: CraftaxTrainStep) -> list[str]:
    """Train to the budget; digest each epoch."""
    lines: list[str] = []
    while step.global_step < step.total_steps:
        lines += _epoch_entries(step, step.train_step())
    return lines


def _epoch_entries(step: CraftaxTrainStep, result: TrainStepOutput) -> list[str]:
    """Digest one epoch: its rate, its mean loss terms, then every master."""
    prefix = f"epoch {step.global_step:04d}"
    metrics = result.get("metrics", {})
    lines = [f"{prefix} learning_rate {fp32(metrics['learning_rate'])}"]
    lines += [
        f"{prefix} {name} {fp32(value)}"
        for name, value in zip(TorchPPO.Config.LOSS_NAMES, result["model"], strict=True)
    ]
    return lines + [
        f"{prefix} master {name} {digest(value)}"
        for name, value in optimizer_state(
            step.model,
            step.optimizer,
            "master_weight",
        ).items()
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
