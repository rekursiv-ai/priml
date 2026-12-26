"""Check batched generated episodes and the invalid-cell rule."""

from collections.abc import Callable
from typing import cast

import dataclasses
import functools

from torch import Tensor

import pytest
import torch

from priml.baselines.craftax.world_model.dream import Rollout, dream, invalid_cells
from priml.baselines.craftax.world_model.engine import (
    Control,
    Decision,
    Engine,
    Prefix,
    StartResult,
)
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts.engine_checks import segment_prefix
from priml.baselines.craftax.world_model.testing import (
    random_segment,
    row_zero_done,
    small_schema,
    tiny_model,
)


def test_dream_from_start_records_every_frame_and_decision() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator().manual_seed(0),
    )
    rollout = dream(engine, decisions=3)
    assert rollout.cells.shape == (2, 4, 3, 8)
    assert rollout.aux.shape == (2, 4, 4)
    assert rollout.action.shape == rollout.reward.shape == rollout.done.shape == (2, 3)
    assert bool(rollout.starts[:, 0].all())
    assert torch.equal(rollout.starts[:, 1:], rollout.done)
    assert bool(rollout.done.any())
    for logp in (rollout.action_logp, rollout.reward_logp, rollout.done_logp):
        assert bool((logp <= 0).all())
    assert bool((rollout.frame_logp < 0).all())
    assert rollout.invalid.shape == (2, 4, 3)


def test_a_rollout_holds_what_each_decision_generated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=3,
        t_max=16,
        generator=torch.Generator().manual_seed(0),
    )
    decisions: list[Decision] = []
    decide = functools.partial(_kept, engine.decide, decisions)
    monkeypatch.setattr(engine, "decide", decide)
    rollout = dream(engine, decisions=4)
    for t, decision in enumerate(decisions):
        outcome = engine.outcome(decision.job.tokens)
        assert torch.equal(rollout.action[:, t].long(), decision.action)
        assert torch.equal(rollout.reward[:, t].long(), outcome.reward)
        assert torch.equal(rollout.done[:, t], outcome.done)
        assert torch.equal(rollout.action_logp[:, t], decision.action_logp)
        assert torch.equal(rollout.reward_logp[:, t], decision.job.logp[:, 0])
        assert torch.equal(rollout.done_logp[:, t], decision.job.logp[:, 1])


def test_a_rollouts_frames_are_its_starts_and_else_its_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=3,
        t_max=16,
        generator=torch.Generator().manual_seed(0),
    )
    decisions: list[Decision] = []
    starts: list[StartResult] = []
    decide = functools.partial(_kept, engine.decide, decisions)
    monkeypatch.setattr(engine, "decide", decide)
    for name, step in (("start", engine.start), ("skip_start", engine.skip_start)):
        monkeypatch.setattr(engine, name, functools.partial(_kept, step, starts))
    rollout = dream(engine, decisions=4)
    assert torch.equal(rollout.frame_logp[:, 0], starts[0].job.logp[:, 2:])
    for t, (decision, begun) in enumerate(
        zip(decisions, starts[1:], strict=True),
        start=1,
    ):
        for row, began in enumerate(begun.started):
            job = begun.job if began else decision.job
            frame = engine.outcome(job.tokens)
            assert torch.equal(rollout.frame_logp[row, t], job.logp[row, 2:])
            assert torch.equal(rollout.cells[row, t].long(), frame.cells[row])
            assert torch.equal(rollout.aux[row, t].long(), frame.aux[row])


def _kept[T](step: Callable[[Control], T], results: list[T], control: Control) -> T:
    """Run ``step``, keeping its result."""
    results.append(step(control))
    return results[-1]


def test_a_rollout_moves_every_tensor_to_the_cpu() -> None:
    fields = [f.name for f in dataclasses.fields(Rollout)]
    rollout = Rollout(
        **{name: torch.full((2, 3), i, device="meta") for i, name in enumerate(fields)},
    )
    with pytest.raises(NotImplementedError):
        rollout.cpu()
    rollout = dataclasses.replace(
        rollout,
        **{name: torch.full((2, 3), i) for i, name in enumerate(fields)},
    )
    moved = rollout.cpu()
    for i, name in enumerate(fields):
        assert torch.equal(cast("Tensor", getattr(moved, name)), torch.full((2, 3), i))


def test_dream_from_per_row_prefixes_follows_recorded_actions() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    prefixes = [
        segment_prefix(random_segment(schema, 3, seed=1)),
        None,
        segment_prefix(random_segment(schema, 1, seed=2, starts=False)),
    ]
    engine = Engine(model, rows=3, t_max=16, generator=torch.Generator().manual_seed(1))
    actions = torch.tensor([[1, 2], [4, 5], [7, 8]])
    rollout = dream(engine, decisions=2, prefixes=prefixes, actions=actions)
    assert torch.equal(rollout.action.long(), actions)
    assert rollout.starts[:, 0].tolist() == [False, True, False]
    assert bool((rollout.frame_logp[1, 0] < 0).all())
    for row, prefix in enumerate(prefixes):
        if prefix is None:
            continue
        assert torch.equal(rollout.cells[row, 0], prefix.cells[0, -1])
        assert bool((rollout.frame_logp[row, 0] == 0).all())
        alone = Engine(model, rows=1, t_max=16, generator=torch.Generator())
        alone.prefill(torch.tensor([0]), prefix)
        control = alone.control()
        control.action_forced.fill_(value=True)
        control.action.fill_(int(actions[row, 0]))
        torch.testing.assert_close(
            rollout.action_logp[row, 0],
            alone.decide(control).action_logp[0],
        )


def test_dream_runs_a_start_job_only_after_an_episode_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=1,
        t_max=16,
        generator=torch.Generator().manual_seed(3),
    )
    calls: list[Tensor] = []
    start = engine.start

    def spy(control: Control) -> StartResult:
        calls.append(engine.state.needs_start.clone())
        return start(control)

    monkeypatch.setattr(engine, "start", spy)
    rollout = dream(engine, decisions=3)
    ended = int(rollout.done[0].sum())
    assert 0 < ended < 3
    assert len(calls) == 1 + ended
    assert all(bool(needs.all()) for needs in calls)
    assert torch.equal(rollout.starts[:, 1:], rollout.done)
    assert bool((rollout.frame_logp < 0).all())


def test_dream_rows_do_not_depend_on_another_rows_episode_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_model(small_schema())
    rollouts: list[Rollout] = []
    for done in (False, True):
        engine = Engine(
            model,
            rows=2,
            t_max=16,
            generator=torch.Generator().manual_seed(7),
        )
        monkeypatch.setattr(
            engine,
            "control",
            functools.partial(row_zero_done, engine.control, done=done),
        )
        rollouts.append(dream(engine, decisions=2))
    assert rollouts[0].done[0].tolist() == [False] * 2
    assert rollouts[1].done[0].tolist() == [True] * 2
    for field in dataclasses.fields(Rollout):
        one, two = (
            cast("torch.Tensor", getattr(rollout, field.name))[1]
            for rollout in rollouts
        )
        assert torch.equal(one, two), field.name


def test_dream_rejects_a_prefix_list_of_the_wrong_length() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator(),
    )
    with pytest.raises(ValueError, match="one per row"):
        dream(engine, decisions=1, prefixes=[None])


def test_dream_rejects_no_decisions() -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator(),
    )
    with pytest.raises(ValueError, match="must be positive"):
        dream(engine, decisions=0)


def test_dream_reprefills_a_full_row_from_its_recorded_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=1,
        t_max=8,
        generator=torch.Generator().manual_seed(6),
    )
    prefix = segment_prefix(random_segment(schema, 3, seed=4, starts=False))
    calls: list[tuple[int, Prefix]] = []
    prefill = engine.prefill

    def spy(rows: Tensor, kept: Prefix) -> None:
        calls.append((int(engine.state.count[rows[0]]), kept))
        prefill(rows, kept)

    monkeypatch.setattr(engine, "prefill", spy)
    rollout = dream(engine, decisions=2, prefixes=[prefix])
    assert not bool(rollout.done[0, 0])
    assert len(calls) == 2
    count, kept = calls[1]
    cells = torch.cat([prefix.cells[0, :-1], rollout.cells[0]])
    aux = torch.cat([prefix.aux[0, :-1], rollout.aux[0]])
    actions = torch.cat([prefix.actions[0], rollout.action[0]])
    keep = 8 // 4
    assert torch.equal(kept.cells[0], cells[count - keep : count + 1].long())
    assert torch.equal(kept.aux[0], aux[count - keep : count + 1].long())
    assert torch.equal(kept.actions[0], actions[count - keep : count])


def test_a_dream_longer_than_its_window_never_runs_a_row_past_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = Engine(
        tiny_model(small_schema()),
        rows=1,
        t_max=8,
        generator=torch.Generator().manual_seed(0),
    )
    unending = functools.partial(row_zero_done, engine.control, done=False)
    monkeypatch.setattr(engine, "control", unending)
    lengths: list[int] = []
    decide = engine.decide

    def noting(control: Control) -> Decision:
        decision = decide(control)
        lengths.append(int(engine.state.length[0]))
        return decision

    monkeypatch.setattr(engine, "decide", noting)
    dream(engine, decisions=9)
    assert max(lengths) == 8


def test_dream_feeds_a_policy_decoded_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy reads each decision's current frames, decoded; its actions are taken.

    Over the cut schema, which the codec cannot decode, so a stand-in decoder
    flattens each frame (``codec_test`` checks the codec): the full schema's 152
    slots a frame, each sampled in turn, took 0.73 s on x86.
    """
    monkeypatch.setattr("priml.baselines.craftax.world_model.dream.decode", _flattened)
    engine = Engine(
        tiny_model(small_schema()),
        rows=2,
        t_max=8,
        generator=torch.Generator().manual_seed(2),
    )
    seen: list[Tensor] = []

    def policy(observation: Tensor) -> Tensor:
        seen.append(observation)
        return torch.tensor([7, 9])

    rollout = dream(engine, decisions=2, actions=policy)
    assert len(seen) == 2
    for step, observation in enumerate(seen):
        expected = _flattened(rollout.cells[:, step], rollout.aux[:, step])
        assert torch.equal(observation, expected)
    assert rollout.action.tolist() == [[7, 7], [9, 9]]


def test_invalid_cells_flag_what_no_observation_holds() -> None:
    schema = craftax_schema()
    cells = torch.tensor(
        [
            [2, 1, 1, 0, 0, 0, 0, 0],  # Visible grass.
            [0, 0, 0, 0, 0, 0, 0, 0],  # Unseen.
            [0, 0, 0, 0, 3, 0, 0, 0],  # Unseen, yet a passive mob.
            [2, 1, 1, 1, 1, 0, 0, 0],  # Melee and passive in one cell.
            [2, 1, 1, 0, 0, 2, 4, 5],  # Ranged mob plus projectiles.
        ],
    )
    assert invalid_cells(cells, schema=schema).tolist() == [
        False,
        False,
        True,
        True,
        False,
    ]


def _flattened(cells: Tensor, aux: Tensor) -> Tensor:
    """Stand in for the codec's ``decode``: each row's cell and aux tokens, as floats."""
    return torch.cat([cells.flatten(1), aux], dim=-1).float()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
