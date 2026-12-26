"""Check play sessions: marked token streams, overrides, branches, save and reload."""

from pathlib import Path
from typing import cast

import dataclasses
import functools
import pickle

from torch import Tensor

import pytest
import torch

from priml.baselines.craftax.world_model.engine import Control, Decision, Engine
from priml.baselines.craftax.world_model.session import Mark, Session, Stream
from priml.baselines.craftax.world_model.testing import (
    random_segment,
    row_zero_done,
    small_schema,
    tiny_model,
)


def _engine(*, rows: int = 1, seed: int = 0) -> Engine:
    """Return a small engine over the tiny model."""
    model = tiny_model(small_schema())
    return Engine(
        model,
        rows=rows,
        t_max=16,
        generator=torch.Generator().manual_seed(seed),
    )


def test_new_session_generates_first_frame_then_acts() -> None:
    session = Session(_engine(), row=0)
    session.prefill()
    first = session.stream()
    assert first.starts_episode
    assert first.cells.shape == (1, 3, 8)
    assert bool((first.frame_marks == Mark.MODEL).all())
    assert first.action.shape == (0,)
    assert first.decision_marks.shape == first.decision_logp.shape == (0, 3)
    _assert_stored_types(first)
    turn = session.act(5)
    stream = session.stream()
    _assert_stored_types(stream)
    assert stream.cells.shape[0] == 2
    assert int(stream.action[0]) == 5
    assert stream.decision_marks[0].tolist() == [Mark.FORCED, Mark.MODEL, Mark.MODEL]
    assert int(stream.reward[0]) == int(turn.reward)
    assert bool(stream.done[0]) == bool(turn.done)
    assert torch.equal(stream.cells[1].long(), turn.cells)
    assert bool((stream.decision_logp[0] <= 0).all())
    assert bool((stream.frame_logp[1] < 0).all())


def test_a_decision_records_the_heads_log_probabilities_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The action's, then the reward's and done's: the job's first two slots."""
    engine = _engine()
    session = Session(engine, row=0)
    session.prefill()
    decisions: list[Decision] = []

    def decide(control: Control) -> Decision:
        decisions.append(Engine.decide(engine, control))
        return decisions[-1]

    monkeypatch.setattr(engine, "decide", decide)
    session.autoplay(1)
    (decision,) = decisions
    assert torch.equal(
        session.stream().decision_logp[0],
        torch.cat([decision.action_logp[:1], decision.job.logp[0, :2]]),
    )
    assert len(session.stream().decision_logp[0].unique()) == 3


def test_override_changes_the_frame_the_model_encodes_and_marks_it() -> None:
    session = Session(_engine(rows=2), row=0)
    session.prefill()
    other = session.engine.state.cells[1].clone()
    session.override(4, 7)
    session.override(small_schema().cell_slots, 6)
    session.override(1, [5, 1, 1, 0, 0, 0, 0, 0])
    stream = session.stream()
    engine = session.engine
    _assert_stored_types(stream)
    assert torch.equal(engine.state.cells[1], other)
    assert int(stream.aux[0, 0]) == int(engine.state.aux[0, 0]) == 6
    assert int(stream.aux[0, 1]) == 7
    assert int(engine.state.aux[0, 1]) == 7
    assert stream.cells[0, 1].tolist() == [5, 1, 1, 0, 0, 0, 0, 0]
    assert engine.state.cells[0, 1].tolist() == [5, 1, 1, 0, 0, 0, 0, 0]
    marks, logp = stream.frame_marks[0], stream.frame_logp[0]
    assert (int(marks[4]), int(marks[1])) == (Mark.OVERRIDE, Mark.OVERRIDE)
    assert int(marks[0]) == Mark.MODEL
    assert (float(logp[4]), float(logp[1])) == (0.0, 0.0)
    assert float(logp[0]) < 0


def test_policy_autoplay_reads_the_current_overridden_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The policy reads each decision's current frame, overrides in, decoded.

    Over the cut schema, which the codec cannot decode, so a stand-in decoder
    flattens the frame (``codec_test`` checks the codec): the full schema's 152
    slots a frame, each sampled in turn, took 0.66 s on x86.
    """
    monkeypatch.setattr(
        "priml.baselines.craftax.world_model.session.decode",
        _flattened,
    )
    session = Session(_engine(seed=4), row=0)
    session.prefill()
    session.override(small_schema().cell_slots + 2, 7)
    seen: list[Tensor] = []

    def policy(observation: Tensor) -> Tensor:
        seen.append(observation)
        return torch.tensor([6])

    session.autoplay(2, policy=policy)
    stream = session.stream()
    assert int(stream.aux[0, 2]) == 7
    assert len(seen) == 2
    for step, observation in enumerate(seen):
        assert torch.equal(
            observation,
            _flattened(stream.cells[step, None], stream.aux[step, None]),
        )
    assert stream.action.tolist() == [6, 6]
    assert bool((stream.decision_marks[:, 0] == Mark.FORCED).all())


def test_autoplay_marks_model_actions() -> None:
    session = Session(_engine(), row=0)
    session.prefill()
    session.autoplay(3)
    stream = session.stream()
    assert stream.action.shape == (3,)
    assert bool((stream.decision_marks[:, 0] == Mark.MODEL).all())
    assert stream.cells.shape[0] == 4


def test_prefill_from_archived_segment_marks_data() -> None:
    segment = random_segment(small_schema(), 2, seed=1)
    session = Session(_engine(), row=0)
    session.prefill(segment)
    stream = session.stream()
    assert torch.equal(stream.cells, segment.cells)
    assert torch.equal(stream.action, segment.actions)
    assert bool((stream.frame_marks == Mark.DATA).all())
    assert bool((stream.decision_marks == Mark.DATA).all())
    assert torch.equal(session.engine.state.cells[0], segment.cells[-1].long())
    assert int(session.engine.state.length[0]) == 5


def test_a_segment_of_wide_integers_is_stored_narrow() -> None:
    segment = random_segment(small_schema(), 2, seed=1)
    session = Session(_engine(), row=0)
    session.prefill(
        dataclasses.replace(
            segment,
            cells=segment.cells.long(),
            aux=segment.aux.long(),
            actions=segment.actions.long(),
            reward=segment.reward.long(),
        ),
    )
    stream = session.stream()
    _assert_stored_types(stream)
    slots = small_schema().frame_slots
    assert stream.frame_marks.shape == stream.frame_logp.shape == (3, slots)
    assert stream.decision_marks.shape == stream.decision_logp.shape == (2, 3)
    assert not stream.frame_logp.any()
    assert not stream.decision_logp.any()


def test_a_segment_from_mid_episode_has_no_start_position() -> None:
    session = Session(_engine(), row=0)
    session.prefill(random_segment(small_schema(), 2, seed=1, starts=False))
    assert int(session.engine.state.length[0]) == 2 * 2


def test_a_stream_whose_records_disagree_in_length_is_refused() -> None:
    session = Session(_engine(), row=0)
    session.prefill(random_segment(small_schema(), 2, seed=1))
    stream = session.stream()
    for damaged in (
        dataclasses.replace(stream, frame_marks=stream.frame_marks[:-1]),
        dataclasses.replace(stream, decision_marks=stream.decision_marks[:-1]),
    ):
        with pytest.raises(ValueError, match="shorter than"):
            session.prefill(damaged)


@pytest.mark.parametrize("last_end", [0, 1])
def test_prefill_from_a_stream_restarts_after_its_last_episode_end(
    last_end: int,
) -> None:
    session = Session(_engine(), row=0)
    session.prefill(random_segment(small_schema(), 4, seed=3, starts=False))
    stream = dataclasses.replace(session.stream(), done=torch.arange(4) == last_end)
    reloaded = Session(_engine(), row=0)
    reloaded.prefill(stream)
    state = reloaded.engine.state
    decisions = 3 - last_end
    assert int(state.length[0]) == 1 + 2 * decisions
    assert int(state.count[0]) == decisions
    assert torch.equal(state.cells[0], stream.cells[-1].long())
    assert not reloaded.stream().starts_episode


def test_saved_session_reloads_to_identical_tokens(tmp_path: Path) -> None:
    session = Session(_engine(seed=2), row=0)
    session.prefill()
    session.act(3)
    session.override(0, 2)
    session.autoplay(2)
    session.stream().save(tmp_path / "session.pt")
    saved = cast(dict[str, object], torch.load(tmp_path / "session.pt"))
    assert saved.keys() == {field.name for field in dataclasses.fields(Stream)}
    assert all(isinstance(value, Tensor) for value in saved.values())
    loaded = Stream.load(tmp_path / "session.pt")
    assert bool(loaded.done.any())
    for field in dataclasses.fields(loaded):
        assert torch.equal(
            torch.as_tensor(getattr(loaded, field.name)),
            torch.as_tensor(getattr(session.stream(), field.name)),
        ), field.name
    reloaded = Session(_engine(), row=0)
    reloaded.prefill(loaded)
    assert torch.equal(reloaded.engine.state.cells, session.engine.state.cells)
    assert torch.equal(reloaded.engine.state.length, session.engine.state.length)
    session.engine.generator.manual_seed(9)
    reloaded.engine.generator.manual_seed(9)
    original, again = session.act(1), reloaded.act(1)
    assert torch.equal(original.cells, again.cells)
    assert torch.equal(original.aux, again.aux)
    torch.testing.assert_close(
        session.stream().decision_logp[-1],
        reloaded.stream().decision_logp[-1],
    )


def test_a_file_holding_code_is_not_loaded(tmp_path: Path) -> None:
    torch.save({"starts_episode": Path("unpickled")}, tmp_path / "session.pt")
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        Stream.load(tmp_path / "session.pt")


def test_one_rows_episode_ends_leave_another_sessions_samples_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streams: list[Stream] = []
    for done in (False, True):
        engine = _engine(rows=2, seed=5)
        first = Session(engine, row=0)
        first.prefill()
        second = first.branch(1)
        monkeypatch.setattr(
            engine,
            "control",
            functools.partial(row_zero_done, engine.control, done=done),
        )
        for _ in range(2):
            assert bool(first.act(1).done) is done
            second.act(2)
        assert first.stream().done.tolist() == [done] * 2
        streams.append(second.stream())
    for field in dataclasses.fields(Stream):
        one, two = (torch.as_tensor(getattr(stream, field.name)) for stream in streams)
        assert torch.equal(one, two), field.name


def test_branch_copies_the_row_and_its_stream() -> None:
    session = Session(_engine(rows=3), row=0)
    session.prefill()
    session.act(2)
    branch = session.branch(1)
    state = session.engine.state
    length = int(state.length[0])
    assert state.length.tolist() == [length, length, 0]
    assert torch.equal(state.keys[:, 1, :length], state.keys[:, 0, :length])
    assert torch.equal(state.cells[1], state.cells[0])
    assert torch.equal(branch.stream().cells, session.stream().cells)
    branch.act(4)
    assert branch.stream().action.tolist()[-1] == 4
    assert session.stream().action.shape == (1,)
    assert int(state.length[0]) == length


def _assert_stored_types(stream: Stream) -> None:
    """Check each tensor of ``stream`` has the type ``Stream`` documents."""
    assert {
        field.name: cast(Tensor, getattr(stream, field.name)).dtype
        for field in dataclasses.fields(stream)
        if field.name != "starts_episode"
    } == {
        "cells": torch.uint8,
        "aux": torch.int16,
        "frame_marks": torch.uint8,
        "frame_logp": torch.float32,
        "action": torch.uint8,
        "reward": torch.int16,
        "done": torch.bool,
        "decision_marks": torch.uint8,
        "decision_logp": torch.float32,
    }


def _flattened(cells: Tensor, aux: Tensor) -> Tensor:
    """Stand in for the codec's ``decode``: each row's cell and aux tokens, as floats."""
    return torch.cat([cells.flatten(1), aux], dim=-1).float()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
