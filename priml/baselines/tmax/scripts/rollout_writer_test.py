"""Tests for exactly-once rollout persistence and crash recovery."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, override

import hashlib
import json

from treekle import json_loads

import numpy as np
import pytest
import torch

from priml.baselines.tmax.scripts import rollout_writer
from priml.baselines.tmax.scripts.rollout_writer import RolloutWriter


if TYPE_CHECKING:
    from pathlib import Path


def _records(step: int, count: int = 2) -> list[dict[str, object]]:
    return [{"step": step, "sample_idx": index} for index in range(count)]


def _shard(tmp_path: Path, index: int = 0) -> Path:
    return tmp_path / f"mock_rollouts_{index:06d}.jsonl"


def _marker(tmp_path: Path, step: int) -> Path:
    return tmp_path / f"mock_live_step_{step:08d}.json"


def _intent(tmp_path: Path, step: int) -> Path:
    return tmp_path / f"mock_live_step_{step:08d}.pending.json"


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


# -- loading ------------------------------------------------------------------


def test_blank_lines_in_a_shard_are_record_boundaries(tmp_path: Path) -> None:
    _shard(tmp_path).write_text(
        '\n{"step": 0, "sample_idx": 0}\n\n{"step": 0, "sample_idx": 1}\n',
        encoding="utf-8",
    )
    assert RolloutWriter(tmp_path, "mock").completed_steps(2) == {0}


def test_a_run_name_holding_glob_characters_still_resumes(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock[1]")
    writer.write_live(0, _records(0), prompt_loader_state_after={})
    resumed = RolloutWriter(tmp_path, "mock[1]")
    assert resumed.completed_steps(2) == {0}
    assert resumed.committed_live_steps(2) == {0}


def test_an_intent_may_start_after_a_blank_line(tmp_path: Path) -> None:
    _shard(tmp_path).write_text("\n", encoding="utf-8")
    _write_json(
        _intent(tmp_path, 0),
        {"version": 1, "step": 0, "shard": _shard(tmp_path).name, "byte_offset": 1},
    )
    writer = RolloutWriter(tmp_path, "mock")
    assert writer.recover_uncommitted_live_tail(0, 2) == {0}


@pytest.mark.parametrize("line", ["not json", "[]"])
def test_invalid_json_before_the_tail_is_corruption(tmp_path: Path, line: str) -> None:
    _shard(tmp_path).write_text(
        f'{{"step": 0, "sample_idx": 0}}\n{line}\n{{"step": 0, "sample_idx": 1}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="before the recoverable tail"):
        RolloutWriter(tmp_path, "mock")


def test_a_complete_final_record_without_a_newline_is_a_torn_tail(
    tmp_path: Path,
) -> None:
    _shard(tmp_path).write_text(
        '{"step": 0, "sample_idx": 0}\n{"step": 0, "sample_idx": 1}',
        encoding="utf-8",
    )
    writer = RolloutWriter(tmp_path, "mock")
    with pytest.raises(ValueError, match="interrupted final record"):
        writer.completed_steps(2)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not json", "Invalid live rollout commit marker"),
        ([], "Invalid live rollout commit marker"),
        ({"version": 1}, "Invalid live rollout commit marker"),
        ({"version": 2, "step": 3}, "unsupported version"),
        ({"version": 1, "step": 4}, "filename/step mismatch"),
    ],
)
def test_malformed_commit_markers_are_refused(
    tmp_path: Path,
    payload: object,
    match: str,
) -> None:
    path = _marker(tmp_path, 3)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        _write_json(path, payload)
    with pytest.raises(ValueError, match=match):
        RolloutWriter(tmp_path, "mock")


def test_a_second_marker_for_one_step_is_refused(tmp_path: Path) -> None:
    _write_json(_marker(tmp_path, 3), {"version": 1, "step": 3})
    _write_json(tmp_path / "mock_live_step_3.json", {"version": 1, "step": 3})
    with pytest.raises(ValueError, match="filename/step mismatch"):
        RolloutWriter(tmp_path, "mock")


def test_marker_loading_checks_duplicates_by_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    _write_json(_marker(tmp_path, 3), {"version": 1, "step": 3})
    writer._markers[3] = dict[str, object]()
    monkeypatch.setattr(writer, "_reset_index", lambda: None)
    with pytest.raises(ValueError, match="Duplicate live rollout marker"):
        writer._load_markers()


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        [],
        {"version": 1, "step": 1, "shard": "mock_rollouts_000000.jsonl"},
        {"version": 1, "step": 1, "shard": "other.jsonl", "byte_offset": 0},
        {
            "version": 1,
            "step": 2,
            "shard": "mock_rollouts_000000.jsonl",
            "byte_offset": 0,
        },
        {
            "version": 1,
            "step": 1,
            "shard": "elsewhere/mock_rollouts_000000.jsonl",
            "byte_offset": 0,
        },
        {
            "version": 1,
            "step": 1,
            "shard": "mock_rollouts_000000.txt",
            "byte_offset": 0,
        },
        {
            "version": 1,
            "step": 1,
            "shard": "mock_rollouts_000000.jsonl",
            "byte_offset": -1,
        },
        {
            "version": 1,
            "step": 1,
            "shard": "mock_rollouts_000000.jsonl",
            "byte_offset": 5,
        },
        {
            "version": 2,
            "step": 1,
            "shard": "mock_rollouts_000000.jsonl",
            "byte_offset": 0,
        },
    ],
)
def test_malformed_write_intents_are_refused(tmp_path: Path, payload: object) -> None:
    path = _intent(tmp_path, 1)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        _write_json(path, payload)
    with pytest.raises(ValueError, match="Invalid live rollout write intent"):
        RolloutWriter(tmp_path, "mock")


@pytest.mark.parametrize("past_end", [-1, 1])
def test_an_intent_offset_off_a_record_boundary_is_refused(
    tmp_path: Path,
    past_end: int,
) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0, 1))
    size = _shard(tmp_path).stat().st_size
    _write_json(
        _intent(tmp_path, 1),
        {
            "version": 1,
            "step": 1,
            "shard": _shard(tmp_path).name,
            "byte_offset": size + past_end,
        },
    )
    with pytest.raises(ValueError, match="Invalid live rollout write intent"):
        RolloutWriter(tmp_path, "mock")


def test_intent_loading_checks_duplicates_by_step(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    _write_json(
        _intent(tmp_path, 1),
        {"version": 1, "step": 1, "shard": _shard(tmp_path).name, "byte_offset": 0},
    )
    writer._pending[1] = dict[str, object]()
    with pytest.raises(ValueError, match="Duplicate live rollout write intent"):
        writer._load_intents()


def test_a_record_staged_twice_is_corruption(tmp_path: Path) -> None:
    line = '{"step": 3, "sample_idx": 1}\n'
    _shard(tmp_path).write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError, match=r"Duplicate .* at step 3 sample 1 in"):
        RolloutWriter(tmp_path, "mock")


def test_incomplete_steps_name_the_partial_updates(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(3, _records(3, 1))
    writer.write(4, _records(4))
    for view in (writer, RolloutWriter(tmp_path, "mock")):
        assert view.incomplete_steps(2) == {3}
        assert view.completed_steps(2) == {4}


def test_incomplete_steps_refuse_an_interrupted_final_record(tmp_path: Path) -> None:
    _shard(tmp_path).write_text('{"step": 0, "sample_idx": 0', encoding="utf-8")
    with pytest.raises(ValueError, match="interrupted final record"):
        RolloutWriter(tmp_path, "mock").incomplete_steps(2)


# -- commit validation --------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["records_per_update", "sample_indices", "prompt_loader_state_after"],
)
def test_a_marker_with_a_broken_contract_is_refused(tmp_path: Path, field: str) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write_live(0, _records(0), prompt_loader_state_after={"position": 1})
    marker = json_loads(_marker(tmp_path, 0).read_bytes(), dict[str, object])
    marker[field] = "broken"
    _write_json(_marker(tmp_path, 0), marker)
    with pytest.raises(ValueError, match="invalid record or prompt-cursor contract"):
        RolloutWriter(tmp_path, "mock").committed_live_steps(2)


@pytest.mark.parametrize("kept", [0, 1])
def test_a_marker_over_missing_records_is_refused(tmp_path: Path, kept: int) -> None:
    RolloutWriter(tmp_path, "mock").write_live(
        0,
        _records(0),
        prompt_loader_state_after={},
    )
    lines = _shard(tmp_path).read_text(encoding="utf-8").splitlines(keepends=True)
    _shard(tmp_path).write_text("".join(lines[:kept]), encoding="utf-8")
    staged = rf"staged sample indices are \{list(range(kept))}"
    with pytest.raises(ValueError, match=staged):
        RolloutWriter(tmp_path, "mock").committed_live_steps(2)


def test_a_marker_digests_its_records_independently_of_their_order(
    tmp_path: Path,
) -> None:
    """A digest is read back by later runs, so its canonical form is fixed."""
    RolloutWriter(tmp_path, "mock").write_live(
        0,
        [
            {"step": 0, "sample_idx": 1, "finish_reason": "é"},
            {"sample_idx": 0, "step": 0},
        ],
        prompt_loader_state_after={},
    )
    marker = json_loads(_marker(tmp_path, 0).read_bytes(), dict[str, object])
    canonical = (
        '[{"sample_idx":0,"step":0},{"finish_reason":"é","sample_idx":1,"step":0}]'
    )
    assert marker["records_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()


def test_a_marker_over_altered_records_is_refused(tmp_path: Path) -> None:
    RolloutWriter(tmp_path, "mock").write_live(
        0,
        _records(0),
        prompt_loader_state_after={},
    )
    _shard(tmp_path).write_text(
        '{"step": 0, "sample_idx": 0, "extra": 1}\n{"step": 0, "sample_idx": 1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match the staged record contents"):
        RolloutWriter(tmp_path, "mock").committed_live_steps(2)


def test_the_cursor_of_a_committed_step_is_returned(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write_live(0, _records(0), prompt_loader_state_after={"position": 7})
    for view in (writer, RolloutWriter(tmp_path, "mock")):
        assert view.live_cursor_after(0, 2) == {"position": 7}


def test_a_staged_step_is_returned_in_sample_order(tmp_path: Path) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0)[::-1])
    writer = RolloutWriter(tmp_path, "mock")
    assert writer.records_for_step(0, 2) == _records(0)


@pytest.mark.parametrize("step", [0, 1], ids=["partial", "absent"])
def test_a_staged_step_missing_a_sample_is_refused(tmp_path: Path, step: int) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0, 1))
    with pytest.raises(ValueError, match=r"0\.\.1 exactly once"):
        RolloutWriter(tmp_path, "mock").records_for_step(step, 2)


def test_the_cursor_of_an_uncommitted_step_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not committed"):
        RolloutWriter(tmp_path, "mock").live_cursor_after(0, 2)


def test_live_records_must_hold_every_sample_index(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"0\.\.0 exactly once"):
        RolloutWriter(tmp_path, "mock").write_live(
            0,
            [{"step": 0, "sample_idx": 1}],
            prompt_loader_state_after={},
        )


# -- writing ------------------------------------------------------------------


def test_records_of_another_step_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="belonging to another step"):
        RolloutWriter(tmp_path, "mock").write(0, _records(1))


def test_duplicate_records_within_one_write_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        RolloutWriter(tmp_path, "mock").write(
            0,
            [{"step": 0, "sample_idx": 0}, {"step": 0, "sample_idx": 0}],
        )


def test_records_already_staged_are_refused(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(3, _records(3))
    with pytest.raises(
        ValueError,
        match=r"Refusing to write 2 rollout record.* step 3 sample 0:",
    ):
        writer.write(3, _records(3))


@pytest.mark.parametrize("live", [False, True])
def test_the_first_update_creates_the_run_directory(
    tmp_path: Path,
    *,
    live: bool,
) -> None:
    directory = tmp_path / "runs" / "rollouts"
    writer = RolloutWriter(directory, "mock")
    if live:
        path = writer.write_live(0, _records(0), prompt_loader_state_after={})
    else:
        path = writer.write(0, _records(0))
    assert path == _shard(directory)


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize(
    ("size", "shards"),
    [(2, (0, 1, 2)), (3, (0, 0, 1))],
    ids=["exactly-full", "overfull"],
)
def test_a_full_shard_rolls_over_to_the_next_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    size: int,
    shards: tuple[int, ...],
    resume: bool,
) -> None:
    """The shard follows the samples already staged, by this run or an earlier one."""
    monkeypatch.setattr(rollout_writer, "ROLLOUT_SHARD_SIZE", size)
    writer = RolloutWriter(tmp_path, "mock")
    for step, shard in enumerate(shards):
        assert writer.write(step, _records(step)) == _shard(tmp_path, shard)
        if resume:
            writer = RolloutWriter(tmp_path, "mock")


# -- live recovery ------------------------------------------------------------


def test_live_recovery_refuses_uncommitted_intents_before_the_frontier(
    tmp_path: Path,
) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write_live(0, _records(0), prompt_loader_state_after={})
    _write_json(
        _intent(tmp_path, 1),
        {
            "version": 1,
            "step": 1,
            "shard": _shard(tmp_path).name,
            "byte_offset": _shard(tmp_path).stat().st_size,
        },
    )
    with pytest.raises(ValueError, match="write intents before the durable frontier"):
        RolloutWriter(tmp_path, "mock").recover_uncommitted_live_tail(2, 2)


def test_live_recovery_refuses_uncommitted_records_before_the_frontier(
    tmp_path: Path,
) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0))
    with pytest.raises(ValueError, match=r"durable frontier 1: \[0\]"):
        RolloutWriter(tmp_path, "mock").recover_uncommitted_live_tail(1, 2)


def test_live_recovery_discards_an_intent_past_the_frontier(tmp_path: Path) -> None:
    RolloutWriter(tmp_path, "mock").write_live(
        0,
        _records(0),
        prompt_loader_state_after={},
    )
    size = _shard(tmp_path).stat().st_size
    _write_json(
        _intent(tmp_path, 1),
        {"version": 1, "step": 1, "shard": _shard(tmp_path).name, "byte_offset": size},
    )

    recovered = RolloutWriter(tmp_path, "mock").recover_uncommitted_live_tail(1, 2)

    assert recovered == {1}
    assert not _intent(tmp_path, 1).exists()
    assert _shard(tmp_path).stat().st_size == size
    assert RolloutWriter(tmp_path, "mock").committed_live_steps(2) == {0}


def test_live_recovery_refuses_a_tail_followed_by_committed_data(
    tmp_path: Path,
) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(1, _records(1, 1))
    writer.write_live(2, _records(2), prompt_loader_state_after={})
    with pytest.raises(ValueError, match="committed steps follow it"):
        RolloutWriter(tmp_path, "mock").recover_uncommitted_live_tail(1, 2)


def test_live_recovery_keeps_an_update_committed_after_a_partial_one(
    tmp_path: Path,
) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0, 1))
    resumed = RolloutWriter(tmp_path, "mock")
    resumed.write_live(1, _records(1), prompt_loader_state_after={})
    staged = _shard(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="committed steps follow it"):
        resumed.recover_uncommitted_live_tail(0, 2)
    assert _shard(tmp_path).read_bytes() == staged
    assert RolloutWriter(tmp_path, "mock").committed_live_steps(2) == {1}


def test_live_recovery_deletes_later_shards_and_stale_temporaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rollout_writer, "ROLLOUT_SHARD_SIZE", 1)
    writer = RolloutWriter(tmp_path, "mock")
    writer.write_live(0, _records(0, 1), prompt_loader_state_after={"position": 1})
    writer.write(1, _records(1, 1))
    writer.write(2, _records(2, 1))
    boundary, later = _shard(tmp_path, 1), _shard(tmp_path, 2)
    assert later.exists()
    stale = tmp_path / "mock_live_step_00000001.json.tmp"
    stale.write_text("{}", encoding="utf-8")

    recovered = RolloutWriter(tmp_path, "mock").recover_uncommitted_live_tail(1, 1)

    assert recovered == {1, 2}
    assert boundary.read_bytes() == b""
    assert not later.exists()
    assert not stale.exists()
    assert RolloutWriter(tmp_path, "mock").committed_live_steps(1) == {0}


def test_live_recovery_truncates_a_torn_final_record(tmp_path: Path) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write_live(0, _records(0), prompt_loader_state_after={})
    size = _shard(tmp_path).stat().st_size
    with _shard(tmp_path).open("ab") as handle:
        handle.write(b'{"step": 1')
    resumed = RolloutWriter(tmp_path, "mock")
    resumed.recover_uncommitted_live_tail(1, 2)
    assert _shard(tmp_path).stat().st_size == size
    resumed.write_live(1, _records(1), prompt_loader_state_after={})
    assert resumed.committed_live_steps(2) == {0, 1}


def test_live_recovery_clears_an_intent_whose_marker_was_published(
    tmp_path: Path,
) -> None:
    """A crash after the marker leaves an intent for a step that is durable."""
    writer = RolloutWriter(tmp_path, "mock")
    for step in range(2):
        writer.write_live(step, _records(step), prompt_loader_state_after={})
    _write_json(
        _intent(tmp_path, 0),
        {"version": 1, "step": 0, "shard": _shard(tmp_path).name, "byte_offset": 0},
    )
    resumed = RolloutWriter(tmp_path, "mock")
    assert resumed.recover_uncommitted_live_tail(2, 2) == set()
    assert not _intent(tmp_path, 0).exists()
    assert resumed.committed_live_steps(2) == {0, 1}


@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize("stage", ["intent", "records", "marker"])
def test_an_interrupted_live_write_is_rolled_back_and_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: int,
    stage: str,
) -> None:
    """Whatever a crash leaves behind, recovery restores the durable updates."""
    writer = RolloutWriter(tmp_path, "mock")
    for earlier in range(step):
        writer.write_live(earlier, _records(earlier), prompt_loader_state_after={})
    durable = {path: path.read_bytes() for path in tmp_path.iterdir()}
    with monkeypatch.context() as crash:
        _interrupt(crash, writer, stage=stage, marker=_marker(tmp_path, step))
        with pytest.raises(KeyboardInterrupt):
            writer.write_live(step, _records(step), prompt_loader_state_after={})

    resumed = RolloutWriter(tmp_path, "mock")
    expected = set[int]() if stage == "intent" else {step}
    assert resumed.recover_uncommitted_live_tail(step, 2) == expected
    assert {
        path: path.read_bytes()
        for path in tmp_path.iterdir()
        if path.read_bytes() or path in durable
    } == durable
    resumed.write_live(step, _records(step), prompt_loader_state_after={})
    assert resumed.committed_live_steps(2) == set(range(step + 1))


def _interrupt(
    monkeypatch: pytest.MonkeyPatch,
    writer: RolloutWriter,
    *,
    stage: str,
    marker: Path,
) -> None:
    """Kill the next live write as it publishes its intent, records, or marker."""
    replace = type(marker).replace

    def publish(self: Path, destination: Path) -> Path:
        if (destination == marker) == (stage == "marker"):
            raise KeyboardInterrupt
        return replace(self, destination)

    def write(*_args: object) -> Path:
        raise KeyboardInterrupt

    if stage == "records":
        monkeypatch.setattr(writer, "write", write)
    else:
        monkeypatch.setattr(type(marker), "replace", publish)


# -- fixed-corpus recovery ----------------------------------------------------


def test_fixed_recovery_truncates_a_torn_tail_and_later_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(rollout_writer, "ROLLOUT_SHARD_SIZE", 2)
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(0, _records(0))
    writer.write(1, _records(1, 1))
    writer.write(2, _records(2, 1))
    with _shard(tmp_path, 2).open("ab") as handle:
        handle.write(b'{"step": 3')
    first_size = _shard(tmp_path, 0).stat().st_size

    recovered = RolloutWriter(tmp_path, "mock").recover_incomplete_fixed_tail(2)

    assert recovered == {1, 2}
    assert _shard(tmp_path, 0).stat().st_size == first_size
    assert _shard(tmp_path, 1).read_bytes() == b""
    assert not _shard(tmp_path, 2).exists()


@pytest.mark.parametrize("resume", [False, True])
def test_fixed_recovery_keeps_the_complete_updates_of_a_shared_shard(
    tmp_path: Path,
    *,
    resume: bool,
) -> None:
    """A partial update is cut whether this run or an earlier one wrote it."""
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(0, _records(0))
    complete = _shard(tmp_path).read_bytes()
    writer.write(1, _records(1, 1))
    if resume:
        writer = RolloutWriter(tmp_path, "mock")
    assert writer.recover_incomplete_fixed_tail(2) == {1}
    assert _shard(tmp_path).read_bytes() == complete


def test_fixed_recovery_refuses_a_complete_update_after_a_partial_one(
    tmp_path: Path,
) -> None:
    writer = RolloutWriter(tmp_path, "mock")
    writer.write(0, _records(0, 1))
    writer.write(1, _records(1))
    with pytest.raises(ValueError, match="complete steps follow it"):
        RolloutWriter(tmp_path, "mock").recover_incomplete_fixed_tail(2)


def test_fixed_recovery_keeps_an_update_completed_after_a_partial_one(
    tmp_path: Path,
) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0, 1))
    resumed = RolloutWriter(tmp_path, "mock")
    resumed.write(1, _records(1))
    staged = _shard(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="complete steps follow it"):
        resumed.recover_incomplete_fixed_tail(2)
    assert _shard(tmp_path).read_bytes() == staged


def test_fixed_recovery_without_a_partial_update_changes_nothing(
    tmp_path: Path,
) -> None:
    RolloutWriter(tmp_path, "mock").write(0, _records(0))
    before = _shard(tmp_path).read_bytes()
    assert RolloutWriter(tmp_path, "mock").recover_incomplete_fixed_tail(2) == set()
    assert _shard(tmp_path).read_bytes() == before


# -- serialization ------------------------------------------------------------


class _Color(Enum):
    RED = "red"


@dataclass(frozen=True, kw_only=True, slots=True)
class _Point:
    x: int


class _Model:
    def model_dump(self) -> dict[str, int]:
        return {"m": 1}


class _Opaque:
    @override
    def __str__(self) -> str:
        return "opaque"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_Point(x=1), {"x": 1}),
        (_Color.RED, "red"),
        (torch.tensor([1, 2]), [1, 2]),
        (np.array([3, 4]), [3, 4]),
        (np.int64(5), 5),
        (_Model(), {"m": 1}),
        (_Opaque(), "opaque"),
    ],
)
def test_json_conversion_matches_the_released_writer(
    value: object,
    expected: object,
) -> None:
    assert (
        json_loads(rollout_writer._encode({"v": value}), dict[str, object])["v"]
        == expected
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
