"""Tests for the Checkpointer (storage I/O + integration with policy)."""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping
from concurrent.futures import Future
from dataclasses import field
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, TypedDict, cast, override
from unittest import mock

import errno
import functools
import logging
import math
import os
import re
import shutil
import tempfile
import time

from configgle import Fig, Makes
from torch import Tensor, nn
from torch.distributed.checkpoint import state_dict_loader, state_dict_saver
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import Shard, distribute_tensor
from treekle import json_dumps, json_loads

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from priml.train import checkpointer
from priml.train.checkpointer import (
    AsyncLocalStateDictStorer,
    Checkpointer,
    MultiCheckpointer,
    StateDict,
    StateDictStorer,
    SyncLocalStateDictStorer,
    UnlikeResumeError,
    _dir_size_mb,
    _has_dtensor,
    _read_checkpoint,
)
from priml.train.hf_export import HfExport


if TYPE_CHECKING:
    from io import BufferedWriter

    from configgle import Makeable
    from torch.distributed.device_mesh import DeviceMesh

    from priml.custom_types import CheckpointableProtocol
    from priml.distributed.testing import WarmPoolGetter


@pytest.fixture
def temp_checkpoint_dir() -> Generator[Path, None, None]:
    """Create temporary checkpoint directory."""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def single_rank_group(tmp_path: Path) -> Generator[None, None, None]:
    """Initialize a 1-rank gloo process group for sharded-checkpoint tests.

    A file rendezvous, not TCP: a TCP one picks a port by binding
    ``127.0.0.1:0`` and closing, but ``TCPStore`` then listens on the
    WILDCARD address, so a port held by any other process on a non-loopback
    address passes the probe and fails the listen (``EADDRINUSE``). A
    per-test rendezvous file cannot collide at all.
    """
    dist.init_process_group(
        backend="gloo",
        init_method=(tmp_path / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        dist.destroy_process_group()


class _DictTarget:
    """In-test ``Checkpointable``: serializes/restores a plain state dict.

    ``state_dict`` supplies both the save blob and the load/resharding template
    (the same dict reference, mutated in place by a DCP load). ``load_state_dict``
    captures the restored blob in ``loaded`` so a test can assert on it.
    """

    def __init__(self, state: dict[str, object]) -> None:
        self._state = state
        self.loaded: dict[str, object] | None = None

    class StateDict(TypedDict):
        """No declared keys: the payload is whatever the test handed in."""

    def state_dict(self) -> _DictTarget.StateDict:
        return cast(_DictTarget.StateDict, self._state)

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        self.loaded = dict(state_dict)


def _tensor(value: object) -> Tensor:
    """Narrow one restored leaf; every payload written by these tests is a tensor."""
    assert isinstance(value, Tensor)
    return value


def _save(ckpt: Checkpointer, step: int, state: Mapping[str, object]) -> None:
    """Force-save ``state`` at ``step`` (unconditional, to set up a checkpoint)."""
    ckpt.save(_DictTarget(dict(state)), step)


# Loading a specific step is a per-config concern now, so a fresh Checkpointer is built
# with ``resume_step`` set. ``guard=False`` (no overwrite guard for a pure load
# assertion); ``max_steps`` large so it never gates.
def _load(
    checkpoint_dir: Path,
    *,
    resume_step: int = -1,
    into: dict[str, object] | None = None,
    save_every: int = 1,
    storer: Makeable[StateDictStorer] | None = None,
) -> dict[str, object]:
    """Resume the checkpoint selected by ``resume_step``; return the restored state."""
    config = Checkpointer.Config(
        working_dir=checkpoint_dir,
        resume_step=resume_step,
        save_every=save_every,
    )
    if storer is not None:
        config.storer = storer
    ckpt = Checkpointer(config)
    target = _DictTarget({} if into is None else into)
    assert ckpt.load(target, max_steps=1e9, guard=False)
    assert target.loaded is not None
    return target.loaded


# -- basics ----------------------------------------------------------------


def test_save_logs_size_and_duration(
    temp_checkpoint_dir: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A successful save reports path, on-disk size, and duration (telemetry)."""
    perf_counter_values = iter((10.0, 12.0))
    monkeypatch.setattr(time, "perf_counter", lambda: next(perf_counter_values))
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=1),
    )
    with caplog.at_level("INFO"):
        ckpt.save(_DictTarget({"x": torch.zeros(256)}), 1)
    records = [r for r in caplog.records if r.message.startswith("Saved checkpoint")]
    assert len(records) == 1
    record = records[0]
    assert record.message.startswith(f"Saved checkpoint -> {temp_checkpoint_dir}/")
    assert isinstance(record.args, tuple)
    assert record.args[0] == temp_checkpoint_dir / "step_00000001.pt"
    assert record.args[1] == pytest.approx(
        (temp_checkpoint_dir / "step_00000001.pt").stat().st_size / 1024**2,
    )
    assert record.args[2] == 2.0


def test_init_validates_and_sets_fields(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=100,
            keep_last_n=3,
        ),
    )
    assert ckpt.checkpoint_dir == temp_checkpoint_dir
    assert ckpt.save_every == 100
    assert ckpt.keep_last_n == 3


def test_default_working_dir_is_opinionated() -> None:
    assert Checkpointer.Config().working_dir == "/checkpoints"


def test_owner_resolves_checkpoint_working_dir() -> None:
    config = Checkpointer.Config()
    config.base_dir = "/scratch/runs/study/exp001"

    checkpointer = config.make()

    expected = Path("/scratch/runs/study/exp001/checkpoints")
    assert checkpointer.checkpoint_dir == expected


def test_explicit_working_dir_is_preserved(tmp_path: Path) -> None:
    checkpointer = Checkpointer.Config(working_dir=tmp_path / "checkpoints").make()

    assert checkpointer.checkpoint_dir == tmp_path / "checkpoints"


def test_maybe_save_follows_cadence(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    t = _DictTarget({"step": 0})
    assert not ckpt.maybe_save(t, 0)  # `step` 0 is never saved.
    assert not ckpt.maybe_save(t, 50)
    assert ckpt.maybe_save(t, 100)
    assert not ckpt.maybe_save(t, 150)
    assert ckpt.available_steps() == [100]


def test_save_and_load_roundtrip(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    state = {"model": "dummy_state", "step": 1000}
    _save(ckpt, 1000, state)
    assert ckpt.available_steps() == [1000]
    assert _load(temp_checkpoint_dir, resume_step=1000) == state


def test_force_save_refuses_stale_off_cadence_destination(
    temp_checkpoint_dir: Path,
) -> None:
    """A terminal save must not silently retain a stale occupied path."""
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
    )
    _save(ckpt, 5, {"value": "stale"})
    foreign = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
    )
    with pytest.raises(RuntimeError, match="would overwrite existing"):
        foreign.save(_DictTarget({"value": "new"}), 5)


@pytest.mark.parametrize("step", [0, 1, 5, 100])
def test_startup_guards_every_reachable_save(tmp_path: Path, step: int) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.save_every = 10_000
    config.resume = False
    config.make().save(_DictTarget({"value": "old"}), step)
    with pytest.raises(RuntimeError) as exc_info:
        config.make().load(_DictTarget({}), max_steps=5)
    assert str(exc_info.value) == (
        f"a future save would overwrite existing checkpoints at steps [{step}] "
        f"in {tmp_path} (start_step=None, max_steps=5). "
        "Resume to continue the run, change the run name / checkpoint location, "
        "or set allow_checkpoint_overwrite=True to deliberately re-mint over them."
    )


def test_final_save_refreshes_own_cadence_prefix(tmp_path: Path) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.save_every = 1
    checkpointer = config.make()
    checkpointer.maybe_save(_DictTarget({"epoch": 0}), 1)
    checkpointer.save(_DictTarget({"epoch": 1}), 1)
    assert _load(tmp_path) == {"epoch": 1}
    with pytest.raises(RuntimeError, match="overwrite"):
        config.make().save(_DictTarget({"epoch": 2}), 1)


def test_force_save_rejects_negative_step_before_write(
    temp_checkpoint_dir: Path,
) -> None:
    """A negative step must not create an unparseable checkpoint filename."""
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))

    with pytest.raises(ValueError, match="non-negative"):
        ckpt.save(_DictTarget({"value": "new"}), -1)

    assert list(temp_checkpoint_dir.iterdir()) == []


def test_overwrite_rejects_file_to_distributed_format_transition(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One checkpoint step cannot change between plain and distributed formats."""
    _save(
        Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir)),
        1,
        {"value": "plain"},
    )
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            allow_checkpoint_overwrite=True,
        ),
    )

    def is_distributed(state: object) -> bool:
        del state
        return True

    monkeypatch.setattr(checkpointer, "_has_dtensor", is_distributed)

    with pytest.raises(OSError, match="format mismatch"):
        ckpt.save(_DictTarget({"value": "distributed"}), 1)


def test_sync_storer_creates_nested_parent_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "nested" / "deeper" / "step_00000001.pt"
    state: StateDict = {"value": torch.tensor([3, 4])}
    callback: list[bool] = []
    save = torch.save
    save_paths: list[Path] = []

    def record_save(state_dict: StateDict, stream: BufferedWriter) -> None:
        save_paths.append(Path(stream.name))
        save(state_dict, stream)

    monkeypatch.setattr(torch, "save", record_save)

    SyncLocalStateDictStorer().write(
        path,
        state,
        after_write=lambda: callback.append(path.is_file()),
    )

    loaded = cast(StateDict, torch.load(path, weights_only=True))
    assert torch.equal(_tensor(loaded["value"]), _tensor(state["value"]))
    assert save_paths == [path.with_suffix(".pt.tmp")]
    assert callback == [True]
    assert not path.with_suffix(".pt.tmp").exists()


def test_sync_storer_distributed_write_forwards_state_and_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    path = tmp_path / "nested" / "deeper" / "step_00000001.pt"
    state: StateDict = {"value": torch.tensor([3, 4])}
    events: list[str] = []
    observed: list[tuple[StateDict, str]] = []

    def has_dtensor(state_dict: object) -> bool:
        del state_dict
        return True

    def save(state_dict: StateDict, *, checkpoint_id: str) -> None:
        observed.append((state_dict, checkpoint_id))
        events.append("save")

    perf_counter_values = iter((20.0, 22.0))
    monkeypatch.setattr(time, "perf_counter", lambda: next(perf_counter_values))
    monkeypatch.setattr(checkpointer, "_has_dtensor", has_dtensor)
    monkeypatch.setattr(state_dict_saver, "save", save)
    with caplog.at_level("INFO"):
        SyncLocalStateDictStorer().write(
            path,
            state,
            after_write=lambda: events.append("callback"),
        )

    assert observed == [(state, str(path))]
    assert events == ["save", "callback"]
    assert isinstance(caplog.records[-1].args, tuple)
    assert caplog.records[-1].args[0] == path
    assert caplog.records[-1].args[1] == 2.0
    assert caplog.records[-1].message.startswith("Saved distributed checkpoint ->")


def test_sync_storer_rejects_directory_to_file_transition(
    temp_checkpoint_dir: Path,
) -> None:
    """A plain write must not replace an existing distributed checkpoint directory."""
    path = temp_checkpoint_dir / "step_00000001.pt"
    path.mkdir()

    with pytest.raises(IsADirectoryError, match=path.name):
        SyncLocalStateDictStorer().write(path, {"value": torch.tensor([1])})


def test_async_plain_overwrite_replaces_existing_checkpoint(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """Async writes replace an incomplete prior DCP directory safely."""
    del single_rank_group
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            allow_checkpoint_overwrite=True,
            storer=AsyncLocalStateDictStorer.Config(),
        ),
    )
    ckpt.save(_DictTarget({"value": torch.tensor([1])}), 1)
    ckpt.storage.flush()
    assert (temp_checkpoint_dir / "step_00000001.pt").is_dir()
    # A crash after payloads but before the final marker leaves this incomplete;
    # the backend must be allowed to finish the same destination.
    (temp_checkpoint_dir / "step_00000001.pt" / ".metadata").unlink()

    ckpt.save(_DictTarget({"value": torch.tensor([2])}), 1)
    ckpt.storage.flush()
    loaded = _load(
        temp_checkpoint_dir,
        resume_step=1,
        into={"value": torch.zeros(1, dtype=torch.long)},
        storer=AsyncLocalStateDictStorer.Config(),
    )
    assert torch.equal(_tensor(loaded["value"]), torch.tensor([2]))


def test_load_returns_false_when_empty(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    assert ckpt.load(_DictTarget({}), max_steps=1e9, guard=False) is False


def test_save_prunes_to_keep_last_n(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=100,
            keep_last_n=2,
        ),
    )
    for step in (100, 200, 300, 400):
        _save(ckpt, step, {"step": step})
    assert ckpt.available_steps() == [300, 400]


def test_keep_every_step_prunes_nothing(temp_checkpoint_dir: Path) -> None:
    config = Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=1)
    config.keep_last_n = 1
    config.keep_every = 1
    ckpt = config.make()
    for step in (1, 2, 3):
        _save(ckpt, step, {"step": step})
    assert ckpt.available_steps() == [1, 2, 3]


def test_keep_every_exempts_archival_checkpoints(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=100,
            keep_last_n=2,
            keep_every=300,
        ),
    )
    for step in range(100, 1001, 100):
        _save(ckpt, step, {"step": step})
    # Archival multiples of 300 survive alongside the rolling last-2 window.
    assert ckpt.available_steps() == [300, 600, 900, 1000]


def test_keep_every_zero_keeps_prior_behavior(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=100,
            keep_last_n=2,
        ),
    )
    for step in (100, 200, 300, 400):
        _save(ckpt, step, {"step": step})
    assert ckpt.available_steps() == [300, 400]


def test_rejects_keep_every_off_cadence(temp_checkpoint_dir: Path) -> None:
    for keep_every in (-1, 1, 150):
        with pytest.raises(ValueError, match="keep_every"):
            Checkpointer(
                Checkpointer.Config(
                    working_dir=temp_checkpoint_dir,
                    save_every=100,
                    keep_every=keep_every,
                ),
            )


def test_load_latest_returns_highest(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    for step in (100, 200, 300):
        _save(ckpt, step, {"step": step})
    assert _load(temp_checkpoint_dir)["step"] == 300


def test_load_negative_index(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    for step in (100, 200, 300, 400):
        _save(ckpt, step, {"step": step})
    assert _load(temp_checkpoint_dir, resume_step=-1)["step"] == 400
    for step in (-2, -3):
        with pytest.raises(ValueError, match="resume_step"):
            _load(temp_checkpoint_dir, resume_step=step)


def test_load_specific_step(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    for step in (100, 200, 300):
        _save(ckpt, step, {"step": step})
    assert _load(temp_checkpoint_dir, resume_step=200)["step"] == 200


def test_load_out_of_range_negative_index(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    for step in (100, 200):
        _save(ckpt, step, {"step": step})
    with pytest.raises(ValueError, match="resume_step"):
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, resume_step=-3),
        )


def test_available_steps_ignores_malformed_names(temp_checkpoint_dir: Path) -> None:
    """Malformed ``step_*.pt`` names must not crash int-parse."""
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    temp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (temp_checkpoint_dir / "step_00000100.pt").write_bytes(b"x")
    (temp_checkpoint_dir / "step_latest.pt").write_bytes(b"x")  # Malformed.
    assert ckpt.available_steps() == [100]


def test_sync_storer_distributed_read_fills_and_returns_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "step_00000001.pt"
    path.mkdir()
    into: StateDict = {"value": torch.zeros(2)}
    calls: list[tuple[StateDict, str]] = []

    def load(state_dict: StateDict, *, checkpoint_id: str) -> None:
        calls.append((state_dict, checkpoint_id))

    monkeypatch.setattr(state_dict_loader, "load", load)

    restored = SyncLocalStateDictStorer().read(path, into)

    assert restored is into
    assert calls == [(into, str(path))]


def test_load_uses_weights_only_and_stages_on_the_cpu(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No arbitrary code runs, and rank 0's devices are not every rank's."""
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    _save(ckpt, 0, {"step": torch.tensor([1, 2, 3])})

    seen: list[dict[str, object]] = []
    orig = cast(Callable[..., object], torch.load)

    def spy(path: object, **kwargs: object) -> object:
        seen.append(kwargs)
        return orig(path, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    ckpt.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert seen == [{"weights_only": True, "map_location": torch.device("cpu")}]


def test_rejects_nonpositive_save_every(temp_checkpoint_dir: Path) -> None:
    for save_every in (0, -1):
        with pytest.raises(ValueError, match="save_every"):
            Checkpointer(
                Checkpointer.Config(
                    working_dir=temp_checkpoint_dir,
                    save_every=save_every,
                ),
            )


def test_rejects_invalid_keep_last_n(temp_checkpoint_dir: Path) -> None:
    for keep_last_n in (-2, 0):
        with pytest.raises(ValueError, match="keep_last_n"):
            Checkpointer(
                Checkpointer.Config(
                    working_dir=temp_checkpoint_dir,
                    keep_last_n=keep_last_n,
                ),
            )


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("step_{step:08d", "invalid checkpoint filename template"),
        ("step_{epoch}.pt", "invalid checkpoint filename template"),
        ("step_{step!r}.pt", "exactly one decimal"),
        ("step_{step}_{step}.pt", "exactly one decimal"),
        ("step_{step:.2f}.pt", "exactly one decimal"),
        ("latest.pt", "exactly one decimal"),
        ("runs/step_{step}.pt", "must not contain a directory"),
    ],
)
def test_rejects_a_filename_that_cannot_name_one_step(
    temp_checkpoint_dir: Path,
    filename: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, filename=filename),
        )


def test_rejects_an_unknown_best_mode(temp_checkpoint_dir: Path) -> None:
    config = Checkpointer.Config(working_dir=temp_checkpoint_dir)
    # The annotation rules this out statically; an ``--override`` does not.
    object.__setattr__(config, "best_mode", "median")
    with pytest.raises(ValueError, match="best_mode must be 'max' or 'min'"):
        Checkpointer(config)


def test_maybe_save_rejects_a_negative_step(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    with pytest.raises(ValueError, match="non-negative"):
        ckpt.maybe_save(_DictTarget({}), -5)


def test_close_drains_the_storer(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    flushed: list[int] = []
    ckpt.storage.flush = lambda: flushed.append(1)  # ty: ignore[invalid-assignment] -- The test spies on a bound method.  # pyrefly: ignore[method-assign] -- The test spies on a bound method.
    ckpt.close()
    assert flushed == [1]


def test_has_dtensor_walks_nested_containers(single_rank_group: None) -> None:
    del single_rank_group
    sharded = distribute_tensor(
        torch.zeros(4),
        init_device_mesh("cpu", (1,)),
        [Shard(0)],
    )
    assert _has_dtensor(sharded)
    assert _has_dtensor({"model": {"w": sharded}})
    assert _has_dtensor(["plain", (sharded,)])
    assert not _has_dtensor({"model": {"w": torch.zeros(4)}})
    assert not _has_dtensor([torch.zeros(4), 1.0])
    assert not _has_dtensor("step")


def test_dir_size_sums_every_file_beneath_a_shard_directory(tmp_path: Path) -> None:
    shard = tmp_path / "step_0.pt"
    (shard / "nested").mkdir(parents=True)
    (shard / "a.distcp").write_bytes(b"x" * 1024)
    (shard / "nested" / "b.distcp").write_bytes(b"y" * 1024)
    plain = tmp_path / "plain.pt"
    plain.write_bytes(b"z" * 512)
    assert _dir_size_mb(shard) == pytest.approx(2048 / 1024**2)
    assert _dir_size_mb(plain) == pytest.approx(512 / 1024**2)


def test_prune_is_rank_zero_only(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off rank 0 nothing is deleted: retention is rank-0 file I/O."""
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=100,
            keep_last_n=1,
        ),
    )
    for step in (100, 200):
        _save(ckpt, step, {"step": step})
    assert ckpt.available_steps() == [200]
    _save(ckpt, 300, {"step": 300})
    monkeypatch.setattr(checkpointer, "is_rank_zero", lambda: False)
    ckpt._prune()
    ckpt.storage.write(ckpt._path(400), {"step": 400}, after_write=ckpt._prune)
    assert ckpt.available_steps() == [300, 400]


def test_prune_removes_a_shard_directory(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            keep_last_n=1,
        ),
    )
    shard = temp_checkpoint_dir / "step_00000010.pt"
    shard.mkdir(parents=True)
    (shard / ".metadata").write_bytes(b"")
    (shard / "0.distcp").write_bytes(b"x")
    _save(ckpt, 20, {"step": 20})
    assert not shard.exists()
    assert ckpt.available_steps() == [20]


def test_prune_logs_and_continues_when_a_delete_fails(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            keep_last_n=1,
        ),
    )
    _save(ckpt, 10, {"step": 10})

    def refuse(self: Path) -> None:
        raise OSError(f"busy: {self.name}")

    monkeypatch.setattr(Path, "unlink", refuse)
    with caplog.at_level("WARNING", logger=checkpointer.__name__):
        _save(ckpt, 20, {"step": 20})
    assert any("Failed to delete checkpoint" in r.message for r in caplog.records)
    assert ckpt.available_steps() == [10, 20]


def test_best_record_creates_nested_directory_and_uses_temp_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_dir = tmp_path / "nested" / "deeper" / "checkpoints"
    ckpt = _best_checkpointer(checkpoint_dir)
    ckpt.best_step = 3
    ckpt.best_value = 0.75
    replaced_from: list[str] = []
    replace = Path.replace

    def record_replace(self: Path, target: str | Path) -> Path:
        replaced_from.append(self.name)
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", record_replace)

    ckpt._write_best_record()

    assert (checkpoint_dir / "best.json").read_text() == (
        '{"metric": "accuracy", "mode": "max", "step": 3, "value": 0.75}'
    )
    assert replaced_from == ["best.json.tmp"]
    assert not (checkpoint_dir / "best.json.tmp").exists()


def test_best_record_is_written_by_rank_zero_only(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(checkpointer, "is_rank_zero", lambda: False)
    ckpt = _best_checkpointer(temp_checkpoint_dir)
    ckpt.best_step = 7
    ckpt._write_best_record()
    assert not (temp_checkpoint_dir / "best.json").exists()


def test_a_best_record_is_ignored_when_no_metric_is_configured(
    temp_checkpoint_dir: Path,
) -> None:
    first = _best_checkpointer(temp_checkpoint_dir)
    assert first.on_eval(_DictTarget({}), 50, {"accuracy": 0.9})
    plain = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100),
    )
    assert plain.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert plain.best_step is None


def test_a_best_record_for_the_other_mode_is_ignored(temp_checkpoint_dir: Path) -> None:
    first = _best_checkpointer(temp_checkpoint_dir, best_mode="max")
    assert first.on_eval(_DictTarget({}), 50, {"accuracy": 0.9})
    resumed = _best_checkpointer(temp_checkpoint_dir, best_mode="min")
    assert resumed.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert resumed.best_step is None


def test_resume_of_an_absent_explicit_step_names_what_exists(
    temp_checkpoint_dir: Path,
) -> None:
    _save(
        Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir)),
        10,
        {"step": 10},
    )
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, resume_step=20),
    )
    with pytest.raises(RuntimeError, match=r"resume_step=20 .*\(available=\[10\]\)"):
        ckpt.load(_DictTarget({}), max_steps=1e9, guard=False)


def test_a_sharded_checkpoint_was_written_when_its_marker_was(tmp_path: Path) -> None:
    marker = tmp_path / ".metadata"
    marker.touch()
    os.utime(marker, (1_791_400_000, 1_791_400_000))
    assert checkpointer._written_at(tmp_path) == checkpointer._written_at(marker)


def test_a_resume_warns_with_the_directory_step_and_write_time(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    writer = Checkpointer(Checkpointer.Config(working_dir=tmp_path))
    for step in (10, 20):
        _save(writer, step, {"step": step})
    written = 1_791_400_000
    os.utime(tmp_path / "step_00000020.pt", (written, written))

    with caplog.at_level(logging.INFO, logger=checkpointer.__name__):
        assert Checkpointer(Checkpointer.Config(working_dir=tmp_path)).load(
            _DictTarget({}),
            max_steps=1e9,
        )

    [record] = [r for r in caplog.records if r.levelno == logging.WARNING]
    when = datetime.fromtimestamp(written).astimezone().isoformat(timespec="seconds")
    assert record.message == (
        f"Resuming from checkpoint {tmp_path / 'step_00000020.pt'} at step 20 "
        f"(written {when}; available steps [10, 20]): this run continues whatever was "
        f"saved under {tmp_path}, which the run's name chooses by default; a fresh "
        "directory starts over."
    )


@pytest.mark.parametrize(("resume", "why"), [(True, "nothing"), (False, "resume")])
def test_a_fresh_start_says_so_and_names_the_directory(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    resume: bool,
    why: str,
) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=tmp_path, resume=resume))

    with caplog.at_level(logging.INFO, logger=checkpointer.__name__):
        assert not ckpt.load(_DictTarget({}), max_steps=1e9)

    [record] = [r for r in caplog.records if "Starting fresh" in r.message]
    assert record.levelno == logging.INFO
    assert record.message.startswith(f"Starting fresh at step 0 in {tmp_path}: {why}")


def test_resume_without_a_best_record_keeps_the_sentinel(
    temp_checkpoint_dir: Path,
) -> None:
    _save(
        Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir)),
        10,
        {"step": 10},
    )
    ckpt = _best_checkpointer(temp_checkpoint_dir)
    assert ckpt.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert ckpt.best_step is None
    assert ckpt.best_value == -math.inf


def test_listing_a_missing_directory_is_empty(tmp_path: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=tmp_path / "absent"))
    assert ckpt.available_steps() == []


def _accept_write_success(errors: list[str | None], src: int) -> None:
    assert src == 0
    assert errors == [None]


def test_a_plain_write_off_rank_zero_only_joins_the_barrier(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rank 1 writes no file; it meets rank 0 at the barrier and runs retention."""
    barriers: list[int] = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "barrier", lambda: barriers.append(1))
    monkeypatch.setattr(dist, "broadcast_object_list", _accept_write_success)
    after: list[int] = []
    path = temp_checkpoint_dir / "step_00000001.pt"

    SyncLocalStateDictStorer().write(
        path,
        {"x": torch.zeros(1)},
        after_write=lambda: after.append(1),
    )

    assert barriers == [1]
    assert after == [1]
    assert not path.exists()


def test_a_plain_write_on_rank_zero_barriers_after_the_rename(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    path = temp_checkpoint_dir / "step_00000001.pt"
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "broadcast_object_list", _accept_write_success)
    monkeypatch.setattr(
        dist,
        "barrier",
        lambda: events.append(f"barrier:{path.is_file()}"),
    )

    SyncLocalStateDictStorer().write(path, {"x": torch.zeros(1)})

    assert events == ["barrier:True"]


# -- best-metric saves -----------------------------------------------------


def _best_checkpointer(
    checkpoint_dir: Path,
    *,
    best_mode: Literal["max", "min"] = "max",
    keep_last_n: int = -1,
) -> Checkpointer:
    cfg = Checkpointer.Config(
        working_dir=checkpoint_dir,
        save_every=100,
        best_mode=best_mode,
        keep_last_n=keep_last_n,
    )
    cfg.best_metric = "accuracy"
    return cfg.make()


class _FailingStorer(SyncLocalStateDictStorer):
    class Config(Makes["_FailingStorer"], SyncLocalStateDictStorer.Config):
        pass

    @override
    def write(
        self,
        path: Path,
        state_dict: StateDict,
        after_write: Callable[[], None] = lambda: None,
    ) -> None:
        del path, state_dict, after_write
        raise OSError("injected write failure")


def test_failed_best_save_preserves_durable_best(tmp_path: Path) -> None:
    prior = _best_checkpointer(tmp_path)
    prior.on_eval(_DictTarget({}), 1, {"accuracy": 0.5})
    record = (tmp_path / "best.json").read_bytes()
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.best_metric = "accuracy"
    config.storer = _FailingStorer.Config()
    checkpointer = config.make()
    checkpointer.load(_DictTarget({}), max_steps=2)
    with pytest.raises(OSError, match="injected write failure"):
        checkpointer.on_eval(_DictTarget({}), 2, {"accuracy": 0.9})
    assert (tmp_path / "best.json").read_bytes() == record
    assert checkpointer.best_step == 1
    assert checkpointer.best_value == 0.5


@pytest.mark.parametrize(
    "filename",
    ["step_{step:8d}.pt", "step_{step:8}.pt", "{{a}}_{{b}}_{step}_{{c}}_{{d}}.pt"],
    ids=["spaces", "spaces-untyped", "literal-braces"],
)
def test_unusual_filenames_roundtrip(tmp_path: Path, filename: str) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.filename = filename
    checkpointer = config.make()
    checkpointer.save(_DictTarget({"value": 1}), 1)
    assert checkpointer.available_steps() == [1]
    target = _DictTarget({})
    assert config.make().load(target, max_steps=1)
    assert target.loaded == {"value": 1}


def test_on_eval_accepts_step_zero(temp_checkpoint_dir: Path) -> None:
    ckpt = _best_checkpointer(temp_checkpoint_dir)

    assert ckpt.on_eval(_DictTarget({}), 0, {"accuracy": 0.5})
    assert ckpt.best_step == 0
    assert ckpt.available_steps() == [0]


def test_on_eval_saves_on_improvement_only(temp_checkpoint_dir: Path) -> None:
    ckpt = _best_checkpointer(temp_checkpoint_dir)
    t = _DictTarget({"step": 0})
    assert ckpt.on_eval(t, 7, {"accuracy": 0.5})
    assert not ckpt.on_eval(t, 14, {"accuracy": 0.5})
    assert not ckpt.on_eval(t, 21, {"accuracy": 0.4})
    assert ckpt.on_eval(t, 28, {"accuracy": 0.6})
    assert ckpt.available_steps() == [7, 28]


def test_on_eval_min_mode_saves_on_decrease(temp_checkpoint_dir: Path) -> None:
    ckpt = _best_checkpointer(temp_checkpoint_dir, best_mode="min")
    t = _DictTarget({"step": 0})
    assert ckpt.on_eval(t, 7, {"accuracy": 0.5})
    assert not ckpt.on_eval(t, 14, {"accuracy": 0.5})
    assert not ckpt.on_eval(t, 21, {"accuracy": 0.6})
    assert ckpt.on_eval(t, 28, {"accuracy": 0.4})
    assert ckpt.available_steps() == [7, 28]


def test_on_eval_missing_metric_names_available_keys(temp_checkpoint_dir: Path) -> None:
    ckpt = _best_checkpointer(temp_checkpoint_dir)
    with pytest.raises(KeyError, match=r"accuracy.*total_loss"):
        ckpt.on_eval(_DictTarget({}), 7, {"total_loss": 1.0})


def test_on_eval_rejects_negative_step_before_side_effects(tmp_path: Path) -> None:
    checkpointer = _best_checkpointer(tmp_path)
    with pytest.raises(ValueError, match="non-negative"):
        checkpointer.on_eval(_DictTarget({}), -1, {"accuracy": 0.9})
    assert list(tmp_path.iterdir()) == []
    assert checkpointer.best_step is None


def test_on_eval_without_best_metric_never_saves(temp_checkpoint_dir: Path) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    assert not ckpt.on_eval(_DictTarget({}), 7, {"accuracy": 1.0})
    assert ckpt.available_steps() == []


def test_best_checkpoint_survives_keep_last_n_pruning(
    temp_checkpoint_dir: Path,
) -> None:
    """The best step is exempt from ``keep_last_n``; a pruned best is useless."""
    ckpt = _best_checkpointer(temp_checkpoint_dir, keep_last_n=1)
    t = _DictTarget({"step": 0})
    assert ckpt.on_eval(t, 50, {"accuracy": 0.9})
    for step in (100, 200, 300):
        assert ckpt.maybe_save(t, step)
    assert ckpt.available_steps() == [50, 300]
    # A new best supersedes the old one, which becomes prunable.
    assert ckpt.on_eval(t, 350, {"accuracy": 0.95})
    assert ckpt.maybe_save(t, 400)
    assert ckpt.available_steps() == [350, 400]


def test_on_eval_records_a_best_the_step_already_holds_without_rewriting(
    temp_checkpoint_dir: Path,
) -> None:
    """The end-of-run save precedes the final eval at the same step.

    Rewriting that step would clobber a checkpoint just written -- and, for an
    async storer, race its own in-flight write -- so the best is recorded and
    the existing file kept.
    """
    ckpt = _best_checkpointer(temp_checkpoint_dir, keep_last_n=1)
    t = _DictTarget({"step": 0})
    _save(ckpt, 7, {"step": 7})
    written_before = (temp_checkpoint_dir / "step_00000007.pt").stat().st_mtime_ns

    assert not ckpt.on_eval(t, 7, {"accuracy": 0.5})

    assert ckpt.best_step == 7
    assert ckpt.best_value == 0.5
    written_after = (temp_checkpoint_dir / "step_00000007.pt").stat().st_mtime_ns
    assert written_after == written_before
    # Recorded as the best, so retention protects it like any other best.
    for step in (100, 200):
        assert ckpt.maybe_save(t, step)
    assert ckpt.available_steps() == [7, 200]


def test_a_step_the_eval_just_saved_is_not_rewritten_by_the_cadence(
    temp_checkpoint_dir: Path,
) -> None:
    """The loop evaluates before it saves, so a best save can precede the cadence.

    The state is the same either way -- both run after the eval -- so the
    second write would only clobber the first and, for an async storer, race
    its in-flight write. A checkpoint from another process at that step is
    still foreign: ``save`` keeps refusing to overwrite it.
    """
    ckpt = _best_checkpointer(temp_checkpoint_dir, keep_last_n=1)
    t = _DictTarget({"step": 0})
    assert ckpt.on_eval(t, 100, {"accuracy": 0.5})
    written_before = (temp_checkpoint_dir / "step_00000100.pt").stat().st_mtime_ns

    assert ckpt.maybe_save(t, 100)

    written_after = (temp_checkpoint_dir / "step_00000100.pt").stat().st_mtime_ns
    assert written_after == written_before
    assert ckpt.available_steps() == [100]
    foreign = _best_checkpointer(temp_checkpoint_dir)
    with pytest.raises(RuntimeError, match="would overwrite"):
        foreign.save(t, 100)


def test_best_survives_a_resume(temp_checkpoint_dir: Path) -> None:
    """A fresh checkpointer over the same directory keeps protecting the best.

    Without this the resumed run's first eval becomes "best" whatever its
    value, and ``keep_last_n`` then prunes the checkpoint that actually was.
    """
    first = _best_checkpointer(temp_checkpoint_dir, keep_last_n=1)
    t = _DictTarget({"step": 0})
    assert first.on_eval(t, 50, {"accuracy": 0.9})
    assert first.maybe_save(t, 100)

    resumed = _best_checkpointer(temp_checkpoint_dir, keep_last_n=1)
    assert resumed.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert resumed.best_step == 50
    assert resumed.best_value == 0.9
    # A worse eval neither saves nor displaces the restored best...
    assert not resumed.on_eval(t, 150, {"accuracy": 0.8})
    assert resumed.maybe_save(t, 200)
    assert resumed.available_steps() == [50, 200]
    # ...and a better one supersedes it as before.
    assert resumed.on_eval(t, 250, {"accuracy": 0.95})
    assert resumed.maybe_save(t, 300)
    assert resumed.available_steps() == [250, 300]


def test_a_recorded_best_whose_checkpoint_is_gone_is_forgotten(
    temp_checkpoint_dir: Path,
) -> None:
    """The record names a checkpoint; if none is on disk it protects nothing."""
    first = _best_checkpointer(temp_checkpoint_dir)
    t = _DictTarget({"step": 0})
    assert first.on_eval(t, 50, {"accuracy": 0.9})
    (temp_checkpoint_dir / "step_00000050.pt").unlink()

    resumed = _best_checkpointer(temp_checkpoint_dir)
    assert not resumed.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert resumed.best_step is None
    assert resumed.on_eval(t, 60, {"accuracy": 0.1})


def test_a_recorded_best_for_another_metric_is_ignored(
    temp_checkpoint_dir: Path,
) -> None:
    """Switching ``best_metric`` between runs starts the comparison afresh."""
    first = _best_checkpointer(temp_checkpoint_dir)
    t = _DictTarget({"step": 0})
    assert first.on_eval(t, 50, {"accuracy": 0.9})

    cfg = Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=100)
    cfg.best_metric = "loss"
    cfg.best_mode = "min"
    resumed = cfg.make()
    assert resumed.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert resumed.best_step is None
    assert resumed.on_eval(t, 60, {"loss": 5.0})


@pytest.mark.parametrize("absent", ["metric", "mode"])
def test_a_best_record_that_does_not_say_what_it_compared_is_ignored(
    temp_checkpoint_dir: Path,
    absent: str,
) -> None:
    first = _best_checkpointer(temp_checkpoint_dir)
    assert first.on_eval(_DictTarget({}), 50, {"accuracy": 0.9})
    path = temp_checkpoint_dir / "best.json"
    record = json_loads(path.read_text(), dict[str, object])
    del record[absent]
    path.write_text(json_dumps(record))

    resumed = _best_checkpointer(temp_checkpoint_dir)
    assert resumed.load(_DictTarget({}), max_steps=1e9, guard=False)
    assert resumed.best_step is None


def test_on_eval_follows_the_rank_agreed_verdict(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank saves when rank 0 says the metric improved.

    The loop's eval scalars are per-rank (``total_loss`` is a local mean), so
    a local comparison lets one rank enter the collective write while another
    returns -- the barrier then hangs. Rank 0's verdict is broadcast instead.
    """
    ckpt = _best_checkpointer(temp_checkpoint_dir)
    t = _DictTarget({"step": 0})
    assert ckpt.on_eval(t, 7, {"accuracy": 0.5})

    # Rank 0's answers to the two collectives: "improved", then "exists".
    rank_zero_verdicts = [True, False]

    def broadcast_rank_zero(shared: list[bool | None], src: int) -> None:
        del src
        if shared[0] is not None:
            shared[0] = rank_zero_verdicts.pop(0)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast_rank_zero)

    # Locally 0.4 is worse than 0.5, but rank 0 disagrees and its view wins.
    assert ckpt.on_eval(t, 14, {"accuracy": 0.4})
    assert not rank_zero_verdicts
    assert ckpt.available_steps() == [7, 14]


# -- completeness: resume + collisions skip crashed partials ---------------


def _incomplete_shard(checkpoint_dir: Path, step: int) -> Path:
    """Create a shard directory without its ``.metadata`` completeness marker."""
    shard = checkpoint_dir / f"step_{step:08d}.pt"
    shard.mkdir(parents=True)
    return shard


def test_prune_ignores_incomplete_checkpoints(temp_checkpoint_dir: Path) -> None:
    """Retention counts and deletes only complete checkpoints.

    A partial (crashed, or an in-flight async write) must not count toward
    keep_last_n nor be deleted out from under its writer. With keep_last_n=2 and
    two complete + one incomplete checkpoint, both complete ones survive and the
    partial is left untouched.
    """
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            keep_last_n=2,
        ),
    )
    _save(ckpt, 10, {"step": 10})
    partial = _incomplete_shard(temp_checkpoint_dir, 20)
    _save(ckpt, 30, {"step": 30})

    # Saving 30 prunes complete checkpoints to the newest 2 -> {10, 30} both kept
    # (the partial 20 is neither counted nor deleted).
    assert ckpt.available_steps() == [10, 30]
    (partial / ".metadata").touch()
    assert ckpt.available_steps() == [10, 20, 30]


def test_load_falls_back_past_incomplete_latest(temp_checkpoint_dir: Path) -> None:
    """A crashed latest shard is skipped; resume gets the last good checkpoint."""
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
    )
    _save(ckpt, 10, {"step": 10})
    _save(ckpt, 20, {"step": 20})
    crashed = _incomplete_shard(temp_checkpoint_dir, 30)

    assert ckpt.available_steps() == [10, 20]
    assert _load(temp_checkpoint_dir, save_every=10)["step"] == 20
    (crashed / ".metadata").touch()
    assert ckpt.available_steps() == [10, 20, 30]


def test_load_guard_detects_checkpoint_at_max_steps(temp_checkpoint_dir: Path) -> None:
    _save(
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
        ),
        1,
        {"step": 1},
    )
    _save(
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
        ),
        5,
        {"step": 5},
    )
    resumed = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, resume_step=1),
    )

    with pytest.raises(RuntimeError, match="overwrite"):
        resumed.load(_DictTarget({}), max_steps=5, guard=True)


def test_load_guard_detects_overlap(temp_checkpoint_dir: Path) -> None:
    _save(
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
        ),
        10,
        {"step": 10},
    )
    _save(
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
        ),
        20,
        {"step": 20},
    )
    # Fresh run (resume=False, start_step=0): future saves would overwrite 10, 20.
    fresh = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            resume=False,
        ),
    )
    with pytest.raises(RuntimeError, match="would overwrite existing"):
        fresh.load(_DictTarget({}), max_steps=20, guard=True)
    # Resuming from step 20: only steps > 20 are checked, none exist -> no raise.
    resumed = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            resume_step=20,
        ),
    )
    assert resumed.load(_DictTarget({}), max_steps=100, guard=True)


def test_load_guard_ignores_incomplete(temp_checkpoint_dir: Path) -> None:
    """A crashed partial is overwritable, not work worth protecting."""
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            resume=False,
        ),
    )
    crashed = _incomplete_shard(temp_checkpoint_dir, 20)
    # No complete checkpoint collides, so the guard does not halt the run.
    assert ckpt.load(_DictTarget({}), max_steps=100, guard=True) is False
    (crashed / ".metadata").touch()
    with pytest.raises(RuntimeError, match="would overwrite existing"):
        ckpt.load(_DictTarget({}), max_steps=100, guard=True)


def test_load_guard_finite_with_inf_max_steps(temp_checkpoint_dir: Path) -> None:
    _save(
        Checkpointer(
            Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=10),
        ),
        10,
        {"step": 10},
    )
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            resume=False,
        ),
    )
    with pytest.raises(RuntimeError, match="would overwrite existing"):
        ckpt.load(_DictTarget({}), max_steps=float("inf"), guard=True)


# -- distributed / sharded capability --------------------------------------


@pytest.mark.compute_distributed
def test_dtensor_state_saves_complete_directory(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """DTensor-bearing state writes a complete distributed-checkpoint directory.

    Completeness marker (``.metadata``) is written last, distinguishing a
    finished checkpoint from a crashed partial.
    """
    del single_rank_group
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=1),
    )
    fake = nn.Linear(4, 4)
    # Pin a CPU mesh: the gloo group is CPU, and an auto mesh resolves to MPS
    # on Apple silicon, where torch's DeviceMesh setup calls the missing
    # torch.mps.is_initialized and raises.
    fully_shard(fake, mesh=init_device_mesh("cpu", (1,)))
    _save(ckpt, 0, {"model": fake.state_dict()})

    ckpt_dir = temp_checkpoint_dir / "step_00000000.pt"
    assert ckpt_dir.is_dir(), "DTensor save must create a directory"
    assert (ckpt_dir / ".metadata").exists(), "completeness marker missing"
    assert any(f.suffix == ".distcp" for f in ckpt_dir.iterdir()), "no shard data"
    assert ckpt.available_steps() == [0]


@pytest.mark.compute_distributed
def test_distributed_save_barriers(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A distributed save must barrier so ranks stay in lockstep."""
    del single_rank_group
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=1),
    )
    fake = nn.Linear(4, 4)
    # CPU mesh (see test_dtensor_state_saves_complete_directory): gloo is CPU
    # and an auto mesh hits the MPS DeviceMesh-setup crash on Apple silicon.
    fully_shard(fake, mesh=init_device_mesh("cpu", (1,)))

    calls: list[str] = []
    orig = dist.barrier

    def spy(*args: object, **kwargs: object) -> object:
        del args
        calls.append("barrier")
        group = kwargs.get("group")
        assert group is None
        return orig()

    monkeypatch.setattr(dist, "barrier", spy)
    _save(ckpt, 0, {"model": fake.state_dict()})
    assert calls, "distributed save must call dist.barrier()"


def test_a_rank_refuses_to_resume_where_another_starts_fresh(
    temp_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ckpt = Checkpointer(Checkpointer.Config(working_dir=temp_checkpoint_dir))
    _save(ckpt, 3, {"x": 3})

    def gather(steps: list[int | None], step: int | None) -> None:
        steps[:] = [step, None]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    target = _DictTarget({})
    with pytest.raises(UnlikeResumeError) as error:
        ckpt.load(target, max_steps=1e9)
    assert str(error.value) == (
        f"Ranks would resume from different steps of {temp_checkpoint_dir}: [3, None], "
        "by rank; None starts fresh. Copy the checkpoint to every machine's disk."
    )
    assert target.loaded is None


def test_resuming_from_step_zero_is_not_resuming_from_the_latest(
    temp_checkpoint_dir: Path,
) -> None:
    config = Checkpointer.Config(working_dir=temp_checkpoint_dir)
    _save(Checkpointer(config), 1, {"x": 1})
    config.resume_step = 0
    with pytest.raises(RuntimeError) as error:
        Checkpointer(config).load(_DictTarget({}), max_steps=1e9, guard=False)
    assert str(error.value) == (
        f"resume_step=0 requested but not found in {temp_checkpoint_dir} "
        "(available=[1]). Verify the checkpoint location and step."
    )
    _save(Checkpointer(config), 0, {"x": 0})
    target = _DictTarget({})
    assert Checkpointer(config).load(target, max_steps=1e9, guard=False)
    assert target.loaded == {"x": 0}


@pytest.mark.compute_distributed
def test_ranks_that_find_other_checkpoints_all_refuse_to_resume(
    warm_pools: WarmPoolGetter,
    tmp_path: Path,
) -> None:
    for rank in range(2):
        _save(_on_this_ranks_disk(tmp_path, rank), 3, {"x": rank})
    pool = warm_pools({"dp": 2})
    pool(functools.partial(_resume_from_this_ranks_disk, tmp_path))
    assert [(tmp_path / f"{rank}.txt").read_text() for rank in range(2)] == ["True"] * 2

    # As on the machine of rank 1 alone, which wrote none of them.
    (tmp_path / "1" / "step_00000003.pt").unlink()
    pool(functools.partial(_resume_from_this_ranks_disk, tmp_path))
    for rank in range(2):
        assert (tmp_path / f"{rank}.txt").read_text() == (
            f"Ranks would resume from different steps of {tmp_path / str(rank)}: "
            "[3, None], by rank; None starts fresh. Copy the checkpoint to every "
            "machine's disk."
        )


def _on_this_ranks_disk(root: Path, rank: int) -> Checkpointer:
    config = Checkpointer.Config(working_dir=root / str(rank), save_every=1)
    return Checkpointer(config)


def _resume_from_this_ranks_disk(root: Path, mesh: DeviceMesh) -> None:
    """Resume from a directory of this rank's own; write down how that went."""
    rank = mesh.get_rank()
    try:
        resumed = _on_this_ranks_disk(root, rank).load(_DictTarget({}), max_steps=1e9)
        outcome = str(resumed)
    except UnlikeResumeError as error:
        outcome = str(error)
    (root / f"{rank}.txt").write_text(outcome)


def test_partial_shard_not_loadable(temp_checkpoint_dir: Path) -> None:
    """A directory missing its completeness marker must not be returned."""
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, save_every=1),
    )
    partial = _incomplete_shard(temp_checkpoint_dir, 0)
    assert ckpt.load(_DictTarget({}), max_steps=1e9, guard=False) is False
    assert ckpt.available_steps() == []
    (partial / ".metadata").touch()
    assert ckpt.available_steps() == [0]


# -- DTensor-safe checkpointing (round-trip / resharding) ------------------


# -- async storage ---------------------------------------------------------


@pytest.mark.compute_distributed
def test_async_storage_roundtrip(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """AsyncLocalStateDictStorer save/load returns identical state, once flushed."""
    del single_rank_group
    storage = AsyncLocalStateDictStorer()
    path = temp_checkpoint_dir / "step_0.pt"
    storage.write(path, {"x": torch.tensor([1, 2, 3])})
    # The in-flight write reports incomplete without blocking (hot path free).
    assert not storage.is_complete(path)
    # flush() awaits the write; afterwards the checkpoint is durable.
    storage.flush()
    assert storage.is_complete(path)
    loaded: dict[str, object] = {
        **storage.read(path, {"x": torch.zeros(3, dtype=torch.long)}),
    }
    value = loaded["x"]
    assert isinstance(value, Tensor)
    assert torch.equal(value, torch.tensor([1, 2, 3]))


@pytest.mark.compute_distributed
def test_async_reads_a_sync_written_plain_file(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """Toggling async_save on must still load a prior sync run's ``.pt`` file.

    Sync ``SyncLocalStateDictStorer`` writes plain state as a ``.pt`` file; async always
    writes DCP dirs. ``AsyncLocalStateDictStorer.read`` must dispatch on the on-disk format,
    not assume its own -- else a sync->async resume fails to load.
    """
    del single_rank_group
    path = temp_checkpoint_dir / "step_0.pt"
    SyncLocalStateDictStorer().write(path, {"x": torch.tensor([7, 8, 9])})
    assert path.is_file(), "sync plain write should be a .pt file, not a dir"

    loaded = AsyncLocalStateDictStorer().read(
        path,
        {"x": torch.zeros(3, dtype=torch.long)},
    )
    assert torch.equal(_tensor(loaded["x"]), torch.tensor([7, 8, 9]))


def test_plain_file_read_stages_before_destination_restore(
    temp_checkpoint_dir: Path,
) -> None:
    """Plain-file reads stage on CPU before each receiver restores its own leaves."""
    path = temp_checkpoint_dir / "step_0.pt"
    SyncLocalStateDictStorer().write(path, {"x": torch.ones(4)})

    loaded = SyncLocalStateDictStorer().read(path, {"x": torch.zeros(4)})

    assert _tensor(loaded["x"]).device.type == "cpu"


@pytest.mark.gpu_torch_cuda
def test_plain_file_load_uses_receiver_placement(temp_checkpoint_dir: Path) -> None:
    """CPU-staged state is placed by a receiver on its selected CUDA rank."""
    if torch.cuda.device_count() < 2:
        pytest.skip("needs >= 2 CUDA devices to test receiver placement")

    path = temp_checkpoint_dir / "step_00000000.pt"
    with torch.cuda.device(0):
        SyncLocalStateDictStorer().write(path, {"x": torch.ones(4, device="cuda")})

    class PlacementTarget(_DictTarget):
        """Places CPU-staged state on the receiver's selected CUDA device."""

        def __init__(self) -> None:
            super().__init__({"x": torch.zeros(4, device="cuda:1")})

        @override
        def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
            staged = _tensor(state_dict["x"])
            assert staged.device.type == "cpu"
            self.loaded = {"x": staged.to(_tensor(self._state["x"]).device)}

    target = PlacementTarget()
    ckpt = Checkpointer(
        Checkpointer.Config(working_dir=temp_checkpoint_dir, resume_step=0),
    )
    with torch.cuda.device(1):
        assert ckpt.load(target, max_steps=1e9, guard=False)
    assert target.loaded is not None
    placed = _tensor(target.loaded["x"])
    assert placed.device == torch.device("cuda:1")
    assert torch.equal(placed.cpu(), torch.ones(4))


def test_plain_read_preserves_cpu_rng_state(temp_checkpoint_dir: Path) -> None:
    """A ``.pt`` load must keep the torch RNG blob a CPU ``ByteTensor``.

    ``torch.get_rng_state()`` returns a CPU ``uint8`` tensor; ``torch.set_rng_state``
    rejects anything else. Plain-file reads stage the complete state tree on CPU, so
    the RNG blob remains usable before the receiver restores model and optimizer leaves.
    """
    path = temp_checkpoint_dir / "step_0.pt"
    rng = torch.get_rng_state()
    torch.save({"rng": {"torch": rng}, "weight": torch.zeros(3)}, path)

    loaded: dict[str, object] = {
        **_read_checkpoint(path, {"rng": {"torch": torch.get_rng_state()}}),
    }

    rng_state = cast(dict[str, object], loaded["rng"])
    restored = rng_state["torch"]
    assert isinstance(restored, Tensor)
    assert restored.device.type == "cpu", (
        f"RNG state must stay on CPU, got {restored.device}"
    )
    # The real contract: the restored state must be accepted by torch.
    torch.set_rng_state(restored)


@pytest.mark.compute_distributed
def test_async_storage_runs_after_write_callback_post_durability(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """Write's after_write callback runs only once the bytes are durable.

    This is how retention rides the async pipeline: the prune callback fires on
    the background thread after the checkpoint lands, so it sees its own write
    complete -- no trailing-by-one, no separate end-of-run reconcile.
    """
    del single_rank_group
    storage = AsyncLocalStateDictStorer()
    path = temp_checkpoint_dir / "step_0.pt"
    saw_complete: list[bool] = []
    storage.write(
        path,
        {"x": torch.tensor([1])},
        after_write=lambda: saw_complete.append(storage.is_complete(path)),
    )
    storage.flush()
    assert saw_complete == [True], "after_write ran before the write was durable"


@pytest.mark.compute_distributed
def test_async_storage_state_safe_to_mutate_after_write(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """The contract: ``write`` captures state synchronously (staged to CPU).

    Mutating the source tensors after ``write`` returns must not corrupt the
    checkpoint -- the async stager has already snapshotted.
    """
    del single_rank_group
    storage = AsyncLocalStateDictStorer()
    path = temp_checkpoint_dir / "step_0.pt"
    src = torch.tensor([1, 2, 3])
    storage.write(path, {"x": src})
    src.add_(100)  # Mutate after write returns.
    loaded: dict[str, object] = {
        **storage.read(path, {"x": torch.zeros(3, dtype=torch.long)}),
    }
    value = loaded["x"]
    assert isinstance(value, Tensor)
    assert torch.equal(value, torch.tensor([1, 2, 3])), "stale snapshot"
    storage.flush()


@pytest.mark.compute_distributed
def test_async_checkpointer_end_to_end(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """A Checkpointer with async_save persists and resumes through the policy."""
    del single_rank_group
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            storer=AsyncLocalStateDictStorer.Config(),
        ),
    )
    ckpt.save(_DictTarget({"step": torch.tensor([10])}), 10)
    # load() flushes the in-flight async write, then restores.
    target = _DictTarget({"step": torch.zeros(1, dtype=torch.long)})
    assert ckpt.load(target, max_steps=1e9, guard=False)
    assert target.loaded is not None
    step = target.loaded["step"]
    assert isinstance(step, Tensor)
    assert int(step[0]) == 10
    assert ckpt.available_steps() == [10]  # Now flushed -> visible.


@pytest.mark.compute_distributed
def test_async_retention_enforced_after_flush_no_close(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """Retention rides the async pipeline -- flush alone enforces keep_last_n.

    No ``close``: prune runs as each write's after_write callback, so after the
    final flush only the newest keep_last_n complete checkpoints remain.
    """
    del single_rank_group
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=temp_checkpoint_dir,
            save_every=10,
            keep_last_n=2,
            storer=AsyncLocalStateDictStorer.Config(),
        ),
    )
    for step in (10, 20, 30, 40):
        ckpt.save(_DictTarget({"step": torch.tensor([step])}), step)
    ckpt.close()
    assert ckpt.available_steps() == [30, 40]


class _DeferredStorer(SyncLocalStateDictStorer):
    class Config(Makes["_DeferredStorer"], SyncLocalStateDictStorer.Config):
        fail_flush: bool = False
        """Fail the deferred write instead of making it durable."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.fail_flush = config.fail_flush
        self.pending: tuple[Path, StateDict, Callable[[], None]] | None = None

    @override
    def write(
        self,
        path: Path,
        state_dict: StateDict,
        after_write: Callable[[], None] = lambda: None,
    ) -> None:
        self.flush()
        self.pending = path, state_dict, after_write

    @override
    def flush(self) -> None:
        if self.pending is None:
            return
        if self.fail_flush:
            raise OSError("injected deferred failure")
        path, state, after_write = self.pending
        super().write(path, state, after_write=after_write)
        self.pending = None


@pytest.mark.parametrize("fail_flush", [False, True])
def test_deferred_best_publication_waits_for_durability(
    tmp_path: Path,
    fail_flush: bool,
) -> None:
    _best_checkpointer(tmp_path).on_eval(_DictTarget({}), 1, {"accuracy": 0.5})
    record = (tmp_path / "best.json").read_bytes()
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.best_metric = "accuracy"
    config.keep_last_n = 1
    storer = _DeferredStorer.Config()
    storer.fail_flush = fail_flush
    config.storer = storer
    checkpoint = config.make()
    checkpoint.load(_DictTarget({}), max_steps=2)
    assert checkpoint.on_eval(_DictTarget({}), 2, {"accuracy": 0.9})
    assert checkpoint.best_step == 1
    assert (tmp_path / "best.json").read_bytes() == record
    if fail_flush:
        with pytest.raises(OSError, match="deferred failure"):
            checkpoint.close()
        assert checkpoint.best_step == 1
        assert (tmp_path / "best.json").read_bytes() == record
        assert checkpoint.available_steps() == [1]
    else:
        checkpoint.close()
        assert checkpoint.best_step == 2
        assert checkpoint.available_steps() == [2]


@pytest.mark.parametrize("deferred", [False, True])
def test_final_save_refreshes_own_best_state(tmp_path: Path, deferred: bool) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.best_metric = "accuracy"
    if deferred:
        config.storer = _DeferredStorer.Config()
    checkpoint = config.make()
    checkpoint.on_eval(_DictTarget({"epoch": 0}), 1, {"accuracy": 0.9})
    checkpoint.save(_DictTarget({"epoch": 1}), 1)
    checkpoint.close()
    assert _load(tmp_path) == {"epoch": 1}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("fail_write", [False, True])
def test_distributed_overwrite_invalidates_old_marker_for_fresh_readers(
    tmp_path: Path,
    single_rank_group: None,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    fail_write: bool,
) -> None:
    del single_rank_group
    path = tmp_path / "step_00000001.pt"
    path.mkdir()
    marker = path / ".metadata"
    marker.write_bytes(b"prior snapshot")
    (path / "stale_shard").mkdir()
    (path / "stale_shard" / "0.distcp").write_bytes(b"prior payload")
    state: StateDict = {
        "x": distribute_tensor(
            torch.ones(2),
            init_device_mesh("cpu", (1,)),
            [Shard(0)],
        ),
    }
    future: Future[object] = Future()
    complete_during_write: list[bool] = []
    callbacks: list[str] = []
    agreed: list[bool] = []
    original_broadcast = dist.broadcast_object_list

    def broadcast(errors: list[object], src: int) -> None:
        original_broadcast(errors, src=src)
        agreed.append(not marker.exists())

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)

    start_payloads = functools.partial(
        _start_replacement_payloads,
        path=path,
        agreed=agreed,
        complete_during_write=complete_during_write,
    )

    def async_save(state_dict: StateDict, *, checkpoint_id: str) -> Future[object]:
        start_payloads(state_dict, checkpoint_id=checkpoint_id)
        return future

    monkeypatch.setattr(
        state_dict_saver,
        "save",
        functools.partial(
            _finish_replacement_payloads,
            start_payloads=start_payloads,
            marker=marker,
            fail_write=fail_write,
        ),
    )
    monkeypatch.setattr(dcp, "async_save", async_save)
    storage: StateDictStorer = (
        AsyncLocalStateDictStorer() if asynchronous else SyncLocalStateDictStorer()
    )
    if fail_write and not asynchronous:
        with pytest.raises(OSError, match="payload failure"):
            storage.write(path, state, after_write=lambda: callbacks.append("done"))
    else:
        storage.write(path, state, after_write=lambda: callbacks.append("done"))
    if asynchronous:
        assert not SyncLocalStateDictStorer().is_complete(path)
        assert not AsyncLocalStateDictStorer().is_complete(path)
        if fail_write:
            future.set_exception(OSError("injected payload failure"))
            with pytest.raises(OSError, match="payload failure"):
                storage.flush()
        else:
            marker.write_bytes(b"replacement complete")
            future.set_result(None)
            storage.flush()
    assert complete_during_write == [False]
    assert SyncLocalStateDictStorer().is_complete(path) is not fail_write
    assert callbacks == ([] if fail_write else ["done"])
    if fail_write:
        config = Checkpointer.Config()
        config.working_dir = tmp_path
        resumed = config.make()
        assert resumed.available_steps() == []
        assert not resumed.load(_DictTarget({}), max_steps=2)


def _start_replacement_payloads(
    state_dict: StateDict,
    *,
    checkpoint_id: str,
    path: Path,
    agreed: list[bool],
    complete_during_write: list[bool],
) -> None:
    del state_dict
    assert Path(checkpoint_id) == path
    assert agreed == [True]
    complete_during_write.append(SyncLocalStateDictStorer().is_complete(path))
    assert list(path.iterdir()) == []
    (path / "0.distcp").write_bytes(b"partial replacement")


def _finish_replacement_payloads(
    state_dict: StateDict,
    *,
    checkpoint_id: str,
    start_payloads: functools.partial[None],
    marker: Path,
    fail_write: bool,
) -> None:
    start_payloads(state_dict, checkpoint_id=checkpoint_id)
    if fail_write:
        raise OSError("injected payload failure")
    marker.write_bytes(b"replacement complete")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_marker_invalidation_error_reaches_every_rank_before_payloads(
    tmp_path: Path,
    single_rank_group: None,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    rank: int,
) -> None:
    del single_rank_group
    path = tmp_path / "step_1.pt"
    path.mkdir()
    marker = path / ".metadata"
    marker.write_bytes(b"prior snapshot")
    state: StateDict = {
        "x": distribute_tensor(
            torch.ones(2),
            init_device_mesh("cpu", (1,)),
            [Shard(0)],
        ),
    }
    unlinks: list[Path] = []
    broadcasts: list[str | None] = []

    def fail_unlink(path: Path, *, missing_ok: bool = False) -> None:
        assert missing_ok
        unlinks.append(path)
        raise OSError("injected invalidation failure")

    def broadcast(errors: list[str | None], src: int) -> None:
        assert src == 0
        broadcasts.append(errors[0])
        errors[0] = "injected invalidation failure"

    def no_payloads(state_dict: StateDict, *, checkpoint_id: str) -> None:
        del state_dict, checkpoint_id
        pytest.fail("DCP started before marker invalidation succeeded")

    monkeypatch.setattr(checkpointer, "is_rank_zero", lambda: rank == 0)
    monkeypatch.setattr(Path, "unlink", fail_unlink)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(state_dict_saver, "save", no_payloads)
    monkeypatch.setattr(dcp, "async_save", no_payloads)
    storage: StateDictStorer = (
        AsyncLocalStateDictStorer() if asynchronous else SyncLocalStateDictStorer()
    )
    with pytest.raises(OSError, match="invalidation failure"):
        storage.write(path, state)
    assert unlinks == ([marker] if rank == 0 else [])
    assert broadcasts == (["injected invalidation failure"] if rank == 0 else [None])
    assert marker.read_bytes() == b"prior snapshot"


def test_async_storer_reports_pending_future_until_flush() -> None:
    storage = AsyncLocalStateDictStorer()
    future: Future[object] = Future()

    assert storage._pending is None
    storage._pending = future
    assert storage._pending is not None
    future.set_result(None)
    assert storage._pending is not None

    storage.flush()

    assert storage._pending is None


def test_async_pending_overwrite_is_incomplete_without_join(tmp_path: Path) -> None:
    path = tmp_path / "step_1.pt"
    path.mkdir()
    (path / ".metadata").write_bytes(b"old completion marker")
    storage = AsyncLocalStateDictStorer()
    storage._pending = Future()
    storage._pending_path = path
    assert not storage.is_complete(path)
    assert not storage._pending.done()


def test_an_async_save_ends_with_its_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torch may answer with a pair of futures; only the upload means durable."""
    path = tmp_path / "step_1.pt"
    upload: Future[object] = Future()

    def async_save(state_dict: StateDict, *, checkpoint_id: str) -> SimpleNamespace:
        _completed_async_save(state_dict, checkpoint_id=checkpoint_id)
        return SimpleNamespace(upload_completion=upload)

    monkeypatch.setattr(dcp, "async_save", async_save)
    after: list[bool] = []
    storage = AsyncLocalStateDictStorer()
    storage.write(path, {}, after_write=lambda: after.append(True))

    assert not storage.is_complete(path)
    upload.set_result(None)
    storage.flush()

    assert storage.is_complete(path)
    assert after == [True]


def test_storer_defaults_to_sync() -> None:
    """The default storer is synchronous local disk -- async is opt-in."""
    storer = Checkpointer.Config(working_dir="/scratch/checkpoints").make().storage
    assert isinstance(storer, SyncLocalStateDictStorer)


@pytest.mark.compute_distributed
def test_async_is_complete_is_pure_no_join(
    temp_checkpoint_dir: Path,
    single_rank_group: None,
) -> None:
    """is_complete must not join the in-flight write (keeps async overlap).

    After ``write`` returns, the background write is still pending; querying
    completeness of OTHER paths (as retention/collision do) must not block on
    it. Asserts the pending future is unresolved after a prune-style scan, so
    the disk write genuinely overlaps subsequent work.
    """
    del single_rank_group
    storage = AsyncLocalStateDictStorer()
    (temp_checkpoint_dir / "step_0.pt").mkdir()
    (temp_checkpoint_dir / "step_0.pt" / ".metadata").write_bytes(b"x")  # Prior, done.

    storage.write(temp_checkpoint_dir / "step_10.pt", {"x": torch.tensor([10])})
    # Inspect every checkpoint's completeness (what _prune/_list does)...
    _ = storage.is_complete(temp_checkpoint_dir / "step_0.pt")
    _ = storage.is_complete(temp_checkpoint_dir / "step_10.pt")
    # ...and the in-flight write must still be unjoined (overlap preserved).
    assert storage._pending is not None, "is_complete joined the write -> no overlap"
    storage.flush()
    assert storage._pending is None


# A deadlock is two ranks reaching different collective sequences, which comparing the
# returned lists exposes. Broadcasts leave rank 0's payload.
def _run_as_rank(
    rank: int,
    monkeypatch: pytest.MonkeyPatch,
    run: Callable[[], None],
) -> list[str]:
    """Run ``run`` as ``rank`` of a two-rank group; return its collectives in order."""
    calls: list[str] = []

    def broadcast(objects: list[object], src: int) -> None:
        assert src == 0
        del objects
        calls.append("broadcast")

    def gather(errors: list[str | None], error: str | None) -> None:
        del error
        calls.append("all_gather")
        errors[:] = [None, None]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dist, "is_initialized", lambda: True)
        patch.setattr(dist, "get_rank", lambda: rank)
        patch.setattr(dist, "get_world_size", lambda: 2)
        patch.setattr(checkpointer, "is_rank_zero", lambda: rank == 0)
        patch.setattr(dist, "barrier", lambda: calls.append("barrier"))
        patch.setattr(dist, "broadcast_object_list", broadcast)
        patch.setattr(dist, "all_gather_object", gather)
        run()
    del monkeypatch
    return calls


def _completed_async_save(
    state_dict: StateDict,
    *,
    checkpoint_id: str,
) -> Future[object]:
    """Stand in for ``dcp.async_save``: write the completion marker, already done."""
    del state_dict
    Path(checkpoint_id).mkdir(parents=True, exist_ok=True)
    (Path(checkpoint_id) / ".metadata").write_bytes(b"done")
    done: Future[object] = Future()
    done.set_result(None)
    return done


def _ignore_load(state_dict: StateDict, *, checkpoint_id: str) -> None:
    del state_dict, checkpoint_id


def _async_saves_then_load(working_dir: Path) -> None:
    """Two forced async saves with ``keep_last_n=1``, a close, then a resume."""
    ckpt = Checkpointer(
        Checkpointer.Config(
            working_dir=working_dir,
            save_every=1,
            keep_last_n=1,
            storer=AsyncLocalStateDictStorer.Config(),
        ),
    )
    for step in (1, 2):
        ckpt.save(_DictTarget({"x": torch.tensor([step])}), step)
    ckpt.close()
    assert ckpt.load(_DictTarget({"x": torch.zeros(1)}), max_steps=1e9, guard=False)


def test_async_save_prune_and_load_reach_the_same_collectives_on_every_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prune is rank-0-only; a collective inside it would strand rank 1."""
    monkeypatch.setattr(dcp, "async_save", _completed_async_save)
    monkeypatch.setattr(state_dict_loader, "load", _ignore_load)
    sequences = [
        _run_as_rank(
            rank,
            monkeypatch,
            functools.partial(_async_saves_then_load, tmp_path / str(rank)),
        )
        for rank in (0, 1)
    ]
    assert sequences[0] == sequences[1]
    assert "barrier" in sequences[0]
    # Retention ran on rank 0 alone: only its directory dropped the older step.
    assert sorted(p.name for p in (tmp_path / "0").iterdir()) == ["step_00000002.pt"]
    assert sorted(p.name for p in (tmp_path / "1").iterdir()) == [
        "step_00000001.pt",
        "step_00000002.pt",
    ]


def test_a_sharded_resume_loads_into_the_targets_live_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DCP reshards into the template it is handed: the target's current state.

    A world-size change resumes correctly because that template is sharded for
    THIS world; the restored blob must then reach ``load_state_dict``.
    """
    path = tmp_path / "step_00000003.pt"
    path.mkdir()
    (path / ".metadata").write_bytes(b"done")
    live: dict[str, object] = {"model": torch.zeros(2), "opt": torch.zeros(3)}
    templates: list[StateDict] = []

    def load(state_dict: StateDict, *, checkpoint_id: str) -> None:
        assert Path(checkpoint_id) == path
        templates.append(state_dict)
        state_dict["model"] = torch.ones(2)

    monkeypatch.setattr(state_dict_loader, "load", load)
    target = _DictTarget(live)

    assert Checkpointer(Checkpointer.Config(working_dir=tmp_path)).load(
        target,
        max_steps=1e9,
        guard=False,
    )

    [template] = templates
    assert template["opt"] is live["opt"]
    assert target.loaded is not None
    assert torch.equal(_tensor(target.loaded["model"]), torch.ones(2))
    assert target.loaded["opt"] is live["opt"]


def test_async_failed_join_releases_pending_state(tmp_path: Path) -> None:
    storage = AsyncLocalStateDictStorer()
    future: Future[object] = Future()
    future.set_exception(OSError("injected failure"))
    storage._pending = future
    storage._pending_path = tmp_path / "checkpoint"
    callbacks: list[int] = []
    storage._after_write = lambda: callbacks.append(1)
    with pytest.raises(OSError, match="injected failure"):
        storage.flush()
    storage.flush()
    assert storage._pending is None
    assert storage._pending_path is None
    assert callbacks == []


def test_async_failed_after_write_surfaces_at_flush(tmp_path: Path) -> None:
    storage = AsyncLocalStateDictStorer()
    future: Future[object] = Future()
    future.set_result(None)
    storage._pending = future
    storage._pending_path = tmp_path / "checkpoint"
    storage._pending_path.mkdir()

    def fail() -> None:
        raise OSError("retention failed")

    storage._after_write = fail
    with pytest.raises(OSError, match=r"^retention failed$"):
        storage.flush()
    storage.flush()
    assert storage._pending is None


def test_sync_plain_write_failure_removes_its_temp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "step_0.pt"
    temp = path.with_suffix(".pt.tmp")

    def fail_rename(self: Path, target: Path) -> Path:
        del self, target
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "rename", fail_rename)
    with pytest.raises(OSError, match="rename failed"):
        SyncLocalStateDictStorer().write(path, {"x": torch.tensor([1])})
    assert not temp.exists()
    assert not path.exists()


@pytest.mark.usefixtures("single_rank_group")
def test_ranks_name_the_checkpoint_a_full_disk_stopped(tmp_path: Path) -> None:
    path = tmp_path / "step_00000002.pt"
    path.with_suffix(".pt.tmp").symlink_to("/dev/full")
    with pytest.raises(OSError, match=rf"{re.escape(str(path))}.*No space left"):
        SyncLocalStateDictStorer().write(path, {"step": 2})


@pytest.mark.usefixtures("single_rank_group")
def test_ranks_name_the_checkpoint_a_background_write_lost(tmp_path: Path) -> None:
    path = tmp_path / "step_00000002.pt"
    storer = AsyncLocalStateDictStorer()
    storer.write(path, {"x": torch.ones(2)})
    assert storer._pending is not None
    storer._pending.result()
    failed: Future[object] = Future()
    failed.set_exception(OSError("No space left on device"))
    storer._pending = failed
    with pytest.raises(OSError, match=rf"{re.escape(str(path))}.*No space left"):
        storer.flush()


@pytest.mark.usefixtures("single_rank_group")
def test_ranks_name_the_sharded_checkpoint_a_full_disk_stopped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "step_00000002.pt"
    error = CheckpointException("write", {})
    monkeypatch.setattr(state_dict_saver, "save", mock.Mock(side_effect=error))
    state = distribute_tensor(torch.ones(2), init_device_mesh("cpu", (1,)))
    with pytest.raises(CheckpointException) as failure:
        SyncLocalStateDictStorer().write(path, {"x": state})
    assert failure.value.__notes__ == [f"The checkpoint was {path}."]


def test_one_process_names_the_checkpoint_a_background_write_lost(
    tmp_path: Path,
) -> None:
    storer = AsyncLocalStateDictStorer()
    storer._pending = Future()
    storer._pending.set_exception(OSError("No space left on device"))
    storer._pending_path = tmp_path
    with pytest.raises(OSError, match="No space left") as failure:
        storer.flush()
    assert failure.value.__notes__ == [f"The checkpoint was {tmp_path}."]


@pytest.mark.usefixtures("single_rank_group")
@pytest.mark.parametrize("lost", [False, True])
def test_a_rank_that_failed_finishes_its_write_without_its_peers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    lost: bool,
) -> None:
    for name in ("barrier", "all_gather_object"):
        monkeypatch.setattr(dist, name, mock.Mock(side_effect=AssertionError(name)))
    storer = AsyncLocalStateDictStorer()
    storer._pending = Future()
    if lost:
        storer._pending.set_exception(OSError("No space left on device"))
    else:
        storer._pending.set_result(None)
    storer._pending_path = tmp_path
    pruned: list[bool] = []
    storer._after_write = lambda: pruned.append(True)

    def fail() -> None:
        try:
            raise RuntimeError("this rank broke")
        finally:
            storer.flush()

    with pytest.raises(OSError if lost else RuntimeError):
        fail()
    assert pruned == ([] if lost else [True])


@pytest.mark.usefixtures("single_rank_group")
def test_ranks_name_the_checkpoint_whose_retention_failed(tmp_path: Path) -> None:
    storer = AsyncLocalStateDictStorer()
    storer._pending = Future()
    storer._pending.set_result(None)
    storer._pending_path = tmp_path

    def fail() -> None:
        raise OSError("retention failed")

    storer._after_write = fail
    with pytest.raises(OSError, match=rf"{re.escape(str(tmp_path))}.*retention failed"):
        storer.flush()


def test_a_background_save_logs_size_and_duration(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (tmp_path / "shard").open("wb") as shard:
        shard.truncate(3 * 1024**2 // 2)
    storer = AsyncLocalStateDictStorer()
    storer._pending = Future()
    storer._pending.set_result(None)
    storer._pending_path = tmp_path
    storer._pending_start = 10.0
    monkeypatch.setattr(time, "perf_counter", lambda: 12.5)
    with caplog.at_level(logging.INFO):
        storer.flush()
    assert caplog.messages == [f"Saved async checkpoint -> {tmp_path} (1.5 MB, 2.50s)."]
    # The next join must not run this write's retention again.
    assert storer._after_write() is None


def test_a_full_disk_is_named_and_leaves_the_last_checkpoint(tmp_path: Path) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.keep_last_n = 1
    checkpoint = config.make()
    checkpoint.save(_DictTarget({"step": 1}), 1)
    path = tmp_path / "step_00000002.pt"
    path.with_suffix(".pt.tmp").symlink_to("/dev/full")
    with pytest.raises(OSError, match="No space left on device") as failure:
        checkpoint.save(_DictTarget({"step": 2}), 2)
    assert failure.value.__notes__ == [f"The checkpoint was {path}."]
    assert failure.value.errno == errno.ENOSPC
    assert [entry.name for entry in tmp_path.iterdir()] == ["step_00000001.pt"]
    restored = _DictTarget({})
    assert config.make().load(restored, max_steps=9)
    assert restored.loaded == {"step": 1}


def test_a_checkpoint_is_on_disk_before_it_has_its_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Renamed first, a crash of the machine could leave the name on an empty file.
    path = tmp_path / "step_1.pt"
    synced: list[tuple[bool, int]] = []
    fsync = os.fsync

    def recorded(descriptor: int) -> None:
        synced.append((path.exists(), os.fstat(descriptor).st_size))
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", recorded)
    SyncLocalStateDictStorer().write(path, {"x": torch.ones(3)})
    assert synced == [(False, path.stat().st_size)]


def test_checkpoint_paths_have_one_canonical_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    config = Checkpointer.Config()
    config.working_dir = "~/checkpoints"
    checkpoint = config.make()
    checkpoint.save(_DictTarget({"step": 1}), 1)
    assert checkpoint.checkpoint_dir == tmp_path / "checkpoints"
    assert checkpoint.available_steps() == [1]
    assert config.make().load(_DictTarget({}), max_steps=1)


def test_rewind_does_not_adopt_a_future_best(tmp_path: Path) -> None:
    checkpoint = _best_checkpointer(tmp_path)
    checkpoint.save(_DictTarget({}), 2)
    checkpoint.on_eval(_DictTarget({}), 4, {"accuracy": 0.9})
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.best_metric = "accuracy"
    config.resume_step = 2
    config.allow_checkpoint_overwrite = True
    resumed = config.make()
    assert resumed.load(_DictTarget({}), max_steps=5)
    assert resumed.best_step is None


def test_fresh_trajectory_cannot_inherit_prior_best_on_later_resume(
    tmp_path: Path,
) -> None:
    _best_checkpointer(tmp_path).on_eval(_DictTarget({}), 2, {"accuracy": 0.9})
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.best_metric = "accuracy"
    config.resume = False
    config.allow_checkpoint_overwrite = True
    fresh = config.make()
    assert not fresh.load(_DictTarget({}), max_steps=3)
    fresh.save(_DictTarget({}), 2)
    resumed = _best_checkpointer(tmp_path)
    assert resumed.load(_DictTarget({}), max_steps=3)
    assert resumed.best_step is None


def test_inventory_accepts_only_the_configured_filename_spelling(
    tmp_path: Path,
) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    config.filename = "step_{step}.pt"
    (tmp_path / "step_100.pt").write_bytes(b"x")
    (tmp_path / "step_0100.pt").write_bytes(b"x")
    assert config.make().available_steps() == [100]


def test_standalone_checkpointer_requires_an_explicit_destination() -> None:
    with pytest.raises(ValueError, match="base_dir"):
        Checkpointer.Config().make()


@pytest.mark.parametrize("rank", [0, 1])
def test_plain_write_failure_is_agreed_before_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    errors_seen: list[str | None] = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(checkpointer, "is_rank_zero", lambda: rank == 0)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)

    def fail_save(state: object, path: object) -> None:
        del state, path
        raise OSError("injected save failure")

    def broadcast(errors: list[str | None], src: int) -> None:
        assert src == 0
        errors_seen.append(errors[0])
        errors[0] = "injected save failure"

    monkeypatch.setattr(torch, "save", fail_save)
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)
    monkeypatch.setattr(dist, "barrier", lambda: pytest.fail("unsafe barrier"))
    with pytest.raises(OSError, match="injected save failure"):
        SyncLocalStateDictStorer().write(tmp_path / "step.pt", {})
    assert errors_seen == (["injected save failure"] if rank == 0 else [None])


def test_distributed_overwrite_removes_stale_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "step.pt"
    path.mkdir()
    (path / ".metadata").write_bytes(b"old")
    stale = path / "old-rank.distcp"
    stale.write_bytes(b"stale")

    def has_dtensor(state: object) -> bool:
        del state
        return True

    monkeypatch.setattr(checkpointer, "_has_dtensor", has_dtensor)

    def save(state: object, *, checkpoint_id: str) -> None:
        del state
        assert Path(checkpoint_id) == path
        assert not stale.exists()
        (path / ".metadata").write_bytes(b"new")

    monkeypatch.setattr(state_dict_saver, "save", save)
    SyncLocalStateDictStorer().write(path, {})
    assert not stale.exists()


def test_load_reclaims_only_canonical_checkpoint_temps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Checkpointer.Config()
    config.working_dir = tmp_path
    orphan = tmp_path / "step_00000003.pt.tmp"
    record = tmp_path / "best.json.tmp"
    unrelated = tmp_path / "other.tmp"
    orphan.write_bytes(b"partial")
    record.write_bytes(b"partial")
    unrelated.write_bytes(b"other")
    with monkeypatch.context() as other_rank:
        other_rank.setattr(checkpointer, "is_rank_zero", lambda: False)
        assert not config.make().load(_DictTarget({}), max_steps=3)
    assert orphan.exists()
    assert record.exists()
    assert not config.make().load(_DictTarget({}), max_steps=3)
    assert not orphan.exists()
    assert not record.exists()
    assert unrelated.read_bytes() == b"other"


@pytest.mark.parametrize("rank", [0, 1])
def test_async_failed_join_is_agreed_and_released_on_every_rank(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
) -> None:
    future: Future[object] = Future()
    if rank == 0:
        future.set_exception(OSError("injected async failure"))
    else:
        future.set_result(None)
    storage = AsyncLocalStateDictStorer()
    storage._pending = future
    observed: list[str | None] = []
    barriers: list[int] = []

    def gather(errors: list[str | None], error: str | None) -> None:
        observed.append(error)
        errors[:] = ["injected async failure", None]

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "barrier", lambda: barriers.append(1))
    with pytest.raises(OSError, match="injected async failure"):
        storage.flush()
    assert storage._pending is None
    assert storage._pending_path is None
    assert observed == (["injected async failure"] if rank == 0 else [None])
    assert barriers == []
    storage.flush()
    assert barriers == [1]


class _Part:
    """A checkpointer that records each call and answers as configured."""

    class Config(Fig["_Part"]):
        saves: bool = False
        """What ``maybe_save`` and ``on_eval`` report."""

        resumes: bool = False
        """What ``load`` reports."""

        steps: list[int] = field(default_factory=list[int])
        """What ``available_steps`` reports."""

        close_error: str = ""
        """The message ``close`` raises; empty closes cleanly."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.calls: list[tuple[object, ...]] = []

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        self.calls.append(("maybe_save", target, step))
        return self.config.saves

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        self.calls.append(("save", target, step))

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        self.calls.append(("on_eval", target, step, dict(metrics)))
        return self.config.saves

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        self.calls.append(("load", target, max_steps, guard))
        return self.config.resumes

    def available_steps(self) -> list[int]:
        return list(self.config.steps)

    def close(self) -> None:
        self.calls.append(("close",))
        if self.config.close_error:
            raise OSError(self.config.close_error)


def test_multi_maybe_save_offers_every_part_the_update_and_reports_any_save() -> None:
    multi, first, second = _multi(_Part.Config(), _Part.Config(saves=True))
    target = _DictTarget({})
    assert multi.maybe_save(target, 3) is True
    assert first.calls == [("maybe_save", target, 3)]
    assert second.calls == [("maybe_save", target, 3)]
    quiet, _, _ = _multi(_Part.Config(), _Part.Config())
    assert quiet.maybe_save(target, 3) is False


def test_multi_save_reaches_every_part() -> None:
    multi, first, second = _multi(_Part.Config(), _Part.Config())
    target = _DictTarget({})
    multi.save(target, 5)
    assert first.calls == second.calls == [("save", target, 5)]


def test_multi_on_eval_offers_every_part_the_metrics_and_reports_any_save() -> None:
    multi, first, second = _multi(_Part.Config(saves=True), _Part.Config())
    target = _DictTarget({})
    assert multi.on_eval(target, 4, {"loss": 0.5}) is True
    assert first.calls == second.calls == [("on_eval", target, 4, {"loss": 0.5})]
    quiet, _, _ = _multi(_Part.Config(), _Part.Config())
    assert quiet.on_eval(target, 4, {"loss": 0.5}) is False


def test_multi_load_hands_every_part_the_horizon_and_guard() -> None:
    multi, first, second = _multi(_Part.Config(), _Part.Config(resumes=True))
    target = _DictTarget({})
    assert multi.load(target, max_steps=9, guard=False) is True
    assert first.calls == second.calls == [("load", target, 9, False)]
    fresh, first, _ = _multi(_Part.Config(), _Part.Config())
    assert fresh.load(target, max_steps=9) is False
    assert first.calls == [("load", target, 9, True)]


def test_multi_refuses_two_resuming_parts_by_default() -> None:
    multi, _, _ = _multi(_Part.Config(resumes=True), _Part.Config(resumes=True))
    with pytest.raises(
        ValueError,
        match=(
            r"^2 checkpointers resumed this run, each to its own step; keep one "
            r"resuming part or set allow_multiple_resumes=True\.$"
        ),
    ):
        multi.load(_DictTarget({}), max_steps=9)


def test_multi_allow_multiple_resumes_lets_two_parts_resume() -> None:
    config = MultiCheckpointer.Config()
    config.parts = [_Part.Config(resumes=True), _Part.Config(resumes=True)]
    config.allow_multiple_resumes = True
    assert config.make().load(_DictTarget({}), max_steps=9) is True


def test_multi_available_steps_joins_every_parts_steps() -> None:
    multi, _, _ = _multi(_Part.Config(steps=[4, 2]), _Part.Config(steps=[2, 6]))
    assert multi.available_steps() == [2, 4, 6]


def test_multi_close_reaches_every_part_and_raises_the_first_failure() -> None:
    multi, first, second = _multi(
        _Part.Config(close_error="first part"),
        _Part.Config(close_error="second part"),
    )
    with pytest.raises(OSError, match=r"^first part$"):
        multi.close()
    assert first.calls == second.calls == [("close",)]
    healthy, first, _ = _multi(_Part.Config(), _Part.Config())
    healthy.close()
    assert first.calls == [("close",)]


def test_a_multi_checkpointer_needs_a_part() -> None:
    with pytest.raises(
        ValueError,
        match=r"^MultiCheckpointer needs at least one part\.$",
    ):
        MultiCheckpointer.Config().make()


def test_multi_finalize_roots_each_part_in_the_run_directory() -> None:
    config = MultiCheckpointer.Config()
    own = HfExport.Config()
    own.base_dir = "/elsewhere"
    config.parts = [Checkpointer.Config(), HfExport.Config(), own]
    config.base_dir = "/opt/scratch/runs/study/exp000"
    final = config.copy_tree().finalize()
    state, export, kept = final.parts
    assert isinstance(state, Checkpointer.Config)
    assert isinstance(export, HfExport.Config)
    assert isinstance(kept, HfExport.Config)
    assert Path(state.working_dir) == Path("/opt/scratch/runs/study/exp000/checkpoints")
    assert Path(export.working_dir) == Path("/opt/scratch/runs/study/exp000/export")
    assert Path(kept.working_dir) == Path("/elsewhere/export")


def test_a_standalone_multi_checkpointer_leaves_its_parts_paths() -> None:
    config = MultiCheckpointer.Config()
    export = HfExport.Config()
    export.working_dir = "/opt/scratch/runs/x/export"
    config.parts = [export]
    final = config.copy_tree().finalize().parts[0]
    assert isinstance(final, HfExport.Config)
    assert final.base_dir is None
    assert Path(final.working_dir) == Path("/opt/scratch/runs/x/export")


def _multi(
    first: _Part.Config,
    second: _Part.Config,
) -> tuple[MultiCheckpointer, _Part, _Part]:
    config = MultiCheckpointer.Config()
    config.parts = [first, second]
    multi = config.make()
    built_first, built_second = multi.parts
    assert isinstance(built_first, _Part)
    assert isinstance(built_second, _Part)
    return multi, built_first, built_second


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
