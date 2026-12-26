"""Tests for the capture control files: the archive halt and the launch markers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import os

from treekle import json_loads

import pytest

from priml.baselines.craftax.world_model.capture.control import (
    CaptureHaltedError,
    check_halt,
    completed,
    halt,
    mark_complete,
    mark_started,
    started,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_the_first_halt_stops_every_worker_and_keeps_its_reason(tmp_path: Path) -> None:
    check_halt(tmp_path)
    halt(tmp_path, shard="train/arm0/w0/shard-000000", reason="first")
    halt(tmp_path, shard="train/arm1/w0/shard-000003", reason="second")
    with pytest.raises(CaptureHaltedError, match="first"):
        check_halt(tmp_path)
    assert json_loads((tmp_path / "HALT.json").read_text(), dict[str, str]) == {
        "shard": "train/arm0/w0/shard-000000",
        "reason": "first",
    }


def test_markers_count_the_workers_of_their_launch_only(tmp_path: Path) -> None:
    mark_started(tmp_path, launch="a", arm=0, worker=1)
    mark_started(tmp_path, launch="a", arm=2, worker=0)
    mark_started(tmp_path, launch="b", arm=0, worker=1)
    mark_complete(tmp_path, launch="a", arm=0, worker=1, decisions=5)
    mark_complete(tmp_path, launch="a", arm=0, worker=1, decisions=7)
    assert started(tmp_path, launch="a") == 2
    assert completed(tmp_path, launch="a") == 1
    assert completed(tmp_path, launch="b") == 0
    assert json_loads(
        (tmp_path / "started/a/arm2-w0.json").read_text(),
        dict[str, int],
    ) == {"arm": 2, "worker": 0}
    assert json_loads(
        (tmp_path / "complete/a/arm0-w1.json").read_text(),
        dict[str, int],
    ) == {"arm": 0, "worker": 1, "decisions": 7}
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_halt_is_on_disk_before_it_takes_its_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synced: list[tuple[int, bool]] = []

    def record(fd: int) -> None:
        synced.append((os.fstat(fd).st_ino, (tmp_path / "HALT.json").exists()))

    monkeypatch.setattr(os, "fsync", record)
    halt(tmp_path, shard="train/arm0/w0/shard-000000", reason="first")
    assert synced == [((tmp_path / "HALT.json").stat().st_ino, False)]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
