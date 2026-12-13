"""Tests for reading BABILong's staged inputs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import json

from treekle import ReadError, json_loads

import pytest

from priml.baselines.babilong import data
from priml.baselines.babilong.data import (
    babi_path,
    hosted_records,
    hosted_tasks,
    pg19_books,
)


if TYPE_CHECKING:
    from pathlib import Path


def test_the_babi_file_is_the_task_s_en_10k_split(tmp_path: Path) -> None:
    assert babi_path(tmp_path, "qa2") == (
        tmp_path / "tasks_1-20_v1-2" / "en-10k" / "qa2_two-supporting-facts_train.txt"
    )
    assert (
        babi_path(tmp_path, "qa20", "test").name == "qa20_agents-motivations_test.txt"
    )


def test_books_follow_the_sorted_file_list(tmp_path: Path) -> None:
    root = tmp_path / "pg19"
    (root / "test").mkdir(parents=True)
    (root / "test_files.txt").write_text("test/20.txt\ntest/10.txt\n")
    (root / "test" / "10.txt").write_bytes(b"Ten.\r\nEleven.\r")
    (root / "test" / "20.txt").write_text("Twenty.")
    assert pg19_books(tmp_path) == ["Ten.\nEleven.\n", "Twenty."]


class _Table:
    """A Parquet table: its rows, an extra column in each."""

    def __init__(self, path: Path) -> None:
        self.rows = json_loads(path.read_text(), list[dict[str, str]])

    def to_pylist(self) -> list[dict[str, str]]:
        return [{**row, "extra": "x"} for row in self.rows]


def test_hosted_records_read_json_and_parquet_in_row_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both formats read in row order; pyarrow's reader is faked (~150 ms to import).

    ``scripts/babilong_parity.py`` compares the real read of every staged file
    with their ``datasets`` loader.
    """
    rows = [
        {"input": "a", "question": "q1", "target": "t1"},
        {"input": "b", "question": "q2", "target": "t2"},
    ]
    json_path = tmp_path / "babilong" / "data" / "qa1" / "1k.json"
    json_path.parent.mkdir(parents=True)
    json_path.write_text(json.dumps(rows))
    assert hosted_records(tmp_path, "babilong", "qa1", "1k") == rows
    parquet_path = (
        tmp_path / "babilong-1k-samples" / "2k" / "qa3-00000-of-00001.parquet"
    )
    parquet_path.parent.mkdir(parents=True)
    parquet_path.write_text(json.dumps(rows))
    monkeypatch.setattr(data, "parquet", SimpleNamespace(read_table=_Table))
    assert hosted_records(tmp_path, "babilong-1k-samples", "qa3", "2k") == rows
    assert hosted_tasks(tmp_path, "babilong", "1k") == ["qa1"]
    assert hosted_tasks(tmp_path, "babilong-1k-samples", "2k") == ["qa3"]
    assert hosted_tasks(tmp_path, "babilong", "2k") == []
    json_path.write_text(json.dumps([{"input": "a", "question": "q1"}]))
    with pytest.raises(ReadError):
        hosted_records(tmp_path, "babilong", "qa1", "1k")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
