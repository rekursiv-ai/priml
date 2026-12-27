"""Tests for parquet processing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import Mock

import logging
import os
import socket
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from priml.data.pipeline.parquet_writer import BufferProcessor, ParquetMergeWriter
from priml.data.processors.fields import FieldRenameKeys


def test_field_remapper_rename():
    """Test renaming fields."""
    remapper = FieldRenameKeys.Config(
        mappings={"original_width": "width", "original_height": "height"},
    ).make()

    samples: list[dict[str, object]] = [
        {"original_width": 640, "original_height": 480, "keep": "value"},
    ]

    results = list(remapper(iter(samples)))
    assert len(results) == 1
    assert results[0]["width"] == 640
    assert results[0]["height"] == 480
    assert results[0]["keep"] == "value"


def test_field_remapper_missing_field():
    """Test that missing source fields are handled gracefully."""
    remapper = FieldRenameKeys.Config(mappings={"original_width": "width"}).make()

    samples: list[dict[str, object]] = [{"other_field": 100}]

    results = list(remapper(iter(samples)))
    assert len(results) == 1
    assert "width" not in results[0]
    assert results[0]["other_field"] == 100


def test_field_copier_copies_fields():
    """Test copying fields to new names (same as rename but keeps both)."""
    remapper = FieldRenameKeys.Config(mappings={"source": "target"}).make()

    samples: list[dict[str, object]] = [{"source": "value"}]
    results = list(remapper(iter(samples)))

    assert "target" in results[0]


def test_field_remapper_overwrite_existing():
    """Test that rename overwrites existing fields."""
    remapper = FieldRenameKeys.Config(mappings={"source": "target"}).make()

    samples: list[dict[str, object]] = [{"source": "new_value", "target": "old_value"}]
    results = list(remapper(iter(samples)))

    assert results[0]["target"] == "new_value"


def test_parquet_merge_writer_basic(tmp_path: Path):
    """Test basic parquet merge functionality."""
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a", "b", "c"], "value": [1, 2, 3]}), parquet_path)

    buffered_results: dict[str, dict[str, object]] = {
        "a": {"new_field": 10, "other_field": "x"},
        "c": {"new_field": 30, "other_field": "z"},
    }

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, buffered_results, overwrite=True)

    result = pq.read_table(parquet_path)
    assert result.column("key").to_pylist() == ["a", "b", "c"]
    assert result.column("value").to_pylist() == [1, 2, 3]
    assert result.column("new_field").to_pylist() == [10, None, 30]
    assert result.column("other_field").to_pylist() == ["x", None, "z"]


def test_parquet_merge_writer_logs_each_write_phase(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a", "b"]}), parquet_path)

    ParquetMergeWriter.Config().make().write(parquet_path, {"a": {"new_field": 10}})

    assert [record.getMessage() for record in caplog.records] == [
        "ParquetMergeWriter: Writing 1 samples to test.parquet",
        "ParquetMergeWriter: Merging fields: ['new_field']",
        "ParquetMergeWriter: Wrote test.parquet",
    ]


def test_parquet_merge_writer_no_overwrite(tmp_path: Path):
    """Test merge without overwriting original file."""
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a"], "value": [1]}), parquet_path)

    original_mtime = parquet_path.stat().st_mtime

    buffered_results: dict[str, dict[str, object]] = {"a": {"new_field": 10}}

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, buffered_results, overwrite=False)

    assert parquet_path.stat().st_mtime == original_mtime

    new_path = parquet_path.with_suffix(".parquet.new")
    assert new_path.exists()

    result = pq.read_table(new_path)
    assert result.column("new_field").to_pylist() == [10]


def test_parquet_merge_writer_empty_buffered_results(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test that empty buffered results is a no-op."""
    caplog.set_level(logging.WARNING)
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a"], "value": [1]}), parquet_path)

    original_mtime = parquet_path.stat().st_mtime

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, {}, overwrite=True)

    assert parquet_path.stat().st_mtime == original_mtime
    assert [record.getMessage() for record in caplog.records] == [
        "ParquetMergeWriter: No buffered results to write for test.parquet",
    ]


def test_parquet_merge_writer_dict_with_int_keys(tmp_path: Path):
    """Test that dicts with int keys are converted to str keys for parquet."""
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a"]}), parquet_path)

    buffered_results: dict[str, dict[str, object]] = {
        "a": {"embeddings": {0: [1.0, 2.0], 1: [3.0, 4.0]}},
    }

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, buffered_results, overwrite=True)

    result = pq.read_table(parquet_path)
    embeddings = cast(
        dict[str, list[float]],
        result.column("embeddings")[0].as_py(),  # pyright: ignore[reportAny] -- PyArrow's scalar stub returns Any.
    )

    assert "0" in embeddings
    assert "1" in embeddings

    np.testing.assert_array_equal(embeddings["0"], [1.0, 2.0])
    np.testing.assert_array_equal(embeddings["1"], [3.0, 4.0])


def test_parquet_merge_writer_skips_internal_fields(tmp_path: Path):
    """Test that internal/transient fields are not written to parquet."""
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a"]}), parquet_path)

    buffered_results: dict[str, dict[str, object]] = {
        "a": {
            "good_field": "value",
            "_tar_handle": "should be skipped",
            "image": "should be skipped",
            "media_tensor": "should be skipped",
            "caption_tokens": "should be skipped",
        },
    }

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, buffered_results, overwrite=True)

    result = pq.read_table(parquet_path)
    col_names = result.column_names

    assert "good_field" in col_names
    assert "_tar_handle" not in col_names
    assert "image" not in col_names
    assert "media_tensor" not in col_names
    assert col_names == ["key", "good_field"]


def test_parquet_merge_writer_replaces_existing_column_and_preserves_unmatched_rows(
    tmp_path: Path,
) -> None:
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a", "b"], "score": [1, 2]}), parquet_path)

    ParquetMergeWriter.Config().make().write(parquet_path, {"a": {"score": 10}})

    result = pq.read_table(parquet_path)
    assert result.column_names == ["key", "score"]
    assert result.column("score").to_pylist() == [10, 2]


def test_parquet_merge_writer_custom_key_field(tmp_path: Path):
    """Test using a custom key field instead of 'key'."""
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"id": ["x", "y"], "value": [1, 2]}), parquet_path)

    buffered_results: dict[str, dict[str, object]] = {
        "x": {"new_field": 10},
        "y": {"new_field": 20},
    }

    writer = ParquetMergeWriter.Config(key_field="id").make()
    writer.write(parquet_path, buffered_results, overwrite=True)

    result = pq.read_table(parquet_path)
    assert result.column("id").to_pylist() == ["x", "y"]
    assert result.column("new_field").to_pylist() == [10, 20]


def _dead_pid() -> int:
    """Return a pid whose process has exited and been reaped."""
    child = subprocess.Popen(["true"])  # noqa: S607 -- Any short-lived child yields a reaped pid.
    child.wait()
    return child.pid


def test_cleanup_stale_temp_files_removes_only_dead_writers_temps(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    host = socket.gethostname().replace(".", "-")
    dead = _dead_pid()
    orphans = [tmp_path / f".{i}.parquet.{host}.{dead}.abcd.tmp" for i in range(2)]
    live = tmp_path / f".2.parquet.{host}.{os.getpid()}.abcd.tmp"
    foreign = tmp_path / f".3.parquet.otherhost.{dead}.abcd.tmp"
    output = tmp_path / "4.parquet.new"
    for path in (*orphans, live, foreign, output):
        path.write_bytes(b"partial")

    removed = ParquetMergeWriter.cleanup_stale_temp_files(tmp_path)

    assert removed == 2
    assert all(not orphan.exists() for orphan in orphans)
    assert live.exists()
    assert foreign.exists()
    assert output.exists()
    assert {record.getMessage() for record in caplog.records} == {
        f"ParquetMergeWriter: Removed stale temp file {orphan.name}"
        for orphan in orphans
    }


def test_cleanup_keeps_temps_of_another_users_live_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def kill_denied(pid: int, signal: int) -> None:
        raise PermissionError(pid, signal)

    host = socket.gethostname().replace(".", "-")
    other_user = tmp_path / f".0.parquet.{host}.{_dead_pid()}.abcd.tmp"
    other_user.write_bytes(b"partial")
    monkeypatch.setattr(os, "kill", kill_denied)

    assert ParquetMergeWriter.cleanup_stale_temp_files(tmp_path) == 0
    assert other_user.exists()


def test_write_cleans_a_dead_writers_orphan_before_writing(tmp_path: Path):
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a"], "value": [1]}), parquet_path)
    host = socket.gethostname().replace(".", "-")
    orphan = tmp_path / f".stale.parquet.{host}.{_dead_pid()}.abcd.tmp"
    orphan.write_bytes(b"partial")

    writer = ParquetMergeWriter.Config().make()
    writer.write(parquet_path, {"a": {"new_field": 10}}, overwrite=True)

    assert not orphan.exists()


def test_a_later_write_keeps_an_overwrite_false_output(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    for path in (a, b):
        pq.write_table(pa.table({"key": ["k"]}), path)

    ParquetMergeWriter.Config().make().write(a, {"k": {"x": 1}}, overwrite=False)
    ParquetMergeWriter.Config().make().write(b, {"k": {"x": 2}})

    assert pq.read_table(a.with_suffix(".parquet.new")).column("x").to_pylist() == [1]


def test_one_writers_cleanup_leaves_anothers_in_flight_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writer B runs its cleanup while A's temp is written but not yet renamed."""
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    for path in (a, b):
        pq.write_table(pa.table({"key": ["k"]}), path)
    real_write = pq.write_table
    survived: list[bool] = []

    def write_then_interleave(table: pa.Table, where: Path) -> None:
        real_write(table, where)
        if not survived:
            survived.append(False)
            ParquetMergeWriter.Config().make().write(b, {"k": {"x": 2}})
            survived[0] = where.exists()

    monkeypatch.setattr(
        "priml.data.pipeline.parquet_writer.pq.write_table",
        write_then_interleave,
    )
    ParquetMergeWriter.Config().make().write(a, {"k": {"x": 1}})

    assert survived == [True]
    assert pq.read_table(a).column("x").to_pylist() == [1]
    assert pq.read_table(b).column("x").to_pylist() == [2]


def test_temps_a_crash_leaves_on_a_dotted_host_are_distinct_and_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "gethostname", lambda: "node.cluster.local")
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"key": ["k"]}), path)
    write = Mock(wraps=pq.write_table)
    monkeypatch.setattr("priml.data.pipeline.parquet_writer.pq.write_table", write)
    for value in range(2):
        ParquetMergeWriter.Config().make().write(path, {"k": {"x": value}})
    temps = {cast(Path, call.args[1]) for call in write.call_args_list}
    for temp in temps:
        temp.write_bytes(b"partial")

    monkeypatch.setattr(os, "kill", Mock(side_effect=ProcessLookupError))
    assert ParquetMergeWriter.cleanup_stale_temp_files(tmp_path) == 2
    assert list(tmp_path.iterdir()) == [path]


def test_two_cleanups_may_race_for_one_orphan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = socket.gethostname().replace(".", "-")
    orphan = tmp_path / f".a.parquet.{host}.{_dead_pid()}.abcd.tmp"
    orphan.write_bytes(b"partial")

    def dead_and_already_cleaned(pid: int, signal: int) -> None:
        del signal
        orphan.unlink()
        raise ProcessLookupError(pid)

    monkeypatch.setattr(os, "kill", dead_and_already_cleaned)
    ParquetMergeWriter.cleanup_stale_temp_files(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_write_keeps_the_existing_column_type(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    pq.write_table(
        pa.table({"key": ["a", "b"], "score": pa.array([1, 2], pa.int32())}),
        path,
    )

    ParquetMergeWriter.Config().make().write(path, {"a": {"score": 10}})

    assert pq.read_table(path).schema.field("score").type == pa.int32()


def test_write_reports_buffered_keys_absent_from_the_file(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"key": ["a"]}), path)

    ParquetMergeWriter.Config().make().write(
        path,
        {"a": {"x": 1}, "ghost": {"x": 2}, "phantom": {"x": 3}},
    )

    assert (
        "ParquetMergeWriter: 2 buffered keys are absent from a.parquet and were not "
        "written, e.g. ['ghost', 'phantom']"
    ) in caplog.text


def test_write_rejects_a_non_string_key_column(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"key": [1]}), path)

    with pytest.raises(TypeError, match="key column"):
        ParquetMergeWriter.Config().make().write(path, {"1": {"x": 1}})


def test_buffer_processor_rejects_a_non_string_key() -> None:
    processor = BufferProcessor.Config().make()
    samples: list[dict[str, object]] = [{"key": 3}]
    with pytest.raises(TypeError, match=r"'key' .*got int"):
        list(processor(iter(samples)))


def test_buffer_processor_starts_with_an_empty_buffer() -> None:
    processor = BufferProcessor.Config().make()

    assert processor.get_buffered_results() == {}


def test_buffer_processor_passes_everything_through_and_keeps_keyed_samples() -> None:
    processor = BufferProcessor.Config().make()
    samples: list[dict[str, object]] = [
        {"key": "a", "v": 1},
        {"v": 2},
        {"key": "b", "v": 3},
    ]
    assert list(processor(iter(samples))) == samples
    assert processor.get_buffered_results() == {"a": samples[0], "b": samples[2]}


def test_buffer_processor_flushes_when_the_group_key_changes() -> None:
    config = BufferProcessor.Config()
    config.group_by_key = "shard"
    processor = config.make()
    samples: list[dict[str, object]] = [
        {"key": "a", "shard": 0},
        {"key": "b", "shard": 0},
        {"key": "c", "shard": 1},
    ]
    seen = [set(processor.get_buffered_results()) for _ in processor(iter(samples))]
    assert seen == [{"a"}, {"a", "b"}, {"c"}]


def test_parquet_merge_writer_serializes_tensors_arrays_and_nested_values(
    tmp_path: Path,
) -> None:
    parquet_path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"key": ["a", "b"]}), parquet_path)
    buffered: dict[str, dict[str, object]] = {
        "a": {
            "tensor": torch.tensor([1.0, 2.0]),
            "array": np.array([3, 4]),
            "nested": {"x": torch.tensor([5])},
            "listed": [np.array([6]), [7]],
            "empty": {},
        },
    }
    ParquetMergeWriter.Config().make().write(parquet_path, buffered, overwrite=True)
    result = pq.read_table(parquet_path)
    assert result.column("tensor").to_pylist() == [[1.0, 2.0], None]
    assert result.column("array").to_pylist() == [[3, 4], None]
    assert result.column("nested").to_pylist() == [{"x": [5]}, None]
    assert result.column("listed").to_pylist() == [[[6], [7]], None]
    assert result.column("empty").to_pylist() == [None, None]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
