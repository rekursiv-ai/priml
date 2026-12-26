"""Tests for staging the CLRS-30 test sets from TFRecords, without TensorFlow."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Final, cast
from urllib import request

import argparse
import hashlib
import json
import struct
import sys
import tarfile

from numpy.lib.npyio import NpzFile
from treekle import ReadError

import numpy as np
import pytest

from priml.baselines.clrs.scripts import prepare_data
from priml.baselines.clrs.specs import CLRS_30_ALGS
from priml.lib.testing.checks import assert_help_without_docstring


SPLIT: Final = "clrs_dataset/bfs_test/1.0.0"


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 127
        value >>= 7
        if value:
            out.append(byte | 128)
        else:
            out.append(byte)
            return bytes(out)


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _example(features: dict[str, tuple[int, bytes]]) -> bytes:
    """Return a ``tf.train.Example`` of packed lists: kind 2 floats, kind 3 int64s."""
    entries = b"".join(
        _field(1, _field(1, name.encode()) + _field(2, _field(kind, _field(1, packed))))
        for name, (kind, packed) in features.items()
    )
    return _field(1, entries)


def _floats(*values: float) -> tuple[int, bytes]:
    return 2, struct.pack(f"<{len(values)}f", *values)


def _ints(*values: int) -> tuple[int, bytes]:
    return 3, b"".join(_varint(v) for v in values)


def _tfrecord(*records: bytes) -> bytes:
    return b"".join(
        struct.pack("<Q", len(r)) + b"\0" * 4 + r + b"\0" * 4 for r in records
    )


def _write_split(folder: Path, shards: list[list[bytes]]) -> Path:
    split = folder / SPLIT
    split.mkdir(parents=True)
    no_dimensions: dict[str, list[str]] = {}
    features = {
        "x": {"tensor": {"shape": {"dimensions": ["2"]}, "dtype": "float64"}},
        "n": {"tensor": {"shape": no_dimensions, "dtype": "int64"}},
    }
    (split / "features.json").write_text(
        json.dumps({"featuresDict": {"features": features}}),
    )
    for index, shard in enumerate(shards):
        (split / f"bfs_test.tfrecord-{index:05d}-of-{len(shards):05d}").write_bytes(
            _tfrecord(*shard),
        )
    return split


def _record(x: tuple[float, float], n: int) -> bytes:
    return _example({"x": _floats(*x), "n": _ints(n)})


def test_a_split_reads_every_record_widened_in_shard_order(tmp_path: Path) -> None:
    split = _write_split(
        tmp_path,
        [[_record((0.1, 2.0), -3)], [_record((4.0, 5.0), 300)]],
    )
    arrays = prepare_data.read_split(split)
    assert arrays["x"].dtype == np.float64
    assert arrays["x"].tolist() == [[float(np.float32(0.1)), 2.0], [4.0, 5.0]]
    assert arrays["n"].tolist() == [-3, 300]


def test_interleave_takes_blocks_from_open_shards_in_turn() -> None:
    shards = [[b"a0", b"a1", b"a2"], [b"b0"], [b"c0", b"c1"]]
    order = list(prepare_data.interleave(shards, cycle_length=2, block_length=2))
    assert order == [b"a0", b"a1", b"b0", b"a2", b"c0", b"c1"]
    assert list(prepare_data.interleave([[b"x"]])) == [b"x"]


def test_interleave_refills_a_slot_and_moves_on() -> None:
    shards = [[b"a0", b"a1"], [b"b0"], [b"c0", b"c1"], [b"d0"]]
    order = list(prepare_data.interleave(shards, cycle_length=3, block_length=1))
    # b's slot takes d, and the turn passes to c.
    assert order == [b"a0", b"b0", b"c0", b"a1", b"c1", b"d0"]


def test_interleave_keeps_its_turn_after_a_shard_leaves() -> None:
    shards = [[b"a0", b"a1", b"a2"], [b"b0"], [b"c0", b"c1"]]
    order = list(prepare_data.interleave(shards, cycle_length=3, block_length=1))
    # B leaves; c, now in b's place, reads next.
    assert order == [b"a0", b"b0", b"c0", b"a1", b"c1", b"a2"]


def test_interleave_reads_16_shards_16_records_at_a_time() -> None:
    shards = [[bytes([s, r]) for r in range(18)] for s in range(18)]
    order = list(prepare_data.interleave(shards))
    assert order == list(
        prepare_data.interleave(shards, cycle_length=16, block_length=16),
    )
    assert order != list(prepare_data.interleave(shards, cycle_length=17))
    assert order != list(prepare_data.interleave(shards, block_length=17))


def test_tfrecords_yields_each_record_in_turn() -> None:
    assert list(prepare_data.tfrecords(_tfrecord(b"ab", b"cde"))) == [b"ab", b"cde"]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\1" * 8, r"inside a record header\.$"),
        (struct.pack("<Q", 0) + b"\0" * 4, r"inside a record\.$"),
        (struct.pack("<Q", 9) + b"\0" * 8, r"inside a record\.$"),
        (struct.pack("<Q", 2) + b"\0" * 6, r"inside a record\.$"),
        (struct.pack("<Q", 2**63) + b"\0" * 8, r"inside a record\.$"),
    ],
)
def test_truncated_tfrecords_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        list(prepare_data.tfrecords(data))


def test_varints_decode_twos_complement() -> None:
    packed = b"".join(_varint(v) for v in (0, 1, 300, -1, 2**40, 5))
    assert prepare_data.varints(packed).tolist() == [0, 1, 300, -1, 2**40, 5]


def test_a_varint_spans_bytes_with_empty_low_groups() -> None:
    # 2**14 is 0x80 0x80 0x01: two continuation bytes of value 128.
    data = _varint(2**14) + b"\7"
    assert prepare_data._varint(data, 0) == (2**14, 3)
    assert prepare_data._varint(data, 3) == (7, 4)


def test_a_list_split_over_fields_is_joined() -> None:
    values = _field(1, struct.pack("<f", 1.0)) + _field(1, struct.pack("<f", 2.0))
    entry = _field(1, b"x") + _field(2, _field(2, values))
    features = prepare_data.example_features(_field(1, _field(1, entry)))
    assert features == {"x": (2, struct.pack("<2f", 1.0, 2.0))}


def test_a_malformed_feature_file_is_refused(tmp_path: Path) -> None:
    split = _write_split(tmp_path, [[_record((1.0, 2.0), 7)]])
    (split / "features.json").write_text(json.dumps({"featuresDict": {}}))
    with pytest.raises(ReadError):
        prepare_data.read_split(split)


def test_the_directory_defaults_to_scratch() -> None:
    parser = argparse.ArgumentParser()
    prepare_data._add_arguments(parser)
    flags = cast(prepare_data.Flags, parser.parse_args([]))
    assert flags.directory == Path("/opt/scratch/datasets/clrs")


def test_help_shows_the_docstring_without_its_shell_lines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    printed = capsys.readouterr().out
    assert "Stage the CLRS-30 test sets" in printed
    assert "  prepare_data.py --directory /data/root/datasets/clrs" in printed
    assert "exec uv" not in printed
    assert "--frozen" not in printed


def test_help_works_without_a_docstring(monkeypatch: pytest.MonkeyPatch) -> None:
    assert_help_without_docstring(monkeypatch, prepare_data, prepare_data.main)


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_example({"x": _floats(1.0, 2.0)}), "without n"),
        (
            _example({"x": _ints(1, 2), "n": _ints(1)}),
            "^x: a kind-3 list for a float64",
        ),
        (
            _example({"x": _floats(1.0), "n": _ints(1)}),
            r"^x: 1 values for shape \(2,\)",
        ),
    ],
)
def test_malformed_records_are_refused(
    tmp_path: Path,
    record: bytes,
    message: str,
) -> None:
    split = _write_split(tmp_path, [[record]])
    with pytest.raises(ValueError, match=message):
        prepare_data.read_split(split)


def test_long_lists_need_multibyte_lengths() -> None:
    values = tuple(float(v) for v in range(40))
    features = prepare_data.example_features(_example({"x": _floats(*values)}))
    kind, packed = features["x"]
    assert (kind, len(packed)) == (2, 160)


def test_only_length_delimited_fields_are_read() -> None:
    with pytest.raises(ValueError, match="Field 1 is not length-delimited"):
        prepare_data.example_features(_varint(1 << 3) + _varint(5))


def _stage_all(directory: Path) -> None:
    """Every algorithm already staged, BFS excepted."""
    for algorithm in CLRS_30_ALGS:
        if algorithm != "bfs":
            (directory / f"{algorithm}_test.npz").write_bytes(b"staged")


def _archive(shards: list[list[bytes]], scratch: Path) -> bytes:
    # As the published archive: ``clrs_dataset/`` at its root.
    _write_split(scratch, shards)
    buffer = BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(scratch / "clrs_dataset", arcname="clrs_dataset")
    return buffer.getvalue()


def test_prepare_downloads_checks_unpacks_and_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive([[_record((1.0, 2.0), 7)]], tmp_path / "scratch")
    monkeypatch.setattr(
        prepare_data,
        "MD5",
        hashlib.md5(payload, usedforsecurity=False).hexdigest(),
    )
    directory = tmp_path / "datasets"
    directory.mkdir()
    _stage_all(directory)
    asked: list[str] = []

    def download(url: str) -> bytes:
        asked.append(url)
        return payload

    paths = prepare_data.prepare(directory, download=download)
    assert asked == [prepare_data.URL]
    assert [p.name for p in paths] == [f"{a}_test.npz" for a in CLRS_30_ALGS]
    with cast(NpzFile, np.load(directory / "bfs_test.npz")) as staged:
        assert np.array_equal(staged["n"], [7])
    assert not (directory / f"{prepare_data.FOLDER}.tar.gz").exists()
    assert (directory / "articulation_points_test.npz").read_bytes() == b"staged"
    prepare_data.prepare(directory, download=download)
    assert asked == [prepare_data.URL]


def test_prepare_makes_the_directory_and_its_parents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _archive([[_record((1.0, 2.0), 7)]], tmp_path / "scratch")
    monkeypatch.setattr(
        prepare_data,
        "MD5",
        hashlib.md5(payload, usedforsecurity=False).hexdigest(),
    )
    directory = tmp_path / "root" / "datasets"
    # Unpacked; then the first algorithm's split is missing from this archive.
    with pytest.raises(FileNotFoundError, match=r"features\.json"):
        prepare_data.prepare(directory, download=lambda _url: payload)
    assert (directory / prepare_data.FOLDER / SPLIT).is_dir()


def test_prepare_refuses_a_corrupt_download(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has digest"):
        prepare_data.prepare(tmp_path, download=lambda url: url.encode())
    assert not (tmp_path / prepare_data.FOLDER).exists()


def test_fetch_reads_the_response(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(url: str) -> BytesIO:
        return BytesIO(url.encode())

    monkeypatch.setattr(request, "urlopen", urlopen)
    assert prepare_data.fetch("https://example.test/x") == b"https://example.test/x"


def test_main_prints_each_staged_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _write_split(tmp_path / prepare_data.FOLDER, [[_record((1.0, 2.0), 7)]])
    _stage_all(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == [str(tmp_path / f"{a}_test.npz") for a in CLRS_30_ALGS]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
