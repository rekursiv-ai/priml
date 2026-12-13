#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Stage the CLRS-30 test sets: the authors' published size-64 trajectories.

Downloads ``CLRS30_v1.0.0.tar.gz`` from the URL google-deepmind/clrs's
``get_dataset_gcp_url`` names (commit 67148904783a33e10183ec84de908c706031524f),
checks its MD5, and converts each algorithm's ``test`` TFRecord file into
``<algorithm>_test.npz`` in file order, without TensorFlow. Each record is a
``tf.train.Example``; TFDS wrote every float64 tensor as a float32 list and
reads it back as float64, so the arrays here are float32 values widened to
float64, as the reference reads them. Shapes and dtypes come from each
split's ``features.json``. Staged files already present are left alone.

Examples:
  prepare_data.py
  prepare_data.py --directory /data/root/datasets/clrs

'''
# fmt: on

from __future__ import annotations

from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast
from urllib import request

import argparse
import hashlib
import struct
import tarfile

from treekle import json_loads

import numpy as np

from priml.baselines.clrs.specs import CLRS_30_ALGS


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from numpy.typing import NDArray


URL: Final = "https://storage.googleapis.com/dm-clrs/CLRS30_v1.0.0.tar.gz"
"""The archive ``get_dataset_gcp_url`` names."""

MD5: Final = "72fd1854cb285cdeacaa80f264508ad2"
"""Digest of the 85,628,509-byte archive (its GCS ``md5`` hash)."""

FOLDER: Final = "CLRS30_v1.0.0"
"""The archive's directory, ``get_clrs_folder``."""


def main() -> int:
    """Stage every test set.

    Returns:
      result: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    for path in prepare(flags.directory):
        print(path)
    return 0


def prepare(
    directory: Path,
    *,
    download: Callable[[str], bytes] | None = None,
) -> list[Path]:
    """Download and unpack the archive if needed; stage each algorithm's test set.

    Args:
      directory: Destination of the archive's folder and the staged files.
      download: Returns the body at a URL; ``None`` fetches it.

    Returns:
      paths: Each ``<algorithm>_test.npz``, in ``CLRS_30_ALGS`` order.

    Raises:
      ValueError: The download's digest is not :data:`MD5`.

    """
    folder = directory / FOLDER
    if not folder.is_dir():
        payload = (download or fetch)(URL)
        digest = hashlib.md5(payload, usedforsecurity=False).hexdigest()
        if digest != MD5:
            raise ValueError(f"{URL} has digest {digest}; expected {MD5}.")
        directory.mkdir(parents=True, exist_ok=True)
        archive = directory / f"{FOLDER}.tar.gz"
        archive.write_bytes(payload)
        staging = directory / f"{FOLDER}.partial"
        with tarfile.open(archive) as tar:
            tar.extractall(staging, filter="data")
        archive.unlink()
        staging.replace(folder)
    paths: list[Path] = []
    for algorithm in CLRS_30_ALGS:
        path = directory / f"{algorithm}_test.npz"
        if not path.exists():
            split = folder / "clrs_dataset" / f"{algorithm}_test" / "1.0.0"
            staged = path.with_suffix(".partial.npz")
            np.savez(staged, allow_pickle=False, **read_split(split))
            staged.replace(path)
        paths.append(path)
    return paths


def read_split(split: Path) -> dict[str, NDArray[np.generic]]:
    """Return a TFDS split's every feature, stacked over its records in file order.

    Args:
      split: A ``<name>/<version>`` directory of ``features.json`` and one
        ``*.tfrecord-*`` file per shard.

    Returns:
      arrays: Each feature's ``[N, *shape]`` array, of its declared dtype.

    Raises:
      ValueError: A record lacks a feature, or holds a list of another kind
        or length than its declared shape and dtype.

    """
    info = json_loads((split / "features.json").read_text(), _FeaturesJson)
    declared = {
        name: (
            tuple(
                int(size) for size in feature["tensor"]["shape"].get("dimensions", [])
            ),
            feature["tensor"]["dtype"],
        )
        for name, feature in info["featuresDict"]["features"].items()
    }
    rows: dict[str, list[NDArray[np.generic]]] = {name: [] for name in declared}
    shards = [
        list(tfrecords(shard.read_bytes()))
        for shard in sorted(split.glob("*.tfrecord-*"))
    ]
    for record in interleave(shards):
        values = example_features(record)
        for name, (shape, dtype) in declared.items():
            if name not in values:
                raise ValueError(f"{split} has a record without {name}.")
            rows[name].append(_typed(name, values[name], shape, dtype))
    return {name: np.stack(rows[name]) for name in declared}


def interleave(
    shards: list[list[bytes]],
    *,
    cycle_length: int = 16,
    block_length: int = 16,
) -> Iterator[bytes]:
    """Yield records in the order TFDS reads shards: ``tf.data`` interleave, 16 by 16.

    TFDS reads a split's shards with ``Dataset.interleave(cycle_length=16,
    block_length=16)``: ``block_length`` records from each of
    ``cycle_length`` open shards in turn; an exhausted shard's slot takes the
    next unopened shard, or leaves the cycle when none is left.

    Args:
      shards: Each shard's records, in shard order.
      cycle_length: Shards open at once.
      block_length: Records read from a shard per turn.

    Yields:
      record: Each record, in TFDS's order.

    """
    pending = [iter(shard) for shard in shards]
    slots = [pending.pop(0) for _ in range(min(cycle_length, len(pending)))]
    index = 0
    while slots:
        for _ in range(block_length):
            record = next(slots[index], None)
            if record is None:
                if pending:
                    slots[index] = pending.pop(0)
                    index = (index + 1) % len(slots)
                else:
                    del slots[index]
                    if slots:
                        index %= len(slots)
                break
            yield record
        else:
            index = (index + 1) % len(slots)


def tfrecords(
    data: bytes,
) -> Iterator[
    bytes
]:  # pragma: no mutate[diagnostic-text] block -- Only a person reads it.
    """Yield each record of a TFRecord file: length, length CRC, payload, payload CRC.

    Args:
      data: The file's bytes.

    Yields:
      record: Each record's payload.

    Raises:
      ValueError: The file ends inside a record.

    """
    offset = 0
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("TFRecord file ends inside a record header.")
        (length,) = struct.unpack_from("<Q", data, offset)
        start = offset + 12
        end = start + length
        if end + 4 > len(data):
            raise ValueError("TFRecord file ends inside a record.")
        yield data[start:end]
        offset = end + 4


def example_features(record: bytes) -> dict[str, tuple[int, bytes]]:
    """Return a ``tf.train.Example``'s features: each name's list kind and packed bytes.

    The kind is the ``Feature`` field number: 1 ``bytes_list``, 2
    ``float_list``, 3 ``int64_list``.

    Args:
      record: A serialized ``tf.train.Example``.

    Returns:
      features: Each feature's kind and its list's packed values.

    """
    (features,) = (value for field, value in _fields(record) if field == 1)
    found: dict[str, tuple[int, bytes]] = {}
    for _, entry in _fields(features):
        parts = dict(_fields(entry))
        ((kind, values),) = _fields(parts[2])
        packed = b"".join(value for _, value in _fields(values))
        found[parts[1].decode()] = (kind, packed)
    return found


def varints(data: bytes) -> NDArray[np.int64]:
    """Decode packed base-128 varints, two's-complement int64 as protobuf writes them.

    Args:
      data: The packed varints.

    Returns:
      values: Each varint as an int64.

    """
    raw = np.frombuffer(data, dtype=np.uint8)
    last = raw < 128
    index = np.concatenate([[0], np.cumsum(last)[:-1]])
    position = (
        np.arange(len(raw)) - np.flatnonzero(np.concatenate([[True], last[:-1]]))[index]
    )
    pieces = (raw & 127).astype(np.uint64) << (7 * position).astype(np.uint64)
    totals = np.zeros(int(last.sum()), dtype=np.uint64)
    np.bitwise_or.at(totals, index, pieces)
    return totals.view(np.int64)


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


class _TensorJson(TypedDict):
    shape: _ShapeJson
    dtype: str


class _ShapeJson(TypedDict, total=False):
    dimensions: list[str]


class _FeatureJson(TypedDict):
    tensor: _TensorJson


class _FeaturesDictJson(TypedDict):
    features: dict[str, _FeatureJson]


def fetch(url: str) -> bytes:
    """Return the body served at ``url``."""
    with cast(HTTPResponse, request.urlopen(url)) as response:  # noqa: S310 -- Only the fixed https URL is passed.
        return response.read()


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/clrs"),
        help="Where the archive is unpacked and the test sets are staged.",
    )


def _fields(message: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield a message's length-delimited fields: number and payload."""
    offset = 0
    while offset < len(message):
        key, offset = _varint(message, offset)
        if key & 7 != 2:
            raise ValueError(f"Field {key >> 3} is not length-delimited.")
        length, offset = _varint(message, offset)
        yield key >> 3, message[offset : offset + length]
        offset += length


def _varint(data: bytes, offset: int) -> tuple[int, int]:
    """Decode one varint at ``offset``; return it and the offset after it."""
    value = shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, offset


def _typed(
    name: str,
    value: tuple[int, bytes],
    shape: tuple[int, ...],
    dtype: str,
) -> NDArray[np.generic]:
    """Decode one feature as TFDS does: a float list widened, an int64 list as is."""
    kind, packed = value
    if dtype == "float64" and kind == 2:
        array = np.frombuffer(packed, dtype="<f4").astype(np.float64)
    elif dtype == "int64" and kind == 3:
        array = varints(packed)
    else:
        raise ValueError(f"{name}: a kind-{kind} list for a {dtype} tensor.")
    if array.size != int(np.prod(shape)):
        raise ValueError(f"{name}: {array.size} values for shape {shape}.")
    return array.reshape(shape)


class _FeaturesJson(TypedDict):
    featuresDict: _FeaturesDictJson


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
