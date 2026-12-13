#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Stage Huginn shards and the huginn-0125 tokenizer for the recurrent_depth baseline.

Downloads ``train/shard_<i>_of_4096.parquet`` and
``validation/shard_<i>_of_4096.parquet`` for each requested shard index from
tomg-group-umd/huginn-dataset at revision
b0054a9f89615d5c526ff94fb11d5d7aae2ec04a, and the tokenizer files the
reference reads from tomg-group-umd/huginn-0125 at revision
bb6621b65e90b6a4b9b29ef88dc83866d450470c. Every file's SHA-256 is checked:
against :data:`SHA256` where pinned here (shards 0-1 and the tokenizer),
otherwise against the LFS digest the hub reports for the pinned revision. A
file already present is checked, not fetched again.

A train shard is about 893 MB and a validation shard about 47 MB; the default,
shards 0 and 1, is 1.88 GB. Each of the 4,096 indices adds about 940 MB.

Examples:
  prepare_data.py
  prepare_data.py --shards 0 1 2 3

'''
# fmt: on

from __future__ import annotations

from functools import partial
from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast
from urllib import parse, request

import argparse
import hashlib

from huggingface_hub import hf_hub_download
from treekle import json_loads


if TYPE_CHECKING:
    from collections.abc import Callable


DATASET: Final = "tomg-group-umd/huginn-dataset"
"""The Hub dataset holding every shard the run read."""

DATASET_REVISION: Final = "b0054a9f89615d5c526ff94fb11d5d7aae2ec04a"
"""The dataset's pinned revision."""

TOKENIZER: Final = "tomg-group-umd/huginn-0125"
"""The Hub model whose tokenizer the run used."""

TOKENIZER_REVISION: Final = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
"""The model repository's pinned revision."""

TOKENIZER_FILES: Final = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
)
"""The files their ``Tokenizer`` reads."""

SHA256: Final = {
    "train/shard_0_of_4096.parquet": (
        "1fe1caa0850d428728731b13c8be1378caa852ef0a45cdadff0faa740dd17f6a"
    ),
    "train/shard_1_of_4096.parquet": (
        "d4fe545488f8506230ae0981dfb6150fd19c2c1ec9aadedfbacdad5299fd21f6"
    ),
    "validation/shard_0_of_4096.parquet": (
        "1024479ff9033790fc7e4656005e06c908373dd9dd8955de2b548b3921067464"
    ),
    "validation/shard_1_of_4096.parquet": (
        "885847d3f0a1c1c0d0e0e800358e3a311d4539abfb7dbc9245258a678aefb0b4"
    ),
    "tokenizer/tokenizer.json": (
        "9cc201a5061b70aba0d227ef9766fcfe21e0989e0c0ba442b4d7732c4de12308"
    ),
    "tokenizer/tokenizer_config.json": (
        "ff9e171e16f200e7865c27fa38e661722848ab665af1610d5bb2b62502d6cdcf"
    ),
    "tokenizer/special_tokens_map.json": (
        "1291ad5fcb7b7628c3885a2d973f165d006cb87530ca368db90374dc9942224e"
    ),
    "tokenizer/generation_config.json": (
        "3ed2b71c39d566df6ab667a2b843322cbafd2dd7dace7a27bc39dc7c3c3627ee"
    ),
}
"""Digests of the default staging, by path under the destination."""


def main() -> int:
    """Stage the requested shards and the tokenizer.

    Returns:
      result: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    for path in prepare(flags.directory, shards=flags.shards):
        print(path)
    return 0


def lfs_digest(name: str) -> str:
    """Return the SHA-256 the Hub records for a dataset file at the pinned revision.

    Args:
      name: The file's path in the dataset repository.

    Returns:
      digest: Its LFS object id, which is its SHA-256.

    """
    url = f"https://huggingface.co/api/datasets/{DATASET}/paths-info/{DATASET_REVISION}"
    body = parse.urlencode({"paths": name}).encode()
    with cast(
        HTTPResponse,
        request.urlopen(request.Request(url, data=body)),
    ) as response:
        (entry,) = json_loads(response.read().decode(), list[_PathInfo])
    return entry["lfs"]["oid"]


class _PathInfo(TypedDict):
    """One entry of the Hub's ``paths-info``: its LFS pointer."""

    lfs: _Lfs


class _Lfs(TypedDict):
    """An LFS pointer; ``oid`` is the file's SHA-256."""

    oid: str


class Fetch(Protocol):
    """What ``huggingface_hub.hf_hub_download`` does: one repository file into a directory."""

    def __call__(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str,
        revision: str,
        local_dir: Path,
    ) -> str:
        """Write ``filename`` at ``revision`` to ``local_dir / filename``; return its path."""
        ...


def prepare(
    directory: Path,
    *,
    shards: list[int],
    fetch: Fetch = hf_hub_download,
    sha256: Callable[[str], str] = lfs_digest,
) -> list[Path]:
    """Stage each shard index's train and validation file, then the tokenizer.

    Args:
      directory: Destination; shards go under ``train/`` and ``validation/``,
        the tokenizer under ``tokenizer/``.
      shards: Shard indices, each in ``0..4095``.
      fetch: Downloads one file from the Hub.
      sha256: Returns a shard's SHA-256 at the pinned revision when
        :data:`SHA256` does not pin it.

    Returns:
      paths: Every staged file.

    Raises:
      ValueError: A shard index is out of range.

    """
    staged: list[Path] = []
    for index in shards:
        if index < 0 or index > 4_095:
            raise ValueError(f"Shard index {index} is outside 0..4095.")
        for split in ("train", "validation"):
            name = f"{split}/shard_{index}_of_4096.parquet"
            digest = SHA256.get(name) or sha256(name)
            download = partial(
                fetch,
                DATASET,
                name,
                repo_type="dataset",
                revision=DATASET_REVISION,
                local_dir=directory,
            )
            staged.append(stage(directory / name, digest, download))
    for name in TOKENIZER_FILES:
        download = partial(
            fetch,
            TOKENIZER,
            name,
            repo_type="model",
            revision=TOKENIZER_REVISION,
            local_dir=directory / "tokenizer",
        )
        key = f"tokenizer/{name}"
        staged.append(stage(directory / key, SHA256[key], download))
    return staged


def stage(path: Path, digest: str, download: Callable[[], object]) -> Path:
    """Download ``path`` unless present, then require its digest to be ``digest``.

    Args:
      path: Destination file.
      digest: Its expected SHA-256.
      download: Writes the file to ``path``.

    Returns:
      path: The file.

    Raises:
      ValueError: The file has another digest; one just downloaded is removed.

    """
    fetched = not path.exists()
    if fetched:
        download()
    found = _file_digest(path)
    if found != digest:
        if fetched:
            path.unlink()
        raise ValueError(f"{path} has digest {found}; expected {digest}.")
    return path


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path
    shards: list[int]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/recurrent_depth"),
        help="Where the shards and the tokenizer are written.",
    )
    parser.add_argument(
        "--shards",
        type=int,
        nargs="+",
        default=[0, 1],
        help="Shard indices to stage, each a train and a validation file.",
    )


def _file_digest(path: Path) -> str:
    """SHA-256 of a file, read in pieces."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, hashlib.sha256).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
