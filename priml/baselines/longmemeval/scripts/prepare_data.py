#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Download the LongMemEval files at pinned Hugging Face revisions.

Stages the authors' released histories (MIT license): the original release
the paper measured (``xiaowu0162/longmemeval``: S, M, oracle) and the
cleaned release the README now recommends (``xiaowu0162/longmemeval-cleaned``:
S and oracle; its 2.7 GB M is not staged). Each file is streamed to a
``.partial`` beside its destination, its SHA-256 (the Hub's LFS object id) and
size checked, then renamed into place. A file already present is left alone.

Examples:
  prepare_data.py
  prepare_data.py --directory /data/root/datasets/longmemeval

'''
# fmt: on

from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib import request

import argparse
import hashlib


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@dataclass(frozen=True, slots=True, kw_only=True)
class Release:
    """One released file at a pinned revision."""

    repo: str
    """Hugging Face dataset repository."""

    revision: str
    """Commit of the repository the file is read at."""

    name: str
    """File name in the repository, kept as the staged name."""

    sha256: str
    """SHA-256 of the file."""

    size: int
    """Length of the file in bytes."""

    @property
    def url(self) -> str:
        """Where the file is served at its revision."""
        return (
            f"https://huggingface.co/datasets/{self.repo}/resolve/"
            f"{self.revision}/{self.name}"
        )

    @property
    def path(self) -> Path:
        """Where the file is staged, relative to the dataset root."""
        return Path(self.repo.split("/")[1]) / self.name


ORIGINAL: Final = "2ec2a557f339b6c0369619b1ed5793734cc87533"
"""Revision of ``xiaowu0162/longmemeval``, the release the paper measured."""

CLEANED: Final = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
"""Revision of ``xiaowu0162/longmemeval-cleaned``, the 2025-09 cleaning."""

RELEASES: Final = (
    Release(
        repo="xiaowu0162/longmemeval",
        revision=ORIGINAL,
        name="longmemeval_s",
        sha256="08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894",
        size=278_025_796,
    ),
    Release(
        repo="xiaowu0162/longmemeval",
        revision=ORIGINAL,
        name="longmemeval_m",
        sha256="fb5413e3b077c62927daab794836991a2fcfa61ceacab57dc679fb02daaff2d9",
        size=2_745_274_681,
    ),
    Release(
        repo="xiaowu0162/longmemeval",
        revision=ORIGINAL,
        name="longmemeval_oracle",
        sha256="821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
        size=15_388_478,
    ),
    Release(
        repo="xiaowu0162/longmemeval-cleaned",
        revision=CLEANED,
        name="longmemeval_s_cleaned.json",
        sha256="d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
        size=277_383_467,
    ),
    Release(
        repo="xiaowu0162/longmemeval-cleaned",
        revision=CLEANED,
        name="longmemeval_oracle.json",
        sha256="821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c",
        size=15_388_478,
    ),
)
"""Every staged file."""


def main() -> int:
    """Download every release.

    Returns:
      result: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    for release in RELEASES:
        print(prepare(flags.directory, release))
    return 0


def prepare(
    directory: Path,
    release: Release,
    *,
    download: Callable[[str], Iterator[bytes]] | None = None,
) -> Path:
    """Write one release beneath ``directory`` unless it is already there.

    Args:
      directory: The dataset root.
      release: The file to stage.
      download: Yields the body at a URL in chunks; ``None`` fetches it.

    Returns:
      path: The staged file.

    Raises:
      ValueError: The download's digest or size is not the release's.

    """
    path = directory / release.path
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside the file and renamed: an interrupted write must not leave
    # a truncated file that the existence check above would later accept.
    staging = path.with_name(f"{path.name}.partial")
    digest = hashlib.sha256()
    size = 0
    with staging.open("wb") as handle:
        for chunk in (download or fetch)(release.url):
            digest.update(chunk)
            size += len(chunk)
            handle.write(chunk)
    if (digest.hexdigest(), size) != (release.sha256, release.size):
        staging.unlink()
        raise ValueError(
            f"{release.url} has digest {digest.hexdigest()} and {size} bytes; "
            f"expected {release.sha256} and {release.size}.",
        )
    staging.replace(path)
    return path


def fetch(url: str, *, chunk_bytes: int = 1 << 24) -> Iterator[bytes]:
    """Yield the body served at ``url`` in chunks of ``chunk_bytes``.

    Args:
      url: The address.
      chunk_bytes: Largest chunk read at once.

    Yields:
      chunk: The next bytes of the body.

    """
    with cast(HTTPResponse, request.urlopen(url)) as response:  # noqa: S310 -- Only the fixed https URLs of RELEASES are passed.
        while chunk := response.read(chunk_bytes):
            yield chunk


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/longmemeval"),
        help="The dataset root; each repository gets a directory beneath it.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
