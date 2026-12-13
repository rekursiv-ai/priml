#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Stage BABILong's inputs at pinned revisions, each checked against its SHA-256.

Every file in ``prepare_data_sha256.txt`` is fetched from its pinned source
and checked; a file already present with the right digest is left alone, and
one with another (an interrupted write) fetched again. Sources:

- bAbI tasks 1-20 v1.2 (BSD): the zip in booydar/babilong at commit
  7a6efee29f5cac03c3c410e6799c80fd2ffe3610, unpacked beside it.
- PG-19 (Apache-2.0): the test split's 100 books and ``metadata.csv`` from
  DeepMind's bucket, and the file lists and ``pg19.py`` loader of
  ``deepmind/pg19`` at revision 4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b.
- GPT-2's tokenizer files, ``openai-community/gpt2`` at revision
  607a30d783dfa663caf39e06633721c8d4cfcd7e.
- The hosted sets: ``RMT-team/babilong`` at
  ee0d588794c7ac098062ee0d247c733d62e94fe2, 0k-128k, and
  ``RMT-team/babilong-1k-samples`` at
  fc4d1a584dfc498c37578753bee4cdd91b987ae2, 0k-32k.

Examples:
  prepare_data.py
  prepare_data.py --directory /opt/scratch/datasets/babilong

'''
# fmt: on

from __future__ import annotations

from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib import request

import argparse
import hashlib
import zipfile


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable


MANIFEST: Final = _CWD / "prepare_data_sha256.txt"
"""Each staged file's SHA-256 and path, as ``sha256sum`` prints them."""

ZIP: Final = "tasks_1-20_v1-2.zip"
"""The bAbI archive, unpacked into the staged directory."""

_HF: Final = "https://huggingface.co"

SOURCES: Final = {
    "babilong/": f"{_HF}/datasets/RMT-team/babilong/resolve/ee0d588794c7ac098062ee0d247c733d62e94fe2/",
    "babilong-1k-samples/": f"{_HF}/datasets/RMT-team/babilong-1k-samples/resolve/fc4d1a584dfc498c37578753bee4cdd91b987ae2/",
    "pg19/test/": "https://storage.googleapis.com/deepmind-gutenberg/test/",
    "pg19/metadata.csv": "https://storage.googleapis.com/deepmind-gutenberg/metadata.csv",
    "pg19/pg19.py": f"{_HF}/datasets/deepmind/pg19/resolve/4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b/pg19.py",
    "pg19/": f"{_HF}/datasets/deepmind/pg19/resolve/4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b/data/",
    "gpt2/": f"{_HF}/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/",
    ZIP: f"https://raw.githubusercontent.com/booydar/babilong/7a6efee29f5cac03c3c410e6799c80fd2ffe3610/data/{ZIP}",
}
"""Each staged path prefix and the URL its remainder is appended to; the first
prefix a path starts with wins."""


def main() -> int:
    """Stage every file.

    Returns:
      result: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    print(prepare(flags.directory))
    return 0


def prepare(
    directory: Path,
    *,
    manifest: Path = MANIFEST,
    download: Callable[[str], bytes] | None = None,
) -> Path:
    """Fetch and check every file of ``manifest`` into ``directory``; unpack bAbI.

    Args:
      directory: The staged root.
      manifest: ``sha256sum`` lines of the files to stage.
      download: Returns the body at a URL; ``None`` fetches it.

    Returns:
      directory: The staged root.

    Raises:
      ValueError: A download's digest is not the manifest's.

    """
    for line in manifest.read_text().splitlines():
        # ``sha256sum``'s format: 64 hex digits, two spaces, the name.
        digest, name = line[:64], line[66:]
        path = directory / name
        # A file left truncated or changed is fetched again.
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = source_url(name)
        payload = (download or fetch)(url)
        found = hashlib.sha256(payload).hexdigest()
        if found != digest:
            raise ValueError(f"{url} has digest {found}; expected {digest}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    with zipfile.ZipFile(directory / ZIP) as archive:
        archive.extractall(directory)
    return directory


def source_url(name: str) -> str:
    """Return the pinned URL of a staged path.

    Args:
      name: The path, relative to the staged root.

    Returns:
      url: Its source.

    Raises:
      ValueError: No source holds ``name``.

    """
    for prefix, url in SOURCES.items():
        if name.startswith(prefix):
            return url + name.removeprefix(prefix)
    raise ValueError(f"No source for {name}.")


def fetch(url: str) -> bytes:
    """Return the body served at ``url``."""
    with cast(HTTPResponse, request.urlopen(url)) as response:  # noqa: S310 -- Only the fixed https sources are passed.
        return response.read()


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/babilong"),
        help="Where the inputs are staged.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
