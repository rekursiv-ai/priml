#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Download tiny Shakespeare's ``input.txt`` for the shakespeare_char baseline.

Fetches the file nanoGPT's ``data/shakespeare_char/prepare.py`` fetches and
checks its SHA-256. A file already present is left alone. Encoding and the
90/10 split happen at load, in ``priml.baselines.shakespeare_char.data``.

Examples:
  prepare_data.py
  prepare_data.py --directory /data/root/datasets/shakespeare_char

'''
# fmt: on

from __future__ import annotations

from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib import request

import argparse
import hashlib


if TYPE_CHECKING:
    from collections.abc import Callable


URL: Final = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)
"""Where the corpus is published; the URL nanoGPT's ``prepare.py`` reads."""

SHA256: Final = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
"""Digest of the 1,115,394-byte file."""


def main() -> int:
    """Download the corpus.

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


def prepare(directory: Path, *, download: Callable[[str], bytes] | None = None) -> Path:
    """Write ``input.txt`` into ``directory`` unless it is already there.

    Args:
      directory: Destination for ``input.txt``.
      download: Returns the body at a URL; ``None`` fetches it.

    Returns:
      path: The file.

    Raises:
      ValueError: The download's digest is not :data:`SHA256`.

    """
    path = directory / "input.txt"
    if path.exists():
        return path
    payload = (download or fetch)(URL)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{URL} has digest {digest}; expected {SHA256}.")
    directory.mkdir(parents=True, exist_ok=True)
    # Written beside the file and renamed: an interrupted write must not leave
    # a truncated file that the existence check above would later accept.
    staging = path.with_suffix(".txt.partial")
    staging.write_bytes(payload)
    staging.replace(path)
    return path


def fetch(url: str) -> bytes:
    """Return the body served at ``url``."""
    with cast(HTTPResponse, request.urlopen(url)) as response:  # noqa: S310 -- Only the fixed https URL is passed.
        return response.read()


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/shakespeare_char"),
        help="Where input.txt is written.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
