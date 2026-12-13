#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Stage RULER's corpora and the model tokenizer, each pinned and checked by SHA-256.

Every file named in ``pins.tsv`` (beside this script) is fetched from its
pinned URL into ``--directory`` unless present, and refused unless its digest
matches. Then the derived files RULER's generators read are built:

- ``PaulGrahamEssays.json``: their ``download_paulgraham_essay.py`` run on
  the pinned pages. They scraped paulgraham.com live, so the authors' own copy
  is not recoverable; the pages are pinned as Wayback Machine captures (the
  200 capture nearest 2024-04-01) and the gkamradt/LLMTest_NeedleInAHaystack
  files at commit 916227baa5ac3aa801aa1f11dd923e1c92aef1ca.
- ``wonderwords/{noun,adjective,verb}list.txt``: from the wonderwords 2.2.0
  wheel, the release RULER's 2024 container installed.
- ``nltk_data/tokenizers/punkt{,_tab}/``: nltk's sentence models at nltk_data
  commit 550b6625bcef1f2abff2ff770a5a0d272c9c6b2a.

Licenses: Paul Graham's essays are his, with no license; the gkamradt
repository is MIT; SQuAD 2.0 and HotpotQA are CC BY-SA 4.0; wonderwords is
MIT; ``english_words.json`` ships in RULER (Apache-2.0); the Phi-3 tokenizer
is MIT. None of this text enters the repository.

Examples:
  prepare_data.py
  prepare_data.py --directory /data/root/datasets/ruler

'''
# fmt: on

from __future__ import annotations

from http.client import HTTPResponse
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib import request

import argparse
import gzip
import hashlib
import json
import zipfile

from bs4 import BeautifulSoup

import html2text


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable


PINS: Final[Path] = _CWD / "pins.tsv"
"""Destination, URL, and SHA-256 of every fetched file, one per line."""


def main() -> int:
    """Stage everything into ``--directory``.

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
    download: Callable[[str], bytes] | None = None,
    pins: Path = PINS,
) -> Path:
    """Fetch every pinned file into ``directory``, then build the derived ones.

    Args:
      directory: Destination root.
      download: Returns the body at a URL; ``None`` fetches it.
      pins: The pin table.

    Returns:
      directory: The root, now complete.

    """
    rows = pin_rows(pins)
    for name, url, sha256 in rows:
        fetch_pinned(directory / name, url, sha256, download=download or fetch)
    essays = [
        (url, directory / name)
        for name, url, _ in rows
        if name.startswith("raw/essays/")
    ]
    _write(directory / "PaulGrahamEssays.json", essay_corpus(essays).encode())
    with zipfile.ZipFile(
        directory / "raw" / "wonderwords-2.2.0-py3-none-any.whl",
    ) as wheel:
        for word_list in ("nounlist.txt", "adjectivelist.txt", "verblist.txt"):
            _write(
                directory / "wonderwords" / word_list,
                wheel.read(f"wonderwords/assets/{word_list}"),
            )
    for model in ("punkt", "punkt_tab"):
        with zipfile.ZipFile(directory / "raw" / f"{model}.zip") as archive:
            archive.extractall(directory / "nltk_data" / "tokenizers")
    return directory


def pin_rows(pins: Path) -> list[tuple[str, str, str]]:
    """Read the pin table: ``destination<TAB>url<TAB>sha256`` per line.

    Args:
      pins: The table.

    Returns:
      rows: Each pin, in file order.

    """
    rows: list[tuple[str, str, str]] = []
    for line in pins.read_text().splitlines():
        name, url, sha256 = line.split("\t")
        rows.append((name, url, sha256))
    return rows


def fetch_pinned(
    path: Path,
    url: str,
    sha256: str,
    *,
    download: Callable[[str], bytes],
) -> None:
    """Write ``url``'s body to ``path`` unless present; refuse another digest.

    Args:
      path: Destination.
      url: The pinned URL.
      sha256: Its expected digest.
      download: Returns the body at a URL.

    Raises:
      ValueError: The body's digest is not ``sha256``.

    """
    if path.exists():
        return
    payload = download(url)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha256:
        raise ValueError(f"{url} has digest {digest}; expected {sha256}.")
    _write(path, payload)


def essay_corpus(essays: list[tuple[str, Path]]) -> str:
    """Return ``PaulGrahamEssays.json`` as their ``download_paulgraham_essay.py`` writes it.

    Each ``.html`` page is decoded as they decode it, its first ``<font>``
    converted by html2text with their options; each other file is decoded
    as UTF-8. Their script writes each to a ``.txt`` file and reads them back
    in text mode, repository files first, each group sorted by file name, so
    the text is joined that way with text mode's newline translation.

    Args:
      essays: Each page's URL in their list and its pinned body on disk.

    Returns:
      corpus: ``{"text": ...}`` as ``json.dump`` writes it.

    """
    converter = html2text.HTML2Text()
    converter.ignore_images = True
    converter.ignore_tables = True
    # Theirs also sets ``escape_all`` and ``reference_links``, which HTML2Text
    # does not have; those two lines add unused attributes and change nothing.
    converter.mark_code = (
        False  # pragma: no mutate[truthiness] -- html2text tests only its truth.
    )
    pages: dict[str, str] = {}
    files: dict[str, str] = {}
    for url, path in essays:
        name = url.split("/")[-1]
        if ".html" in url:
            # Their second argument is the error handler: "utf-8" names none, so
            # a bad escape raises LookupError rather than decoding.
            content = wayback_body(
                path.read_bytes(),
            ).decode(
                "unicode_escape",  # pragma: no mutate[case-insensitive] -- Codec names ignore case.
                "utf-8",
            )
            soup = BeautifulSoup(content, "html.parser")
            pages[name.replace(".html", ".txt")] = converter.handle(
                str(soup.find("font")),
            )
        else:
            files[name] = path.read_bytes().decode()
    # Their ``glob("*.txt")`` reads back only names ending in ``.txt``.
    text = "".join(
        group[name].replace("\r\n", "\n").replace("\r", "\n")
        for group in (files, pages)
        for name in sorted(group)
        if name.endswith(".txt")
    )
    return json.dumps({"text": text})


def wayback_body(raw: bytes) -> bytes:
    """Return the page a plain ``urlopen`` of the live site got, from a capture's bytes.

    The Wayback Machine serves some captures (``id_``) as the gzip-encoded
    body the site sent its crawler; their script's ``urlopen`` asked for no
    encoding, so got the page decoded.

    Args:
      raw: A capture's bytes, as served.

    Returns:
      page: The bytes, gunzipped when they are gzip.

    """
    return gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw


def fetch(url: str) -> bytes:
    """Return the body served at ``url``, after any redirect.

    A redirect to other content (the Wayback Machine sometimes sends a
    capture's request to a different capture) fails :func:`fetch_pinned`'s
    digest check.

    Args:
      url: A pinned https URL.

    Returns:
      body: The bytes served.

    """
    with cast(HTTPResponse, request.urlopen(url)) as response:  # noqa: S310 -- Only pinned https URLs are passed.
        return response.read()


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/ruler"),
        help="Where everything is staged.",
    )


# An interrupted write must not leave a truncated file that the existence check of
# :func:`fetch_pinned` would later accept.
def _write(path: Path, payload: bytes) -> None:
    """Write ``payload`` beside ``path``, then rename it there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.partial")
    staging.write_bytes(payload)
    staging.replace(path)


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
