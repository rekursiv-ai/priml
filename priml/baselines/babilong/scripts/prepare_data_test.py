"""Tests for staging BABILong's inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from urllib import request

import argparse
import hashlib
import io
import sys
import zipfile

import pytest

from priml.baselines.babilong.scripts import prepare_data


if TYPE_CHECKING:
    from pathlib import Path


def _manifest(tmp_path: Path, files: dict[str, bytes]) -> Path:
    path = tmp_path / "sha256.txt"
    lines = [
        f"{hashlib.sha256(body).hexdigest()}  {name}" for name, body in files.items()
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_every_file_is_fetched_from_its_pinned_source_checked_and_unpacked(
    tmp_path: Path,
) -> None:
    # Two spaces inside a name: ``sha256sum`` separates only the first pair.
    book = "pg19/test/1  a.txt"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("tasks_1-20_v1-2/en-10k/qa1_x_train.txt", "1 a\n")
    files = {book: b"book", prepare_data.ZIP: buffer.getvalue()}
    fetched: list[str] = []

    def download(url: str) -> bytes:
        fetched.append(url)
        return files[book] if url.endswith("a.txt") else files[prepare_data.ZIP]

    directory = tmp_path / "data"
    manifest = _manifest(tmp_path, files)
    assert (
        prepare_data.prepare(directory, manifest=manifest, download=download)
        == directory
    )
    assert fetched == [
        "https://storage.googleapis.com/deepmind-gutenberg/test/1  a.txt",
        prepare_data.SOURCES[prepare_data.ZIP],
    ]
    assert (directory / book).read_bytes() == b"book"
    assert (directory / "tasks_1-20_v1-2" / "en-10k" / "qa1_x_train.txt").is_file()
    prepare_data.prepare(directory, manifest=manifest, download=download)
    assert len(fetched) == 2
    # A truncated file, as an interrupted write leaves, is fetched again; one
    # already right before it does not stop the check.
    (directory / prepare_data.ZIP).write_bytes(b"PK")
    prepare_data.prepare(directory, manifest=manifest, download=download)
    assert fetched[2:] == [fetched[1]]
    assert (directory / prepare_data.ZIP).read_bytes() == files[prepare_data.ZIP]


def test_fetch_returns_the_body_and_closes_the_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = io.BytesIO(b"body")
    opened: list[str] = []

    def urlopen(url: str) -> io.BytesIO:
        opened.append(url)
        return response

    monkeypatch.setattr(request, "urlopen", urlopen)
    assert prepare_data.fetch("https://x/y") == b"body"
    assert opened == ["https://x/y"]
    assert response.closed


def test_a_wrong_digest_is_refused(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, {"gpt2/vocab.json": b"right"})
    digest = hashlib.sha256(b"wrong").hexdigest()
    with pytest.raises(
        ValueError,
        match=rf"/vocab.json has digest {digest}; expected ",
    ):
        prepare_data.prepare(
            tmp_path / "d",
            manifest=manifest,
            download=lambda _: b"wrong",
        )
    assert not (tmp_path / "d" / "gpt2" / "vocab.json").exists()


def test_each_path_maps_to_its_pinned_url() -> None:
    hf = "https://huggingface.co"
    assert prepare_data.source_url("babilong/data/qa1/0k.json") == (
        f"{hf}/datasets/RMT-team/babilong/resolve/"
        "ee0d588794c7ac098062ee0d247c733d62e94fe2/data/qa1/0k.json"
    )
    assert prepare_data.source_url("babilong-1k-samples/0k/qa1.parquet").endswith(
        "fc4d1a584dfc498c37578753bee4cdd91b987ae2/0k/qa1.parquet",
    )
    assert prepare_data.source_url("pg19/test_files.txt") == (
        f"{hf}/datasets/deepmind/pg19/resolve/"
        "4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b/data/test_files.txt"
    )
    assert prepare_data.source_url("pg19/pg19.py").endswith("dd87ad8b/pg19.py")
    assert prepare_data.source_url("pg19/metadata.csv") == (
        "https://storage.googleapis.com/deepmind-gutenberg/metadata.csv"
    )
    assert prepare_data.source_url("gpt2/merges.txt").endswith(
        "607a30d783dfa663caf39e06633721c8d4cfcd7e/merges.txt",
    )
    with pytest.raises(ValueError, match="No source for other"):
        prepare_data.source_url("other")


def test_the_manifest_names_every_staged_input() -> None:
    names = [
        line.split("  ")[1] for line in prepare_data.MANIFEST.read_text().splitlines()
    ]
    assert len(names) == 263
    assert all(prepare_data.source_url(name) for name in names)
    assert sum(name.startswith("pg19/test/") for name in names) == 100


def test_main_prints_the_staged_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[Path] = []

    def prepare(directory: Path) -> Path:
        calls.append(directory)
        return directory

    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    assert calls == [tmp_path]
    assert capsys.readouterr().out == f"{tmp_path}\n"
    parser = argparse.ArgumentParser()
    prepare_data._add_arguments(parser)
    flags = cast(prepare_data.Flags, parser.parse_args([]))
    assert str(flags.directory) == "/opt/scratch/datasets/babilong"


def test_help_shows_the_docstring_after_its_shell_lines(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    printed = capsys.readouterr().out
    assert "\n\nStage BABILong's inputs at pinned revisions" in printed
    assert "prepare_data.py --directory /opt/scratch/datasets/babilong" in printed
    assert "exec uv" not in printed


def test_help_survives_a_docstring_stripped_by_optimized_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--help"])
    monkeypatch.setattr(prepare_data, "__doc__", None)
    with pytest.raises(SystemExit) as caught:
        prepare_data.main()
    assert caught.value.code == 0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
