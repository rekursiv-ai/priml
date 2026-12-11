from __future__ import annotations

from pathlib import Path
from typing import cast

import argparse
import hashlib
import io

import pytest

from priml.baselines.nanogpt.scripts import prepare_data


def test_a_download_with_the_pinned_digest_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = b"to be or not to be"
    monkeypatch.setattr(prepare_data, "SHA256", hashlib.sha256(body).hexdigest())
    asked: list[str] = []

    def download(url: str) -> bytes:
        asked.append(url)
        return body

    path = prepare_data.prepare(tmp_path / "text", download=download)
    assert path == tmp_path / "text" / "input.txt"
    assert path.read_bytes() == body
    assert asked == [prepare_data.URL]
    assert not (tmp_path / "text" / "input.txt.partial").exists()


def test_a_download_with_another_digest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has digest"):
        prepare_data.prepare(tmp_path, download=lambda url: url.encode())
    assert not (tmp_path / "input.txt").exists()


def test_a_present_file_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "input.txt").write_text("kept")
    path = prepare_data.prepare(tmp_path, download=pytest.fail)
    assert path.read_text() == "kept"


def test_the_cli_prepares_the_named_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "input.txt").write_text("kept")
    monkeypatch.setattr("sys.argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "input.txt")


def test_fetch_reads_the_response_body(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    class _Response(io.BytesIO):
        pass

    def urlopen(url: str) -> _Response:
        opened.append(url)
        return _Response(b"body")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert prepare_data.fetch("https://example.test/x") == b"body"
    assert opened == ["https://example.test/x"]


def test_the_default_directory_is_the_scratch_dataset() -> None:
    parser = argparse.ArgumentParser()
    prepare_data._add_arguments(parser)
    flags = cast(prepare_data.Flags, parser.parse_args([]))
    assert flags.directory == Path("/opt/scratch/datasets/shakespeare_char")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
