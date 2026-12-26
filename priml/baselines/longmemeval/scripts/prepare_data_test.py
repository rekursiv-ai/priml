from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import argparse
import hashlib
import io

import pytest

from priml.baselines.longmemeval.scripts import prepare_data
from priml.baselines.longmemeval.scripts.prepare_data import Release


if TYPE_CHECKING:
    from collections.abc import Iterator


BODY = b"[{}, {}]"


def _release(body: bytes = BODY) -> Release:
    return Release(
        repo="owner/data-set",
        revision="abc",
        name="file.json",
        sha256=hashlib.sha256(body).hexdigest(),
        size=len(body),
    )


def _chunks(url: str) -> Iterator[bytes]:
    assert url == "https://huggingface.co/datasets/owner/data-set/resolve/abc/file.json"
    yield BODY[:3]
    yield BODY[3:]


def test_a_release_names_its_url_and_staged_path() -> None:
    release = _release()
    assert release.url == (
        "https://huggingface.co/datasets/owner/data-set/resolve/abc/file.json"
    )
    assert release.path == Path("data-set/file.json")


def test_a_download_with_the_pinned_digest_and_size_is_written(tmp_path: Path) -> None:
    path = prepare_data.prepare(tmp_path / "root", _release(), download=_chunks)
    assert path == tmp_path / "root" / "data-set" / "file.json"
    assert path.read_bytes() == BODY
    assert sorted(p.name for p in path.parent.iterdir()) == ["file.json"]


@pytest.mark.parametrize(
    "release",
    [
        Release(repo="o/d", revision="r", name="f", sha256="0" * 64, size=len(BODY)),
        Release(
            repo="o/d",
            revision="r",
            name="f",
            sha256=hashlib.sha256(BODY).hexdigest(),
            size=len(BODY) + 2,
        ),
    ],
    ids=["digest", "size"],
)
def test_a_download_with_another_digest_or_size_is_refused(
    tmp_path: Path,
    release: Release,
) -> None:
    with pytest.raises(ValueError, match="has digest"):
        prepare_data.prepare(
            tmp_path,
            release,
            download={release.url: iter([BODY])}.__getitem__,
        )
    assert list((tmp_path / "d").iterdir()) == []


def test_an_interrupted_write_leaves_only_the_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(self: Path, target: Path) -> Path:
        raise KeyboardInterrupt(self, target)

    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        prepare_data.prepare(tmp_path, _release(), download=_chunks)
    assert [p.name for p in (tmp_path / "data-set").iterdir()] == ["file.json.partial"]


def test_an_interrupted_download_is_started_over(tmp_path: Path) -> None:
    (tmp_path / "data-set").mkdir()
    (tmp_path / "data-set" / "file.json.partial").write_bytes(BODY[:3])
    path = prepare_data.prepare(tmp_path, _release(), download=_chunks)
    assert path.read_bytes() == BODY
    assert [p.name for p in path.parent.iterdir()] == ["file.json"]


def test_a_present_file_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "data-set").mkdir()
    (tmp_path / "data-set" / "file.json").write_text("kept")
    path = prepare_data.prepare(tmp_path, _release(), download=pytest.fail)
    assert path.read_text() == "kept"


def test_fetch_yields_the_body_in_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []

    def urlopen(url: str) -> io.BytesIO:
        opened.append(url)
        return io.BytesIO(b"abcde")

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert list(prepare_data.fetch("https://example.test/x", chunk_bytes=2)) == [
        b"ab",
        b"cd",
        b"e",
    ]
    assert opened == ["https://example.test/x"]


def test_the_releases_are_the_pinned_revisions() -> None:
    assert [(r.repo, r.revision, r.name) for r in prepare_data.RELEASES] == [
        ("xiaowu0162/longmemeval", prepare_data.ORIGINAL, "longmemeval_s"),
        ("xiaowu0162/longmemeval", prepare_data.ORIGINAL, "longmemeval_m"),
        ("xiaowu0162/longmemeval", prepare_data.ORIGINAL, "longmemeval_oracle"),
        (
            "xiaowu0162/longmemeval-cleaned",
            prepare_data.CLEANED,
            "longmemeval_s_cleaned.json",
        ),
        (
            "xiaowu0162/longmemeval-cleaned",
            prepare_data.CLEANED,
            "longmemeval_oracle.json",
        ),
    ]


def test_the_cli_prepares_every_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for release in prepare_data.RELEASES:
        (tmp_path / release.path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / release.path).write_text("kept")
    monkeypatch.setattr("sys.argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    assert capsys.readouterr().out.split() == [
        str(tmp_path / r.path) for r in prepare_data.RELEASES
    ]


def test_help_shows_the_docstring_prose_and_not_the_shell_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    out = capsys.readouterr().out
    assert out.split("\n\n", 1)[1].startswith("Download the LongMemEval files")
    assert "exec uv" not in out


def test_help_runs_without_a_docstring(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Under ``python -OO`` the module has no docstring."""
    monkeypatch.setattr(prepare_data, "__doc__", None)
    monkeypatch.setattr("sys.argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    assert "--directory" in capsys.readouterr().out


def test_the_default_directory_is_the_scratch_dataset() -> None:
    parser = argparse.ArgumentParser()
    prepare_data._add_arguments(parser)
    flags = cast(prepare_data.Flags, parser.parse_args([]))
    assert flags.directory == Path("/opt/scratch/datasets/longmemeval")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
