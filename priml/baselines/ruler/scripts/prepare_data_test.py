from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import cast

import argparse
import gzip
import hashlib
import io
import zipfile

from treekle import json_loads

import pytest

from priml.baselines.ruler.scripts import prepare_data


PAGE = (
    b"<html><body><font>Ships <b>sail</b> at dawn.\r\nGulls follow.</font>"
    b"<font>Not this one.</font></body></html>"
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test whose stand-in for the download is not the one used."""
    monkeypatch.setattr("urllib.request.urlopen", pytest.fail)


def archive(members: dict[str, bytes]) -> bytes:
    """Return a zip holding ``members``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, body in members.items():
            z.writestr(name, body)
    return buffer.getvalue()


# Made once: a gzip and a zip each hold the second they were made in.
@cache
def bodies() -> dict[str, tuple[str, bytes]]:
    """Every pinned file of a small table: destination to (URL, body)."""
    words = {
        f"wonderwords/assets/{name}": f"{name}\n".encode()
        for name in ("nounlist.txt", "adjectivelist.txt", "verblist.txt")
    }
    return {
        "raw/essays/html/b.html": ("https://w.test/x/b.html", gzip.compress(PAGE)),
        "raw/essays/html/a.html": ("https://w.test/x/a.html", PAGE),
        "raw/essays/repo/c.txt": ("https://g.test/c.txt", b"Repo essay.\r\n"),
        "squad.json": ("https://s.test/squad.json", b"{}"),
        "raw/wonderwords-2.2.0-py3-none-any.whl": (
            "https://p.test/w.whl",
            archive(words),
        ),
        "raw/punkt.zip": ("https://n.test/punkt.zip", archive({"punkt/README": b"p"})),
        "raw/punkt_tab.zip": (
            "https://n.test/punkt_tab.zip",
            archive({"punkt_tab/english/x": b"t"}),
        ),
    }


def pins(tmp_path: Path) -> Path:
    path = tmp_path / "pins.tsv"
    path.write_text(
        "".join(
            f"{name}\t{url}\t{hashlib.sha256(body).hexdigest()}\n"
            for name, (url, body) in bodies().items()
        ),
    )
    return path


def test_every_pinned_file_is_staged_and_the_derived_files_built(
    tmp_path: Path,
) -> None:
    served = dict(bodies().values())
    asked: list[str] = []

    def download(url: str) -> bytes:
        asked.append(url)
        return served[url]

    root = prepare_data.prepare(
        tmp_path / "out",
        download=download,
        pins=pins(tmp_path),
    )
    assert sorted(asked) == sorted(served)
    for name, (_, body) in bodies().items():
        assert (root / name).read_bytes() == body
    assert (root / "wonderwords" / "verblist.txt").read_text() == "verblist.txt\n"
    assert (root / "nltk_data" / "tokenizers" / "punkt" / "README").read_text() == "p"
    assert (root / "nltk_data" / "tokenizers" / "punkt_tab" / "english" / "x").exists()
    text = json_loads((root / "PaulGrahamEssays.json").read_text(), dict[str, str])[
        "text"
    ]
    # Repository files first, then pages, each sorted; a page's first <font> only.
    assert text.startswith("Repo essay.\n")
    assert text.count("Ships **sail** at dawn.") == 2
    assert "Not this one" not in text
    assert "\r" not in text
    assert not list(root.rglob("*.partial"))


def corpus(tmp_path: Path, files: dict[str, bytes]) -> str:
    """Write ``files`` (URL to body) and return the essay text built from them."""
    essays: list[tuple[str, Path]] = []
    for i, (url, body) in enumerate(files.items()):
        path = tmp_path / str(i)
        path.write_bytes(body)
        essays.append((url, path))
    return json_loads(prepare_data.essay_corpus(essays), dict[str, str])["text"]


def test_repository_files_come_first_with_text_mode_newlines(tmp_path: Path) -> None:
    text = corpus(
        tmp_path,
        {
            "https://w.test/z.html": b"<font>Page.</font>",
            "https://g.test/b.txt": b"Repo two.\r",
            "https://g.test/a.txt": b"Repo one.\r\n",
        },
    )
    assert text.startswith("Repo one.\nRepo two.\nPage.")


def test_pages_are_ordered_by_file_name_not_url(tmp_path: Path) -> None:
    text = corpus(
        tmp_path,
        {
            "https://z.test/a.html": b"<font>First.</font>",
            "https://a.test/b.html": b"<font>Second.</font>",
        },
    )
    assert text.index("First.") < text.index("Second.")


def test_only_names_ending_in_txt_are_read_back(tmp_path: Path) -> None:
    """Their ``glob("*.txt")`` skips a repository file of another extension."""
    text = corpus(
        tmp_path,
        {
            "https://g.test/a.md": b"Skipped.",
            "https://w.test/b.html": b"<font>Kept.</font>",
        },
    )
    assert "Skipped." not in text
    assert "Kept." in text


def test_pages_drop_images_and_tables_and_keep_code_plain(tmp_path: Path) -> None:
    text = corpus(
        tmp_path,
        {
            "https://w.test/a.html": (
                b'<font>Look <img src="i.png" alt="pic"> at <code>x</code>.<pre>y = 1</pre>'
                b"<table><tr><td>cell</td><td>two</td></tr></table></font>"
            ),
        },
    )
    assert "pic" not in text
    assert "|" not in text
    assert "[code]" not in text
    assert "cell" in text


def test_a_bad_escape_names_their_handler(tmp_path: Path) -> None:
    """Their second ``decode`` argument names no handler, so a bad escape fails."""
    with pytest.raises(LookupError, match="'utf-8'"):
        corpus(tmp_path, {"https://w.test/a.html": b"<font>bad \\x</font>"})


def test_a_present_file_is_not_fetched_again(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("kept")
    prepare_data.fetch_pinned(path, "https://x.test", "0" * 64, download=pytest.fail)
    assert path.read_text() == "kept"


def test_a_body_with_another_digest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has digest"):
        prepare_data.fetch_pinned(
            tmp_path / "f.txt",
            "https://x.test",
            "0" * 64,
            download=lambda url: url.encode(),
        )
    assert not list(tmp_path.iterdir())


def test_a_gzip_capture_is_decoded_and_any_other_kept() -> None:
    assert prepare_data.wayback_body(gzip.compress(b"page")) == b"page"
    assert prepare_data.wayback_body(b"page") == b"page"


def test_the_table_is_read_in_order(tmp_path: Path) -> None:
    path = tmp_path / "pins.tsv"
    path.write_text("a b\thttps://a\t1\nb/c\thttps://b\t2\n")
    assert prepare_data.pin_rows(path) == [
        ("a b", "https://a", "1"),
        ("b/c", "https://b", "2"),
    ]


class _Response(io.BytesIO):
    """The body served at ``url``."""

    def __init__(self, url: str) -> None:
        super().__init__(url.encode())


def test_fetch_reads_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("urllib.request.urlopen", _Response)
    assert prepare_data.fetch("https://a.test") == b"https://a.test"


def test_the_cli_prepares_the_named_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def prepare(directory: Path) -> Path:
        return directory / "done"

    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr("sys.argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    assert capsys.readouterr().out.strip() == str(tmp_path / "done")


def test_help_shows_the_docstring_prose_and_not_the_shell_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    out = capsys.readouterr().out
    assert "Stage RULER's corpora" in out
    assert "Licenses: Paul Graham's essays" in out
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
    assert flags.directory == Path("/opt/scratch/datasets/ruler")


def test_the_shipped_table_pins_every_file_once() -> None:
    rows = prepare_data.pin_rows(prepare_data.PINS)
    names = [name for name, _, _ in rows]
    assert len(names) == len(set(names)) == 229
    assert sum(name.startswith("raw/essays/html/") for name in names) == 169
    assert sum(name.startswith("raw/essays/repo/") for name in names) == 49
    assert all(len(sha) == 64 for _, _, sha in rows)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
