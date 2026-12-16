"""Tests for replacing a file whole through a hidden sibling."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import stat

import pytest

from priml.lib.files.atomic import write_atomically


if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO


@pytest.mark.parametrize("durable", [False, True])
def test_a_write_replaces_the_file_and_leaves_nothing_beside_it(
    tmp_path: Path,
    durable: bool,
) -> None:
    path = tmp_path / "record.json"
    path.write_bytes(b"old")
    write_atomically(path, write=lambda stream: stream.write(b"new"), durable=durable)
    assert path.read_bytes() == b"new"
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


def test_the_staging_file_is_a_hidden_partial_sibling(tmp_path: Path) -> None:
    staged: list[str] = []
    write_atomically(
        tmp_path / "latent.npy",
        write=lambda _: staged.extend(entry.name for entry in tmp_path.iterdir()),
    )
    [name] = staged
    assert name.startswith(".latent.npy.")
    assert name.endswith(".partial")


def test_concurrent_writers_never_share_a_staging_file(tmp_path: Path) -> None:
    """A second writer finishing inside the first must not move the first's file."""
    path = tmp_path / "shared.png"
    write_atomically(path, write=partial(_write_around, path=path))
    assert path.read_bytes() == b"outer"
    assert [entry.name for entry in tmp_path.iterdir()] == ["shared.png"]


def _write_around(stream: BinaryIO, *, path: Path) -> None:
    write_atomically(path, write=lambda inner: inner.write(b"inner"))
    stream.write(b"outer")


def test_a_failed_write_keeps_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_bytes(b"old")
    with pytest.raises(ValueError, match=r"^interrupted$"):
        write_atomically(path, write=_interrupted)
    assert path.read_bytes() == b"old"
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


def _interrupted(stream: BinaryIO) -> None:
    stream.write(b"half")
    raise ValueError("interrupted")


@pytest.mark.parametrize("durable", [False, True])
def test_a_rename_the_filesystem_refuses_leaves_the_target_and_no_staging(
    tmp_path: Path,
    durable: bool,
) -> None:
    """A file cannot be renamed over a directory: the real fault of a failed publish."""
    path = tmp_path / "record.json"
    path.mkdir()
    (path / "kept").write_bytes(b"kept")
    with pytest.raises(IsADirectoryError):
        write_atomically(
            path,
            write=lambda stream: stream.write(b"new"),
            durable=durable,
        )
    assert (path / "kept").read_bytes() == b"kept"
    assert [entry.name for entry in tmp_path.iterdir()] == ["record.json"]


def test_the_new_file_takes_the_mode_any_new_file_takes(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.write_bytes(b"")
    written = tmp_path / "written"
    write_atomically(written, write=lambda stream: stream.write(b""))
    assert stat.S_IMODE(written.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
