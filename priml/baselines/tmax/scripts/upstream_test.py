"""Tests for TMax checkout identity and import-root resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

import subprocess

import pytest

from priml.baselines.tmax.scripts import upstream


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _checkout(tmp_path: Path) -> Path:
    root = tmp_path / "tmax"
    (root / upstream.OPEN_INSTRUCT).mkdir(parents=True)
    return root


def test_resolve_checkout_requires_open_instruct(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No TMax checkout"):
        upstream.resolve_checkout(tmp_path / "missing")
    root = tmp_path / "not-tmax"
    root.mkdir()
    with pytest.raises(FileNotFoundError, match="not a TMax checkout"):
        upstream.resolve_checkout(root)


def test_no_path_resolves_the_staged_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _checkout(tmp_path)
    monkeypatch.setattr(upstream, "DEFAULT_CHECKOUT", root)
    assert upstream.resolve_checkout() == root


def test_verify_checkout_accepts_only_the_pinned_commit(tmp_path: Path) -> None:
    root = _checkout(tmp_path)
    assert (
        upstream.verify_checkout(
            root,
            read_commit=lambda _root: upstream.UPSTREAM_COMMIT,
            read_status=lambda _root: "",
        )
        == root
    )
    with pytest.raises(ValueError, match="reproduces"):
        upstream.verify_checkout(
            root,
            read_commit=lambda _root: "deadbeef",
            read_status=lambda _root: "",
        )


def test_verify_checkout_names_an_unreadable_commit_and_the_fix(tmp_path: Path) -> None:
    root = _checkout(tmp_path)
    read: list[Path] = []

    def read_commit(path: Path) -> str:
        read.append(path)
        return ""

    with pytest.raises(ValueError, match="unknown") as raised:
        upstream.verify_checkout(root, read_commit=read_commit)
    assert read == [root]
    assert str(raised.value) == (
        f"{root} is at TMax commit (unknown), but this baseline reproduces "
        f"{upstream.UPSTREAM_COMMIT}. Check out the pinned commit, or stage a "
        "fresh checkout with "
        "`python -m priml.baselines.tmax.scripts.prepare_data`."
    )


def test_verify_checkout_refuses_a_dirty_pinned_tree(tmp_path: Path) -> None:
    root = _checkout(tmp_path)
    read: list[Path] = []

    def read_status(path: Path) -> str:
        read.append(path)
        return "\n".join(f" M f{index}.py" for index in range(6))

    with pytest.raises(ValueError, match="local modifications") as raised:
        upstream.verify_checkout(
            root,
            read_commit=lambda _root: upstream.UPSTREAM_COMMIT,
            read_status=read_status,
        )
    assert read == [root]
    preview = [f" M f{index}.py" for index in range(5)]
    assert str(raised.value) == (
        f"{root} is at the pinned commit but has local modifications: "
        f"{preview}. Use a clean checkout so the recorded commit identifies "
        "the code that runs."
    )


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)  # noqa: S603, S607 -- Fixed Git executable in a tmp repo.


@pytest.fixture
def git_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a one-commit repo under an isolated git config."""
    config = tmp_path / "gitconfig"
    config.write_text("[user]\n\tname = t\n\temail = t@t\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-qm", "init")
    return root


def test_head_commit_reads_the_full_sha(git_repo: Path) -> None:
    commit = upstream.head_commit(git_repo)
    assert len(commit) == 40
    assert all(c in "0123456789abcdef" for c in commit)


def test_working_tree_status_reports_untracked_and_modified_files(
    git_repo: Path,
) -> None:
    assert not upstream.working_tree_status(git_repo)
    (git_repo / "a.txt").write_text("b\n", encoding="utf-8")
    (git_repo / "new.txt").write_text("n\n", encoding="utf-8")
    status = upstream.working_tree_status(git_repo)
    assert "a.txt" in status
    assert "new.txt" in status


@pytest.mark.parametrize("reader", [upstream.head_commit, upstream.working_tree_status])
def test_git_readers_refuse_a_non_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: Callable[[Path], str],
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"checkout|inspected"):
        reader(tmp_path)


@pytest.mark.parametrize("reader", [upstream.head_commit, upstream.working_tree_status])
def test_git_readers_report_a_missing_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reader: Callable[[Path], str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="git is unavailable"):
        reader(tmp_path)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
