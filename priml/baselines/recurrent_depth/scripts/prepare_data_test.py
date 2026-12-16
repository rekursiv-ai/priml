from __future__ import annotations

from pathlib import Path
from typing import Self
from urllib import request

import hashlib
import json
import sys

from treekle import ReadError

import pytest

from priml.baselines.recurrent_depth.scripts import prepare_data


def _body(repo: str, filename: str, *, repo_type: str, revision: str) -> bytes:
    """Return what the fake Hub serves: every argument that names the file."""
    return f"{repo_type}:{repo}@{revision}/{filename}".encode()


class _Hub:
    """``hf_hub_download`` over a fake Hub: writes ``local_dir / filename``."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Path]] = []

    def __call__(
        self,
        repo_id: str,
        filename: str,
        *,
        repo_type: str,
        revision: str,
        local_dir: Path,
    ) -> str:
        self.calls.append((repo_id, filename, local_dir))
        path = local_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            _body(repo_id, filename, repo_type=repo_type, revision=revision),
        )
        return str(path)


def test_a_file_is_downloaded_once_and_kept_when_its_digest_matches(
    tmp_path: Path,
) -> None:
    calls: list[int] = []
    path = tmp_path / "f.bin"

    def download() -> None:
        calls.append(1)
        path.write_bytes(b"body")

    digest = hashlib.sha256(b"body").hexdigest()
    assert prepare_data.stage(path, digest, download) == path
    assert prepare_data.stage(path, digest, download) == path
    assert calls == [1]
    assert path.read_bytes() == b"body"


def test_a_wrong_digest_is_refused_and_a_bad_download_removed(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    found = hashlib.sha256(b"body").hexdigest()
    message = f"^{path} has digest {found}; expected {'0' * 64}\\.$"
    with pytest.raises(ValueError, match=message):
        prepare_data.stage(path, "0" * 64, lambda: path.write_bytes(b"body"))
    assert not path.exists()
    # A file already present is checked, and left for a person to inspect.
    path.write_bytes(b"body")
    with pytest.raises(ValueError, match=message):
        prepare_data.stage(path, "0" * 64, lambda: None)
    assert path.exists()


def test_prepare_stages_both_splits_of_each_shard_and_the_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked_up: list[str] = []

    def shard_digest(name: str) -> str:
        looked_up.append(name)
        return hashlib.sha256(
            _body(
                prepare_data.DATASET,
                name,
                repo_type="dataset",
                revision=prepare_data.DATASET_REVISION,
            ),
        ).hexdigest()

    # The tokenizer files as the fake Hub serves them.
    pinned = {
        f"tokenizer/{name}": hashlib.sha256(
            _body(
                prepare_data.TOKENIZER,
                name,
                repo_type="model",
                revision=prepare_data.TOKENIZER_REVISION,
            ),
        ).hexdigest()
        for name in prepare_data.TOKENIZER_FILES
    }
    # Shard 0 is pinned: its digest is not looked up.
    for split in ("train", "validation"):
        name = f"{split}/shard_0_of_4096.parquet"
        pinned[name] = shard_digest(name)
    looked_up.clear()
    monkeypatch.setattr(prepare_data, "SHA256", pinned)
    hub = _Hub()
    staged = prepare_data.prepare(
        tmp_path,
        shards=[0, 4_095],
        fetch=hub,
        sha256=shard_digest,
    )
    assert looked_up == [
        "train/shard_4095_of_4096.parquet",
        "validation/shard_4095_of_4096.parquet",
    ]
    shards = [
        f"{split}/shard_{index}_of_4096.parquet"
        for index in (0, 4_095)
        for split in ("train", "validation")
    ]
    assert [p.relative_to(tmp_path).as_posix() for p in staged] == [
        *shards,
        *(f"tokenizer/{n}" for n in prepare_data.TOKENIZER_FILES),
    ]
    assert hub.calls == [
        *((prepare_data.DATASET, name, tmp_path) for name in shards),
        *(
            (prepare_data.TOKENIZER, name, tmp_path / "tokenizer")
            for name in prepare_data.TOKENIZER_FILES
        ),
    ]


@pytest.mark.parametrize("index", [-1, 4_096])
def test_a_shard_outside_the_dataset_is_refused(tmp_path: Path, index: int) -> None:
    with pytest.raises(
        ValueError,
        match=f"^Shard index {index} is outside 0..4095\\.$",
    ):
        prepare_data.prepare(tmp_path, shards=[index], fetch=_Hub(), sha256=str)


class _Response:
    """What ``urlopen`` returns: a context manager with a body."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        del args

    def read(self) -> bytes:
        return self.body


def test_the_hub_lookup_reads_the_lfs_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, object]] = []
    replies = [[{"lfs": {"oid": "ab" * 32}, "path": "x"}], [{"path": "x"}]]

    def urlopen(req: request.Request) -> _Response:
        sent.append((req.full_url, req.data))
        return _Response(json.dumps(replies.pop(0)).encode())

    monkeypatch.setattr(request, "urlopen", urlopen)
    assert prepare_data.lfs_digest("train/shard_2_of_4096.parquet") == "ab" * 32
    assert sent == [
        (
            (
                f"https://huggingface.co/api/datasets/{prepare_data.DATASET}"
                f"/paths-info/{prepare_data.DATASET_REVISION}"
            ),
            b"paths=train%2Fshard_2_of_4096.parquet",
        ),
    ]
    # A reply without an LFS pointer is refused.
    with pytest.raises(ReadError):
        prepare_data.lfs_digest("train/shard_2_of_4096.parquet")


def test_main_stages_the_default_shards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[Path, list[int]]] = []

    def prepare(directory: Path, *, shards: list[int]) -> list[Path]:
        seen.append((directory, shards))
        return [directory / "a", directory / "b"]

    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--directory", str(tmp_path)])
    assert prepare_data.main() == 0
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--shards", "2", "3"])
    assert prepare_data.main() == 0
    assert seen == [
        (tmp_path, [0, 1]),
        (Path("/opt/scratch/datasets/recurrent_depth"), [2, 3]),
    ]
    printed = capsys.readouterr().out.split()
    assert printed[:2] == [str(tmp_path / "a"), str(tmp_path / "b")]


def test_help_shows_the_whole_description_and_not_the_shell_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["prepare_data", "--help"])
    with pytest.raises(SystemExit):
        prepare_data.main()
    shown = capsys.readouterr().out
    assert "Stage Huginn shards and the huginn-0125 tokenizer" in shown
    assert "prepare_data.py --shards 0 1 2 3" in shown
    assert "exec uv" not in shown
    # Under ``python -OO`` there is no docstring, and no description.
    monkeypatch.setattr(prepare_data, "__doc__", None)
    with pytest.raises(SystemExit):
        prepare_data.main()
    assert "Stage Huginn" not in capsys.readouterr().out


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
