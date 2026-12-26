"""Tests for rebuilding the recorded TMax fixtures from a rollout archive."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final
from urllib import request

import gzip
import hashlib
import io
import json
import tarfile
import tempfile
import time

from treekle import json_loads

import pytest

from priml.baselines.tmax.scripts import regenerate_recorded_fixtures
from priml.baselines.tmax.scripts.regenerate_recorded_fixtures import PIN, Pin


if TYPE_CHECKING:
    from pathlib import Path


def _records() -> list[dict[str, object]]:
    return [
        {
            "step": 1,
            "prompt_idx": prompt,
            "sample_idx": sample,
            "reward": float(sample),
            "advantage": sample - 0.5,
        }
        for prompt in (0, 1)
        for sample in (0, 1)
    ]


def _lines(records: list[dict[str, object]]) -> list[bytes]:
    return [json.dumps(record).encode() for record in records]


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as tar:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


_TINY: Final = Pin(
    archive_sha256="",
    shard_records=4,
    group_size=2,
    recorded_key=(1, 1, 0),
)
"""Two groups of two samples, keeping step 1's sample 1 of prompt 0 whole."""


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    """Write a tiny archive holding two groups of two samples."""
    return _tar(
        tmp_path / "rollouts.tar",
        {"r/shard.jsonl": b"\n".join(_lines(_records())) + b"\n"},
    )


def _run(
    archive: Path,
    fixtures: Path,
    *,
    write: bool = False,
    records: int = 4,
) -> int:
    return regenerate_recorded_fixtures.regenerate(
        archive,
        fixtures,
        write=write,
        pin=replace(
            _TINY,
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            shard_records=records,
        ),
    )


def test_main_refuses_an_archive_other_than_the_pinned_one(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["regen", "--archive", str(archive), "--fixtures", str(tmp_path)],
    )
    with pytest.raises(ValueError, match="is not the pinned archive"):
        regenerate_recorded_fixtures.main()


@pytest.mark.parametrize("explicit", [False, True])
def test_main_verifies_the_committed_fixtures_unless_told_otherwise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    explicit: bool,
) -> None:
    calls: list[tuple[Path, Path, bool]] = []

    def regenerate(archive: Path, fixtures: Path, *, write: bool) -> int:
        calls.append((archive, fixtures, write))
        return 0

    monkeypatch.setattr(regenerate_recorded_fixtures, "regenerate", regenerate)
    archive = tmp_path / "a.tar"
    flags = [f"--fixtures={tmp_path}", "--write"] if explicit else []
    monkeypatch.setattr("sys.argv", ["regen", f"--archive={archive}", *flags])
    assert regenerate_recorded_fixtures.main() == 0
    [(used, fixtures, write)] = calls
    assert (used, write) == (archive, explicit)
    if explicit:
        assert fixtures == tmp_path
    else:
        assert (fixtures / "recorded_rollout.jsonl.gz").is_file()
        assert (fixtures / "recorded_advantages.json").is_file()


def test_write_then_verify_round_trips(
    archive: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    assert _run(archive, fixtures, write=True) == 0
    assert "rewrote" in capsys.readouterr().out
    line = gzip.decompress((fixtures / "recorded_rollout.jsonl.gz").read_bytes())
    assert json.loads(line) == _records()[1]
    advantages = (fixtures / "recorded_advantages.json").read_bytes()
    assert json_loads(advantages, dict[str, object]) == {
        "advantage_normalization_type": "centered",
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "groups": [
            {
                "advantage": [-0.5, 0.5],
                "prompt_idx": prompt,
                "reward": [0.0, 1.0],
                "sample_idx": [0, 1],
                "step": 1,
            }
            for prompt in (0, 1)
        ],
        "num_samples_per_prompt_rollout": 2,
        "source": regenerate_recorded_fixtures.SOURCE_NOTE,
    }

    assert _run(archive, fixtures) == 0
    assert capsys.readouterr().out.count("identical") == 2


@pytest.mark.parametrize(
    "drifted",
    ["recorded_rollout.jsonl.gz", "recorded_advantages.json"],
)
def test_verify_fails_when_either_fixture_alone_drifts(
    archive: Path,
    tmp_path: Path,
    drifted: str,
) -> None:
    assert _run(archive, tmp_path, write=True) == 0
    (tmp_path / drifted).unlink()
    with pytest.raises(SystemExit):
        _run(archive, tmp_path)


def test_verify_fails_on_missing_or_drifted_fixtures(
    archive: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stale = gzip.compress(b"stale\n")
    (tmp_path / "recorded_rollout.jsonl.gz").write_bytes(stale)
    with pytest.raises(SystemExit) as exit_info:
        _run(archive, tmp_path)
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "recorded_rollout.jsonl.gz: differs from the committed fixture" in out
    assert "recorded_advantages.json: missing" in out
    assert (tmp_path / "recorded_rollout.jsonl.gz").read_bytes() == stale


def test_verify_compares_the_gzipped_record_by_content(
    archive: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Accept a gzip that holds the same record under different compression."""
    assert _run(archive, tmp_path, write=True) == 0
    fixture = tmp_path / "recorded_rollout.jsonl.gz"
    content = gzip.decompress(fixture.read_bytes())
    recompressed = gzip.compress(content, compresslevel=1, mtime=1)
    assert recompressed != fixture.read_bytes()
    fixture.write_bytes(recompressed)
    capsys.readouterr()

    assert _run(archive, tmp_path) == 0
    assert "recorded_rollout.jsonl.gz: identical" in capsys.readouterr().out


def test_write_is_reproducible(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rewrite the same record to the same gzip bytes at a different time."""
    fixture = tmp_path / "recorded_rollout.jsonl.gz"
    # Two writes in the same second would match even with a timestamped header.
    monkeypatch.setattr(time, "time", lambda: 1.0)
    assert _run(archive, tmp_path, write=True) == 0
    first = fixture.read_bytes()
    fixture.unlink()
    monkeypatch.setattr(time, "time", lambda: 2.0)
    assert _run(archive, tmp_path, write=True) == 0
    assert fixture.read_bytes() == first


def test_a_shard_with_the_wrong_record_count_is_refused(
    archive: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Expected 5 records, found 4"):
        _run(archive, tmp_path, records=5)


def test_archive_prefers_an_explicit_path(tmp_path: Path) -> None:
    assert (
        regenerate_recorded_fixtures._archive(tmp_path / "a.tar") == tmp_path / "a.tar"
    )


def test_archive_downloads_once_into_the_temp_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    fetched: list[tuple[str, Path]] = []

    def fake_retrieve(url: str, target: Path) -> None:
        fetched.append((url, target))
        target.write_bytes(b"x")

    monkeypatch.setattr(request, "urlretrieve", fake_retrieve)
    first = regenerate_recorded_fixtures._archive(None)
    second = regenerate_recorded_fixtures._archive(None)
    assert first == second == tmp_path / "tmax_rollouts_part000.tar.zst"
    assert fetched == [(regenerate_recorded_fixtures.ARCHIVE_URL, first)]


def test_verify_sha256_rejects_an_unpinned_archive(tmp_path: Path) -> None:
    path = tmp_path / "other.tar"
    path.write_bytes(b"not it")
    with pytest.raises(ValueError, match="is not the pinned archive"):
        regenerate_recorded_fixtures._verify_sha256(path, sha256=PIN.archive_sha256)


@pytest.mark.parametrize("count", [0, 2])
def test_shard_lines_requires_exactly_one_jsonl_member(
    tmp_path: Path,
    count: int,
) -> None:
    members = {f"r/{index}.jsonl": b"{}\n" for index in range(count)}
    path = _tar(tmp_path / "a.tar", {"r/readme.txt": b"hi", **members})
    with pytest.raises(ValueError, match=f"found {count}"):
        regenerate_recorded_fixtures._shard_lines(path)


def test_int_refuses_a_non_int_field() -> None:
    with pytest.raises(TypeError, match="step must be an int, got str"):
        regenerate_recorded_fixtures._int({"step": "1"}, "step")


def test_recorded_line_requires_exactly_one_match() -> None:
    records = _records()
    with pytest.raises(LookupError, match="found 0"):
        regenerate_recorded_fixtures._recorded_line(
            _lines(records),
            records,
            key=(9, 9, 9),
        )


@pytest.mark.parametrize(
    "records",
    [_records()[:3], [_records()[1], _records()[0], *_records()[2:]]],
    ids=["short-group", "out-of-order"],
)
def test_advantages_refuse_a_malformed_group(records: list[dict[str, object]]) -> None:
    with pytest.raises(ValueError, match="ascending file order"):
        regenerate_recorded_fixtures._advantages_bytes(records, pin=_TINY)


def test_advantages_refuse_the_wrong_group_count() -> None:
    with pytest.raises(ValueError, match="Expected 2 groups, built 1"):
        regenerate_recorded_fixtures._advantages_bytes(_records()[:2], pin=_TINY)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
