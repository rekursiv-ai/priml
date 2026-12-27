"""Check shard round trips, atomic close, manifests, corruption, and corpora."""

from pathlib import Path
from typing import cast

import dataclasses
import os
import re
import struct
import sys
import zlib

from treekle import json_dumps, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    _HEADER,
    HASH_STRIDE,
    Episode,
    FloorTrace,
    Receipt,
    ReplayEpisode,
    Span,
    read_corpus,
    read_episodes,
    read_manifest,
    read_records,
    read_shard,
    read_snapshots,
    read_summaries,
    record_frame,
    token_frame,
    write_corpus,
    write_replay_shard,
    write_shard,
)
from priml.baselines.craftax.world_model.capture import step
from priml.lib import zstd_compat


def _episode(decisions: int, *, seed: int) -> Episode:
    generator = torch.Generator().manual_seed(seed)
    return Episode(
        receipt=Receipt(
            world_seed=100_000_000 + seed,
            sampling_seed=seed,
            initial_state_hash=0xFFFF_FFFF_FFFF_FFFF - seed,
            arm=1,
            split=0,
        ),
        actions=torch.randint(
            0,
            43,
            (decisions,),
            dtype=torch.uint8,
            generator=generator,
        ),
        hashes=torch.arange(decisions // 256 + 2, dtype=torch.int64) - 7,
        cells=torch.randint(
            0,
            37,
            (decisions, 99, 8),
            dtype=torch.uint8,
            generator=generator,
        ),
        aux=torch.randint(
            0,
            261,
            (decisions, 51),
            dtype=torch.int16,
            generator=generator,
        ),
        reward=torch.randint(
            -1,
            5,
            (decisions,),
            dtype=torch.int16,
            generator=generator,
        ),
        done=torch.arange(decisions) == decisions - 1,
        summary={"death": 1, "floors_reached": [1, 1, 0]},
    )


def _assert_same(left: Episode, right: Episode) -> None:
    assert left.receipt == right.receipt
    assert left.summary == right.summary
    for name in ("actions", "hashes", "cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(left, name)),
            cast("torch.Tensor", getattr(right, name)),
        ), name


def test_shard_round_trip_through_manifest(tmp_path: Path) -> None:
    episodes = [_episode(300, seed=1), _episode(5, seed=2)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={"sha": "x"})
    assert line.episodes == 2
    assert line.decisions == 305
    assert read_manifest(tmp_path) == [line]
    for left, right in zip(episodes, read_shard(tmp_path, line), strict=True):
        _assert_same(left, right)


def test_manifest_lists_shards_in_close_order(tmp_path: Path) -> None:
    lines = [
        write_shard(
            tmp_path,
            index=index,
            episodes=[_episode(3 + index, seed=index)],
            provenance={},
        )
        for index in range(3)
    ]
    assert read_manifest(tmp_path) == lines


def test_a_published_shard_and_its_directory_are_synced_to_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synced: set[int] = set()

    def record(fd: int) -> None:
        synced.add(os.fstat(fd).st_ino)

    monkeypatch.setattr(os, "fsync", record)
    write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    for path in (tmp_path, *tmp_path.iterdir()):
        assert path.stat().st_ino in synced, path.name


def test_leftover_temporary_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "shard-000000.bin.zst.tmp").write_bytes(b"partial")
    assert read_manifest(tmp_path) == []
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    assert read_manifest(tmp_path) == [line]
    assert not list(tmp_path.glob("*.tmp"))


def test_corrupted_shard_is_rejected(tmp_path: Path) -> None:
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    path = tmp_path / f"{line.shard}.frames.zst"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256"):
        read_shard(tmp_path, line)


def test_existing_shard_index_is_refused(tmp_path: Path) -> None:
    write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    with pytest.raises(FileExistsError, match="shard-000000"):
        write_shard(tmp_path, index=0, episodes=[_episode(3, seed=2)], provenance={})


def test_single_episodes_are_read_without_decoding_the_shard(tmp_path: Path) -> None:
    episodes = [_episode(300, seed=1), _episode(5, seed=2), _episode(40, seed=3)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={})
    summaries = read_summaries(tmp_path, line)
    assert [s.decisions for s in summaries] == [300, 5, 40]
    assert [s.receipt for s in summaries] == [e.receipt for e in episodes]
    picked = read_episodes(tmp_path, line, summaries=[summaries[2], summaries[0]])
    _assert_same(picked[0], episodes[2])
    _assert_same(picked[1], episodes[0])


def test_damaged_episode_frame_fails_its_checksum(tmp_path: Path) -> None:
    episodes = [_episode(30, seed=1), _episode(30, seed=2)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={})
    summaries = read_summaries(tmp_path, line)
    path = tmp_path / f"{line.shard}.frames.zst"
    data = bytearray(path.read_bytes())
    span = summaries[1].frames
    assert span is not None
    data[span.offset + span.size // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    assert len(read_episodes(tmp_path, line, summaries=[summaries[0]])) == 1
    with pytest.raises(ValueError, match="episode"):
        read_episodes(tmp_path, line, summaries=[summaries[1]])


def test_records_are_read_without_the_frames(tmp_path: Path) -> None:
    episodes = [_episode(300, seed=1), _episode(5, seed=2)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={})
    summaries = read_summaries(tmp_path, line)
    (tmp_path / f"{line.shard}.frames.zst").unlink()
    (record,) = read_records(tmp_path, line, summaries=[summaries[0]])
    assert record.receipt == episodes[0].receipt
    assert torch.equal(record.actions, episodes[0].actions)
    assert torch.equal(record.hashes, episodes[0].hashes)
    path = tmp_path / f"{line.shard}.bin.zst"
    data = bytearray(path.read_bytes())
    data[summaries[1].bin.offset + summaries[1].bin.size // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="CRC-32"):
        read_records(tmp_path, line, summaries=[summaries[1]])


def test_corpus_freezes_manifest_lines(tmp_path: Path) -> None:
    shard_dir = tmp_path / "train" / "b0" / "w0"
    shard_dir.mkdir(parents=True)
    line = write_shard(
        shard_dir,
        index=0,
        episodes=[_episode(3, seed=1)],
        provenance={},
    )
    corpus = tmp_path / "corpora" / "tiny.json"
    write_corpus(corpus, entries=[(shard_dir, line)])
    assert read_corpus(corpus) == [(shard_dir, line)]
    write_shard(shard_dir, index=1, episodes=[_episode(3, seed=2)], provenance={})
    assert read_corpus(corpus) == [(shard_dir, line)]


def test_summaries_and_corpora_are_written_untagged(tmp_path: Path) -> None:
    """Receipts and manifest lines are plain JSON, readable as their declared types.

    Two corpora land in one new directory two levels down.
    """
    shard_dir = tmp_path / "w0"
    shard_dir.mkdir()
    frames = write_shard(
        shard_dir,
        index=0,
        episodes=[_episode(3, seed=1)],
        provenance={},
    )
    replays = write_replay_shard(
        shard_dir,
        index=1,
        episodes=[_replay_episode(_episode(3, seed=2), snapshots=b"")],
        stride=256,
        provenance={},
    )
    corpora = tmp_path / "frozen" / "corpora"
    for name in ("a.json", "b.json"):
        write_corpus(
            corpora / name,
            entries=[(shard_dir, frames), (shard_dir, replays)],
        )
        assert read_corpus(corpora / name) == [
            (shard_dir, frames),
            (shard_dir, replays),
        ]
    written = [*shard_dir.glob("*.meta.jsonl"), *corpora.iterdir()]
    assert len(written) == 4
    for path in written:
        # A corpus names its shards' directory, whose own path may hold "py/".
        text = path.read_text().replace(str(tmp_path), "")
        assert "py/" not in text, path.name


def _replay_episode(episode: Episode, *, snapshots: bytes) -> ReplayEpisode:
    return ReplayEpisode(
        receipt=episode.receipt,
        actions=episode.actions,
        hashes=episode.hashes,
        snapshots=snapshots,
        floors=FloorTrace(changes=((0, 0), (2, 1)), died=True),
        summary=episode.summary,
    )


def test_replay_shard_round_trip_through_manifest(tmp_path: Path) -> None:
    episodes = [_episode(300, seed=1), _episode(5, seed=2), _episode(40, seed=3)]
    blocks = [
        zstd_compat.compress(b"a" * 64) + zstd_compat.compress(b"b" * 64),
        b"",
        b"xyz",
    ]
    stored = [
        _replay_episode(e, snapshots=s) for e, s in zip(episodes, blocks, strict=True)
    ]
    line = write_replay_shard(
        tmp_path,
        index=3,
        episodes=stored,
        stride=256,
        provenance={"sha": "x"},
    )
    assert line.shard == "shard-000003"
    assert (line.episodes, line.decisions, line.snapshot_stride) == (3, 345, 256)
    assert sorted(line.sha256) == ["bin", "meta", "snap"]
    assert read_manifest(tmp_path) == [line]
    assert not list(tmp_path.glob("*.frames.zst"))
    summaries = read_summaries(tmp_path, line)
    assert [s.floors for s in summaries] == [e.floors for e in stored]
    assert all(s.replayed for s in summaries)
    picked = [summaries[2], summaries[0]]
    assert read_snapshots(tmp_path, line, summaries=picked) == [blocks[2], blocks[0]]
    for record, episode in zip(
        read_records(tmp_path, line, summaries=picked),
        [episodes[2], episodes[0]],
        strict=True,
    ):
        assert record.receipt == episode.receipt
        assert torch.equal(record.actions, episode.actions)
        assert torch.equal(record.hashes, episode.hashes)


def test_replay_shard_records_are_the_frame_shards_bytes(tmp_path: Path) -> None:
    episodes = [_episode(300, seed=1), _episode(5, seed=2)]
    frames, replays = tmp_path / "frames", tmp_path / "replay"
    frames.mkdir()
    replays.mkdir()
    old = write_shard(frames, index=0, episodes=episodes, provenance={})
    new = write_replay_shard(
        replays,
        index=0,
        episodes=[_replay_episode(e, snapshots=b"") for e in episodes],
        stride=256,
        provenance={},
    )
    assert new.sha256["bin"] == old.sha256["bin"]
    assert [s.bin for s in read_summaries(replays, new)] == [
        s.bin for s in read_summaries(frames, old)
    ]


def test_replay_shard_has_no_frames_to_read(tmp_path: Path) -> None:
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=[_replay_episode(_episode(3, seed=1), snapshots=b"")],
        stride=256,
        provenance={},
    )
    summaries = read_summaries(tmp_path, line)
    with pytest.raises(ValueError, match="stores no frames"):
        read_episodes(tmp_path, line, summaries=summaries)
    with pytest.raises(ValueError, match="stores no frames"):
        read_shard(tmp_path, line)


def test_damaged_snapshots_fail_their_checksum(tmp_path: Path) -> None:
    blocks = [zstd_compat.compress(b"a" * 64), zstd_compat.compress(b"b" * 64)]
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=[
            _replay_episode(_episode(30, seed=s), snapshots=b)
            for s, b in zip((1, 2), blocks, strict=True)
        ],
        stride=256,
        provenance={},
    )
    summaries = read_summaries(tmp_path, line)
    path = tmp_path / f"{line.shard}.snap.zst"
    data = bytearray(path.read_bytes())
    span = summaries[1].snapshots
    assert span is not None
    data[span.offset + span.size // 2] ^= 0xFF
    path.write_bytes(bytes(data))
    assert read_snapshots(tmp_path, line, summaries=[summaries[0]]) == blocks[:1]
    with pytest.raises(ValueError, match="CRC-32"):
        read_snapshots(tmp_path, line, summaries=[summaries[1]])


@pytest.mark.parametrize("stored_stride", [False, True], ids=["missing", "zero"])
def test_frame_shard_lines_read_as_stride_zero(
    tmp_path: Path,
    stored_stride: bool,
) -> None:
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    manifest = tmp_path / "MANIFEST.jsonl"
    text = json_loads(manifest.read_text(), dict[str, object])
    if stored_stride:
        text["snapshot_stride"] = 0
    else:
        text.pop("snapshot_stride", None)
    manifest.write_text(json_dumps(text) + "\n")

    assert read_manifest(tmp_path) == [line]
    assert line.snapshot_stride == 0
    (summary,) = read_summaries(tmp_path, line)
    assert summary.snapshots is None
    assert summary.floors is None


def test_origin_truncation_and_win_end_round_trip_in_a_version_2_record(
    tmp_path: Path,
) -> None:
    plain = _replay_episode(_episode(30, seed=1), snapshots=b"")
    branch = dataclasses.replace(
        _replay_episode(_episode(40, seed=2), snapshots=b""),
        origin=bytes(range(256)) * 3,
        truncated=True,
    )
    cut = dataclasses.replace(
        _replay_episode(_episode(50, seed=3), snapshots=b""),
        truncated=True,
    )
    won = _replay_episode(_episode(20, seed=4), snapshots=b"")
    won = dataclasses.replace(
        won,
        receipt=dataclasses.replace(won.receipt, end_on_boss_defeat=True),
    )
    episodes = (plain, branch, cut, won)
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=episodes,
        stride=256,
        provenance={},
    )
    summaries = read_summaries(tmp_path, line)
    records = read_records(tmp_path, line, summaries=summaries)
    assert [(r.origin, r.truncated) for r in records] == [
        (b"", False),
        (branch.origin, True),
        (b"", True),
        (b"", False),
    ]
    assert [r.receipt.end_on_boss_defeat for r in records] == [0, 0, 0, 1]
    for record, summary, episode in zip(records, summaries, episodes, strict=True):
        assert record.receipt == summary.receipt == episode.receipt
        assert torch.equal(record.actions, episode.actions)
        assert torch.equal(record.hashes, episode.hashes)
    versions = [
        struct.unpack_from("<4sHH", zstd_compat.decompress(record_frame(e)))
        for e in episodes
    ]
    assert versions == [
        (b"CXE1", 1, 0),
        (b"CXE1", 2, 3),
        (b"CXE1", 2, 1),
        (b"CXE1", 2, 4),
    ]


@pytest.mark.parametrize("origin", [b"", b"start"], ids=["reset", "branch"])
def test_frame_shard_keeps_a_truncated_episodes_flag_and_origin(
    tmp_path: Path,
    origin: bytes,
) -> None:
    episode = dataclasses.replace(_episode(30, seed=1), truncated=True, origin=origin)
    line = write_shard(tmp_path, index=0, episodes=[episode], provenance={})
    (read,) = read_shard(tmp_path, line)
    assert read.truncated
    assert read.origin == origin


def test_a_token_frame_is_the_same_bytes_whatever_dtype_holds_its_columns() -> None:
    episode = _episode(3, seed=1)
    wide = dataclasses.replace(
        episode,
        cells=episode.cells.long(),
        aux=episode.aux.long(),
        reward=episode.reward.long(),
        done=episode.done.long(),
    )
    assert token_frame(wide) == token_frame(episode)


def test_a_replay_shards_frame_stored_episode_is_not_replayed(tmp_path: Path) -> None:
    replayed = _replay_episode(_episode(3, seed=1), snapshots=b"")
    sources = [_episode(4, seed=2), _episode(5, seed=3)]
    framed = [
        dataclasses.replace(_replay_episode(e, snapshots=b""), frames=token_frame(e))
        for e in sources
    ]
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=[replayed, *framed],
        stride=256,
        provenance={},
    )
    summaries = read_summaries(tmp_path, line)
    assert [s.replayed for s in summaries] == [True, False, False]
    for read, source in zip(
        read_episodes(tmp_path, line, summaries=summaries[1:]),
        sources,
        strict=True,
    ):
        _assert_same(read, source)
    with pytest.raises(ValueError, match="stores its frames, not snapshots"):
        read_snapshots(tmp_path, line, summaries=summaries)
    frames = tmp_path / "frames"
    frames.mkdir()
    old = write_shard(frames, index=0, episodes=[_episode(3, seed=1)], provenance={})
    assert not read_summaries(frames, old)[0].replayed


def test_an_empty_shard_is_refused_by_both_writers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one episode"):
        write_shard(tmp_path, index=0, episodes=[], provenance={})
    with pytest.raises(ValueError, match="at least one episode"):
        write_replay_shard(tmp_path, index=0, episodes=[], stride=256, provenance={})
    assert not list(tmp_path.iterdir())


def test_an_unpublished_orphan_does_not_block_its_index(tmp_path: Path) -> None:
    (tmp_path / "shard-000000.bin.zst").write_bytes(b"orphan")
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    assert read_manifest(tmp_path) == [line]
    (episode,) = read_shard(tmp_path, line)
    _assert_same(episode, _episode(3, seed=1))


def test_a_torn_manifest_line_is_not_published_and_is_repaired(tmp_path: Path) -> None:
    first = write_shard(
        tmp_path,
        index=0,
        episodes=[_episode(3, seed=1)],
        provenance={},
    )
    manifest = tmp_path / "MANIFEST.jsonl"
    manifest.write_text(manifest.read_text() + '{"shard": "shard-0000')
    assert read_manifest(tmp_path) == [first]
    second = write_shard(
        tmp_path,
        index=1,
        episodes=[_episode(4, seed=2)],
        provenance={},
    )
    assert read_manifest(tmp_path) == [first, second]


def test_every_copy_of_the_hash_stride_is_256() -> None:
    assert (HASH_STRIDE, replay.HASH_STRIDE, step.HASH_STRIDE) == (256, 256, 256)


@pytest.mark.parametrize("stride", [0, 100])
def test_a_replay_shard_needs_a_positive_multiple_of_256(
    tmp_path: Path,
    stride: int,
) -> None:
    episodes = [_replay_episode(_episode(3, seed=1), snapshots=b"")]
    with pytest.raises(ValueError, match="positive multiple of 256"):
        write_replay_shard(
            tmp_path,
            index=0,
            episodes=episodes,
            stride=stride,
            provenance={},
        )
    assert not list(tmp_path.iterdir())


def test_a_replay_episode_stores_snapshots_or_frames_not_both(tmp_path: Path) -> None:
    episode = dataclasses.replace(
        _replay_episode(_episode(3, seed=1), snapshots=b"xyz"),
        frames=token_frame(_episode(3, seed=1)),
    )
    with pytest.raises(ValueError, match="has both snapshots and frames"):
        write_replay_shard(
            tmp_path,
            index=0,
            episodes=[episode],
            stride=256,
            provenance={},
        )


def test_a_big_endian_host_writes_no_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "byteorder", "big")
    with pytest.raises(ValueError, match="little"):
        write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    assert not list(tmp_path.iterdir())


def test_damaged_summaries_fail_their_sha256(tmp_path: Path) -> None:
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    path = tmp_path / f"{line.shard}.meta.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"death": 1', b'"death": 2'))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        read_summaries(tmp_path, line)


def test_a_frame_shard_has_no_snapshots_to_read(tmp_path: Path) -> None:
    line = write_shard(tmp_path, index=0, episodes=[_episode(3, seed=1)], provenance={})
    with pytest.raises(ValueError, match="stores no snapshots"):
        read_snapshots(tmp_path, line, summaries=read_summaries(tmp_path, line))


def test_a_stride_zero_line_over_a_replayed_episode_is_refused(tmp_path: Path) -> None:
    framed = dataclasses.replace(
        _replay_episode(_episode(4, seed=2), snapshots=b""),
        frames=token_frame(_episode(4, seed=2)),
    )
    replayed = _replay_episode(_episode(3, seed=1), snapshots=b"")
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=[framed, replayed],
        stride=256,
        provenance={},
    )
    with pytest.raises(ValueError, match="stores no frames"):
        read_shard(tmp_path, dataclasses.replace(line, snapshot_stride=0))


def test_frames_that_do_not_fit_their_record_are_refused(tmp_path: Path) -> None:
    line = write_shard(
        tmp_path,
        index=0,
        episodes=[_episode(3, seed=1), _episode(5, seed=2)],
        provenance={},
    )
    short, long = read_summaries(tmp_path, line)
    outrunning = dataclasses.replace(short, frames=long.frames)
    with pytest.raises(ValueError, match="frames outrun its decisions"):
        read_episodes(tmp_path, line, summaries=[outrunning])
    falling_short = dataclasses.replace(long, frames=short.frames)
    with pytest.raises(ValueError, match="buffer"):
        read_episodes(tmp_path, line, summaries=[falling_short])


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"magic": b"CXE2"}, "Unsupported episode record b'CXE2' version 1"),
        ({"version": 3}, "version 3 flags 0"),
        ({"version": 2}, "version 2 flags 0"),
        ({"flags": 2}, "version 1 flags 2"),
        ({"count": 4}, "disagrees with its summary"),
        ({"version": 2, "flags": 2}, "disagrees with its flags"),
    ],
)
def test_a_malformed_record_is_refused(
    tmp_path: Path,
    patch: dict[str, object],
    message: str,
) -> None:
    episode = _episode(3, seed=1)
    line = write_shard(tmp_path, index=0, episodes=[episode], provenance={})
    (summary,) = read_summaries(tmp_path, line)
    raw = zstd_compat.decompress(record_frame(episode))
    names = ("magic", "version", "flags", "world", "sampling", "initial", "count")
    values = cast("list[object]", [*_HEADER.unpack_from(raw)])
    for index, name in enumerate(names):
        values[index] = patch.get(name, values[index])
    frame = zstd_compat.compress(_HEADER.pack(*values) + raw[_HEADER.size :])
    (tmp_path / f"{line.shard}.bin.zst").write_bytes(frame)
    crafted = dataclasses.replace(
        summary,
        bin=Span(offset=0, size=len(frame), crc32=zlib.crc32(frame)),
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        read_records(tmp_path, line, summaries=[crafted])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
