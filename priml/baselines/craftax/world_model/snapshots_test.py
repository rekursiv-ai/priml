"""Check replay shards: snapshots, storing episodes, and the replay-backed frames.

Episodes are recorded and replayed on the port's game (``replay.py``), so
nothing here needs a C build.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import dataclasses
import functools
import itertools

import numpy as np
import pytest
import torch

from priml.baselines.craftax.eager import eager, scripted, tiny_world
from priml.baselines.craftax.game.state import DEFAULT_MAX_TIMESTEPS
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    HASH_STRIDE,
    Episode,
    ManifestLine,
    ReplayEpisode,
    read_corpus,
    read_manifest,
    read_records,
    read_shard,
    read_snapshots,
    read_summaries,
    record_frame,
    write_corpus,
    write_replay_shard,
    write_shard,
)
from priml.baselines.craftax.world_model.data import (
    EpisodeCache,
    EvalSpans,
    ReplayStream,
)
from priml.baselines.craftax.world_model.index import floor_trace, load_index
from priml.baselines.craftax.world_model.snapshots import (
    ReplayCache,
    check_episode,
    decode_snapshots,
    replay_episodes,
    snapshot_episode,
    stored_episode,
    verify_snapshots,
)
from priml.lib import zstd_compat


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from priml.baselines.craftax.game.state import Array1, EnvState
    from priml.baselines.craftax.world_model.batch import Segment


_DEFAULT_STRIDE: Final = HASH_STRIDE
"""The stride episodes hash at, read before any test sets :data:`_STRIDE`."""

_STRIDE: Final = 2
"""The stride these tests hash and snapshot at: every rule of it holds at any
stride, and a replay costs about 0.5 ms a decision as Python."""

_NAMES = ("train/arm0/w0", "train/arm0/w1", "val/arm0/w0")


_LONG: Final = (19, 20)
"""The worlds whose starving players' 4 decisions pass one snapshot."""


# Its stream is the world's seed at a reset. At 1 HP with neither food nor drink and
# its recovery clock at -12, the player loses its last point 4 decisions in; every
# other world's clock runs out at its first tick.
def _world(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill a tiny world, starving for :data:`_LONG`, else a tick before its timeout."""
    if int(rng[0]) in _LONG:
        tiny_world(state, rng)
        state.player_health = np.float32(1.0)
        state.player_food = state.player_drink = 0
        state.player_recover = np.float32(-12.0)
    else:
        tiny_world(state, rng, timestep=DEFAULT_MAX_TIMESTEPS - 1)


@pytest.fixture(scope="module", autouse=True)
def kernels() -> Iterator[None]:
    """Run the game as Python on tiny worlds, hashing every :data:`_STRIDE` decisions."""
    with pytest.MonkeyPatch.context() as patch, eager(world=_world):
        patch.setattr(replay, "HASH_STRIDE", _STRIDE)
        patch.setattr(
            "priml.baselines.craftax.world_model.archive.HASH_STRIDE",
            _STRIDE,
        )
        yield


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return frame shards of recorded episodes: two training, one validation."""
    root = tmp_path_factory.mktemp("archive")
    # The first shard holds both long episodes; every other ends at its first.
    episodes = [
        replay.record(world_seed=seed, sampling_seed=seed, max_decisions=400)
        for seed in (19, 5, 20, 30, 6)
    ]
    entries: list[tuple[Path, ManifestLine]] = []
    for name, chosen, split in zip(
        _NAMES,
        (episodes[:3], episodes[3:4], episodes[4:]),
        (0, 0, 1),
        strict=True,
    ):
        directory = root / name
        directory.mkdir(parents=True)
        shard = [
            dataclasses.replace(
                e,
                receipt=dataclasses.replace(e.receipt, split=split),
                summary={"episode": n},
            )
            for n, e in enumerate(chosen)
        ]
        line = write_shard(directory, index=2, episodes=shard, provenance={"p": "q"})
        entries.append((directory, line))
    write_corpus(root / "corpora" / "tiny.json", entries=entries)
    return root


@pytest.fixture(scope="module")
def converted(archive: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the archive's shards written as replay shards, with its corpus."""
    root = tmp_path_factory.mktemp("converted")
    entries: list[tuple[Path, ManifestLine]] = []
    for directory, line in read_corpus(archive / "corpora" / "tiny.json"):
        output = root / directory.relative_to(archive)
        output.mkdir(parents=True)
        written = write_replay_shard(
            output,
            index=int(line.shard.removeprefix("shard-")),
            episodes=[
                stored_episode(e, stride=_STRIDE) for e in read_shard(directory, line)
            ],
            stride=_STRIDE,
            provenance=line.provenance,
        )
        entries.append((output, written))
    write_corpus(root / "corpora" / "tiny.json", entries=entries)
    return root


def replay_twin(root: Path, output: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Write an archive root's frame shards as replay shards under ``output``.

    For readers' tests over synthetic frames, which no game replays: every
    shard a worker manifest or a corpus of ``root`` names is written at the
    same path under ``output``, each episode by its record and floor trace
    alone, so every frame a reader gets must come from replay; the corpora are
    written naming the replay shards. ``replay.replay`` is replaced, in this
    process only, by a stand-in returning the frames captured beside the same
    record, as the game's replay regenerates them.

    Args:
      root: Archive root of frame shards, with any corpora under ``corpora``.
      output: Root of the replay shards.
      monkeypatch: The test's, which restores ``replay.replay`` afterwards.

    """
    manifests = sorted(root.glob("*/*/*/MANIFEST.jsonl"))
    entries = [(m.parent, line) for m in manifests for line in read_manifest(m.parent)]
    corpora = {path: read_corpus(path) for path in root.glob("corpora/*.json")}
    entries += [e for listed in corpora.values() for e in listed if e not in entries]
    twins: dict[tuple[Path, str], ManifestLine] = {}
    recorded: dict[bytes, Episode] = {}
    for directory, line in entries:
        episodes = read_shard(directory, line)
        for episode in episodes:
            # Replay is a function of the record: two episodes with one record
            # and different frames cannot both be served.
            same = recorded.setdefault(record_frame(episode), episode)
            assert all(
                torch.equal(
                    cast("torch.Tensor", getattr(same, name)),
                    cast("torch.Tensor", getattr(episode, name)),
                )
                for name in ("cells", "aux", "reward", "done")
            ), f"Episodes of receipt {episode.receipt} share a record, not frames."
        longest = max(len(e.actions) for e in episodes)
        target = output / directory.relative_to(root)
        target.mkdir(parents=True, exist_ok=True)
        twins[directory, line.shard] = write_replay_shard(
            target,
            index=int(line.shard.removeprefix("shard-")),
            episodes=[
                ReplayEpisode(
                    receipt=e.receipt,
                    actions=e.actions,
                    hashes=e.hashes,
                    snapshots=b"",
                    floors=floor_trace(aux=e.aux, reward=e.reward, done=e.done),
                    summary=e.summary,
                )
                for e in episodes
            ],
            stride=-(-longest // replay.HASH_STRIDE) * replay.HASH_STRIDE,
            provenance=line.provenance,
        )
    for path, listed in corpora.items():
        write_corpus(
            output / "corpora" / path.name,
            entries=[
                (output / d.relative_to(root), twins[d, line.shard])
                for d, line in listed
            ],
        )
    monkeypatch.setattr(replay, "replay", functools.partial(_recorded, recorded))


def test_replay_shards_snapshot_on_the_256_decision_hash_grid() -> None:
    assert _DEFAULT_STRIDE == 256


def test_recorded_episodes_span_zero_and_one_snapshots(archive: Path) -> None:
    lengths = [
        s.decisions
        for name in _NAMES
        for s in read_summaries(archive / name, read_manifest(archive / name)[0])
    ]
    assert _STRIDE < max(lengths) <= 2 * _STRIDE
    assert min(lengths) < _STRIDE


def test_stored_snapshots_decode_to_the_replayed_states(archive: Path) -> None:
    for episode in _episodes(archive, "train/arm0/w0"):
        stored = snapshot_episode(episode, stride=_STRIDE)
        base, *expected = replay.snapshots(episode, stride=_STRIDE)
        assert decode_snapshots(stored, base=base, stride=_STRIDE) == expected
        assert len(expected) == (len(episode.actions) - 1) // _STRIDE
        verify_snapshots(episode, stored, stride=_STRIDE)


def test_check_and_verify_reject_damage(archive: Path) -> None:
    episodes = _episodes(archive, "train/arm0/w0")
    long = max(episodes, key=lambda e: len(e.actions))
    stored = snapshot_episode(long, stride=_STRIDE)
    assert check_episode(long, stored, stride=_STRIDE) == len(long.actions)
    cells = long.cells.clone()
    cells[-1, 0, 0] ^= 1
    with pytest.raises(ValueError, match="frames differ"):
        check_episode(dataclasses.replace(long, cells=cells), stored, stride=_STRIDE)
    with pytest.raises(ValueError, match="cover"):
        check_episode(long, b"", stride=_STRIDE)
    start = replay.initial(long).state
    stale = zstd_compat.compress(replay.xor_bytes(start, right=start))
    with pytest.raises(ValueError, match="snapshot does not match hash 1"):
        check_episode(long, stale, stride=_STRIDE)
    sparser = snapshot_episode(long, stride=2 * _STRIDE)
    with pytest.raises(ValueError, match="differ"):
        verify_snapshots(long, sparser, stride=_STRIDE)
    actions = long.actions.clone()
    actions[:_STRIDE] = (actions[:_STRIDE] + 1) % 43
    with pytest.raises(ValueError, match="hash"):
        verify_snapshots(
            dataclasses.replace(long, actions=actions),
            stored,
            stride=_STRIDE,
        )


def test_several_snapshots_decode_in_decision_order() -> None:
    generator = torch.Generator().manual_seed(0)
    base, *states = (
        torch.randint(0, 256, (1_000,), dtype=torch.uint8, generator=generator)
        for _ in range(4)
    )
    stored = b"".join(
        zstd_compat.compress(state.bitwise_xor(base).numpy().tobytes())
        for state in states
    )
    decoded = decode_snapshots(
        stored,
        base=replay.Snapshot(decision=0, state=base.numpy().tobytes()),
        stride=512,
    )
    assert [s.decision for s in decoded] == [512, 1_024, 1_536]
    assert [s.state for s in decoded] == [s.numpy().tobytes() for s in states]
    assert decode_snapshots(b"", base=decoded[0], stride=512) == []


def test_bytes_that_are_not_whole_snapshots_are_refused() -> None:
    base = replay.Snapshot(decision=0, state=bytes(4))
    with pytest.raises(ValueError, match="not whole snapshots"):
        decode_snapshots(zstd_compat.compress(bytes(6)), base=base, stride=256)


def test_a_frame_shard_named_a_replay_shard_is_refused(archive: Path) -> None:
    directory, line = _entries(archive, split=0)[0]
    cache = ReplayCache(
        [(directory, dataclasses.replace(line, snapshot_stride=_STRIDE))],
        capacity=100,
    )
    with pytest.raises(ValueError, match="hold floors"):
        cache.segment(0, 0, start=0, stop=1)


def test_replay_cache_holds_its_latest_episodes(converted: Path) -> None:
    cache = ReplayCache(_entries(converted, split=0), capacity=100, cached_episodes=2)
    for episode in (0, 1, 0, 2):
        cache.starts_at_reset(0, episode)
    assert list(cache._episodes) == [(0, 0), (0, 2)]


def test_replay_cache_counts_a_block_replayed_again_once(converted: Path) -> None:
    entries = _entries(converted, split=0)
    cache = ReplayCache(entries, capacity=4, block_decisions=1)
    long = max(range(3), key=lambda e: cache.decisions(0, e))
    assert cache.decisions(0, long) > 3
    other = (0, (long + 1) % 3, 0)
    cache.segment(*other[:2], start=0, stop=0)
    cache.segment(0, long, start=1, stop=1)
    cache.segment(0, long, start=0, stop=2)
    assert cache.resident == [other, (0, long, 0), (0, long, 1), (0, long, 2)]
    cache.segment(0, long, start=3, stop=3)
    assert cache.resident == [(0, long, block) for block in range(4)]


def test_a_replay_shard_keeps_its_episodes_records_summaries_and_index(
    archive: Path,
    converted: Path,
) -> None:
    for name in _NAMES:
        (old,) = read_manifest(archive / name)
        (new,) = read_manifest(converted / name)
        assert (new.shard, new.episodes, new.decisions) == (
            old.shard,
            old.episodes,
            old.decisions,
        )
        assert new.snapshot_stride == _STRIDE
        assert new.sha256["bin"] == old.sha256["bin"]
        old_summaries = read_summaries(archive / name, old)
        new_summaries = read_summaries(converted / name, new)
        assert [s.summary for s in new_summaries] == [s.summary for s in old_summaries]
        assert [s.bin for s in new_summaries] == [s.bin for s in old_summaries]
        indexes = [
            load_index(root / name, line, index_dir=root / "index", workers=1)
            for root, line in ((archive, old), (converted, new))
        ]
        for field in dataclasses.fields(indexes[0]):
            assert torch.equal(
                cast("torch.Tensor", getattr(indexes[0], field.name)),
                cast("torch.Tensor", getattr(indexes[1], field.name)),
            )


def test_replay_episodes_read_either_format_with_its_frames(
    archive: Path,
    converted: Path,
) -> None:
    for name in _NAMES:
        episodes: list[list[Episode]] = []
        for root in (archive, converted):
            (line,) = read_manifest(root / name)
            summaries = read_summaries(root / name, line)
            episodes.append(
                replay_episodes(root / name, line, summaries=summaries[::-1]),
            )
        for frames, replayed in zip(episodes[0], episodes[1], strict=True):
            assert replayed.receipt == frames.receipt
            assert replayed.summary == frames.summary
            for field in ("actions", "hashes", "cells", "aux", "reward", "done"):
                assert torch.equal(
                    cast("torch.Tensor", getattr(replayed, field)),
                    cast("torch.Tensor", getattr(frames, field)),
                )


def test_episodes_that_do_not_replay_are_stored_with_their_frames(
    archive: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    episodes = _episodes(archive, "train/arm0/w0")
    long = max(range(len(episodes)), key=lambda e: len(episodes[e].actions))
    aux = episodes[long].aux.clone()
    aux[-1, 0] += 1
    other = (long + 1) % len(episodes)
    actions = episodes[other].actions.clone()
    actions[:5] = (actions[:5] + 1) % 43
    damaged = list(episodes)
    damaged[long] = dataclasses.replace(episodes[long], aux=aux)
    damaged[other] = dataclasses.replace(episodes[other], actions=actions)
    stored = [stored_episode(e, stride=_STRIDE) for e in damaged]
    assert "aux frames differ" in caplog.text
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=stored,
        stride=_STRIDE,
        provenance={},
    )
    assert sorted(line.sha256) == ["bin", "frames", "meta", "snap"]
    summaries = read_summaries(tmp_path, line)
    framed = [not s.replayed for s in summaries]
    assert framed == [e in {other, long} for e in range(len(episodes))]
    cache = ReplayCache([(tmp_path, line)], capacity=10_000)
    read = replay_episodes(tmp_path, line, summaries=summaries)
    for e, expected in enumerate(damaged):
        decisions = len(expected.actions)
        segment, _ = cache.segment(0, e, start=1, stop=decisions)
        assert torch.equal(segment.aux, expected.aux[1:])
        assert torch.equal(read[e].aux, expected.aux)
        assert torch.equal(read[e].actions, expected.actions)


@pytest.mark.parametrize("block_decisions", [_STRIDE // 2, 2 * _STRIDE])
def test_replay_cache_segments_equal_the_frames(
    archive: Path,
    converted: Path,
    block_decisions: int,
) -> None:
    frames = EpisodeCache(_entries(archive, split=0), capacity=100_000)
    replayed = ReplayCache(
        _entries(converted, split=0),
        capacity=100_000,
        block_decisions=block_decisions,
    )
    for shard in range(2):
        assert replayed.episodes(shard) == frames.episodes(shard)
        for e in range(frames.episodes(shard)):
            decisions = frames.decisions(shard, e)
            assert replayed.decisions(shard, e) == decisions
            half, stride = _STRIDE // 2, _STRIDE
            cuts = {0, 1, half - 1, half, stride - 1, stride, stride + 1, decisions - 1}
            for start in sorted(c for c in cuts if 0 <= c < decisions):
                for stop in {start, min(start + stride - 1, decisions), decisions}:
                    _assert_same_segment(
                        replayed.segment(shard, e, start=start, stop=stop),
                        frames.segment(shard, e, start=start, stop=stop),
                    )


def test_replay_cache_holds_recent_blocks_within_capacity(converted: Path) -> None:
    entries = _entries(converted, split=0)
    cache = ReplayCache(entries, capacity=2, block_decisions=1)
    long = max(range(3), key=lambda e: cache.decisions(0, e))
    assert cache.decisions(0, long) > 2
    cache.segment(0, long, start=1, stop=2)
    assert cache.resident == [(0, long, 1), (0, long, 2)]
    cache.segment(0, long, start=1, stop=1)
    assert cache.resident == [(0, long, 2), (0, long, 1)]
    cache.segment(0, long, start=0, stop=0)
    assert cache.resident == [(0, long, 1), (0, long, 0)]
    cache.segment(0, long, start=2, stop=2)
    cache.segment(0, long, start=3, stop=3)
    assert cache.resident == [(0, long, 2), (0, long, 3)]


def test_replay_cache_keeps_a_request_larger_than_its_capacity(converted: Path) -> None:
    cache = ReplayCache(_entries(converted, split=0), capacity=1, block_decisions=1)
    long = max(range(3), key=lambda e: cache.decisions(0, e))
    cache.segment(0, long, start=0, stop=0)
    cache.segment(0, long, start=1, stop=2)
    assert cache.resident == [(0, long, 1), (0, long, 2)]


def test_replay_cache_serves_replay_shards_only(archive: Path) -> None:
    with pytest.raises(ValueError, match="replay shards"):
        ReplayCache(_entries(archive, split=0), capacity=100)


def test_replay_cache_refuses_empty_blocks(converted: Path) -> None:
    with pytest.raises(ValueError, match="block_decisions=0"):
        ReplayCache(_entries(converted, split=0), capacity=100, block_decisions=0)


def test_replay_cache_checks_the_snapshot_it_restores(
    converted: Path,
    tmp_path: Path,
) -> None:
    directory, line = _entries(converted, split=0)[0]
    summaries = read_summaries(directory, line)
    records = read_records(directory, line, summaries=summaries)
    stored = read_snapshots(directory, line, summaries=summaries)
    long = max(range(len(records)), key=lambda e: len(records[e].actions))
    other = max(
        (e for e in range(len(records)) if e != long),
        key=lambda e: len(records[e].actions),
    )
    assert stored[other], "Another episode with a snapshot swaps in."
    swapped = [s if e != long else stored[other] for e, s in enumerate(stored)]
    output = tmp_path / "w0"
    output.mkdir()
    _write_like(directory, line, output, snapshots=swapped)
    cache = ReplayCache(
        [(output, read_manifest(output)[0])],
        capacity=10_000,
        block_decisions=_STRIDE // 2,
    )
    cache.segment(0, long, start=0, stop=2)
    with pytest.raises(ValueError, match="hash"):
        cache.segment(0, long, start=_STRIDE + 1, stop=_STRIDE + 2)


def test_replay_stream_serves_the_frame_streams_batches(
    archive: Path,
    converted: Path,
) -> None:
    streams: list[ReplayStream] = []
    for root in (archive, converted):
        config = ReplayStream.Config(
            working_dir=root,
            corpus="corpora/tiny.json",
            t_g=700,
            device="cpu",
        )
        config.validation = EvalSpans.Config(spans=2, span_decisions=64)
        streams.append(config.make())
    frame_stream, replay_stream = streams
    assert isinstance(frame_stream.train_cache, EpisodeCache)
    assert isinstance(replay_stream.train_cache, ReplayCache)
    assert isinstance(replay_stream.eval_cache, ReplayCache)
    pairs = [
        *zip(
            itertools.islice(frame_stream.train_dataloader(), 2),
            itertools.islice(replay_stream.train_dataloader(), 2),
            strict=True,
        ),
        *zip(
            frame_stream.eval_dataloader(),
            replay_stream.eval_dataloader(),
            strict=True,
        ),
    ]
    assert len(pairs) > 2
    for left, right in pairs:
        assert left.keys() == right.keys()
        for key in left:
            _assert_same_value(left[key], right[key])


def test_a_corpus_mixing_formats_is_refused(
    archive: Path,
    converted: Path,
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpora" / "mixed.json"
    write_corpus(
        corpus,
        entries=[
            *_entries(archive, split=0)[:1],
            *_entries(converted, split=0)[1:],
            *_entries(converted, split=1),
        ],
    )
    config = ReplayStream.Config(
        working_dir=tmp_path,
        corpus="corpora/mixed.json",
        device="cpu",
    )
    with pytest.raises(ValueError, match="mixes"):
        config.make()


def test_a_stored_episode_keeps_its_checked_snapshots(
    archive: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    episodes = _episodes(archive, "train/arm0/w1")
    for episode in episodes:
        stored = stored_episode(episode, stride=_STRIDE)
        assert not stored.frames
        assert stored.snapshots == snapshot_episode(episode, stride=_STRIDE)
    reward = episodes[0].reward.clone()
    reward[0] += 1
    damaged = stored_episode(
        dataclasses.replace(episodes[0], reward=reward),
        stride=_STRIDE,
    )
    assert "reward frames differ" in caplog.text
    assert damaged.frames
    assert not damaged.snapshots


@pytest.mark.parametrize("stride", [0, _STRIDE + 1])
def test_a_stride_off_the_hash_grid_is_refused_not_stored_as_frames(
    archive: Path,
    stride: int,
) -> None:
    (episode, *_) = _episodes(archive, "train/arm0/w1")
    with pytest.raises(ValueError, match="is not a multiple of"):
        stored_episode(episode, stride=stride)


def test_an_episode_stores_each_snapshot_it_passes() -> None:
    with eager(world=tiny_world):
        episode = _two_snapshot_episode()
        stored = stored_episode(episode, stride=_STRIDE)
        base, *passed = replay.snapshots(episode, stride=_STRIDE)
        assert len(passed) == 2
        assert decode_snapshots(stored.snapshots, base=base, stride=_STRIDE) == passed


@pytest.mark.parametrize("start", [_STRIDE, 2 * _STRIDE])
def test_a_block_replays_from_the_snapshot_before_it(
    tmp_path: Path,
    start: int,
) -> None:
    with eager(world=tiny_world):
        episode = _two_snapshot_episode()
        line = write_replay_shard(
            tmp_path,
            index=0,
            episodes=[stored_episode(episode, stride=_STRIDE)],
            stride=_STRIDE,
            provenance={},
        )
        cache = ReplayCache([(tmp_path, line)], capacity=100, block_decisions=1)
        segment, _ = cache.segment(0, 0, start=start, stop=start)
    assert torch.equal(segment.cells, episode.cells[start : start + 1])


def _two_snapshot_episode() -> Episode:
    """Play past two snapshots of the tiny world, cut there."""
    played = scripted([0] * 3 * _STRIDE, world_seed=4, truncated=True)
    empty = torch.empty(0)
    return replay.replay(
        Episode(
            receipt=played.receipt,
            actions=played.actions,
            hashes=played.hashes,
            cells=empty,
            aux=empty,
            reward=empty,
            done=empty,
            summary={},
            truncated=True,
        ),
    )


def test_branches_and_truncated_episodes_store_replay_and_serve(
    archive: Path,
    tmp_path: Path,
) -> None:
    parent = max(
        [*_episodes(archive, "train/arm0/w0"), *_episodes(archive, "train/arm0/w1")],
        key=lambda e: len(e.actions),
    )
    assert len(parent.actions) > _STRIDE
    rest = slice(_STRIDE, None)
    branch = dataclasses.replace(
        parent,
        receipt=dataclasses.replace(
            parent.receipt,
            initial_state_hash=int(parent.hashes[1]) % (1 << 64),
        ),
        actions=parent.actions[rest],
        hashes=parent.hashes[1:],
        cells=parent.cells[rest],
        aux=parent.aux[rest],
        reward=parent.reward[rest],
        done=parent.done[rest],
        summary={"episode": 0},
        origin=replay.origin(parent, decision=_STRIDE),
    )
    head = slice(0, _STRIDE)
    truncated = dataclasses.replace(
        parent,
        actions=parent.actions[head],
        hashes=parent.hashes[:2],
        cells=parent.cells[head],
        aux=parent.aux[head],
        reward=parent.reward[head],
        done=parent.done[head],
        summary={"episode": 1},
        truncated=True,
    )
    stored = [stored_episode(e, stride=_STRIDE) for e in (branch, truncated)]
    assert not any(s.frames for s in stored)
    line = write_replay_shard(
        tmp_path,
        index=0,
        episodes=stored,
        stride=_STRIDE,
        provenance={},
    )
    summaries = read_summaries(tmp_path, line)
    read = replay_episodes(tmp_path, line, summaries=summaries)
    cache = ReplayCache([(tmp_path, line)], capacity=100_000, block_decisions=1)
    for e, episode in enumerate((branch, truncated)):
        assert (read[e].receipt, read[e].origin, read[e].truncated) == (
            episode.receipt,
            episode.origin,
            episode.truncated,
        )
        for name in ("actions", "hashes", "cells", "aux", "reward", "done"):
            assert torch.equal(
                cast("torch.Tensor", getattr(read[e], name)),
                cast("torch.Tensor", getattr(episode, name)),
            ), name
        segment, _ = cache.segment(0, e, start=0, stop=len(episode.actions))
        assert segment.starts_episode == episode.truncated
        for name in ("cells", "aux", "reward", "done"):
            assert torch.equal(
                cast("torch.Tensor", getattr(segment, name)),
                cast("torch.Tensor", getattr(episode, name)),
            ), name


def _recorded(recorded: Mapping[bytes, Episode], episode: Episode) -> Episode:
    """Stand in for ``replay.replay``: the frames captured with the same record."""
    captured = recorded[record_frame(episode)]
    return dataclasses.replace(
        episode,
        cells=captured.cells,
        aux=captured.aux,
        reward=captured.reward,
        done=captured.done,
    )


def _episodes(root: Path, name: str) -> list[Episode]:
    directory = root / name
    (line,) = read_manifest(directory)
    cache = EpisodeCache([(directory, line)], capacity=100_000)
    return [cache.get(0, e).episode for e in range(line.episodes)]


def _entries(root: Path, *, split: int) -> list[tuple[Path, ManifestLine]]:
    names = _NAMES[:2] if split == 0 else _NAMES[2:]
    return [(root / n, read_manifest(root / n)[0]) for n in names]


def _write_like(
    directory: Path,
    line: ManifestLine,
    output: Path,
    *,
    snapshots: list[bytes],
) -> None:
    """Write a replay shard with ``line``'s episodes and the given snapshots."""
    summaries = read_summaries(directory, line)
    records = read_records(directory, line, summaries=summaries)
    stored: list[ReplayEpisode] = []
    for record, summary, snapshot in zip(records, summaries, snapshots, strict=True):
        assert summary.floors is not None
        stored.append(
            ReplayEpisode(
                receipt=record.receipt,
                actions=record.actions,
                hashes=record.hashes,
                snapshots=snapshot,
                floors=summary.floors,
                summary=summary.summary,
            ),
        )
    write_replay_shard(
        output,
        index=0,
        episodes=stored,
        stride=line.snapshot_stride,
        provenance={},
    )


def _assert_same_segment(
    left: tuple[Segment, torch.Tensor],
    right: tuple[Segment, torch.Tensor],
) -> None:
    (segment, strata), (expected, expected_strata) = left, right
    assert segment.starts_episode == expected.starts_episode
    for name in ("cells", "aux", "actions", "reward", "done"):
        a = cast("torch.Tensor", getattr(segment, name))
        b = cast("torch.Tensor", getattr(expected, name))
        assert a.dtype == b.dtype, name
        assert torch.equal(a, b), name
    assert strata.dtype == expected_strata.dtype
    assert torch.equal(strata, expected_strata)


def _assert_same_value(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert left.dtype == right.dtype
        assert torch.equal(left, right)
        return
    assert dataclasses.is_dataclass(left)
    for field in dataclasses.fields(left):
        _assert_same_value(
            cast("object", getattr(left, field.name)),
            cast("object", getattr(right, field.name)),
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
