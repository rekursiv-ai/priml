"""Check the per-arm archive statistics: lengths, floors, and idle frames."""

from concurrent import futures
from pathlib import Path
from typing import TypedDict, cast

import sys

from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.archive import (
    Episode,
    EpisodeSummary,
    ManifestLine,
    Receipt,
    Span,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.capture.worker import shard_directory
from priml.baselines.craftax.world_model.scripts import data_stats
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.snapshots_test import replay_twin


def test_summaries_count_lengths_timeouts_floors_and_repeated_starts() -> None:
    summaries = [
        _summary(_episode(5, floors=[500], death=True, start=7), 500),
        _summary(
            _episode(5, floors=[1_000, 2_000], death=True, start=7, score=2),
            3_000,
        ),
        _summary(
            _episode(5, floors=[10_000, 0, 60_000], timeout=True, start=8, score=6),
            70_000,
        ),
    ]
    stats = data_stats.summary_stats(summaries)
    assert (stats["episodes"], stats["decisions"]) == (3, 73_500)
    assert (stats["return_mean"], stats["repeated_starts"]) == (3.0, 2)
    assert stats["timeouts"] == {
        "episodes": 1,
        "share_episodes": 1 / 3,
        "share_decisions": 70_000 / 73_500,
    }
    assert stats["deaths"] == {"episodes": 2, "share_episodes": 2 / 3}
    floors = cast(dict[str, object], stats["floors"])
    assert len(floors) == 9
    assert floors["1"] == {
        "episodes": 1,
        "reach": 1 / 3,
        "decisions": 2_000,
        "share": 2_000 / 73_500,
    }


def test_summaries_describe_the_lengths_by_quantile_and_bucket() -> None:
    lengths = (500, 3_000, 70_000)
    stats = data_stats.summary_stats([_summary(_episode(5), n) for n in lengths])
    assert stats["length"] == pytest.approx(
        {
            "mean": 73_500 / 3,
            "p10": 500 + 0.2 * (3_000 - 500),
            "p50": 3_000,
            "p90": 3_000 + 0.8 * (70_000 - 3_000),
            "p99": 3_000 + 0.98 * (70_000 - 3_000),
            "max": 70_000,
            "decision_p50": 70_000,
        },
    )
    assert stats["buckets"] == {
        name: {"episodes": 1, "decisions": n, "share": n / 73_500}
        for name, n in zip(("<1k", "1k-4k", ">=64k"), lengths, strict=True)
    }


@pytest.mark.parametrize(
    ("decisions", "bucket"),
    [
        (999, "<1k"),
        (1_000, "1k-4k"),
        (3_999, "1k-4k"),
        (4_000, "4k-16k"),
        (15_999, "4k-16k"),
        (16_000, "16k-64k"),
        (63_999, "16k-64k"),
        (64_000, ">=64k"),
    ],
)
def test_a_bucket_holds_its_lower_edge(decisions: int, bucket: str) -> None:
    stats = data_stats.summary_stats([_summary(_episode(5), decisions)])
    assert list(cast(dict[str, object], stats["buckets"])) == [bucket]


def test_a_frame_repeats_one_of_the_64_before_it() -> None:
    for between, repeated in ((63, 1), (64, 0)):
        codes = [100, *range(between), 100]
        counts = data_stats.idle_counts(_episode(len(codes), codes=codes))
        assert counts.repeated == repeated, between


def test_a_run_of_128_repeated_frames_is_idle() -> None:
    for equal, idle in ((128, 0), (129, 128)):
        counts = data_stats.idle_counts(_episode(equal))
        assert (counts.repeated, counts.idle) == (equal - 1, idle)


def test_noops_and_sleep_are_counted_by_decision() -> None:
    episode = _episode(4)
    episode.actions[1] = 3
    episode.aux[:, 44] = torch.tensor([0, 1, 1, 0], dtype=torch.int16)
    counts = data_stats.idle_counts(episode)
    assert (counts.noop, counts.sleeping) == (3, 2)


@pytest.mark.parametrize("column", [0, 42, 44, 50])
def test_a_frame_differing_in_a_token_beside_the_light_is_another(column: int) -> None:
    episode = _episode(4)
    episode.aux[:, column] = torch.arange(4, dtype=torch.int16)
    assert data_stats.idle_counts(episode).repeated == 0


def test_shares_of_no_decision_are_zero() -> None:
    assert data_stats.IdleCounts().shares() == {
        "decisions": 0,
        "unchanged": 0.0,
        "repeated": 0.0,
        "idle": 0.0,
        "noop": 0.0,
        "sleeping": 0.0,
    }


def test_frame_stats_pool_a_groups_shards_by_length(tmp_path: Path) -> None:
    episodes = [_episode(300, codes=[1] * 300), _episode(1_000, codes=[0, 1] * 500)]
    entry = _publish(tmp_path, episodes)
    result = data_stats.frame_stats({"train/arm1": [entry, entry]}, workers=1)
    stats = cast(dict[str, object], result["train/arm1"])
    assert stats["decisions"] == 2 * 1_300
    assert stats["unchanged"] == 2 * 299 / 2_600
    assert stats["repeated"] == 2 * (299 + 998) / 2_600
    buckets = cast(dict[str, dict[str, float]], stats["by_bucket"])
    assert {name: entry["idle"] for name, entry in buckets.items()} == {
        "<1k": 299 / 300,
        "1k-4k": 998 / 1_000,
    }


def test_the_seed_draws_the_one_shard_whose_frames_are_decoded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = shard_directory(tmp_path, split=TRAIN, arm=1, worker=0)
    directory.mkdir(parents=True)
    for index in range(4):
        episodes = [_episode(5 + index)]
        write_shard(directory, index=index, episodes=episodes, provenance={})
    drawn: list[object] = []
    for seed in (*range(6), 0):
        output = tmp_path / "stats.json"
        argv = ["data_stats.py", str(tmp_path), "--frame-shards", "1", "--workers", "1"]
        argv += ["--seed", str(seed), "--output", str(output)]
        monkeypatch.setattr(sys, "argv", argv)
        assert data_stats.main() == 0
        report = json_loads(output.read_text(), _Report)
        drawn.append(report["groups"]["train/arm1"]["frames"]["decisions"])
    assert set(drawn) <= {5, 6, 7, 8}
    assert len(set(drawn)) > 1
    assert drawn[0] == drawn[-1]


class _Group(TypedDict):
    """A group of the written report, as far as the tests read it."""

    shards: int
    frames: dict[str, object]


class _Report(TypedDict):
    """The written report."""

    sources: list[str]
    seed: int
    groups: dict[str, _Group]


def test_main_needs_an_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["data_stats.py", "archive"])
    with pytest.raises(SystemExit):
        data_stats.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(data_stats.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


def test_idle_counts_find_unchanged_repeated_and_long_idle_frames() -> None:
    codes = [*range(10), *[100, 101] * 100, *range(20, 30)]
    episode = _episode(len(codes), codes=codes)
    counts = data_stats.idle_counts(episode)
    assert counts.decisions == 220
    assert counts.repeated == 198
    assert counts.idle == 198
    assert counts.unchanged == 0
    assert counts.noop == 220


def test_a_frame_differing_only_in_light_is_unchanged() -> None:
    episode = _episode(4, codes=[5, 5, 5, 6])
    episode.aux[:, 43] = torch.arange(4, dtype=torch.int16)
    counts = data_stats.idle_counts(episode)
    assert counts.unchanged == 2
    assert counts.repeated == 2
    assert counts.idle == 0


def test_main_reports_each_split_and_arm_of_a_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = _publish(tmp_path, [_episode(300, codes=[1] * 300)])
    val = _publish(
        tmp_path,
        [_episode(40, codes=list(range(40)))],
        split=VALIDATION,
        arm=2,
    )
    corpus = tmp_path / "corpora" / "c.json"
    write_corpus(corpus, entries=[train, val])
    output = tmp_path / "new" / "out" / "stats.json"
    argv = ["data_stats.py", str(corpus), "--frame-shards", "1", "--workers", "1"]
    monkeypatch.setattr(sys, "argv", [*argv, "--seed", "3", "--output", str(output)])
    assert data_stats.main() == 0
    report = json_loads(output.read_text(), _Report)
    assert (report["sources"], report["seed"]) == ([str(corpus)], 3)
    groups = report["groups"]
    assert sorted(groups) == ["train/arm1", "val/arm2"]
    assert groups["train/arm1"]["shards"] == 1
    frames = groups["train/arm1"]["frames"]
    assert frames["decisions"] == 300
    assert frames["idle"] == pytest.approx(299 / 300)
    assert groups["val/arm2"]["frames"]["repeated"] == 0
    assert data_stats.main() == 0, "a rerun replaces its report"


def test_frame_stats_pooled_across_workers_match_in_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Threads stand in for worker processes, whose startup alone costs ~1.5 s; the
    # real pool runs in the ``cli_python_subprocess`` test below.
    threads: list[int] = []
    monkeypatch.setattr(futures, "ProcessPoolExecutor", futures.ThreadPoolExecutor)
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    groups = _two_groups(tmp_path)
    serial = data_stats.frame_stats(groups, workers=1)
    assert data_stats.frame_stats(groups, workers=2) == serial
    # A thread pool reuses an idle thread, so it may start one thread or two.
    assert set(threads) == {1}
    train = from_plain(serial["train/arm1"], dict[str, object])
    assert from_plain(train["idle"], float) == pytest.approx(299 / 300)


@pytest.mark.cli_python_subprocess
def test_frame_stats_decoded_in_worker_processes_match_in_process(
    tmp_path: Path,
) -> None:
    groups = _two_groups(tmp_path)
    serial = data_stats.frame_stats(groups, workers=1)
    assert data_stats.frame_stats(groups, workers=2) == serial


def _two_groups(root: Path) -> dict[str, list[tuple[Path, ManifestLine]]]:
    """Publish an idle training shard and a varied validation shard, by group."""
    return {
        "train/arm1": [_publish(root, [_episode(300, codes=[1] * 300)])],
        "val/arm2": [
            _publish(
                root,
                [_episode(40, codes=list(range(40)))],
                split=VALIDATION,
                arm=2,
            ),
        ],
    }


def test_an_archive_root_names_its_shards_alike_however_it_is_spelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A directory seeds its shard's frame draw, so a relative spelling of a
    # root would draw other shards than an absolute one.
    _publish(tmp_path / "archive", [_episode(5)])
    monkeypatch.chdir(tmp_path)
    (spelled,) = data_stats.discover([Path("archive")])["train/arm1"]
    (absolute,) = data_stats.discover([tmp_path / "archive"])["train/arm1"]
    assert spelled == absolute


def test_a_replay_corpus_reports_as_its_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = tmp_path / "frames"
    train = _publish(frames, [_episode(300, codes=[1] * 300)])
    val = _publish(
        frames,
        [_episode(40, codes=list(range(40)))],
        split=VALIDATION,
        arm=2,
    )
    write_corpus(frames / "corpora" / "c.json", entries=[train, val])
    replay_twin(frames, tmp_path / "replay", monkeypatch)
    groups: list[object] = []
    for root in (frames, tmp_path / "replay"):
        output = tmp_path / "out" / f"{root.name}.json"
        argv = ["data_stats.py", str(root / "corpora" / "c.json"), "--workers", "1"]
        argv += ["--frame-shards", "1"]
        monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
        assert data_stats.main() == 0
        groups.append(json_loads(output.read_text(), dict[str, object])["groups"])
    assert "frames" in from_plain(
        from_plain(groups[0], dict[str, object])["train/arm1"],
        dict[str, object],
    )
    assert groups[0] == groups[1]


def _episode(
    decisions: int,
    *,
    codes: list[int] | None = None,
    floors: list[int] | None = None,
    death: bool = False,
    timeout: bool = False,
    start: int = 0,
    arm: int = 1,
    split: int = TRAIN,
    score: int = 1,
) -> Episode:
    """Build an episode whose frame ``t`` is filled with ``codes[t]``."""
    codes = codes if codes is not None else [0] * decisions
    cells = torch.tensor(codes, dtype=torch.uint8)[:, None, None].expand(-1, 99, 8)
    aux = torch.zeros(decisions, 51, dtype=torch.int16)
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    floors = floors if floors is not None else [decisions]
    records = [
        {"reached": int(k < len(floors) and floors[k] > 0), "decisions": d}
        for k, d in enumerate([*floors, *[0] * (9 - len(floors))])
    ]
    return Episode(
        receipt=Receipt(
            world_seed=decisions,
            sampling_seed=0,
            initial_state_hash=start,
            arm=arm,
            split=split,
        ),
        actions=torch.zeros(decisions, dtype=torch.uint8),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=cells.contiguous(),
        aux=aux,
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=done,
        summary={
            "death": int(death),
            "timeout": int(timeout),
            "return": score,
            "floors": records,
        },
    )


def _summary(episode: Episode, decisions: int) -> EpisodeSummary:
    """Return ``episode``'s summary line as if it held ``decisions`` decisions."""
    return EpisodeSummary(
        receipt=episode.receipt,
        decisions=decisions,
        bin=Span(offset=0, size=0, crc32=0),
        frames=Span(offset=0, size=0, crc32=0),
        summary=episode.summary,
    )


def _publish(
    root: Path,
    episodes: list[Episode],
    *,
    split: int = TRAIN,
    arm: int = 1,
) -> tuple[Path, ManifestLine]:
    """Publish ``episodes`` as one shard of worker 0; return its corpus entry."""
    directory = shard_directory(root, split=split, arm=arm, worker=0)
    directory.mkdir(parents=True)
    line = write_shard(directory, index=0, episodes=episodes, provenance={})
    return directory, line


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
