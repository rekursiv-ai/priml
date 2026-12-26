"""Check that validation tiles score each decision once and the report splits NLL."""

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import dataclasses
import sys
import time

from treekle import PlainTree, from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    read_summaries,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.batch import PackedBatch, pack
from priml.baselines.craftax.world_model.data import EpisodeCache, window
from priml.baselines.craftax.world_model.metric import MODALITIES
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import data_eval, data_stats
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.snapshots_test import replay_twin


if TYPE_CHECKING:
    from priml.baselines.craftax.world_model.model import WorldModel


SMOKE: str = "priml.baselines.craftax.world_model.experiments.exp_smoke"


@pytest.mark.parametrize(
    ("lengths", "t_g", "s_max"),
    [
        ([3, 10, 1, 7, 5], 8, 3),
        ([3, 10, 1, 7, 5], 9, 2),
        ([3, 10, 1, 7, 5], 32, 64),
        ([1, 2, 1, 1, 2, 1, 1], 32, 2),
    ],
)
def test_tiles_score_every_action_and_first_frame_exactly_once(
    tmp_path: Path,
    lengths: list[int],
    t_g: int,
    s_max: int,
) -> None:
    first = [sum(lengths[:i]) for i in range(len(lengths))]
    episodes = [_episode(n, offset=o) for n, o in zip(lengths, first, strict=True)]
    entry = _publish(tmp_path, episodes, split=1)
    cache = EpisodeCache([entry], capacity=100)
    scored: list[int] = []
    starts = 0
    for episode, start in data_eval.tiles(lengths, t_g=t_g, s_max=s_max):
        parts = window(
            cache,
            shard=0,
            episode=episode,
            start=start,
            t_g=t_g,
            s_max=s_max,
        )
        batch, _ = pack([parts], t_g=t_g, s_max=s_max)
        act = ~batch.job_is_start
        scored += [int(a) for a in batch.action.flatten()[batch.job_at[act].long()]]
        starts += int(batch.job_is_start.sum())
    # Each action byte is its decision's global index, so each appears once.
    assert sorted(scored) == list(range(sum(lengths)))
    # A window ending on a lone start position scores that first frame again.
    assert len(lengths) <= starts <= 2 * len(lengths)


def test_evaluate_reports_natural_metrics_strata_and_classes(
    tmp_path: Path,
    scored: None,
) -> None:
    del scored
    result = _evaluate(_smoke_archive(tmp_path) / "corpora" / "smoke.json")
    metric = from_plain(result["metric"], dict[str, object])
    assert from_plain(metric["bpb"], float) > 0
    assert "zstd19_bpb" not in metric
    assert from_plain(result["decisions"], int) == 42
    strata = from_plain(result["strata"], dict[str, object])
    assert (
        from_plain(
            from_plain(strata["floor0/entry"], dict[str, object])["decisions"],
            int,
        )
        > 0
    )
    classes = from_plain(result["classes"], dict[str, object])
    repeated = from_plain(classes["arm1/ended/repeated"], dict[str, object])
    assert from_plain(repeated["decisions"], int) == 29
    fresh = from_plain(classes["arm1/ended/fresh"], dict[str, object])
    assert from_plain(fresh["decisions"], int) == 1
    timeout = from_plain(classes["arm1/timeout/fresh"], dict[str, object])
    assert from_plain(timeout["decisions"], int) == 12
    shares = [
        from_plain(from_plain(c, dict[str, object])["share_nats"], float)
        for c in classes.values()
    ]
    assert sum(shares) == pytest.approx(1)


def test_each_decision_of_a_window_is_classed_by_its_own_episode(
    tmp_path: Path,
    scored: None,
) -> None:
    del scored
    episodes = [
        _episode(4, repeat=True),
        _episode(5, repeat=True, timeout=True),
        dataclasses.replace(_episode(6), summary={}),
    ]
    entry = _publish(tmp_path, episodes, split=1)
    result = data_eval.score(
        _MODEL,
        [(entry, read_summaries(*entry))],
        [(0, 0, 0)],
        t_g=64,
        s_max=4,
        cached_decisions=100,
    )
    classes = cast(dict[str, dict[str, float]], result["classes"])
    assert {name: row["decisions"] for name, row in classes.items()} == {
        "arm1/ended/fresh": 1 + 6,
        "arm1/ended/repeated": 3,
        "arm1/timeout/fresh": 1,
        "arm1/timeout/repeated": 4,
    }
    for row in classes.values():
        assert row["share_decisions"] == pytest.approx(row["decisions"] / 15)
        modalities = sum(row[m] for m in MODALITIES)
        assert modalities == pytest.approx(row["nats_per_decision"])


def test_the_seed_alone_draws_the_tiles(tmp_path: Path, scored: None) -> None:
    del scored
    corpus = _smoke_archive(tmp_path) / "corpora" / "smoke.json"
    reports: list[dict[str, object]] = []
    for ambient in (1, 2, 3, 4):
        torch.manual_seed(ambient)
        reports.append(_evaluate(corpus, count=1))
    assert all(report == reports[0] for report in reports)


def test_a_replay_corpus_scores_as_its_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scored: None,
) -> None:
    del scored
    archive = _smoke_archive(tmp_path)
    replay_twin(archive, tmp_path / "replay", monkeypatch)
    results = [
        _evaluate(root / "corpora" / "smoke.json")
        for root in (archive, tmp_path / "replay")
    ]
    assert from_plain(results[0]["decisions"], int) == 42
    assert results[0] == results[1]


def test_main_needs_an_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["data_eval.py", "step.pt"])
    with pytest.raises(SystemExit):
        data_eval.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(data_eval.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


@pytest.mark.parametrize(
    ("flags", "corpus", "t_g", "where"),
    [
        ((), "corpora/smoke.json", 32, "new/out/eval.json"),
        (("--corpus=c.json", "--t-g=8"), "c.json", 8, "eval.json"),
    ],
)
def test_main_scores_the_runs_corpus_and_writes_the_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    flags: tuple[str, ...],
    corpus: str,
    t_g: int,
    where: str,
) -> None:
    model = torch.nn.Linear(1, 1)
    dataset = SimpleNamespace(
        corpus="corpora/smoke.json",
        t_g=32,
        s_max=4,
        cached_decisions=77,
    )
    config = SimpleNamespace(dataset=dataset, step=SimpleNamespace(dtype_autocast=None))
    loaded: list[tuple[str, Path, list[str]]] = []
    evaluated: list[tuple[Path, int, int, int, int]] = []

    def load_trained(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: list[str],
        device: torch.device,
    ) -> tuple[torch.nn.Module, object]:
        assert device == torch.device("cpu")
        loaded.append((experiment, checkpoint, overrides))
        return model, config

    def evaluate(
        given: torch.nn.Module,
        scored: Path,
        *,
        t_g: int,
        s_max: int,
        count: int,
        seed: int,
        cached_decisions: int,
    ) -> tuple[dict[str, PlainTree], int]:
        assert (given, cached_decisions) == (model, 77)
        evaluated.append((scored, t_g, s_max, count, seed))
        return {"tiles": count}, 9

    monkeypatch.setattr(data_eval, "load_trained", load_trained)
    monkeypatch.setattr(data_eval, "evaluate", evaluate)
    output = tmp_path / where
    argv = ["data_eval.py", str(tmp_path / "step.pt"), "--experiment", SMOKE]
    argv += ["--override", "base_dir=/b", "--device", "cpu", *flags]
    argv += ["--tiles", "5", "--seed", "3", "--output", str(output)]
    monkeypatch.setattr(sys, "argv", argv)
    clock = time.monotonic()
    assert data_eval.main() == 0
    elapsed = time.monotonic() - clock
    assert loaded == [(SMOKE, tmp_path / "step.pt", ["base_dir=/b"])]
    assert evaluated == [(Path(corpus), t_g, 4, 5, 3)]
    result = json_loads(output.read_text(), dict[str, object])
    run = from_plain(result.pop("run"), dict[str, object])
    assert result == {"tiles": 5}
    seconds = run.pop("seconds")
    assert isinstance(seconds, float)
    assert 0 <= seconds < elapsed
    assert run == {
        "checkpoint": str(tmp_path / "step.pt"),
        "experiment": SMOKE,
        "overrides": ["base_dir=/b"],
        "corpus": corpus,
        "t_g": t_g,
        "seed": 3,
        "tiles_available": 9,
    }


def test_score_refuses_more_arm_classes_than_strata(tmp_path: Path) -> None:
    episode = _episode(3)
    seventh = dataclasses.replace(
        episode,
        receipt=dataclasses.replace(episode.receipt, arm=6),
    )
    entry = _publish(tmp_path, [seventh], split=1)
    shards = [(entry, read_summaries(*entry))]
    with pytest.raises(ValueError, match="7 arms have more class labels than 27"):
        data_eval.score(
            torch.nn.Linear(1, 1),
            shards,
            [(0, 0, 0)],
            t_g=8,
            s_max=2,
            cached_decisions=100,
        )


def test_score_refuses_a_validation_episode_that_starts_from_a_branch(
    tmp_path: Path,
    scored: None,
) -> None:
    del scored
    branch = dataclasses.replace(_episode(3), origin=b"\x01")
    entry = _publish(tmp_path, [branch], split=1)
    shards = [(entry, read_summaries(*entry))]
    with pytest.raises(ValueError, match=r"\(0, 0\) starts from a branch"):
        data_eval.score(
            torch.nn.Linear(1, 1),
            shards,
            [(0, 0, 0)],
            t_g=8,
            s_max=2,
            cached_decisions=100,
        )


def test_frame_ids_ignore_light_and_repeats_look_back_a_window() -> None:
    episode = _episode(5, repeat=True)
    episode.aux[3, 43] = 7  # The light level.
    episode.cells[4, 0, 0] = 1
    ids = data_stats.frame_ids(episode).tolist()
    assert ids[:4] == [ids[0]] * 4
    assert ids[4] != ids[0]
    frames = torch.tensor(ids)
    assert data_stats.repeats(frames).tolist() == [False, True, True, True, False]
    assert data_stats.repeats(frames, window=2).tolist() == [
        False,
        True,
        True,
        True,
        False,
    ]
    spaced = torch.tensor([5, 6, 7, 5])
    assert data_stats.repeats(spaced, window=2).tolist() == [False] * 4
    assert data_stats.repeats(spaced, window=3).tolist() == [False, False, False, True]


@pytest.fixture
def scored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score each tile with :func:`_nll` in place of a model's."""
    monkeypatch.setattr(data_eval, "craftax_target_nll", _nll)


def _nll(model: torch.nn.Module, media: object) -> torch.Tensor:
    """Stand in for ``craftax_target_nll``: each job's record, a rising NLL per slot."""
    assert model is _MODEL
    assert isinstance(media, PackedBatch)
    schema = craftax_schema()
    width = 1 + len(schema.prefix_names) + schema.frame_slots
    return torch.linspace(0.1, 1.0, len(media.job_at) * width)


_MODEL = cast("WorldModel", torch.nn.Linear(1, 1))
"""The model :func:`_nll` scores for: only its device is read."""


def _evaluate(corpus: Path, *, count: int = 100) -> dict[str, object]:
    """Score ``count`` tiles as ``exp_smoke`` would: 32 positions, 4 segments."""
    report, _ = data_eval.evaluate(
        _MODEL,
        corpus,
        t_g=32,
        s_max=4,
        count=count,
        seed=0,
        cached_decisions=10_000,
    )
    return from_plain(report, dict[str, object])


def _smoke_archive(root: Path) -> Path:
    """Publish a corpus of one training and one validation shard; return its root."""
    archive = root / "archive"
    train = _publish(archive, [_episode(40, offset=100, split=0)], split=0)
    val = _publish(
        archive,
        [_episode(30, repeat=True), _episode(12, offset=30, timeout=True)],
        split=1,
    )
    write_corpus(archive / "corpora" / "smoke.json", entries=[train, val])
    return archive


def _episode(
    decisions: int,
    *,
    offset: int = 0,
    repeat: bool = False,
    timeout: bool = False,
    split: int = 1,
) -> Episode:
    """Build an episode whose action bytes are its decisions' global indexes."""
    cells = torch.zeros(decisions, 99, 8, dtype=torch.uint8)
    if not repeat:
        cells[:, 0, 0] = torch.arange(decisions, dtype=torch.uint8)
    # Dexterity and its kin start at 1, so an all-ones frame is valid; floor 0.
    aux = torch.ones(decisions, 51, dtype=torch.int16)
    aux[:, 48] = 0
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    return Episode(
        receipt=Receipt(
            world_seed=offset,
            sampling_seed=0,
            initial_state_hash=0,
            arm=1,
            split=split,
        ),
        actions=torch.arange(offset, offset + decisions, dtype=torch.uint8),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=cells,
        aux=aux,
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=done,
        summary={"timeout": int(timeout)},
    )


def _publish(
    root: Path,
    episodes: list[Episode],
    *,
    split: int,
) -> tuple[Path, ManifestLine]:
    """Publish ``episodes`` as one shard of arm 1, worker 0; return its entry."""
    directory = root / ("train", "val")[split] / "arm1" / "w0"
    directory.mkdir(parents=True)
    line = write_shard(directory, index=0, episodes=episodes, provenance={})
    return directory, line


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
