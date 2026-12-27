"""Check reference sampling and a generated-episode report with its bundles."""

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, TypedDict, cast
from unittest import mock

import sys

from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.dream import Rollout
from priml.baselines.craftax.world_model.experiments import exp_smoke
from priml.baselines.craftax.world_model.model import WorldModel
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import dream
from priml.baselines.craftax.world_model.scripts.dream_eval_test import tiny_trained
from priml.baselines.craftax.world_model.scripts.testing import help_text


def test_sample_real_draws_only_the_split_and_arms_asked_for(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    episodes = dream.sample_real(corpus, split=VALIDATION, arms=(3,), count=5, seed=0)
    assert sorted(e.receipt.world_seed for e in episodes) == [3, 4]
    both = dream.sample_real(corpus, split=VALIDATION, arms=(1, 3), count=2, seed=0)
    again = dream.sample_real(corpus, split=VALIDATION, arms=(1, 3), count=2, seed=0)
    assert [e.receipt.world_seed for e in both] == [e.receipt.world_seed for e in again]
    assert len(both) == 2
    assert {e.receipt.split for e in both} == {VALIDATION}


def test_sample_real_skips_branches_which_start_mid_game(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    episodes = dream.sample_real(corpus, split=TRAIN, arms=(3,), count=5, seed=0)
    assert sorted(e.receipt.world_seed for e in episodes) == [1, 2]
    for seed in range(4):
        drawn = dream.sample_real(corpus, split=TRAIN, arms=(3,), count=1, seed=seed)
        assert [e.receipt.world_seed for e in drawn] in ([1], [2])


def test_main_refuses_a_corpus_without_reference_episodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dream, "load_world_model", tiny_trained)
    corpus, output = _corpus(tmp_path), tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *("dream.py", str(tmp_path / "step.pt"), "--corpus", str(corpus)),
            *("--arms", "2", "--rows", "2", "--decisions", "3"),
            *("--device", "cpu", "--output", str(output)),
        ],
    )
    with pytest.raises(ValueError, match=r"holds no val episode of arms \(2,\)"):
        dream.main()
    assert not output.exists()


def test_sample_real_draws_by_its_seed_alone(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    drawn: list[list[int]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        for seed in range(8):
            episodes = dream.sample_real(
                corpus,
                split=TRAIN,
                arms=(3,),
                count=2,
                seed=seed,
            )
            drawn.append([e.receipt.world_seed for e in episodes])
    assert drawn[:8] == drawn[8:]
    assert [1, 2] in drawn
    assert [2, 1] in drawn


@pytest.mark.parametrize("flags", [(), ("--output", "out", "--split", "test")])
def test_main_needs_an_output_and_a_split_the_corpus_has(
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    monkeypatch.setattr(sys, "argv", ["dream.py", "step.pt", *flags])
    with pytest.raises(SystemExit):
        dream.main()


def test_main_draws_from_the_runs_own_corpus_unless_told(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, config = tiny_trained("exp", tmp_path / "step.pt")
    config.dataset.corpus = str(_corpus(tmp_path))
    load = mock.Mock(return_value=(model, config))
    sample = mock.Mock(wraps=dream.sample_real)
    monkeypatch.setattr(dream, "sample_real", sample)
    output = _run(tmp_path, monkeypatch, load=load, flags=("--override", "a=1"))
    corpus, arms = Path(config.dataset.corpus), (0, 1, 2, 3)
    sample.assert_called_once_with(corpus, split=VALIDATION, arms=arms, count=2, seed=5)
    report = json_loads((output / "report.json").read_text(), _Report)
    assert report["run"]["corpus"] == config.dataset.corpus
    experiment = "priml.baselines.craftax.world_model.experiments.exp001"
    load.assert_called_once_with(experiment, tmp_path / "step.pt", overrides=["a=1"])


class _Report(TypedDict):
    """The written report, as far as the tests read it."""

    run: dict[str, object]


def test_help_shows_what_the_program_does() -> None:
    text = help_text(dream.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


def test_main_reports_both_sides_and_the_runs_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus, experiment = _corpus(tmp_path), "experiments.exp_smoke"
    flags = ("--corpus", str(corpus), "--experiment", experiment, "--override", "a=1")
    sample = mock.Mock(wraps=dream.sample_real)
    monkeypatch.setattr(dream, "sample_real", sample)
    output = _run(tmp_path, monkeypatch, flags=(*flags, "--split", "train"))
    arms = (0, 1, 2, 3)
    sample.assert_called_once_with(corpus, split=TRAIN, arms=arms, count=2, seed=5)
    t_g = exp_smoke().dataset.t_g
    assert _Engine.built == [(2, t_g, torch.float32, 5)]
    report = json_loads((output / "report.json").read_text(), dict[str, object])
    generated = from_plain(report["generated"], dict[str, object])
    real = from_plain(report["real"], dict[str, object])
    assert from_plain(generated["episodes"], int) == 2
    assert from_plain(real["episodes"], int) == 2
    assert generated["horizon"] == real["horizon"] == 3
    found = from_plain(report["departures"], dict[str, object])
    assert from_plain(found["generated"], dict[str, object])["episodes"] == 2
    assert from_plain(found["real"], dict[str, object])["decisions"] == 2 * 3
    run = from_plain(report["run"], dict[str, object])
    seconds = run.pop("seconds")
    assert isinstance(seconds, float)
    assert 0 < seconds < 60
    assert run.pop("decisions_per_second") == 6 / seconds
    assert from_plain(run.pop("decisions_generated"), int) == 6
    assert run == {
        "checkpoint": str(tmp_path / "step.pt"),
        "experiment": experiment,
        "overrides": ["a=1"],
        "corpus": str(corpus),
        "split": "train",
        "arms": [0, 1, 2, 3],
        "seed": 5,
        "device": "cpu",
        "dtype": "torch.float32",
        "t_max": t_g,
    }


@pytest.mark.parametrize(("bundles", "kept"), [(1, 1), (3, 2)])
def test_main_keeps_the_first_rows_as_bundles_and_samples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bundles: int,
    kept: int,
) -> None:
    flags = ("--corpus", str(_corpus(tmp_path)), "--bundles", str(bundles))
    output = _run(tmp_path, monkeypatch, flags=flags)
    names = [f"generated-{row}" for row in range(kept)]
    assert sorted(p.name for p in (output / "bundles").iterdir()) == names
    manifest = json_loads(
        (output / "bundles" / "generated-0" / "manifest.json").read_text(),
        dict[str, object],
    )
    assert manifest["actions"] == 3
    source = manifest["provenance"]
    assert isinstance(source, str)
    assert source.startswith(f"{tmp_path / 'step.pt'}, seed 5")
    samples = cast(
        dict[str, dict[str, torch.Tensor]],
        torch.load(output / "samples.pt", weights_only=True),
    )
    cells = samples["generated"]["cells"]
    assert cells.shape == (kept, 3, 99, 8)
    # A saved view would carry every row's storage, and a [:, :H] slice of the
    # D + 1 frames the wrong row stride.
    assert cells.untyped_storage().nbytes() == cells.nbytes
    assert samples["real"]["length"].shape == (kept,)


def _run(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    flags: tuple[str, ...],
    load: Callable[..., object] = tiny_trained,
) -> Path:
    """Dream two rows of three decisions under seed 5; return the output directory."""
    monkeypatch.setattr(dream, "load_world_model", load)
    monkeypatch.setattr(dream, "Engine", _Engine)
    monkeypatch.setattr(_Engine, "built", [])
    monkeypatch.setattr(dream, "dream", _dreamed)
    output = root / "new" / "out"
    argv = ["dream.py", str(root / "step.pt"), "--output", str(output), *flags]
    argv += ["--rows", "2", "--decisions", "3", "--reference", "2"]
    monkeypatch.setattr(sys, "argv", [*argv, "--seed", "5", "--device", "cpu"])
    assert dream.main() == 0
    return output


class _Engine:
    """Stand in for ``Engine``: note its rows, window, model's dtype, and seed."""

    built: ClassVar[list[tuple[int, int, torch.dtype, int]]] = []

    def __init__(
        self,
        model: WorldModel,
        *,
        rows: int,
        t_max: int,
        generator: torch.Generator,
    ) -> None:
        dtype = next(model.parameters()).dtype
        _Engine.built.append((rows, t_max, dtype, generator.initial_seed()))
        self.rows = rows


def _dreamed(engine: _Engine, *, decisions: int) -> Rollout:
    """Stand in for ``dream``: each row an episode of NOOPs over blank frames."""
    rows, frames = engine.rows, decisions + 1
    starts = torch.zeros(rows, frames, dtype=torch.bool)
    starts[:, 0] = True
    return Rollout(
        cells=torch.zeros(rows, frames, 99, 8, dtype=torch.uint8),
        aux=torch.ones(rows, frames, 51, dtype=torch.int16),
        starts=starts,
        frame_logp=torch.zeros(rows, frames, craftax_schema().frame_slots),
        invalid=torch.zeros(rows, frames, 99, dtype=torch.bool),
        action=torch.zeros(rows, decisions, dtype=torch.uint8),
        reward=torch.zeros(rows, decisions, dtype=torch.int16),
        done=torch.zeros(rows, decisions, dtype=torch.bool),
        action_logp=torch.zeros(rows, decisions),
        reward_logp=torch.zeros(rows, decisions),
        done_logp=torch.zeros(rows, decisions),
    )


def _episode(decisions: int, *, split: int, arm: int, world_seed: int) -> Episode:
    """Return a terminal episode of constant frames, its actions the seed mod 43."""
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    return Episode(
        receipt=Receipt(
            world_seed=world_seed,
            sampling_seed=0,
            initial_state_hash=0,
            arm=arm,
            split=split,
        ),
        actions=torch.full((decisions,), world_seed % 43, dtype=torch.uint8),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=torch.zeros(decisions, 99, 8, dtype=torch.uint8),
        aux=torch.ones(decisions, 51, dtype=torch.int16),
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=done,
        summary={},
        # World 6's episode stands in for a branch: only its origin marks one.
        origin=bytes(8) if world_seed == 6 else b"",
    )


def _corpus(root: Path) -> Path:
    """Publish arm 3's training shard, with a branch, and two validation shards."""
    entries: list[tuple[Path, ManifestLine]] = []
    for split, arm, seeds in (
        (TRAIN, 3, [1, 2, 6]),
        (VALIDATION, 3, [3, 4]),
        (VALIDATION, 1, [5]),
    ):
        directory = root / ("train" if split == TRAIN else "val") / f"arm{arm}" / "w0"
        directory.mkdir(parents=True)
        episodes = [
            _episode(2 + seed, split=split, arm=arm, world_seed=seed) for seed in seeds
        ]
        line = write_shard(directory, index=0, episodes=episodes, provenance={})
        entries.append((directory, line))
    path = root / "corpora" / "test.json"
    write_corpus(path, entries=entries)
    return path


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
