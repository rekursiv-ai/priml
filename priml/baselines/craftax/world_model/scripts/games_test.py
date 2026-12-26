"""Check ranking an archive's games and saving one as an exact game or policy view.

The episodes are random play of the game's kernels as Python (``eager``) on
tiny worlds whose clocks run out after a few decisions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast
from unittest import mock

import dataclasses
import sys

from treekle import json_loads

import pytest

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game.state import DEFAULT_MAX_TIMESTEPS
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import Episode, write_shard
from priml.baselines.craftax.world_model.scripts import games
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.viewer import exact, policy_view
from priml.baselines.craftax.world_model.viewer.exact import Manifest, read_manifest


if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    import numpy as np

    from priml.baselines.craftax.game.state import Array1, EnvState
    from priml.baselines.craftax.world_model.replay import Replayable
    from priml.baselines.craftax.world_model.viewer.exact import Replayed


_LENGTHS: Final = {4: 2, 7: 1, 2: 3}
"""Decisions an episode of each world seed plays before its clock runs out."""


def _world(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill the tiny world, its clock running out after its seed's decisions."""
    tiny_world(state, rng, timestep=DEFAULT_MAX_TIMESTEPS - _LENGTHS[int(rng[0])])


@pytest.fixture(autouse=True)
def tiny() -> Generator[None]:
    """Run the game's kernels as Python on the tiny worlds."""
    with eager(world=_world):
        yield


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return an archive of five episodes, three complete, one truncated, one a branch.

    The complete ones return 5, 9 and 9 points, the second 9 in fewer decisions.
    """
    root = tmp_path_factory.mktemp("archive")
    with eager(world=_world):
        short, shorter, longer = (
            replay.record(world_seed=seed, sampling_seed=1, max_decisions=500)
            for seed in _LENGTHS
        )
    assert len(shorter.actions) < len(short.actions) < len(longer.actions)
    train, val = root / "train" / "arm0" / "w0", root / "val" / "arm0" / "w0"
    for directory in (train, val):
        directory.mkdir(parents=True)
    write_shard(
        train,
        index=0,
        episodes=[_summarized(short, 5.0), _summarized(shorter, 9.0)],
        provenance={},
    )
    cut = _summarized(short, 20.0, truncated=1)
    branch = _summarized(shorter, 30.0, branch={"decision": 3})
    write_shard(
        val,
        index=0,
        episodes=[cut, _summarized(longer, 9.0), branch],
        provenance={},
    )
    return root


def test_rank_takes_the_highest_return_then_the_fewest_decisions(archive: Path) -> None:
    ranking = games.rank(archive)
    assert ranking.best == games.Candidate(
        episode="train/arm0/w0/shard-000000/1",
        score=9.0,
        decisions=1,
    )
    assert (ranking.complete, ranking.mean_score) == (3, (5.0 + 9.0 + 9.0) / 3)


def test_rank_refuses_an_archive_with_no_complete_episode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No complete episode"):
        games.rank(tmp_path)


def test_main_needs_a_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["games.py"])
    with pytest.raises(SystemExit):
        games.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(games.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


def test_rank_prints_its_choice(
    archive: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["games.py", "rank", str(archive)])
    assert games.main() == 0
    printed = json_loads(capsys.readouterr().out, dict[str, object])
    best = {"episode": "train/arm0/w0/shard-000000/1", "score": 9.0, "decisions": 1}
    mean = (5.0 + 9.0 + 9.0) / 3
    assert printed == {"complete": 3, "mean_score": mean, "best": best}


def test_save_writes_the_best_game_beside_the_archive_average(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "best"
    argv = ["games.py", "save", str(archive), str(output), "--title", "Best game"]
    monkeypatch.setattr(sys, "argv", [*argv, "--description", "A short one."])
    assert games.main() == 0
    manifest = read_manifest((output / "manifest.json").read_text(), Manifest)
    assert (manifest.title, manifest.actions, manifest.end_label) == (
        "Best game",
        1,
        "Episode end",
    )
    assert manifest.mean_score == (5.0 + 9.0 + 9.0) / 3
    assert manifest.description == "A short one."
    episode = f"Episode train/arm0/w0/shard-000000/1 of {archive} (world seed 7)"
    assert manifest.provenance.startswith(episode)
    assert "3 complete episodes" in manifest.provenance


@pytest.mark.parametrize(
    ("index", "world_seed", "limit", "flags", "end_label"),
    [
        (1, 2, 2, ("--end-label", "Cut here"), "Cut here"),
        (1, 2, 2, (), "End of recording"),
        (0, 4, 1, (), "End of recording"),
    ],
)
def test_save_takes_a_named_episode_and_a_prefix(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    index: int,
    world_seed: int,
    limit: int,
    flags: tuple[str, ...],
    end_label: str,
) -> None:
    output = tmp_path / "prefix"
    episode = f"val/arm0/w0/shard-000000/{index}"
    argv = ["games.py", "save", str(archive), str(output), "--episode", episode]
    monkeypatch.setattr(sys, "argv", [*argv, "--limit", str(limit), *flags])
    assert games.main() == 0
    manifest = read_manifest((output / "manifest.json").read_text(), Manifest)
    assert (manifest.title, manifest.actions) == (episode, limit)
    assert f"(world seed {world_seed})" in manifest.provenance
    assert manifest.end_label == end_label


@pytest.mark.parametrize(
    ("command", "flags", "stride"),
    [
        ("panel", (), 4),
        ("panel", ("--sleep-stride", "7"), 7),
        ("panel", ("--sleep-stride", "0"), None),
        ("save", (), None),
    ],
)
def test_only_a_panel_replays_its_sleeps_tick_by_tick(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    command: str,
    flags: tuple[str, ...],
    stride: int | None,
) -> None:
    replayed: list[int | None] = []

    def replay_episode(
        record: Replayable,
        *,
        limit: int | None,
        sleep_stride: int | None,
    ) -> Replayed:
        replayed.append(sleep_stride)
        return exact.replay_episode(record, limit=limit, sleep_stride=sleep_stride)

    view = mock.Mock(wraps=policy_view.write_bundle)
    monkeypatch.setattr(games, "replay_episode", replay_episode)
    monkeypatch.setattr(policy_view, "write_bundle", view)
    argv = ["games.py", command, str(archive), str(tmp_path / "out"), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    assert games.main() == 0
    assert replayed == [stride]
    viewed = [cast("dict[str, object]", call.kwargs) for call in view.call_args_list]
    expected = [stride] if command == "panel" else []
    assert [given["sleep_stride"] for given in viewed] == expected


def test_panel_writes_a_named_prefix_as_a_policy_view_bundle(
    archive: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "panel"
    episode = "val/arm0/w0/shard-000000/1"
    argv = ["games.py", "panel", str(archive), str(output), "--episode", episode]
    monkeypatch.setattr(sys, "argv", [*argv, "--limit", "2"])
    assert games.main() == 0
    manifest = read_manifest(
        (output / "manifest.json").read_text(),
        policy_view.Manifest,
    )
    assert (manifest.decisions, manifest.archive, manifest.episode) == (
        2,
        str(archive),
        episode,
    )
    assert manifest.world_seed == 2
    assert (output / "policy-view.bin.gz").exists()


def test_an_unpublished_shard_is_named(archive: Path) -> None:
    with pytest.raises(ValueError, match="shard-000009"):
        games.read_episode(archive, "val/arm0/w0/shard-000009/0")


def _summarized(episode: Episode, score: float, **extra: object) -> Episode:
    """Return ``episode`` with a capture summary line of the given return."""
    summary = {"episode": 0, "return": score, "death": 1, "timeout": 0, **extra}
    return dataclasses.replace(episode, summary=summary)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
