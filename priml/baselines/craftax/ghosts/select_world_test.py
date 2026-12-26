"""Tests for the world choice: outcomes per world, their distance and the ranking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import json
import sys

from treekle import json_loads

import pytest
import torch

from priml.baselines.craftax.game.state import NUM_LEVELS, Achievement
from priml.baselines.craftax.ghosts import select_world
from priml.baselines.craftax.ghosts.select_world import (
    Evaluation,
    Outcomes,
    distance,
    evaluation,
    outcomes,
    rank,
)
from priml.baselines.craftax.metric import FLOOR_NAMES
from priml.baselines.craftax.world_model.archive import (
    FloorTrace,
    Receipt,
    ReplayEpisode,
    write_replay_shard,
)
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.capture.worker import shard_directory
from priml.lib.testing.checks import assert_help_without_docstring


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def test_outcomes_join_both_splits_of_each_world(tmp_path: Path) -> None:
    _archive(
        tmp_path,
        arm=1,
        episodes=[
            _episode(world=5, split=TRAIN, returned=10, deepest=1, decisions=3),
            _episode(world=5, split=TRAIN, returned=20, deepest=3, decisions=5),
            _episode(world=5, split=VALIDATION, returned=30, deepest=8, decisions=7),
            _episode(world=9, split=TRAIN, returned=4, deepest=0, decisions=2),
        ],
    )
    played = outcomes(tmp_path, arm=1)
    assert list(played) == [5, 9]
    assert played[5] == Outcomes(
        episodes=3,
        mean_return=20.0,
        mean_decisions=5.0,
        reach=(1.0, 1.0, 2 / 3, 2 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3),
        deaths=2,
        timeouts=1,
        wins=1,
    )
    assert played[9].reach == (1.0,) + (0.0,) * 8
    assert outcomes(tmp_path, arm=0) == {}


def test_distance_adds_the_return_error_and_the_deepest_floors_moved() -> None:
    evaluated = Evaluation(mean_return=100.0, reach=(1.0, 0.5, 0.25) + (0.0,) * 6)
    world = _outcomes(mean_return=110.0, reach=(1.0, 0.75) + (0.0,) * 7)
    assert distance(world, evaluated) == pytest.approx(0.1 + 0.5 / 0.75)
    same = _outcomes(mean_return=100.0, reach=evaluated.reach)
    assert distance(same, evaluated) == 0.0


def test_rank_sums_the_tiers_over_the_worlds_all_of_them_played() -> None:
    evaluated = Evaluation(mean_return=100.0, reach=(1.0, 1.0) + (0.0,) * 7)
    near, far = (
        _outcomes(mean_return=r, reach=evaluated.reach) for r in (100.0, 150.0)
    )
    ranking = rank(
        {"a": {1: far, 2: near, 3: near, 4: near}, "b": {1: near, 2: far, 3: near}},
        evaluations={"a": evaluated, "b": evaluated},
    )
    assert ranking == [(3, 0.0), (1, 0.5), (2, 0.5)]
    alone = rank({"a": {1: far, 2: near}}, evaluations={"a": evaluated})
    assert alone == [(2, 0.0), (1, 0.5)]


def test_an_evaluation_reads_its_return_and_reach(tmp_path: Path) -> None:
    path = _metrics(tmp_path / "metrics.json", returned=34.5, reach=[1.0, 0.7])
    assert evaluation(path) == Evaluation(
        mean_return=34.5,
        reach=(1.0, 0.7) + (0.0,) * 7,
    )


def test_main_writes_the_chosen_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    written = _choice(tmp_path, monkeypatch)
    assert written.world == 7
    assert written.tiers["high"].worlds["7"].distance == pytest.approx(0.0)


def test_main_writes_again_into_the_folder_it_made(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _choice(tmp_path, monkeypatch)
    output = tmp_path / "new" / "choice" / "world.json"
    first = output.read_text()
    output.write_text("old")
    assert select_world.main() == 0
    assert output.read_text() == first


def test_main_prints_the_ranking_apart_from_the_tiers_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _choice(tmp_path, monkeypatch)
    blocks = capsys.readouterr().out.split("\n\n")
    tables = [block.splitlines() for block in blocks if block.startswith("|")]
    assert [len(table) for table in tables] == [2 + 2, 2 + 2, 2 + 2]
    assert tables[-1][2:] == ["| 7 | 0.0000 |", "| 4 | 3.0000 |"]


def _choice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> select_world.Choice:
    """Run the command line on two tiers' pilots of worlds 4 and 7; return its choice."""
    root = tmp_path / "pilot"
    for arm, deepest in ((0, 1), (2, 3)):
        _archive(
            root,
            arm=arm,
            episodes=[
                _episode(world=4, split=TRAIN, returned=10, deepest=0, decisions=2),
                _episode(
                    world=7,
                    split=TRAIN,
                    returned=20,
                    deepest=deepest,
                    decisions=2,
                ),
            ],
        )
    early = _metrics(tmp_path / "early:20B.json", returned=20.0, reach=[1.0, 1.0])
    high = _metrics(tmp_path / "high.json", returned=20.0, reach=[1.0] * 4)
    output = tmp_path / "new" / "choice" / "world.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "select_world.py",
            str(root),
            f"--tier=early:0:{early}",
            f"--tier=high:2:{high}",
            f"--output={output}",
        ],
    )
    assert select_world.main() == 0
    return json_loads(output.read_text(), select_world.Choice)


@pytest.mark.parametrize(
    "flags",
    [
        ["--tier=early:x:m.json", "--output=o.json"],
        ["--tier=early:1", "--output=o.json"],
        ["--output=o.json"],
        ["--tier=early:1:m.json"],
    ],
    ids=["arm", "metrics", "no-tier", "no-output"],
)
def test_a_command_line_without_a_whole_tier_and_an_output_is_a_usage_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["select_world.py", str(tmp_path), *flags])
    with pytest.raises(SystemExit) as stopped:
        select_world.main()
    assert stopped.value.code == 2


def test_the_command_lines_help_survives_a_stripped_docstring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_help_without_docstring(monkeypatch, select_world, select_world.main)


def _episode(
    *,
    world: int,
    split: int,
    returned: int,
    deepest: int,
    decisions: int,
) -> ReplayEpisode:
    """Return a published episode: death off floor 3, a timeout on it, a win on 8."""
    summary = {
        "episode": 0,
        "environment": 0,
        "return": returned,
        "death": int(deepest != 3),
        "timeout": int(deepest == 3),
        "achievements": [0, int(Achievement.DEFEAT_NECROMANCER)]
        if deepest == 8
        else [0],
        "floors": [{"reached": int(k <= deepest)} for k in range(NUM_LEVELS)],
    }
    return ReplayEpisode(
        receipt=Receipt(
            world_seed=world,
            sampling_seed=0,
            initial_state_hash=0,
            arm=0,
            split=split,
        ),
        actions=torch.zeros(decisions, dtype=torch.uint8),
        hashes=torch.zeros(2, dtype=torch.int64),
        snapshots=b"",
        floors=FloorTrace(changes=((0, 0),), died=deepest != 3),
        summary=summary,
    )


def _archive(root: Path, *, arm: int, episodes: Sequence[ReplayEpisode]) -> None:
    """Publish an arm's episodes as one shard per split, as worker 0's."""
    for split in (TRAIN, VALIDATION):
        directory = shard_directory(root, split=split, arm=arm, worker=0)
        directory.mkdir(parents=True)
        mine = [e for e in episodes if e.receipt.split == split]
        if mine:
            write_replay_shard(
                directory,
                index=0,
                episodes=mine,
                stride=256,
                provenance={},
            )


def _outcomes(*, mean_return: float, reach: tuple[float, ...]) -> Outcomes:
    """Return outcomes with this return and reach; the counts play no part."""
    return Outcomes(
        episodes=1,
        mean_return=mean_return,
        mean_decisions=1.0,
        reach=reach,
        deaths=0,
        timeouts=0,
        wins=0,
    )


def _metrics(path: Path, *, returned: float, reach: list[float]) -> Path:
    """Write an evaluation's ``metrics.json``; floors past ``reach`` are unreached."""
    floors = reach + [0.0] * (NUM_LEVELS - len(reach))
    metrics = {
        "eval/craftax_episode_return": returned,
        "eval/craftax_perf": returned / 226,
        **{f"eval/craftax_{n}": r for n, r in zip(FLOOR_NAMES, floors, strict=True)},
    }
    path.write_text(json.dumps(metrics))
    return path


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
