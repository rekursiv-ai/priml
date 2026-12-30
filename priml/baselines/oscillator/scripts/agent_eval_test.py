"""Check the agent task export and its scorer on a tiny, clean configuration."""

import pathlib

import numpy as np
import pytest

from priml.baselines.oscillator.chained import ChainedData, StuckSensor
from priml.baselines.oscillator.released import ReleasedData
from priml.baselines.oscillator.scripts import agent_eval


def tiny() -> ChainedData:
    cfg = ChainedData.Config(
        seq_len=48,
        pred_len=8,
        recent_steps=(12, 14),
        segment_steps=(8, 10),
        outage=(2, 3),
    )
    cfg.observation = StuckSensor.Config(noise=(0, 0), spike_rate=0, stuck_rate=0)
    cfg.dynamics.substeps = 1
    return cfg.make()


def test_export_hides_the_futures_and_scores_against_zero(
    tmp_path: pathlib.Path,
) -> None:
    task, answers = tmp_path / "task", tmp_path / "answers"
    agent_eval.export(
        tiny(),
        task=task,
        answers=answers,
        episodes=3,
        seed=5,
        train=4,
        train_seed=6,
    )
    assert sorted(p.name for p in task.iterdir()) == [
        "TASK.md",
        "test_history.csv",
        "train_future.csv",
        "train_history.csv",
    ]
    card = (task / "TASK.md").read_text()
    assert "3 test histories" in card
    assert "| w2 second drive frequency | 1.7 | 2.9 |" in card
    assert "newest 2 to 3" in card
    assert np.loadtxt(task / "test_history.csv", delimiter=",").shape == (3, 48)
    assert np.loadtxt(task / "train_future.csv", delimiter=",").shape == (4, 8)
    future = np.loadtxt(answers / "future.csv", delimiter=",")
    exact, zero = tmp_path / "exact.csv", tmp_path / "zero.csv"
    np.savetxt(exact, future, delimiter=",")
    np.savetxt(zero, 0 * future, delimiter=",")
    assert np.allclose(agent_eval.score(answers=answers, forecasts=exact), 1)
    assert np.allclose(agent_eval.score(answers=answers, forecasts=zero), 0)
    # One row exact and the rest zero: pooled skill is that row's share of energy.
    np.savetxt(zero, future * [[1], [0], [0]], delimiter=",")
    energy = (future**2).sum(1)
    pooled = agent_eval.pooled(answers=answers, forecasts=zero)
    assert np.isclose(pooled, energy[0] / energy.sum())
    np.savetxt(zero, future[:2], delimiter=",")
    with pytest.raises(ValueError, match="Expected"):
        agent_eval.score(answers=answers, forecasts=zero)
    with pytest.raises(ValueError, match="streams must differ"):
        agent_eval.export(
            tiny(),
            task=tmp_path / "again",
            answers=tmp_path / "kept",
            episodes=1,
            seed=5,
            train=1,
            train_seed=5,
        )


@pytest.mark.parametrize("blind", [False, True])
def test_release_card_replaces_the_outage(tmp_path: pathlib.Path, blind: bool) -> None:
    cfg = ReleasedData.Config(seq_len=48, pred_len=8, recent_steps=(12, 14))
    cfg.segment_steps = (8, 10)
    task = tmp_path / "task"
    agent_eval.export(
        cfg.make(),
        task=task,
        answers=tmp_path / "answers",
        episodes=1,
        seed=5,
        train=1,
        train_seed=6,
        blind=blind,
    )
    card = (task / "TASK.md").read_text()
    assert "placed at\nposition 0 and let go" in card
    assert "newest" not in card
    assert ("acc1" in card) is not blind


def test_main_exports_then_scores(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tiny()

    def make(_: object) -> ChainedData:
        return data

    monkeypatch.setattr(ChainedData.Config, "make", make)
    task, answers = tmp_path / "task", tmp_path / "answers"
    folders = ["--task", str(task), "--answers", str(answers)]
    flags = ["export", *folders, "--episodes", "2", "--seed", "9", "--train", "2"]
    assert agent_eval.main([*flags, "--blind"]) == 0
    card = (task / "TASK.md").read_text()
    assert "2 test histories" in card
    assert "acc1" not in card
    assert "stiffness" not in card
    assert (
        agent_eval.main(
            [
                "score",
                "--answers",
                str(answers),
                "--forecasts",
                str(answers / "future.csv"),
            ],
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out.count("skill=1.000") == 4


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
