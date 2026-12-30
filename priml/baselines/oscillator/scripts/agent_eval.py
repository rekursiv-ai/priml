# house-ignore[cli-shape] -- The documented interface is python -m.
"""Export exp055 or exp057 episodes for an outside forecaster, then score its forecasts.

``export`` writes a task folder (a task card, the benchmark's training pool and
unlabelled test histories) and a separate answer folder holding the clean
future positions. Hand only the task folder to the forecaster. ``score`` reads
its ``forecast.csv`` and prints each episode's skill against the zero forecast.
"""

from __future__ import annotations

from typing import Protocol, cast

import argparse
import pathlib

import numpy as np

from priml.baselines.oscillator import experiments
from priml.baselines.oscillator.chained import ChainedData
from priml.baselines.oscillator.released import ReleasedData


NAMES = (
    "k1 stiffness",
    "c1 damping",
    "a1 cubic",
    "mu friction",
    "q1 quadratic",
    "e1 excitation",
    "kc coupling",
    "k2 near stiffness",
    "c2 near damping",
    "drive amplitude",
    "omega drive frequency",
    "kd far coupling",
    "k3 far stiffness",
    "c3 far damping",
    "g second drive amplitude",
    "w2 second drive frequency",
)

CARD = """\
# Forecast a glitchy sensor on a hidden, driven chain

You get {episodes} test histories in `test_history.csv`, one per row, each of
{seq_len} sensor readings taken every {step} time units. Predict the clean
position of the observed mass at the next {pred_len} steps and write them to
`forecast.csv`: {episodes} rows of {pred_len} comma-separated numbers, in the
same row order. The score of each row is `1 - MSE / MSE(all-zero forecast)` on
the clean position; the zero forecast scores 0.

## System

Three masses in a chain; only x1 is observed. Two hidden periodic forces act
on mass 1. Each observation interval is {substeps} semi-implicit Euler substeps
of size {step}/{substeps} (update every velocity from the old positions, then
every position from the new velocities, then both phases):

```text
near = kc (x2 - x1)        far = kd (x3 - x2)
acc1 = -k1 x1 - (c1 + e1 x1^2) v1 - q1 x1^2 - a1 x1^3
       - mu tanh(v1 / {stick}) + near + drive cos(phase) + g cos(tone)
acc2 = -k2 x2 - c2 v2 - near + far
acc3 = -k3 x3 - c3 v3 - far
v1' = acc1  v2' = acc2  v3' = acc3  phase' = omega  tone' = w2
```

## Coefficients

Every coefficient is drawn uniformly and independently from these ranges, for
both the test and the training episodes:

| Coefficient | Low | High |
| --- | ---: | ---: |
{table}

The first six (mass 1's own terms) are redrawn at each of 0 to 4 unannounced
changes inside the history (probabilities {changes}); the hidden chain, both
forces and their phases carry through every change. The motion is continuous
across a change. The last change leaves {recent} states before the forecast;
earlier regimes last {segment} states.

Initial state: |x1| in {amplitude} with a random sign, v1, v2, v3 in
[-{velocity}, {velocity}], x2, x3 in [-{partner}, {partner}], both phases in
[0, 2 pi).

## Sensor

Each reading is x1 plus Gaussian noise (one standard deviation per episode,
in {noise}), rounded to {quantum}. A reading is a glitch with probability
{spike_rate}, adding a random-sign offset of {spike} in magnitude. A free
reading starts a frozen burst with probability {stuck_rate}, repeating the
previous reading for about {stuck_length} readings. {start}

## Training pool

`train_history.csv` and `train_future.csv` hold {train} more episodes from the
same generator: their histories and the sensor readings (not clean positions)
of their futures.
"""

BLIND = """\
# Forecast a glitchy sensor

You get {episodes} test histories in `test_history.csv`, one per row, each of
{seq_len} sensor readings taken every {step} time units. Predict the clean
position at the next {pred_len} steps and write them to `forecast.csv`:
{episodes} rows of {pred_len} comma-separated numbers, in the same row order.
The score of each row is `1 - MSE / MSE(all-zero forecast)` on the clean
position; the zero forecast scores 0.

## What is known

The sensor records the position of one moving part of a mechanical system.
Nothing else about the system is disclosed. Its behaviour may change abruptly
within a history. {start}

## Training pool

`train_history.csv` and `train_future.csv` hold {train} more episodes from the
same source: their histories and the sensor readings (not clean positions) of
their futures.
"""


OUTAGE = """\
The newest {outage}
readings are an outage, frozen at the last good value, so every forecast
starts that many steps after the last live reading."""

BLIND_OUTAGE = """\
The sensor is noisy and imperfect, and the newest readings
of every history are frozen at the last good value, so each forecast starts
some steps after the last live reading."""

RELEASE = """\


## Forecast start

At the last step of every test history, the observed part is stopped, placed at
position 0 and let go. The first forecast step is one interval later. Nothing
else in the system is touched. The training episodes never show this: their
futures continue undisturbed.

## Final score

Rows are pooled: 1 minus your total squared error over the all-zero forecast's
total squared error. A row counts in proportion to how far the part moves."""


def export(
    data: ChainedData,
    *,
    task: pathlib.Path,
    answers: pathlib.Path,
    episodes: int,
    seed: int,
    train: int,
    train_seed: int,
    blind: bool = False,
) -> None:
    """Write the task folder and the separate answer folder.

    Args:
      data: Part six's or part nine's generator.
      task: New folder for the forecaster.
      answers: New folder kept from the forecaster.
      episodes: Number of test episodes.
      seed: Random stream for the test episodes.
      train: Number of training episodes.
      train_seed: Random stream for the training episodes.
      blind: Whether the card withholds the equations, ranges and sensor model.

    """
    cfg = data.config
    if seed == train_seed:
        raise ValueError("Test and training streams must differ.")
    task.mkdir(parents=True)
    answers.mkdir(parents=True)
    test = data.sample(count=episodes, seed=seed)
    pool = data.sample(count=train, seed=train_seed).windows
    _write(task / "test_history.csv", test.windows.media[..., 0].numpy())
    _write(task / "train_history.csv", pool.media[..., 0].numpy())
    _write(task / "train_future.csv", pool.label[..., 0].numpy())
    _write(answers / "future.csv", test.states[:, cfg.seq_len :, 0].numpy())
    start = BLIND_OUTAGE if blind else OUTAGE.format(outage=_span(data.outage))
    if isinstance(data, ReleasedData):
        start = ("The sensor is noisy and imperfect." if blind else "") + RELEASE
    bounds = data.domain.bounds(data.domain.config)
    sensor = cfg.observation
    (task / "TASK.md").write_text(
        (BLIND if blind else CARD).format(
            episodes=episodes,
            seq_len=cfg.seq_len,
            pred_len=cfg.pred_len,
            step=cfg.dynamics.step_size,
            substeps=cfg.dynamics.substeps,
            stick=cfg.dynamics.stick_velocity,
            table="\n".join(
                f"| {name} | {float(row[0]):g} | {float(row[1]):g} |"
                for name, row in zip(NAMES, bounds, strict=True)
            ),
            changes=", ".join(f"{p:g}" for p in cfg.changes),
            recent=_span(cfg.recent_steps),
            segment=_span(cfg.segment_steps),
            amplitude=list(cfg.amplitude),
            velocity=cfg.velocity,
            partner=cfg.partner,
            noise=list(sensor.noise),
            quantum=sensor.quantum,
            spike_rate=sensor.spike_rate,
            spike=list(sensor.spike),
            stuck_rate=getattr(sensor, "stuck_rate", 0),
            stuck_length=getattr(sensor, "stuck_length", 0),
            start=start,
            train=train,
        ),
    )


def score(*, answers: pathlib.Path, forecasts: pathlib.Path) -> np.ndarray:
    """Skill of each forecast row against the zero forecast.

    Args:
      answers: Folder written by ``export``.
      forecasts: The forecaster's ``forecast.csv``.

    Returns:
      skill: One score per test episode.

    """
    error, energy = _squares(answers=answers, forecasts=forecasts)
    return 1 - error / energy


def pooled(*, answers: pathlib.Path, forecasts: pathlib.Path) -> float:
    """Skill of all rows together, so a nearly still episode cannot dominate.

    Args:
      answers: Folder written by ``export``.
      forecasts: The forecaster's ``forecast.csv``.

    Returns:
      skill: One minus total squared error over the zero forecast's.

    """
    error, energy = _squares(answers=answers, forecasts=forecasts)
    return float(1 - error.sum() / energy.sum())


def main(argv: list[str] | None = None) -> int:
    """Run ``export`` or ``score``.

    Args:
      argv: Arguments without the executable name, or None to read sys.argv.

    Returns:
      exit_code: Zero on success.

    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip())
    commands = parser.add_subparsers(dest="command", required=True)
    out = commands.add_parser("export")
    out.add_argument("--task", type=pathlib.Path, required=True)
    out.add_argument("--answers", type=pathlib.Path, required=True)
    out.add_argument("--episodes", type=int, default=12)
    out.add_argument("--seed", type=int, required=True)
    out.add_argument("--train", type=int, default=256)
    out.add_argument("--blind", action="store_true")
    out.add_argument("--part", choices=("six", "nine"), default="six")
    grade = commands.add_parser("score")
    grade.add_argument("--answers", type=pathlib.Path, required=True)
    grade.add_argument("--forecasts", type=pathlib.Path, required=True)
    flags = cast(_Flags, parser.parse_args(argv))
    if flags.command == "export":
        cfg = {"six": experiments.exp055, "nine": experiments.exp057}[flags.part]()
        data = cfg.data.make()
        assert isinstance(data, ChainedData)
        export(
            data,
            task=flags.task,
            answers=flags.answers,
            episodes=flags.episodes,
            seed=flags.seed,
            train=flags.train,
            train_seed=cfg.train_seed,
            blind=flags.blind,
        )
        return 0
    skill = score(answers=flags.answers, forecasts=flags.forecasts)
    for index, value in enumerate(skill):
        print(f"episode {index}: skill={value:.3f}")
    print(f"mean skill={skill.mean():.3f}")
    total = pooled(answers=flags.answers, forecasts=flags.forecasts)
    print(f"pooled skill={total:.3f}")
    return 0


def _squares(
    *,
    answers: pathlib.Path,
    forecasts: pathlib.Path,
) -> tuple[np.ndarray, np.ndarray]:
    target = np.loadtxt(answers / "future.csv", delimiter=",", ndmin=2)
    guess = np.loadtxt(forecasts, delimiter=",", ndmin=2)
    if guess.shape != target.shape or not np.isfinite(guess).all():
        raise ValueError(f"Expected {target.shape} finite values, got {guess.shape}.")
    return ((guess - target) ** 2).sum(1), (target**2).sum(1)


def _write(path: pathlib.Path, rows: np.ndarray) -> None:
    np.savetxt(path, rows, delimiter=",", fmt="%.6g")


def _span(bounds: tuple[int, int]) -> str:
    return f"{bounds[0]} to {bounds[1]}"


class _Flags(Protocol):
    command: str
    task: pathlib.Path
    answers: pathlib.Path
    episodes: int
    seed: int
    train: int
    forecasts: pathlib.Path
    blind: bool
    part: str


if __name__ == "__main__":
    raise SystemExit(main())
