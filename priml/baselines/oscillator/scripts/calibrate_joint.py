#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Check parts four to six's learnability with a privileged joint fit of each history.

The fit knows every change time, shares the hidden chain and both tones across
regimes, and fits the whole live history (the frozen outage is found from
repeated readings); ``--declared`` limits the search to the training ranges.
It reports the robust loss of the truth and of the best restart, and the best
restart's forecast skill against the zero forecast.

``--perturb`` instead continues the true state from the last live reading
under small errors in that state or in the final coefficients, and reports
each error's cost as ``1 - skill``: how much the future depends on exact
identification.
'''
# fmt: on

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast, override

import argparse

from torch import Tensor

import torch

from priml.baselines.oscillator import experiments
from priml.baselines.oscillator.chained import ChainedDynamics, ChainedShooting
from priml.baselines.oscillator.forced import (
    OBSERVED_TERMS,
    ForcedData,
    ForcedDynamics,
    ForcedShooting,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from configgle import Makeable

    from priml.baselines.oscillator.regimes import EvaluatorEpisodes


@dataclass(frozen=True, kw_only=True, slots=True)
class EpisodeCalibration:
    """One episode's fit, compared with the truth on the same readings."""

    regimes: int
    truth_loss: float
    best_loss: float
    skill: float


def calibrate(
    data: ForcedData,
    *,
    episodes: int,
    restarts: int,
    iterations: int,
    seed: int,
    near_truth: bool,
    declared: bool,
    fit_seed: int,
    lr: float,
    jitter: float,
) -> list[EpisodeCalibration]:
    """Fit each episode jointly; ``near_truth`` starts at the truth with jitter.

    Args:
      data: Generator with the declared equation form.
      episodes: Number of development episodes to fit.
      restarts: Number of independent initializations per episode.
      iterations: Number of optimizer updates per restart.
      seed: Random stream for development episodes.
      near_truth: Whether to start near the true hidden state and coefficients.
      declared: Whether to search only the generator's training ranges.
      fit_seed: Random stream for restarts and jitter.
      lr: Adam step size in unconstrained coordinates.
      jitter: Relative noise on the truth for ``near_truth`` starts.

    Returns:
      calibrations: Fit and forecast diagnostics for each episode.

    """
    steps = data.config.seq_len
    episode, coef = _recorded_sample(data, count=episodes, seed=seed)
    changed = (coef[:, 1:, :OBSERVED_TERMS] != coef[:, :-1, :OBSERVED_TERMS]).any(-1)
    regime = torch.cat((torch.zeros(episodes, 1, dtype=torch.long), changed), 1)
    regime = regime.cumsum(1)
    method = (
        ChainedShooting
        if isinstance(data.dynamics, ChainedDynamics)
        else ForcedShooting
    )
    shooting = method.Config()
    lo = torch.tensor(shooting.lower, dtype=torch.float64)
    hi = torch.tensor(shooting.upper, dtype=torch.float64)
    if declared:
        lo, hi = data.domain.bounds(data.domain.config).unbind(1)
    readings = episode.windows.media[..., 0]
    live = torch.arange(steps) <= last_live(readings)[:, None]
    y = readings.repeat_interleave(restarts, 0)
    mask = live.repeat_interleave(restarts, 0)
    reg = regime.repeat_interleave(restarts, 0)
    generator = torch.Generator().manual_seed(fit_seed)
    count = int(regime.max()) + 1
    if near_truth:
        # Coefficients are constant within a regime, so duplicate writes agree. A
        # regime index past an episode's own last regime is never rolled out, so
        # its zero start is never read.
        filled = torch.zeros(episodes, count, OBSERVED_TERMS, dtype=coef.dtype)
        filled.scatter_(
            1,
            regime[..., None].expand(-1, -1, OBSERVED_TERMS),
            coef[..., :OBSERVED_TERMS],
        )
        truth = (
            filled.repeat_interleave(restarts, 0),
            episode.after[:, OBSERVED_TERMS:].repeat_interleave(restarts, 0),
            episode.states[:, 0].repeat_interleave(restarts, 0),
        )
        obs, per, init = (
            v * (1 + jitter * torch.randn(v.shape, generator=generator, dtype=v.dtype))
            for v in truth
        )
        obs_raw = _unit(obs, lo[:OBSERVED_TERMS], hi[:OBSERVED_TERMS])
        per_raw = _unit(per, lo[OBSERVED_TERMS:], hi[OBSERVED_TERMS:])
    else:
        batch = episodes * restarts
        obs_raw = torch.logit(
            _uniform(generator, batch, count, OBSERVED_TERMS).clamp(0.02, 0.98),
        )
        per_raw = torch.logit(
            _uniform(generator, batch, len(lo) - OBSERVED_TERMS).clamp(0.02, 0.98),
        )
        init = torch.cat(
            (
                y[:, :1],
                (y[:, 2:3] - y[:, :1]) / (2 * data.dynamics.config.step_size),
                method.latent(_uniform(generator, batch, method.latent_draws)),
            ),
            1,
        )
    fit = _JointFit(
        dynamics=data.dynamics,
        obs_raw=obs_raw.requires_grad_(),
        per_raw=per_raw.requires_grad_(),
        init=init.requires_grad_(),
        lo=lo,
        hi=hi,
        regime=reg,
        steps=steps,
    )
    optimizer = torch.optim.Adam([fit.obs_raw, fit.per_raw, fit.init], lr=lr)
    for _ in range(iterations):
        optimizer.zero_grad()
        _robust(fit.rollout()[0], y, mask, scale=shooting.robust).sum().backward()
        optimizer.step()
    with torch.no_grad():
        path, state, last = fit.rollout()
        loss = _robust(path, y, mask, scale=shooting.robust).nan_to_num(torch.inf)
        loss = loss.view(episodes, restarts)
        truth_loss = _robust(
            episode.states[:, :steps, 0],
            readings,
            live,
            scale=shooting.robust,
        )
        best = torch.arange(episodes) * restarts + loss.argmin(1)
        future = data.dynamics.forecast(
            state[best],
            coefficients=last[best],
            steps=data.config.pred_len,
        )[..., 0]
        target = episode.states[:, steps:, 0]
        skill = 1 - (future - target).square().mean(1) / target.square().mean(1)
    return [
        EpisodeCalibration(
            regimes=int(regime[e].max()) + 1,
            truth_loss=float(truth_loss[e]),
            best_loss=float(loss[e].min()),
            skill=float(skill[e]),
        )
        for e in range(episodes)
    ]


@dataclass(frozen=True, kw_only=True, slots=True)
class Perturbation:
    """One episode's forecast cost, as ``1 - skill``, under each kind of error."""

    state_cost: float
    coefficient_cost: float


def perturb(
    data: ForcedData,
    *,
    episodes: int,
    seed: int,
    state_error: float,
    coefficient_error: float,
    perturb_seed: int,
    domain: Makeable[Callable[[Tensor], Tensor]] | None = None,
) -> list[Perturbation]:
    """Continue the true last live state, once with each error, and score it.

    Args:
      data: Generator with the declared equation form.
      episodes: Number of episodes to perturb.
      seed: Random stream for the episodes.
      state_error: Standard deviation of Gaussian noise added to every state
        component at the last live reading.
      coefficient_error: Standard deviation of the relative Gaussian error on
        each final-regime coefficient.
      perturb_seed: Random stream for both errors.
      domain: Coefficient sampler for the final regime, or None for training.

    Returns:
      perturbations: Each episode's cost of each error.

    """
    steps, horizon = data.config.seq_len, data.config.pred_len
    episode = data.sample(count=episodes, seed=seed, domain=domain)
    last = last_live(episode.windows.media[..., 0])
    state = episode.states[torch.arange(episodes), last]
    generator = torch.Generator().manual_seed(perturb_seed)
    noisy_state = state + state_error * torch.randn(
        state.shape,
        generator=generator,
        dtype=state.dtype,
    )
    noisy_after = episode.after * (
        1
        + coefficient_error
        * torch.randn(
            episode.after.shape,
            generator=generator,
            dtype=episode.after.dtype,
        )
    )
    rows: list[Perturbation] = []
    for e in range(episodes):
        # The rollout covers the outage, then the scored horizon.
        rollout = steps - 1 - int(last[e]) + horizon
        target = episode.states[e, steps:, 0]
        state_cost, coefficient_cost = (
            _forecast_mse(data, start=s, coefficients=c, steps=rollout, target=target)
            / float(target.square().mean())
            for s, c in ((noisy_state[e], episode.after[e]), (state[e], noisy_after[e]))
        )
        rows.append(
            Perturbation(state_cost=state_cost, coefficient_cost=coefficient_cost),
        )
    return rows


def last_live(readings: Tensor) -> Tensor:
    """Index the first reading of each row's trailing run of repeated readings.

    A frozen sensor repeats its last good value, so that index is the last live
    reading; a row without an outage ends in a run of one.

    Args:
      readings: Observed positions, one row per episode.

    Returns:
      last: Index of each row's last live reading.

    """
    return ((readings != readings[:, -1:]).flip(1).cumsum(1).flip(1) > 0).sum(1)


def main(argv: list[str] | None = None) -> int:
    """Print one line per development episode of exp051, exp053 or exp055's data.

    Args:
      argv: Arguments without the executable name, or None to read sys.argv.

    Returns:
      exit_code: Zero after printing the calibration results.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
    )
    _add_arguments(parser)
    flags = cast(_Flags, parser.parse_args(argv))
    torch.set_num_threads(1)
    parts = {
        "four": experiments.exp051,
        "five": experiments.exp053,
        "six": experiments.exp055,
    }
    cfg = parts[flags.part]()
    data = cfg.data.make()
    assert isinstance(data, ForcedData)
    if flags.perturb:
        domains = {family.name: family.domain for family in cfg.audit}
        if flags.family not in {"development", *domains}:
            parser.error(f"argument --family: unknown family {flags.family!r}")
        _print_perturbations(data, flags=flags, domain=domains.get(flags.family))
        return 0
    results = calibrate(
        data,
        episodes=flags.episodes,
        restarts=flags.restarts,
        iterations=flags.iterations,
        seed=flags.seed,
        near_truth=flags.near_truth,
        declared=flags.declared,
        fit_seed=flags.fit_seed,
        lr=flags.lr,
        jitter=flags.jitter,
    )
    for index, row in enumerate(results):
        print(
            f"episode {index}: regimes={row.regimes} truth_loss={row.truth_loss:.4f}"
            f" best_loss={row.best_loss:.4f} skill={row.skill:.3f}",
        )
    return 0


@dataclass(frozen=True, kw_only=True, slots=True)
class _JointFit:
    """Unconstrained fit tensors and the fixed schedule a rollout replays."""

    dynamics: ForcedDynamics
    obs_raw: Tensor
    per_raw: Tensor
    init: Tensor
    lo: Tensor
    hi: Tensor
    regime: Tensor
    steps: int

    def rollout(self) -> tuple[Tensor, Tensor, Tensor]:
        """Replay the history under the fitted coefficients and initial state.

        Returns:
          path: Fitted observed positions over the history.
          state: State at the last observed step.
          coefficients: Coefficients of the final regime.

        """
        n = OBSERVED_TERMS
        obs = self.lo[:n] + (self.hi[:n] - self.lo[:n]) * torch.sigmoid(self.obs_raw)
        per = self.lo[n:] + (self.hi[n:] - self.lo[n:]) * torch.sigmoid(self.per_raw)
        batch = torch.arange(len(obs))
        state, path = self.init, [self.init[:, 0]]
        for t in range(self.steps - 1):
            current = torch.cat((obs[batch, self.regime[:, t]], per), 1)
            state = self.dynamics.advance(state, current)
            path.append(state[:, 0])
        # Regimes only count up, so the highest is the one the history ends in.
        final = torch.cat((obs[batch, self.regime.max(1).values], per), 1)
        return torch.stack(path, 1), state, final


class _Flags(Protocol):
    episodes: int
    restarts: int
    iterations: int
    seed: int
    near_truth: bool
    declared: bool
    fit_seed: int
    lr: float
    jitter: float
    part: str
    perturb: bool
    family: str
    state_error: float
    coefficient_error: float


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--near-truth", action="store_true")
    parser.add_argument("--declared", action="store_true")
    parser.add_argument("--fit-seed", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--jitter", type=float, default=0.01)
    parser.add_argument("--part", choices=("four", "five", "six"), default="five")
    parser.add_argument("--perturb", action="store_true")
    parser.add_argument("--family", default="development")
    parser.add_argument("--state-error", type=float, default=0.01)
    parser.add_argument("--coefficient-error", type=float, default=0.05)


def _print_perturbations(
    data: ForcedData,
    *,
    flags: _Flags,
    domain: Makeable[Callable[[Tensor], Tensor]] | None,
) -> None:
    rows = perturb(
        data,
        episodes=flags.episodes,
        seed=flags.seed,
        domain=domain,
        state_error=flags.state_error,
        coefficient_error=flags.coefficient_error,
        perturb_seed=flags.fit_seed,
    )
    for index, row in enumerate(rows):
        print(
            f"episode {index}: state_cost={row.state_cost:.4f}"
            f" coefficient_cost={row.coefficient_cost:.4f}",
        )
    print(
        f"max: state_cost={max(r.state_cost for r in rows):.4f}"
        f" coefficient_cost={max(r.coefficient_cost for r in rows):.4f}",
    )


def _recorded_sample(
    data: ForcedData,
    *,
    count: int,
    seed: int,
) -> tuple[EvaluatorEpisodes, Tensor]:
    """Sample episodes and the coefficients each step used; none change after the history."""
    config = data.dynamics.config
    assert isinstance(config, ForcedDynamics.Config)
    recorder = (
        _ChainedRecording if isinstance(data.dynamics, ChainedDynamics) else _Recording
    )(config)
    recording = copy(data)
    recording.dynamics = recorder
    episode = recording.sample(count=count, seed=seed)
    return episode, torch.stack(recorder.used, 1)


def _forecast_mse(
    data: ForcedData,
    *,
    start: Tensor,
    coefficients: Tensor,
    steps: int,
    target: Tensor,
) -> float:
    """Mean squared error of the rollout's last ``len(target)`` positions."""
    path = data.dynamics.forecast(
        start[None],
        coefficients=coefficients[None],
        steps=steps,
    )
    return float((path[0, -len(target) :, 0] - target).square().mean())


def _uniform(generator: torch.Generator, *shape: int) -> Tensor:
    return torch.rand(*shape, generator=generator, dtype=torch.float64)


def _unit(v: Tensor, a: Tensor, b: Tensor) -> Tensor:
    # A fixed term (equal bounds) maps to any logit; clamp keeps it finite.
    width = (b - a).clamp_min(1e-12)
    return torch.logit(((v - a) / width).clamp(1e-4, 1 - 1e-4))


def _robust(path: Tensor, target: Tensor, weight: Tensor, *, scale: float) -> Tensor:
    """Weighted mean Cauchy loss over each row's live readings."""
    error = (path - target).div(scale).square().log1p()
    return (error * weight).sum(1) / weight.sum(1)


class _Recording(ForcedDynamics):
    """Log each step's coefficients; only this evaluator-side check reads them."""

    def __init__(self, config: ForcedDynamics.Config) -> None:
        super().__init__(config)
        self.used: list[Tensor] = []

    @override
    def advance(self, state: Tensor, coefficients: Tensor) -> Tensor:
        self.used.append(coefficients)
        return super().advance(state, coefficients)


class _ChainedRecording(_Recording, ChainedDynamics):
    """The same log over the chained dynamics."""


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
