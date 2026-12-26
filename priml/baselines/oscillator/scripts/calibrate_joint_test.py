"""Check the privileged joint calibration on a tiny, clean configuration."""

from typing import cast
from unittest.mock import Mock

import math
import runpy
import sys

import pytest
import torch

from priml.baselines.oscillator import experiments
from priml.baselines.oscillator.chained import ChainedData, StuckSensor
from priml.baselines.oscillator.forced import ForcedData, GlitchySensor
from priml.baselines.oscillator.scripts import calibrate_joint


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


def _calibrate(
    data: ForcedData,
    *,
    iterations: int,
    near_truth: bool,
    declared: bool,
    episodes: int = 3,
    restarts: int = 2,
    lr: float = 0.03,
    jitter: float = 0.01,
) -> list[tuple[int, float, float, float]]:
    rows = calibrate_joint.calibrate(
        data,
        episodes=episodes,
        restarts=restarts,
        iterations=iterations,
        seed=3,
        near_truth=near_truth,
        declared=declared,
        fit_seed=5,
        lr=lr,
        jitter=jitter,
    )
    return [(r.regimes, r.truth_loss, r.best_loss, r.skill) for r in rows]


# Recorded from this implementation. They pin the whole fit: regime count,
# restart draws, jitter, bounds, rollout, robust loss and skill. Relative 1e-9
# absorbs the last-bit libm differences between hosts; no mutant moves less.
@pytest.mark.parametrize(
    ("part", "near_truth", "declared", "iterations", "expected"),
    [
        (
            "five",
            False,
            False,
            3,
            [
                (4, 0.0007649558525223127, 4.217078861892064, -6.463312232219453),
                (4, 0.0006322874483770025, 2.3232425900547446, 0.9491416087044686),
                (3, 0.0007844096825934282, 0.9400393641176529, 0.6187559632081199),
                (4, 0.00065631674489857, 1.8731627513127447, -0.16315011554151937),
                (4, 0.0009296642927867929, 0.3720518246806446, 0.9126836042409291),
                (5, 0.0010568230039904867, 1.7023849768397248, -0.9095036906423946),
                (4, 0.0006407411778832396, 1.8577536449533703, 0.8385564219226794),
                (3, 0.0008478245844172031, 0.398224672351051, 0.6850548985588341),
                (4, 0.000735298116058399, 3.17505264057378, -1.1105064598143457),
                (4, 0.0008804358638366759, 1.6936554477207915, 0.9343869451362893),
                (4, 0.0007783070175984844, 2.2445510965561133, 0.5028232608830595),
                (3, 0.0007058532525291311, 2.9294669729414666, -0.9434860408551657),
            ],
        ),
        (
            "five",
            True,
            True,
            1,
            [
                (4, 0.0007649558525223127, 0.09847861384632736, 0.9735348614425217),
                (4, 0.0006322874483770025, 0.13553483147432446, 0.9761839943236195),
                (3, 0.0007844096825934282, 0.07759501740378458, 0.9922200503086204),
            ],
        ),
        (
            "four",
            True,
            False,
            1,
            [
                (3, 0.0006384779247146921, 0.18287994031626723, 0.9993743332400558),
                (2, 0.0006501874382885711, 0.4943098881001245, 0.9957483809276299),
                (4, 0.0007863398032156949, 0.38543983651550184, 0.8961580065063653),
            ],
        ),
    ],
    ids=["random", "near-declared", "part-four-near"],
)
def test_calibration_reproduces_its_recorded_fits(
    *,
    part: str,
    near_truth: bool,
    declared: bool,
    iterations: int,
    expected: list[tuple[int, float, float, float]],
) -> None:
    data = tiny() if part == "five" else _tiny_forced()
    rows = _calibrate(
        data,
        iterations=iterations,
        near_truth=near_truth,
        declared=declared,
        # One restart, so every start is scored; twelve episodes, so some draws
        # that a rollout reads land past each 0.02/0.98 clamp.
        episodes=3 if near_truth else 12,
        restarts=2 if near_truth else 1,
    )
    assert [r[0] for r in rows] == [e[0] for e in expected]
    assert [r[1:] for r in rows] == [pytest.approx(e[1:], rel=1e-9) for e in expected]


def test_a_start_jittered_past_its_bounds_stays_finite() -> None:
    rows = _calibrate(tiny(), iterations=0, near_truth=True, declared=True, jitter=1.0)
    assert all(math.isfinite(best_loss) for _, _, best_loss, _ in rows)


def test_a_diverged_fit_scores_the_worst_loss_not_zero() -> None:
    rows = _calibrate(tiny(), iterations=2, near_truth=False, declared=False, lr=1e6)
    assert [best_loss for _, _, best_loss, _ in rows] == [math.inf] * 3


def test_main_prints_each_episode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = tiny()

    def make(_: object) -> ChainedData:
        return data

    monkeypatch.setattr(ChainedData.Config, "make", make)
    flags = ["--episodes", "2", "--restarts", "1", "--iterations", "1"]
    assert calibrate_joint.main(flags) == 0
    assert capsys.readouterr().out.count("episode ") == 2


def test_calibration_leaves_the_generator_unchanged() -> None:
    data = tiny()
    dynamics = data.dynamics
    before = data.sample(count=2, seed=3).states
    _calibrate(data, iterations=0, near_truth=False, declared=False)
    assert data.dynamics is dynamics
    assert data.sample(count=2, seed=3).states.equal(before)


def _tiny_forced() -> ForcedData:
    cfg = ForcedData.Config(
        seq_len=48,
        pred_len=8,
        recent_steps=(12, 14),
        segment_steps=(8, 10),
    )
    cfg.observation = GlitchySensor.Config(noise=(0, 0), spike_rate=0)
    cfg.dynamics.substeps = 1
    return cfg.make()


def test_last_live_reading_precedes_the_frozen_outage() -> None:
    clean = tiny()
    episode = clean.sample(count=3, seed=3)
    outage = 47 - calibrate_joint.last_live(episode.windows.media[..., 0])
    assert set(outage.tolist()) == {2, 3}
    assert torch.equal(
        episode.windows.media[:, -1, 0],
        episode.windows.media[torch.arange(3), 47 - outage, 0],
    )
    readings = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.4, 0.5]])
    assert calibrate_joint.last_live(readings).tolist() == [2, 2]


@pytest.mark.parametrize("part", ["four", "five"])
def test_exact_state_and_coefficients_continue_without_cost(part: str) -> None:
    data = tiny() if part == "five" else _tiny_forced()
    rows = calibrate_joint.perturb(
        data,
        episodes=3,
        seed=3,
        state_error=0.0,
        coefficient_error=0.0,
        perturb_seed=5,
    )
    assert [(r.state_cost, r.coefficient_cost) for r in rows] == [(0.0, 0.0)] * 3


@pytest.mark.parametrize("audit", [False, True], ids=["training", "audit"])
def test_perturbation_scores_one_minus_skill_from_the_last_live_state(
    *,
    audit: bool,
) -> None:
    data = tiny()
    domain = experiments.exp053().audit[0].domain if audit else None
    episode = data.sample(count=3, seed=3, domain=domain)
    rows = calibrate_joint.perturb(
        data,
        episodes=3,
        seed=3,
        state_error=0.01,
        coefficient_error=0.05,
        perturb_seed=11,
        domain=domain,
    )
    generator = torch.Generator().manual_seed(11)
    state_noise = 0.01 * torch.randn(
        episode.states[:, 47].shape,
        generator=generator,
        dtype=torch.float64,
    )
    scale = 1 + 0.05 * torch.randn(
        episode.after.shape,
        generator=generator,
        dtype=torch.float64,
    )
    last = calibrate_joint.last_live(episode.windows.media[..., 0])
    for e, start in enumerate(int(i) for i in last):
        target = episode.states[e, 48:, 0]
        for cost, state, coefficients in (
            (rows[e].state_cost, state_noise[e], episode.after[e]),
            (rows[e].coefficient_cost, 0.0, episode.after[e] * scale[e]),
        ):
            future = data.dynamics.forecast(
                episode.states[e : e + 1, start] + state,
                coefficients=coefficients[None],
                steps=55 - start,
            )[0, -8:, 0]
            assert cost == float(
                (future - target).square().mean() / target.square().mean(),
            )


def test_main_perturbs_the_named_family(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    perturb = Mock(
        return_value=[calibrate_joint.Perturbation(state_cost=0.5, coefficient_cost=2)],
    )
    monkeypatch.setattr(calibrate_joint, "perturb", perturb)
    flags = ["--perturb", "--family", "chaotic_well", "--episodes", "1"]
    assert calibrate_joint.main(flags) == 0
    assert capsys.readouterr().out == (
        "episode 0: state_cost=0.5000 coefficient_cost=2.0000\n"
        "max: state_cost=0.5000 coefficient_cost=2.0000\n"
    )
    family = experiments.exp053().audit[0]
    assert family.name == "chaotic_well"
    assert isinstance(perturb.call_args.args[0], ChainedData)
    assert perturb.call_args.kwargs == {
        "episodes": 1,
        "seed": 777,
        "domain": family.domain,
        "state_error": 0.01,
        "coefficient_error": 0.05,
        "perturb_seed": 5,
    }
    flags = ["--perturb", "--state-error", "0.2", "--coefficient-error", "0.3"]
    assert calibrate_joint.main(flags) == 0
    assert perturb.call_args.kwargs["domain"] is None
    assert perturb.call_args.kwargs["state_error"] == 0.2
    assert perturb.call_args.kwargs["coefficient_error"] == 0.3
    with pytest.raises(SystemExit, match="2"):
        calibrate_joint.main(["--perturb", "--family", "unknown"])


def test_main_forwards_defaults_and_explicit_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calibrate = Mock(return_value=[])
    monkeypatch.setattr(calibrate_joint, "calibrate", calibrate)
    threads: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", threads.append)
    assert calibrate_joint.main([]) == 0
    assert threads == [1]
    assert isinstance(calibrate.call_args.args[0], ChainedData)
    assert calibrate.call_args.kwargs == {
        "episodes": 8,
        "restarts": 8,
        "iterations": 1500,
        "seed": 777,
        "near_truth": False,
        "declared": False,
        "fit_seed": 5,
        "lr": 0.03,
        "jitter": 0.01,
    }

    flags = [
        "--part",
        "four",
        "--episodes",
        "3",
        "--restarts",
        "2",
        "--iterations",
        "0",
        "--seed",
        "19",
        "--near-truth",
        "--declared",
        "--fit-seed",
        "23",
        "--lr",
        "0.5",
        "--jitter",
        "0.25",
    ]
    assert calibrate_joint.main(flags) == 0
    assert isinstance(calibrate.call_args.args[0], ForcedData)
    assert calibrate.call_args.kwargs == {
        "episodes": 3,
        "restarts": 2,
        "iterations": 0,
        "seed": 19,
        "near_truth": True,
        "declared": True,
        "fit_seed": 23,
        "lr": 0.5,
        "jitter": 0.25,
    }
    for part, outage in (("five", (16, 24)), ("six", (24, 32))):
        assert calibrate_joint.main(["--part", part]) == 0
        data = cast(object, calibrate.call_args.args[0])
        assert isinstance(data, ChainedData)
        assert data.outage == outage
    for option in (
        "--episodes",
        "--restarts",
        "--iterations",
        "--seed",
        "--fit-seed",
        "--lr",
        "--jitter",
        "--part",
        "--state-error",
        "--coefficient-error",
    ):
        with pytest.raises(SystemExit, match="2"):
            calibrate_joint.main([option, "invalid"])


def test_running_the_file_prints_help_without_the_shell_preamble(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["calibrate_joint.py", "--help"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_path(calibrate_joint.__file__, run_name="__main__")
    assert raised.value.code == 0
    out = capsys.readouterr().out
    assert "Check parts four to six's learnability" in out
    assert "exec uv" not in out


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
