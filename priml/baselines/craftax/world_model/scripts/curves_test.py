"""Check that logged EMA curves turn back into per-update objectives and compare."""

from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Self

import math
import sys

from treekle import PlainTree, from_plain, json_loads

import pytest

from priml.baselines.craftax.world_model.scripts import curves
from priml.baselines.craftax.world_model.scripts.testing import help_text


def test_update_objectives_invert_the_debiased_ema() -> None:
    objectives = [27.2, 26.1, 30.0, 12.5, 3.25, 3.0]
    recovered = curves.update_objectives(_logged(objectives, beta=0.9), beta=0.9)
    assert list(recovered) == [1, 2, 3, 4, 5, 6]
    assert list(recovered.values()) == pytest.approx(objectives)


def test_update_objectives_reject_a_gap_or_a_late_start() -> None:
    logged = _logged([1.0, 2.0, 3.0], beta=0.9)
    with pytest.raises(ValueError, match="without a gap"):
        curves.update_objectives({1: logged[1], 3: logged[3]}, beta=0.9)
    with pytest.raises(ValueError, match="without a gap"):
        curves.update_objectives({2: logged[2], 3: logged[3]}, beta=0.9)


def test_compare_reports_signed_absolute_windowed_and_tail_differences() -> None:
    reference = dict.fromkeys(range(1, 81), 1.0)
    candidate = {step: 1.0 + (0.5 if step <= 40 else -0.25) for step in range(1, 81)}
    difference = curves.compare(reference, candidate)
    assert difference.updates == 80
    assert difference.mean_abs == pytest.approx(0.375)
    assert difference.last100_mean_abs == pytest.approx(0.375)
    assert difference.mean_signed == pytest.approx(0.125)
    assert difference.window40_signed == pytest.approx([0.5, -0.25])
    assert difference.tail50_reference == pytest.approx(1.0)
    assert difference.tail50_candidate == pytest.approx((10 * 1.5 + 40 * 0.75) / 50)


def test_compare_reads_the_updates_both_runs_logged() -> None:
    reference = {step: 2.0 * step for step in range(1, 141)}
    candidate = {step: 3.0 * step for step in range(1, 131)}
    difference = curves.compare(reference, candidate)
    assert difference.updates == 130
    assert difference.mean_signed == difference.mean_abs == 131 / 2
    assert difference.last100_mean_abs == (31 + 130) / 2
    assert difference.window40_signed == [20.5, 60.5, 100.5, 125.5]
    assert difference.tail50_reference == 2 * (81 + 130) / 2
    assert difference.tail50_candidate == 3 * (81 + 130) / 2


@pytest.mark.parametrize(
    ("flags", "project"),
    [((), "craftax-world-model"), (("--project", "team/proj"), "team/proj")],
)
def test_main_writes_the_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    flags: tuple[str, ...],
    project: str,
) -> None:
    runs = {
        "ref": _logged([5.0, 4.0, 3.0], beta=0.9),
        "cand": _logged([5.0, 4.5, 2.0], beta=0.9),
    }
    fetch = partial(_fake_loss, runs=runs, expected=project)
    monkeypatch.setattr(curves, "_logged_loss", fetch)
    output = tmp_path / "new" / "out" / "curves.json"
    argv = ["curves.py", "ref", "cand", *flags]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
    assert curves.main() == 0
    beside = output.with_name("again.json")
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(beside)])
    assert curves.main() == 0
    assert beside.read_text() == output.read_text()
    report = json_loads(output.read_text(), dict[str, object])
    assert report["reference"] == "ref"
    candidate = from_plain(
        from_plain(report["candidates"], dict[str, object])["cand"],
        dict[str, object],
    )
    assert from_plain(candidate["updates"], int) == 3
    assert from_plain(candidate["mean_signed"], float) == pytest.approx(-1 / 6)
    assert from_plain(candidate["window40_signed"], list[float]) == pytest.approx(
        [-1 / 6],
    )


def test_a_spike_recovers_when_a_later_loss_returns_near_its_baseline() -> None:
    rule = curves.SpikeRule(history=3, ratio=1.3, horizon=2, recovery=1.05)
    losses = [1.0, 1.0, 1.0, 2.0, 1.04, 1.0, 1.0, 3.0, 2.9, 2.8, 1.0]
    found = curves.spikes(range(1, 12), losses, rule=rule)
    assert [(s.step, s.recovered) for s in found] == [(4, True), (8, False), (9, True)]
    assert found[0].baseline == found[2].baseline == 1.0
    # A spike on the last logged loss has nothing after it to fail.
    assert curves.spikes([1, 2, 3, 4], [1.0, 1.0, 1.0, 2.0], rule=rule)[0].recovered


@pytest.mark.parametrize(
    ("after", "recovered"),
    [([2.5, 2.9], True), ([2.75, 2.5], True), ([2.75, 2.75, 2.5], False)],
)
def test_a_spike_recovers_at_the_rules_multiple_within_its_horizon(
    after: list[float],
    recovered: bool,
) -> None:
    rule = curves.SpikeRule(history=3, ratio=1.5, horizon=2, recovery=1.25)
    losses = [2.0, 2.0, 2.0, 3.0, 2.0, 3.5, *after]
    found = curves.spikes(range(10, 10 + len(losses)), losses, rule=rule)
    assert found == [curves.Spike(step=15, loss=3.5, baseline=2.0, recovered=recovered)]


def test_the_training_report_holds_each_series_first_last_and_extremes() -> None:
    rows: list[dict[str, PlainTree]] = [
        {"train/loss": loss, "train/grad_norm": grad}
        for loss, grad in ((4.0, 1.0), (2.0, 7.0), (2.0, 3.0), (6.0, 5.0), (3.0, 2.0))
    ]
    rule = curves.SpikeRule(history=2, ratio=1.5, horizon=2, recovery=1.0)
    report = curves.training_report(rows, rule=rule)
    assert from_plain(report["spikes"], list[curves.Spike]) == [
        curves.Spike(step=3, loss=6.0, baseline=2.0, recovered=False),
    ]
    expected = {
        "last_step": 4,
        "logged": {"grad_norm": 5, "clip_fraction": 0, "max_attention_logit": 0},
        "loss_first_last": [4.0, 3.0],
        "grad_norm_first_last_max": [1.0, 2.0, 7.0],
        "unrecovered_spikes": 1,
    }
    assert {name: report[name] for name in expected} == expected


def test_a_modality_that_held_level_did_not_decrease() -> None:
    scores: dict[str, PlainTree] = {"val/bpb": 0.5, "val/bpb/done": 0.2}
    rows = [{**scores, "val/note": "text", "lr": 0.1}] * 2
    report = curves.training_report(rows, rule=curves.SpikeRule())
    assert report["final"] == scores
    assert report["modalities"] == {
        "done": {
            "bpb_first": 0.2,
            "bpb_last": 0.2,
            "decreased": False,
            "monotone": True,
        },
    }


def test_a_modality_fell_by_its_first_and_last_evaluation() -> None:
    rows: list[dict[str, PlainTree]] = [
        {"_step": step, "val/bpb": 1.0, "val/bpb/hud": hud}
        for step, hud in enumerate((0.3, 0.1, 0.4, 0.2))
    ]
    report = curves.training_report(rows, rule=curves.SpikeRule())
    assert report["modalities"] == {
        "hud": {
            "bpb_first": 0.3,
            "bpb_last": 0.2,
            "decreased": True,
            "monotone": False,
        },
    }


def test_a_run_that_logged_nothing_reports_nothing_measured() -> None:
    report = curves.training_report([], rule=curves.SpikeRule())
    for name in (
        *("last_step", "loss_first_last", "grad_norm_first_last_max"),
        *("clip_fraction_last", "max_attention_logit_max"),
    ):
        assert report[name] is None, name
    assert (report["spikes"], report["modalities"], report["final"]) == ([], {}, {})


def test_help_shows_what_the_program_does() -> None:
    text = help_text(curves.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


def test_training_report_reads_stability_and_each_modalitys_trend() -> None:
    rows: list[dict[str, PlainTree]] = [
        {"_step": step, "train/loss": 10.0 / step, "train/grad_norm": 1.0 / step}
        for step in range(1, 31)
    ]
    rows[5]["train/max_attention_logit"] = 12.5
    rows[6]["train/clip_fraction"] = 0.5
    rows += [
        {"_step": 10, **_val(board=0.3, hud=0.2)},
        {"_step": 20, **_val(board=0.1, hud=0.25)},
        {"_step": 30, **_val(board=0.05, hud=0.15)},
    ]
    report = curves.training_report(rows, rule=curves.SpikeRule())
    assert report["loss_finite"] is True
    assert report["grad_norm_finite"] is True
    assert report["unrecovered_spikes"] == 0
    assert report["last_step"] == 30
    assert report["eval_steps"] == [10, 20, 30]
    assert report["max_attention_logit_max"] == 12.5
    assert report["clip_fraction_last"] == 0.5
    modalities = from_plain(report["modalities"], dict[str, object])
    hud = from_plain(modalities["hud"], dict[str, object])
    assert hud["decreased"] is True
    assert hud["monotone"] is False
    assert from_plain(modalities["board"], dict[str, object])["monotone"] is True
    assert from_plain(report["final"], dict[str, object])["val/bpb/board"] == 0.05
    rows[3]["train/loss"] = math.nan
    assert curves.training_report(rows, rule=curves.SpikeRule())["loss_finite"] is False


def test_timing_reads_evaluations_update_times_and_throughput() -> None:
    updates: list[dict[str, object]] = [
        {
            "_step": step,
            "train/dt": float(step),
            "train/mfu": 0.25,
            "train/tok_per_sec": 100.0 * step,
            "_runtime": 10 * step,
        }
        for step in range(1, 21)
    ]
    updates[4]["train/gpu_mem_allocated_gb"] = 90.0
    evaluations: list[dict[str, object]] = [
        {"_step": 10, "eval/time": 3.0},
        {"_step": 20, "eval/time": 5.0},
    ]
    rows = [*updates, *evaluations]
    timing = curves.timing(rows)
    assert timing["eval_seconds"] == [3.0, 5.0]
    assert timing["eval_total_seconds"] == 8.0
    assert timing["dt_median_seconds"] == 10.5
    assert timing["dt_p95_seconds"] == 20.0
    assert timing["mfu_mean"] == 0.25
    assert timing["tok_per_sec_mean"] == 1_050.0
    assert timing["gpu_mem_max_gb"] == 90.0
    assert timing["runtime_seconds"] == 200.0
    for row in updates:
        del row["train/tok_per_sec"]
    assert curves.timing(rows) == {**timing, "tok_per_sec_mean": None}
    unlogged = curves.timing(evaluations)
    assert unlogged["mfu_mean"] is unlogged["tok_per_sec_mean"] is None


def test_wandb_reads_return_every_row_and_the_logged_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: list[dict[str, object]] = [
        {"_step": 1, "train/loss": 3.0},
        {"_step": 2, "val/bpb": 0.5},
        {"_step": 3, "train/loss": 2.0},
    ]
    api = _FakeApi(rows)
    monkeypatch.setattr(curves, "wandb", _FakeWandb(api))
    assert curves.run_history("team/proj", "abc") == rows
    assert curves._logged_loss("team/proj", "abc") == {1: 3.0, 3: 2.0}
    assert api.paths == ["team/proj/abc", "team/proj/abc"]


class _FakeRun:
    """Stand in for a W&B run whose history is fixed rows."""

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows

    def scan_history(
        self,
        *,
        keys: list[str] | None = None,
        page_size: int = 1_000,
    ) -> list[dict[str, object]]:
        del page_size
        if keys is None:
            return self._rows
        return [{k: r[k] for k in keys if k in r} for r in self._rows]


class _FakeApi:
    """Stand in for ``wandb.Api``, recording each run path it opens."""

    def __init__(self, rows: list[dict[str, object]]) -> None:
        self._rows = rows
        self.paths: list[str] = []

    def __call__(self, *, timeout: int = 19) -> Self:
        del timeout
        return self

    def run(self, path: str) -> _FakeRun:
        self.paths.append(path)
        return _FakeRun(self._rows)


class _FakeWandb:
    """Stand in for the ``wandb`` module, as much as ``curves`` reads."""

    def __init__(self, api: _FakeApi) -> None:
        self.Api = api


def _val(*, board: float, hud: float) -> dict[str, PlainTree]:
    """Return one evaluation's logged ``val/`` series."""
    return {
        "val/bpb": board + hud,
        "val/bpb/board": board,
        "val/bpb/hud": hud,
        "val/bpb/action": 1.0,
        "val/bpb/reward": 0.01,
        "val/bpb/done": 0.001,
    }


def _logged(objectives: list[float], *, beta: float) -> dict[int, float]:
    """Return what the train step logs for these per-update objectives."""
    smooth = 0.0
    logged: dict[int, float] = {}
    for update, value in enumerate(objectives, start=1):
        smooth = beta * smooth + (1 - beta) * value
        logged[update] = smooth / (1 - beta**update)
    return logged


def _fake_loss(
    project: str,
    run: str,
    *,
    runs: Mapping[str, dict[int, float]],
    expected: str,
) -> dict[int, float]:
    """Stand in for the W&B fetch with fixed logged curves."""
    assert project == expected
    return runs[run]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
