"""Check system-level uncertainty, paired comparisons, and failure accounting."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, cast

import pytest
import torch

from priml.baselines.oscillator.summary import BenchmarkSummary


if TYPE_CHECKING:
    from priml.baselines.oscillator.benchmark import BenchmarkRun
    from priml.baselines.oscillator.summary import RunSpec


def summary_inputs() -> tuple[list[BenchmarkRun], dict[str, RunSpec]]:
    """Keep unequal family sizes, paired methods, seeds and nested budgets."""
    records: list[BenchmarkRun] = []
    expected: dict[str, RunSpec] = {}
    for budget, train, validation in (("small", 4, 5), ("large", 8, 10)):
        for system in ("cubic-000", "cubic-001", "sine-000"):
            for method, seeds in (("dlinear", (11, 12)), ("zero", (11,))):
                for seed in seeds:
                    run_id = f"{system}--{budget}--{method}--{seed}"
                    family = system.split("-")[0]
                    expected[run_id] = {
                        "method": method,
                        "system_id": system,
                        "family": family,
                        "model_seed": seed,
                        "access": "adapted",
                        "budget": budget,
                        "experiment": "test",
                        "train": train,
                        "validation": validation,
                        "cheap": 11,
                        "timesteps": 9,
                    }
                    records.append(
                        {
                            "run_id": run_id,
                            "family": family,
                            "system_id": system,
                            "budget": budget,
                            "method": method,
                            "access": "adapted",
                            "model_seed": seed,
                            "elapsed_seconds": 0.25,
                            "status": "complete",
                            "error": None,
                            "result": {
                                "experiment": "test",
                                "seed": seed,
                                "reference_fit_trajectories": train,
                                "reference_validation_trajectories": validation,
                                "reference_budget": train + validation,
                                "cheap_training_trajectories": 11,
                                "timesteps_per_query": 9,
                                "training": {
                                    "updates": 0,
                                    "best_update": 0,
                                    "pretrain_updates": 0,
                                },
                                "scores": {
                                    split: {
                                        name: {
                                            "mse": 2.0,
                                            "mae": 1.0,
                                            "scaled_mse": 0.5,
                                        }
                                        for name in (
                                            "method",
                                            "cheap_simulator",
                                            "last_value",
                                        )
                                    }
                                    for split in ("familiar", "shifted")
                                },
                            },
                        },
                    )
    return records, expected


@pytest.mark.parametrize("invalid", ["resamples", "confidence"])
def test_summary_rejects_invalid_bootstrap_settings(invalid: str) -> None:
    cfg = BenchmarkSummary.Config()
    if invalid == "resamples":
        cfg.resamples = 0
    else:
        cfg.confidence = 1
    with pytest.raises(ValueError, match="Bootstrap"):
        cfg.make()


@pytest.mark.parametrize("baseline", ["dlinear", "zero"])
def test_summary_averages_seeds_before_equal_weighting_families(baseline: str) -> None:
    summary_model = BenchmarkSummary.Config(resamples=20).make()
    records, expected = summary_inputs()
    for record in records:
        assert record["result"] is not None
        value = 2.0 if record["family"] == "cubic" else 8.0
        if record["method"] == "zero":
            value -= 1
        for scores in record["result"]["scores"].values():
            scores["method"]["scaled_mse"] = value
    summary = summary_model.summarize(records, expected=expected, baseline=baseline)
    base = summary[0]
    other = summary[1]
    assert base["scaled_mse"] == 5.0
    assert base["independent_systems"] == 3
    assert base["attempted_runs"] == 6
    assert base["scaled_mse_interval"] == [5.0, 5.0]
    assert other["scaled_mse"] == 4.0
    assert all(row["baseline"] == baseline for row in summary)
    difference = -1.0 if baseline == "dlinear" else 0.0
    assert other["paired_difference"] == difference
    assert other["paired_difference_interval"] == [difference, difference]
    assert base["paired_difference"] == (0.0 if baseline == "dlinear" else 1.0)
    assert base["worst_system_scaled_mse"] == 8.0
    assert (
        summary_model.summarize(records, expected=expected, baseline=baseline)
        == summary
    )


def test_summary_reports_each_budget_split_and_method_once() -> None:
    records, expected = summary_inputs()
    summary_model = BenchmarkSummary.Config(resamples=2).make()
    summary = summary_model.summarize(records, expected=expected, baseline="dlinear")
    assert [(row["budget"], row["split"], row["method"]) for row in summary] == [
        (budget, split, method)
        for budget in ("small", "large")
        for split in ("familiar", "shifted")
        for method in ("dlinear", "zero")
    ]


def test_each_system_and_split_may_have_its_own_controls() -> None:
    records, expected = summary_inputs()
    for record in records:
        assert record["result"] is not None
        for split, scores in record["result"]["scores"].items():
            scores["last_value"]["mse"] = len(split) + ord(record["system_id"][-1])
    summary_model = BenchmarkSummary.Config(resamples=2).make()
    assert summary_model.summarize(records, expected=expected, baseline="dlinear")


def test_a_row_averages_seeds_then_systems_then_families() -> None:
    records, expected = summary_inputs()
    errors = {"cubic-000": 1.0, "cubic-001": 3.0, "sine-000": 6.0}
    for record in records:
        assert record["result"] is not None
        value = errors[record["system_id"]]
        if record["method"] == "zero":
            value = 2 * value + 1
        else:
            value += 0.5 if record["model_seed"] == 11 else -0.5
        record["result"]["scores"]["shifted"]["method"]["scaled_mse"] = value
    summary_model = BenchmarkSummary.Config(resamples=2).make()
    row = summary_model.summarize(records, expected=expected, baseline="dlinear")[-1]
    del row["scaled_mse_interval"], row["paired_difference_interval"]
    assert row == {
        "budget": "large",
        "reference_budget": 18,
        "split": "shifted",
        "method": "zero",
        "baseline": "dlinear",
        "access": "adapted",
        "attempted_runs": 3,
        "failed_runs": 0,
        "independent_systems": 3,
        "scaled_mse": ((3.0 + 7.0) / 2 + 13.0) / 2,
        "paired_difference": ((2.0 + 4.0) / 2 + 7.0) / 2,
        "family_scaled_mse": {"cubic": 5.0, "sine": 13.0},
        "worst_system_scaled_mse": 13.0,
        "elapsed_seconds": 0.75,
    }


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [(0.95, [(1 + 3) / 2, (3 + 3) / 2]), (0.4, [(2 + 3) / 2, (2 + 3) / 2])],
)
def test_intervals_cover_the_resampled_systems_of_each_family(
    confidence: float,
    expected: list[float],
) -> None:
    records, specs = summary_inputs()
    for record in records:
        assert record["result"] is not None
        errors = {"cubic-000": 1.0, "cubic-001": 3.0, "sine-000": 3.0}
        for scores in record["result"]["scores"].values():
            scores["method"]["scaled_mse"] = errors[record["system_id"]]
    cfg = BenchmarkSummary.Config(resamples=400, confidence=confidence)
    before = torch.get_rng_state()
    row, *_ = cfg.make().summarize(records, expected=specs, baseline="zero")
    assert torch.equal(torch.get_rng_state(), before)
    assert row["scaled_mse_interval"] == expected
    assert row["paired_difference_interval"] == [0.0, 0.0]


@pytest.mark.parametrize("confidence", [0.0, float("nan")])
def test_confidence_must_lie_strictly_inside_the_unit_interval(
    confidence: float,
) -> None:
    with pytest.raises(ValueError, match="Bootstrap"):
        BenchmarkSummary.Config(confidence=confidence).make()


def test_one_resample_and_instant_perfect_runs_are_summarized() -> None:
    records, expected = summary_inputs()
    for record in records:
        record["elapsed_seconds"] = 0.0
        assert record["result"] is not None
        for scores in record["result"]["scores"].values():
            for score in scores.values():
                score.update(mse=0.0, mae=0.0, scaled_mse=0.0)
            scores["method"]["scaled_mse"] = 0.1
    summary_model = BenchmarkSummary.Config(resamples=1).make()
    row, *_ = summary_model.summarize(records, expected=expected, baseline="dlinear")
    assert row["scaled_mse"] == pytest.approx(0.1, rel=1e-15)
    assert (row["paired_difference"], row["elapsed_seconds"]) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("method", "zero"),
        ("system_id", "cubic-001"),
        ("family", "sine"),
        ("model_seed", 12),
        ("access", "zero-shot"),
        ("budget", "large"),
    ],
)
def test_every_identity_field_must_match_the_planned_run(
    field: str,
    value: object,
) -> None:
    records, expected = summary_inputs()
    row = cast("dict[str, object]", records[0])
    assert row[field] != value
    row[field] = value
    with pytest.raises(ValueError, match="identity"):
        BenchmarkSummary.Config(resamples=2).make().summarize(
            records,
            expected=expected,
            baseline="dlinear",
        )


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("seed", "seed or reference budget"),
        ("reference_fit_trajectories", "seed or reference budget"),
        ("reference_validation_trajectories", "seed or reference budget"),
        ("reference_budget", "data budget or geometry"),
        ("cheap_training_trajectories", "data budget or geometry"),
        ("timesteps_per_query", "data budget or geometry"),
    ],
)
def test_every_reported_count_must_match_the_protocol(field: str, message: str) -> None:
    records, expected = summary_inputs()
    result = cast("dict[str, int]", records[-1]["result"])
    result[field] += 1
    with pytest.raises(ValueError, match=message):
        BenchmarkSummary.Config(resamples=2).make().summarize(
            records,
            expected=expected,
            baseline="dlinear",
        )


@pytest.mark.parametrize("score", ["mse", "mae", "scaled_mse"])
@pytest.mark.parametrize("value", [-0.5, float("nan")])
def test_every_error_must_be_finite_and_nonnegative(score: str, value: float) -> None:
    records, expected = summary_inputs()
    result = records[-1]["result"]
    assert result is not None
    cast("dict[str, float]", result["scores"]["shifted"]["last_value"])[score] = value
    with pytest.raises(ValueError, match="finite nonnegative errors"):
        BenchmarkSummary.Config(resamples=2).make().summarize(
            records,
            expected=expected,
            baseline="dlinear",
        )


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("experiment", "protocol"),
        ("complete_with_error", "complete run"),
        ("failed_with_result", "failed run"),
        ("unknown_status", "failed run"),
        ("negative_elapsed", "Elapsed"),
    ],
)
def test_status_and_evidence_must_agree(bad: str, message: str) -> None:
    records, expected = summary_inputs()
    row = records[0]
    if bad == "experiment":
        assert row["result"] is not None
        row["result"]["experiment"] = "other"
    elif bad == "complete_with_error":
        row["error"] = "Late failure"
    elif bad == "failed_with_result":
        row.update(status="failed", error="Nonfinite forecast")
    elif bad == "unknown_status":
        row.update(status="running", result=None, error="Unfinished")
    else:
        row["elapsed_seconds"] = -0.25
    with pytest.raises(ValueError, match=message):
        BenchmarkSummary.Config(resamples=2).make().summarize(
            records,
            expected=expected,
            baseline="dlinear",
        )


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "duplicate",
        "foreign",
        "identity",
        "budget",
        "nonfinite",
        "empty",
        "failed_without_error",
    ],
)
def test_incomplete_or_malformed_results_are_rejected(bad: str) -> None:
    records, expected = summary_inputs()
    summary_model = BenchmarkSummary.Config(resamples=20).make()
    row = records[0]
    if bad == "missing":
        records.clear()
    elif bad == "duplicate":
        records.append(deepcopy(row))
    elif bad == "foreign":
        row["run_id"] = "foreign"
    elif bad == "identity":
        row["method"] = "foreign"
    elif bad == "budget":
        assert row["result"] is not None
        row["result"]["reference_fit_trajectories"] += 1
    elif bad == "nonfinite":
        assert row["result"] is not None
        row["result"]["scores"]["familiar"]["method"]["mse"] = float("inf")
    elif bad == "empty":
        row["result"] = None
    else:
        row["status"] = "failed"
        row["result"] = None
    with pytest.raises(
        ValueError,
        match=r"planned run|identity|budget|finite|complete run|failed run",
    ):
        summary_model.summarize(records, expected=expected, baseline="dlinear")


def test_a_failed_model_gets_no_finite_average() -> None:
    records, expected = summary_inputs()
    summary_model = BenchmarkSummary.Config(resamples=20).make()
    first = records[0]
    first["status"] = "failed"
    first["result"] = None
    first["error"] = "Nonfinite forecast"
    summary = summary_model.summarize(records, expected=expected, baseline="dlinear")
    assert summary[0]["failed_runs"] == 1
    assert summary[0]["scaled_mse"] is None
    assert summary[1]["paired_difference"] is None


@pytest.mark.parametrize(
    "bad",
    ["controls", "missing_control", "split", "budget", "geometry", "elapsed"],
)
def test_summary_rejects_unpaired_controls_and_inconsistent_accounting(
    bad: str,
) -> None:
    records, expected = summary_inputs()
    summary_model = BenchmarkSummary.Config(resamples=20).make()
    row = records[1]
    assert row["result"] is not None
    if bad == "controls":
        row["result"]["scores"]["familiar"]["cheap_simulator"]["mse"] += 1
    elif bad == "missing_control":
        row["result"]["scores"]["familiar"].pop("last_value")
    elif bad == "split":
        row["result"]["scores"].pop("shifted")
    elif bad == "budget":
        row["result"]["reference_budget"] += 1
    elif bad == "geometry":
        row["result"]["timesteps_per_query"] += 1
    else:
        row["elapsed_seconds"] = float("nan")
    with pytest.raises(ValueError, match=r"controls|splits|budget|geometry|Elapsed"):
        summary_model.summarize(records, expected=expected, baseline="dlinear")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
