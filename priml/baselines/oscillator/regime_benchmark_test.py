"""Check declared attempts, paired scoring, and retained audit evidence."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TypedDict, cast
from unittest import mock

import hashlib
import inspect
import json
import math
import platform

from configgle import Makeable, PartialConfig
from treekle import ReadError, json_loads

import pytest
import torch

from priml.baselines.oscillator.adaptation import (
    LastObservation,
    ObservedGeometry,
    ObservedNeuralForecast,
)
from priml.baselines.oscillator.hidden import HiddenData, HiddenDomain
from priml.baselines.oscillator.regime_benchmark import (
    EpisodeScores,
    ObservedRecipe,
    RegimeBenchmark,
    RegimeCampaign,
    RegimeFamily,
    RegimeReport,
    RegimeRun,
)
from priml.baselines.oscillator.regimes import (
    DynamicsDomain,
    EvaluatorEpisodes,
    Observation,
    ObservedWindows,
    PositionObservation,
    RegimeData,
    RegimeDynamics,
)
from priml.testing.golden import assert_pprint_golden


class _Evidence(TypedDict):
    runs: list[RegimeRun]
    summary: list[dict[str, object]]
    comparisons: list[dict[str, object]]


def _small_study() -> RegimeBenchmark.Config:
    cfg = RegimeBenchmark.Config()
    cfg.experiment_name = "small"
    cfg.data.seq_len, cfg.data.pred_len = 11, 5
    cfg.train_episodes, cfg.validation_episodes, cfg.scoring_episodes = 7, 3, 7
    cfg.development[0].episodes = 3
    cfg.resamples = 11
    cfg.recipes[0].method = LastObservation.Config()
    cfg.recipes[0].seeds = [13, 17]
    return cfg


def _records(cfg: RegimeBenchmark.Config) -> list[RegimeRun]:
    return [
        RegimeRun(
            run_id=f"{r.name}--{seed}",
            method=r.name,
            seed=seed,
            status="complete",
            error=None,
            fit={},
            elapsed_seconds=0.1,
            families={
                f.name: EpisodeScores(
                    scaled_mse=[float(i + 1) for i in range(f.episodes)],
                    horizon_scaled_mse=[2.0] * cfg.data.pred_len,
                    zero_scaled_mse=[4.0] * f.episodes,
                )
                for f in cfg.development
            },
        )
        for r in cfg.recipes
        for seed in r.seeds
    ]


def test_config_golden_pins_defaults(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="regime_benchmark",
        config=RegimeBenchmark.Config(),
    )


def test_run_preserves_rng_and_threads_and_resume_keeps_evidence(
    tmp_path: Path,
) -> None:
    cfg = _small_study()
    state = torch.get_rng_state().clone()
    threads = torch.get_num_threads()
    study = cfg.make()
    first = study.run(tmp_path / "run")
    assert torch.equal(state, torch.get_rng_state())
    assert torch.get_num_threads() == threads
    with mock.patch.object(LastObservation, "fit", side_effect=AssertionError("refit")):
        second = study.run(tmp_path / "run", resume=True)
    assert first == second
    assert first["version"] == cfg.version
    records = cast(
        "_Evidence",
        json.loads((tmp_path / "run" / "results.json").read_text()),
    )["runs"]
    assert len(records) == 2
    assert (tmp_path / "run" / "protocol.txt").is_file()
    with pytest.raises(FileExistsError):
        study.run(tmp_path / "run")


def test_each_fit_sees_both_splits_the_declared_threads_and_its_own_seed(
    tmp_path: Path,
) -> None:
    cfg = _small_study()
    cfg.threads = 2
    seen: list[tuple[int, int, float, int, int]] = []
    record = partial(_record_fit, seen=seen)
    with (
        mock.patch.object(LastObservation, "fit", side_effect=record),
        pytest.raises(RuntimeError, match="failed"),
    ):
        cfg.make().run(tmp_path / "run")
    assert seen == [(7, 3, 0.05, 2, 13), (7, 3, 0.05, 2, 17)]


def _record_fit(
    train: ObservedWindows,
    *,
    validation: ObservedWindows,
    dynamics: RegimeDynamics,
    seen: list[tuple[int, int, float, int, int]],
) -> dict[str, int | float]:
    seen.append(
        (
            len(train.media),
            len(validation.media),
            dynamics.config.step_size,
            torch.get_num_threads(),
            torch.initial_seed(),
        ),
    )
    return {}


def test_a_run_saves_its_report_protocol_and_provenance(tmp_path: Path) -> None:
    study = _small_study().make()
    directory = tmp_path / "nested" / "run"
    report = study.run(directory)
    assert json_loads((directory / "results.json").read_text(), RegimeReport) == report
    protocol = study.config.pformat(hide_default_values=False)
    assert (directory / "protocol.txt").read_text().rstrip() == protocol
    manifest = report["manifest"]
    sources = cast("dict[str, str]", manifest.pop("source_sha256"))
    assert manifest == {
        "config_sha256": hashlib.sha256(protocol.encode()).hexdigest(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": 1,
    }
    source = Path(inspect.getfile(RegimeBenchmark)).read_bytes()
    assert sources["priml/baselines/oscillator/regime_benchmark.py"] == (
        hashlib.sha256(source).hexdigest()
    )
    assert (report["experiment"], report["phase"]) == ("small", "development")
    assert (report["train_episodes"], report["validation_episodes"]) == (7, 3)


def test_recorded_attempts_match_an_independent_evaluation(tmp_path: Path) -> None:
    cfg = _small_study()
    cfg.scoring_episodes = 5
    study = cfg.make()
    report = study.run(tmp_path / "run")
    data = cfg.data.make()
    train = data.sample(count=7, seed=cfg.train_seed)
    scale = train.states[:5, 0, 0].std(correction=0)
    assert report["scoring_variance"] == float(scale.square())
    method = LastObservation.Config().make()
    fit = method.fit(train.windows, validation=train.windows, dynamics=data.dynamics)
    families = study.evaluate(method, data=data, scale=scale)
    for run, seed in zip(report["runs"], (13, 17), strict=True):
        assert 0 < run["elapsed_seconds"] < 60
        assert run == {
            "run_id": f"dlinear--{seed}",
            "method": "dlinear",
            "seed": seed,
            "status": "complete",
            "error": None,
            "fit": fit,
            "families": families,
            "elapsed_seconds": run["elapsed_seconds"],
        }


def test_resume_fits_only_the_missing_attempts(tmp_path: Path) -> None:
    study = _small_study().make()
    study.run(tmp_path / "run")
    kept = tmp_path / "run" / "dlinear--13.json"
    before = kept.read_bytes()
    (tmp_path / "run" / "dlinear--17.json").unlink()
    with mock.patch.object(
        LastObservation,
        "fit",
        autospec=True,
        side_effect=LastObservation.fit,
    ) as fit:
        report = study.run(tmp_path / "run", resume=True)
    assert fit.call_count == 1
    assert kept.read_bytes() == before
    assert [run["seed"] for run in report["runs"]] == [13, 17]


def test_changed_manifest_and_unplanned_attempts_cannot_resume(tmp_path: Path) -> None:
    cfg = _small_study()
    cfg.make().run(tmp_path / "run")
    changed = cfg.copy_tree()
    changed.train_seed += 1
    with pytest.raises(ValueError, match="Cannot resume changed"):
        changed.make().run(tmp_path / "run", resume=True)
    manifest_path = tmp_path / "run" / "manifest.json"
    original = manifest_path.read_text()
    manifest = cast("dict[str, object]", json.loads(original))
    manifest["python"] = "other"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="environment"):
        cfg.make().run(tmp_path / "run", resume=True)
    manifest_path.write_text(original)
    (tmp_path / "run" / "unknown--13.json").write_text("{}")
    with pytest.raises(ValueError, match="unplanned"):
        cfg.make().run(tmp_path / "run", resume=True)


def test_wrong_retained_identity_cannot_resume(tmp_path: Path) -> None:
    cfg = _small_study()
    cfg.make().run(tmp_path / "run")
    path = tmp_path / "run" / "dlinear--13.json"
    record = json_loads(path.read_text(), RegimeRun)
    record["run_id"] = "other--13"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity"):
        cfg.make().run(tmp_path / "run", resume=True)


def test_a_truncated_retained_record_cannot_resume(tmp_path: Path) -> None:
    study = _small_study().make()
    study.run(tmp_path / "run")
    path = tmp_path / "run" / "dlinear--13.json"
    path.write_text('{"run_id": "dlinear--13"}')
    with pytest.raises(ReadError, match="method"):
        study.run(tmp_path / "run", resume=True)


def test_failed_attempt_is_retained_and_never_gets_a_finite_score(
    tmp_path: Path,
) -> None:
    cfg = _small_study()
    cfg.comparisons = [("dlinear", "control")]
    cfg.recipes.append(
        ObservedRecipe.Config(
            name="control",
            method=LastObservation.Config(),
            seeds=[19],
        ),
    )
    threads = torch.get_num_threads()
    with (
        mock.patch.object(
            LastObservation,
            "fit",
            side_effect=RuntimeError("fit failed"),
        ),
        pytest.raises(RuntimeError, match="attempts are retained"),
    ):
        cfg.make().run(tmp_path / "run")
    report = cast(
        "_Evidence",
        json.loads((tmp_path / "run" / "results.json").read_text()),
    )
    assert len(report["runs"]) == 3
    assert all(r["error"] == "RuntimeError: fit failed" for r in report["runs"])
    assert all(r["scaled_mse"] is None for r in report["summary"])
    assert report["comparisons"][0]["status"] == "failed"
    assert torch.get_num_threads() == threads


@pytest.mark.parametrize("invalid", ["shape", "nan", "overflow"])
def test_invalid_predictions_invalidate_the_attempt(
    tmp_path: Path,
    invalid: str,
) -> None:
    cfg = _small_study()
    output = torch.zeros(3, 5, 2, dtype=torch.float64)
    if invalid == "shape":
        output = output[:, :2]
    else:
        output.fill_(1e300 if invalid == "overflow" else math.nan)
    with (
        mock.patch.object(LastObservation, "predict", return_value=output),
        pytest.raises(RuntimeError, match="failed"),
    ):
        cfg.make().run(tmp_path / "run")
    record = json_loads((tmp_path / "run" / "dlinear--13.json").read_text(), RegimeRun)
    assert record["error"] is not None
    assert (
        "misshapen observed forecast"
        if invalid == "shape"
        else "nonfinite scored forecast"
    ) in record["error"]


def test_nonfinite_fit_diagnostics_invalidate_the_attempt(tmp_path: Path) -> None:
    cfg = _small_study()
    with (
        mock.patch.object(LastObservation, "fit", return_value={"loss": math.nan}),
        pytest.raises(RuntimeError, match="failed"),
    ):
        cfg.make().run(tmp_path / "run")
    record = json_loads((tmp_path / "run" / "dlinear--13.json").read_text(), RegimeRun)
    assert record["error"] == "ValueError: Fit diagnostics must be finite."


def test_position_scores_do_not_reward_an_extra_velocity_channel() -> None:
    cfg = _small_study()
    cfg.development[0].domain = DynamicsDomain.Config(stiffness=(3.0, 4.0))
    study = cfg.make()
    data = cfg.data.make()
    windows = data.sample(count=3, seed=73).windows
    method = LastObservation.Config().make()
    method.fit(windows, validation=windows, dynamics=data.dynamics)
    first = study.evaluate(method, data=data, scale=torch.tensor(2.0))
    original = method.predict

    def corrupt_velocity(media: torch.Tensor) -> torch.Tensor:
        output = original(media)
        output[..., 1] = 1e10
        return output

    with mock.patch.object(method, "predict", side_effect=corrupt_velocity):
        second = study.evaluate(method, data=data, scale=torch.tensor(2.0))
    assert first == second
    scores = first["in_domain"]
    assert sum(scores["scaled_mse"]) / 3 == pytest.approx(
        sum(scores["horizon_scaled_mse"]) / 5,
    )
    family = cfg.development[0]
    episode = data.sample(count=3, seed=family.seed, domain=family.domain)
    target = episode.states[:, cfg.data.seq_len :, 0]
    assert scores["zero_scaled_mse"] == (target / 2).square().mean(1).tolist()
    last_position = episode.states[:, cfg.data.seq_len - 1, :1]
    errors = ((last_position - target) / 2).square()
    assert scores["scaled_mse"] == errors.mean(1).tolist()
    assert scores["horizon_scaled_mse"] == errors.mean(0).tolist()


def test_reference_continuation_must_match_targets() -> None:
    cfg = _small_study()
    data = cfg.data.make()
    windows = data.sample(count=3, seed=79).windows
    method = LastObservation.Config().make()
    method.fit(windows, validation=windows, dynamics=data.dynamics)
    with (
        mock.patch.object(data.dynamics, "forecast", return_value=torch.zeros(3, 5, 2)),
        pytest.raises(ValueError, match="Reference continuation"),
    ):
        cfg.make().evaluate(method, data=data, scale=torch.tensor(1.0))


def test_audit_uses_reserved_families_and_constructs_them_after_fit(
    tmp_path: Path,
) -> None:
    cfg = _small_study()
    cfg.phase = "audit"
    cfg.audit = [RegimeFamily.Config(name="fresh", seed=83, episodes=3)]
    cfg.recipes[0].seeds = [13]
    order: list[int | str] = []
    sample, fit = RegimeData.sample, LastObservation.fit

    def record_sample(
        self: RegimeData,
        *,
        count: int,
        seed: int,
        domain: DynamicsDomain.Config | None = None,
    ) -> EvaluatorEpisodes:
        order.append(seed)
        return sample(self, count=count, seed=seed, domain=domain)

    def record_fit(
        self: LastObservation,
        train: ObservedWindows,
        *,
        validation: ObservedWindows,
        dynamics: RegimeDynamics,
    ) -> dict[str, int | float]:
        order.append("fit")
        return fit(self, train, validation=validation, dynamics=dynamics)

    with (
        mock.patch.object(RegimeData, "sample", record_sample),
        mock.patch.object(LastObservation, "fit", record_fit),
    ):
        report = cfg.make().run(tmp_path / "run")
    assert order == [cfg.train_seed, cfg.validation_seed, "fit", 83]
    assert report["phase"] == "audit"


def test_seed_average_and_paired_bootstrap_keep_episode_unit() -> None:
    cfg = _small_study()
    cfg.recipes.append(
        ObservedRecipe.Config(
            name="control",
            method=LastObservation.Config(),
            seeds=[19],
        ),
    )
    cfg.comparisons = [("dlinear", "control")]
    records = _records(cfg)
    records[0]["families"]["in_domain"]["scaled_mse"] = [0.0, 1.0, 2.0]
    records[1]["families"]["in_domain"]["scaled_mse"] = [2.0, 3.0, 4.0]
    records[2]["families"]["in_domain"]["scaled_mse"] = [1.5, 2.5, 3.5]
    study = cfg.make()
    summary = study.summarize(records)
    assert summary[0]["scaled_mse"] == 2.0
    assert summary[0].get("skill") == {"in_domain": 1 - 2.0 / 4.0}
    assert summary[0].get("independent_episodes") == 3
    assert summary[0].get("model_seeds") == 2
    assert study.compare(records) == [
        {
            "method": "dlinear",
            "reference": "control",
            "status": "complete",
            "scaled_mse_difference": -0.5,
            "interval": [-0.5, -0.5],
        },
    ]


def test_families_weigh_equally_and_intervals_resample_their_episodes() -> None:
    cfg = _two_family_study()
    records = _records(cfg)
    for record in records:
        narrow, wide = record["families"]["narrow"], record["families"]["wide"]
        narrow["scaled_mse"], wide["scaled_mse"] = [1.0, 3.0], [5.0] * 3
        narrow["zero_scaled_mse"], wide["zero_scaled_mse"] = [8.0, 0.0], [10.0] * 3
    (row,) = cfg.make().summarize(records)
    assert row == {
        "method": "dlinear",
        "status": "complete",
        "scaled_mse": ((1 + 3) / 2 + 5) / 2,
        "interval": [(1 + 5) / 2, (3 + 5) / 2],
        "families": {"narrow": (1 + 3) / 2, "wide": 5},
        "skill": {"narrow": 1 - 2 / 4, "wide": 1 - 5 / 10},
        "independent_episodes": 2 + 3,
        "model_seeds": 2,
    }


def _two_family_study() -> RegimeBenchmark.Config:
    cfg = _small_study()
    cfg.resamples = 400
    cfg.development = [
        RegimeFamily.Config(name="narrow", seed=1, episodes=2),
        RegimeFamily.Config(name="wide", seed=2, episodes=3),
    ]
    return cfg


def test_comparisons_pair_episodes_and_change_sign_with_their_direction() -> None:
    cfg = _two_family_study()
    control = ObservedRecipe.Config(name="control", method=LastObservation.Config())
    cfg.recipes.append(control)
    cfg.comparisons = [("control", "dlinear"), ("dlinear", "control")]
    records = _records(cfg)
    for record in records:
        errors = [3.0, 3.0] if record["method"] == "control" else [1.0, 3.0]
        record["families"]["narrow"]["scaled_mse"] = errors
    ahead, behind = cfg.make().compare(records)
    assert (ahead["method"], ahead["reference"]) == ("control", "dlinear")
    assert ahead.get("scaled_mse_difference") == ((2 + 0) / 2 + 0) / 2
    assert ahead.get("interval") == [0 / 2, 2 / 2]
    assert behind.get("scaled_mse_difference") == -((2 + 0) / 2 + 0) / 2
    assert behind.get("interval") == [-2 / 2, 0 / 2]


def test_one_failed_seed_fails_only_its_own_method() -> None:
    cfg = _small_study()
    control = ObservedRecipe.Config(name="control", method=LastObservation.Config())
    control.seeds = [19]
    third = ObservedRecipe.Config(name="third", method=LastObservation.Config())
    third.seeds = [23]
    cfg.recipes += [control, third]
    cfg.comparisons = [("dlinear", "control"), ("control", "third")]
    records = _records(cfg)
    records[1].update(status="failed", error="RuntimeError: fit failed", families={})
    study = cfg.make()
    failed, *others = study.summarize(records)
    assert failed == {"method": "dlinear", "status": "failed", "scaled_mse": None}
    assert [(row["method"], row["status"]) for row in others] == [
        ("control", "complete"),
        ("third", "complete"),
    ]
    lost, kept = study.compare(records)
    assert lost == {"method": "dlinear", "reference": "control", "status": "failed"}
    assert kept["status"] == "complete"


def test_a_failed_attempt_does_not_excuse_later_tampering() -> None:
    cfg = _small_study()
    records = _records(cfg)
    records[0].update(status="failed", error="RuntimeError: fit failed", families={})
    records[1]["families"]["in_domain"]["scaled_mse"][0] = -1.0
    with pytest.raises(ValueError, match="episode errors"):
        cfg.make().summarize(records)


def test_averages_keep_the_precision_of_the_recorded_errors() -> None:
    cfg = _small_study()
    records = _records(cfg)
    for record in records:
        record["families"]["in_domain"]["scaled_mse"] = [0.1] * 3
    (row,) = cfg.make().summarize(records)
    exact = pytest.approx(0.1, rel=1e-12)
    assert row["scaled_mse"] == exact
    assert row.get("interval") == [exact, exact]


def test_perfect_instant_attempts_are_valid_evidence() -> None:
    cfg = _small_study()
    records = _records(cfg)
    for record in records:
        record["elapsed_seconds"] = 0.0
        scores = record["families"]["in_domain"]
        scores["scaled_mse"] = [0.0] * 3
        scores["horizon_scaled_mse"] = [0.0] * 5
    (row,) = cfg.make().summarize(records)
    assert (row["scaled_mse"], row.get("skill")) == (0.0, {"in_domain": 1.0})


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("missing", "exactly once"),
        ("duplicate", "exactly once"),
        ("identity", "invalid identity"),
        ("status", "invalid identity"),
        ("elapsed", "invalid identity"),
        ("negative_elapsed", "invalid identity"),
        ("families", "planned families"),
        ("horizon", "episode errors"),
        ("episodes", "episode errors"),
        ("zero", "episode errors"),
        ("negative", "episode errors"),
        ("nonfinite", "episode errors"),
        ("nonfinite_horizon", "episode errors"),
        ("negative_zero", "episode errors"),
        ("error", "planned families"),
    ],
)
def test_summary_rejects_incomplete_or_tampered_evidence(
    tamper: str,
    message: str,
) -> None:
    cfg = _small_study()
    records = _records(cfg)
    if tamper == "missing":
        records.pop()
    elif tamper == "duplicate":
        records.append(records[0])
    elif tamper == "identity":
        records[0]["seed"] = 19
    elif tamper == "status":
        records[0]["status"] = "unknown"
    elif tamper == "elapsed":
        records[0]["elapsed_seconds"] = math.inf
    elif tamper == "negative_elapsed":
        records[0]["elapsed_seconds"] = -0.5
    elif tamper == "nonfinite_horizon":
        records[0]["families"]["in_domain"]["horizon_scaled_mse"][-1] = math.nan
    elif tamper == "negative_zero":
        records[0]["families"]["in_domain"]["zero_scaled_mse"][-1] = -1.0
    elif tamper == "families":
        records[0]["families"]["extra"] = records[0]["families"]["in_domain"]
    elif tamper == "horizon":
        records[0]["families"]["in_domain"]["horizon_scaled_mse"] = [1.0]
    elif tamper == "episodes":
        records[0]["families"]["in_domain"]["scaled_mse"] = [1.0]
    elif tamper == "zero":
        records[0]["families"]["in_domain"]["zero_scaled_mse"] = [1.0]
    elif tamper == "negative":
        records[0]["families"]["in_domain"]["scaled_mse"][0] = -1.0
    elif tamper == "nonfinite":
        records[0]["families"]["in_domain"]["scaled_mse"][0] = math.nan
    else:
        records[0]["error"] = "failed"
    with pytest.raises(ValueError, match=message):
        cfg.make().summarize(records)


def test_campaign_runs_and_resumes_each_condition(tmp_path: Path) -> None:
    cfg = RegimeCampaign.Config(studies=[_small_study()])
    first = cfg.make().run(tmp_path / "nested" / "campaign")
    assert [report["experiment"] for report in first] == ["small"]
    saved = (tmp_path / "nested" / "campaign" / "results.json").read_text()
    assert json_loads(saved, list[RegimeReport]) == first
    assert cfg.make().run(tmp_path / "nested" / "campaign", resume=True) == first


def test_a_condition_added_to_a_campaign_starts_fresh_on_resume(tmp_path: Path) -> None:
    cfg = RegimeCampaign.Config(studies=[_small_study()])
    first = cfg.make().run(tmp_path / "campaign")
    added = _small_study()
    added.experiment_name = "added"
    cfg.studies.append(added)
    both = cfg.make().run(tmp_path / "campaign", resume=True)
    assert both[0] == first[0]
    assert [report["experiment"] for report in both] == ["small", "added"]


def test_a_new_campaign_never_reuses_a_directory(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        RegimeCampaign.Config(studies=[_small_study()]).make().run(tmp_path)
    assert not list(tmp_path.iterdir())


def test_campaign_conditions_need_distinct_names() -> None:
    unnamed = _small_study()
    unnamed.experiment_name = ""
    with pytest.raises(ValueError, match="distinct"):
        RegimeCampaign.Config().make()
    for studies in ([_small_study()] * 2, [_small_study(), unnamed]):
        with pytest.raises(ValueError, match="distinct"):
            RegimeCampaign.Config(studies=studies).make()


def test_directories_default_to_the_configured_locations(tmp_path: Path) -> None:
    study = _small_study()
    study.working_dir = tmp_path / "study"
    study.make().run()
    assert (tmp_path / "study" / "results.json").is_file()
    campaign = RegimeCampaign.Config(studies=[_small_study()])
    campaign.working_dir = tmp_path / "campaign"
    campaign.make().run()
    assert (tmp_path / "campaign" / "small" / "results.json").is_file()


def test_the_smallest_budgets_and_every_valid_stream_are_accepted() -> None:
    cfg = _small_study()
    cfg.train_episodes = cfg.validation_episodes = cfg.scoring_episodes = 1
    cfg.resamples = cfg.threads = cfg.development[0].episodes = 1
    cfg.train_seed, cfg.validation_seed = 0, 2**32 - 1
    cfg.recipes[0].seeds = [0, 2**32 - 1]
    cfg.make()
    for seed in (0, 2**32 - 1):
        assert RegimeFamily.Config(seed=seed, episodes=1).make().config.seed == seed


def test_study_geometry_reaches_every_recipe_that_declares_it() -> None:
    cfg = _small_study()
    assert isinstance(cfg.data, RegimeData.Config)
    cfg.data.observation = PositionObservation.Config()
    neural = ObservedRecipe.Config(
        name="neural",
        method=ObservedNeuralForecast.Config(),
    )
    cfg.recipes.append(neural)
    _, finalized = cfg.copy_tree().finalize().recipes
    assert isinstance(finalized.method, ObservedGeometry)
    method = finalized.method
    assert (method.seq_len, method.pred_len, method.channels) == (11, 5, 1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("train_episodes", 0),
        ("validation_episodes", 0),
        ("scoring_episodes", 0),
        ("resamples", 0),
        ("threads", 0),
        ("scoring_episodes", 8),
        ("phase", "other"),
        ("phase", "audit"),
        ("development", []),
        ("validation_seed", 1101),
        ("train_seed", -1),
        ("train_seed", 2**32),
    ],
)
def test_invalid_budgets_phases_and_streams_fail(field: str, value: object) -> None:
    cfg = _small_study()
    setattr(cfg, field, value)
    with pytest.raises(ValueError, match=r"budgets|phase|audit|streams"):
        cfg.make()


def test_invalid_recipe_family_and_comparison_declarations_fail() -> None:
    cfg = _small_study()
    cfg.recipes *= 2
    with pytest.raises(ValueError, match="distinct"):
        cfg.make()
    cfg = _small_study()
    cfg.recipes = []
    with pytest.raises(ValueError, match="distinct"):
        cfg.make()
    cfg = _small_study()
    cfg.audit = [RegimeFamily.Config(seed=83)]
    with pytest.raises(ValueError, match="names must be nonempty and distinct"):
        cfg.make()
    for method, reference in (
        ("missing", "dlinear"),
        ("dlinear", "missing"),
        ("dlinear", "dlinear"),
    ):
        cfg = _small_study()
        cfg.comparisons = [(method, reference)]
        with pytest.raises(ValueError, match="comparisons"):
            cfg.make()
    cfg = _small_study()
    assert isinstance(cfg.data, RegimeData.Config)
    cfg.data.observation = cast("Makeable[Observation]", PartialConfig(torch.clone))
    with pytest.raises(TypeError, match="declare its channels"):
        cfg.make()


@pytest.mark.parametrize(
    "recipe",
    [
        ObservedRecipe.Config(name="Upper"),
        ObservedRecipe.Config(name="control", seeds=[]),
        ObservedRecipe.Config(name="control", seeds=[13, 13]),
        ObservedRecipe.Config(name="control", seeds=[-1]),
        ObservedRecipe.Config(name="control", seeds=[2**32]),
    ],
)
def test_a_study_refuses_an_invalid_recipe(recipe: ObservedRecipe.Config) -> None:
    with pytest.raises(ValueError, match="Recipes"):
        recipe.make()
    cfg = _small_study()
    cfg.recipes.append(recipe)
    with pytest.raises(ValueError, match="Recipes"):
        cfg.make()


@pytest.mark.parametrize(
    "family",
    [
        RegimeFamily.Config(name="Upper"),
        RegimeFamily.Config(episodes=0),
        RegimeFamily.Config(seed=-1),
        RegimeFamily.Config(seed=2**32),
    ],
)
def test_families_need_a_label_episodes_and_a_valid_seed(
    family: RegimeFamily.Config,
) -> None:
    with pytest.raises(ValueError, match="families"):
        family.make()


def test_a_study_refuses_an_invalid_audit_family() -> None:
    cfg = _small_study()
    cfg.audit = [RegimeFamily.Config(name="fresh", seed=83, episodes=0)]
    with pytest.raises(ValueError, match="families"):
        cfg.make()


def test_score_scale_reads_clean_positions_not_sensor_readings(tmp_path: Path) -> None:
    cfg = RegimeBenchmark.Config()
    cfg.data = HiddenData.Config(seq_len=60, pred_len=8, recent_steps=(20, 40))
    cfg.train_episodes, cfg.validation_episodes, cfg.scoring_episodes = 7, 3, 5
    cfg.development = [RegimeFamily.Config(episodes=3, domain=HiddenDomain.Config())]
    cfg.resamples = 11
    cfg.recipes[0].method = LastObservation.Config()
    cfg.recipes[0].seeds = [13]
    report = cfg.make().run(tmp_path / "run")
    states = cfg.data.make().sample(count=7, seed=cfg.train_seed).states
    clean = states[:5, 0, 0].std(correction=0).clamp_min(1e-6)
    assert report["scoring_variance"] == float(clean.square())


def test_neural_initialization_and_evaluation_leave_global_rng_alone(
    tmp_path: Path,
) -> None:
    cfg = _small_study()
    method = ObservedNeuralForecast.Config()
    method.step.train_budget_steps = 2
    method.batch_size = 4
    cfg.recipes[0].method = method
    before = torch.get_rng_state().clone()
    cfg.make().run(tmp_path / "run")
    assert torch.equal(before, torch.get_rng_state())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
