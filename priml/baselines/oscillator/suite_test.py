"""Check budgets, mechanism holdouts, and causal scoring in the release suite."""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self, override

import hashlib
import logging
import re
import sys
import time

from configgle import Fig, LateBound, Makes, Makes2, traverse
from torch import Tensor
from treekle import ReadError, from_plain, json_dumps, json_loads

import pytest
import torch

from priml import launch
from priml.baselines.oscillator.benchmark import BenchmarkRun
from priml.baselines.oscillator.data import ForecastData, InitialStates, Oscillator
from priml.baselines.oscillator.discovery import SparseSimulator
from priml.baselines.oscillator.experiments import exp040
from priml.baselines.oscillator.forces import CorrectedOscillator, WeightedForce
from priml.baselines.oscillator.mechanisms import SineForce, SystemFamily
from priml.baselines.oscillator.pretrained import PretrainedForecast
from priml.baselines.oscillator.pretrained_test import _PointForecast
from priml.baselines.oscillator.suite import (
    BenchmarkRecipe,
    BenchmarkSuite,
    BudgetStudy,
    ReferenceBudget,
    suite_digest,
)
from priml.baselines.oscillator.train_step import DLinearForecast, ForecastGeometry


if TYPE_CHECKING:
    from priml.baselines.oscillator.data import Windows
    from priml.baselines.oscillator.train_step import FitReport

SUITE_LOGGER: Final = BenchmarkSuite.__module__
LARGEST_SYSTEM_SEED: Final = (2**32 - 1 - 5) // 10
BUDGET_COUNTS: Final = "Reference budgets need a label and positive split counts."
RECIPE_SEEDS: Final = "A recipe needs a name and distinct model seeds."
MODEL_SEED_RANGE: Final = "Model seeds must lie in [0, 2**32)."
RECIPE_NAMES: Final = "Recipes need distinct names and must include the baseline."
FAMILY_NAMES: Final = "Development and audit must contain disjoint named families."
SEED_ROOM: Final = "System seeds must leave room for five distinct data streams."
INTEGRATION: Final = (
    "Integration checks need a finer grid and a finite positive tolerance."
)
REPEATED_STATES: Final = "A trajectory's initial state appears in more than one split."
FINITE_DIAGNOSTICS: Final = "Reference diagnostic scores must be finite."
CHANGED_RUN: Final = "Cannot resume a different protocol, source, or environment."


def test_release_holdouts_and_planned_counts_are_explicit() -> None:
    cfg = exp040()
    suite = cfg.make()
    assert {family.name for family in cfg.development}.isdisjoint(
        family.name for family in cfg.audit
    )
    assert len(list(suite.tasks("audit"))) == 16
    assert len(list(suite.plan("audit"))) == 544
    assert [budget.train + budget.validation for budget in cfg.budgets] == [96, 384]
    for recipe in cfg.recipes:
        assert recipe.study.seed is None
        if recipe.access == "zero-shot":
            assert recipe.seeds == [2021]


def test_suite_geometry_reaches_methods_before_their_first_finalization() -> None:
    cfg = exp040()
    cfg.data.seq_len = 8
    cfg.data.pred_len = 3
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    for recipe in cfg.recipes:
        recipe.seeds = recipe.seeds[:1]
    suite = cfg.make()
    for planned in suite.plan("audit"):
        study = planned.study.finalized()
        if isinstance(study.method, ForecastGeometry):
            assert (study.method.seq_len, study.method.pred_len) == (8, 3)
        assert (study.data.seq_len, study.data.pred_len) == (8, 3)


def test_planning_does_not_copy_the_recipe_data_it_replaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite = tiny_suite().make()
    copied: list[ForecastData.Config] = []
    original = ForecastData.Config.copy_tree

    def copy_data(
        data: ForecastData.Config,
        visited: dict[int, object] | None = None,
    ) -> ForecastData.Config:
        copied.append(data)
        return original(data, visited)

    monkeypatch.setattr(ForecastData.Config, "copy_tree", copy_data)
    planned = [run.study for run in suite.plan("audit")]
    assert len(planned) == 18
    assert all(
        data is not recipe.study.data
        for data in copied
        for recipe in suite.config.recipes
    )
    assert len({id(study.data) for study in planned}) == len(planned)
    assert len({id(study.method) for study in planned}) == len(planned)
    tasks = {system_id: data for _, system_id, data in suite.tasks("audit")}
    for run in suite.plan("audit"):
        study = run.study
        task = tasks[run.system_id]
        for leaf in (
            "cheap",
            "reference",
            "train",
            "validation",
            "synthetic",
            "test",
            "shifted",
        ):
            assert getattr(study.data, leaf) is not getattr(task, leaf), leaf
            if leaf not in {"train", "validation"}:
                assert getattr(study.data, leaf) == getattr(task, leaf), leaf
    assert (
        len({id(study.data.train) for study in planned})
        == len({id(study.data.shifted) for study in planned})
        == len(planned)
    )


def test_planned_methods_share_no_nested_config_with_their_recipe() -> None:
    cfg = exp040()
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    for recipe in cfg.recipes:
        recipe.seeds = recipe.seeds[:1]
    for planned in cfg.make().plan("audit"):
        nested = {
            id(found.config)
            for found in traverse(planned.recipe.study.method, Fig, recurse=True)
            if found.fqn
        }
        copied = {
            id(found.config)
            for found in traverse(planned.study.method, Fig, recurse=True)
            if found.fqn
        }
        assert len(copied) == len(nested)
        assert copied.isdisjoint(nested)
    assert any(
        found.fqn
        for recipe in cfg.recipes
        for found in traverse(recipe.study.method, Fig, recurse=True)
    )


def test_audit_force_configs_do_not_alias_development() -> None:
    cfg = exp040()
    drag = cfg.development[2].reference.corrections[0]
    before = drag.copy_tree()
    held_out = cfg.audit[0].reference.corrections[0]
    held_out.coefficient += 1
    assert drag == before
    assert held_out.term is not drag.term


def test_study_resolves_data_geometry_before_finalizing_the_method() -> None:
    cfg = BudgetStudy.Config()
    cfg.data = _ParentBoundData.Config()
    cfg.data.seq_len = 6
    cfg.data.pred_len = 3
    cfg.scoring_trajectories = 4
    cfg.seed = 7
    method = cfg.method = DLinearForecast.Config()
    method.updates = 2
    study = cfg.make()
    assert isinstance(study.config.method, DLinearForecast.Config)
    assert study.config.data.pred_len == study.config.method.pred_len == 4
    assert study.run()["timesteps_per_query"] == 10
    assert cfg.data.pred_len == 3


@pytest.mark.parametrize("finalized", [False, True])
def test_template_owners_run_their_own_finalizers(finalized: bool) -> None:
    cfg = _DevelopmentSuite.Config()
    cfg.update(tiny_suite())
    family = _CubicFamily.Config()
    family.coefficient_scale = (1.0, 1.0)
    if finalized:
        cfg = cfg.finalized()
        family = family.finalized()
    suite = cfg.make()
    assert suite.config.phase == "development"
    sampled = family.make()
    assert sampled.draw(0).cubic == 0.4
    assert sampled.bound_root is sampled
    planned = next(suite.plan("audit")).study
    assert planned.make().config.data.seq_len == cfg.data.seq_len


@pytest.mark.parametrize("diagnostic", ["oracle", "refined"])
def test_diagnostics_reject_nonfinite_scores_before_aggregating(
    diagnostic: str,
) -> None:
    cfg = tiny_suite()
    if diagnostic == "refined":
        reference = _NonfiniteRefinement.Config()
        reference.cubic = 0.4
        cfg.audit[0].reference = reference
    suite = cfg.make()
    _, system_id, data = next(suite.tasks("audit"))
    if diagnostic == "oracle":
        data.train.amplitude = (1e20, 2e20)
    with pytest.raises(ValueError, match=_exactly(FINITE_DIAGNOSTICS)):
        suite.diagnose(system_id, data, budget="small")


def test_enclosing_finalization_preserves_recipe_and_task_boundaries() -> None:
    cfg = _SuiteOwner.Config()
    cfg.suite.update(tiny_suite())
    recipe = _DerivedRecipe.Config()
    recipe.update(cfg.suite.recipes[0])
    study = _BoundStudy.Config()
    study.update(recipe.study)
    recipe.study = study
    cfg.suite.recipes[0] = recipe
    owner = cfg.make()
    resolved = owner.suite.config.recipes[0]
    assert resolved.seeds == [11, 12, 17]
    assert isinstance(resolved.study, _BoundStudy.Config)
    assert resolved.study.bindings == []
    planned = next(owner.suite.plan("audit")).study.finalized()
    assert isinstance(planned, _BoundStudy.Config)
    assert planned.bindings == [(6, 4, 11)]
    assert recipe.seeds == [11, 12]
    assert study.bindings == []


def test_native_launcher_rejects_flags_before_writing_or_fitting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_output(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("A native flag reached output creation.")

    def keep_logging(level: str) -> None:
        del level

    monkeypatch.setattr(launch, "setup_logging", keep_logging)
    monkeypatch.setattr(Path, "mkdir", reject_output)
    monkeypatch.setattr(
        sys,
        "argv",
        ["priml", "priml.baselines.oscillator.experiments.exp040", "--help"],
    )
    with pytest.raises(
        TypeError,
        match=_exactly("The output directory must be a Path or None."),
    ):
        launch.main()


def test_data_budgets_are_nested_and_every_method_receives_the_same_task() -> None:
    cfg = tiny_suite()
    before = cfg.copy_tree()
    state = torch.random.get_rng_state()
    plan = list(cfg.make().plan("audit"))
    first = plan[0].study
    second = next(
        run.study
        for run in plan
        if run.system_id == plan[0].system_id and run.study.data.train.count == 8
    )
    small = first.data.make().windows(
        first.data.train,
        simulator=first.data.reference.make(),
    )
    large = second.data.make().windows(
        second.data.train,
        simulator=second.data.reference.make(),
    )
    assert torch.equal(small.media, large.media[: len(small.media)])
    assert torch.equal(small.label, large.label[: len(small.label)])
    torch.testing.assert_close(
        first.make().score_scale(small),
        second.make().score_scale(large),
    )
    same_task = [
        run.study.data
        for run in plan
        if run.system_id == plan[0].system_id and run.study.data.train.count == 4
    ]
    assert all(data == same_task[0] for data in same_task)
    assert cfg == before
    assert torch.equal(torch.random.get_rng_state(), state)


def test_extra_reference_data_cannot_change_the_scoring_denominator(
    tmp_path: Path,
) -> None:
    cfg = tiny_suite()
    cfg.data.seq_len = 3
    cfg.data.pred_len = 2
    cfg.data.synthetic.count = 2
    cfg.data.test.count = 2
    cfg.data.shifted.count = 2
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = [
        ReferenceBudget.Config(train=4, validation=2),
        ReferenceBudget.Config(name="large", train=8, validation=3),
    ]
    cfg.recipes[0].seeds = cfg.recipes[0].seeds[:1]
    cfg.recipes[1].seeds = cfg.recipes[1].seeds[:1]
    suite = cfg.make()
    directory = tmp_path / "nested" / "audit"
    started = time.perf_counter()
    records, diagnostics = suite.run(directory, phase="audit")
    elapsed = time.perf_counter() - started
    assert all(record["status"] == "complete" for record in records)
    assert all(0 <= record["elapsed_seconds"] <= elapsed for record in records)
    assert [(row["system_id"], row["budget"]) for row in diagnostics] == [
        ("cubic-000", "small"),
        ("cubic-000", "large"),
    ]
    assert all(row["oracle_scaled_mse"] == 0 for row in diagnostics)
    for planned in suite.plan("audit"):
        assert (directory / f"{planned.run_id}.txt").read_text() == (
            planned.study.pformat(hide_default_values=False) + "\n"
        )
        assert (
            (directory / f"{planned.run_id}.json")
            .read_text()
            .startswith('{\n  "run_id": ')
        )
    for name, first_key in (
        ("run-manifest.json", "config_sha256"),
        ("results.json", "version"),
    ):
        assert (directory / name).read_text().startswith(f'{{\n  "{first_key}": ')
    for small in (row for row in records if row["budget"] == "small"):
        large = next(
            row
            for row in records
            if row["system_id"] == small["system_id"]
            and row["budget"] == "large"
            and row["method"] == small["method"]
            and row["model_seed"] == small["model_seed"]
        )
        assert small["result"] is not None
        assert large["result"] is not None
        assert small["result"]["scores"] == large["result"]["scores"]
        assert small["result"]["reference_budget"] == 6
        assert large["result"]["reference_budget"] == 11
    with pytest.raises(FileExistsError):
        suite.run(directory, phase="audit")


@pytest.mark.parametrize("phase", ["audit", "development"])
@pytest.mark.parametrize("failed", [False, True])
def test_native_suite_run_uses_config_defaults_and_writes_every_attempt(
    tmp_path: Path,
    phase: Literal["development", "audit"],
    failed: bool,
) -> None:
    cfg = tiny_suite()
    assert cfg.phase == "audit"
    cfg.phase = phase
    cfg.working_dir = tmp_path / "native"
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    cfg.recipes[0].seeds = [11]
    if failed:
        cfg.recipes[0].study.method = TypeErrorForecast.Config()
    before = cfg.copy_tree()
    if failed:
        with pytest.raises(RuntimeError, match="failed"):
            cfg.make().run()
    else:
        cfg.make().run()
    report = json_loads(
        (cfg.working_dir / "results.json").read_text(),
        dict[str, object],
    )
    assert report["version"] == cfg.version
    assert report["phase"] == phase
    runs = from_plain(report["runs"], list[BenchmarkRun])
    assert [run["status"] for run in runs] == [
        "failed" if failed else "complete",
        "complete",
    ]
    family = (cfg.development if phase == "development" else cfg.audit)[0].name
    assert {(run["family"], run["system_id"]) for run in runs} == {
        (family, f"{family}-000"),
    }
    for run in runs:
        assert (
            json_loads(
                (cfg.working_dir / f"{run['run_id']}.json").read_text(),
                BenchmarkRun,
            )
            == run
        )
    diagnostics = from_plain(report["diagnostics"], list[dict[str, object]])
    assert len(diagnostics) == 1
    assert diagnostics[0]["oracle_scaled_mse"] == 0
    summary = from_plain(report["summary"], list[dict[str, object]])
    assert len(summary) == 4
    for row in summary:
        expected_failures = int(failed and row["method"] == "dlinear")
        assert row["baseline"] == cfg.baseline
        assert row["failed_runs"] == expected_failures
        assert (row["scaled_mse"] is None) == bool(expected_failures)
    protocol = (cfg.working_dir / "protocol.txt").read_text()
    assert protocol == cfg.pformat(hide_default_values=False) + "\n"
    manifest = json_loads(
        (cfg.working_dir / "run-manifest.json").read_text(),
        dict[str, object],
    )
    assert (
        manifest["config_sha256"]
        == hashlib.sha256(protocol.removesuffix("\n").encode()).hexdigest()
    )
    assert cfg == before
    with pytest.raises(FileExistsError):
        cfg.make().run()


def test_nonfinite_model_runs_are_retained_as_failures(tmp_path: Path) -> None:
    cfg = tiny_suite()
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    cfg.recipes = cfg.recipes[:1]
    cfg.recipes[0].seeds = [11]
    pipeline = _PointForecast.Config()
    pipeline.nonfinite = True
    method = PretrainedForecast.Config()
    method.pipeline = pipeline
    cfg.recipes[0].study.method = method
    records, _ = cfg.make().run(tmp_path / "failed", phase="audit")
    assert len(records) == 1
    assert records[0]["status"] == "failed"
    assert records[0]["result"] is None
    assert records[0]["error"] == "ValueError: A forecast produced a nonfinite metric."


def test_adapter_type_errors_are_recorded_and_later_recipes_continue(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = tiny_suite()
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    cfg.recipes[0].seeds = [11]
    cfg.recipes[0].study.method = TypeErrorForecast.Config()
    caplog.set_level(logging.INFO, logger=SUITE_LOGGER)
    records, _ = cfg.make().run(tmp_path / "attempts", phase="audit")
    assert [record["status"] for record in records] == ["failed", "complete"]
    assert records[0]["error"] == "TypeError: Upstream forecast shape changed."
    assert _suite_logs(caplog)[:2] == [
        (logging.ERROR, f"Method failed: {records[0]['run_id']}"),
        (logging.INFO, f"1 failed {records[0]['run_id']}"),
    ]
    assert records[0]["result"] is None
    saved = json_loads(
        (tmp_path / "attempts" / f"{records[0]['run_id']}.json").read_text(),
        dict[str, object],
    )
    assert saved["error"] == records[0]["error"]


def test_process_interrupts_leave_the_current_attempt_unrecorded(
    tmp_path: Path,
) -> None:
    cfg = tiny_suite()
    cfg.recipes[0].study.method = InterruptedForecast.Config()
    directory = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        cfg.make().run(directory, phase="audit")
    assert not list(directory.glob("*--*.json"))


def test_diagnostic_failures_abort_before_attempting_methods(tmp_path: Path) -> None:
    cfg = tiny_suite()
    cfg.data.train = RepeatedInitialStates.Config()
    directory = tmp_path / "bad_task"
    with pytest.raises(ValueError, match=_exactly(REPEATED_STATES)):
        cfg.make().run(directory, phase="audit")
    assert not list(directory.glob("*--*.json"))


def test_records_are_written_through_a_temporary_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_rename(path: Path, target: Path) -> Path:
        del path, target
        raise OSError("rename interrupted")

    cfg = tiny_suite()
    cfg.recipes = cfg.recipes[:1]
    suite = cfg.make()
    run_id = next(suite.plan("audit")).run_id
    monkeypatch.setattr(Path, "replace", fail_rename)
    directory = tmp_path / "interrupted"
    with pytest.raises(OSError, match="rename interrupted"):
        suite.run(directory, phase="audit")
    assert (
        json_loads((directory / f"{run_id}.json.tmp").read_text(), BenchmarkRun)[
            "run_id"
        ]
        == run_id
    )
    assert not (directory / f"{run_id}.json").exists()


@pytest.mark.parametrize("method", ["pretrained", "sparse"])
def test_resume_retains_attempts_and_rejects_changed_provenance(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    method: str,
) -> None:
    cfg = tiny_suite()
    cfg.data.seq_len = 3
    cfg.data.pred_len = 2
    cfg.data.synthetic.count = 2
    cfg.data.test.count = 2
    cfg.data.shifted.count = 2
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = [ReferenceBudget.Config(train=4, validation=2)]
    cfg.recipes = cfg.recipes[:1]
    cfg.recipes[0].seeds = [11, 12]
    if method == "pretrained":
        pretrained = PretrainedForecast.Config()
        pretrained.pipeline = _PointForecast.Config()
        cfg.recipes[0].study.method = pretrained
    else:
        sparse = SparseSimulator.Config()
        sparse.max_terms = 0
        cfg.recipes[0].study.method = sparse
    suite = cfg.make()
    directory = tmp_path / "run"
    records, _ = suite.run(directory, phase="audit", provenance={"source": "first"})
    retained = directory / f"{records[0]['run_id']}.json"
    assert json_loads(retained.read_text(), BenchmarkRun) == records[0]
    original = retained.read_bytes()
    missing = directory / f"{records[-1]['run_id']}.json"
    missing.unlink()
    caplog.set_level(logging.INFO, logger=SUITE_LOGGER)
    resumed, _ = suite.run(
        directory,
        phase="audit",
        resume=True,
        provenance={"source": "first"},
    )
    assert _suite_logs(caplog) == [
        (logging.INFO, f"1 retained {records[0]['run_id']}"),
        (logging.INFO, f"2 complete {records[-1]['run_id']}"),
        (logging.INFO, f"Results: {directory / 'results.json'}"),
    ]
    assert len(resumed) == len(records)
    assert resumed[0] == records[0]
    assert retained.read_bytes() == original
    assert missing.is_file()
    assert suite.summarize(resumed, phase="audit")
    with pytest.raises(ValueError, match=_exactly(CHANGED_RUN)):
        suite.run(
            directory,
            phase="audit",
            resume=True,
            provenance={"source": "changed"},
        )
    cfg.budgets[0].train += 1
    with pytest.raises(ValueError, match=_exactly(CHANGED_RUN)):
        cfg.make().run(
            directory,
            phase="audit",
            resume=True,
            provenance={"source": "first"},
        )
    (directory / "foreign--run.json").write_text(json_dumps(records[0]))
    with pytest.raises(
        ValueError,
        match=_exactly("The output contains an unplanned run."),
    ):
        suite.run(directory, phase="audit", resume=True, provenance={"source": "first"})


@pytest.mark.parametrize("bad", ["missing_count", "wrong_count", "run_id", "score"])
def test_resume_validates_core_fields_without_discarding_fit_extensions(
    tmp_path: Path,
    bad: str,
) -> None:
    cfg = tiny_suite()
    cfg.audit = cfg.audit[:1]
    cfg.audit[0].instances = 1
    cfg.budgets = cfg.budgets[:1]
    cfg.recipes = cfg.recipes[:1]
    cfg.recipes[0].seeds = [11]
    suite = cfg.make()
    directory = tmp_path / "resume"
    records, _ = suite.run(directory, phase="audit")
    path = directory / f"{records[0]['run_id']}.json"
    raw = json_loads(path.read_text(), dict[str, object])
    result = from_plain(raw["result"], dict[str, object])
    if bad == "missing_count":
        result.pop("reference_budget")
    elif bad == "wrong_count":
        result["reference_budget"] = "wrong"
    elif bad == "run_id":
        raw["run_id"] = 42
    else:
        result["scores"] = {"familiar": {"method": {"mse": "wrong"}}}
    raw["result"] = result
    path.write_text(json_dumps(raw))
    with pytest.raises(ReadError):
        suite.run(directory, phase="audit", resume=True)


def test_direct_resume_rejects_an_ambient_default_dtype_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_runs(phase: str) -> tuple[()]:
        del phase
        return ()

    cfg = tiny_suite()
    suite = cfg.make()
    monkeypatch.setattr(suite, "plan", no_runs)
    directory = tmp_path / "dtype"
    provenance: dict[str, object] = {"source": ("first", "clean")}
    suite.run(directory, phase="development", provenance=provenance)
    original = torch.get_default_dtype()
    assert json_loads(
        (directory / "run-manifest.json").read_text(),
        dict[str, object],
    ) == {
        "config_sha256": suite_digest(cfg),
        "torch_default_dtype": str(original),
        "phase": "development",
        "provenance": provenance,
    }
    suite.run(directory, phase="development", resume=True, provenance=provenance)
    try:
        torch.set_default_dtype(
            torch.float64 if original == torch.float32 else torch.float32,
        )
        with pytest.raises(ValueError, match=_exactly(CHANGED_RUN)):
            suite.run(
                directory,
                phase="development",
                resume=True,
                provenance=provenance,
            )
    finally:
        torch.set_default_dtype(original)


@pytest.mark.parametrize("counts", [[(4, 5), (8, 4)], [(8, 4), (4, 5)]])
def test_crossing_reference_budgets_are_rejected(counts: list[tuple[int, int]]) -> None:
    cfg = tiny_suite()
    for budget, (train, validation) in zip(cfg.budgets, counts, strict=True):
        budget.train, budget.validation = train, validation
    with pytest.raises(
        ValueError,
        match=_exactly("Reference budgets must be nested in both splits."),
    ):
        cfg.make()


@pytest.mark.parametrize(
    "counts",
    [[(8, 10), (4, 5)], [(4, 5), (4, 10)], [(4, 5), (4, 5)]],
)
def test_nested_reference_budgets_allow_reordering_and_ties(
    counts: list[tuple[int, int]],
) -> None:
    cfg = tiny_suite()
    for budget, (train, validation) in zip(cfg.budgets, counts, strict=True):
        budget.train, budget.validation = train, validation
    assert cfg.make().config.budgets == cfg.budgets


def test_task_templates_finalize_once_after_every_task_input_is_assigned() -> None:
    cfg = tiny_suite()
    data = _BoundData.Config()
    data.update(cfg.data)
    cfg.data = data
    study = _BoundStudy.Config()
    study.update(cfg.recipes[0].study)
    cfg.recipes[0].study = study
    reference = _BoundReference.Config()
    reference.cubic = 0.4
    cfg.audit[0].reference = reference
    suite = cfg.make()
    stored = suite.config.recipes[0].study
    assert isinstance(stored, _BoundStudy.Config)
    assert stored.bindings == []
    finalized = next(suite.plan("audit")).study.finalized()
    assert isinstance(finalized, _BoundStudy.Config)
    assert finalized.bindings == [(6, 4, 11)]
    assert isinstance(finalized.data, _BoundData.Config)
    assert finalized.data.binding == (4, finalized.data.train.seed)
    assert finalized.data.finalizations == 1
    _, task_id, task = next(suite.tasks("audit"))
    assert isinstance(task.reference, _BoundReference.Config)
    drawn = task.reference.finalized()
    assert drawn.bound_cubic == drawn.cubic
    assert drawn.finalizations == 1
    assert suite.diagnose(task_id, task, budget="small")["oracle_scaled_mse"] == 0
    assert stored.bindings == []
    assert reference.bound_cubic == -1


@pytest.mark.parametrize("pred_len", [3, 4])
def test_diagnostics_use_parent_finalized_dynamics_splits_and_geometry(
    pred_len: int,
) -> None:
    cfg = tiny_suite()
    data = _ParentBoundData.Config()
    data.seq_len = 6
    data.pred_len = pred_len
    data.cheap.damping = 2.0
    before = data.copy_tree()
    diagnostics = cfg.make().diagnose("parent-bound", data, budget="small")
    assert diagnostics["oracle_scaled_mse"] == 0
    assert 0 < diagnostics["finer_grid_scaled_mse"] < cfg.integration_error_limit
    assert diagnostics["unique_initial_states"] == 4 + 5 + 6 + 7
    assert data == before


@pytest.mark.parametrize(
    ("template", "message"),
    [
        ("study", "Benchmark recipes require unfinalized templates."),
        ("study_data", "Benchmark recipes require unfinalized templates."),
        ("data", "Benchmark suites require unfinalized templates."),
        ("data_stream", "Benchmark suites require unfinalized templates."),
        ("family", "System families require unfinalized templates."),
    ],
)
def test_finalized_template_inputs_are_rejected(template: str, message: str) -> None:
    cfg = tiny_suite()
    if template == "study":
        cfg.recipes[0].study.finalize()
    elif template == "study_data":
        cfg.recipes[0].study.data.train.finalize()
    elif template == "data":
        cfg.data.finalize()
    elif template == "data_stream":
        cfg.data.train.finalize()
    else:
        cfg.audit[0].reference.finalize()
    with pytest.raises(ValueError, match=_exactly(message)):
        cfg.make()


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("name", "Benchmark labels must be lowercase names without path separators."),
        ("duplicate_recipe", RECIPE_NAMES),
        ("baseline", RECIPE_NAMES),
        ("budget", "Budget labels must be distinct."),
        ("no_development", FAMILY_NAMES),
        ("holdout_name", FAMILY_NAMES),
        (
            "holdout_law",
            "An audit equation prototype was already used for development.",
        ),
        ("system_seed", "Every system needs an independent seed."),
        ("offset_seed", "Every system needs an independent seed."),
        ("negative_seed", SEED_ROOM),
        ("seed_range", SEED_ROOM),
        ("grid", INTEGRATION),
        ("zero_tolerance", INTEGRATION),
        ("tolerance", INTEGRATION),
    ],
)
def test_invalid_suite_protocols_fail_before_running(bad: str, message: str) -> None:
    cfg = tiny_suite()
    if bad == "name":
        cfg.audit[0].name = "../bad"
    elif bad == "duplicate_recipe":
        cfg.recipes[1].name = cfg.recipes[0].name
    elif bad == "baseline":
        cfg.baseline = "missing"
    elif bad == "budget":
        cfg.budgets[1].name = cfg.budgets[0].name
    elif bad == "no_development":
        cfg.development = []
    elif bad == "holdout_name":
        cfg.audit[0].name = cfg.development[0].name
    elif bad == "holdout_law":
        cfg.audit[0].reference = cfg.development[0].reference.copy_tree()
    elif bad == "system_seed":
        cfg.audit[0].seed = cfg.development[0].seed
    elif bad == "offset_seed":
        cfg.audit[0].seed = cfg.development[0].seed - 1
    elif bad == "negative_seed":
        cfg.development[0].seed = -1
    elif bad == "seed_range":
        cfg.audit[1].seed = LARGEST_SYSTEM_SEED + 1
    elif bad == "grid":
        cfg.integration_refinement = 1
    elif bad == "zero_tolerance":
        cfg.integration_error_limit = 0.0
    else:
        cfg.integration_error_limit = float("inf")
    with pytest.raises(ValueError, match=_exactly(message)):
        cfg.make()


@pytest.mark.parametrize("edge", ["grid", "zero_seed", "offset_seed", "largest_seed"])
def test_suite_protocols_at_each_bound_are_accepted(edge: str) -> None:
    cfg = tiny_suite()
    if edge == "grid":
        cfg.integration_refinement = 2
    elif edge == "zero_seed":
        cfg.development[0].seed = 0
    elif edge == "offset_seed":
        cfg.audit[0].seed = cfg.development[0].seed + 1
    else:
        cfg.audit[1].seed = LARGEST_SYSTEM_SEED
    for phase in ("development", "audit"):
        for _, _, data in cfg.make().tasks(phase):
            for stream in (
                data.train,
                data.validation,
                data.synthetic,
                data.test,
                data.shifted,
            ):
                stream.make()


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (ReferenceBudget.Config(train=0), BUDGET_COUNTS),
        (ReferenceBudget.Config(validation=0), BUDGET_COUNTS),
        (BenchmarkRecipe.Config(seeds=[]), RECIPE_SEEDS),
        (BenchmarkRecipe.Config(seeds=[1, 1]), RECIPE_SEEDS),
        (BenchmarkRecipe.Config(seeds=[-1]), MODEL_SEED_RANGE),
        (BenchmarkRecipe.Config(seeds=[2**32]), MODEL_SEED_RANGE),
        (
            BudgetStudy.Config(scoring_trajectories=0),
            "The scoring prefix must fit inside the reference training budget.",
        ),
    ],
)
def test_invalid_budget_recipe_and_scoring_prefix_are_rejected(
    cfg: ReferenceBudget.Config | BenchmarkRecipe.Config | BudgetStudy.Config,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=_exactly(message)):
        cfg.make()


def test_smallest_budget_recipe_and_scoring_prefix_are_accepted() -> None:
    ReferenceBudget.Config(train=1, validation=1).make()
    BenchmarkRecipe.Config(seeds=[0, 2**32 - 1]).make()
    assert BudgetStudy.Config(scoring_trajectories=1).make().scoring_trajectories == 1


def test_protocol_digest_covers_recipes_budgets_and_holdout_equations() -> None:
    cfg = tiny_suite()
    first = suite_digest(cfg)
    cfg.audit[0].reference.cubic *= 2
    assert suite_digest(cfg) != first
    cfg = tiny_suite()
    cfg.budgets[0].train += 1
    assert suite_digest(cfg) != first
    cfg = tiny_suite()
    cfg.recipes[0].seeds.append(13)
    assert suite_digest(cfg) != first


def test_unknown_phase_is_rejected_before_drawing_tasks() -> None:
    with pytest.raises(ValueError, match=_exactly("Unknown benchmark phase.")):
        list(tiny_suite().make().tasks("unknown"))


def test_tasks_name_their_family_and_seed_every_stream_apart() -> None:
    cfg = tiny_suite()
    suite = cfg.make()
    tasks = list(suite.tasks("audit"))
    assert [(family, system_id) for family, system_id, _ in tasks] == [
        ("cubic", "cubic-000"),
        ("cubic", "cubic-001"),
        ("sine", "sine-000"),
    ]
    data = tasks[1][2]
    assert [
        stream.seed
        for stream in (
            data.train,
            data.validation,
            data.synthetic,
            data.test,
            data.shifted,
        )
    ] == [1011, 1012, 1013, 1014, 1015]
    family = cfg.development[0].name
    assert [(name, system_id) for name, system_id, _ in suite.tasks("development")] == [
        (family, f"{family}-000"),
    ]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("duplicate_states", REPEATED_STATES),
        (
            "continuation",
            "The target does not continue the observed reference trajectory.",
        ),
        (
            "integration",
            "The reference integration discrepancy exceeds the declared tolerance.",
        ),
    ],
)
def test_diagnostics_reject_invalid_task_generation(bad: str, message: str) -> None:
    cfg = tiny_suite()
    if bad == "duplicate_states":
        cfg.data.train = RepeatedInitialStates.Config()
    elif bad == "continuation":
        cfg.audit[0].reference = WrongContinuation.Config()
    else:
        cfg.integration_error_limit = 1e-20
    suite = cfg.make()
    _, system_id, data = next(suite.tasks("audit"))
    with pytest.raises(ValueError, match=_exactly(message)):
        suite.diagnose(system_id, data, budget="small")


def test_diagnostics_judge_isolation_by_initial_states_alone() -> None:
    cfg = tiny_suite()
    cfg.data.reference = _SettlingOscillator.Config()
    data = cfg.data.copy_tree()
    diagnostics = cfg.make().diagnose("settling", data, budget="small")
    assert diagnostics == {
        "system_id": "settling",
        "budget": "small",
        "oracle_scaled_mse": 0.0,
        "finer_grid_scaled_mse": 0.0,
        "unique_initial_states": sum(
            stream.count
            for stream in (data.train, data.validation, data.test, data.shifted)
        ),
    }


def test_diagnostics_scale_by_the_common_prefix_and_check_every_split() -> None:
    cfg = tiny_suite()
    cfg.integration_error_limit = 1.0
    suite = cfg.make()
    _, system_id, data = next(suite.tasks("audit"))
    data.train.count = min(budget.train for budget in cfg.budgets)
    data.test.amplitude = data.shifted.amplitude = (0.2, 0.3)
    wide = data.copy_tree()
    wide.train.count += 1
    far = data.copy_tree()
    far.test.amplitude = (2.0, 2.5)
    base = suite.diagnose(system_id, data, budget="large")
    assert (base["system_id"], base["budget"]) == (system_id, "large")
    finer = base["finer_grid_scaled_mse"]
    assert suite.diagnose(system_id, wide, budget="large")["finer_grid_scaled_mse"] == (
        finer
    )
    assert suite.diagnose(system_id, far, budget="large")["finer_grid_scaled_mse"] > (
        finer
    )
    cfg.integration_error_limit = finer
    assert cfg.make().diagnose(system_id, data, budget="large") == base


def tiny_suite() -> BenchmarkSuite.Config:
    cfg = BenchmarkSuite.Config()
    cfg.data.seq_len = 6
    cfg.data.pred_len = 3
    cfg.data.synthetic.count = 11
    cfg.data.test.count = 7
    cfg.data.shifted.count = 9
    cfg.budgets = [
        ReferenceBudget.Config(train=4, validation=5),
        ReferenceBudget.Config(name="large", train=8, validation=10),
    ]
    first = BenchmarkRecipe.Config()
    first.study.method = RepeatForecast.Config()
    first.seeds = [11, 12]
    second = BenchmarkRecipe.Config()
    second.name = "zero"
    second.study.method = RepeatForecast.Config(factor=0.0)
    second.seeds = [11]
    cfg.recipes = [first, second]
    cfg.development = [SystemFamily.Config(seed=10, instances=1)]
    family = SystemFamily.Config()
    family.name = "cubic"
    family.reference.cubic = 0.4
    family.seed = 100
    family.instances = 2
    other = SystemFamily.Config()
    other.name = "sine"
    other.seed = 200
    other.instances = 1
    other.reference.corrections = [
        WeightedForce.Config(term=SineForce.Config(), coefficient=0.8),
    ]
    cfg.audit = [family, other]
    cfg.summary.resamples = 20
    return cfg


class RepeatForecast:
    class Config(Fig["RepeatForecast"]):
        factor: float = 1.0
        """Scale the repeated last observation."""

    def __init__(self, config: Config) -> None:
        self.factor = config.factor
        self.horizon = 0

    def fit(
        self,
        train: Windows,
        *,
        validation: Windows,
        synthetic: Windows,
        simulator: Oscillator,
    ) -> FitReport:
        del validation, synthetic
        assert simulator.config.cubic == 0
        self.horizon = train.label.shape[1]
        return {"updates": 0, "best_update": 0, "pretrain_updates": 0}

    def predict(self, media: Tensor) -> Tensor:
        return self.factor * media[:, -1:].expand(
            len(media),
            self.horizon,
            media.shape[-1],
        )


class TypeErrorForecast(RepeatForecast):
    class Config(Makes["TypeErrorForecast"], RepeatForecast.Config):
        """Fail at the adapter boundary after fitting."""

    @override
    def predict(self, media: Tensor) -> Tensor:
        del media
        raise TypeError("Upstream forecast shape changed.")


class RepeatedInitialStates(InitialStates):
    class Config(Makes["RepeatedInitialStates"], InitialStates.Config):
        """Give multiple trajectories the same initial state."""

    @override
    def sample(self) -> Tensor:
        return torch.zeros(self.config.count, 2)


class WrongContinuation(CorrectedOscillator):
    class Config(Makes2["WrongContinuation"], CorrectedOscillator.Config):
        """Produce history continuations inconsistent with complete rollouts."""

    @override
    def forecast_history(
        self,
        media: Tensor,
        *,
        steps: int,
        substeps: int | None = None,
    ) -> Tensor:
        return -super().forecast_history(media, steps=steps, substeps=substeps)


class InterruptedForecast(RepeatForecast):
    class Config(Makes["InterruptedForecast"], RepeatForecast.Config):
        """Interrupt a method attempt without turning it into a failed score."""

    @override
    def predict(self, media: Tensor) -> Tensor:
        del media
        raise KeyboardInterrupt


class _BoundStudy(BudgetStudy):
    class Config(Makes2["_BoundStudy"], BudgetStudy.Config):
        bindings: list[tuple[int, int, int | None]] = field(
            default_factory=list[tuple[int, int, int | None]],
        )
        """Inputs observed by each finalization of this study copy."""

        @override
        def finalize(self) -> Self:
            self.bindings.append((self.data.seq_len, self.data.train.count, self.seed))
            return super().finalize()


class _BoundData(ForecastData):
    class Config(Makes["_BoundData"], ForecastData.Config):
        binding: tuple[int, int] = (-1, -1)
        """Training count and stream seed at finalization."""

        finalizations: int = 0
        """Number of finalizations of this data copy."""

        @override
        def finalize(self) -> Self:
            self.binding = self.train.count, self.train.seed
            self.finalizations += 1
            return super().finalize()


class _BoundReference(CorrectedOscillator):
    class Config(Makes2["_BoundReference"], CorrectedOscillator.Config):
        bound_cubic: float = -1
        """Cubic coefficient observed during finalization."""

        bound_substeps: int = -1
        """Integration refinement observed during finalization."""

        finalizations: int = 0
        """Number of finalizations of this equation copy."""

        @override
        def finalize(self) -> Self:
            self.bound_cubic = self.cubic
            self.bound_substeps = self.substeps
            self.finalizations += 1
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if (config.bound_cubic, config.bound_substeps) != (
            config.cubic,
            config.substeps,
        ):
            raise ValueError("Equation inputs changed after finalization.")
        super().__init__(config)


class _ParentBoundData(ForecastData):
    class Config(Makes["_ParentBoundData"], ForecastData.Config):
        """Derive equation, geometry, and streams in the parent finalizer."""

        @override
        def finalize(self) -> Self:
            self.reference.damping = self.cheap.damping
            self.pred_len = 4
            for offset, stream in enumerate(
                (self.train, self.validation, self.test, self.shifted),
                start=1,
            ):
                stream.seed = 100 + offset
                stream.count = 3 + offset
            return super().finalize()


class _DevelopmentSuite(BenchmarkSuite):
    class Config(Makes["_DevelopmentSuite"], BenchmarkSuite.Config):
        @override
        def finalize(self) -> Self:
            self.phase = "development"
            return super().finalize()


class _CubicFamily(SystemFamily, LateBound):
    class Config(Makes["_CubicFamily"], SystemFamily.Config):
        @override
        def finalize(self) -> Self:
            self.reference.cubic = 0.4
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.bound_root: object | None = None

    @override
    def bind(self, root: object) -> None:
        self.bound_root = root


class _DerivedRecipe(BenchmarkRecipe):
    class Config(Makes["_DerivedRecipe"], BenchmarkRecipe.Config):
        @override
        def finalize(self) -> Self:
            self.seeds.append(17)
            return super().finalize()


class _SuiteOwner:
    class Config(Fig["_SuiteOwner"]):
        suite: BenchmarkSuite.Config = field(default_factory=BenchmarkSuite.Config)
        """Template owner finalized by an enclosing config."""

    def __init__(self, config: Config) -> None:
        self.suite = config.suite.make()


class _NonfiniteRefinement(CorrectedOscillator):
    class Config(Makes2["_NonfiniteRefinement"], CorrectedOscillator.Config):
        """Expose a nonfinite refined score after a valid ordinary rollout."""

    @override
    def forecast_history(
        self,
        media: Tensor,
        *,
        steps: int,
        substeps: int | None = None,
    ) -> Tensor:
        values = super().forecast_history(media, steps=steps, substeps=substeps)
        return values if substeps is None else torch.full_like(values, float("nan"))


class _SettlingOscillator(CorrectedOscillator):
    class Config(Makes2["_SettlingOscillator"], CorrectedOscillator.Config):
        """Bring every trajectory to rest after its initial state."""

    @override
    def forecast(
        self,
        state: Tensor,
        *,
        steps: int,
        substeps: int | None = None,
    ) -> Tensor:
        del substeps
        return torch.zeros(len(state), steps, state.shape[-1])


def _exactly(message: str) -> str:
    return f"^{re.escape(message)}$"


def _suite_logs(caplog: pytest.LogCaptureFixture) -> list[tuple[int, str]]:
    return [
        (level, message)
        for name, level, message in caplog.record_tuples
        if name == SUITE_LOGGER
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
