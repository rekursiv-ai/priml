"""Check the native study: family training, fresh inference, records and publication."""

from __future__ import annotations

from dataclasses import field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, NotRequired, Self, TypedDict, cast, override

import argparse
import gc
import json
import os
import pickle
import platform
import subprocess
import sys
import traceback

from configgle import Fig, InlineConfig, Makes, PartialConfig
from treekle import json_dumps, json_loads, to_plain

import numpy as np
import pytest
import torch

from priml.baselines.wellbore_geology import particles, pipeline
from priml.baselines.wellbore_geology.data import (
    FoldObservations,
    PredictionRows,
    RawWell,
    WellLoader,
    load_split,
)
from priml.baselines.wellbore_geology.inference import (
    FamilyArtifacts,
    PredictionBuilder,
    PredictionTable,
    SingleFamilyPrediction,
    read_table,
    write_table,
)
from priml.baselines.wellbore_geology.model import (
    DepthPosterior,
    SequenceModel,
    _rename_legacy_head,
    finalize_heads,
    mismatch_head,
    posterior_parameters,
    posterior_prediction,
)
from priml.baselines.wellbore_geology.particles import ParticlePrior, ParticleWell
from priml.baselines.wellbore_geology.pipeline import (
    FamilyPrediction,
    Flags,
    FreshInference,
    NativeFamilyRunner,
    WellboreStudy,
    _add_prediction_arguments,
    accumulate_prediction,
    family_prediction,
    fold_identity,
    fold_settings,
    predict_family,
    release_accelerator,
    train_family,
)
from priml.baselines.wellbore_geology.recipes import (
    Family,
    family_0729_v3,
    family_0803_v2,
)
from priml.baselines.wellbore_geology.testing import (
    tiny_family,
    write_study_inputs,
    write_training_wells,
)
from priml.baselines.wellbore_geology.train_loop import WellboreFoldLoop
from priml.baselines.wellbore_geology.train_step import WellboreTrainStep
from priml.model.conv import Conv2d
from priml.model.sequential import Sequential
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.runtime import SingleProcess, runtime_initialized
from priml.train.budget import WallBudget
from priml.train.ema import EMA
from priml.train.epoch_loop import EarlyStopping, first_periodic_and_last
from priml.train.grad_clip import GlobalNormClip
from priml.train.profiler import PhaseTimer


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from priml.baselines.wellbore_geology.folds import RelativeSurface


def test_flattened_fold_settings_retain_all_native_numerics() -> None:
    family = family_0729_v3().finalized()
    actual = fold_settings(family, index=11, training=(), validation=()).finalized()
    assert actual.seed == 18
    assert actual.max_epochs == 200
    assert isinstance(actual.early_stopping, EarlyStopping.Config)
    assert (actual.early_stopping.min_epochs, actual.early_stopping.patience) == (
        150,
        50,
    )
    assert actual.step.accumulate_grad_batches == 1
    assert actual.step.clip == GlobalNormClip.Config(max_norm=10.0)
    assert actual.step.dtype_autocast is torch.bfloat16
    assert actual.eval_epochs == PartialConfig(first_periodic_and_last, every=5)
    assert actual.dataset.loader.seed == 11_008
    assert actual.dataset.loader.dataset.streams.seed == 18
    assert isinstance(actual.runtime, SingleProcess.Config)
    assert actual.runtime.deterministic is False
    assert actual.runtime.float32_matmul_precision == "high"
    assert isinstance(family.training.runtime, SingleProcess.Config)
    family.training.runtime.deterministic = True
    family.training.runtime.float32_matmul_precision = "medium"
    changed = fold_settings(family, index=11, training=(), validation=())
    assert isinstance(changed.runtime, SingleProcess.Config)
    assert changed.runtime.deterministic is True
    assert changed.runtime.float32_matmul_precision == "medium"


def test_complete_repeat_major_checkpoint_identities() -> None:
    family = family_0729_v3()
    assert [fold_identity(family, index=index) for index in range(15)] == [
        f"repeat{repeat}_fold{fold}" for repeat in range(3) for fold in range(5)
    ]
    family.cv.repeats = 2
    assert fold_identity(family, index=5) == "repeat1_fold0"
    family.cv.repeats = 1
    assert fold_identity(family, index=2) == "fold2"


def test_empty_validation_partition_fails_before_model_construction(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    write_study_inputs(dataset, rows=13, test_wells=2)
    family = tiny_family(particle=False)
    family.dataset_directory = dataset
    raw = load_split(dataset / "train")
    with pytest.raises(
        ValueError,
        match=r"^Native OOF training requires a nonempty validation fold\.$",
    ):
        train_family(
            family,
            raw={"well0": raw["well0"]},
            output_directory=tmp_path / "unused",
        )


def test_fold_cleanup_preserves_cpu_and_flushes_the_declared_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def collect() -> int:
        events.append("collect")
        return 0

    def synchronize(device: str) -> None:
        events.append(f"synchronize:{device}")

    def empty_cache() -> None:
        events.append("empty")

    monkeypatch.setattr(gc, "collect", collect)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    release_accelerator("cpu")
    assert events == []
    release_accelerator("cuda:3")
    assert events == ["collect", "synchronize:cuda:3", "empty"]


def test_loader_construction_preserves_global_torch_draws_and_initial_model(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "dataset"
    write_study_inputs(directory, test_wells=2)
    names = tuple(load_split(directory / "train"))
    family = _fold_family().finalized()
    config = family.training.dataset.loader
    config.seed = 719
    config.dataset.streams.seed = 7
    observations = FoldObservations.Config()
    observations.directory = directory / "train"
    observations.geography = family.geography.copy_tree()
    observations.well_ids = observations.support_well_ids = names
    config.dataset.observations = observations
    torch.manual_seed(719)
    before = torch.get_rng_state().clone()
    loader = config.make().loader
    assert torch.equal(torch.get_rng_state(), before)
    after_data = family.training.step.model.make()
    after_data_rng = torch.get_rng_state().clone()
    torch.manual_seed(719)
    before_data = family.training.step.model.make()
    second = config.make().loader
    assert torch.equal(torch.get_rng_state(), after_data_rng)
    assert len(loader) == len(second)
    assert after_data.state_dict().keys() == before_data.state_dict().keys()
    for name, value in after_data.state_dict().items():
        assert torch.equal(value, before_data.state_dict()[name]), name


def test_finalized_family_resolves_a_fresh_complete_fold_horizon() -> None:

    family = family_0729_v3()
    family.training.max_epochs = 3
    family.training.step.accumulate_grad_batches = 2
    family.training.dataset.loader.batch_size = 2
    family.training.dataset.loader.drop_last = False
    family = family.finalized()
    names = ("well0", "well1", "well2", "well3", "well4")
    config = fold_settings(family, index=11, training=names, validation=())
    schedule = config.step.lr_schedule
    assert isinstance(schedule, RecursiveCosine.Config)
    assert schedule.T_max == 6
    original = family.training.dataset.loader.dataset.observations
    assert isinstance(original, FoldObservations.Config)
    assert original.well_ids == ()


@pytest.mark.parametrize("startup_seconds", [42.0, 271.0])
def test_cold_loop_startup_consumes_outer_allowance_and_expiration_closes_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    startup_seconds: float,
) -> None:

    elapsed = 10.0

    def clock() -> float:
        return elapsed

    initialize = WellboreFoldLoop.__init__
    train = WellboreFoldLoop.train
    caps: list[float] = []
    declared: list[tuple[float, bool]] = []

    def construct(loop: WellboreFoldLoop, config: WellboreFoldLoop.Config) -> None:
        nonlocal elapsed
        declared.append((config.max_time, config.evaluate_truncated))
        initialize(loop, config)
        elapsed += startup_seconds

    def run(loop: WellboreFoldLoop) -> None:
        caps.append(loop.max_time)
        train(loop)

    monkeypatch.setattr(WellboreFoldLoop, "__init__", construct)
    monkeypatch.setattr(WellboreFoldLoop, "train", run)
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    output = tmp_path / "trained"
    output.mkdir()
    family = _fold_family()
    family.first_n_folds = 1
    family.dataset_directory = dataset
    family.pf_directory = tmp_path / "pf"
    config = WallBudget.Config(seconds=300, reserve_evaluation_sec=30)
    config.clock = clock
    budget = config.make()
    if startup_seconds >= 270:
        with pytest.raises(TimeoutError, match="No training time remains"):
            train_family(
                family,
                raw=load_split(dataset / "train"),
                output_directory=output,
                budget=budget,
            )
        assert caps == []
    else:
        train_family(
            family,
            raw=load_split(dataset / "train"),
            output_directory=output,
            budget=budget,
        )
        assert caps == [228.0]
    assert declared == [(270.0, True)]
    assert not runtime_initialized()


def test_training_requires_the_family_dataset_directory(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match=r"^Training requires the family's dataset directory\.$",
    ):
        train_family(
            tiny_family(particle=False),
            raw={},
            output_directory=tmp_path / "unused",
        )


def test_training_requires_a_runtime_device(tmp_path: Path) -> None:
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    family = tiny_family(particle=False)
    family.dataset_directory = dataset
    assert isinstance(family.training.runtime, SingleProcess.Config)
    family.training.runtime.device = None
    with pytest.raises(
        ValueError,
        match=r"^Training requires the family's runtime device\.$",
    ):
        train_family(
            family,
            raw=load_split(dataset / "train"),
            output_directory=tmp_path / "unused",
        )


def test_particle_family_requires_a_cache_directory_or_a_prepared_cache(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    family = tiny_family(particle=True)
    family.dataset_directory = dataset
    raw = load_split(dataset / "train")
    with pytest.raises(
        ValueError,
        match=r"^Particle priors require the family's cache directory\.$",
    ):
        train_family(family, raw=raw, output_directory=tmp_path / "unused")
    family.pf_directory = tmp_path / "pf"
    with pytest.raises(FileNotFoundError, match="not prepared"):
        train_family(family, raw=raw, output_directory=tmp_path / "unused")
    finalized = family.finalized()
    assert finalized.particle is not None
    particles.prepare_particles(
        {},
        config=finalized.particle,
        directory=tmp_path / "pf/train",
        has_target=True,
    )
    with pytest.raises(
        FileNotFoundError,
        match=r"^Particle cache lacks 4 wells, such as well0\.$",
    ):
        train_family(family, raw=raw, output_directory=tmp_path / "unused")


def test_preparing_particles_is_charged_to_the_outer_budget(tmp_path: Path) -> None:
    """An expired allowance stops the preparation before it writes a record."""
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    family = tiny_family(particle=True)
    family.dataset_directory = dataset
    family.pf_directory = tmp_path / "pf"
    family.prepare_particles = True
    now = [0.0]
    config = WallBudget.Config(seconds=300, reserve_evaluation_sec=30)
    config.clock = partial(_now, now)
    budget = config.make()
    now[0] = 300.0
    with pytest.raises(TimeoutError, match="No training time remains"):
        train_family(
            family,
            raw=load_split(dataset / "train"),
            output_directory=tmp_path / "unused",
            budget=budget,
        )
    assert list((tmp_path / "pf/train").glob("*.npz")) == []


def test_a_fold_without_a_selected_state_keeps_its_last_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no state selected, the checkpoint is the model as it stands."""
    _selecting(monkeypatch, None)
    output = _one_fold(tmp_path)
    assert torch.load(output / "fold0.pt", weights_only=True)


def test_a_fold_saves_its_selected_state_not_its_last_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _selecting(monkeypatch, 0.0)
    with caplog.at_level("INFO", logger=pipeline.__name__):
        output = _one_fold(tmp_path)
    state = cast(
        "dict[str, torch.Tensor]",
        torch.load(output / "fold0.pt", weights_only=True),
    )
    assert all(not value.any() for value in state.values())
    assert caplog.messages == ["fold0: priml best_epoch=7, best_rmse=0.2500"]


def test_repeated_folds_average_each_row_and_look_its_curves_up_again() -> None:
    curves = {
        name: RawWell(
            well_id=name,
            horizontal={},
            reference_depth=np.asarray([0, 1, 2], dtype=np.float64),
            reference_gamma=np.asarray([0, 1, 4], dtype=np.float64),
        )
        for name in ("well0", "well1")
    }
    builder = PredictionBuilder.Config().make()
    tables = [
        builder.lookup_gamma(
            PredictionTable(
                rows=PredictionRows(
                    well_ids=(name, name),
                    submit_indices=np.asarray([4, 5], dtype=np.int64),
                    tvt=np.asarray([2 * repeat, 1], dtype=np.float32),
                    z=np.asarray([3, 4], dtype=np.float32),
                    target=np.asarray([1, 2], dtype=np.float32),
                ),
            ),
            curves=curves,
        )
        for repeat in range(2)
        for name in curves
    ]
    table = builder.average_repeats(tables, curves=curves, repeats=2)
    assert table.rows.well_ids == ("well0", "well0", "well1", "well1")
    np.testing.assert_array_equal(table.rows.submit_indices, [4, 5, 4, 5])
    np.testing.assert_array_equal(table.rows.tvt, np.ones(4, dtype=np.float32))
    np.testing.assert_array_equal(table.rows.target, [1, 2, 1, 2])
    lookups = [name for name in table.diagnostics if name.endswith("_lookup_GR")]
    assert lookups
    for name in lookups:
        assert np.isfinite(table.diagnostics[name]).any(), name
        np.testing.assert_array_equal(table.diagnostics[name], np.ones(4))


def test_a_fold_builds_unsummarized_rows_and_averages_them_over_its_curves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _selecting(monkeypatch, None)
    build, average = PredictionBuilder.build, PredictionBuilder.average_repeats
    summarized: list[bool] = []
    averaged: list[tuple[tuple[str, ...], int]] = []

    def recording_build(
        builder: PredictionBuilder,
        prediction: NDArray[np.float32],
        *,
        metadata: Sequence[dict[str, object]],
        include_target: bool,
        prior: Mapping[str, RelativeSurface],
        curves: Mapping[str, RawWell],
        summarize: bool,
    ) -> PredictionTable:
        summarized.append(summarize)
        return build(
            builder,
            prediction,
            metadata=metadata,
            include_target=include_target,
            prior=prior,
            curves=curves,
            summarize=summarize,
        )

    def recording_average(
        builder: PredictionBuilder,
        tables: Sequence[PredictionTable],
        *,
        curves: Mapping[str, RawWell],
        repeats: int,
    ) -> PredictionTable:
        averaged.append((tuple(curves), repeats))
        return average(builder, tables, curves=curves, repeats=repeats)

    monkeypatch.setattr(PredictionBuilder, "build", recording_build)
    monkeypatch.setattr(PredictionBuilder, "average_repeats", recording_average)
    _one_fold(tmp_path)
    assert summarized == [False]
    assert averaged == [(("well0", "well1", "well2", "well3"), 1)]


def _selecting(monkeypatch: pytest.MonkeyPatch, fill: float | None) -> None:
    """Skip training; select a state of ``fill`` everywhere, or none."""

    def unread(media: torch.Tensor) -> object:
        raise AssertionError(f"predicted {tuple(media.shape)} with the EMA shadow")

    def train(loop: WellboreFoldLoop) -> None:
        step = loop.native_step
        monkeypatch.setattr(step, "call_eval", unread)
        loop.best_epoch = 7
        loop.best_score = 0.25
        loop.best_state = (
            None
            if fill is None
            else {
                name: torch.full_like(value, fill)
                for name, value in step.model.state_dict().items()
            }
        )

    monkeypatch.setattr(WellboreFoldLoop, "train", train)


def _now(now: list[float]) -> float:
    return now[0]


def _one_fold(tmp_path: Path) -> Path:
    """Train the first fold of a plain family; return its output directory."""
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    output = tmp_path / "trained"
    output.mkdir()
    family = _fold_family()
    family.first_n_folds = 1
    family.dataset_directory = dataset
    train_family(family, raw=load_split(dataset / "train"), output_directory=output)
    return output


def _fold_family() -> Family.Config:
    """Keep native fold training with one encoder skip and no heartbeat threads."""
    family = tiny_family(particle=False)
    model = family.training.step.model
    assert isinstance(model, SequenceModel.Config)
    model.unet.channels_hidden = (2, 3)
    model.unet.backbone.network.blocks_per_stage = (1, 1)
    model.unet.up_blocks = model.unet.up_blocks[:1]
    family.training.phase_timer = PhaseTimer.Config(heartbeat_interval_sec=0)
    return family


def test_budget_expiring_before_any_update_is_a_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:

    def skip(loop: WellboreFoldLoop) -> None:
        del loop

    monkeypatch.setattr(WellboreFoldLoop, "train", skip)
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    output = tmp_path / "trained"
    output.mkdir()
    family = _fold_family()
    family.dataset_directory = dataset
    budget = WallBudget.Config(seconds=300, reserve_evaluation_sec=30).make()
    with pytest.raises(
        TimeoutError,
        match=r"^The outer budget expired before an optimizer update\.$",
    ):
        train_family(
            family,
            raw=load_split(dataset / "train"),
            output_directory=output,
            budget=budget,
        )
    assert not runtime_initialized()


def test_training_without_a_held_out_loader_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = fold_settings

    def unvalidated(
        family: Family.Config,
        *,
        index: int,
        training: Sequence[str],
        validation: Sequence[str],
    ) -> WellboreFoldLoop.Config:
        config = real(family, index=index, training=training, validation=validation)
        config.dataset.validation = None
        config.early_stopping = None
        return config

    monkeypatch.setattr(pipeline, "fold_settings", unvalidated)
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    output = tmp_path / "trained"
    output.mkdir()
    family = _fold_family()
    family.first_n_folds = 1
    family.dataset_directory = dataset
    with pytest.raises(
        ValueError,
        match=r"^Native OOF training requires validation observations\.$",
    ):
        train_family(family, raw=load_split(dataset / "train"), output_directory=output)


def test_fifteen_model_bin_mean_divides_each_model_in_insertion_order() -> None:
    pattern = (np.arange(12) % 7).reshape(2, 6).astype(np.float32)
    total = None
    for index in range(15):
        prediction = pattern / np.float32(11 + index) - np.float32(0.2) * (index % 3)
        total = accumulate_prediction(total, prediction, count=15)
    # Dividing once at the end, or in reverse order, rounds these bins differently.
    mean = [-0.20000002, -0.14086735, -0.08173467, -0.022602012, 0.03653065, 0.0956633]
    np.testing.assert_array_equal(
        total,
        np.asarray([mean, [0.15479596, *mean[:5]]], dtype=np.float32),
        strict=True,
    )


@pytest.mark.parametrize("count", [0, -1])
def test_model_bin_reduction_requires_a_positive_complete_count(count: int) -> None:
    with pytest.raises(ValueError, match="positive"):
        accumulate_prediction(None, np.zeros((2, 6), dtype=np.float32), count=count)


def test_single_model_mean_owns_its_complete_running_bins() -> None:
    prediction = np.asarray(
        [[1.25, -3.5, 7.125], [-2.5, 4.75, -8.625]],
        dtype=np.float32,
    )
    expected = prediction.copy()
    total = accumulate_prediction(None, prediction, count=1)
    assert total is not prediction
    np.testing.assert_array_equal(total, expected, strict=True)
    np.testing.assert_array_equal(prediction, expected, strict=True)


def test_inference_uses_native_config_all_checkpoint_paths_and_fresh_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> None:
        assert cwd == tmp_path
        assert check is True
        commands.append(command)

    monkeypatch.setattr("priml.baselines.wellbore_geology.pipeline.subprocess.run", run)
    cfg = FreshInference.Config()
    cfg.working_directory = tmp_path
    path = cfg.make().predict(
        configuration=tmp_path / "family.json",
        directory=tmp_path / "trained",
    )
    assert path == tmp_path / "trained/inference/submission_details.pqt"
    assert commands == [
        [
            sys.executable,
            "-m",
            "priml",
            "priml.baselines.wellbore_geology.pipeline.family_prediction",
            "--configuration",
            str(tmp_path / "family.json"),
            "--directory",
            str(tmp_path / "trained"),
            "--output",
            str(tmp_path / "trained/inference"),
        ],
    ]


def test_inference_rejects_empty_checkpoints_before_creating_outputs(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "trained"
    directory.mkdir()
    (directory / "checkpoints.json").write_text("[]")
    output = tmp_path / "inference"
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    with pytest.raises(ValueError, match="every selected checkpoint"):
        predict_family(family, directory=directory, output=output)
    assert not output.exists()


def test_fresh_inference_runs_from_the_checkout_that_holds_this_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directories: list[Path] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> None:
        del command, check
        directories.append(cwd)

    monkeypatch.setattr(subprocess, "run", run)
    FreshInference.Config().make().predict(
        configuration=tmp_path / "family.json",
        directory=tmp_path / "trained",
    )
    (root,) = directories
    module = Path(*pipeline.__name__.split(".")).with_suffix(".py")
    assert (root / module).samefile(pipeline.__file__)


@pytest.mark.parametrize(
    ("device", "declared", "batch_size"),
    [("cpu", -1, 2), ("cuda", 3, 3)],
)
def test_inference_loads_every_test_well_in_order_without_simulation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    declared: int,
    batch_size: int,
) -> None:
    write_study_inputs(tmp_path / "data", rows=13, test_wells=2)
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    family.inference.batch_size = declared
    assert isinstance(family.training.runtime, SingleProcess.Config)
    family.training.runtime.device = device
    config = _first_built(
        WellLoader,
        family=family,
        directory=_trained(tmp_path, {"fold0.pt": {}}),
        monkeypatch=monkeypatch,
    )
    assert isinstance(config, WellLoader.Config)
    assert config.pin_memory is (device == "cuda")
    assert config.batch_size == batch_size
    assert config.shuffle is config.drop_last is config.dataset.training is False
    assert config.dataset.streams.seed == family.seed
    assert config.dataset.transform.paths is None
    assert config.dataset.transform.images is None
    observations = config.dataset.observations
    assert isinstance(observations, FoldObservations.Config)
    assert observations.well_ids == ("well0", "well1")
    assert observations.leave_one_out is False


def test_inference_reads_the_prepared_test_cache_of_its_family(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_study_inputs(tmp_path / "data", rows=13, test_wells=2)
    family = tiny_family(particle=True)
    assert family.particle is not None
    family.particle = StillParticles.Config().update(family.particle)
    family.dataset_directory = tmp_path / "data"
    family.pf_directory = tmp_path / "pf"
    finalized = family.finalized()
    assert finalized.particle is not None
    particles.prepare_particles(
        load_split(tmp_path / "data/test"),
        config=finalized.particle,
        directory=tmp_path / "pf/test",
        has_target=False,
    )
    config = _first_built(
        WellLoader,
        family=family,
        directory=_trained(tmp_path, {"fold0.pt": {}}),
        monkeypatch=monkeypatch,
    )
    assert isinstance(config, WellLoader.Config)
    observations = config.dataset.observations
    assert isinstance(observations, FoldObservations.Config)
    assert observations.particle == particles.ParticleCache.Config(
        directory=tmp_path / "pf/test",
    )


def test_inference_steps_run_at_the_declared_precision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    family = _smoke_family(tmp_path / "data")
    family.training.step.dtype_autocast = torch.float16
    family.inference.dtype_autocast = torch.bfloat16
    config = _first_built(
        WellboreTrainStep,
        family=family,
        directory=_trained(tmp_path, {"fold0.pt": {}}),
        monkeypatch=monkeypatch,
    )
    assert isinstance(config, WellboreTrainStep.Config)
    assert config.dtype_autocast is torch.bfloat16


def _first_built(
    kind: type,
    *,
    family: Family.Config,
    directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> object:
    """Return the config inference hands the first ``kind`` it builds."""
    seen: list[object] = []

    def construct(self: object, config: object) -> None:
        del self
        seen.append(config)
        raise InterruptedError

    monkeypatch.setattr(kind, "__init__", construct)
    with pytest.raises(InterruptedError):
        predict_family(family, directory=directory, output=directory / "inference")
    return seen[0]


def _trained(tmp_path: Path, states: Mapping[str, object]) -> Path:
    """Write a family run directory holding ``states`` as its checkpoints."""
    directory = tmp_path / "trained"
    directory.mkdir(exist_ok=True)
    for filename, state in states.items():
        torch.save(state, directory / filename)
    (directory / "checkpoints.json").write_text(json.dumps(list(states)))
    return directory


def _smoke_family(dataset: Path) -> Family.Config:
    """Return a plain family of posterior heads alone, reading two test wells."""
    write_study_inputs(dataset, rows=13, test_wells=2)
    family = tiny_family(particle=False)
    features = family.training.dataset.loader.dataset.transform.features
    features.target_rows = 9
    features.reference_columns = 6
    family.training.step.model = SmokeModel.Config()
    family.dataset_directory = dataset
    return family


def _smoke_state(family: Family.Config, *, seed: int) -> dict[str, torch.Tensor]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return dict(family.finalized().training.step.model.make().state_dict())


def _smoke_prediction(
    family: Family.Config,
    states: Mapping[str, object],
    *,
    tmp_path: Path,
    name: str,
) -> NDArray[np.float32]:
    """Return the normalized rows inferred from ``states``."""
    path = predict_family(
        family,
        directory=_trained(tmp_path, states),
        output=tmp_path / "inference" / name,
    )
    return read_table(path).diagnostics["pred"].astype(np.float32)


def test_inference_averages_the_selected_states(tmp_path: Path) -> None:
    family = _smoke_family(tmp_path / "data")
    states = {name: _smoke_state(family, seed=seed) for seed, name in enumerate("ab")}
    first, second = (
        _smoke_prediction(family, {name: state}, tmp_path=tmp_path, name=name)
        for name, state in states.items()
    )
    both = _smoke_prediction(family, states, tmp_path=tmp_path, name="both")
    assert not np.allclose(first, second, atol=1e-3)
    np.testing.assert_allclose(both, (first + second) / 2, atol=1e-5)


def test_inference_reads_the_selected_state_under_any_averaging_policy(
    tmp_path: Path,
) -> None:
    family = _smoke_family(tmp_path / "data")
    states = {"fold0.pt": _smoke_state(family, seed=0)}
    selected = _smoke_prediction(family, states, tmp_path=tmp_path, name="selected")
    family.inference.ema = EMA.Config()
    averaged = _smoke_prediction(family, states, tmp_path=tmp_path, name="averaged")
    np.testing.assert_array_equal(averaged, selected)


def test_inference_refuses_an_incomplete_checkpoint(tmp_path: Path) -> None:
    family = _smoke_family(tmp_path / "data")
    state = _smoke_state(family, seed=0)
    state.popitem()
    with pytest.raises(RuntimeError, match="Missing key"):
        _smoke_prediction(family, {"fold0.pt": state}, tmp_path=tmp_path, name="run")


def test_inference_refuses_a_checkpoint_that_unpickles_a_class(tmp_path: Path) -> None:
    family = _smoke_family(tmp_path / "data")
    states = {"fold0.pt": {"weight": tmp_path}}
    with pytest.raises(pickle.UnpicklingError):
        _smoke_prediction(family, states, tmp_path=tmp_path, name="run")


@pytest.mark.parametrize(
    "output",
    ["data", "pf", "trained/checkpoints.json", "trained/fold0.pt"],
)
def test_inference_never_writes_over_its_inputs(tmp_path: Path, output: str) -> None:
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    family.pf_directory = tmp_path / "pf"
    with pytest.raises(ValueError, match="protected input"):
        predict_family(
            family,
            directory=_trained(tmp_path, {"fold0.pt": {}}),
            output=tmp_path / output,
        )


def test_inference_refuses_an_existing_output(tmp_path: Path) -> None:
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    output = tmp_path / "inference"
    output.mkdir()
    with pytest.raises(FileExistsError):
        predict_family(
            family,
            directory=_trained(tmp_path, {"fold0.pt": {}}),
            output=output,
        )


def test_inference_never_reads_the_pretrained_backbone_again(tmp_path: Path) -> None:
    """The selected states hold every weight; the pretrained file may be gone."""
    dataset = tmp_path / "data"
    write_study_inputs(dataset, test_wells=2)
    family = tiny_family(particle=False)
    family.dataset_directory = dataset
    assert isinstance(family.training.step.model, SequenceModel.Config)
    unet = family.training.step.model.unet
    unet.channels_hidden = unet.channels_hidden[:1]
    unet.backbone.network.blocks_per_stage = (1,)
    unet.up_blocks = []
    model = family.finalized().training.step.model
    directory = tmp_path / "trained"
    directory.mkdir()
    torch.save(model.make().state_dict(), directory / "fold0.pt")
    (directory / "checkpoints.json").write_text('["fold0.pt"]')
    family.training.step.model.unet.backbone.checkpoint = tmp_path / "gone.safetensors"
    path = predict_family(family, directory=directory, output=tmp_path / "inference")
    assert len(read_table(path).rows.tvt) == 2 * 29


def test_inference_main_deserializes_the_complete_native_family(tmp_path: Path) -> None:
    config = tmp_path / "family.json"
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    config.write_text(json_dumps(family))
    directory = tmp_path / "trained"
    directory.mkdir()
    (directory / "checkpoints.json").write_text("[]")
    command: list[str] = []
    for name, path in (
        ("configuration", config),
        ("directory", directory),
        ("output", tmp_path / "inference"),
    ):
        command.extend((f"--{name}", str(path)))
    with pytest.raises(ValueError, match="every selected checkpoint"):
        FamilyPrediction.Config().make().run(*command)


def test_fresh_main_deserializes_and_forwards_every_declared_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    family_config = tiny_family(particle=True)
    configuration = tmp_path / "family.json"
    configuration.write_text(json_dumps(family_config))
    calls: list[tuple[Family.Config, dict[str, object]]] = []

    def record(family: Family.Config, **paths: object) -> Path:
        calls.append((family, paths))
        return tmp_path / "prediction.pqt"

    paths = {name: tmp_path / name for name in ("directory", "output")}
    command = [
        argument
        for name, path in {"configuration": configuration, **paths}.items()
        for argument in (f"--{name}", str(path))
    ]
    monkeypatch.setattr(
        "priml.baselines.wellbore_geology.pipeline.predict_family",
        record,
    )
    FamilyPrediction.Config().make().run(*command)
    assert len(calls) == 1
    actual, forwarded = calls[0]
    assert to_plain(actual) == to_plain(family_config), actual.udiff(
        family_config,
        finalize=False,
        color=False,
    )
    assert forwarded == {"directory": paths["directory"], "output": paths["output"]}


def test_fresh_cli_requires_all_input_and_output_paths(tmp_path: Path) -> None:
    parser = argparse.ArgumentParser()
    _add_prediction_arguments(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([])
    command = [
        argument
        for name in ("configuration", "directory", "output")
        for argument in (f"--{name}", str(tmp_path / name))
    ]
    flags = cast("Flags", parser.parse_args(command))
    assert flags.configuration == tmp_path / "configuration"
    assert flags.directory == tmp_path / "directory"
    assert flags.output == tmp_path / "output"


def test_fresh_entry_point_reports_missing_paths(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match=r"^2$"):
        family_prediction().make().run()
    error = capsys.readouterr().err
    for name in ("configuration", "directory", "output"):
        assert f"--{name}" in error


def test_inference_requires_the_family_dataset_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset directory and device"):
        predict_family(
            tiny_family(particle=False),
            directory=tmp_path / "trained",
            output=tmp_path / "inference",
        )


def test_particle_inference_requires_a_cache_directory(tmp_path: Path) -> None:
    directory = tmp_path / "trained"
    directory.mkdir()
    (directory / "checkpoints.json").write_text(json.dumps(["fold0.pt"]))
    (directory / "fold0.pt").write_bytes(b"")
    write_study_inputs(tmp_path / "data", test_wells=2)
    particle = tiny_family(particle=True)
    particle.dataset_directory = tmp_path / "data"
    with pytest.raises(ValueError, match="cache directory"):
        predict_family(particle, directory=directory, output=tmp_path / "inference")


def test_particle_inference_requires_a_prepared_test_cache(tmp_path: Path) -> None:
    directory = tmp_path / "trained"
    directory.mkdir()
    (directory / "checkpoints.json").write_text(json.dumps(["fold0.pt"]))
    (directory / "fold0.pt").write_bytes(b"")
    write_study_inputs(tmp_path / "data", test_wells=2)
    particle = tiny_family(particle=True)
    particle.dataset_directory = tmp_path / "data"
    particle.pf_directory = tmp_path / "pf"
    with pytest.raises(FileNotFoundError, match="not prepared"):
        predict_family(particle, directory=directory, output=tmp_path / "inference")


_CWD: Final[Path] = Path(__file__).resolve().parent


class Receipt(TypedDict):
    """Shared durable receipt with caller-owned wellbore metadata."""

    status: str
    budget_seconds: float
    elapsed_seconds: float
    metadata: dict[str, object]
    error: NotRequired[str]


class RecordingFamilyRunner:
    """Provide complete native artifact files at the study's external family seam."""

    class Config(Fig["RecordingFamilyRunner"]):
        fail: bool = False
        """Raise the injected external family failure before publication."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(
        self,
        family: Family.Config,
        *,
        output_directory: Path,
        budget: WallBudget | None,
    ) -> FamilyArtifacts:
        """Publish complete native probe rows for the configured study caller."""
        runtime = family.training.runtime
        assert isinstance(runtime, SingleProcess.Config)
        assert runtime.device == "cpu"
        if self.config.fail:
            raise ValueError("native family failed")
        output_directory.mkdir()
        (output_directory / "budget.txt").write_text(
            "none" if budget is None else str(budget.seconds),
        )
        rows = PredictionRows(
            well_ids=("well0", "well1", "well2", "well3"),
            submit_indices=np.asarray([4, 4, 4, 4], dtype=np.int64),
            tvt=np.asarray([0.25, 0.5, 0.75, 1], dtype=np.float32),
            z=np.zeros(4, dtype=np.float32),
            target=np.zeros(4, dtype=np.float32),
        )
        oof, test = output_directory / "oof.parquet", output_directory / "test.parquet"
        write_table(oof, PredictionTable(rows=rows))
        write_table(test, PredictionTable(rows=rows))
        return FamilyArtifacts(oof=oof, test=test)


class SmokeModel(DepthPosterior):
    """The real posterior heads, reading the input planes where the U-Net's would be."""

    class Config(Fig["SmokeModel"]):
        channels_in: int = -1
        """Input feature planes; -1 inherits the family's."""

        channels_hidden: int = -1
        """Features the heads read; the input planes themselves."""

        dropout: float = -1.0
        """No dropout site of its own; negative keeps the head's."""

        reference_columns: int = -1
        """Candidate depth bins; -1 inherits the family's."""

        reference_window: float = -1.0
        """Half-width of the candidate interval; negative inherits the family's."""

        target_stats: tuple[float, float] | None = None
        """Regression center and scale; None inherits the family's."""

        proj_out: Conv2d.Config = field(
            default_factory=lambda: Conv2d.Config(
                kernel_size=1,
                bias=True,
                init_bias=None,
            ),
        )
        """Shared alignment and regression logits."""

        unet_gr_rmse_head: Sequential.Config = field(default_factory=mismatch_head)
        """Auxiliary gamma-ray mismatch prediction head."""

        @override
        def finalize(self) -> Self:
            self.channels_hidden = self.channels_in
            finalize_heads(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.proj_out, raw_axis, axis, mismatch = posterior_parameters(config)
        self.register_buffer("typewell_tvt_axis_raw", raw_axis, persistent=False)
        self.typewell_tvt_axis: torch.Tensor
        self.register_buffer("typewell_tvt_axis", axis, persistent=False)
        self.unet_gr_rmse_head = mismatch
        self.register_load_state_dict_pre_hook(_rename_legacy_head)

    @override
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the real posterior heads applied directly to the input planes."""
        return posterior_prediction(
            self.features(x),
            projection=self.proj_out,
            depth_axis=self.typewell_tvt_axis,
            mismatch_head=self.unet_gr_rmse_head,
        )

    @override
    def features(self, x: torch.Tensor) -> torch.Tensor:
        return x


class StillParticles(ParticlePrior):
    """Uniform posteriors in place of the filter; windows and caches stay real."""

    class Config(Makes["StillParticles"], ParticlePrior.Config, kw_only=True):
        """The parent's recipe, so the cache manifest is the real one."""

    @override
    def _suffix(
        self,
        well: ParticleWell,
        *,
        last: int,
        anchor: float,
        rows: int,
    ) -> tuple[list[NDArray[np.float32]], list[NDArray[np.float32]]]:
        del well, last
        steps = -(-rows // self.config.tracking.merge_rows)
        columns = self.config.reference_columns
        uniform = np.full((steps, columns), 1 / columns, dtype=np.float32)
        still = np.full(steps, anchor, dtype=np.float32)
        return [uniform.copy() for _ in range(3)], [still.copy() for _ in range(2)]


class InProcessInference:
    """Exercise complete native reconstruction while isolating process startup."""

    class Config(Fig["InProcessInference"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def predict(self, *, configuration: Path, directory: Path) -> Path:
        """Run every real inference stage from its serialized native config."""
        family = Family.Config.deserialize(json_loads(configuration.read_text()))
        return predict_family(
            family,
            directory=directory,
            output=directory / "inference",
        )


def test_declared_output_templates_resolve_without_touching_the_filesystem(
    tmp_path: Path,
) -> None:
    config = WellboreStudy.Config(base_dir=tmp_path, experiment_name="exp005")
    resolved = config.finalized()
    assert resolved.working_dir == tmp_path / "runs/wellbore_geology/exp005"
    assert resolved.pf_directory == tmp_path / "caches/wellbore_geology/exp005-pf"
    assert not (tmp_path / "runs").exists()
    assert resolved.copy_tree().finalized() == resolved
    config.working_dir = tmp_path / "explicit-run"
    config.pf_directory = tmp_path / "explicit-cache"
    explicit = config.finalized()
    assert explicit.working_dir == config.working_dir
    assert explicit.pf_directory == config.pf_directory


def test_real_native_family_trains_a_fold_and_reconstructs_every_test_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "data"
    write_study_inputs(dataset, rows=13, test_wells=2)
    family = tiny_family(particle=True)
    features = family.training.dataset.loader.dataset.transform.features
    features.target_rows = 9
    features.reference_columns = 6
    assert family.particle is not None
    family.particle.particles = family.particle.seeds = family.particle.paths = 2
    # The pipeline is the subject, so its two costly pieces are stand-ins: the
    # U-Net is model_test's, and the particle filter is particles_test's. Every
    # fold, and the rows of every fold, is the subject of
    # test_repeated_folds_average_each_row_and_look_its_curves_up_again.
    family.training.step.model = SmokeModel.Config()
    family.training.phase_timer = PhaseTimer.Config(heartbeat_interval_sec=0)
    assert family.particle is not None
    family.particle = StillParticles.Config().update(family.particle)
    family.cv.extra_trials = 1
    family.first_n_folds = 1
    family.prepare_particles = True
    family.dataset_directory = dataset
    family.pf_directory = tmp_path / "pf"
    config = NativeFamilyRunner.Config()
    config.inference = InProcessInference.Config()
    copies = _counting_copies(monkeypatch, WellboreFoldLoop.Config)
    artifacts = config.make().run(
        family,
        output_directory=tmp_path / "trained",
        budget=WallBudget.Config(seconds=300, reserve_evaluation_sec=30).make(),
    )
    assert artifacts.oof.name == "oof_df.pqt"
    assert artifacts.test.name == "submission_details.pqt"
    assert json_loads(
        (tmp_path / "trained/checkpoints.json").read_text(),
        list[str],
    ) == ["fold0.pt"]
    summaries = json_loads(
        (tmp_path / "trained/folds.json").read_text(),
        list[dict[str, object]],
    )
    assert [record["fold"] for record in summaries] == ["fold0"]
    assert [record["best_epoch"] for record in summaries] == [1]
    for path, target_present, wells in (
        (artifacts.oof, True, 2),
        (artifacts.test, False, 2),
    ):
        table = read_table(path)
        assert len(table.rows.tvt) == wells * (13 - 4)
        assert len(set(table.rows.well_ids)) == wells
        assert table.rows.tvt.dtype == np.float32
        assert (table.rows.target is not None) is target_present
        assert np.count_nonzero(~np.isfinite(table.rows.tvt)) == 0
        assert "pred_lookup_GR" in table.diagnostics
        assert "geo_prior_TVT" in table.diagnostics
        assert "PF_TVT" in table.diagnostics
        assert "geo_nbr_distance_q10" in table.diagnostics
    assert len(list((tmp_path / "pf/train").glob("*.npz"))) == 4
    assert len(list((tmp_path / "pf/test").glob("*.npz"))) == 2
    for split, has_target in (("train", True), ("test", False)):
        record = particles.read_particle_cache(tmp_path / "pf" / split / "well0.npz")
        assert bool(np.asarray(record["target_mask"]).any()) is has_target
    assert read_table(artifacts.oof).column_order[-1] == "geo_nbr_distance_q10"
    folds = (tmp_path / "trained/folds.json").read_text()
    assert folds.startswith('[\n  {\n    "fold": "fold0",\n    "best_score": ')
    assert [list(record) for record in summaries] == [
        ["fold", "best_score", "best_epoch", "validation"],
    ]
    assert copies == [
        "train_family:family = family.finalized()",
        "fold_settings:config = family.training.copy_tree()",
        "train_family:loop = configuration.make()",
        "predict_family:family = family.finalized()",
    ]


def _counting_copies(
    monkeypatch: pytest.MonkeyPatch,
    kind: type[WellboreFoldLoop.Config],
) -> list[str]:
    """Record each copy of a ``kind`` tree, named for the frame that asked."""
    copies: list[str] = []
    copy_tree = kind.copy_tree

    def counted(
        self: WellboreFoldLoop.Config,
        visited: dict[int, object] | None = None,
    ) -> WellboreFoldLoop.Config:
        frames = traceback.extract_stack()[:-1]
        own = [
            frame for frame in frames if Path(frame.filename).resolve().parent == _CWD
        ]
        copies.append(f"{_source_name(own[-1].name)}:{own[-1].line}")
        return copy_tree(self, visited)

    monkeypatch.setattr(kind, "copy_tree", counted)
    return copies


def _source_name(frame: str) -> str:
    """Return a function's name as written, undoing mutmut's ``x_<name>__mutmut_<N>``."""
    name, mutated, _ = frame.partition("__mutmut_")
    if not mutated:
        return frame
    return name.rpartition("ǁ")[2] if name.startswith("xǁ") else name.removeprefix("x_")


def _recorded_study(
    tmp_path: Path,
    *,
    fail: bool = False,
    budget: bool = True,
) -> WellboreStudy.Config:
    cfg = WellboreStudy.Config()
    cfg.device = "cpu"
    cfg.dataset_directory = tmp_path / "data"
    cfg.working_dir = tmp_path / "run"
    cfg.pf_directory = tmp_path / "pf"
    cfg.families = [tiny_family(particle=True)]
    if budget:
        cfg.budget = WallBudget.Config(seconds=300, reserve_evaluation_sec=30)
    cfg.runner = RecordingFamilyRunner.Config(fail=fail)
    cfg.results.prediction = SingleFamilyPrediction.Config()
    write_training_wells(cfg.dataset_directory / "train")
    write_training_wells(cfg.dataset_directory / "test")
    (cfg.dataset_directory / "sample_submission.csv").write_text(
        "id,tvt\nwell3_4,0\nwell0_4,0\nwell2_4,0\nwell1_4,0\n",
    )
    return cfg


@pytest.mark.parametrize("fail", [False, True])
def test_study_records_measured_publication_and_external_family_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    _stub_config_text(monkeypatch)
    cfg = _recorded_study(tmp_path, fail=fail)
    run = tmp_path / "run"
    if fail:
        with pytest.raises(ValueError, match="native family failed"):
            cfg.make().run()
    else:
        cfg.make().run()
    record = json_loads((run / "run.json").read_text(), Receipt)
    assert record["status"] == ("failed" if fail else "complete")
    metadata = record["metadata"]
    assert metadata["train_wells"] == metadata["test_wells"] == 4
    assert metadata["metric_direction"] == "minimize"
    if fail:
        assert "error" in record
        assert record["error"] == "ValueError: native family failed"
    else:
        assert metadata["metrics"] == {
            "rmse": ((0.25**2 + 0.5**2 + 0.75**2 + 1) / 4) ** 0.5,
        }
        assert (run / "submission.csv").exists()
    with pytest.raises(FileExistsError):
        cfg.make().run()


def test_missing_inputs_fail_before_output_creation(tmp_path: Path) -> None:
    cfg = WellboreStudy.Config()
    cfg.families = [tiny_family(particle=True)]
    cfg.dataset_directory = tmp_path / "missing"
    cfg.working_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="No paired well CSVs"):
        cfg.make().run()
    assert not cfg.working_dir.exists()


def test_study_requires_a_complete_family_before_creating_outputs(
    tmp_path: Path,
) -> None:
    config = WellboreStudy.Config()
    config.working_dir = tmp_path / "unused"
    with pytest.raises(
        ValueError,
        match=r"^A wellbore study requires at least one complete family\.$",
    ):
        config.make().run()
    assert not config.working_dir.exists()


def test_pprint_needs_neither_datasets_nor_pretrained_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = WellboreStudy.Config()
    cfg.families = [family_0803_v2()]
    cfg.dataset_directory = tmp_path / "missing"
    cfg.working_dir = tmp_path / "run"
    monkeypatch.setattr(WellboreStudy.Config, "pprint", _stub_pprint)
    cfg.make().run("--pprint")
    assert capsys.readouterr().out == "stub config\n"
    assert not cfg.working_dir.exists()


def _no_flush(descriptor: int) -> None:
    del descriptor


def _stub_pformat(config: WellboreStudy.Config, **kwargs: object) -> str:
    del config, kwargs
    return "stub config\n"


def _stub_pprint(config: WellboreStudy.Config, **kwargs: object) -> None:
    del config, kwargs
    sys.stdout.write("stub config\n")


def _stub_config_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the two config renderers and disk flushes of a study run."""
    monkeypatch.setattr(os, "fsync", _no_flush)
    monkeypatch.setattr(WellboreStudy.Config, "pformat", _stub_pformat)
    monkeypatch.setattr(WellboreStudy.Config, "pprint", _stub_pprint)


@pytest.mark.parametrize("budget", [True, False])
def test_receipt_names_the_study_scope_and_forwards_the_outer_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget: bool,
) -> None:
    cfg = _recorded_study(tmp_path, budget=budget)
    seen: list[object] = []

    def pformat(config: WellboreStudy.Config, **kwargs: object) -> str:
        del config
        seen.append(kwargs.get("hide_default_values", "unset"))
        return "stub config\n"

    monkeypatch.setattr(os, "fsync", _no_flush)
    monkeypatch.setattr(WellboreStudy.Config, "pformat", pformat)
    cfg.make().run()
    assert seen == [False]
    run = tmp_path / "run"
    metadata = json_loads((run / "run.json").read_text(), Receipt)["metadata"]
    assert metadata["schema_version"] == 1
    assert metadata["study"] == "wellbore_geology"
    assert metadata["experiment"] == "exp000"
    assert metadata["reference_revision"] == cfg.reference_revision
    assert metadata["competition"] == "rogii-wellbore-geology-prediction"
    assert metadata["metric"] == "rmse"
    assert metadata["device"] == "cpu"
    assert metadata["host"] == platform.node()
    assert metadata["outer_budget_sec"] == (300 if budget else None)
    timing_scope = metadata["timing_scope"]
    assert isinstance(timing_scope, str)
    assert timing_scope.startswith("Study.run including cold preprocessing")
    assert timing_scope.endswith("excludes downloads and launcher imports")
    assert (run / "0803_V2/budget.txt").read_text() == ("300" if budget else "none")
    assert (run / "config.txt").read_text() == "stub config\n"


def test_run_creates_missing_parents_and_protects_its_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_config_text(monkeypatch)
    cfg = _recorded_study(tmp_path)
    cfg.working_dir = tmp_path / "deep/new/run"
    cfg.make().run()
    assert (tmp_path / "deep/new/run/run.json").exists()
    inside = _recorded_study(tmp_path / "other")
    assert isinstance(inside.dataset_directory, Path)
    inside.working_dir = inside.dataset_directory
    with pytest.raises(ValueError, match="data"):
        inside.make().run()
    cache = _recorded_study(tmp_path / "third")
    cache.working_dir = cache.pf_directory
    with pytest.raises(ValueError, match="pf"):
        cache.make().run()


@pytest.mark.parametrize("prepares", [True, False])
def test_budgeted_cold_run_rejects_only_a_used_cache_it_will_prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prepares: bool,
) -> None:
    _stub_config_text(monkeypatch)
    cfg = _recorded_study(tmp_path)
    cfg.families[0].prepare_particles = prepares
    used = tmp_path / "pf/0803_V2"
    used.mkdir(parents=True)
    (used / "old.npz").write_bytes(b"")
    if prepares:
        with pytest.raises(FileExistsError, match="empty PF cache"):
            cfg.make().run()
    else:
        cfg.make().run()


def test_unbudgeted_run_never_checks_for_a_cold_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_config_text(monkeypatch)
    cfg = _recorded_study(tmp_path, budget=False)
    cfg.families[0].prepare_particles = True
    used = tmp_path / "pf/0803_V2"
    used.mkdir(parents=True)
    (used / "old.npz").write_bytes(b"")
    cfg.make().run()


def test_run_help_describes_the_study_and_pprint_shows_every_default(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = _recorded_study(tmp_path)
    with pytest.raises(SystemExit):
        cfg.make().run("--help")
    assert "Train the complete native study" in capsys.readouterr().out
    cfg.make().run("--pprint")
    assert "prepare_particles=False" in capsys.readouterr().out


class RecordingInference:
    """Return a fixed artifact path, recording each serialized configuration read."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Path]] = []

    def predict(self, *, configuration: Path, directory: Path) -> Path:
        """Record the configuration text and directory; return a test artifact."""
        self.calls.append((configuration.read_text(), directory))
        return directory / "test.pqt"


def test_native_runner_serializes_the_family_and_forwards_its_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    family = tiny_family(particle=False)
    family.dataset_directory = tmp_path / "data"
    write_training_wells(family.dataset_directory / "train", count=2)
    budget = WallBudget.Config(seconds=300).make()
    trained: list[tuple[tuple[str, ...], Path, WallBudget | None]] = []

    def train(
        config: Family.Config,
        *,
        raw: dict[str, RawWell],
        output_directory: Path,
        budget: WallBudget | None,
    ) -> Path:
        assert config is family
        trained.append((tuple(raw), output_directory, budget))
        return output_directory / "oof.pqt"

    monkeypatch.setattr(pipeline, "train_family", train)
    inference = RecordingInference()
    config = NativeFamilyRunner.Config()
    config.inference = InlineConfig(lambda: inference)
    output = tmp_path / "missing/family"
    artifacts = config.make().run(family, output_directory=output, budget=budget)
    assert artifacts == FamilyArtifacts(
        oof=output / "oof.pqt",
        test=output / "test.pqt",
    )
    assert trained == [(("well0", "well1"), output, budget)]
    assert inference.calls == [(json_dumps(family, indent=2), output)]
    assert (output / "family.json").read_text() == json_dumps(family, indent=2)


def test_native_runner_requires_the_family_dataset_directory(tmp_path: Path) -> None:
    runner = NativeFamilyRunner.Config().make()
    with pytest.raises(
        ValueError,
        match=r"^A native family requires its dataset directory\.$",
    ):
        runner.run(
            tiny_family(particle=False),
            output_directory=tmp_path / "unused",
            budget=None,
        )
    assert not (tmp_path / "unused").exists()


def test_native_runner_preserves_an_existing_family_run(tmp_path: Path) -> None:
    family = Family.Config()
    family.dataset_directory = tmp_path / "data"
    output = tmp_path / "trained"
    output.mkdir()
    configuration = output / "family.json"
    configuration.write_text("original family configuration\n")
    runner = NativeFamilyRunner.Config().make()

    with pytest.raises(FileExistsError):
        runner.run(family, output_directory=output, budget=None)

    assert configuration.read_text() == "original family configuration\n"
    assert sorted(path.name for path in output.iterdir()) == ["family.json"]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
