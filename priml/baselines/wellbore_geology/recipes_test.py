"""Require typed complete public family settings and native geometry propagation."""

from collections.abc import Callable
from pathlib import Path

from configgle import PartialConfig

import pytest
import torch

from priml.baselines.wellbore_geology.data import (
    FixedNanPattern,
    FoldObservations,
    ParticleFeatures,
    SampledNanPattern,
)
from priml.baselines.wellbore_geology.folds import GeographicCV
from priml.baselines.wellbore_geology.inference import SurfaceSmoothing
from priml.baselines.wellbore_geology.metrics import PooledRMSE
from priml.baselines.wellbore_geology.particles import ParticleCache, ParticlePrior
from priml.baselines.wellbore_geology.recipes import (
    Family,
    _model,
    _paths,
    _stopping,
    family_0719_v1,
    family_0724_v1,
    family_0729_v3,
    family_0801_v1,
    family_0801_v2,
    family_0803_v2,
)
from priml.baselines.wellbore_geology.testing import ProbeModel
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.optimizers.parameter_filter import everything
from priml.runtime import CudnnSingleProcess
from priml.train.ema import EMA, average_floating_state, average_persistent_buffers
from priml.train.epoch_loop import EarlyStopping, first_periodic_and_last
from priml.train.grad_clip import GlobalNormClip
from priml.train.train_loop import TrainLoop
from priml.train.train_step import TrainStep


def test_complete_public_training_schedules() -> None:
    families = [
        factory()
        for factory in (
            family_0719_v1,
            family_0724_v1,
            family_0729_v3,
            family_0801_v1,
            family_0801_v2,
            family_0803_v2,
        )
    ]
    assert {
        family.name: (
            family.training.max_epochs,
            _stopping(family).min_epochs,
            _stopping(family).patience,
            family.training.dataset.loader.batch_size,
            family.training.dataset.validation_batch_size,
            family.training.step.accumulate_grad_batches,
            family.cv.repeats,
            family.cv.folds,
            family.cv.split_seed,
        )
        for family in families
    } == {
        "0719_V1": (300, 170, 30, 16, 32, 1, 3, 5, 33),
        "0724_V1": (300, 170, 30, 16, 16, 1, 3, 5, 33),
        "0729_V3": (200, 150, 50, 16, 16, 1, 3, 5, 2233),
        "0801_V1": (300, 170, 50, 16, 16, 1, 3, 5, 42),
        "0801_V2": (300, 170, 50, 16, 16, 1, 3, 5, 42),
        "0803_V2": (200, 170, 50, 16, 16, 1, 3, 5, 42),
    }


def test_family_geometry_reaches_every_native_consumer() -> None:
    config = family_0803_v2()
    features = config.training.dataset.loader.dataset.transform.features
    features.prefix_rows = 12
    features.target_rows = 54
    features.downsample = 3
    features.reference_columns = 20
    features.reference_window = 24
    features.target_stats = (2, 7)
    config = config.finalized()
    assert _model(config).channels_in == len(features.channels)
    assert _model(config).reference_columns == 20
    assert _model(config).reference_window == 24
    assert _model(config).target_stats == (2, 7)
    assert config.particle is not None
    assert config.particle.prefix_rows == 12
    assert config.particle.target_rows == 54
    assert config.particle.downsample == 3
    assert config.particle.reference_columns == 20
    assert config.particle.reference_window == 24
    metric = config.training.metrics_eval[""]
    assert isinstance(metric, PooledRMSE.Config)
    for expansion in (config.prediction.expansion, metric.expansion):
        assert expansion.prefix_rows == 12
        assert expansion.target_rows == 54
        assert expansion.downsample == 3
        assert expansion.target_stats == (2, 7)


def test_family_geometry_never_overwrites_a_declared_consumer_value() -> None:
    config = family_0803_v2()
    assert config.particle is not None
    config.particle.downsample = 5
    _model(config).reference_columns = 9
    config.prediction.expansion.target_stats = (3, 4)
    config = config.finalized()
    assert config.particle is not None
    assert config.particle.downsample == 5
    assert config.particle.prefix_rows == 1024
    assert _model(config).reference_columns == 9
    assert _model(config).reference_window == 100
    assert config.prediction.expansion.target_stats == (3, 4)
    assert config.prediction.expansion.downsample == 32


def test_family_owns_printable_shared_training_slots() -> None:
    family = family_0803_v2()
    assert isinstance(family.training, TrainLoop.Config)
    assert isinstance(family.training.step, TrainStep.Config)
    assert isinstance(family.training.step.optimizer, CompositeOptimizer.Config)
    assert family.training.step.accumulate_grad_batches == 1
    assert family.training.step.clip == GlobalNormClip.Config(max_norm=10.0)
    assert family.training.step.dtype_autocast is torch.bfloat16
    assert family.training.max_epochs == 200


def test_the_root_family_declares_the_published_training_recipe() -> None:
    family = family_0801_v1()
    family.dataset_directory = Path("/data")
    training = family.training
    step = training.step
    assert step.optimizer == CompositeOptimizer.Config(
        optimizers=[PartialConfig(torch.optim.AdamW, lr=2e-4, weight_decay=0.02)],
    )
    assert step.lr_schedule == RecursiveCosine.Config(eta_min=5e-7)
    assert step.ema == EMA.Config(
        decay=0.99,
        select=everything,
        update_fn=average_floating_state,
        buffer_update_fn=average_persistent_buffers,
    )
    assert step.autocast_cache_enabled is True
    assert step.compile is None
    assert training.runtime == CudnnSingleProcess.Config(
        float32_matmul_precision="high",
        cudnn_benchmark=True,
        cudnn_deterministic=False,
        cudnn_allow_tf32=True,
    )
    assert training.model_torch_seed is torch.random.manual_seed
    assert training.eval_epochs == PartialConfig(first_periodic_and_last, every=5)
    assert _stopping(family).metric == "rmse"
    assert _model(family.finalized()).unet.backbone.checkpoint == Path(
        "/data/initialization/convnext_small.safetensors",
    )


@pytest.mark.parametrize(
    ("factory", "parent", "change"),
    [
        (family_0801_v2, family_0801_v1, "geographic_plane"),
        (family_0803_v2, family_0801_v2, "particle_planes"),
        (family_0719_v1, family_0801_v1, "earlier_simulation"),
        (family_0724_v1, family_0719_v1, "geographic_derivative"),
        (family_0729_v3, family_0724_v1, "particle_path"),
    ],
)
def test_each_family_differs_from_its_parent_by_its_declared_change(
    factory: Callable[[], Family.Config],
    parent: Callable[[], Family.Config],
    change: str,
) -> None:
    config, reference = factory(), parent()
    reference.name = config.name
    features = reference.training.dataset.loader.dataset.transform.features
    paths = _paths(reference)
    stopping = reference.training.early_stopping
    assert isinstance(stopping, EarlyStopping.Config)
    if change == "geographic_plane":
        features.channels = [*features.channels[:-1], "geo_tvt_diff"]
    elif change == "particle_planes":
        reference.training.max_epochs = 200
        features.channels += [
            "pf_particle_density_prob",
            "pf_prob_ffbsi",
            "geo_tvt_abs_diff",
            "geo_tvt_rel",
        ]
        _use_particles(reference)
    elif change == "earlier_simulation":
        reference.cv.split_seed = GeographicCV.Config().split_seed
        _model(reference).dropout = 0.05
        reference.training.dataset.validation_batch_size = 32
        stopping.patience = 30
        paths.shift_probability = 0.75
        paths.shift_nan_pattern = FixedNanPattern.Config(shift=False)
        paths.gamma_noise_shift_probability = 0.1
        paths.reference_jitter.probability = 0.0
        paths.reference_transform.gain_std = 0.03
        paths.reference_drift_probability = 0.0
        reference.prediction.smoothing = SurfaceSmoothing.Config(
            window=1025,
            blend=0.6828376753426914,
        )
        reference.prediction.diagnostic_names = ()
    elif change == "geographic_derivative":
        reference.training.dataset.validation_batch_size = 16
        features.channels += ["geo_tvt_diff"]
        paths.shift_nan_pattern = SampledNanPattern.Config(weights={False: 1.0})
        paths.gamma_noise_shift_probability = 0.0
        reference.prediction.diagnostic_names = (
            "geo_nbr_distance",
            "geo_radial_extrap_score",
            "geo_nbr_path_alignment",
        )
    else:
        assert change == "particle_path"
        reference.training.max_epochs = 200
        stopping.min_epochs = 150
        stopping.patience = 50
        reference.cv.split_seed = 2233
        features.channels = [
            *features.channels[:-1],
            "pf_particle_density_prob",
            "pf_tvt_ffbsi",
        ]
        _use_particles(reference)
        paths.prefix_sample_rows = 256
        reference.prediction.diagnostic_names += ("geo_prefix_weight_ratio",)
    assert reference == config, reference.udiff(config, finalize=False, color=False)


def _use_particles(family: Family.Config) -> None:
    features = family.training.dataset.loader.dataset.transform.features
    features.particle = ParticleFeatures.Config(path="pf_tvt_rel_pred_ffbsi")
    family.particle = ParticlePrior.Config()
    for observations in (
        family.training.dataset.loader.dataset.observations,
        family.training.dataset.validation,
    ):
        assert isinstance(observations, FoldObservations.Config)
        observations.particle = ParticleCache.Config()


def test_family_requires_at_least_one_leading_fold() -> None:
    config = family_0719_v1()
    config.first_n_folds = 1
    assert config.make().config.first_n_folds == 1
    config.first_n_folds = 0
    with pytest.raises(ValueError, match="first_n_folds"):
        config.make()


def test_family_particle_prior_must_agree_with_its_features() -> None:
    config = family_0803_v2()
    config.particle = None
    with pytest.raises(ValueError, match="exactly when"):
        config.make()


def test_published_family_helpers_reject_a_missing_rule() -> None:
    config = family_0803_v2()
    config.training.early_stopping = None
    with pytest.raises(TypeError, match="early stopping"):
        _stopping(config)
    paths = family_0803_v2()
    paths.training.dataset.loader.dataset.transform.paths = None
    with pytest.raises(TypeError, match="path simulation"):
        _paths(paths)
    model = family_0803_v2()
    model.training.step.model = ProbeModel.Config()
    with pytest.raises(
        TypeError,
        match=r"^Every published family declares the complete",
    ):
        _model(model)
    assert isinstance(model.finalized().training.step.model, ProbeModel.Config)


def test_family_particle_cache_reads_resolve_under_its_particle_root() -> None:
    config = family_0803_v2()
    config.dataset_directory = Path("/data")
    config.pf_directory = Path("/pf")
    validation = config.training.dataset.validation
    assert isinstance(validation, FoldObservations.Config)
    assert isinstance(validation.particle, ParticleCache.Config)
    validation.particle.directory = Path("/declared")
    family = config.make()
    train = family.config.training.dataset.loader.dataset.observations
    held_out = family.config.training.dataset.validation
    assert isinstance(train, FoldObservations.Config)
    assert isinstance(held_out, FoldObservations.Config)
    assert isinstance(train.particle, ParticleCache.Config)
    assert isinstance(held_out.particle, ParticleCache.Config)
    assert train.particle.directory == Path("/pf/train")
    assert held_out.particle.directory == Path("/declared")


@pytest.mark.parametrize("factory", [family_0719_v1, family_0803_v2])
def test_a_consistent_family_builds(factory: Callable[[], Family.Config]) -> None:
    config = factory()
    family = config.make()
    assert family.config.name == config.name


def test_family_without_held_out_observations_still_resolves_its_inputs() -> None:
    config = family_0803_v2()
    config.dataset_directory = Path("/data")
    config.training.dataset.validation = None
    resolved = config.finalized()
    train = resolved.training.dataset.loader.dataset.observations
    assert isinstance(train, FoldObservations.Config)
    assert train.directory == Path("/data/train")


def test_family_resolves_particle_cache_directories_without_overwriting_them(
    tmp_path: Path,
) -> None:
    config = family_0803_v2()
    config.pf_directory = tmp_path / "particles"
    validation = config.training.dataset.validation
    assert validation is not None
    assert isinstance(validation.particle, ParticleCache.Config)
    validation.particle.directory = tmp_path / "held-out"
    resolved = config.finalized()
    train = resolved.training.dataset.loader.dataset.observations
    assert isinstance(train, FoldObservations.Config)
    assert isinstance(train.particle, ParticleCache.Config)
    assert train.particle.directory == tmp_path / "particles" / "train"
    assert resolved.training.dataset.validation is not None
    assert isinstance(
        resolved.training.dataset.validation.particle,
        ParticleCache.Config,
    )
    assert (
        resolved.training.dataset.validation.particle.directory == tmp_path / "held-out"
    )


@pytest.mark.parametrize("particle", [False, True])
def test_family_constructs_matching_particle_declarations(particle: bool) -> None:
    config = family_0803_v2() if particle else family_0719_v1()
    resolved = config.finalized()
    family = Family(resolved)
    assert family.config is resolved
    features = family.config.training.dataset.loader.dataset.transform.features
    assert (family.config.particle is not None) == particle
    assert (features.particle is not None) == particle


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
