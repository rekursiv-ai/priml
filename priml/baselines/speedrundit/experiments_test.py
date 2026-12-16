"""Published and smoke SpeedrunDiT configurations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import math

from configgle.pprinting import pformat

import pytest
import torch

from priml.baselines.speedrundit.experiments import (
    SpeedrunTrainLoop,
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp_smoke,
)
from priml.baselines.speedrundit.latent_codec import FloatCodec, ScalarTableCodec
from priml.model.ae.latent_norm import ChannelLatentStats
from priml.model.ae.rae import RAE
from priml.model.ae.vtp import VTP
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.muon import Muon
from priml.runtime import SingleProcess
from priml.testing.golden import assert_pprint_golden
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("name", "recipe"),
    [
        ("exp000", exp000),
        ("exp001", exp001),
        ("exp002", exp002),
        ("exp003", exp003),
        ("exp004", exp004),
    ],
)
def test_experiment_config_goldens(
    name: str,
    recipe: Callable[[], SpeedrunTrainLoop],
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        config=recipe(),
    )


def test_smoke_keeps_the_training_recipe() -> None:
    """The smoke run only reduces cost and the number of updates."""
    base, smoke = exp000(), exp_smoke()
    assert math.isinf(base.num_steps_eval)
    assert smoke.experiment_name == "exp_smoke"
    assert isinstance(smoke.runtime, SingleProcess.Config)
    assert isinstance(smoke.step.parallelism, NoParallel.Config)
    assert smoke.max_steps == smoke.step.train_budget_steps == 5
    assert smoke.step.model.channels_hidden == 32
    assert smoke.step.model.num_heads == 4
    assert smoke.step.model.num_layers == 6
    assert smoke.step.model.projector_hidden == 64
    assert smoke.step.model.projection_depths == (2, 3, 6)
    assert smoke.dataset.batch_size == 2
    assert smoke.checkpointer is None
    assert smoke.dataset.num_workers == 0
    assert smoke.max_steps < base.max_steps
    assert smoke.step.model.channels_hidden < base.step.model.channels_hidden
    assert smoke.step.model.num_layers < base.step.model.num_layers
    assert smoke.step.model.channels_in == base.step.model.channels_in
    assert smoke.step.model.patch_size == base.step.model.patch_size
    assert smoke.step.model.drop_ratio == base.step.model.drop_ratio
    assert smoke.step.model.qk_norm == base.step.model.qk_norm
    assert smoke.step.latent_norm == base.step.latent_norm
    assert smoke.dataset.source.autoencoder == base.dataset.source.autoencoder
    assert smoke.step.projection_coeff == base.step.projection_coeff
    assert smoke.step.cfm_coeff == base.step.cfm_coeff


def test_exp001_changes_only_numerical_implementations() -> None:
    source, simpler = exp000(), exp001()
    assert source.step.model.position_compute_dtype == torch.float64
    assert simpler.step.model.position_compute_dtype == torch.float32
    assert source.step.model.reference_rope
    assert not simpler.step.model.reference_rope
    assert isinstance(source.step.optimizer, CompositeOptimizer.Config)
    assert isinstance(simpler.step.optimizer, CompositeOptimizer.Config)
    source_muon = source.step.optimizer.optimizers[1]
    simpler_muon = simpler.step.optimizer.optimizers[1]
    assert isinstance(source_muon, Muon.Config)
    assert isinstance(simpler_muon, Muon.Config)
    assert source_muon.reference_numerics
    assert not simpler_muon.reference_numerics
    assert source.step.model.num_layers == simpler.step.model.num_layers
    assert source.step.model.projection_depths == simpler.step.model.projection_depths
    assert source.step.projection_coeff == simpler.step.projection_coeff
    assert source.step.cls_coeff == simpler.step.cls_coeff
    assert source.step.cfm_coeff == simpler.step.cfm_coeff


def test_exp002_changes_only_the_latent_space() -> None:
    """The autoencoder, its corpus directory, and the input width it implies."""
    fork, parent = exp002(), exp000()
    assert isinstance(fork.dataset.source.autoencoder, VTP.Config)
    assert fork.step.model.channels_in == 64
    fork.experiment_name = parent.experiment_name
    fork.dataset.source.autoencoder = parent.dataset.source.autoencoder
    fork.dataset.source.latent_subdir = parent.dataset.source.latent_subdir
    fork.step.model.channels_in = parent.step.model.channels_in
    assert pformat(fork) == pformat(parent)


def test_exp002_normalizes_with_vtps_published_statistics() -> None:
    config = exp002().copy_tree().finalize()
    assert isinstance(config.step.latent_norm, ChannelLatentStats.Config)


def test_loop_rejects_a_model_that_cannot_read_the_latents() -> None:
    config = exp002()
    config.step.model.channels_in = 32
    with pytest.raises(ValueError, match="autoencoder produces 64x16x16"):
        config.copy_tree().finalize()


def test_exp003_changes_the_latent_space_and_its_storage() -> None:
    """RAE, the input width it implies, and float16 storage for its 1 TB corpus."""
    fork, parent = exp003(), exp000()
    assert isinstance(fork.dataset.source.autoencoder, RAE.Config)
    assert fork.step.model.channels_in == 768
    assert fork.dataset.source.codec == FloatCodec.Config(dtype=torch.float16)
    fork.experiment_name = parent.experiment_name
    fork.dataset.source.autoencoder = parent.dataset.source.autoencoder
    fork.dataset.source.latent_subdir = parent.dataset.source.latent_subdir
    fork.dataset.source.codec = parent.dataset.source.codec
    fork.step.model.channels_in = parent.step.model.channels_in
    assert pformat(fork) == pformat(parent)


def test_exp004_changes_only_the_storage_codec() -> None:
    """The one delta: uint8 Lloyd-Max indices in their own directory."""
    fork, parent = exp004(), exp003()
    assert isinstance(fork.dataset.source.codec, ScalarTableCodec.Config)
    fork.experiment_name = parent.experiment_name
    fork.dataset.source.codec = parent.dataset.source.codec
    fork.dataset.source.latent_subdir = parent.dataset.source.latent_subdir
    assert pformat(fork) == pformat(parent)


def test_every_experiment_finalizes_without_reading_files() -> None:
    for recipe in (exp000, exp001, exp002, exp003, exp004, exp_smoke):
        assert recipe().copy_tree().finalize() is not None


def test_a_step_latent_norm_set_by_hand_is_kept() -> None:
    config = exp000()
    config.step.latent_norm = ChannelLatentStats.Config()
    finalized = config.copy_tree().finalize()
    assert finalized.step.latent_norm == ChannelLatentStats.Config()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
