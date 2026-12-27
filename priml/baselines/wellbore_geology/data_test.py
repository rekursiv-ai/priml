"""Check well data construction, augmentation and loading."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import csv
import math
import os
import random
import shutil

from configgle import InlineConfig
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torch.utils.data._utils.worker import WorkerInfo

import numpy as np
import pytest
import torch

from priml.baselines.wellbore_geology import data
from priml.baselines.wellbore_geology.data import (
    FORMATIONS,
    AugmentedFeatures,
    BootstrapTrend,
    BoxcarComponent,
    DerivativeBlock,
    ExpandPrediction,
    FeatureItem,
    FixedNanPattern,
    FoldObservations,
    GammaBias,
    ImageAugmentation,
    ImageFeatures,
    MismatchRange,
    ParticleFeatures,
    PathSimulation,
    RawWell,
    ReferenceCalibration,
    ReferenceJitter,
    ReferenceTransform,
    SampledNanPattern,
    WellDataset,
    WellLoader,
    WellRecord,
    WorkerStreams,
    _boxcar_mean,
    _finish,
    _image_at,
    _quadratic,
    _quadratic_solve,
    _smooth,
    collate_features,
    discover_wells,
    image_probability,
    initialize_worker,
    load_raw,
    load_split,
    normalize_probability,
    prepare_well,
    probability_image,
    read_centroids,
    read_numeric_csv,
    shift_probability_axis,
    trajectory,
)
from priml.baselines.wellbore_geology.folds import GeographicPrior, RelativeSurface
from priml.baselines.wellbore_geology.loss import PosteriorLoss
from priml.baselines.wellbore_geology.metrics import pooled_rmse
from priml.baselines.wellbore_geology.particles import (
    ParticleCache,
    particle_well,
    read_particle_cache,
    write_particle_cache,
)
from priml.baselines.wellbore_geology.scripts.prepare_data import (
    geographic_map,
    stage_data,
)
from priml.baselines.wellbore_geology.testing import (
    numerical_tensors,
    write_study_inputs,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import assert_tensor_golden, mismatches


if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from priml.baselines.wellbore_geology.custom_types import Batch


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_nexus_augmented_inputs_and_rng_golden(regenerate_b4b: bool) -> None:
    with host_agnostic_numerics():
        record = augmentation_record()
    assert_tensor_golden(
        _CWD / "testdata" / "augmentation.pt",
        record,
        regenerate=regenerate_b4b,
    )


def augmentation_record() -> dict[str, torch.Tensor]:
    """Capture three simulated latest-family inputs and both used streams.

    Returns:
      record: Every numeric item leaf and both complete used generator states.

    """
    config = _nexus_augmentation()
    numpy = np.random.RandomState(29)
    python = InlineConfig(random.Random, 31).make()
    augmenter = config.make()
    query = augmentation_well(prefix=512, suffix=193, well_id="query")
    donor = augmentation_well(prefix=32, suffix=1001, well_id="donor")
    augmenter.prepare([query, donor])
    record: dict[str, torch.Tensor] = {}
    for step in range(3):
        item = augmenter(query, training=True, numpy=numpy, python=python)
        record.update(_item_record(item, prefix=str(step)))
    record.update(full_rng_record(numpy=numpy, python=python))
    return record


def _nexus_augmentation() -> AugmentedFeatures.Config:
    """Return the latest family's augmentation at a small image geometry."""
    config = AugmentedFeatures.Config()
    config.features.prefix_rows = 32
    config.features.target_rows = 64
    config.features.reference_columns = 3
    config.features.channels = [
        *config.features.channels[:-1],
        "geo_tvt_diff",
        "pf_particle_density_prob",
        "pf_prob_ffbsi",
        "geo_tvt_abs_diff",
        "geo_tvt_rel",
    ]
    config.features.particle = ParticleFeatures.Config(path="pf_tvt_rel_pred_ffbsi")
    return config


def _item_record(item: FeatureItem, *, prefix: str) -> dict[str, torch.Tensor]:
    """Flatten every numeric array, auxiliary target and metadata leaf of an item."""
    record = {
        f"{prefix}/{name}": torch.from_numpy(values)
        for name, values in item.arrays.items()
    }
    record.update(
        {
            f"{prefix}/aux_targets/{name}": torch.from_numpy(values)
            for name, values in item.auxiliary.items()
        },
    )
    for name, value in item.metadata.items():
        if not isinstance(value, str):
            record[f"{prefix}/meta/{name}"] = torch.from_numpy(np.asarray(value).copy())
    return record


@pytest.mark.parametrize("condition", ["no_pf", "one_target", "constant", "zero_slope"])
def test_unusable_particle_rotation_preserves_every_plane_and_rng(
    condition: str,
) -> None:
    features = ImageFeatures.Config()
    features.channels = (
        ["gr", "gr_abs_diff"] if condition == "no_pf" else ["pf_tvt", "pf_tvt_ffbsi"]
    )
    features.reference_columns = 3
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.channel_probability = 0
    config.sequence_probability = 0
    target = np.asarray([0, 1, 2, 3], dtype=np.float32)
    if condition == "zero_slope":
        features.target_stats = (0, 1)
        target[:] = [1, 0, 0, 0]
    mask = np.ones(4, dtype=bool)
    if condition == "one_target":
        mask[1:] = False
    if condition == "constant":
        target[:] = 0
    planes = np.arange(24, dtype=np.float32).reshape(2, 4, 3)
    item = FeatureItem(
        arrays={
            "unet_static": planes.copy(),
            "target": target,
            "target_mask": mask,
            "suffix_mask": np.ones(4, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    numpy = np.random.RandomState(7)
    before = numpy.get_state()
    result = config.make()(
        item,
        features=features,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    assert result is item
    np.testing.assert_array_equal(result.arrays["unet_static"], planes)
    if condition == "zero_slope":
        reference = np.random.RandomState(7)
        reference.uniform(0.75, 1.25)
        before = reference.get_state()
    after = numpy.get_state()
    np.testing.assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:]


@pytest.mark.parametrize(
    ("target", "path", "maximum_shift", "std", "shifted"),
    [
        ((0, 1, 2), (0, 2, 3), 20, 1, (0, 3, 5)),
        ((0, 1, 2), (0, 2, 3), math.inf, 1, (0, 3, 5)),
        ((0, 2, -3), (1, 1, 1), 0.5, 1, (1, 1.5, 0.5)),
        ((0, 1, 2), (1e-6, 2e-6, 0), 20, 1, (0, 1.000002, 0)),
        ((0, 1, 0), (1, 1, 1), 1e-6, 1, (1, 1, 1)),
        (
            (0, 3.4028234663852886e38, -3.4028234663852886e38, 1, 0),
            (1, 1, 1, 1, 1),
            20,
            2,
            (1, 1, 1, 2, 1),
        ),
    ],
)
def test_path_only_particle_rotation_updates_active_rows_and_keeps_zero_rows(
    target: tuple[float, ...],
    path: tuple[float, ...],
    maximum_shift: float,
    std: float,
    shifted: tuple[float, ...],
) -> None:
    features = ImageFeatures.Config()
    features.channels = ["pf_tvt", "pf_tvt_ffbsi"]
    features.target_stats = (0, std)
    features.reference_columns = 4
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0
    config.maximum_shift = maximum_shift
    config.channel_probability = 0
    config.sequence_probability = 0
    paths = np.broadcast_to(
        np.asarray(path, dtype=np.float32)[None, :, None],
        (2, len(target), 4),
    ).copy()
    item = FeatureItem(
        arrays={
            "unet_static": paths,
            "target": np.asarray(target, dtype=np.float32),
            "target_mask": np.ones(len(target), dtype=bool),
            "suffix_mask": np.ones(len(target), dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    with np.errstate(over="ignore"):
        result = config.make()(
            item,
            features=features,
            numpy=np.random.RandomState(7),
            python=InlineConfig(random.Random, 11).make(),
        )
    expected = np.broadcast_to(
        np.asarray(shifted, dtype=np.float32)[None, :, None],
        (2, len(target), 4),
    )
    np.testing.assert_array_equal(result.arrays["unet_static"], expected)


@pytest.mark.parametrize("above", [False, True])
def test_fit_denominator_boundary_preserves_float64_decisions_and_rng(
    *,
    above: bool,
) -> None:
    numerator, denominator = (1e-6).as_integer_ratio()
    assert denominator == 2**72
    roots = [0]
    while numerator:
        root = min(math.isqrt(numerator), 2**24)
        roots.append(root)
        numerator -= root * root
    if above:
        roots.append(1)
    target = np.asarray(roots, dtype=np.float32) / np.float32(2**36)
    target64 = target.astype(np.float64)
    expected_denominator = math.nextafter(1e-6, math.inf) if above else 1e-6
    assert np.dot(target64, target64) == expected_denominator
    features = ImageFeatures.Config()
    features.channels = ["pf_tvt", "pf_tvt_ffbsi"]
    features.target_stats = (0, 1)
    features.reference_columns = 3
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0
    config.channel_probability = config.sequence_probability = 0
    planes = np.ones((2, len(target), 3), dtype=np.float32)
    item = FeatureItem(
        arrays={
            "unet_static": planes.copy(),
            "target": target,
            "target_mask": np.ones(len(target), dtype=bool),
            "suffix_mask": np.ones(len(target), dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    numpy = np.random.RandomState(7)
    python = InlineConfig(random.Random, 11).make()
    config.make()(item, features=features, numpy=numpy, python=python)
    expected = planes + target[None, :, None] if above else planes
    np.testing.assert_array_equal(item.arrays["unet_static"], expected)
    reference_numpy = np.random.RandomState(7)
    if above:
        reference_numpy.uniform(1, 1)
    reference_python = InlineConfig(random.Random, 11).make()
    for _ in range(5):
        reference_python.random()
    assert (
        mismatches(
            full_rng_record(numpy=reference_numpy, python=reference_python),
            full_rng_record(numpy=numpy, python=python),
        )
        == []
    )


def test_rotation_moves_probability_rows_and_their_paths_by_the_fitted_shift() -> None:
    features = ImageFeatures.Config()
    features.channels = ["pf_prob_ffbsi", "pf_prob", "pf_tvt"]
    features.target_stats = (0, 1)
    features.reference_columns = features.reference_window = 5
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0
    config.channel_probability = config.sequence_probability = 0
    target = np.asarray([0, 2, 4, -2], dtype=np.float32)
    eye = np.eye(5, dtype=np.float32)
    image = np.stack(
        [
            probability_image(eye[[1, 0, 1, 4]], columns=5),
            probability_image(eye[[2, 2, 4, 3]], columns=5),
            np.broadcast_to(
                np.asarray([0.5, 1, -1, 3], dtype=np.float32)[:, None],
                (4, 5),
            ),
        ],
    )
    item = FeatureItem(
        arrays={
            "unet_static": image,
            "target": target,
            "target_mask": np.ones(4, dtype=bool),
            "suffix_mask": np.ones(4, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    numpy = np.random.RandomState(7)
    config.make()(
        item,
        features=features,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    rotated = item.arrays["unet_static"]
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", rotated[0]),
        probability_image(eye[[1, 1, 3, 3]], columns=5),
        strict=True,
    )
    shifted = eye[[2, 3, 0, 2]]
    shifted[2] = 0
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", rotated[1]),
        probability_image(shifted, columns=5),
        strict=True,
    )
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", rotated[2]),
        np.broadcast_to(np.asarray([0.5, 3, 0, 1], dtype=np.float32)[:, None], (4, 5)),
        strict=True,
    )
    reference = np.random.RandomState(7)
    reference.uniform(1, 1)
    np.testing.assert_array_equal(numpy.get_state()[1], reference.get_state()[1])
    assert numpy.get_state()[2] == reference.get_state()[2]


def _rotated(
    *,
    channels: list[str],
    target: Sequence[float],
    valid: Sequence[bool] | None = None,
    planes: NDArray[np.float32] | None = None,
    target_stats: tuple[float, float] = (0, 1),
) -> tuple[FeatureItem, np.random.RandomState]:
    """Rotate one item with no jitter or shift bound; return it and its generator."""
    features = ImageFeatures.Config()
    features.channels = channels
    features.target_stats = target_stats
    features.reference_columns = 4
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0
    config.maximum_shift = math.inf
    config.channel_probability = config.sequence_probability = 0
    rows = len(target)
    item = FeatureItem(
        arrays={
            "unet_static": (
                np.ones((len(channels), rows, 4), dtype=np.float32)
                if planes is None
                else planes
            ),
            "target": np.asarray(target, dtype=np.float32),
            "target_mask": np.ones(rows, dtype=bool)
            if valid is None
            else np.asarray(valid, dtype=bool),
            "suffix_mask": np.ones(rows, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    numpy = np.random.RandomState(7)
    config.make()(
        item,
        features=features,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    return item, numpy


def _drew_one_ratio(numpy: np.random.RandomState) -> bool:
    """Report whether rotation got as far as drawing its ratio."""
    reference = np.random.RandomState(7)
    reference.uniform(1, 1)
    return np.array_equal(numpy.get_state()[1], reference.get_state()[1])


@pytest.mark.parametrize(
    "prior",
    ["pf_prob", "pf_prob_ffbsi", "pf_tvt", "pf_tvt_ffbsi"],
)
def test_each_particle_channel_alone_turns_rotation_on(prior: str) -> None:
    _, numpy = _rotated(channels=["gr", prior], target=[0, 1, 2])

    assert _drew_one_ratio(numpy)


def test_two_targets_are_enough_to_fit_a_rotation() -> None:
    _, numpy = _rotated(channels=["pf_tvt"], target=[0, 1])

    assert _drew_one_ratio(numpy)


def test_rotation_works_in_physical_depth_about_the_first_target() -> None:
    """Standardized targets, a nonzero first target, and a row the mask leaves out.

    Physical targets 2.5, 4.5 and 6.5 fit slope 1.75 through the first, so the
    rows move by 0, 3.5 and 7; the masked row keeps its path.
    """
    item, _ = _rotated(
        channels=["pf_tvt"],
        target=[1, 2, 3, 9],
        valid=[True, True, True, False],
        target_stats=(0.5, 2),
    )

    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", item.arrays["unet_static"][0]),
        np.broadcast_to(np.asarray([1, 2.75, 4.5, 1], np.float32)[:, None], (4, 4)),
        strict=True,
    )


def test_a_path_is_rewritten_in_float32() -> None:
    """The first target's row does not move, yet its path is computed anew."""
    planes = np.full((2, 3, 4), 0.1, dtype=np.float32)
    item, _ = _rotated(
        channels=["pf_tvt", "pf_tvt_ffbsi"],
        target=[0, 1, 2],
        planes=planes,
        target_stats=(0.7, 3),
    )

    depth = np.float32(0.1) * np.float32(3) + np.float32(0.7)
    assert item.arrays["unet_static"][0, 0, 0] == (depth - 0.7) / 3
    assert item.arrays["unet_static"][1, 0, 0] == (depth - 0.7) / 3


def test_probabilities_shift_on_a_float32_candidate_axis() -> None:
    """Three candidates in a unit window sit at -2/3, 0 and 2/3, inexact in float32.

    A float64 axis moves the interpolated mass by an ulp, so the axis's dtype is
    part of the contract.
    """
    features = ImageFeatures.Config()
    features.channels = ["pf_prob"]
    features.target_stats = (0, 0.1)
    features.reference_columns = 3
    features.reference_window = 1
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0
    config.maximum_shift = math.inf
    config.channel_probability = config.sequence_probability = 0
    planes = probability_image(
        np.asarray([[0.2, 0.5, 0.3]] * 3, dtype=np.float32),
        columns=3,
    )
    item = FeatureItem(
        arrays={
            "unet_static": planes[None].copy(),
            "target": np.asarray([0, 1, 2], dtype=np.float32),
            "target_mask": np.ones(3, dtype=bool),
            "suffix_mask": np.ones(3, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    config.make()(
        item,
        features=features,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )

    axis = np.asarray([-2 / 3, 0, 2 / 3], dtype=np.float32)
    delta = np.asarray([0, 0.1, 0.2], dtype=np.float32)
    shifted = shift_probability_axis(
        normalize_probability(image_probability(planes, columns=3)),
        delta=delta,
        axis=axis,
    )
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", item.arrays["unet_static"][0]),
        probability_image(shifted, columns=3),
        strict=True,
    )


def test_rotation_scales_the_fitted_slope_by_one_uniform_ratio() -> None:
    features = ImageFeatures.Config()
    features.channels = ["pf_tvt", "pf_tvt_ffbsi"]
    features.target_stats = (0, 1)
    features.reference_columns = 4
    config = ImageAugmentation.Config()
    config.rotate_probability = 1
    config.ratio_jitter = 0.5
    config.channel_probability = config.sequence_probability = 0
    target = np.asarray([0, 1, 2], dtype=np.float32)
    path = np.asarray([1, 2, 3], dtype=np.float32)
    item = FeatureItem(
        arrays={
            "unet_static": np.broadcast_to(path[None, :, None], (2, 3, 4)).copy(),
            "target": target,
            "target_mask": np.ones(3, dtype=bool),
            "suffix_mask": np.ones(3, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    config.make()(
        item,
        features=features,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    ratio = np.float32(np.random.RandomState(7).uniform(0.5, 1.5))
    np.testing.assert_array_equal(
        item.arrays["unet_static"],
        np.broadcast_to((path + ratio * target)[None, :, None], (2, 3, 4)),
        strict=True,
    )


def full_rng_record(
    *,
    numpy: np.random.RandomState,
    python: random.Random,
) -> dict[str, torch.Tensor]:
    """Retain every numeric leaf of both complete used generator states.

    Args:
      numpy: Consumer-owned NumPy generator after all observed item draws.
      python: Consumer-owned Python generator after all observed item draws.

    Returns:
      record: Complete generator states under canonical numeric leaf names.

    """
    state = numpy.get_state()
    py_state = cast("tuple[int, tuple[int, ...], float | None]", python.getstate())
    assert py_state[2] is None
    return {
        "rng/numpy/keys": torch.from_numpy(state[1].copy()),
        "rng/numpy/position": torch.tensor(state[2]),
        "rng/numpy/has_gaussian": torch.tensor(state[3]),
        "rng/numpy/gaussian": torch.tensor(state[4], dtype=torch.float64),
        "rng/python/version": torch.tensor(py_state[0]),
        "rng/python/keys": torch.tensor(py_state[1], dtype=torch.int64),
    }


def augmentation_well(*, prefix: int, suffix: int, well_id: str) -> WellRecord:
    """Build a deterministic query or donor well with its particle cache.

    Args:
      prefix: Number of visible rows preceding the hidden target suffix.
      suffix: Number of rows hidden from the observed depth input.
      well_id: Query or donor identity selecting the deterministic depth slope.

    Returns:
      well: Complete raw observations, paired curve and particle cache arrays.

    """
    row = np.arange(prefix + suffix, dtype=np.float32)
    target = (20 + row / (16 if well_id == "query" else 64)).astype(np.float32)
    visible = target.copy()
    visible[prefix:] = np.nan
    gamma = (75 + row / 64 + (row % 13) ** 2 / 8).astype(np.float32)
    gamma[5::17] = np.nan
    reference = np.arange(9, dtype=np.float32)
    probability = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
    probability /= probability.sum(axis=1, keepdims=True)
    return WellRecord(
        well_id=well_id,
        horizontal={
            "MD": row,
            "X": (row / 2).astype(np.float32),
            "Y": (row / 4).astype(np.float32),
            "Z": (-10 + row / 32).astype(np.float32),
            "GR": gamma,
            "TVT_input": visible,
            "TVT": target,
            "orig_index": row,
            "geo_s_rel_prior_abs": (10 + row / 16).astype(np.float32),
        },
        reference_depth=(-180 + reference * 45).astype(np.float32),
        reference_gamma=(75 + reference**2 * 2).astype(np.float32),
        particle={
            "window_orig_index": np.asarray(
                [15.5, 527.5, 559.5, 703.5],
                dtype=np.float32,
            ),
            "window_tvt_rel": np.asarray([-0.5, 1, 3, 0], dtype=np.float32),
            "window_has_tvt": np.ones(4, dtype=np.bool_),
            "pf_prob": probability,
            "pf_prob_ffbsi": probability[:, ::-1].copy(),
            "pf_particle_density_prob": probability.copy(),
            "pf_tvt_rel_pred": np.asarray([-0.5, 1.25, 2.5, 0], dtype=np.float32),
            "pf_tvt_rel_pred_ffbsi": np.asarray([-0.5, 1.5, 3.5, 0], dtype=np.float32),
        },
    )


def _write_well(directory: Path, *, well_id: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{well_id}__horizontal_well.csv").write_text(
        "MD,X,Y,Z,GR,TVT_input,TVT,ANCC\n"
        "1,2,4,-1,10,100,100,200\n"
        "2,3,7,-2,,101,101,900\n"
        "3,10,13,-3,20,,102,-500\n",
    )
    (directory / f"{well_id}__typewell.csv").write_text(
        "TVT,GR,Geology\n100,10,ANCC\n101,20,EGFDL\n",
    )


def test_discovery_sorts_and_requires_paired_csvs(tmp_path: Path) -> None:
    _write_well(tmp_path, well_id="bbbbbbbb")
    _write_well(tmp_path, well_id="aaaaaaaa")
    assert discover_wells(tmp_path) == ("aaaaaaaa", "bbbbbbbb")
    (tmp_path / "cccccccc__typewell.csv").write_text("TVT,GR\n1,2\n")
    with pytest.raises(FileNotFoundError, match="cccccccc"):
        discover_wells(tmp_path)


def test_discovery_refuses_empty_or_horizontal_only_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_wells(tmp_path)
    (tmp_path / "aaaaaaaa__horizontal_well.csv").write_text("MD,X,Y\n1,2,3\n")
    with pytest.raises(FileNotFoundError, match="aaaaaaaa"):
        discover_wells(tmp_path)


def test_geographic_map_uses_all_rows_without_geological_labels(tmp_path: Path) -> None:
    _write_well(tmp_path, well_id="aaaaaaaa")
    expected = (
        b"well_id,horizontal_avg_X,horizontal_avg_Y\naaaaaaaa,5.000000,8.000000\n"
    )
    assert geographic_map(tmp_path) == expected
    horizontal = tmp_path / "aaaaaaaa__horizontal_well.csv"
    horizontal.write_text(horizontal.read_text().replace(",200\n", ",-1000000\n"))
    assert geographic_map(tmp_path) == expected


def test_numeric_csv_preserves_complete_rows_and_requested_column_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "rows.csv"
    path.write_text("Y,unused,X\n1,rock,3.125\n,soil,4.25\n-2,clay,NaN\n")
    result = read_numeric_csv(path, columns=("X", "Y"))
    assert list(result) == ["X", "Y"]
    assert all(values.dtype == np.float64 for values in result.values())
    np.testing.assert_array_equal(result["X"], [3.125, 4.25, np.nan])
    np.testing.assert_array_equal(result["Y"], [1, np.nan, -2])
    with pytest.raises(ValueError, match="missing columns"):
        read_numeric_csv(path, columns=("Z",))
    path.write_text("Y,X\n")
    assert all(
        values.size == 0
        for values in read_numeric_csv(path, columns=("X", "Y")).values()
    )


def test_a_csv_read_again_parses_once_and_hands_out_its_own_arrays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each fold rebuilt its wells from disk, so a run read every CSV 3.5 times."""
    parsed: list[str] = []
    real = data._csv_float

    def counted(value: str) -> float:
        parsed.append(value)
        return real(value)

    monkeypatch.setattr(data, "_csv_float", counted)
    path = tmp_path / "rows.csv"
    path.write_text("X\n1\n2\n")

    first = read_numeric_csv(path, columns=("X",))
    first["X"][0] = 9.0
    second = read_numeric_csv(path, columns=("X",))

    assert parsed == ["1", "2"]
    np.testing.assert_array_equal(second["X"], [1.0, 2.0])


@pytest.mark.parametrize(
    ("edited", "keep_mtime"),
    [("X\n7\n", False), ("X\n1\n2\n", True)],
    ids=["same-size", "same-mtime"],
)
def test_an_edited_csv_is_read_again(
    tmp_path: Path,
    edited: str,
    *,
    keep_mtime: bool,
) -> None:
    """Either half of the file's identity, alone, marks an edit."""
    path = tmp_path / "rows.csv"
    path.write_text("X\n1\n")
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))
    first = cast(list[float], read_numeric_csv(path, columns=("X",))["X"].tolist())

    path.write_text(edited)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000 if keep_mtime else 2_000_000_000))

    assert first == [1.0]
    assert read_numeric_csv(path, columns=("X",))["X"].tolist() == [
        float(value) for value in edited.split()[1:]
    ]


def test_csv_precision_and_missing_values(tmp_path: Path) -> None:
    tokens = {
        "0.10000000000000001": "0x1.999999999999ap-4",
        "1.0000000000000002": "0x1.0000000000001p+0",
        "123456789.12345679": "0x1.d6f34547e6b75p+26",
        "-123456789.12345679": "-0x1.d6f34547e6b75p+26",
        "0.33333333333333331": "0x1.5555555555555p-2",
        "2458.9999999999995": "0x1.335ffffffffffp+11",
        "0.95999999999999996": "0x1.eb851eb851eb8p-1",
        "0.31499999999999995": "0x1.428f5c28f5c28p-2",
        "1.4500000000000002": "0x1.7333333333334p+0",
        "2.2250738585072014e-308": "0x1.0000000000000p-1022",
        "4.9406564584124654e-324": "0x0.0000000000001p-1022",
        "1.7976931348623157e308": "0x1.fffffffffffffp+1023",
        "1.7976931348623158e308": "0x1.fffffffffffffp+1023",
        "-0.0": "-0x0.0p+0",
        "-1e-1000": "-0x0.0p+0",
        "1e-9": "0x1.12e0be826d695p-30",
        "-3.125e+7": "-0x1.dcd6500000000p+24",
        "": "nan",
        "NaN": "nan",
        "NA": "nan",
        "null": "nan",
        "INF": "inf",
    }
    path = tmp_path / "observations.csv"
    path.write_text(
        "X,Y,note\n"
        + "".join(
            f"{first},{second},row\n"
            for first, second in zip(tokens, reversed(tokens), strict=True)
        ),
    )
    result = read_numeric_csv(path, columns=("X", "Y"))
    expected = np.asarray([float.fromhex(value) for value in tokens.values()])
    np.testing.assert_array_equal(result["X"].view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(
        result["Y"].view(np.uint64),
        expected[::-1].view(np.uint64),
    )


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("+.125e+2", 12.5),
        (".5", 0.5),
        (" -2.5E1 ", -25.0),
        ("1e-1000", 0.0),
        ("-1e-1000", -0.0),
        ("0e400", 0.0),
        ("+Infinity", np.inf),
        ("-INF", -np.inf),
    ],
)
def test_numeric_csv_signed_decimal_exponents(
    tmp_path: Path,
    token: str,
    expected: float,
) -> None:
    path = tmp_path / "observations.csv"
    path.write_text(f"X\n{token}\n")
    np.testing.assert_array_equal(
        read_numeric_csv(path, columns=("X",))["X"].view(np.uint64),
        np.asarray([expected], dtype=np.float64).view(np.uint64),
    )


@pytest.mark.parametrize("token", ["rock", ".", ".e5", "1.2.3", "1e309", "10e308"])
def test_numeric_csv_rejects_invalid_numeric_observations(
    tmp_path: Path,
    token: str,
) -> None:
    path = tmp_path / "observations.csv"
    path.write_text(f"X\n{token}\n")
    with pytest.raises(ValueError, match=r"numeric CSV|float64 range"):
        read_numeric_csv(path, columns=("X",))


@pytest.mark.parametrize("values", ["", "1,,\n2,,\n"])
def test_geographic_map_rejects_empty_or_missing_coordinates(
    tmp_path: Path,
    values: str,
) -> None:
    _write_well(tmp_path, well_id="aaaaaaaa")
    (tmp_path / "aaaaaaaa__horizontal_well.csv").write_text("MD,X,Y\n" + values)
    with pytest.raises(ValueError, match=r"empty|missing"):
        geographic_map(tmp_path)


def test_staging_preserves_csvs_and_omits_train_pngs(tmp_path: Path) -> None:
    source = tmp_path / "release"
    _write_well(source / "train", well_id="aaaaaaaa")
    _write_well(source / "test", well_id="bbbbbbbb")
    sample = source / "sample_submission.csv"
    sample.write_text("id,tvt\nbbbbbbbb_2,0\n")
    (source / "train" / "aaaaaaaa.png").write_bytes(b"unused training image")
    staged = stage_data(source, destination=tmp_path / "prepared")
    assert staged.train_wells == ("aaaaaaaa",)
    assert staged.test_wells == ("bbbbbbbb",)
    assert (
        staged.directory / "sample_submission.csv"
    ).read_bytes() == sample.read_bytes()
    for split, ids in (("train", staged.train_wells), ("test", staged.test_wells)):
        for well_id in ids:
            for suffix in ("horizontal_well", "typewell"):
                name = f"{well_id}__{suffix}.csv"
                assert (staged.directory / split / name).read_bytes() == (
                    source / split / name
                ).read_bytes()
    assert (staged.directory / "train_png_typewell_map.csv").read_bytes() == (
        geographic_map(source / "train")
    )
    assert list(staged.directory.rglob("*.png")) == []
    with pytest.raises(FileExistsError):
        stage_data(source, destination=staged.directory)


def test_staging_rejects_source_overlap_and_missing_release(tmp_path: Path) -> None:
    source = tmp_path / "release"
    _write_well(source / "train", well_id="aaaaaaaa")
    _write_well(source / "test", well_id="bbbbbbbb")
    with pytest.raises(ValueError, match="overlap"):
        stage_data(source, destination=source / "prepared")
    with pytest.raises(FileNotFoundError, match="sample_submission"):
        stage_data(source, destination=tmp_path / "prepared")
    assert not (tmp_path / "prepared").exists()


def test_centroids_follow_requested_well_order_and_full_float64_columns(
    tmp_path: Path,
) -> None:
    filename = tmp_path / "centroids.csv"
    filename.write_text(
        "well_id,horizontal_avg_X,horizontal_avg_Y\nb,2.000001,3.125\na,-5.625,7.000003\nc,9.75,11.0625\n",
    )
    actual = read_centroids(filename, well_ids=("c", "a", "b"))
    np.testing.assert_array_equal(
        actual,
        np.asarray(
            [[9.75, 11.0625], [-5.625, 7.000003], [2.000001, 3.125]],
            dtype=np.float64,
        ),
        strict=True,
    )


@pytest.mark.parametrize(
    "body",
    ["a,2,3\na,4,5\n", "b,2,3\n", "a,nan,3\n", "a,2,inf\n"],
)
def test_centroid_errors_fail_before_native_data_or_model_construction(
    tmp_path: Path,
    body: str,
) -> None:
    filename = tmp_path / "centroids.csv"
    filename.write_text("well_id,horizontal_avg_X,horizontal_avg_Y\n" + body)
    with pytest.raises(ValueError, match="centroid"):
        read_centroids(filename, well_ids=("a",))


def _calibrate(
    depth: np.ndarray,
    *,
    gamma: np.ndarray,
    reference_depth: np.ndarray,
    reference_gamma: np.ndarray,
    blend: float,
    raw_weight: float,
) -> np.ndarray:
    config = ReferenceCalibration.Config()
    config.blend = blend
    config.raw_weight = raw_weight
    return config.make()(
        depth,
        gamma=gamma,
        reference_depth=reference_depth,
        reference_gamma=reference_gamma,
    )


@pytest.mark.parametrize(("blend", "raw_weight"), [(0.7, 0.3), (0.75, 0.25)])
def test_curve_uses_quarter_depth_groups_and_only_visible_gamma(
    blend: float,
    raw_weight: float,
) -> None:
    depth = np.asarray([10, 10.25, 10.0625, 11, np.nan], dtype=np.float64)
    gamma = np.asarray([70, 84, 90, 88, 1e9], dtype=np.float64)
    reference_depth = np.asarray([9, 10, 10.125, 10.25, 11, 12], dtype=np.float64)
    reference_gamma = np.asarray([20, 30, 40, 50, 60, 70], dtype=np.float64)
    result = _calibrate(
        depth,
        gamma=gamma,
        reference_depth=reference_depth,
        reference_gamma=reference_gamma,
        blend=blend,
        raw_weight=raw_weight,
    )
    np.testing.assert_array_equal(
        result,
        [
            20,
            blend * 80 + raw_weight * 30,
            blend * 82 + raw_weight * 40,
            blend * 84 + raw_weight * 50,
            blend * 88 + raw_weight * 60,
            70,
        ],
    )
    np.testing.assert_array_equal(reference_gamma, [20, 30, 40, 50, 60, 70])
    assert not np.shares_memory(reference_gamma, result)


def test_curve_requires_anchor_and_empty_prefix_returns_raw_curve() -> None:
    reference = np.asarray([30, np.nan, 50], dtype=np.float64)
    with pytest.raises(
        ValueError,
        match=r"^Reference calibration requires a visible depth anchor\.$",
    ):
        _calibrate(
            np.full(2, np.nan),
            gamma=np.ones(2),
            reference_depth=np.arange(3, dtype=np.float64),
            reference_gamma=reference,
            blend=0.7,
            raw_weight=0.3,
        )
    result = _calibrate(
        np.asarray([2, 3], dtype=np.float64),
        gamma=np.full(2, np.nan),
        reference_depth=np.arange(3, dtype=np.float64),
        reference_gamma=reference,
        blend=0.75,
        raw_weight=0.25,
    )
    np.testing.assert_array_equal(result, reference)


def test_curve_uses_last_anchor_and_includes_both_window_endpoints() -> None:
    result = _calibrate(
        np.asarray([-100.5, -100, -99.75, 100, 100.5, 0, np.nan], dtype=np.float64),
        gamma=np.asarray([9999, 20, 40, 80, 9999, np.nan, 1e9], dtype=np.float64),
        reference_depth=np.asarray(
            [-100.5, -100, -99.75, 100, 100.5],
            dtype=np.float64,
        ),
        reference_gamma=np.ones(5),
        blend=0.75,
        raw_weight=0.25,
    )
    np.testing.assert_array_equal(result, [1, 15.25, 30.25, 60.25, 1])


def test_window_and_resolution_are_declared_fields() -> None:
    config = ReferenceCalibration.Config()
    config.window = 50
    config.resolution = 2
    depth = np.asarray([-60, 0, 0.25, 0.5], dtype=np.float64)
    result = config.make()(
        depth,
        gamma=np.asarray([1000, 10, 20, 40], dtype=np.float64),
        reference_depth=np.asarray([-60, 0, 0.5], dtype=np.float64),
        reference_gamma=np.zeros(3),
    )
    np.testing.assert_array_equal(result, [0, 0.7 * 15, 0.7 * 40])


def test_curve_takes_exactly_rounded_group_means_and_public_recipe_weights() -> None:
    # The mean of 1, 1 and 0.1 rounds to 0.7; their float64 sum / 3 rounds up.
    result = _calibrate(
        np.zeros(3),
        gamma=np.asarray([1, 1, 0.1], dtype=np.float64),
        reference_depth=np.asarray([-1, 0, 1], dtype=np.float64),
        reference_gamma=np.zeros(3),
        blend=1,
        raw_weight=0,
    )
    np.testing.assert_array_equal(result, [0, 0.7, 0])
    calibrated = _calibrate(
        np.arange(3, dtype=np.float64),
        gamma=np.zeros(3),
        reference_depth=np.arange(3, dtype=np.float64),
        reference_gamma=np.ones(3),
        blend=0.7,
        raw_weight=0.3,
    )
    # The public model fixes raw weight 0.3; subtracting 0.7 changes its bits.
    np.testing.assert_array_equal(calibrated, np.full(3, 0.3))
    raw = np.asarray([np.inf, -np.inf, np.nan])
    preserved = _calibrate(
        np.arange(3, dtype=np.float64),
        gamma=np.zeros(3),
        reference_depth=np.arange(3, dtype=np.float64),
        reference_gamma=raw,
        blend=0.75,
        raw_weight=0.25,
    )
    np.testing.assert_array_equal(preserved, raw)


class WorkerProbe(Dataset[dict[str, Tensor]]):
    """Use the native worker protocol and report each item's stream draws."""

    def __init__(self, *, length: int = 3) -> None:
        self.streams = WorkerStreams.Config(seed=7).make()
        self.length = length

    def seed_worker(self, seed: int) -> None:
        """Reset both consumer-owned streams exactly once per worker lifetime."""
        self.streams.reset(seed)

    def __len__(self) -> int:
        return self.length

    @override
    def __getitem__(self, index: int) -> dict[str, Tensor]:
        return {
            "index": torch.tensor(index),
            "normal": torch.from_numpy(self.streams.numpy.normal(size=7)),
            "python": torch.tensor(
                [self.streams.python.randint(0, 999) for _ in range(5)],
            ),
        }


def test_reseeding_restores_both_complete_independent_streams() -> None:
    streams = WorkerStreams.Config(seed=7).make()
    streams.numpy.normal(size=7)
    streams.python.getrandbits(32)
    streams.reset(19)
    expected = full_rng_record(
        numpy=np.random.RandomState(19),
        python=InlineConfig(random.Random, 19).make(),
    )
    actual = full_rng_record(numpy=streams.numpy, python=streams.python)
    assert mismatches(expected, actual) == []


def test_worker_seed_uses_modulo_of_the_complete_torch_seed() -> None:
    dataset = WorkerProbe()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2**32 + 19)
        initialize_worker(
            0,
            information=partial(
                WorkerInfo,
                id=0,
                num_workers=1,
                seed=torch.initial_seed(),
                dataset=dataset,
            ),
        )
    expected = full_rng_record(
        numpy=np.random.RandomState(19),
        python=InlineConfig(random.Random, 19).make(),
    )
    actual = full_rng_record(numpy=dataset.streams.numpy, python=dataset.streams.python)
    assert mismatches(expected, actual) == []


@pytest.mark.parametrize("length", [3, 1])
def test_in_process_loader_continues_dataset_streams_across_epochs(length: int) -> None:
    generator = torch.Generator().manual_seed(8)
    loader = DataLoader(
        WorkerProbe(length=length),
        batch_size=None,
        worker_init_fn=initialize_worker,
        generator=generator,
    )
    samples = [sample for _ in range(3) for sample in loader]
    numpy = np.random.RandomState(7)
    python = InlineConfig(random.Random, 7).make()
    assert len(samples) == 3 * length
    for step, sample in enumerate(samples):
        assert sample["index"].item() == step % length
        np.testing.assert_array_equal(sample["normal"].numpy(), numpy.normal(size=7))
        assert sample["python"].tolist() == [python.randint(0, 999) for _ in range(5)]
    reference = torch.Generator().manual_seed(8)
    for _ in range(3):
        torch.empty((), dtype=torch.int64).random_(generator=reference)
    assert torch.equal(generator.get_state(), reference.get_state())


def test_a_seeded_worker_keeps_its_streams_for_every_later_item() -> None:
    dataset = WorkerProbe(length=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        initialize_worker(
            0,
            information=partial(
                WorkerInfo,
                id=0,
                num_workers=1,
                seed=torch.initial_seed(),
                dataset=dataset,
            ),
        )
    numpy = np.random.RandomState(23)
    for _ in range(3):
        np.testing.assert_array_equal(
            dataset[0]["normal"].numpy(),
            numpy.normal(size=7),
        )


@pytest.mark.parametrize("training", [False, True])
def test_complete_dataset_observations_without_simulation(training: bool) -> None:
    config = WellDataset.Config()
    config.streams.seed = 7
    config.observations = InlineConfig(tuple, [feature_well()])
    config.transform.paths = config.transform.images = None
    config.training = training
    config.transform.features.prefix_rows = 32
    config.transform.features.target_rows = 64
    config.transform.features.reference_columns = 7
    dataset = config.make()
    assert len(dataset) == 1
    item = dataset[0]
    expected = config.transform.features.make()(feature_well(), training=training)
    assert item.metadata["well_id"] == "well0"
    for name, value in expected.arrays.items():
        np.testing.assert_array_equal(item.arrays[name], value, strict=True)
    for name, value in expected.auxiliary.items():
        np.testing.assert_array_equal(item.auxiliary[name], value, strict=True)


def test_dataset_composition_matches_the_direct_augmented_record() -> None:
    config = WellDataset.Config()
    config.streams.seed = 7
    config.observations = InlineConfig(
        tuple,
        [
            augmentation_well(prefix=512, suffix=193, well_id="query"),
            augmentation_well(prefix=32, suffix=1001, well_id="donor"),
        ],
    )
    config.transform = _nexus_augmentation()
    dataset = config.make()
    dataset.seed_worker(29)
    dataset.streams.python.seed(31)
    samples = [dataset[0] for _ in range(3)]
    record = {
        name: value
        for step, item in enumerate(samples)
        for name, value in _item_record(item, prefix=str(step)).items()
    }
    record.update(
        full_rng_record(numpy=dataset.streams.numpy, python=dataset.streams.python),
    )
    assert mismatches(augmentation_record(), record) == []
    batch = collate_features(samples[:2])
    for name in samples[0].arrays:
        expected = torch.stack(
            [torch.from_numpy(item.arrays[name]) for item in samples[:2]],
        )
        actual = batch[{"unet_static": "media", "target": "label"}.get(name, name)]
        assert isinstance(actual, Tensor)
        assert torch.equal(
            actual,
            expected if expected.dtype == torch.bool else expected.float(),
        )
    typed = cast("Batch", batch)
    for name, value in typed["aux_targets"].items():
        assert torch.equal(
            value,
            torch.stack(
                [torch.from_numpy(item.auxiliary[name]) for item in samples[:2]],
            ),
        )
    assert typed["meta"] == [item.metadata for item in samples[:2]]


def test_collation_preserves_every_field_boolean_auxiliary_order_and_metadata() -> None:
    config = ImageFeatures.Config()
    config.prefix_rows = 32
    config.target_rows = 64
    config.reference_columns = 7
    builder = config.make()
    samples = [builder(feature_well(), training=True) for _ in range(2)]
    for item in samples:
        item.auxiliary["a"] = np.asarray([7], dtype=np.float32)
    batch = collate_features(samples)
    keys = {"unet_static": "media", "target": "label"}
    assert tuple(batch) == (
        *(keys.get(name, name) for name in samples[0].arrays),
        "aux_targets",
        "meta",
    )
    for name, values in samples[0].arrays.items():
        tensor = batch[keys.get(name, name)]
        assert isinstance(tensor, Tensor)
        expected = np.stack([item.arrays[name] for item in samples])
        if values.dtype != np.bool_:
            expected = expected.astype(np.float32)
        np.testing.assert_array_equal(tensor.numpy(), expected, strict=True)
    auxiliary = cast("Batch", batch)["aux_targets"]
    assert tuple(auxiliary) == ("GR_penalty_error", "a")
    assert batch["meta"] == [item.metadata for item in samples]


@pytest.mark.parametrize("persistent_workers", [False, True])
def test_cpu_loader_disables_worker_only_options_and_keeps_partial_batches(
    persistent_workers: bool,
) -> None:
    config = WellLoader.Config()
    config.seed = 8
    config.dataset.streams.seed = 7
    config.num_workers = 0
    config.drop_last = False
    config.shuffle = False
    config.persistent_workers = persistent_workers
    config.batch_size = 2
    config.dataset.transform.paths = None
    config.dataset.transform.images = None
    config.dataset.observations = InlineConfig(tuple, [feature_well()] * 3)
    config.dataset.transform.features.prefix_rows = 32
    config.dataset.transform.features.target_rows = 64
    config.dataset.transform.features.reference_columns = 7
    loader = config.make().loader
    assert len(loader) == 2
    assert loader.pin_memory is False
    assert loader.prefetch_factor is None
    batches = list(loader)
    for batch, count in zip(batches, (2, 1), strict=True):
        value = batch["media"]
        assert isinstance(value, Tensor)
        assert value.shape[0] == count


def test_worker_initialization_requires_an_actual_worker() -> None:
    with pytest.raises(ValueError, match="must run inside a DataLoader worker"):
        initialize_worker(0)


def test_dataset_keeps_the_complete_empirical_donor_guard() -> None:
    config = WellDataset.Config()
    config.streams.seed = 7
    config.observations = InlineConfig(
        tuple,
        [augmentation_well(prefix=32, suffix=999, well_id="donor")],
    )
    with pytest.raises(ValueError, match="pool is empty"):
        config.make()


def test_loader_requires_a_resolved_generator_seed() -> None:
    with pytest.raises(ValueError, match="resolved generator seed"):
        WellLoader.Config().make()


def test_evaluation_keeps_physical_targets_and_every_suffix_bin() -> None:
    well = feature_well()
    depth = well.horizontal["TVT"].copy()
    depth[64:] = np.nan
    well = replace(well, horizontal={**well.horizontal, "TVT": depth})
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    evaluated = config.make()(well, training=False)
    trained = config.make()(well, training=True)
    np.testing.assert_array_equal(
        evaluated.arrays["unet_static"],
        trained.arrays["unet_static"],
        strict=True,
    )
    relative = (depth[32:64] - cast("np.float32 | np.float64", depth[31])).astype(
        np.float64,
    )
    physical = np.asarray([0, relative.mean(), 0, 0], dtype=np.float32)
    np.testing.assert_array_equal(evaluated.arrays["target"], physical, strict=True)
    mean, std = config.target_stats
    assert trained.arrays["target"][1] == (physical[1] - mean) / std
    np.testing.assert_array_equal(
        evaluated.arrays["target_mask"],
        [False, True, True, False],
    )
    np.testing.assert_array_equal(
        trained.arrays["target_mask"],
        [False, True, False, False],
    )
    assert evaluated.arrays["typewell_target_probs"].shape == (0,)
    assert trained.arrays["typewell_target_probs"].shape == (4, 7)
    assert "TVT" not in evaluated.metadata
    np.testing.assert_array_equal(trained.metadata["TVT"], depth[32:], strict=True)


def test_finish_promotes_numeric_inputs_and_zeros_all_nonfinite_values() -> None:
    values = np.asarray([np.nan, np.inf, -np.inf, 1 + 2**-30], dtype=np.float64)
    result = _finish(values)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [0, 0, 0, 1])
    assert np.isnan(values[:1]).all()
    assert values[1] == np.inf
    assert values[2] == -np.inf


def test_feature_errors_and_absent_cache_support() -> None:
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    well = feature_well()
    absent_anchor = {
        **well.horizontal,
        "TVT_input": np.full(97, np.nan, dtype=np.float32),
    }
    with pytest.raises(ValueError, match="visible depth anchor"):
        config.make()(replace(well, horizontal=absent_anchor), training=False)
    config.channels = ["pf_prob", "pf_tvt"]
    config.particle = ParticleFeatures.Config()
    with pytest.raises(ValueError, match="complete particle prior"):
        config.make()(replace(well, particle=None), training=False)
    assert well.particle is not None
    cache = {**well.particle, "window_orig_index": np.full(4, -1, dtype=np.float32)}
    item = config.make()(replace(well, particle=cache), training=False)
    assert np.count_nonzero(item.arrays["unet_static"]) == 0
    prediction = item.metadata["pf_tvt_rel_pred"]
    assert isinstance(prediction, np.ndarray)
    assert np.count_nonzero(prediction) == 0


def test_short_visible_context_retains_original_rows_and_owns_output_storage() -> None:
    well = feature_well()
    horizontal = {name: values.copy() for name, values in well.horizontal.items()}
    horizontal["TVT_input"][2:] = np.nan
    before = {name: values.copy() for name, values in horizontal.items()}
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    item = config.make()(replace(well, horizontal=horizontal), training=True)
    assert item.metadata["last_seen_idx"] == 1
    assert item.metadata["kept_suffix_len"] == 64
    assert item.metadata["suffix_len"] == 95
    np.testing.assert_array_equal(
        item.arrays["target_mask"],
        [False, True, True, False],
    )
    indices = item.metadata["submit_indices"]
    assert isinstance(indices, np.ndarray)
    assert len(indices) == 95
    for name, values in horizontal.items():
        np.testing.assert_array_equal(values, before[name])


def test_reference_interpolation_includes_endpoints_and_rejects_exterior() -> None:
    well = feature_well()
    anchor = np.float32(
        cast("np.float32 | np.float64", well.horizontal["TVT_input"][31]),
    )
    well = replace(
        well,
        reference_depth=anchor + np.asarray([-4, 0, 4], dtype=np.float32),
        reference_gamma=np.asarray([10, 20, 30], dtype=np.float32),
    )
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    config.reference_window = 7
    item = config.make()(well, training=False)
    np.testing.assert_array_equal(
        item.arrays["typewell_aux"],
        np.asarray(
            [[0, 10, 15, 20, 25, 30, 0], [1, 0, 0, 0, 0, 0, 1]],
            dtype=np.float32,
        ),
        strict=True,
    )
    penalty = item.auxiliary["GR_penalty_error"]
    np.testing.assert_array_equal(penalty[:3, (0, 6)], np.full((3, 2), 25, np.float32))
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", penalty[3]),
        np.zeros(7, dtype=np.float32),
    )
    assert item.arrays["typewell_target_probs"].dtype == np.float32
    assert item.arrays["typewell_target_probs"].shape == (0,)


def test_alignment_targets_clip_both_tails_before_gaussian_normalization() -> None:
    well = feature_well()
    anchor = np.float32(
        cast("np.float32 | np.float64", well.horizontal["TVT_input"][31]),
    )
    truth = well.horizontal["TVT"].copy()
    truth[32:64] = anchor - 10
    truth[64:96] = anchor + 10
    well = replace(well, horizontal={**well.horizontal, "TVT": truth})
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=5)
    config.reference_window = 5
    item = config.make()(well, training=True)
    axis = np.asarray([-4, -2, 0, 2, 4], dtype=np.float64)
    masses = np.exp(-0.5 * ((axis[None, :] - np.asarray([-4, 4])[:, None]) / 1.25) ** 2)
    masses /= masses.sum(axis=1, keepdims=True)
    expected = np.zeros((4, 5), dtype=np.float32)
    expected[1:3] = masses.astype(np.float32)
    np.testing.assert_array_equal(
        item.arrays["typewell_target_probs"],
        expected,
        strict=True,
    )


def test_particle_paths_normalize_separately_and_mask_their_own_empty_rows() -> None:
    well = feature_well()
    assert well.particle is not None
    cache = {name: values.copy() for name, values in well.particle.items()}
    cache["pf_prob"][1] = 0
    cache["pf_prob_ffbsi"][2] = 0
    well = replace(well, particle=cache)
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    config.channels = ["pf_tvt", "pf_tvt_ffbsi"]
    config.target_stats = (0.7, 3)
    config.particle = ParticleFeatures.Config()
    item = config.make()(well, training=True)
    depth = well.horizontal["TVT"]
    anchor = np.float32(cast("np.float32 | np.float64", depth[31]))
    relative = np.asarray(
        [
            np.mean(depth[:32] - anchor),
            np.mean(depth[32:64] - anchor),
            np.mean(depth[64:96] - anchor),
        ],
        dtype=np.float32,
    )
    paths = np.zeros((2, 4), dtype=np.float32)
    paths[0, (0, 2)] = (relative[[0, 2]] + np.asarray([0, -0.5], np.float32) - 0.7) / 3
    paths[1, :2] = (relative[:2] + np.asarray([0, 0.5], np.float32) - 0.7) / 3
    np.testing.assert_array_equal(
        item.arrays["unet_static"],
        np.broadcast_to(paths[:, :, None], (2, 4, 7)),
        strict=True,
    )


@pytest.mark.parametrize("direction", [-1, 1])
def test_feature_planes_keep_float32_statistics_and_clip_slopes(direction: int) -> None:
    config = ImageFeatures.Config(
        prefix_rows=2,
        target_rows=4,
        downsample=2,
        reference_columns=5,
    )
    config.feature_clip = 0.25
    builder = config.make()
    window = builder._window(feature_well())
    window.raw["gamma"][:] = np.asarray([1, 1, 2, 4, 9, np.nan], np.float32) * direction
    window.raw["md"][:] = [0, 0.5, 0, 0.5, 0, 1]
    window.raw["z"][:] = np.arange(6, dtype=np.float32) / 2
    gamma = np.asarray([1, 3, 9, np.nan], dtype=np.float32) * direction
    nan_rate = np.asarray([0, 0, 0, 1], dtype=np.float32)
    reference = np.asarray([1, 2, np.nan, 4, 5], dtype=np.float32)
    axis = np.asarray([-4, -2, 0, 2, 4], dtype=np.float32)
    planes = builder._planes(
        window,
        gamma=gamma,
        nan_rate=nan_rate,
        reference=reference,
        axis=axis,
        seen=np.zeros(4, dtype=np.float32),
    )
    assert all(plane.dtype == np.float32 for plane in planes.values())
    np.testing.assert_array_equal(
        planes["gr_std"][:, 0],
        np.asarray([0, 1, 0, 0], np.float32) / config.gamma_stats[1],
        strict=True,
    )
    np.testing.assert_array_equal(planes["gr_slope"][:, 0], [0, direction * 0.25, 0, 0])
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", planes["gr_abs_diff"][3]),
        np.zeros(5, np.float32),
    )
    np.testing.assert_array_equal(planes["gr_abs_diff"][:, 2], np.zeros(4, np.float32))
    expected_step = (
        np.float32(0.5) - config.vertical_step_stats[0]
    ) / config.vertical_step_stats[1]
    np.testing.assert_array_equal(
        planes["z_diff"][:, 0],
        np.asarray([expected_step, expected_step, expected_step, 0], np.float32),
        strict=True,
    )


@pytest.mark.parametrize("direction", [-1, 1])
def test_quadratic_feature_planes_clip_each_normalized_coefficient(
    direction: int,
) -> None:
    config = ImageFeatures.Config(
        prefix_rows=8,
        target_rows=16,
        downsample=8,
        reference_columns=5,
    )
    config.gamma_stats = (0, 1)
    config.quadratic_stats = ((0, 1),) * 4
    config.feature_clip = 0.25
    builder = config.make()
    window = builder._window(feature_well())
    x = np.linspace(-1, 1, 8, dtype=np.float32)
    window.raw["gamma"][:] = np.tile(direction * (2 * x**2 + 3 * x + 5), 3)
    planes = builder._planes(
        window,
        gamma=np.ones(4, dtype=np.float32),
        nan_rate=np.zeros(4, dtype=np.float32),
        reference=np.ones(5, dtype=np.float32),
        axis=np.arange(5, dtype=np.float32),
        seen=np.zeros(4, dtype=np.float32),
    )
    for name in ("gr_quadratic_a", "gr_quadratic_b", "gr_quadratic_c"):
        np.testing.assert_array_equal(
            planes[name][:3],
            np.full((3, 5), direction * 0.25, np.float32),
        )


def test_feature_statistics_round_before_normalization() -> None:
    config = ImageFeatures.Config(
        prefix_rows=4,
        target_rows=8,
        downsample=2,
        reference_columns=5,
    )
    builder = config.make()
    window = builder._window(feature_well())
    pairs = np.asarray(
        [[0.1, 0.7], [1.3, 7.8], [-6.3, 1.1], [0.2, 0.9], [0.01, 9.3], [1.7, 13.9]],
        dtype=np.float32,
    )
    window.raw["gamma"][:] = pairs.ravel()
    planes = builder._planes(
        window,
        gamma=np.zeros(7, dtype=np.float32),
        nan_rate=np.zeros(7, dtype=np.float32),
        reference=np.zeros(5, dtype=np.float32),
        axis=np.arange(5, dtype=np.float32),
        seen=np.zeros(7, dtype=np.float32),
    )
    expected_std = pairs.astype(np.float64).std(axis=1).astype(np.float32)
    expected_delta = pairs[:, 1] - pairs[:, 0]
    for name, expected in (
        ("gr_std", expected_std),
        ("gr_first_last_delta", expected_delta),
    ):
        np.testing.assert_array_equal(
            planes[name][:6, 0],
            expected / config.gamma_stats[1],
            strict=True,
        )


def test_feature_slope_rejects_nearly_coincident_depths() -> None:
    config = ImageFeatures.Config(
        prefix_rows=2,
        target_rows=4,
        downsample=2,
        reference_columns=5,
    )
    builder = config.make()
    window = builder._window(feature_well())
    window.raw["gamma"][:] = [1, 2, 3, 5, 7, 11]
    window.raw["md"][:] = [0, 1e-7, 0, 0.5, 0, 0.25]
    planes = builder._planes(
        window,
        gamma=np.zeros(4, dtype=np.float32),
        nan_rate=np.zeros(4, dtype=np.float32),
        reference=np.zeros(5, dtype=np.float32),
        axis=np.arange(5, dtype=np.float32),
        seen=np.zeros(4, dtype=np.float32),
    )
    expected = np.asarray([0, 4, 16, 0], dtype=np.float32)
    np.testing.assert_array_equal(
        planes["gr_slope"][:, 0],
        expected * config.downsample / config.gamma_stats[1],
        strict=True,
    )


def test_feature_slope_excludes_the_exact_denominator_boundary() -> None:
    numerator, denominator = (1e-12).as_integer_ratio()
    assert denominator == 2**92
    config = ImageFeatures.Config(
        prefix_rows=128,
        target_rows=256,
        downsample=128,
        reference_columns=3,
    )
    builder = config.make()
    window = builder._window(feature_well())
    window.valid[:] = True
    window.raw["md"][:] = 0
    for index, offset in enumerate((-1, 0, 1)):
        remaining = numerator + offset
        roots: list[int] = []
        while remaining:
            root = min(math.isqrt(remaining), 2**24)
            roots.extend((root, -root))
            remaining -= root * root
        depths = np.zeros(config.downsample, dtype=np.float32)
        # Small squares precede large squares so bincount loses no low bits.
        depths[: len(roots)] = np.asarray(roots[::-1], dtype=np.float32) / np.float32(
            1 << 50,
        )
        widened = depths.astype(np.float64)
        sums = np.bincount(
            np.zeros(config.downsample, dtype=np.int64),
            weights=widened * widened,
        )
        assert widened.sum() == 0
        assert config.downsample * sums[0] == math.nextafter(
            1e-12,
            (-math.inf, 1e-12, math.inf)[index],
        )
        start = index * config.downsample
        window.raw["md"][start : start + config.downsample] = depths
    window.raw["gamma"][:] = window.raw["md"] * np.float32(2**24)
    planes = builder._planes(
        window,
        gamma=np.zeros(4, dtype=np.float32),
        nan_rate=np.zeros(4, dtype=np.float32),
        reference=np.zeros(3, dtype=np.float32),
        axis=np.arange(3, dtype=np.float32),
        seen=np.zeros(4, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        planes["gr_slope"][:, 0],
        [0, 0, config.feature_clip, 0],
    )


@pytest.mark.parametrize("particle", [False, True])
def test_feature_planes_are_float32_before_stacking(
    monkeypatch: pytest.MonkeyPatch,
    particle: bool,
) -> None:
    config = ImageFeatures.Config(
        prefix_rows=4,
        target_rows=8,
        downsample=2,
        reference_columns=7,
    )
    config.channels = ["tw_tvt_rel", "gr"]
    if particle:
        config.particle = ParticleFeatures.Config()
        config.channels.extend(("pf_tvt", "pf_tvt_ffbsi"))
    stack = np.stack

    def stack_float32(
        arrays: Sequence[NDArray[np.generic]],
        axis: int = 0,
    ) -> NDArray[np.generic]:
        assert all(values.dtype == np.float32 for values in arrays)
        return stack(arrays, axis=axis)

    monkeypatch.setattr(np, "stack", stack_float32)
    item = config.make()(feature_well(), training=True)
    assert item.arrays["unet_static"].dtype == np.float32


def test_finite_gamma_survives_missing_fraction_rounding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ImageFeatures.Config(
        prefix_rows=4,
        target_rows=8,
        downsample=2,
        reference_columns=5,
    )
    config.channels = ["gr_abs_diff"]
    builder = config.make()
    well = feature_well()
    expected = builder(well, training=True)
    assert np.count_nonzero(expected.arrays["unet_static"])
    missing_fraction = np.float32(2**25 / (2**25 + 1))
    assert missing_fraction == 1
    missing = ~np.isfinite(builder._window(well).raw["gamma"])
    bin_mean = data._bin_mean

    def rounded_missing_fraction(
        values: NDArray[np.float32],
        valid: NDArray[np.bool_],
        downsample: int,
        bins: int,
    ) -> NDArray[np.float32]:
        result = bin_mean(values, valid, downsample, bins)
        return (
            np.full_like(result, missing_fraction)
            if np.array_equal(values, missing)
            else result
        )

    monkeypatch.setattr(data, "_bin_mean", rounded_missing_fraction)
    actual = builder(well, training=True)
    np.testing.assert_array_equal(
        actual.auxiliary["GR_penalty_error"],
        expected.auxiliary["GR_penalty_error"],
        strict=True,
    )
    np.testing.assert_array_equal(
        actual.arrays["unet_static"],
        expected.arrays["unet_static"],
        strict=True,
    )


def feature_well() -> WellRecord:
    """Build the deterministic paths of the feature tests."""
    row = np.arange(97, dtype=np.float32)
    target = (20 + row / 8 + row**2 / 512).astype(np.float32)
    visible = target.copy()
    visible[32:] = np.nan
    gamma = (70 + row / 16 + (row % 13) ** 2 / 8).astype(np.float32)
    gamma[[2, 41]] = np.nan
    axis = np.arange(7, dtype=np.float32)
    reference_gamma = (75 + axis**2 * 2).astype(np.float32)
    reference_gamma[3] = np.nan
    probability = np.arange(1, 29, dtype=np.float32).reshape(4, 7)
    probability /= probability.sum(axis=1, keepdims=True)
    return WellRecord(
        well_id="well0",
        horizontal={
            "MD": row,
            "X": (row / 2).astype(np.float32),
            "Y": (row / 4).astype(np.float32),
            "Z": (-10 + row / 16).astype(np.float32),
            "GR": gamma,
            "TVT_input": visible,
            "TVT": target,
            "orig_index": row,
            "geo_s_rel_prior_abs": (10 + row / 16).astype(np.float32),
        },
        reference_depth=(-180 + axis * 80).astype(np.float32),
        reference_gamma=reference_gamma,
        particle={
            "window_orig_index": np.asarray([15.5, 47.5, 79.5, -1], dtype=np.float32),
            "window_tvt_rel": np.asarray([-0.5, 1, 3, 0], dtype=np.float32),
            "window_has_tvt": np.asarray([1, 1, 1, 0], dtype=np.float32),
            "pf_prob": probability,
            "pf_prob_ffbsi": probability[:, ::-1].copy(),
            "pf_particle_density_prob": probability.copy(),
            "pf_tvt_rel_pred": np.asarray([-0.5, 1.25, 2.5, 0], dtype=np.float32),
            "pf_tvt_rel_pred_ffbsi": np.asarray([-0.5, 1.5, 3.5, 0], dtype=np.float32),
        },
    )


@pytest.mark.parametrize("transpose", [False, True])
def test_probability_image_is_correctly_rounded_float32_log1p(transpose: bool) -> None:
    values = np.asarray([[0, 0.01, 0.1, 0.2, 0.5], [1, 2, 3, 5, 10]], dtype=np.float32)
    if transpose:
        values = values.T
    original = values.copy()
    expected = np.asarray(
        [
            [0, 1_008_928_438, 1_036_202_492, 1_044_034_177, 1_053_792_543],
            [1_060_205_080, 1_066_180_436, 1_068_593_688, 1_071_994_976, 1_075_410_718],
        ],
        dtype=np.uint32,
    ).view(np.float32)
    if transpose:
        expected = expected.T
    actual = probability_image(values, columns=1)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(values, original)
    assert actual.dtype == np.float32
    assert actual.shape == values.shape


def test_quadratic_fits_each_bin_and_skips_bins_under_six_rows() -> None:
    position = np.arange(-4, 5, dtype=np.float32) / 4
    residual = np.asarray([-14, 7, 13, 9, 0, -9, -13, -7, 14], dtype=np.float32) / 8
    values = np.full(48, np.nan, dtype=np.float32)
    values[:9] = 2 * position**2 - 3 * position + 5
    values[16:25] = values[:9] + residual
    values[32:37] = 1
    result = _quadratic(values, np.ones(48, dtype=bool), downsample=16, bins=4)
    np.testing.assert_array_equal(result[:2, :3], [[2, -3, 5], [2, -3, 5]])
    assert result[0, 3] == 0
    assert result[1, 3] == np.float32(cast(float, (990 / 64 / 9) ** 0.5))
    assert np.isnan(result[2:]).all()
    assert result.dtype == np.float32


def test_quadratic_solve_fuses_each_update_into_the_exact_solution() -> None:
    normal = np.asarray([[1, 2, 6], [2, 6, 8], [6, 8, 8]], dtype=np.float64)
    rhs = np.asarray([5, 1, 3], dtype=np.float64)
    # Rounding any product before its add misses this binary solution.
    assert _quadratic_solve(normal, rhs).tolist() == [1.5, -2, 1.25]


def test_complete_probability_cleanup_is_owned_and_preserves_empty_rows() -> None:
    values = np.asarray([[np.nan, np.inf, -np.inf, -1], [1, 2, 0, 1]], dtype=np.float32)
    before = values.copy()
    np.testing.assert_array_equal(
        normalize_probability(values),
        np.asarray([[0, 0, 0, 0], [0.25, 0.5, 0, 0.25]], dtype=np.float32),
    )
    np.testing.assert_array_equal(values, before)


def test_particle_image_channels_require_the_particle_features() -> None:
    config = ImageFeatures.Config()
    config.channels = [*config.channels, "pf_prob_ffbsi"]
    config.particle = None
    with pytest.raises(ValueError, match="require the particle features"):
        config.make()


def write_well(directory: Path, *, with_target: bool = True) -> None:
    """Write the deterministic horizontal and typewell CSVs of one well."""
    row = np.arange(96, dtype=np.float64)
    depth = 20 + row / 128 + row**2 / 65_536
    known = depth.copy()
    known[32:] = np.nan
    gamma = 75 + (row % 17) / 4 + row / 32
    gamma[2::19] = np.nan
    columns = {
        "MD": row,
        "X": 4 + row / 2,
        "Y": 9 + row**2 / 128,
        "Z": -10 + row / 64,
        "GR": gamma,
        "TVT_input": known,
    }
    if with_target:
        columns["TVT"] = depth
    for index, name in enumerate(FORMATIONS):
        values = row / 16 + index
        values[index::7] = np.nan
        columns[name] = values
    with (directory / "tiny__horizontal_well.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*columns, "unused_text"])
        for values in zip(*(value.flat for value in columns.values()), strict=True):
            writer.writerow([*values, "ignored"])
    axis = np.arange(9, dtype=np.float64)
    with (directory / "tiny__typewell.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["TVT", "GR"])
        writer.writerows(
            zip((-140 + axis * 40).flat, (70 + axis**2 / 2).flat, strict=True),
        )


def surface() -> RelativeSurface:
    row = np.arange(96, dtype=np.float64)
    return RelativeSurface(
        values=(row**2 / 1024).astype(np.float32),
        diagnostics={
            "geo_nbr_std": (row / 16).astype(np.float32),
            "geo_nbr_dS_std": (row / 32).astype(np.float32),
            "geo_radial_extrap_score": (1 + row / 128).astype(np.float32),
        },
    )


@pytest.mark.parametrize("with_particle", [False, True])
def test_prepared_well_casts_columns_anchors_the_prior_and_owns_the_cache(
    tmp_path: Path,
    with_particle: bool,
) -> None:
    write_well(tmp_path)
    raw = load_raw(tmp_path, "tiny")
    expected_formation = "BUDA"  # Required ROGII horizontal CSV formation key.
    assert expected_formation in raw.horizontal
    assert "unused_text" not in raw.horizontal
    np.testing.assert_array_equal(raw.horizontal["MD"], np.arange(96.0), strict=True)
    np.testing.assert_array_equal(
        raw.reference_depth,
        -140 + np.arange(9.0) * 40,
        strict=True,
    )
    cached = None
    if with_particle:
        path = tmp_path / "tiny.npz"
        write_particle_cache(path, _particle_payload())
        cached = read_particle_cache(path)
    prior = surface()
    prepared = prepare_well(
        raw,
        surface=prior,
        calibration=ReferenceCalibration.Config().make(),
        particle=cached,
    )
    columns = ("MD", "X", "Y", "Z", "GR", "TVT_input", "TVT")
    assert sorted(prepared.horizontal) == sorted(
        [*columns, "orig_index", "geo_s_rel_prior_abs", *prior.diagnostics, "S_avg"],
    )
    for name in columns:
        np.testing.assert_array_equal(
            prepared.horizontal[name],
            raw.horizontal[name].astype(np.float32),
            strict=True,
        )
    np.testing.assert_array_equal(
        prepared.horizontal["orig_index"],
        np.arange(96, dtype=np.float32),
        strict=True,
    )
    anchor = np.float32(
        cast("np.float64", raw.horizontal["TVT_input"][31]),
    ) + np.float32(cast("np.float64", raw.horizontal["Z"][31]))
    np.testing.assert_array_equal(
        prepared.horizontal["geo_s_rel_prior_abs"],
        anchor + prior.values,
        strict=True,
    )
    for name, values in prior.diagnostics.items():
        np.testing.assert_array_equal(prepared.horizontal[name], values, strict=True)
    np.testing.assert_array_equal(
        prepared.reference_depth,
        raw.reference_depth.astype(np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(
        prepared.reference_gamma,
        ReferenceCalibration.Config()
        .make()(
            raw.horizontal["TVT_input"],
            gamma=raw.horizontal["GR"],
            reference_depth=raw.reference_depth,
            reference_gamma=raw.reference_gamma,
        )
        .astype(np.float32),
        strict=True,
    )
    if cached is None:
        assert prepared.particle is None
        return
    assert prepared.particle is not None
    assert list(prepared.particle) == list(cached)
    for name, values in cached.items():
        np.testing.assert_array_equal(prepared.particle[name], values, strict=True)
        assert not np.shares_memory(prepared.particle[name], values)
    assert (
        np.count_nonzero(cast("NDArray[np.float32]", prepared.particle["pf_prob"][0]))
        == 0
    )
    assert np.isnan(cast("np.float32", prepared.particle["pf_tvt_pred"][0]))
    np.testing.assert_array_equal(
        cast("NDArray[np.float32]", prepared.particle["pf_prob"][1]),
        np.asarray([0, 0.125, 0.75, 0.125, 0, 0, 0], dtype=np.float32),
        strict=True,
    )


def _particle_payload() -> dict[str, NDArray[np.generic]]:
    """Return one well's producer record: three window rows, five padding rows."""
    probability = np.zeros((8, 7), dtype=np.float32)
    probability[:3, 1:4] = [[0.25, 0.5, 0.25], [0.125, 0.75, 0.125], [0, 0.5, 0.5]]
    path = np.asarray([20.125, 20.5, 21.25, 0, 0, 0, 0, 0], dtype=np.float32)
    payload: dict[str, NDArray[np.generic]] = {
        name: probability.copy()
        for name in ("pf_prob", "pf_particle_density_prob", "pf_prob_ffbsi")
    }
    payload.update(
        {
            name: path.copy()
            for name in ("pf_tvt_pred", "pf_tvt_pred_ffbsi", "window_tvt")
        },
    )
    payload.update(
        {
            name: path - np.float32(20.25) * (path > 0)
            for name in ("pf_tvt_rel_pred", "pf_tvt_rel_pred_ffbsi", "window_tvt_rel")
        },
    )
    payload["window_orig_index"] = np.asarray(
        [15.5, 47.5, 79.5, -1, -1, -1, -1, -1],
        dtype=np.float32,
    )
    payload["window_has_tvt"] = path > 0
    payload["target_mask"] = np.asarray([0, 1, 1, 0, 0, 0, 0, 0], dtype=np.bool_)
    payload["last_seen_idx"] = np.asarray(31, dtype=np.int64)
    payload["prefix_start"] = np.asarray(0, dtype=np.int64)
    payload["suffix_len"] = np.asarray(64, dtype=np.int64)
    payload["tvt0"] = np.asarray(20.25, dtype=np.float64)
    return payload


def test_all_raw_tracking_inputs_keep_original_precision_and_row_count(
    tmp_path: Path,
) -> None:
    write_well(tmp_path, with_target=False)
    raw = load_raw(tmp_path, "tiny")
    geographic = trajectory(raw)
    particle = particle_well(raw)
    assert geographic.depth is None
    assert particle.depth is None
    assert geographic.suffix_start == 32
    assert len(geographic.x) == len(particle.md) == 96
    for name, values in (
        ("MD", geographic.md),
        ("X", geographic.x),
        ("Y", geographic.y),
        ("Z", geographic.z),
        ("TVT_input", geographic.known_depth),
    ):
        np.testing.assert_array_equal(
            values,
            raw.horizontal[name].astype(np.float32),
            strict=True,
        )
    np.testing.assert_array_equal(particle.md, raw.horizontal["MD"], strict=True)
    np.testing.assert_array_equal(
        particle.reference_gamma,
        raw.reference_gamma,
        strict=True,
    )
    prepared = prepare_well(
        raw,
        surface=surface(),
        calibration=ReferenceCalibration.Config().make(),
    )
    assert prepared.particle is None
    assert "TVT" not in prepared.horizontal


def test_missing_geographic_rows_and_anchor_fail_before_feature_construction(
    tmp_path: Path,
) -> None:
    write_well(tmp_path)
    raw = load_raw(tmp_path, "tiny")
    truth = trajectory(raw).depth
    assert truth is not None
    assert truth.dtype == np.float32
    prior = surface()
    with pytest.raises(ValueError, match="prior length"):
        prepare_well(
            raw,
            surface=replace(prior, values=prior.values[:-1]),
            calibration=ReferenceCalibration.Config().make(),
        )
    with pytest.raises(ValueError, match="diagnostic length"):
        prepare_well(
            raw,
            surface=replace(prior, diagnostics={"geo_nbr_std": prior.values[:-1]}),
            calibration=ReferenceCalibration.Config().make(),
        )
    hidden = {**raw.horizontal, "TVT_input": np.full(96, np.nan, dtype=np.float64)}
    with pytest.raises(ValueError, match="visible depth anchor"):
        trajectory(replace(raw, horizontal=hidden))


@pytest.mark.parametrize("anchor", [3, 2**24 + 3])
def test_cache_sanitization_includes_zero_and_the_rounded_anchor_boundary(
    tmp_path: Path,
    anchor: int,
) -> None:
    boundary = np.float32(anchor)
    step = np.float32(1 if anchor == 3 else 4)
    indices = np.asarray(
        [0, -1, np.nan, boundary, boundary + step, boundary - step],
        dtype=np.float32,
    )
    payload: dict[str, NDArray[np.generic]] = {
        name: np.ones((6, 7), dtype=np.float32)
        for name in ("pf_prob", "pf_particle_density_prob", "pf_prob_ffbsi")
    }
    payload.update(
        {
            name: np.ones(6, dtype=np.float32)
            for name in (
                "pf_tvt_pred",
                "pf_tvt_rel_pred",
                "pf_tvt_pred_ffbsi",
                "pf_tvt_rel_pred_ffbsi",
                "window_tvt",
                "window_tvt_rel",
            )
        },
    )
    payload.update(
        {
            name: np.ones(6, dtype=np.bool_)
            for name in ("window_has_tvt", "target_mask")
        },
    )
    payload.update(
        {
            name: np.asarray(value, dtype=np.int64)
            for name, value in (
                ("last_seen_idx", anchor),
                ("prefix_start", 0),
                ("suffix_len", 1),
            )
        },
    )
    payload["window_orig_index"] = indices
    payload["tvt0"] = np.asarray(1, dtype=np.float64)
    path = tmp_path / "edges.npz"
    write_particle_cache(path, payload)
    result = read_particle_cache(path)
    for name in ("pf_prob", "pf_particle_density_prob", "pf_prob_ffbsi"):
        expected = np.repeat(
            np.asarray([0, 1, 1, 0, 1, 0], dtype=np.float32)[:, None],
            7,
            axis=1,
        )
        np.testing.assert_array_equal(result[name], expected, strict=True)
    for name in (
        "pf_tvt_pred",
        "pf_tvt_rel_pred",
        "pf_tvt_pred_ffbsi",
        "pf_tvt_rel_pred_ffbsi",
    ):
        np.testing.assert_array_equal(
            result[name],
            np.asarray([np.nan, 1, 1, np.nan, 1, np.nan], dtype=np.float32),
            strict=True,
        )
    np.testing.assert_array_equal(result["window_orig_index"], indices, strict=True)


@pytest.mark.parametrize("training", [False, True])
def test_fold_observations_reconstruct_complete_rows_from_printable_inputs(
    tmp_path: Path,
    training: bool,
) -> None:
    write_study_inputs(tmp_path, rows=13)
    raw = load_split(tmp_path / "train")
    config = FoldObservations.Config()
    config.directory = tmp_path / "train"
    config.geography = GeographicPrior.Config()
    config.support_well_ids = ("well0", "well1")
    config.well_ids = config.support_well_ids if training else ("well3", "well2")
    config.leave_one_out = training
    observations = config.make()
    assert len(observations) == 2
    assert observations[:][0] is observations[0]
    prior = config.geography.make().build(
        [trajectory(raw[name]) for name in config.support_well_ids],
        queries=[trajectory(raw[name]) for name in config.well_ids],
        leave_one_out=training,
    )
    for name, actual in zip(config.well_ids, observations, strict=True):
        expected = prepare_well(
            raw[name],
            surface=prior[name],
            calibration=ReferenceCalibration.Config().make(),
        )
        records = [
            {
                "well_id": well.well_id,
                "horizontal": well.horizontal,
                "reference_depth": well.reference_depth,
                "reference_gamma": well.reference_gamma,
                "particle": well.particle,
            }
            for well in (expected, actual)
        ]
        assert (
            mismatches(
                numerical_tensors(records[0]),
                numerical_tensors(records[1]),
                ulps=True,
            )
            == []
        )


def test_queries_and_support_may_come_from_different_splits(tmp_path: Path) -> None:
    write_study_inputs(tmp_path, rows=13)
    shutil.copyfile(
        tmp_path / "test" / "well3__horizontal_well.csv",
        tmp_path / "test" / "well0__horizontal_well.csv",
    )
    training = load_split(tmp_path / "train")
    test = load_split(tmp_path / "test")
    config = FoldObservations.Config()
    config.directory = tmp_path / "test"
    config.geography = GeographicPrior.Config()
    config.support_directory = tmp_path / "train"
    config.support_well_ids = tuple(training)
    config.well_ids = ("well2", "well0")
    config.leave_one_out = False
    prior = config.geography.make().build(
        [trajectory(well) for well in training.values()],
        queries=[trajectory(test[name]) for name in config.well_ids],
        leave_one_out=False,
    )
    observations = config.make()
    assert [well.well_id for well in observations] == ["well2", "well0"]
    assert observations.surfaces.keys() == prior.keys()
    for name, actual in zip(config.well_ids, observations, strict=True):
        expected = prepare_well(
            test[name],
            surface=prior[name],
            calibration=ReferenceCalibration.Config().make(),
        )
        assert (
            mismatches(
                numerical_tensors(expected.horizontal),
                numerical_tensors(actual.horizontal),
                ulps=True,
            )
            == []
        )


def test_particle_slot_attaches_each_well_cache(tmp_path: Path) -> None:
    write_study_inputs(tmp_path, rows=13)
    cache = tmp_path / "cache"
    cache.mkdir()
    for offset, name in enumerate(("well0", "well1")):
        payload = _particle_payload()
        payload["tvt0"] = np.asarray(20.25 + offset, dtype=np.float64)
        write_particle_cache(cache / f"{name}.npz", payload)
    records = {
        name: read_particle_cache(cache / f"{name}.npz") for name in ("well0", "well1")
    }
    config = FoldObservations.Config()
    config.directory = tmp_path / "train"
    config.geography = GeographicPrior.Config()
    config.support_well_ids = config.well_ids = ("well1", "well0")
    slot = config.particle = ParticleCache.Config()
    slot.directory = cache
    for name, actual in zip(config.well_ids, config.make(), strict=True):
        assert actual.particle is not None
        assert (
            mismatches(
                numerical_tensors(records[name]),
                numerical_tensors(actual.particle),
                ulps=True,
            )
            == []
        )


@pytest.mark.parametrize("missing", ["directory", "geography"])
def test_observations_require_their_directory_and_geography(
    tmp_path: Path,
    missing: str,
) -> None:
    config = FoldObservations.Config()
    if missing != "directory":
        config.directory = tmp_path
    if missing != "geography":
        config.geography = GeographicPrior.Config()
    with pytest.raises(ValueError, match="directory and geography"):
        config.make()


@pytest.mark.parametrize("include_target", [False, True])
def test_expand_all_original_rows_and_extend_only_the_truncated_tail(
    include_target: bool,
) -> None:
    config = ExpandPrediction.Config()
    config.prefix_rows = 2
    config.target_rows = 5
    config.downsample = 2
    config.target_stats = (1.5, 2.0)
    prediction = np.arange(2 * 4, dtype=np.float32).reshape(2, 4)
    metadata: list[dict[str, object]] = [
        {
            "well_id": "a",
            "suffix_len": 3,
            "tvt0": 100.0,
            "submit_indices": np.arange(7, 10),
            "suffix_z": np.arange(3, dtype=np.float32),
            "TVT": np.arange(101, 104, dtype=np.float32),
        },
        {
            "well_id": "b",
            "suffix_len": 7,
            "tvt0": 200.0,
            "submit_indices": np.arange(8, 15),
            "suffix_z": np.arange(7, dtype=np.float32),
            "TVT": np.arange(201, 208, dtype=np.float32),
        },
    ]
    actual = config.make()(prediction, metadata=metadata, include_target=include_target)
    assert actual.well_ids == ("a",) * 3 + ("b",) * 7
    assert np.array_equal(
        actual.submit_indices,
        np.array([7, 8, 9, 8, 9, 10, 11, 12, 13, 14]),
    )
    assert actual.tvt.dtype == np.float32
    assert np.array_equal(
        actual.tvt,
        np.array(
            [103.5, 103.5, 105.5, 211.5, 211.5, 213.5, 213.5, 215.5, 215.5, 215.5],
            dtype=np.float32,
        ),
    )
    assert np.array_equal(actual.z, np.concatenate((np.arange(3), np.arange(7))))
    if include_target:
        target = np.concatenate((np.arange(101, 104), np.arange(201, 208))).astype(
            np.float32,
        )
        assert actual.target is not None
        assert np.array_equal(actual.target, target)
        assert pooled_rmse(actual.target, prediction=actual.tvt) == (688.5 / 10) ** 0.5
    else:
        assert actual.target is None


def test_expansion_requires_its_inherited_geometry() -> None:
    with pytest.raises(ValueError, match="window geometry"):
        ExpandPrediction.Config().make()
    config = ExpandPrediction.Config(prefix_rows=1, target_rows=2, downsample=1)
    with pytest.raises(ValueError, match="target statistics"):
        config.make()


def test_a_one_row_curve_takes_only_its_offset_and_moves_the_matched_row() -> None:
    query = augmentation_well(prefix=4, suffix=5, well_id="query")
    query = replace(
        query,
        reference_depth=np.asarray([20.25], dtype=np.float32),
        reference_gamma=np.asarray([80], dtype=np.float32),
    )
    config = ReferenceJitter.Config()
    config.smooth_probability = 1
    numpy = np.random.RandomState(29)
    python = InlineConfig(random.Random, 31).make()
    result = config.make()(query, numpy=numpy, python=python)
    reference = np.random.RandomState(29)
    reference.normal(0, config.gain_std)
    offset = np.float32(reference.normal(0, config.offset_std))
    curve = np.asarray([80], dtype=np.float32) + offset
    np.testing.assert_array_equal(result.reference_gamma, curve, strict=True)
    gamma = query.horizontal["GR"].copy()
    gamma[4] = curve[0] + (gamma[4] - np.float32(80))
    np.testing.assert_array_equal(result.horizontal["GR"], gamma, strict=True)
    np.testing.assert_array_equal(numpy.get_state()[1], reference.get_state()[1])
    assert numpy.get_state()[2] == reference.get_state()[2]
    expected = InlineConfig(random.Random, 31).make()
    expected.random()
    assert python.getstate() == expected.getstate()


class _ScriptedIntegers(random.Random):
    """Return scripted integers in call order, recording their bounds."""

    def __init__(self, integers: list[int]) -> None:
        super().__init__(0)
        self.integers = integers
        self.bounds: list[tuple[int, int]] = []

    @override
    def randint(self, a: int, b: int) -> int:
        self.bounds.append((a, b))
        return self.integers.pop(0)


def test_trend_joins_each_later_block_to_the_previous_derivative() -> None:
    config = BootstrapTrend.Config(
        minimum_suffix_rows=4,
        blocks=[DerivativeBlock.Config(length=4)],
        join_rows=2,
    )
    sampler = config.make()
    sampler.prepare(
        [
            augmentation_well(prefix=2, suffix=6, well_id="query"),
            augmentation_well(prefix=2, suffix=6, well_id="donor"),
        ],
    )
    numpy = np.random.RandomState(7)
    python = _ScriptedIntegers([0, 0, 1, 1, 0, 0, 2])
    path = sampler(10, numpy=numpy, python=python)
    assert python.bounds == [(0, 1)] * 6 + [(0, 4)]
    assert python.integers == []
    blend = (np.arange(2, dtype=np.float32) + 1) / np.float32(3)
    derivatives = np.concatenate(
        [
            np.full(4, 1 / 16, dtype=np.float32),
            (1 - blend) * np.float32(1 / 16) + blend * np.float32(1 / 64),
            np.full(2, 1 / 64, dtype=np.float32),
            [np.float32(5 / 128)],
        ],
    )
    np.testing.assert_array_equal(
        path,
        np.concatenate([[0], np.cumsum(derivatives)]).astype(np.float32),
        strict=True,
    )
    reference = np.random.RandomState(7)
    reference.random_sample(3)
    np.testing.assert_array_equal(numpy.get_state()[1], reference.get_state()[1])
    assert numpy.get_state()[2] == reference.get_state()[2]


@pytest.mark.parametrize("suffix", [999, 1000, 1001])
def test_bootstrap_pool_keeps_the_public_minimum_suffix(suffix: int) -> None:
    donor = augmentation_well(prefix=32, suffix=suffix, well_id="donor")
    sampler = BootstrapTrend.Config().make()
    if suffix < 1000:
        with pytest.raises(ValueError, match="pool is empty"):
            sampler.prepare([donor])
        return
    sampler.prepare([donor])
    numpy = np.random.RandomState(7)
    python = InlineConfig(random.Random, 11).make()
    path = sampler(1033, numpy=numpy, python=python)
    np.testing.assert_array_equal(path, np.arange(1033, dtype=np.float32) / 64)


@pytest.mark.parametrize("length", [0, -2])
def test_empty_bootstrap_request_retains_rng_and_empty_shape(length: int) -> None:
    sampler = BootstrapTrend.Config().make()
    numpy = np.random.RandomState(7)
    python = InlineConfig(random.Random, 11).make()
    before_numpy = numpy.get_state()
    before_python = python.getstate()
    result = sampler(length, numpy=numpy, python=python)
    assert result.shape == (0,)
    assert result.dtype == np.float32
    assert python.getstate() == before_python
    after = numpy.get_state()
    np.testing.assert_array_equal(before_numpy[1], after[1])
    assert before_numpy[2:] == after[2:]


def test_bootstrap_pool_interpolates_gaps_and_rejects_absent_finite_paths() -> None:
    donor = augmentation_well(prefix=32, suffix=1001, well_id="donor")
    horizontal = {name: values.copy() for name, values in donor.horizontal.items()}
    horizontal["TVT"][500] = np.nan
    sampler = BootstrapTrend.Config().make()
    sampler.prepare([replace(donor, horizontal=horizontal)])
    np.testing.assert_array_equal(
        sampler.pool[0],
        np.full(1000, 1 / 64, dtype=np.float32),
    )
    horizontal["TVT"][33:] = np.nan
    with pytest.raises(ValueError, match="pool is empty"):
        sampler.prepare([replace(donor, horizontal=horizontal)])
    with pytest.raises(ValueError, match="pool is empty"):
        sampler(
            3,
            numpy=np.random.RandomState(7),
            python=InlineConfig(random.Random, 11).make(),
        )
    config = BootstrapTrend.Config()
    for block, weight in zip(config.blocks, (-1, 0, 0), strict=True):
        block.weight = weight
    with pytest.raises(ValueError, match="positive distribution"):
        config.make()


@pytest.mark.parametrize(
    ("width", "rows", "sums"),
    [
        (1, 1, (75, 77, 83, 93, 107, 125, 147, 173, 203)),
        (4, 3, (227, 235, 253, 283, 325, 379, 445, 523, 579)),
        (20, 9, (735, 785, 857, 955, 1083, 1211, 1337, 1457, 1567)),
    ],
)
def test_reference_smoothing_rounds_each_padded_window_mean_once(
    width: int,
    rows: int,
    sums: tuple[int, ...],
) -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = ReferenceTransform.Config()
    config.gain_std = 0
    config.offset_std = 0
    config.smooth_probability = 1
    config.smooth_window = width
    result = config.make()(
        well,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(
        result.reference_gamma,
        (np.asarray(sums, dtype=np.float64) / rows).astype(np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(well.reference_gamma, 75 + np.arange(9) ** 2 * 2)


@pytest.mark.parametrize("width", [1, 2])
def test_identity_smoothing_owns_storage_and_preserves_signed_zero(width: int) -> None:
    values = np.asarray([-0.0, -0.0, -0.0], dtype=np.float32)
    result = _smooth(values, width)
    np.testing.assert_array_equal(result.view(np.uint32), values.view(np.uint32))
    assert result is not values
    assert result.dtype == np.float32


@pytest.mark.parametrize("finite", [True, False])
def test_coherent_curve_shift_preserves_horizontal_residuals(finite: bool) -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    well = replace(
        well,
        reference_depth=np.zeros(9, dtype=np.float32),
        reference_gamma=np.full(9, 80 if finite else np.nan, dtype=np.float32),
    )
    config = ReferenceJitter.Config()
    config.gain_std = 0
    config.offset_std = 0
    config.drift_std = 0
    config.smooth_probability = 1
    result = config.make()(
        well,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(result.reference_gamma, well.reference_gamma)
    for name, values in well.horizontal.items():
        np.testing.assert_array_equal(result.horizontal[name], values)
    if not finite:
        assert result is not well


@pytest.mark.parametrize(("spacing", "window"), [(45, 135), (0.5, 1.5)])
def test_reference_drift_averages_three_rows_of_its_normal_draws(
    spacing: float,
    window: float,
) -> None:
    depth = (-180 + np.arange(9) * spacing).astype(np.float32)
    well = replace(_peaked_well(), reference_depth=depth)
    reference = np.random.RandomState(7)
    reference.normal(size=2)
    draws = np.pad(reference.normal(size=9).astype(np.float32), 1, mode="edge")
    drift = ((draws[:-2].astype(np.float64) + draws[1:-1] + draws[2:]) / 3).astype(
        np.float32,
    )
    config = ReferenceJitter.Config()
    config.gain_std = config.offset_std = config.smooth_probability = 0
    config.drift_windows = (window,)
    config.drift_std = float(np.std(drift))
    result = config.make()(
        well,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(
        result.reference_gamma,
        well.reference_gamma + drift,
        strict=True,
    )


def _peaked_well() -> WellRecord:
    """Return the query well with a curve of 3s and one 12, whose mean is 4."""
    curve = np.full(9, 3, dtype=np.float32)
    curve[3] = 12
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    return replace(well, reference_gamma=curve)


def test_reference_smoothing_blends_the_three_row_mean_into_the_curve() -> None:
    config = ReferenceJitter.Config()
    config.gain_std = config.offset_std = config.drift_std = 0
    config.smooth_probability = 1
    config.smooth_windows = (3,)
    config.smooth_blend = (0.25, 0.25)
    result = config.make()(
        _peaked_well(),
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(
        result.reference_gamma,
        np.asarray([3, 3, 3.75, 10.5, 3.75, 3, 3, 3, 3], dtype=np.float32),
        strict=True,
    )


@pytest.mark.parametrize(("seed", "low", "peak"), [(6, 3.25, 10), (7, 2.75, 14)])
def test_reference_gain_clips_to_its_bounds_around_the_curve_mean(
    seed: int,
    low: float,
    peak: float,
) -> None:
    well = _peaked_well()
    config = ReferenceJitter.Config()
    config.gain_std = 100
    config.gain_bounds = (0.75, 1.25)
    config.offset_std = config.drift_std = config.smooth_probability = 0
    result = config.make()(
        well,
        numpy=np.random.RandomState(seed),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(
        result.reference_gamma,
        np.where(
            cast("NDArray[np.bool_]", well.reference_gamma == 12),
            np.float32(peak),
            np.float32(low),
        ),
        strict=True,
    )


def test_constant_gamma_bias_and_reversed_single_derivative_blocks() -> None:
    bias = GammaBias.Config()
    bias.components = [BoxcarComponent.Config(window=1, weight=1)]
    bias.depth_std = 0
    bias.ranges = [MismatchRange.Config(lower=0, upper=0, weight=1)]
    bias.offset_std = 0
    result = bias.make()(
        np.zeros(3, dtype=np.float32),
        np.full(3, 80, dtype=np.float64),
        reference_depth=np.asarray([-1, 1], dtype=np.float32),
        reference_gamma=np.asarray([80, 80], dtype=np.float32),
        numpy=np.random.RandomState(7),
    )
    np.testing.assert_array_equal(result, np.zeros(3, dtype=np.float32))
    sampler_config = BootstrapTrend.Config()
    sampler_config.reverse_probability = 1
    sampler = sampler_config.make()
    sampler.prepare([augmentation_well(prefix=32, suffix=1001, well_id="donor")])
    path = sampler(
        5,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(path, -np.arange(5, dtype=np.float32) / 64)


@pytest.mark.parametrize("nan_pattern", [True, False])
def test_prefix_shift_and_cyclic_gamma_keep_whole_input_ownership(
    nan_pattern: bool,
) -> None:
    query = augmentation_well(prefix=512, suffix=193, well_id="query")
    horizontal = {name: values.copy() for name, values in query.horizontal.items()}
    horizontal["GR"][:] = np.nan
    query = replace(query, horizontal=horizontal)
    config = PathSimulation.Config()
    config.prefix_sample_rows = 256
    config.shift_probability = 1
    config.shift_range = 0
    config.shift_nan_pattern = FixedNanPattern.Config(shift=nan_pattern)
    config.gamma_noise_shift_probability = 1
    config.reference_jitter.probability = 0
    config.reverse_probability = 0
    config.reference_transform.probability = 0
    config.reference_drift_probability = 0
    config.stretch_probability = 0
    config.tail_cut_probability = 0
    pipeline = config.make()
    pipeline.prepare([augmentation_well(prefix=32, suffix=1001, well_id="donor")])
    result = pipeline(
        query,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(
        result.horizontal["Z"] + result.horizontal["TVT"],
        query.horizontal["Z"] + query.horizontal["TVT"],
    )
    np.testing.assert_array_equal(
        result.horizontal["TVT_input"][:512],
        result.horizontal["TVT"][:512],
    )
    assert np.isnan(result.horizontal["GR"]).all()
    for name, values in query.horizontal.items():
        np.testing.assert_array_equal(values, horizontal[name])
    assert result.horizontal["TVT"] is not query.horizontal["TVT"]


@pytest.mark.parametrize("length", [0, -2])
def test_bootstrap_rejects_nonpositive_candidate_blocks(length: int) -> None:
    config = BootstrapTrend.Config()
    config.blocks = [DerivativeBlock.Config(length=length, weight=1)]
    with pytest.raises(ValueError, match=r"block lengths.*positive"):
        config.make()


def test_bootstrap_rejects_finite_weights_with_overflowing_total() -> None:
    config = BootstrapTrend.Config()
    for block in config.blocks:
        block.weight = 1e308
    with pytest.raises(ValueError, match="positive distribution"):
        config.make()


@pytest.mark.parametrize(
    ("component", "weight"),
    [(True, 3e38), (True, 1e39), (False, 1e308)],
)
def test_gamma_rejects_unusable_totals_at_construction(
    component: bool,
    weight: float,
) -> None:
    config = GammaBias.Config()
    parts = config.components if component else config.ranges
    for part in parts:
        part.weight = weight
    name = "component" if component else "range"
    with pytest.raises(ValueError, match=f"^Gamma {name} weights must form a positive"):
        config.make()


def test_image_at_interpolates_inside_and_zeros_outside_the_rows() -> None:
    values = np.arange(6, dtype=np.float32).reshape(3, 2)
    positions = np.asarray([-0.5, 0, 0.25, 2, 2.5, np.nan, np.inf], dtype=np.float32)
    expected = np.asarray(
        [[0, 0], [0, 1], [0.5, 1.5], [4, 5], [0, 0], [0, 0], [0, 0]],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(_image_at(values, positions), expected, strict=True)


@pytest.mark.parametrize("component", [ReferenceJitter, ReferenceTransform])
@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_components_apply_their_own_probability_with_one_gate_draw(
    component: type[ReferenceJitter | ReferenceTransform],
    probability: float,
) -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = component.Config()
    config.probability = probability
    part = config.make()
    python = InlineConfig(random.Random, 11).make()
    gate = InlineConfig(random.Random, 11).make()
    gate.random()
    result = part.apply(well, numpy=np.random.RandomState(7), python=python)
    if probability == 0:
        assert result is well
        assert python.getstate() == gate.getstate()
        return
    direct = part(well, numpy=np.random.RandomState(7), python=gate)
    assert python.getstate() == gate.getstate()
    np.testing.assert_array_equal(result.reference_gamma, direct.reference_gamma)
    assert result is not well


@pytest.mark.parametrize("shift", [False, True])
def test_fixed_nan_pattern_never_draws_while_sampled_pattern_draws_once(
    shift: bool,
) -> None:
    fixed = FixedNanPattern.Config(shift=shift).make()
    python = InlineConfig(random.Random, 5).make()
    before = python.getstate()
    assert fixed(python) is shift
    assert python.getstate() == before
    sampled = SampledNanPattern.Config(weights={shift: 1.0}).make()
    assert sampled(python) is shift
    expected = InlineConfig(random.Random, 5).make()
    expected.random()
    assert python.getstate() == expected.getstate()


@pytest.mark.parametrize("prefix", [32, 512])
def test_reversal_defines_short_prefixes_and_preserves_empty_target_windows(
    prefix: int,
) -> None:
    config = _reversal_config()
    query = augmentation_well(prefix=prefix, suffix=1, well_id="query")
    result = config.make()(
        query,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    retained = prefix + 1 if prefix == 32 else 162
    np.testing.assert_array_equal(
        result.horizontal["MD"],
        np.arange(retained, dtype=np.float32),
        strict=True,
    )
    assert np.isfinite(result.horizontal["TVT_input"]).all()
    features = ImageFeatures.Config()
    features.prefix_rows = 32
    features.target_rows = 64
    features.reference_columns = 3
    item = features.make()(result, training=True)
    prediction = torch.from_numpy(item.arrays["target"]).requires_grad_()
    logits = torch.zeros(*prediction.shape, 3, requires_grad=True)
    loss, details = PosteriorLoss.Config().make()(
        prediction,
        logits=logits,
        target=torch.zeros_like(prediction),
        probabilities=torch.from_numpy(item.arrays["typewell_target_probs"]),
        gamma_error=torch.from_numpy(item.auxiliary["GR_penalty_error"]),
        mask=torch.from_numpy(item.arrays["target_mask"]),
    )
    assert loss == 0
    assert all(value == 0 for value in details.values())
    loss.backward()
    assert prediction.grad is not None
    assert logits.grad is not None
    assert torch.count_nonzero(prediction.grad) == 0
    assert torch.count_nonzero(logits.grad) == 0


@pytest.mark.parametrize("jitter", [False, True])
@pytest.mark.parametrize("finite", [False, True])
def test_simulation_results_own_every_input_array(jitter: bool, finite: bool) -> None:
    query = augmentation_well(prefix=32, suffix=33, well_id="query")
    if not finite:
        query = replace(query, reference_gamma=np.full(9, np.nan, dtype=np.float32))
    if jitter:
        transform = ReferenceJitter.Config().make()
    else:
        config = _reversal_config()
        config.reverse_probability = 0
        transform = config.make()
    result = transform(
        query,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    assert result is not query
    assert result.horizontal is not query.horizontal
    assert not np.shares_memory(result.reference_depth, query.reference_depth)
    assert not np.shares_memory(result.reference_gamma, query.reference_gamma)
    assert result.particle is not query.particle
    assert result.particle is not None
    assert query.particle is not None
    for name, values in query.particle.items():
        assert not np.shares_memory(result.particle[name], values)
    for name, values in query.horizontal.items():
        assert not np.shares_memory(result.horizontal[name], values)


@pytest.mark.parametrize("prefix_sample_rows", [0, 4])
def test_visible_path_shift_checks_selected_rows_after_prefix_inclusion(
    prefix_sample_rows: int,
) -> None:
    query = augmentation_well(prefix=32, suffix=0, well_id="query")
    config = _reversal_config()
    config.shift_probability = 1
    config.reverse_probability = 0
    config.prefix_sample_rows = prefix_sample_rows
    simulation = config.make()
    simulation.prepare([augmentation_well(prefix=32, suffix=1001, well_id="donor")])
    numpy = np.random.RandomState(7)
    python = InlineConfig(random.Random, 11).make()
    numpy_before = full_rng_record(numpy=numpy, python=python)
    actual = simulation(query, numpy=numpy, python=python)
    numpy_after = full_rng_record(numpy=numpy, python=python)
    same_numpy = all(
        torch.equal(values, numpy_after[name])
        for name, values in numpy_before.items()
        if name.startswith("rng/numpy/")
    )
    if prefix_sample_rows > 0:
        assert not np.array_equal(actual.horizontal["TVT"], query.horizontal["TVT"])
        assert not same_numpy
    else:
        for name, values in query.horizontal.items():
            np.testing.assert_array_equal(actual.horizontal[name], values)
        expected = InlineConfig(random.Random, 11).make()
        for _ in range(13):
            expected.random()
        assert python.getstate() == expected.getstate()
        assert same_numpy


def _reversal_config() -> PathSimulation.Config:
    config = PathSimulation.Config()
    config.shift_probability = 0
    config.reference_jitter.probability = 0
    config.reverse_probability = 1
    config.reference_transform.probability = 0
    config.reference_drift_probability = 0
    config.stretch_probability = 0
    config.tail_cut_probability = 0
    return config


@pytest.mark.parametrize(
    ("values", "width", "expected"),
    [
        ((0.5, 1, 2, 7, 6), 2, (0.75, 1.5, 4.5, 6.5)),
        # A float32 sum rounds 2**24 + 1 back to 2**24; float64 keeps (2**24 + 2) / 3.
        ((2**24, 1, 1, 7, 7), 3, (5_592_406, 3, 5)),
    ],
)
def test_boxcar_averages_each_complete_window_in_float64(
    values: tuple[float, ...],
    width: int,
    expected: tuple[float, ...],
) -> None:
    noise = np.asarray(values, dtype=np.float32)
    np.testing.assert_array_equal(
        _boxcar_mean(noise, width=width),
        np.asarray(expected, dtype=np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(noise, values)


def test_flat_drift_noise_leaves_the_paired_curve_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def flat(values: object) -> float:
        del values
        return 0.0

    monkeypatch.setattr(np, "std", flat)
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = ReferenceJitter.Config()
    config.gain_std = config.offset_std = config.smooth_probability = 0
    config.drift_std = 1
    result = config.make()(
        well,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(result.reference_gamma, well.reference_gamma)


def test_shifted_nan_pattern_zero_fills_a_region_without_finite_gamma() -> None:
    query = augmentation_well(prefix=32, suffix=1001, well_id="query")
    query = replace(query, reference_gamma=np.full_like(query.reference_gamma, np.nan))
    config = _reversal_config()
    config.shift_probability = 1
    config.reverse_probability = 0
    config.shift_nan_pattern = FixedNanPattern.Config(shift=True)
    simulation = config.make()
    simulation.prepare([augmentation_well(prefix=32, suffix=1001, well_id="donor")])
    result = simulation(
        query,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    suffix = np.isnan(query.horizontal["TVT_input"])
    assert np.isfinite(result.horizontal["GR"][suffix]).sum() < suffix.sum()


def test_bootstrap_pool_skips_donors_without_a_small_derivative() -> None:
    steep = augmentation_well(prefix=32, suffix=1001, well_id="donor")
    horizontal = {name: values.copy() for name, values in steep.horizontal.items()}
    horizontal["TVT"] = np.arange(1033, dtype=np.float32)
    sampler = BootstrapTrend.Config().make()
    sampler.prepare(
        [
            replace(steep, horizontal=horizontal),
            augmentation_well(prefix=32, suffix=1001, well_id="donor"),
        ],
    )
    assert len(sampler.pool) == 1
    np.testing.assert_array_equal(sampler.pool[0], np.full(1000, 1 / 64, np.float32))


def test_reference_sharpening_adds_the_scaled_detail_and_one_uniform_draw() -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = ReferenceTransform.Config(
        gain_std=0,
        offset_std=0,
        smooth_probability=0,
        sharpen_probability=1,
        sharpen_alpha=(0.25, 0.25),
    )
    numpy = np.random.RandomState(7)
    result = config.make()(
        well,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    detail = well.reference_gamma - _smooth(well.reference_gamma, 5)
    np.testing.assert_array_equal(
        result.reference_gamma,
        well.reference_gamma + np.float32(0.25) * detail,
        strict=True,
    )
    reference = np.random.RandomState(7)
    reference.normal(size=2)
    reference.uniform()
    np.testing.assert_array_equal(numpy.get_state()[1], reference.get_state()[1])
    assert numpy.get_state()[2] == reference.get_state()[2]


def test_gamma_noise_shift_leaves_a_well_without_hidden_rows_unchanged() -> None:
    query = augmentation_well(prefix=32, suffix=0, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.gamma_noise_shift_probability = 1
    numpy = np.random.RandomState(7)
    result = config.make()(
        query,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(result.horizontal["GR"], query.horizontal["GR"])
    np.testing.assert_array_equal(
        numpy.get_state()[1],
        np.random.RandomState(7).get_state()[1],
    )


@pytest.mark.parametrize("maximum_tail_cut", [0.5, 0.01])
def test_tail_cut_drops_a_sampled_fraction_of_the_hidden_rows(
    maximum_tail_cut: float,
) -> None:
    query = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.tail_cut_probability = 1
    config.maximum_tail_cut = maximum_tail_cut
    result = config.make()(
        query,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    count = min(int(33 * np.random.RandomState(7).uniform(0, maximum_tail_cut)), 32)
    assert (count > 0) == (maximum_tail_cut == 0.5)
    for name, values in query.horizontal.items():
        np.testing.assert_array_equal(result.horizontal[name], values[: 65 - count])


def test_a_single_hidden_row_is_never_cut() -> None:
    query = augmentation_well(prefix=32, suffix=1, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.tail_cut_probability = 1
    numpy = np.random.RandomState(7)
    result = config.make()(
        query,
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    assert len(result.horizontal["MD"]) == 33
    assert numpy.get_state()[2] == np.random.RandomState(7).get_state()[2]


def test_faults_add_retained_depth_jumps_after_the_first_row() -> None:
    query = augmentation_well(prefix=32, suffix=65, well_id="query")
    donor = augmentation_well(prefix=32, suffix=1001, well_id="donor")
    paths: list[NDArray[np.float32] | NDArray[np.float64]] = []
    for probability in (0.0, 1.0):
        config = _reversal_config()
        config.reverse_probability = 0
        config.shift_probability = 1
        config.shift_range = 0
        config.fault_probability = probability
        simulation = config.make()
        simulation.prepare([donor])
        result = simulation(
            query,
            numpy=np.random.RandomState(7),
            python=InlineConfig(random.Random, 11).make(),
        )
        paths.append(result.horizontal["TVT"])
    change = (paths[1] - paths[0])[32:]
    assert change[0] == 0
    assert np.abs(np.diff(change)).max() > 0.149


def test_a_zero_fault_count_adds_no_jump_and_draws_no_positions() -> None:
    query = augmentation_well(prefix=32, suffix=65, well_id="query")
    donor = augmentation_well(prefix=32, suffix=1001, well_id="donor")
    results: list[WellRecord] = []
    for probability in (0.0, 1.0):
        config = _reversal_config()
        config.reverse_probability = 0
        config.shift_probability = 1
        config.fault_probability = probability
        config.maximum_faults = 0
        simulation = config.make()
        simulation.prepare([donor])
        numpy = np.random.RandomState(7)
        if probability == 0:
            numpy.randint(0, 1)  # The fault count the enabled event samples.
        results.append(
            simulation(
                query,
                numpy=numpy,
                python=InlineConfig(random.Random, 11).make(),
            ),
        )
    assert list(results[1].horizontal) == list(results[0].horizontal)
    for name, values in results[0].horizontal.items():
        np.testing.assert_array_equal(results[1].horizontal[name], values, strict=True)


def test_particle_mask_zeros_every_particle_plane_and_nothing_else() -> None:
    features = ImageFeatures.Config()
    features.channels = ["gr", "pf_prob", "gr_std", "pf_tvt"]
    config = ImageAugmentation.Config()
    config.rotate_probability = config.sequence_probability = 0
    config.channel_probability = config.particle_mask_probability = 1
    config.channel_mask_probability = 0
    planes = np.arange(1, 25, dtype=np.float32).reshape(4, 2, 3)
    item = FeatureItem(
        arrays={"unet_static": planes.copy(), "suffix_mask": np.ones(2, dtype=bool)},
        auxiliary={},
        metadata={},
    )
    config.make()(
        item,
        features=features,
        numpy=np.random.RandomState(7),
        python=InlineConfig(random.Random, 11).make(),
    )
    expected = planes.copy()
    expected[[1, 3]] = 0
    np.testing.assert_array_equal(item.arrays["unet_static"], expected)


def test_sequence_mask_without_suffix_rows_keeps_the_image_and_stream() -> None:
    config = ImageAugmentation.Config()
    config.rotate_probability = config.channel_probability = 0
    config.sequence_probability = 1
    planes = np.ones((2, 3, 4), dtype=np.float32)
    item = FeatureItem(
        arrays={
            "unet_static": planes.copy(),
            "geo_s_rel_prior": np.ones(3, dtype=np.float32),
            "suffix_mask": np.zeros(3, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    numpy = np.random.RandomState(7)
    config.make()(
        item,
        features=ImageFeatures.Config(),
        numpy=numpy,
        python=InlineConfig(random.Random, 11).make(),
    )
    np.testing.assert_array_equal(item.arrays["unet_static"], planes)
    np.testing.assert_array_equal(item.arrays["geo_s_rel_prior"], np.ones(3))
    np.testing.assert_array_equal(
        numpy.get_state()[1],
        np.random.RandomState(7).get_state()[1],
    )


def test_prepared_well_averages_only_observed_formations() -> None:
    nan = np.nan
    horizontal = {
        "MD": np.arange(3, dtype=np.float64),
        "X": np.zeros(3),
        "Y": np.zeros(3),
        "Z": np.zeros(3),
        "GR": np.full(3, 80.0),
        "TVT_input": np.asarray([1, 2, nan]),
        **{name: np.full(3, nan) for name in FORMATIONS},
    }
    horizontal["ANCC"] = np.asarray([nan, 4, 8])
    horizontal["EGFDL"] = np.asarray([2, nan, 6])
    raw = RawWell(
        well_id="w",
        horizontal=horizontal,
        reference_depth=np.asarray([0, 4], dtype=np.float64),
        reference_gamma=np.asarray([70, 90], dtype=np.float64),
    )
    prepared = prepare_well(
        raw,
        surface=RelativeSurface(values=np.zeros(3, dtype=np.float32), diagnostics={}),
        calibration=ReferenceCalibration.Config().make(),
    )
    np.testing.assert_array_equal(
        prepared.horizontal["S_avg"],
        np.asarray([3, 3, 7], dtype=np.float32),
        strict=True,
    )
    assert "geo_nbr_std" not in prepared.horizontal
    assert not set(FORMATIONS).intersection(prepared.horizontal)


def test_prepared_curve_sorts_by_depth_and_keeps_tied_rows_in_order() -> None:
    # Seventeen descending rows reach NumPy's unstable sort kernels; rows 5 and 6
    # tie at depth 15.
    depth = np.arange(20.0, 3, -1)
    depth[6] = depth[5]
    zeros = np.zeros(3)
    raw = RawWell(
        well_id="w",
        horizontal={
            "MD": np.arange(3.0),
            "X": zeros,
            "Y": zeros,
            "Z": zeros,
            "GR": np.full(3, np.nan),
            "TVT_input": np.asarray([1, 2, np.nan]),
        },
        reference_depth=depth,
        reference_gamma=np.arange(17.0) * 10,
    )
    prepared = prepare_well(
        raw,
        surface=RelativeSurface(values=np.zeros(3, dtype=np.float32), diagnostics={}),
        calibration=ReferenceCalibration.Config().make(),
    )
    order = [16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 5, 6, 4, 3, 2, 1, 0]
    np.testing.assert_array_equal(
        prepared.reference_depth,
        depth[order].astype(np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(
        prepared.reference_gamma,
        np.asarray(order, dtype=np.float32) * 10,
        strict=True,
    )


class _FixedDraw(random.Random):
    """Return one fixed uniform draw, so a gate sits exactly on its probability."""

    @override
    def random(self) -> float:
        return 0.5


def test_a_gate_draw_equal_to_the_probability_skips_the_component() -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = ReferenceJitter.Config()
    config.probability = 0.5
    result = config.make().apply(
        well,
        numpy=np.random.RandomState(7),
        python=_FixedDraw(),
    )
    assert result is well


@pytest.mark.parametrize("nested", [False, True])
def test_image_gates_exclude_a_draw_equal_to_their_probability(*, nested: bool) -> None:
    features = ImageFeatures.Config()
    features.channels = ["gr", "pf_tvt"]
    features.reference_columns = 3
    config = ImageAugmentation.Config()
    config.rotate_probability = config.sequence_probability = 0.5
    config.channel_probability = 1.0 if nested else 0.5
    config.channel_mask_probability = 0.5 if nested else 1.0
    config.particle_mask_probability = config.channel_mask_probability
    planes = np.arange(1, 25, dtype=np.float32).reshape(2, 4, 3)
    item = FeatureItem(
        arrays={
            "unet_static": planes.copy(),
            "geo_s_rel_prior": np.ones(4, dtype=np.float32),
            "target": np.arange(4, dtype=np.float32),
            "target_mask": np.ones(4, dtype=bool),
            "suffix_mask": np.ones(4, dtype=bool),
        },
        auxiliary={},
        metadata={},
    )
    config.make()(
        item,
        features=features,
        numpy=np.random.RandomState(7),
        python=_FixedDraw(),
    )
    np.testing.assert_array_equal(item.arrays["unet_static"], planes)
    np.testing.assert_array_equal(item.arrays["geo_s_rel_prior"], np.ones(4))


@pytest.mark.parametrize("seed", range(4))
def test_sequence_mask_zeros_one_interval_of_the_suffix(seed: int) -> None:
    config = ImageAugmentation.Config()
    config.rotate_probability = config.channel_probability = 0
    config.sequence_probability = 1
    config.sequence_mask_ratio = 0.9
    suffix = np.ones(12, dtype=bool)
    suffix[:2] = False
    item = FeatureItem(
        arrays={
            "unet_static": np.ones((2, 12, 3), dtype=np.float32),
            "geo_s_rel_prior": np.ones(12, dtype=np.float32),
            "suffix_mask": suffix,
        },
        auxiliary={},
        metadata={},
    )
    config.make()(
        item,
        features=ImageFeatures.Config(),
        numpy=np.random.RandomState(seed),
        python=_python(seed),
    )
    prior = item.arrays["geo_s_rel_prior"]
    count = math.ceil(np.random.RandomState(seed).uniform(0, 0.9) * 10)
    begin = int(prior.argmin())
    assert begin >= 2
    expected = np.ones(12, dtype=np.float32)
    expected[begin : begin + count] = 0
    np.testing.assert_array_equal(prior, expected)
    np.testing.assert_array_equal(
        item.arrays["unet_static"],
        np.broadcast_to(prior[None, :, None], (2, 12, 3)),
    )


def _python(seed: int = 11) -> random.Random:
    return InlineConfig(random.Random, seed).make()


def test_simulation_gates_exclude_a_draw_equal_to_their_probability() -> None:
    config = PathSimulation.Config()
    config.shift_probability = config.reverse_probability = 0.5
    config.gamma_noise_shift_probability = config.reference_drift_probability = 0.5
    config.stretch_probability = config.tail_cut_probability = 0.5
    config.reference_jitter.probability = config.reference_transform.probability = 0.5
    query = augmentation_well(prefix=32, suffix=33, well_id="query")
    result = config.make()(query, numpy=np.random.RandomState(7), python=_FixedDraw())
    assert result.horizontal.keys() == query.horizontal.keys()
    for name, values in query.horizontal.items():
        np.testing.assert_array_equal(result.horizontal[name], values, strict=True)
    np.testing.assert_array_equal(result.reference_depth, query.reference_depth)
    np.testing.assert_array_equal(result.reference_gamma, query.reference_gamma)


def test_a_texture_draw_equal_to_its_probability_changes_no_texture() -> None:
    well = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = ReferenceTransform.Config(gain_std=0, offset_std=0)
    config.smooth_probability = 0.5
    config.sharpen_probability = 0
    result = config.make()(well, numpy=np.random.RandomState(7), python=_FixedDraw())
    np.testing.assert_array_equal(result.reference_gamma, well.reference_gamma)


def test_a_partly_observed_curve_gains_about_its_finite_mean() -> None:
    well = _peaked_well()
    curve = well.reference_gamma.copy()
    curve[0] = np.nan
    config = ReferenceJitter.Config()
    config.gain_bounds = (0.75, 0.75)
    config.offset_std = config.drift_std = config.smooth_probability = 0
    result = config.make()(
        replace(well, reference_gamma=curve),
        numpy=np.random.RandomState(7),
        python=_python(),
    )
    mean = np.float32((7 * 3 + 12) / 8)
    np.testing.assert_array_equal(
        result.reference_gamma,
        mean + np.float32(0.75) * (curve - mean),
        strict=True,
    )


def test_a_two_row_curve_drifts_but_is_too_short_to_smooth() -> None:
    well = replace(
        augmentation_well(prefix=4, suffix=5, well_id="query"),
        reference_depth=np.asarray([0, 0.5], dtype=np.float32),
        reference_gamma=np.asarray([80, 90], dtype=np.float32),
    )
    config = ReferenceJitter.Config()
    config.gain_std = config.offset_std = 0
    config.drift_std = 2
    config.drift_windows = (0.5,)
    config.smooth_probability = 1
    result = config.make()(well, numpy=np.random.RandomState(7), python=_python())
    drift = result.reference_gamma - well.reference_gamma
    assert float(np.std(drift)) == pytest.approx(2, rel=1e-5)


def test_a_three_row_curve_is_long_enough_to_smooth() -> None:
    well = replace(
        augmentation_well(prefix=4, suffix=5, well_id="query"),
        reference_depth=np.asarray([0, 1, 2], dtype=np.float32),
        reference_gamma=np.asarray([3, 12, 3], dtype=np.float32),
    )
    config = ReferenceJitter.Config()
    config.gain_std = config.offset_std = config.drift_std = 0
    config.smooth_probability = 1
    config.smooth_windows = (3,)
    config.smooth_blend = (0.25, 0.25)
    result = config.make()(well, numpy=np.random.RandomState(7), python=_python())
    np.testing.assert_array_equal(
        result.reference_gamma,
        np.asarray([3.75, 10.5, 3.75], dtype=np.float32),
        strict=True,
    )


def test_sampled_nan_pattern_follows_its_weights() -> None:
    pattern = SampledNanPattern.Config(weights={True: 0.0, False: 1.0}).make()
    python = _python()
    assert not any(pattern(python) for _ in range(8))


def test_loader_hands_its_declared_options_to_pytorch() -> None:
    config = WellLoader.Config()
    config.seed = 0
    config.dataset.streams.seed = 7
    config.dataset.transform.paths = config.dataset.transform.images = None
    config.dataset.observations = InlineConfig(tuple, [feature_well()] * 2)
    config.batch_size = 2
    config.num_workers = 2
    config.prefetch_factor = 3
    config.pin_memory = True
    built = config.make()
    loader = built.loader
    assert loader.batch_size == loader.num_workers == 2
    assert loader.prefetch_factor == 3
    assert loader.pin_memory is True
    assert loader.drop_last is True
    assert built.generator.initial_seed() == 0
    assert isinstance(loader.sampler, RandomSampler)


def test_the_loader_seed_alone_orders_the_wells() -> None:
    order = _well_order(seed=0, streams=7, ambient=0)
    assert _well_order(seed=0, streams=8, ambient=1) == order
    assert _well_order(seed=1, streams=7, ambient=0) != order


def _well_order(*, seed: int, streams: int, ambient: int) -> list[object]:
    """Return the order in which a loader visits eight wells."""
    config = WellLoader.Config()
    config.seed = seed
    config.dataset.streams.seed = streams
    config.num_workers = 0
    config.dataset.transform.paths = config.dataset.transform.images = None
    config.dataset.observations = InlineConfig(tuple, [feature_well()] * 8)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(ambient)
        return list(config.make().loader.sampler)


@pytest.mark.parametrize("training", [False, True])
def test_padding_after_the_last_cached_particle_row_changes_nothing(
    *,
    training: bool,
) -> None:
    """The last image row sits exactly on the last cached row."""
    well = feature_well()
    assert well.particle is not None
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    config.channels = ["gr", "pf_prob", "pf_tvt"]
    config.particle = ParticleFeatures.Config()
    trimmed = {name: values[:3] for name, values in well.particle.items()}
    padded_item, trimmed_item = (
        config.make()(replace(well, particle=cache), training=training).arrays
        for cache in (well.particle, trimmed)
    )
    for name, values in padded_item.items():
        np.testing.assert_array_equal(trimmed_item[name], values, strict=True)


def test_trend_reverses_each_block_longer_than_a_row_before_joining() -> None:
    donor = np.asarray([1, 2, 3, 4, 6], dtype=np.float32) / np.float32(64)
    sampler = _trend(length=2, donor=donor, reverse_probability=1.0)
    python = _ScriptedIntegers([0, 0, 0, 0, 1, 0, 2])
    path = sampler(6, numpy=np.random.RandomState(7), python=python)
    first = np.asarray([-2, -1], dtype=np.float32) / 64
    blend = np.asarray([1, 2], dtype=np.float32) / np.float32(3)
    second = (1 - blend) * np.float32(-1 / 64) + blend * (
        np.asarray([-3, -2], dtype=np.float32) / 64
    )
    third = np.float32(0.5) * second[1:] + np.float32(0.5) * donor[2:3]
    np.testing.assert_array_equal(
        path,
        np.concatenate([[0], np.cumsum(np.concatenate([first, second, third]))]).astype(
            np.float32,
        ),
        strict=True,
    )


def _trend(
    *,
    length: int,
    donor: NDArray[np.float32],
    reverse_probability: float = 0.0,
) -> BootstrapTrend:
    """Build a sampler of one block length over one donor."""
    sampler = BootstrapTrend.Config(
        blocks=[DerivativeBlock.Config(length=length)],
        join_rows=2,
        reverse_probability=reverse_probability,
    ).make()
    sampler.pool = [donor]
    return sampler


def test_a_trend_draw_equal_to_its_probability_reverses_no_block() -> None:
    donor = np.asarray([1, 2], dtype=np.float32) / np.float32(64)
    sampler = _trend(length=5, donor=donor, reverse_probability=0.5)
    path = sampler(3, numpy=np.random.RandomState(7), python=_FixedDraw())
    np.testing.assert_array_equal(path, np.asarray([0, 1, 3], np.float32) / 64)


def test_a_one_row_trend_is_its_anchor() -> None:
    sampler = _trend(length=5, donor=np.ones(2, dtype=np.float32))
    path = sampler(1, numpy=np.random.RandomState(7), python=_python())
    np.testing.assert_array_equal(path, np.zeros(1, np.float32), strict=True)


def test_block_weights_are_normalized_and_may_be_zero() -> None:
    assert _weighted_blocks(3, 0, 1).make().weights.tolist() == [0.75, 0, 0.25]


def _weighted_blocks(*weights: float) -> BootstrapTrend.Config:
    return BootstrapTrend.Config(
        blocks=[DerivativeBlock.Config(length=1, weight=weight) for weight in weights],
    )


@pytest.mark.parametrize(
    "weights",
    [(-1, 2), (0, 0), (math.nan, 1), (math.inf, 1), (math.inf, -math.inf)],
)
def test_unusable_block_weights_are_refused(weights: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match=r"^Bootstrap block weights must form"):
        _weighted_blocks(*weights).make()


def test_bootstrap_pool_reads_float64_truth_and_excludes_the_step_bound() -> None:
    config = BootstrapTrend.Config(minimum_suffix_rows=3, maximum_step=0.25)
    sampler = config.make()
    sampler.prepare(
        [
            _donor(math.nan, 1, math.nan),
            _donor(0.1, math.nan, 0.3),
            _donor(0, 0.25, 0.375),
        ],
    )
    gap, bounded = sampler.pool
    ends = np.asarray([0.1, 0.3], dtype=np.float32)
    filled = np.asarray([ends[0], ends.astype(np.float64).mean(), ends[1]], np.float32)
    np.testing.assert_array_equal(gap, np.diff(filled), strict=True)
    np.testing.assert_array_equal(bounded, np.asarray([0.125], np.float32), strict=True)


def _donor(*depths: float) -> WellRecord:
    """Return a well whose hidden float64 truth is ``depths``."""
    well = augmentation_well(prefix=2, suffix=3, well_id="donor")
    truth = np.asarray([0, 0, *depths], dtype=np.float64)
    return replace(well, horizontal={**well.horizontal, "TVT": truth})


def test_gamma_bias_reads_past_the_curve_as_its_ends_and_clips() -> None:
    config = GammaBias.Config()
    config.components = [BoxcarComponent.Config(window=1, weight=2.0)]
    config.depth_std = config.offset_std = 0
    config.clip = 30
    raw = np.asarray([0, 5, 25, 40], dtype=np.float32)
    scale = float(np.std(raw))
    config.ranges = [
        MismatchRange.Config(lower=scale, upper=scale, weight=2.0) for _ in range(2)
    ]
    result = config.make()(
        np.asarray([-1, 0.5, 1.5, 3], dtype=np.float32),
        np.zeros(4),
        reference_depth=np.asarray([0, 1, 2], dtype=np.float32),
        reference_gamma=np.asarray([0, 10, 40], dtype=np.float32),
        numpy=np.random.RandomState(7),
    )
    np.testing.assert_array_equal(
        result,
        np.asarray([0, 5, 25, 30], dtype=np.float32),
        strict=True,
    )


def test_normalization_divides_each_row_by_its_own_mass() -> None:
    values = np.asarray([[0.125, 0.25, 0, 0.125], [1, 2, 0, 1]], dtype=np.float32)
    np.testing.assert_array_equal(
        normalize_probability(values),
        np.asarray([[0.25, 0.5, 0, 0.25]] * 2, dtype=np.float32),
        strict=True,
    )


def test_probability_images_decode_to_float32_mass() -> None:
    np.testing.assert_array_equal(
        image_probability(np.log(np.asarray([[1, 4]], np.float32)), columns=3),
        np.asarray([[0, 1]], dtype=np.float32),
        strict=True,
    )


def test_mass_shifted_far_past_the_axis_leaves_an_empty_row() -> None:
    values = np.asarray([[0.25, 0.5, 0.25]] * 2, dtype=np.float32)
    shifted = shift_probability_axis(
        values,
        delta=np.asarray([1000, -1000], dtype=np.float32),
        axis=np.asarray([-1, 0, 1], dtype=np.float32),
    )
    np.testing.assert_array_equal(shifted, np.zeros((2, 3), np.float32), strict=True)


def test_quadratic_fits_six_rows_after_a_bin_with_five() -> None:
    values = np.full(30, np.nan, dtype=np.float32)
    values[:5] = 1
    center, half_span = 5, 4
    for row in (1, 3, 4, 5, 7, 9):
        x = (row - center) / half_span
        values[10 + row] = 2 * x**2 - 3 * x + 5
    result = _quadratic(values, np.ones(30, dtype=bool), downsample=10, bins=3)
    np.testing.assert_array_equal(result[[0, 2]], np.full((2, 4), np.nan))
    np.testing.assert_allclose(result[1:2], [[2, -3, 5, 0]], rtol=1e-6, atol=1e-6)


def test_collation_narrows_float64_observations() -> None:
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    item = config.make()(feature_well(), training=True)
    item.arrays["z_rel"] = item.arrays["z_rel"].astype(np.float64)
    batch = cast("Batch", collate_features([item, item]))
    assert batch["z_rel"].dtype == torch.float32


def test_a_well_without_truth_or_row_numbers_evaluates_the_same_image() -> None:
    """The competition's test split has neither column."""
    well = feature_well()
    config = ImageFeatures.Config(prefix_rows=32, target_rows=64, reference_columns=7)
    config.channels = ["gr", "pf_prob", "pf_tvt"]
    config.particle = ParticleFeatures.Config()
    horizontal = {
        name: values
        for name, values in well.horizontal.items()
        if name not in ("TVT", "orig_index")
    }
    expected = config.make()(well, training=False).arrays
    actual = config.make()(replace(well, horizontal=horizontal), training=False).arrays
    assert np.count_nonzero(expected.pop("target")) > 0
    assert np.count_nonzero(actual.pop("target")) == 0
    for name, values in expected.items():
        np.testing.assert_array_equal(actual[name], values, strict=True)


def test_gamma_noise_shift_rolls_the_hidden_residuals() -> None:
    curve = (np.asarray([20.5, 21, 22]), np.asarray([80, 90, 70]))
    query = replace(
        augmentation_well(prefix=4, suffix=33, well_id="query"),
        reference_depth=curve[0].astype(np.float32),
        reference_gamma=curve[1].astype(np.float32),
    )
    config = _reversal_config()
    config.reverse_probability = 0
    config.gamma_noise_shift_probability = 1
    config.gamma_noise_shift_ratio = 0.5
    result = config.make()(query, numpy=np.random.RandomState(7), python=_python())
    offset = int(np.random.RandomState(7).uniform(-16.5, 16.5))
    assert offset != 0
    matched = np.interp(
        query.horizontal["TVT"][4:],
        *curve,
        left=np.nan,
        right=np.nan,
    ).astype(np.float32)
    assert np.isnan(matched[:1]).all()
    assert np.isnan(matched[-1:]).all()
    gamma = query.horizontal["GR"]
    np.testing.assert_array_equal(result.horizontal["GR"][:4], gamma[:4])
    np.testing.assert_array_equal(
        result.horizontal["GR"][4:],
        matched + np.roll(gamma[4:] - matched, -offset),
        strict=True,
    )


def test_reference_drift_moves_the_whole_depth_axis_by_one_draw() -> None:
    query = augmentation_well(prefix=4, suffix=5, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.reference_drift_probability = 1
    config.reference_drift_std = 3
    result = config.make()(query, numpy=np.random.RandomState(7), python=_python())
    drift = np.float32(np.random.RandomState(7).normal(0, 3))
    np.testing.assert_array_equal(
        result.reference_depth,
        query.reference_depth + drift,
        strict=True,
    )


def test_stretching_resamples_every_path_onto_a_float64_axis() -> None:
    query = augmentation_well(prefix=32, suffix=33, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.stretch_probability = 1
    config.stretch_range = (0.5, 0.5)
    result = config.make()(query, numpy=np.random.RandomState(7), python=_python())
    axis = result.horizontal["MD"]
    assert result.horizontal.keys() == query.horizontal.keys()
    np.testing.assert_allclose(axis, np.linspace(0, 64, 32), rtol=1e-6, strict=True)
    for name in ("Z", "TVT"):
        np.testing.assert_array_equal(
            result.horizontal[name],
            np.interp(axis, np.arange(65), query.horizontal[name]).astype(np.float32),
            strict=True,
        )


@pytest.mark.parametrize(("hidden", "maximum"), [(400, 0.99), (2, 1.0), (5, 2.0)])
def test_tail_cut_counts_hidden_rows_and_always_keeps_one(
    hidden: int,
    maximum: float,
) -> None:
    query = augmentation_well(prefix=4, suffix=hidden, well_id="query")
    config = _reversal_config()
    config.reverse_probability = 0
    config.tail_cut_probability = 1
    config.maximum_tail_cut = maximum
    simulation = config.make()
    for seed in range(8):
        result = simulation(query, numpy=np.random.RandomState(seed), python=_python())
        fraction = np.random.RandomState(seed).uniform(0, maximum)
        count = min(int(hidden * fraction), hidden - 1)
        assert len(result.horizontal["MD"]) == 4 + hidden - count


def test_a_flat_trend_keeps_only_the_large_depth_jumps() -> None:
    """The replaced path moves into Z, so the surface depth is conserved."""
    query = _depth_well(
        [-5, 120],
        hidden=[120, 120.125, 120.1875, 119, 119.0625],
        gamma=[7, 8, 1, 1, 1, 1, 1],
    )
    config = _shift_config()
    config.jump_threshold = 0.125
    result = _simulate_shift(config, query=query)
    path = [120, 120.125, 120.125, 118.9375, 118.9375]
    assert result["TVT"] == [-5, 120, *path]
    assert result["Z"] == [-10, -10, -10, -10, -9.9375, -9.9375, -9.875]
    np.testing.assert_array_equal(result["TVT_input"], [-5, 120, *[math.nan] * 5])
    assert result["GR"] == [7, 8, *path]


def _shift_config() -> PathSimulation.Config:
    """Replace the hidden trend by a flat one, with no gamma mismatch or faults."""
    config = _reversal_config()
    config.reverse_probability = 0
    config.shift_probability = 1
    config.shift_range = 0
    config.fault_probability = 0
    config.shift_nan_pattern = FixedNanPattern.Config(shift=False)
    config.trend.minimum_suffix_rows = 2
    config.gamma_bias.depth_std = config.gamma_bias.offset_std = 0
    config.gamma_bias.ranges = [MismatchRange.Config(lower=0, upper=0)]
    return config


def _depth_well(
    visible: Sequence[float],
    *,
    hidden: Sequence[float],
    gamma: Sequence[float],
    curve_end: float = 1000,
) -> WellRecord:
    """Return a well whose paired curve reads its own depth on ``[0, curve_end]``."""
    depth = np.asarray([*visible, *hidden], dtype=np.float32)
    known = depth.copy()
    known[len(visible) :] = np.nan
    curve = np.asarray([0, curve_end], dtype=np.float32)
    return WellRecord(
        well_id="query",
        horizontal={
            "MD": np.arange(len(depth), dtype=np.float32),
            "Z": np.full(len(depth), -10, dtype=np.float32),
            "GR": np.asarray(gamma, dtype=np.float32),
            "TVT": depth,
            "TVT_input": known,
        },
        reference_depth=curve,
        reference_gamma=curve.copy(),
    )


def _simulate_shift(
    config: PathSimulation.Config,
    *,
    query: WellRecord,
    seed: int = 7,
    python: random.Random | None = None,
) -> dict[str, list[float]]:
    """Shift ``query`` against a donor whose depth never changes."""
    simulation = config.make()
    simulation.prepare([_donor(0, 0, 0)])
    result = simulation(
        query,
        numpy=np.random.RandomState(seed),
        python=python or _python(),
    )
    return {
        name: cast("list[float]", values.tolist())
        for name, values in result.horizontal.items()
    }


@pytest.mark.parametrize(
    ("visible", "hidden", "shift"),
    [((205, 120), (120.5, 230), 20), ((-5, 80), (80.5, 190), -20)],
)
def test_the_anchor_shift_stays_inside_the_paired_curve(
    visible: tuple[float, ...],
    hidden: tuple[float, ...],
    shift: float,
) -> None:
    """Both bounds meet at one shift, 100 from each end of a 200-deep curve."""
    query = _depth_well(visible, hidden=hidden, gamma=[1, 123, 1, 1], curve_end=200)
    config = _shift_config()
    config.shift_range = 1000
    result = _simulate_shift(config, query=query)
    moved = [depth - shift for depth in (*visible, *hidden)]
    assert result["TVT"] == moved
    np.testing.assert_array_equal(result["TVT_input"], [*moved[:2], math.nan, math.nan])
    assert result["Z"] == [-10 + shift] * 4
    np.testing.assert_array_equal(
        result["GR"],
        [math.nan, 100 + (123 - visible[1]), moved[2], math.nan],
    )


def test_a_curve_too_short_for_its_margins_keeps_the_anchor() -> None:
    query = _depth_well(
        [110, 120],
        hidden=[120, 120],
        gamma=[1, 2, 3, 4],
        curve_end=150,
    )
    config = _shift_config()
    config.shift_range = 1000
    result = _simulate_shift(config, query=query)
    assert result["TVT"] == [110, 120, 120, 120]
    assert result["TVT_input"][:2] == [110, 120]


@pytest.mark.parametrize(
    ("rows", "curve_end", "expected"),
    [
        (0, 1000, [100, 110, 130, 140, 140]),
        (1, 1000, [100, 110, 130, 130, 130]),
        (2, 1000, [100, 110, 110, 110, 110]),
        (9, 1000, [100, 100, 100, 100, 100]),
        (2, 200, [90, 100, 100, 100, 100]),
    ],
)
def test_sampled_prefix_rows_join_the_replaced_trend(
    rows: int,
    curve_end: float,
    expected: list[float],
) -> None:
    query = _depth_well(
        [100, 110, 130],
        hidden=[140, 150],
        gamma=[1] * 5,
        curve_end=curve_end,
    )
    config = _shift_config()
    config.jump_threshold = 1000
    config.shift_range = 0 if curve_end == 1000 else 1000
    config.prefix_sample_rows = rows
    result = _simulate_shift(config, query=query)
    assert result["TVT"] == expected
    assert result["TVT_input"][:3] == expected[:3]


@pytest.mark.parametrize(
    ("gamma", "expected"),
    [
        ([math.nan, 1, 1, math.nan], [120, 120, math.nan, math.nan]),
        ([math.nan, 1], [120, math.nan]),
        ([math.nan], [math.nan]),
    ],
)
def test_missing_gamma_rolls_by_the_drawn_offset(
    gamma: list[float],
    expected: list[float],
) -> None:
    query = _depth_well([120], hidden=[120] * len(gamma), gamma=[1, *gamma])
    config = _shift_config()
    config.shift_nan_pattern = FixedNanPattern.Config(shift=True)
    result = _simulate_shift(config, query=query, python=_UnitOffset(11))
    np.testing.assert_array_equal(result["GR"], [1, *expected])


class _UnitOffset(random.Random):
    """Draw one for every ``randrange(rows)``."""

    @override
    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:
        return 1 if stop is None else super().randrange(start, stop, step)


def test_a_fault_draw_equal_to_its_probability_adds_none() -> None:
    query = _depth_well([120], hidden=[120] * 6, gamma=[1] * 7)
    config = _shift_config()
    config.jump_threshold = 0
    config.fault_probability = 0.5
    result = _simulate_shift(config, query=query, python=_FixedDraw())
    assert result["TVT"] == [120.0] * 7


@pytest.mark.parametrize("hidden", [2, 6])
def test_faults_step_the_path_at_distinct_later_rows(hidden: int) -> None:
    query = _depth_well([120], hidden=[120] * hidden, gamma=[1] * (hidden + 1))
    config = _shift_config()
    config.jump_threshold = 0
    config.fault_probability = 1
    config.maximum_faults = 4
    config.fault_std = 2
    counts: list[int] = []
    for seed in range(8):
        reference = np.random.RandomState(seed)
        faults = reference.randint(0, min(4, hidden - 1) + 1)
        counts.append(faults)
        steps = np.zeros(hidden, dtype=np.float32)
        if faults:
            rows = reference.choice(np.arange(1, hidden), size=faults, replace=False)
            steps[rows] = reference.laplace(0, 2, size=faults)
        result = _simulate_shift(config, query=query, seed=seed)
        np.testing.assert_allclose(result["TVT"][1:], 120 + np.cumsum(steps), rtol=1e-6)
    assert max(counts) == min(4, hidden - 1)


@pytest.mark.parametrize(
    ("observed", "average"),
    [((), math.nan), (("ANCC",), 4), (("ANCC", "BUDA"), 5)],
)
def test_formation_average_counts_only_observed_formations(
    observed: tuple[str, ...],
    average: float,
) -> None:
    zeros = np.zeros(2)
    formations = {
        name: np.full(2, 4.0 + 2 * index if name in observed else math.nan)
        for index, name in enumerate(("ANCC", "BUDA"))
    }
    raw = RawWell(
        well_id="w",
        horizontal={
            **dict.fromkeys(("MD", "X", "Y", "Z"), zeros),
            "GR": np.full(2, 80.0),
            "TVT_input": np.asarray([1, math.nan]),
            **{name: np.full(2, math.nan) for name in FORMATIONS},
            **formations,
        },
        reference_depth=np.asarray([0.0, 4.0]),
        reference_gamma=np.asarray([70.0, 90.0]),
    )
    prepared = prepare_well(
        raw,
        surface=RelativeSurface(values=np.zeros(2, dtype=np.float32), diagnostics={}),
        calibration=ReferenceCalibration.Config().make(),
    )
    np.testing.assert_array_equal(
        prepared.horizontal["S_avg"],
        np.full(2, average, dtype=np.float32),
        strict=True,
    )


@pytest.mark.parametrize(
    ("prefix_rows", "target_rows", "downsample"),
    [(-1, 2, 1), (0, -1, 1), (0, 2, -1), (0, 0, 1), (0, 2, 0)],
)
def test_expansion_needs_its_whole_window_geometry(
    prefix_rows: int,
    target_rows: int,
    downsample: int,
) -> None:
    config = ExpandPrediction.Config(
        prefix_rows=prefix_rows,
        target_rows=target_rows,
        downsample=downsample,
        target_stats=(0.0, 1.0),
    )
    with pytest.raises(ValueError, match="window geometry"):
        config.make()


@pytest.mark.parametrize("field", ["submit_indices", "suffix_z", "TVT"])
def test_expansion_refuses_a_well_whose_rows_landed_in_the_next(field: str) -> None:
    expansion = ExpandPrediction.Config(
        prefix_rows=0,
        target_rows=3,
        downsample=1,
        target_stats=(0.0, 1.0),
    ).make()
    metadata: list[dict[str, object]] = [
        {
            "well_id": name,
            "suffix_len": count,
            "tvt0": 0.0,
            "submit_indices": np.arange(count),
            "suffix_z": np.zeros(count, dtype=np.float32),
            "TVT": np.zeros(count, dtype=np.float32),
        }
        for name, count in (("a", 2), ("b", 3))
    ]
    prediction = np.zeros((2, 3), dtype=np.float32)
    assert len(expansion(prediction, metadata=metadata, include_target=True).z) == 5
    metadata[0][field], metadata[1][field] = metadata[1][field], metadata[0][field]
    with pytest.raises(ValueError, match="lengths differ"):
        expansion(prediction, metadata=metadata, include_target=True)


def test_expansion_narrows_metadata_and_needs_one_entry_per_well() -> None:
    config = ExpandPrediction.Config(
        prefix_rows=0,
        target_rows=2,
        downsample=1,
        target_stats=(0.0, 1.0),
    )
    expansion = config.make()
    prediction = np.asarray([[1, 2]], dtype=np.float32)
    metadata: dict[str, object] = {
        "well_id": "a",
        "suffix_len": 2,
        "tvt0": 10.0,
        "submit_indices": np.asarray([3, 4], dtype=np.int32),
        "suffix_z": np.zeros(2, dtype=np.float64),
        "TVT": np.zeros(2, dtype=np.float64),
    }
    rows = expansion(prediction, metadata=[metadata], include_target=True)
    assert rows.tvt.tolist() == [11, 12]
    assert rows.submit_indices.dtype == np.int64
    assert rows.z.dtype == np.float32
    assert rows.target is not None
    assert rows.target.dtype == np.float32
    assert expansion.expand(prediction[0, :], count=0).shape == (0,)
    with pytest.raises(ValueError, match="longer"):
        expansion(prediction, metadata=[metadata] * 2, include_target=True)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
