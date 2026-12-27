"""Check particle filtering, tuning and caches, with the tracker run as Python."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock, call, patch

import math

from numba.core.dispatcher import Dispatcher

import numpy as np
import pytest
import torch

from priml.baselines.wellbore_geology import particles
from priml.baselines.wellbore_geology.data import load_split
from priml.baselines.wellbore_geology.particles import (
    COUNTERS,
    FLAGS,
    PATHS,
    PROBABILITIES,
    WINDOWS,
    ParticleCache,
    ParticleDynamics,
    ParticleEmission,
    ParticlePrior,
    ParticleTracking,
    ParticleWell,
    _normal_numba,
    _track_numba,
    _uniform_numba,
    check_cold_cache,
    engine,
    particle_well,
    prepare_particles,
    read_particle_cache,
    validate_particles,
    write_particle_cache,
)
from priml.baselines.wellbore_geology.testing import (
    numerical_tensors,
    write_training_wells,
)
from priml.testing.golden import assert_tensor_golden_part, mismatches
from priml.train.budget import WallBudget


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from priml.baselines.wellbore_geology.particles import Result


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def python_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Track particles with the kernel's Python source, as Numba compiles it.

    A cold Numba cache compiles the tracker in about 6 s a process; the Python
    takes milliseconds on these wells. ``particles_parity.py`` checks, by hand,
    that the compiled tracker writes the same records.
    """
    monkeypatch.setattr(particles, "engine", lambda: _track_numba)


def test_complete_native_particle_cache_matches_full_producer_and_io(
    tmp_path: Path,
) -> None:
    write_training_wells(tmp_path / "raw", count=2)
    wells = load_split(tmp_path / "raw")
    config = ParticlePrior.Config()
    config.prefix_rows = 4
    config.target_rows = 6
    config.downsample = 2
    config.reference_columns = 7
    config.reference_window = 100.0
    config.particles = 3
    config.seeds = 5
    config.paths = 2
    cache = tmp_path / "cache"
    prepare_particles(wells, config=config, directory=cache, has_target=True)
    actual = {name: read_particle_cache(cache / f"{name}.npz") for name in wells}
    expected: dict[str, dict[str, NDArray[np.generic]]] = {}
    for name, well in wells.items():
        filename = tmp_path / f"expected-{name}.npz"
        write_particle_cache(
            filename,
            config.make()(particle_well(well), has_target=True),
        )
        expected[name] = read_particle_cache(filename)
        assert expected[name]["target_mask"].any()
    assert (
        mismatches(numerical_tensors(expected), numerical_tensors(actual), ulps=True)
        == []
    )
    prepare_particles(wells, config=config, directory=cache, has_target=True)
    reused = {name: read_particle_cache(cache / f"{name}.npz") for name in wells}
    assert (
        mismatches(numerical_tensors(actual), numerical_tensors(reused), ulps=True)
        == []
    )
    config.seeds = 6
    with pytest.raises(
        ValueError,
        match=r"^Particle cache configuration differs from this recipe\.$",
    ):
        prepare_particles(
            wells,
            config=config,
            directory=tmp_path / "cache",
            has_target=True,
        )


def test_preparing_writes_each_record_without_reading_it_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loaders read the cache; preparation only writes it."""
    write_training_wells(tmp_path / "raw", count=2)

    def unread(path: Path) -> dict[str, NDArray[np.generic]]:
        raise AssertionError(f"read back {path.name}")

    monkeypatch.setattr(particles, "read_particle_cache", unread)
    config = ParticlePrior.Config(
        prefix_rows=4,
        target_rows=6,
        downsample=2,
        reference_columns=3,
        reference_window=100.0,
        particles=2,
        seeds=1,
        paths=1,
    )
    config.emission.grid_step = 10.0
    directory = tmp_path / "family" / "train"
    prepared = prepare_particles(
        load_split(tmp_path / "raw"),
        config=config,
        directory=directory,
        has_target=True,
    )
    assert prepared is None
    assert sorted(path.name for path in directory.iterdir()) == [
        "config.json",
        "well0.npz",
        "well1.npz",
    ]
    monkeypatch.undo()
    slot = ParticleCache.Config()
    slot.directory = directory
    cached = slot.make().read("well1")
    assert (
        mismatches(
            numerical_tensors(cached),
            numerical_tensors(read_particle_cache(directory / "well1.npz")),
            ulps=True,
        )
        == []
    )


@pytest.mark.parametrize("anchor", [3, 2**24 + 3])
def test_read_particle_cache_uses_the_rounded_float32_anchor_boundary(
    tmp_path: Path,
    anchor: int,
) -> None:
    boundary = np.float32(anchor)
    step = np.float32(1 if anchor == 3 else 4)
    record: dict[str, NDArray[np.generic]] = {
        name: np.ones((2, 3), dtype=np.float32) for name in PROBABILITIES
    }
    record.update({name: np.ones(2, dtype=np.float32) for name in PATHS})
    record.update(
        {
            "window_tvt": np.ones(2, dtype=np.float32),
            "window_tvt_rel": np.ones(2, dtype=np.float32),
            "window_orig_index": np.asarray(
                [boundary, boundary + step],
                dtype=np.float32,
            ),
        },
    )
    record.update({name: np.ones(2, dtype=np.bool_) for name in FLAGS})
    record.update(
        {
            "last_seen_idx": np.asarray(anchor, dtype=np.int64),
            "prefix_start": np.asarray(0, dtype=np.int64),
            "suffix_len": np.asarray(1, dtype=np.int64),
            "tvt0": np.asarray(1, dtype=np.float64),
        },
    )
    path = tmp_path / "well.npz"
    write_particle_cache(path, record)

    cache = read_particle_cache(path)

    for name in PROBABILITIES:
        np.testing.assert_array_equal(
            cache[name],
            np.asarray([[0, 0, 0], [1, 1, 1]], dtype=np.float32),
            strict=True,
        )
    for name in PATHS:
        np.testing.assert_array_equal(
            cache[name],
            np.asarray([np.nan, 1], dtype=np.float32),
            strict=True,
        )


def test_a_read_cache_restores_each_fields_type_and_blanks_the_visible_rows(
    tmp_path: Path,
) -> None:
    """Rows 0 through ``last_seen_idx`` were visible; the posterior there is unread."""
    index = np.array([-1.0, 0.0, 2.0, 3.0, np.nan], dtype=np.float32)
    record: dict[str, NDArray[np.generic]] = {
        name: np.full((5, 3), 0.5, dtype=np.float32) for name in PROBABILITIES
    }
    record.update({name: np.full(5, 7.0, dtype=np.float32) for name in PATHS})
    record.update({name: np.arange(5, dtype=np.float32) for name in WINDOWS})
    record["window_orig_index"] = index
    record.update({name: np.ones(5, dtype=np.bool_) for name in FLAGS})
    record.update({name: np.asarray(2) for name in COUNTERS})
    record["tvt0"] = np.asarray(123.25)
    path = tmp_path / "well.npz"
    write_particle_cache(path, record)

    cache = read_particle_cache(path)

    dtypes = {name: values.dtype for name, values in cache.items()}
    assert dtypes == {
        **dict.fromkeys((*PROBABILITIES, *PATHS, *WINDOWS), np.dtype(np.float32)),
        **dict.fromkeys(FLAGS, np.dtype(np.bool_)),
        **dict.fromkeys(COUNTERS, np.dtype(np.int64)),
        "tvt0": np.dtype(np.float64),
    }
    assert float(cache["tvt0"]) == 123.25
    visible = np.array([False, True, True, False, False])
    for name in PROBABILITIES:
        np.testing.assert_array_equal(
            cache[name],
            np.where(visible[:, None], 0.0, np.full((5, 3), 0.5)).astype(np.float32),
        )
    for name in PATHS:
        np.testing.assert_array_equal(cache[name], np.where(visible, np.nan, 7.0))


def test_a_cache_rounds_posteriors_to_float16_and_depths_to_float32(
    tmp_path: Path,
) -> None:
    path = tmp_path / "well.npz"
    write_particle_cache(
        path,
        {
            **dict.fromkeys(PROBABILITIES, np.full((2, 3), 1 / 3)),
            **dict.fromkeys((*PATHS, *WINDOWS, *FLAGS), np.full(2, 0.1)),
            **dict.fromkeys(COUNTERS, np.asarray(-1)),
            "tvt0": np.asarray(0.1),
        },
    )
    cache = read_particle_cache(path)
    np.testing.assert_array_equal(cache["pf_prob"], np.full((2, 3), np.float16(1 / 3)))
    np.testing.assert_array_equal(cache["pf_tvt_pred"], np.full(2, np.float32(0.1)))
    assert cache["tvt0"] == np.float32(0.1)


def test_nonempty_unidentified_cache_fails_before_generating(tmp_path: Path) -> None:
    directory = tmp_path / "cache"
    directory.mkdir()
    (directory / "unidentified.npz").write_bytes(b"unknown")
    with pytest.raises(
        FileExistsError,
        match=r"^Particle cache requires its native configuration manifest\.$",
    ):
        prepare_particles(
            {},
            config=ParticlePrior.Config(),
            directory=directory,
            has_target=False,
        )


def test_validation_requires_a_complete_cache_matching_the_recipe(
    tmp_path: Path,
) -> None:
    write_training_wells(tmp_path / "raw", count=2)
    wells = load_split(tmp_path / "raw")
    config = ParticlePrior.Config()
    config.prefix_rows = 4
    config.target_rows = 6
    config.downsample = 2
    config.reference_columns = 7
    config.reference_window = 100.0
    config.particles = 3
    config.seeds = 5
    config.paths = 2
    directory = tmp_path / "cache"
    with pytest.raises(FileNotFoundError, match="not prepared"):
        validate_particles(wells, config=config, directory=directory)
    prepare_particles(wells, config=config, directory=directory, has_target=True)
    validate_particles(wells, config=config, directory=directory)
    other = config.copy_tree()
    other.particles = 4
    with pytest.raises(ValueError, match="differs from this recipe"):
        validate_particles(wells, config=other, directory=directory)
    (directory / "well1.npz").unlink()
    with pytest.raises(FileNotFoundError, match="lacks 1 wells, such as well1"):
        validate_particles(wells, config=config, directory=directory)


def test_generation_stops_before_a_well_once_the_allowance_is_spent(
    tmp_path: Path,
) -> None:
    write_training_wells(tmp_path / "raw", count=2)
    config = ParticlePrior.Config(
        prefix_rows=4,
        target_rows=6,
        downsample=2,
        reference_columns=7,
        reference_window=100.0,
    )
    budget = WallBudget.Config(seconds=10, clock=iter([0.0, 11.0]).__next__).make()
    with pytest.raises(TimeoutError, match="No training time remains"):
        prepare_particles(
            load_split(tmp_path / "raw"),
            config=config,
            directory=tmp_path / "cache",
            has_target=True,
            budget=budget,
        )
    assert sorted(path.name for path in (tmp_path / "cache").iterdir()) == [
        "config.json",
    ]


def test_cold_cache_is_part_of_candidate_preprocessing(tmp_path: Path) -> None:
    check_cold_cache(tmp_path / "absent", required=True)
    check_cold_cache(tmp_path, required=True)
    (tmp_path / "cache_entry").write_text("previous candidate")
    with pytest.raises(
        FileExistsError,
        match=r"^Cold preprocessing requires an empty PF cache\.$",
    ):
        check_cold_cache(tmp_path, required=True)
    check_cold_cache(tmp_path, required=False)


def test_particle_cache_requires_its_directory() -> None:
    with pytest.raises(ValueError, match="requires its directory"):
        ParticleCache.Config().make()


def _seeded_stream(seed: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Seed the kernel's packed MT19937 words exactly as its tracker does."""
    state = np.empty(624, dtype=np.int64)
    state[0] = seed
    for word in range(1, 624):
        previous = int(cast("np.int64", state[word - 1]))
        state[word] = (1_812_433_253 * (previous ^ (previous >> 30)) + word) & (
            2**32 - 1
        )
    return state, np.asarray([624, 0], dtype=np.int64)


def test_uniform_stream_takes_two_words_per_draw_across_state_regeneration() -> None:
    state, cursor = _seeded_stream(5)
    draws = [_uniform_numba(state, cursor) for _ in range(700)]
    assert [draws[index] for index in (0, 1, 2, 311, 312, 623, 624, 699)] == [
        0.22199317108973948,
        0.8707323061773764,
        0.20671915533942642,
        0.9985157672628341,
        0.03834193016002463,
        0.6146949375583336,
        0.21281212452735265,
        0.7464423502866897,
    ]
    assert cursor.tolist() == [2 * 700 - 2 * 624, 0]
    assert all(draw * 2**53 == int(draw * 2**53) for draw in draws)


@pytest.mark.parametrize(
    ("count", "words", "cached"),
    [(1, 8, -0.28607299681629417), (6, 16, None), (7, 24, 0.3154026684256969)],
)
def test_normal_stream_caches_the_second_polar_draw(
    count: int,
    words: int,
    cached: float | None,
) -> None:
    state, cursor = _seeded_stream(11)
    spare = np.zeros(1)
    actual = [_normal_numba(state, cursor, spare) for _ in range(count)]
    assert (
        actual
        == [
            1.7494547413051793,
            -0.28607299681629417,
            -0.4845651322211443,
            -2.653318559261479,
            -0.00828462937293584,
            -0.31963136376429824,
            -0.53662936223473,
        ][:count]
    )
    assert cursor.tolist() == [words, int(cached is not None)]
    if cached is not None:
        assert spare[0] == cached


def test_engine_compiles_the_tracker_once() -> None:
    # The kernel is cached per process; clear it so this test builds it.
    engine.cache_clear()
    kernel = engine()
    assert kernel is engine()
    assert isinstance(kernel, Dispatcher)
    assert kernel.py_func is _track_numba


def test_engine_registers_random_helpers_before_compiling_the_tracker() -> None:
    register = Mock()
    registration = Mock(register_jitable=register)
    compiler = Mock(return_value=_track_numba)
    with (
        patch.object(particles, "lazy_import", return_value=registration) as imports,
        patch("numba.njit", return_value=compiler) as njit,
    ):
        kernel = engine.__wrapped__()
    assert kernel is _track_numba
    imports.assert_called_once_with("numba.extending")
    assert register.call_args_list == [call(_uniform_numba), call(_normal_numba)]
    njit.assert_called_once_with(cache=True)
    compiler.assert_called_once_with(_track_numba)


def test_one_merged_step_scores_both_curves_and_the_anchor_prior() -> None:
    still = ParticleDynamics.Config(
        momentum=1,
        rate_noise=0,
        position_noise=0,
        resample_threshold=0,
        rough_position=0,
        rough_rate=0,
        initial_position=0,
        initial_rate=0,
        mean_reversion=0,
        jump_probability=0,
        jump_position=0,
        jump_rate=0,
    ).make()
    emission = ParticleEmission.Config(
        power_exponent=0,
        run_gain=0.06,
        run_floor=0.75,
        primary_weight=0.75,
        raw_weight=0.25,
        anchor_scale=4,
        anchor_strength=8,
        grid_step=8,
    ).make()
    tracking = ParticleTracking.Config(noise_correlation=1, resample_floor=0).make()
    histogram, density, smoothed, path, evidence = _track_numba(
        np.asarray([[85, 1, 1, 0], [75, 1, 2, 0]], dtype=np.float64),
        np.asarray([[70, 80, 90], [60, 60, 100]], dtype=np.float64),
        np.asarray([10, 12, 0, 0, 5, 0, -100, 100, 3, 2.5], dtype=np.float64),
        np.concatenate((still.values, emission.values, tracking.values)),
        np.asarray([2, 1, 5, 4, 6, 7, 2, 512], dtype=np.int64),
    )
    power = 0.5 * (1 + 0.06 * math.log(3)) * 0.75
    likelihood = (
        (0.75 + 0.25 * math.exp(-0.25))
        * (0.75 * math.exp(-2 * power) + 0.25 * math.exp(-0.5 * power))
        * math.exp(-1)
        * math.exp(-1)
    )
    assert evidence == math.log(sum([0.25 * likelihood] * 4))
    np.testing.assert_array_equal(histogram, [[0, 0, 0, 0, 1]])
    np.testing.assert_array_equal(density, [[0, 0, 0, 0, 4]])
    np.testing.assert_array_equal(smoothed, histogram)
    np.testing.assert_array_equal(path, [[12, 12]])


def test_integer_transition_parameters_retain_binary64_kernel_operands() -> None:
    dynamics = ParticleDynamics.Config(
        momentum=1,
        rate_noise=0,
        position_noise=0,
        resample_threshold=1,
        rough_position=0,
        rough_rate=0,
        initial_position=2,
        initial_rate=0,
        mean_reversion=0,
        jump_probability=0,
        jump_position=7,
        jump_rate=0,
    ).make()
    np.testing.assert_array_equal(
        dynamics.values,
        np.asarray([1, 0, 0, 1, 0, 0, 2, 0, 0, 0, 7, 0], dtype=np.float64),
        strict=True,
    )


def test_a_well_without_hidden_rows_places_each_visible_bin_on_the_axis() -> None:
    config = ParticlePrior.Config(
        prefix_rows=4,
        target_rows=4,
        downsample=2,
        reference_columns=7,
        reference_window=3.5,
        particles=3,
        seeds=5,
        paths=2,
    )
    known = np.asarray([10, 10.25, 10.5, 10.5])
    well = ParticleWell(
        md=np.arange(4.0),
        z=np.zeros(4),
        gamma=np.full(4, 80.0),
        known_depth=known,
        depth=known.copy(),
        reference_depth=np.arange(5.0),
        reference_gamma=np.full(5, 80.0),
    )
    record = config.make()(well, has_target=True)
    mass = np.zeros((5, 7), dtype=np.float32)
    mass[0, 2:4] = [0.375, 0.625]
    mass[1, 3] = 1
    for name in ("pf_prob", "pf_particle_density_prob", "pf_prob_ffbsi"):
        np.testing.assert_array_equal(record[name], mass, strict=True)
    for name in ("pf_tvt_pred", "pf_tvt_pred_ffbsi"):
        np.testing.assert_array_equal(
            record[name],
            np.asarray([10.125, 10.5, 0, 0, 0], dtype=np.float32),
            strict=True,
        )
    for name in ("pf_tvt_rel_pred", "pf_tvt_rel_pred_ffbsi", "window_tvt_rel"):
        np.testing.assert_array_equal(
            record[name],
            np.asarray([-0.375, 0, 0, 0, 0], dtype=np.float32),
            strict=True,
        )
    np.testing.assert_array_equal(
        record["window_orig_index"],
        np.asarray([0.5, 2.5, -1, -1, -1], dtype=np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(record["window_has_tvt"], [1, 1, 0, 0, 0])
    assert not record["target_mask"].any()
    assert [int(record[name]) for name in COUNTERS] == [3, 0, 0]
    assert record["tvt0"] == 10.5


@pytest.mark.parametrize("has_target", [False, True])
def test_window_bins_average_visible_and_retained_target_depths(
    has_target: bool,
) -> None:
    well = suffix_particle_well(64)
    assert well.depth is not None
    record = _small_prior().make()(well, has_target=has_target)
    depth = well.depth.astype(np.float32).astype(np.float64)
    target = [has_target] * 2
    means = [depth[start : start + 32].mean() for start in (0, 32, 64)]
    expected = np.asarray(
        [means[0], *(means[1:] if has_target else [np.nan] * 2), *[np.nan] * 5],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        record["window_tvt"],
        np.nan_to_num(expected),
        strict=True,
    )
    np.testing.assert_array_equal(
        record["window_tvt_rel"],
        np.nan_to_num(expected - np.float32(cast("np.float64", depth[31]))),
        strict=True,
    )
    np.testing.assert_array_equal(
        record["window_has_tvt"],
        [True, *target, *[False] * 5],
    )
    np.testing.assert_array_equal(record["target_mask"], [False, *target, *[False] * 5])
    np.testing.assert_array_equal(
        record["window_orig_index"],
        np.asarray([15.5, 47.5, 79.5, *[-1] * 5], dtype=np.float32),
        strict=True,
    )
    assert [int(record[name]) for name in COUNTERS] == [31, 0, 64]


@pytest.mark.parametrize(("suffix_rows", "steps"), [(64, 1), (192, 3)])
def test_tracked_posteriors_are_normalized_and_paths_are_anchor_relative(
    suffix_rows: int,
    steps: int,
) -> None:
    record = _small_prior().make()(suffix_particle_well(suffix_rows), has_target=False)
    tracked = np.arange(1, 1 + suffix_rows // 32)
    untracked = np.arange(1 + suffix_rows // 32, 8)
    for name in PROBABILITIES:
        values = record[name].astype(np.float32)
        assert values.shape == (8, 7)
        assert values.min() >= 0
        np.testing.assert_allclose(values[tracked].sum(axis=1), 1, rtol=0, atol=1e-6)
        assert not values[untracked].any()
    anchor = np.float32(record["tvt0"])
    for path, relative in (
        ("pf_tvt_pred", "pf_tvt_rel_pred"),
        ("pf_tvt_pred_ffbsi", "pf_tvt_rel_pred_ffbsi"),
    ):
        values = record[path].astype(np.float32)
        assert np.isfinite(values[tracked]).all()
        np.testing.assert_array_equal(
            record[relative][tracked],
            values[tracked] - anchor,
            strict=True,
        )
        assert not values[untracked].any()
    assert np.array_equal(record["pf_prob_ffbsi"], record["pf_prob"]) == (steps == 1)
    assert np.array_equal(record["pf_tvt_pred_ffbsi"], record["pf_tvt_pred"]) == (
        steps == 1
    )


@pytest.mark.parametrize("name", ["noisy", "quiet", "filtered", "capped"])
def test_particle_record_golden(name: str, regenerate_b4b: bool) -> None:
    config = _short_prior()
    config.tracking.rate_min_moving = 2
    rows = 11
    if name == "quiet":
        config.profiles.reverse()
        config.tracking.smoothing_max_steps = 4
        config.tracking.rate_rows = 3
        config.tracking.position_floor = 1.0
        config.tracking.velocity_floor = 0.1
    elif name == "filtered":
        config.profiles[0].jump_position = 3.0
        config.tracking.smoothing_max_steps = 3
        config.tracking.rate_min_moving = 3
        config.tracking.sigma_bounds = (0.1, 60.0)
    elif name == "capped":
        rows = 5
        config.tracking.smoothing_max_steps = 2
        config.tracking.sigma_bounds = (0.05, 0.05)
        config.emission.power_exponent = -3.0
        config.emission.anchor_scale = config.emission.anchor_strength = 0.01
    record = config.make()(_short_well(rows), has_target=True)
    assert_tensor_golden_part(
        _CWD / "testdata" / "particle_record.pt",
        f"{name}/",
        {
            f"{name}/{field}": torch.from_numpy(np.array(value))
            for field, value in record.items()
        },
        regenerate=regenerate_b4b,
    )


def _short_prior() -> ParticlePrior.Config:
    """Return a prior whose clouds jump, resample and leave the window."""
    noisy = ParticleDynamics.Config(
        weight=0.7,
        momentum=0.9,
        rate_noise=0.2,
        position_noise=0.5,
        resample_threshold=0.8,
        rough_position=0.2,
        rough_rate=0.02,
        initial_position=1.0,
        initial_rate=0.1,
        mean_reversion=0.1,
        jump_probability=0.4,
        jump_position=0.8,
        jump_rate=0.2,
    )
    config = ParticlePrior.Config(
        prefix_rows=4,
        target_rows=11,
        downsample=1,
        reference_columns=6,
        reference_window=2.5,
        particles=7,
        seeds=5,
        paths=9,
        profiles=[noisy, ParticleDynamics.Config(weight=0.3)],
    )
    config.emission = ParticleEmission.Config(
        run_gain=0.2,
        run_floor=0.5,
        primary_weight=0.7,
        raw_weight=0.3,
        anchor_scale=2.0,
        anchor_strength=0.3,
        grid_step=1.0,
    )
    config.tracking.merge_rows = 3
    config.tracking.noise_correlation = 0.4
    config.tracking.sigma_bounds = (3.0, 3.0)
    config.tracking.reference_pad = 1.0
    return config


def _short_well(rows: int) -> ParticleWell:
    """Return four visible rows, two at one MD, and ``rows`` uneven hidden ones."""
    row = np.arange(4 + rows, dtype=np.float64)
    steps = [3, 0.5, 0, 0.75, 0.25, 0.125, 0.25, 1.25, 0.5, 0.75, 3]
    gamma = 72 + (row * 5 % 7) / 2
    gamma[3::5] = np.nan
    return ParticleWell(
        md=np.cumsum([*steps, 0.25, 0.125, 0.25, 0.25][: len(row)]),
        z=-10 + row / 8 + (row % 4) / 16,
        gamma=gamma,
        known_depth=np.asarray([18.75, 19.25, 19.5, 20, *[np.nan] * rows]),
        depth=20 + row / 16,
        reference_depth=np.arange(22, 17, -1, dtype=np.float64),
        reference_gamma=np.asarray([77, 75, 71, np.nan, 70], dtype=np.float64),
    )


@pytest.mark.parametrize("scarce", ["hidden", "gamma", "prefix", "reference"])
def test_the_scarcest_usable_well_is_tracked(scarce: str) -> None:
    well = suffix_particle_well(1 if scarce == "hidden" else 64)
    if scarce == "gamma":
        well = replace(well, gamma=np.full_like(well.gamma, np.nan))
    elif scarce == "prefix":
        visible = well.known_depth.copy()
        visible[:30] = np.nan
        well = replace(well, known_depth=visible)
    elif scarce == "reference":
        well = replace(
            well,
            reference_depth=well.reference_depth[2:5],
            reference_gamma=well.reference_gamma[2:5],
        )
    record = _small_prior().make()(well, has_target=False)
    for name in PROBABILITIES:
        assert record[name].astype(np.float32).sum(axis=1)[1] == pytest.approx(1)


def test_windows_retain_the_rows_nearest_the_prediction_boundary() -> None:
    config = _small_prior()
    config.prefix_rows, config.target_rows, config.downsample = 16, 17, 8
    record = config.make()(suffix_particle_well(64), has_target=True)
    np.testing.assert_array_equal(
        record["window_orig_index"],
        np.asarray([19.5, 27.5, 35.5, 43.5, 48], dtype=np.float32),
        strict=True,
    )
    np.testing.assert_array_equal(record["window_has_tvt"], [True] * 5)
    np.testing.assert_array_equal(record["target_mask"], [False] * 2 + [True] * 3)
    assert [int(record[name]) for name in COUNTERS] == [31, 16, 64]


def test_a_visible_prefix_shorter_than_its_window_ends_at_the_boundary() -> None:
    config = _small_prior()
    config.prefix_rows, config.target_rows, config.downsample = 40, 8, 8
    record = config.make()(suffix_particle_well(64), has_target=False)
    np.testing.assert_array_equal(
        record["window_orig_index"],
        np.asarray([-1, 3.5, 11.5, 19.5, 27.5, 35.5, -1], dtype=np.float32),
        strict=True,
    )


def test_leftover_seeds_go_to_the_profiles_with_the_largest_remainders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_prior()
    config.seeds = 7
    config.profiles = [
        ParticleDynamics.Config(weight=weight, initial_position=position)
        for position, weight in enumerate([0.4, 0.3, 0.2, 0.1])
    ]
    kernel = _ScriptedKernel(
        {(position, call): (0, [1], 0) for position in range(4) for call in range(7)},
    )
    monkeypatch.setattr(particles, "engine", lambda: kernel)
    config.make()(suffix_particle_well(64), has_target=False)
    assert kernel.calls == {0: 2, 1: 2, 2: 2, 3: 1}


def test_seed_runs_of_a_profile_weigh_by_their_tempered_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_prior()
    config.reference_columns = config.seeds = 2
    config.tracking.merge_rows = 32
    config.tracking.evidence_temperature = 6.0
    config.profiles = [ParticleDynamics.Config(initial_position=1)]
    kernel = _ScriptedKernel(
        {
            (1.0, 0): (0, [1, math.nan], -5000),
            (1.0, 1): (1, [5, math.nan], -5000 - 6 * math.log(3)),
        },
    )
    monkeypatch.setattr(particles, "engine", lambda: kernel)
    record = config.make()(suffix_particle_well(64), has_target=False)
    for name, mass in (
        ("pf_prob", [0.75, 0.25]),
        ("pf_particle_density_prob", [0.5, 0.5]),
    ):
        posterior = record[name].astype(np.float32)[1:3]
        np.testing.assert_allclose(posterior, [mass] * 2, rtol=1e-6)
    assert record["pf_tvt_pred"][2] == pytest.approx(0.75 * 1 + 0.25 * 5)


def test_a_visible_bin_near_the_window_edge_keeps_its_mass_inside_the_axis() -> None:
    config = ParticlePrior.Config(
        prefix_rows=7,
        target_rows=2,
        downsample=1,
        reference_columns=7,
        reference_window=7.0,
    )
    known = 100 + np.asarray([-9, -7.5, -6, 5, 6.5, 8.5, 0])
    well = ParticleWell(
        md=np.arange(7.0),
        z=np.zeros(7),
        gamma=np.full(7, 80.0),
        known_depth=known,
        depth=None,
        reference_depth=np.arange(5.0),
        reference_gamma=np.full(5, 80.0),
    )
    record = config.make()(well, has_target=False)
    mass = np.zeros((10, 7), dtype=np.float32)
    mass[1, 0] = mass[2, 0] = mass[4, 6] = mass[6, 3] = 1
    mass[3, 5:] = 0.5
    for name in PROBABILITIES:
        np.testing.assert_array_equal(record[name], mass, strict=True)
    np.testing.assert_array_equal(
        record["pf_tvt_pred"],
        np.asarray([0, *known[1:5], 0, known[6], 0, 0, 0], dtype=np.float32),
        strict=True,
    )


@pytest.mark.parametrize(
    "name",
    [
        "prefix_rows",
        "target_rows",
        "downsample",
        "reference_columns",
        "reference_window",
    ],
)
def test_each_part_of_the_window_geometry_is_required(name: str) -> None:
    config = _small_prior().update(SimpleNamespace(**{name: -1}))
    with pytest.raises(ValueError, match="window geometry"):
        config.make()


def test_an_empty_prefix_window_and_an_unmerged_filter_are_allowed() -> None:
    config = _small_prior()
    config.prefix_rows = 0
    config.tracking.merge_rows = 1
    config.make()


def test_merged_steps_expand_row_by_row_into_their_bins() -> None:
    config = ParticlePrior.Config(
        prefix_rows=1,
        target_rows=8,
        downsample=4,
        reference_columns=2,
        reference_window=1.0,
    )
    config.tracking.merge_rows = 3
    prior = config.make()
    path = prior._expand_path(
        np.asarray([13, np.nan, 19], dtype=np.float32),
        anchor=10.0,
        rows=8,
        bins=4,
    )
    np.testing.assert_array_equal(
        path,
        np.asarray([12, 13.75, 19, np.nan], dtype=np.float32),
        strict=True,
    )
    probability = prior._expand_probability(
        np.asarray([[0.5, 0.5], [0, 1], [1, 0]], dtype=np.float32),
        rows=8,
        bins=4,
    )
    np.testing.assert_array_equal(
        probability,
        np.asarray([[0.5, 0.5], [0.25, 0.75], [1, 0], [0, 0]], dtype=np.float32),
        strict=True,
    )


def test_seed_runs_mix_by_profile_prior_and_skip_missing_path_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_prior()
    config.reference_columns = 3
    config.seeds = 3
    config.tracking.merge_rows = 32
    config.profiles = [
        ParticleDynamics.Config(weight=0.75, initial_position=1),
        ParticleDynamics.Config(weight=0.25, initial_position=2),
    ]
    kernel = _ScriptedKernel(
        {
            (1.0, 0): (0, [1, math.nan], 0),
            (1.0, 1): (2, [3, 2], 0),
            (2.0, 0): (1, [5, 7], 0),
        },
    )
    monkeypatch.setattr(
        "priml.baselines.wellbore_geology.particles.engine",
        lambda: kernel,
    )
    well = suffix_particle_well(64)
    probabilities, paths = config.make()._suffix(
        well,
        last=31,
        anchor=float(cast("np.float64", well.known_depth[31])),
        rows=64,
    )
    mixed = np.asarray([[0.375, 0.25, 0.375]] * 2, dtype=np.float32)
    uniform = np.full((2, 3), 1 / 3, dtype=np.float32)
    for actual, expected in zip(probabilities, (mixed, uniform, mixed), strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
    for path in paths:
        np.testing.assert_array_equal(
            path,
            np.asarray([2.75, 4], dtype=np.float32),
            strict=True,
        )


class _ScriptedKernel:
    """Return one scripted column, path and evidence per call of each profile."""

    def __init__(
        self,
        runs: dict[tuple[float, int], tuple[int, list[float], float]],
    ) -> None:
        self.runs = runs
        self.calls: dict[float, int] = {}

    def __call__(
        self,
        observations: NDArray[np.float64],
        references: NDArray[np.float64],
        initial: NDArray[np.float64],
        parameters: NDArray[np.float64],
        sizes: NDArray[np.int64],
    ) -> Result:
        del observations, references, initial
        # Each profile is told apart by its initial position.
        profile = float(cast("np.float64", parameters[6]))
        call = self.calls.get(profile, 0)
        self.calls[profile] = call + 1
        column, path, evidence = self.runs[profile, call]
        mass = np.zeros(
            (int(cast("np.int64", sizes[1])), int(cast("np.int64", sizes[2]))),
        )
        mass[:, column] = 1
        track = np.repeat(np.asarray(path, dtype=np.float64)[:, None], 2, axis=1)
        return mass, mass.copy(), mass.copy(), track, evidence


def _small_prior() -> ParticlePrior.Config:
    return ParticlePrior.Config(
        prefix_rows=32,
        target_rows=192,
        reference_columns=7,
        downsample=32,
        reference_window=100.0,
        particles=3,
        seeds=5,
        paths=2,
    )


def _public_geometry() -> ParticlePrior.Config:
    config = ParticlePrior.Config()
    config.prefix_rows = 1024
    config.target_rows = 10_000
    config.downsample = 32
    config.reference_columns = 400
    config.reference_window = 100.0
    return config


def suffix_particle_well(suffix_rows: int) -> ParticleWell:
    """Build the deterministic raw observations of the particle tests."""
    row = np.arange(32 + suffix_rows, dtype=np.float64)
    target = 20 + row / 128 + row**2 / 65_536
    visible = target.copy()
    visible[32:] = np.nan
    gamma = 75 + (row % 17) / 4 + row / 32
    gamma[2::19] = np.nan
    reference_axis = np.arange(9, dtype=np.float64)
    return ParticleWell(
        md=row,
        z=-10 + row / 64,
        gamma=gamma,
        known_depth=visible,
        depth=target,
        reference_depth=-140 + reference_axis * 40,
        reference_gamma=70 + reference_axis**2 / 2,
    )


@pytest.mark.parametrize("disabled", ["rough", "jump"])
def test_resampling_jitter_and_rare_joint_jumps_reach_the_record(disabled: str) -> None:
    config = _small_prior()
    config.particles = 4
    well = _sharp_particle_well()
    changed = config.copy_tree()
    for profile in changed.profiles:
        if disabled == "rough":
            profile.rough_position = profile.rough_rate = 0
        else:
            profile.jump_position = profile.jump_rate = 0
    wanted = config.make()(well, has_target=True)
    actual = changed.make()(well, has_target=True)
    assert any(not np.array_equal(wanted[key], actual[key]) for key in wanted)


def test_the_backward_transition_width_reaches_only_the_backward_paths() -> None:
    config = _small_prior()
    # The fewest particles whose backward paths the width still moves (4 do not).
    config.particles = 6
    well = _sharp_particle_well()
    changed = config.copy_tree()
    changed.tracking.backward_scale = 3.0
    wanted = config.make()(well, has_target=True)
    actual = changed.make()(well, has_target=True)
    assert {key for key in wanted if not np.array_equal(wanted[key], actual[key])} == {
        "pf_prob_ffbsi",
        "pf_tvt_pred_ffbsi",
        "pf_tvt_rel_pred_ffbsi",
    }


def _sharp_particle_well() -> ParticleWell:
    """Rows 64 MD apart make jumps likely; the sharp curve forces resampling."""
    well = suffix_particle_well(192)
    assert well.depth is not None
    gamma = 70 + 2 * well.depth + (np.arange(224) % 3) / 64
    gamma[2::19] = np.nan
    return replace(
        well,
        md=64 * well.md,
        gamma=gamma,
        reference_gamma=70 + 2 * well.reference_depth,
    )


def test_complete_public_dynamics_and_small_seed_allocation() -> None:
    prior = _public_geometry().make()
    np.testing.assert_array_equal(
        np.stack([profile.values for profile in prior.profiles]),
        [
            [
                0.9995,
                0.0009,
                0.0025,
                0.3,
                0.08,
                0.006,
                2,
                0.02,
                0.001,
                0.000075,
                7,
                0.0003,
            ],
            [
                0.9995,
                0.0009,
                0.0025,
                0.35,
                0.1,
                0.006,
                2.5,
                0.025,
                0.001,
                0.000075,
                7,
                0.0003,
            ],
            [
                0.9995,
                0.0008,
                0.003,
                0.3,
                0.06,
                0.0045,
                2,
                0.02,
                0.0015,
                0.000075,
                9,
                0.0003,
            ],
            [
                0.9995,
                0.0009,
                0.0025,
                0.35,
                0.08,
                0.006,
                2,
                0.02,
                0.001,
                0.000075,
                10,
                0.0006,
            ],
            [
                0.9995,
                0.0009,
                0.0035,
                0.3,
                0.06,
                0.006,
                1,
                0.015,
                0.001,
                0.000075,
                7,
                0.0003,
            ],
        ],
    )
    assert [profile.weight for profile in prior.profiles] == [
        0.6514002115702939,
        0.19545809861466074,
        0.053120440286232196,
        0.07370294173329474,
        0.02631830779551842,
    ]
    for budget in (1, 3, 5, 128, 256):
        config = _public_geometry()
        config.seeds = budget
        allocation = config.make()._allocation()
        assert len(allocation) == budget
        assert int(allocation.min()) >= 0
        assert int(allocation.max()) < 5
        if budget >= 5:
            assert set(allocation.flat) == set(range(5))


@pytest.mark.parametrize("name", ["particles", "seeds", "paths"])
def test_each_particle_budget_must_be_positive(name: str) -> None:
    config = _public_geometry().update(SimpleNamespace(**{name: 0}))
    with pytest.raises(ValueError, match="budgets must be positive"):
        config.make()


def test_a_missing_anchor_fails_before_tracking() -> None:
    well = suffix_particle_well(0)
    with pytest.raises(ValueError, match="visible depth anchor"):
        _public_geometry().make()(
            replace(well, known_depth=np.full_like(well.known_depth, np.nan)),
            has_target=False,
        )


@pytest.mark.parametrize("missing", ["prefix", "reference"])
def test_insufficient_tracking_support_retains_the_anchor_path(missing: str) -> None:
    config = _small_prior()
    well = suffix_particle_well(64)
    if missing == "prefix":
        visible = well.known_depth.copy()
        visible[1:] = np.nan
        well = replace(well, known_depth=visible)
    else:
        well = replace(
            well,
            reference_depth=well.reference_depth[:2],
            reference_gamma=well.reference_gamma[:2],
        )
    record = config.make()(well, has_target=False)
    for name in ("pf_prob", "pf_particle_density_prob", "pf_prob_ffbsi"):
        assert np.count_nonzero(record[name][1:]) == 0
    anchor = np.float32(
        well.known_depth.flat[np.flatnonzero(np.isfinite(well.known_depth)).flat[-1]],
    )
    for name in ("pf_tvt_pred", "pf_tvt_pred_ffbsi"):
        active = record["window_orig_index"][1:].astype(np.float32) >= 0
        np.testing.assert_array_equal(
            record[name][1:][active],
            np.full(np.count_nonzero(active), anchor),
        )


def test_tracking_constants_are_printed_tunables() -> None:
    config = _public_geometry()
    plain = {
        "emission": config.emission.make().values.tolist(),
        "tracking": config.tracking.make().values.tolist(),
    }
    assert plain["emission"] == [1.05, 0.06, 0.6, 0.925, 0.075, 80.0, 0.002, 0.05]
    assert plain["tracking"][2:] == [0.45, 0.3, 1.35, 0.15, 0.0025]
    assert plain["tracking"][:2] == [0.2, (1 - 0.2 * 0.2) ** 0.5]
    config.tracking.merge_rows = 0
    with pytest.raises(ValueError, match="positive row merge"):
        config.make()


@pytest.mark.parametrize(
    "name",
    [
        "merge_rows",
        "blend",
        "sigma_bounds",
        "evidence_temperature",
        "power_exponent",
        "primary_weight",
    ],
)
def test_each_tracking_and_emission_constant_reaches_the_record(name: str) -> None:
    base = _small_prior()
    # Seven seeds give two profiles a second run for the evidence to weigh.
    base.seeds = 7
    changed = base.copy_tree()
    if name == "merge_rows":
        changed.tracking.merge_rows = 32
    elif name == "blend":
        changed.tracking.calibration.blend = 0.5
    elif name == "sigma_bounds":
        changed.tracking.sigma_bounds = (1.0, 2.0)
    elif name == "evidence_temperature":
        changed.tracking.evidence_temperature = 5.0
    elif name == "power_exponent":
        changed.emission.power_exponent = 1.0
    else:
        changed.emission.primary_weight = 0.9
    well = suffix_particle_well(192)
    wanted = base.make()(well, has_target=True)
    actual = changed.make()(well, has_target=True)
    assert any(not np.array_equal(wanted[key], actual[key]) for key in wanted)


@pytest.mark.parametrize("order", ["shipped", "reversed"])
def test_fewer_seed_runs_than_profiles_skip_the_unallocated_profiles(
    order: str,
) -> None:
    config = _small_prior()
    config.seeds = 2
    if order == "reversed":
        config.profiles.reverse()
    record = config.make()(suffix_particle_well(64), has_target=False)
    for name in PROBABILITIES:
        assert record[name].shape == (8, 7)
        mass = record[name].astype(np.float32).sum(axis=1)
        np.testing.assert_allclose(mass, [1, 1, 1, *[0] * 5], atol=1e-6)


def test_particle_tracking_requires_its_window_geometry() -> None:
    with pytest.raises(ValueError, match="window geometry"):
        ParticlePrior.Config().make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
