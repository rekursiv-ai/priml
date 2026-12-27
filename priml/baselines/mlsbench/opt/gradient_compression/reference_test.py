"""Replay the ``optimization-gradient-compression`` port against the script's captured values.

``testdata/reference.pt`` holds what the pristine script and each baseline's
edit produced, written by ``scripts/capture_reference.py``. Equality is exact.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import functools

import pytest
import torch

from priml.baselines.mlsbench.dl.vision.reference import (
    SCRIPTED_CORRECT,
    SCRIPTED_TOTAL,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference import CEILING
from priml.baselines.mlsbench.dl.vision.testing import Keyed, Returning, ScriptedSides
from priml.baselines.mlsbench.opt.gradient_compression import reference
from priml.baselines.mlsbench.opt.gradient_compression.compressors import ErrorFeedback
from priml.baselines.mlsbench.opt.gradient_compression.scripts import capture_reference
from priml.testing.golden import mismatches, read_tensors


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD / "testdata"


def stored(prefix: str) -> dict[str, torch.Tensor]:
    """Return the captured values whose key starts with ``prefix``."""
    record = read_tensors(_DATA / "reference.pt")
    return {k: v for k, v in record.items() if k.startswith(prefix)}


def assert_exact(
    expected: dict[str, torch.Tensor],
    actual: dict[str, torch.Tensor],
) -> None:
    """Require two records to agree in every key, dtype, shape and bit."""
    assert expected
    assert mismatches(expected, actual) == []


@pytest.mark.parametrize("name", list(reference.COMPRESSORS))
def test_each_compressor_matches_the_script_round_by_round(name: str) -> None:
    assert_exact(stored(f"compressor/{name}/"), reference.compressor_record(name))


def test_error_feedback_residuals_are_part_of_the_record() -> None:
    assert {k.rsplit("/", 1)[-1] for k in stored("compressor/topk_ef/residual/")} == {
        "weight",
        "bias",
        "zero",
    }
    assert not stored("compressor/qsgd/residual/")


@pytest.mark.parametrize("name", list(reference.SETTINGS))
def test_each_setting_schedule_and_optimizer_match_the_script(name: str) -> None:
    assert_exact(
        stored(f"schedule/{name}") | stored(f"optimizer/{name}"),
        reference.schedule_record(name),
    )


def test_the_fixed_images_are_exact_and_span_their_range() -> None:
    images = reference.fixed_images32()
    assert images.shape == reference.IMAGE_SHAPE
    eighths = images * 8
    assert torch.equal(eighths.unique(), torch.arange(-8.0, 9.0))
    assert eighths.flatten()[:5].tolist() == [-8, -3, 2, 7, -5]
    assert reference.fixed_test_images().dtype == torch.uint8


@pytest.mark.compute_large_fixture
@pytest.mark.parametrize("name", list(reference.SETTINGS))
def test_each_setting_network_matches_the_script(name: str) -> None:
    assert_exact(
        stored(f"draws/{name}") | stored(f"forward/{name}/"),
        reference.network_record(name),
    )


def test_the_evaluated_epochs_and_reported_accuracy_match_the_script() -> None:
    epochs = reference.eval_epochs_record()
    assert_exact(
        stored("eval/") | stored("best/"),
        epochs | reference.best_record(epochs["eval/epochs"]),
    )


def test_the_best_accuracy_counts_only_the_evaluated_epochs() -> None:
    first = SCRIPTED_CORRECT[0] / SCRIPTED_TOTAL
    assert first < max(SCRIPTED_CORRECT) / SCRIPTED_TOTAL
    best = reference.best_record(torch.tensor([1]))["best/accuracy"]
    assert best.item() == 100 * first


def test_the_test_metrics_match_the_scripts_evaluate() -> None:
    assert_exact(stored("metric/"), reference.metric_record())


def test_the_test_pipelines_match_the_script() -> None:
    assert_exact(stored("transform/"), reference.transform_record())


def test_the_loader_shuffles_and_augments_like_the_script(tmp_path: Path) -> None:
    assert_exact(stored("loader/"), reference.loader_record(tmp_path))


@pytest.mark.parametrize("name", list(reference.COMPRESSORS))
def test_three_updates_with_each_compressor_match_the_script(name: str) -> None:
    assert_exact(stored(f"lockstep/{name}/"), reference.lockstep_record(name))


def test_the_port_reaches_the_same_random_call_sites(tmp_path: Path) -> None:
    vision_capture_reference.assert_sites_reached(
        _DATA,
        port=functools.partial(reference.draw_sites, tmp_path),
        required=(capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT),
    )


def test_the_golden_bites_on_one_ulp_of_a_residual() -> None:
    key = "compressor/topk_ef/residual/weight"
    feedback = reference.COMPRESSORS["topk_ef"]().step.compressor.make()
    assert isinstance(feedback, ErrorFeedback)
    record = reference.compressor_record("topk_ef", feedback)
    bumped = feedback.residuals["weight"].clone()
    bumped.view(-1)[0] = torch.nextafter(bumped.view(-1)[0], torch.tensor(1.0))
    assert mismatches(stored(key), {key: record[key]}) == []
    assert mismatches(stored(key), {key: bumped}) == [f"{key}: 1/200 differ"]


def test_the_golden_bites_on_one_ulp_of_a_qsgd_draw() -> None:
    key = "compressor/qsgd/weight"
    value = reference.compressor_record("qsgd")[key].clone()
    value.view(-1)[0] = torch.nextafter(value.view(-1)[0], torch.tensor(1.0))
    assert mismatches(stored(key), {key: value}) == [f"{key}: 1/600 differ"]


def test_the_golden_fits_the_ceiling() -> None:
    assert (_DATA / "reference.pt").stat().st_size <= CEILING


def test_lockstep_hands_back_the_state_after_every_update() -> None:
    states: list[dict[str, torch.Tensor]] = []
    record = reference.lockstep_record("signsgd", states=states)
    assert len(states) == reference.LOCKSTEP_EPOCHS
    assert states[0].keys() == states[-1].keys()
    assert not torch.equal(states[0]["head.weight"], states[1]["head.weight"])
    assert record["lockstep/signsgd/loss"].shape == (reference.LOCKSTEP_EPOCHS,)


def best_at(epochs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Stand in for the best accuracy: the epochs it is taken over."""
    return {"best/accuracy": epochs}


def test_the_record_joins_every_component(tmp_path: Path) -> None:
    epochs = {"eval/epochs": torch.tensor([1, 2])}
    sides = ScriptedSides(
        {
            reference.eval_epochs_record: Returning(epochs),
            reference.best_record: best_at,
            reference.metric_record: Keyed("metric"),
            reference.transform_record: Keyed("transform"),
            reference.loader_record: Keyed("loader"),
            reference.schedule_record: Keyed("schedule"),
            reference.network_record: Keyed("network"),
            reference.compressor_record: Keyed("compressor"),
            reference.lockstep_record: Keyed("lockstep"),
        },
    )
    record = reference.port_record(tmp_path, sides=sides)
    assert record["best/accuracy"] is epochs["eval/epochs"]
    assert record["best/accuracy"].tolist() == [1, 2]
    assert set(record) == {
        "eval/epochs",
        "best/accuracy",
        "metric",
        "transform",
        f"loader/{tmp_path}",
        *(
            f"{part}/{name}"
            for part in ("schedule", "network")
            for name in reference.SETTINGS
        ),
        *(
            f"{part}/{name}"
            for part in ("compressor", "lockstep")
            for name in reference.COMPRESSORS
        ),
    }


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
