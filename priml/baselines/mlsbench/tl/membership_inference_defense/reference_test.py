"""Replay the ``security-membership-inference-defense`` port against the driver's captured values.

``testdata/reference.pt`` holds what the pristine driver and each baseline's
edit of its defense produced, written by ``scripts/capture_reference.py``,
which also compares the image pipelines' pixels, the member split of 50,000
images, ResNet-20's initial state and every parameter after each update live.
Equality is exact; there is no tolerance.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final
from unittest import mock

import functools

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.tl.membership_inference_defense import reference
from priml.baselines.mlsbench.tl.membership_inference_defense.data import SPLITS
from priml.baselines.mlsbench.tl.membership_inference_defense.metrics import (
    MembershipInference,
)
from priml.baselines.mlsbench.tl.membership_inference_defense.scripts import (
    capture_reference,
)
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.mlsbench.tl.membership_inference_defense.experiments import (
        MembershipTrainLoop,
    )

_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD / "testdata"


def stored(prefix: str = "") -> dict[str, torch.Tensor]:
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


def test_every_defense_and_its_gradient_match_the_driver() -> None:
    expected = stored("defense/")
    assert {k.split("/")[1] for k in expected} == set(reference.DEFENSES)
    assert_exact(expected, reference.defense_record())


def test_the_attack_matches_the_driver_on_scores_tied_within_each_half() -> None:
    expected = stored("attack/")
    member = expected["attack/scores/member"]
    nonmember = expected["attack/scores/nonmember"]
    assert member.unique().numel() < member.numel()
    assert nonmember.unique().numel() < nonmember.numel()
    assert_exact(expected, reference.attack_record())


def test_scored_preserves_accuracy_for_a_single_member() -> None:
    metric = MembershipInference.Config().make()
    logits = torch.tensor([[3.0, 0.0, -1.0], [0.0, 3.0, -1.0]])
    metric.update(logits, label=torch.tensor([0, 2]), split=torch.tensor(0))
    metric.update(logits[:1], label=torch.tensor([0]), split=torch.tensor(1))
    metric.update(logits, label=torch.tensor([2, 2]), split=torch.tensor(2))

    record = reference.scored("evaluation", metric)

    assert record["evaluation/accuracy"].tolist() == [0.5, 1.0, 0.0]


def test_no_stored_auc_ranks_a_score_both_halves_hold() -> None:
    prefixes = ("attack", *(f"lockstep/{name}" for name in reference.DEFENSES))
    pairs = {f"{p}/scores/member": f"{p}/scores/nonmember" for p in prefixes}
    assert vision_capture_reference.shared_scores(stored(), pairs=pairs) == []


def test_the_augmenting_pipeline_crops_and_mirrors_as_the_driver() -> None:
    assert_exact(
        stored("augment/"),
        reference.augment_record(
            reference.pipeline_record()["pipeline/cifar10/augment"],
        ),
    )


def test_the_rates_optimizer_and_split_match_the_driver() -> None:
    expected = stored("recipe/") | stored("split/")
    assert expected["recipe/lr"].shape == (reference.EPOCHS,)
    assert_exact(
        expected,
        reference.recipe_record()
        | reference.split_record(vision_reference.LOADER_IMAGES),
    )


@pytest.mark.parametrize("key", ["exp000", "exp005", "exp010"])
def test_each_settings_network_initializes_and_runs_as_the_driver(key: str) -> None:
    setting, factory = reference.SETTINGS[key]
    assert_exact(
        stored(f"settings/{key}/"),
        vision_reference.setting_record(setting, factory, key=key),
    )


def test_the_network_record_covers_every_setting() -> None:
    with mock.patch.object(vision_reference, "setting_record", _named_setting):
        assert set(reference.network_record()) == {
            "exp000/resnet20-cifar10/exp000",
            "exp005/vgg16bn-cifar100/exp005",
            "exp010/mobilenetv2-fmnist/exp010",
        }


def _named_setting(
    setting: str,
    factory: Callable[[], MembershipTrainLoop],
    *,
    key: str,
) -> dict[str, torch.Tensor]:
    return {f"{key}/{setting}/{factory().experiment_name}": torch.zeros(1)}


def test_the_attack_logits_cover_the_evaluation_splits_in_order() -> None:
    assert tuple(reference.attack_logits()) == SPLITS


def test_the_unaugmented_training_pipeline_is_the_test_pipeline() -> None:
    record = reference.pipeline_record()
    assert record.keys() == {
        "pipeline/cifar10/train",
        "pipeline/cifar10/augment",
        "pipeline/cifar10/test",
    }
    train, test = record["pipeline/cifar10/train"], record["pipeline/cifar10/test"]
    assert torch.equal(train, test)
    assert not torch.equal(record["pipeline/cifar10/augment"], test)


@pytest.mark.parametrize("name", list(reference.DEFENSES))
def test_a_whole_run_with_each_defense_matches_the_driver(
    name: str,
    tmp_path: Path,
) -> None:
    assert_exact(stored(f"lockstep/{name}/"), reference.lockstep_record(name, tmp_path))


def test_relaxloss_ascends_flattens_and_descends_in_its_run() -> None:
    expected = stored("lockstep/relaxloss/")
    assert expected["lockstep/relaxloss/epoch"].tolist() == [0, 1]
    rates = expected["lockstep/relaxloss/lr"]
    assert torch.equal(rates, torch.tensor([0.1, 0.1 * 0.1], dtype=torch.float64))
    assert not torch.equal(
        expected["lockstep/relaxloss/loss"],
        stored("lockstep/pristine/")["lockstep/pristine/loss"],
    )


def test_a_lockstep_run_hands_back_the_state_after_each_update(tmp_path: Path) -> None:
    states: list[dict[str, torch.Tensor]] = []
    reference.lockstep_record("pristine", tmp_path, states=states)
    assert len(states) == len(
        stored("lockstep/pristine/loss")["lockstep/pristine/loss"],
    )
    assert not torch.equal(states[0]["stem.weight"], states[-1]["stem.weight"])


def test_the_record_joins_every_component(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake(name: str) -> Callable[..., dict[str, torch.Tensor]]:
        def record(*args: object) -> dict[str, torch.Tensor]:
            return {f"{name}{args}": torch.zeros(1)}

        return record

    parts = (
        "defense_record",
        "attack_record",
        "augment_record",
        "recipe_record",
        "split_record",
        "network_record",
        "lockstep_record",
    )
    for name in parts:
        monkeypatch.setattr(reference, name, fake(name))
    monkeypatch.setattr(
        reference,
        "pipeline_record",
        lambda: {"pipeline/cifar10/augment": torch.zeros(1)},
    )
    keys = set(reference.port_record(tmp_path))
    assert {key.split("(")[0] for key in keys} == set(parts)
    assert {k for k in keys if k.startswith("lockstep")} == {
        f"lockstep_record{(name, tmp_path)}" for name in reference.DEFENSES
    }
    assert f"split_record({vision_reference.LOADER_IMAGES},)" in keys
    assert f"augment_record({torch.zeros(1)},)" in keys


def test_the_port_reaches_the_drivers_random_call_sites(tmp_path: Path) -> None:
    vision_capture_reference.assert_sites_reached(
        _DATA,
        port=functools.partial(capture_reference.port_sites, tmp_path),
        required=(capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT),
    )


def test_the_captured_golden_fits_the_size_ceiling() -> None:
    assert (_DATA / "reference.pt").stat().st_size <= vision_capture_reference.CEILING


def test_the_golden_bites_on_one_ulp(tmp_path: Path) -> None:
    key = "lockstep/relaxloss/loss"
    want = stored(key)[key].clone()
    want[-1] = torch.nextafter(want[-1], torch.tensor(torch.inf))
    got = {key: reference.lockstep_record("relaxloss", tmp_path)[key]}
    assert mismatches({key: want}, got) == [f"{key}: 1/{want.numel()} differ"]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
