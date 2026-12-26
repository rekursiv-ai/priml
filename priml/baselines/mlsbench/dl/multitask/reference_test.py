"""Replay the ``cv-multitask-loss`` port against the values captured from its script.

``testdata/reference.pt`` holds what the pristine script and each baseline's
edit produced, written by ``scripts/capture_reference.py``. Equality is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

from torch import nn

import pytest
import torch

from priml.baselines.mlsbench.dl.multitask import reference
from priml.baselines.mlsbench.dl.multitask.data import COARSE_OF_FINE
from priml.baselines.mlsbench.dl.multitask.model import TwoHeadResNet
from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.testing import Keyed
from priml.baselines.mlsbench.dl.vision.upstream_test import assert_port_record_joins
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from priml.baselines.mlsbench.dl.multitask.experiments import MultiTaskTrainLoop
    from priml.baselines.mlsbench.dl.multitask.train_step import MultiTaskStep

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


def test_every_combination_matches_its_script_on_fixed_losses() -> None:
    assert_exact(stored("combination/"), reference.combination_record())


def test_the_superclass_map_matches_the_script() -> None:
    assert_exact(stored("data/"), {"data/coarse_of_fine": torch.tensor(COARSE_OF_FINE)})


def test_the_schedule_and_best_accuracy_match_the_script() -> None:
    assert_exact(stored("schedule/"), reference.schedule_record())
    assert_exact(stored("best/"), vision_reference.best_record())


@pytest.mark.parametrize("name", list(reference.COMBINATIONS))
def test_two_updates_with_each_combination_match_the_script(name: str) -> None:
    assert_exact(stored(f"lockstep/{name}/"), reference.lockstep_record(name))


def test_lockstep_hands_back_the_state_after_each_update() -> None:
    states: list[dict[str, torch.Tensor]] = []
    reference.lockstep_record("sum", states=states)
    assert len(states) == vision_reference.STEPS
    assert not torch.equal(
        states[0]["trunk.head.weight"],
        states[1]["trunk.head.weight"],
    )


def tiny_sum() -> MultiTaskTrainLoop:
    """Return the summing experiment on the shallowest network."""
    experiment = reference.COMBINATIONS["sum"]()
    assert isinstance(experiment.step.model, TwoHeadResNet.Config)
    vision_reference.tiny_model(experiment.step.model.trunk)
    return experiment


@pytest.mark.parametrize(
    "build",
    [
        lambda: reference.tiny_step(reference.COMBINATIONS["sum"], epochs=1),
        lambda: reference.full_step(tiny_sum),
    ],
    ids=["tiny", "full"],
)
def test_a_step_is_built_on_the_cpu_whatever_the_default_device(
    build: Callable[[], MultiTaskStep],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "get_default_device", lambda: torch.device("meta"))
    assert {p.device.type for p in build().model.parameters()} == {"cpu"}


def test_a_spy_record_keys_a_run_and_only_a_learned_combinations_parameters() -> None:
    spy = reference.CombinationSpy(_Sum(), before_first=None)
    spy(torch.tensor(1.0), torch.tensor(10.0), 0, 5)
    probes = [torch.zeros(2, 3)]
    record = reference.spy_record("x", spy, probes, spy.inner)
    parts = ("loss_fine", "loss_coarse", "loss", "epochs", "probe")
    assert record.keys() == {f"lockstep/x/{part}" for part in parts}
    learned = reference.spy_record("x", spy, probes, _ObservedSum(), prefix="p/")
    assert learned.keys() == {f"p/lockstep/x/{part}" for part in (*parts, "mtl_params")}


def test_the_loader_batches_carry_superclasses(tmp_path: Path) -> None:
    train, evaluation = reference.loader_batches(tmp_path)
    assert len(train) == len(evaluation) == vision_reference.LOADER_PASSES
    for batch in train[0] + evaluation[0]:
        labels = cast(Sequence[int], batch["label"].tolist())
        expected = [COARSE_OF_FINE[c] for c in labels]
        assert batch["label_coarse"].tolist() == expected


def test_the_full_networks_optimize_what_the_script_does() -> None:
    assert_exact(stored("optimizer/"), reference.optimizer_record())


def test_the_golden_holds_the_draws_of_every_full_network() -> None:
    assert set(stored("draws/")) == {f"draws/{name}" for name in reference.COMBINATIONS}


@pytest.mark.parametrize("name", list(reference.COMBINATIONS))
def test_each_full_network_leaves_the_generator_where_the_script_does(
    name: str,
) -> None:
    key = f"draws/{name}"
    assert_exact({key: stored(key)[key]}, reference.draws_record([name]))


def test_the_port_record_joins_every_part_the_golden_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert_port_record_joins(
        reference,
        monkeypatch,
        {
            reference: {
                "combination_record": "combination/",
                "schedule_record": "schedule/",
                "optimizer_record": "optimizer/",
                "lockstep_record": "lockstep/{}/",
                "draws_record": "draws/",
            },
            vision_reference: {"best_record": "best/"},
        },
    )


def stored_settings(prefix: str) -> dict[str, torch.Tensor]:
    """Return the captured setting values whose key starts with ``prefix``."""
    record = read_tensors(_DATA / "reference_settings.pt")
    return {k: v for k, v in record.items() if k.startswith(prefix)}


@pytest.mark.parametrize(
    "key",
    [
        f"{setting}/{name}"
        for setting in reference.LOCKSTEP_SETTINGS
        for name in reference.SETTING_COMBINATIONS[setting]
    ],
)
def test_two_updates_at_each_setting_match_the_script(key: str) -> None:
    setting, name = key.split("/")
    states: list[dict[str, torch.Tensor]] = []
    assert_exact(
        stored_settings(f"settings/{setting}/lockstep/{name}/"),
        reference.setting_lockstep_record(key, states=states),
    )
    assert len(states) == vision_reference.STEPS


@pytest.mark.parametrize(
    "setting",
    [
        "resnet20-cifar100mt",
        pytest.param("vgg16bn-cifar100mt", marks=pytest.mark.compute_training),
    ],
)
def test_each_settings_full_networks_and_recipe_match_the_script(setting: str) -> None:
    assert_exact(
        stored_settings(f"settings/{setting}/"),
        reference.setting_record(setting),
    )


def shallow_step(factory: Callable[[], MultiTaskTrainLoop]) -> MultiTaskStep:
    """Build ``factory``'s step at its lockstep size, in place of the full one."""
    return reference.tiny_step(factory, epochs=vision_reference.EPOCHS)


def placeholder_record(setting: str) -> dict[str, torch.Tensor]:
    """Stand in for one setting's record with a single key naming it."""
    return {setting: torch.zeros(2)}


def test_a_lockstep_setting_adds_every_combinations_two_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shrinks the full step and stubs the lockstep; the lockstep is tested above."""
    monkeypatch.setattr(reference, "full_step", shallow_step)
    monkeypatch.setattr(reference, "setting_lockstep_record", placeholder_record)
    record = reference.setting_record("vgg16bn-cifar100mt")
    assert {f"vgg16bn-cifar100mt/{name}" for name in reference.COMBINATIONS} <= set(
        record,
    )
    assert not set(reference.SETTING_COMBINATIONS["resnet20-cifar100mt"]) & {
        k.rsplit("/", 1)[-1]
        for k in reference.setting_record("resnet20-cifar100mt")
        if k.startswith("resnet20-cifar100mt/")
    }


def test_the_port_record_joins_every_component_and_each_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    components = ("combination_record", "schedule_record", "optimizer_record")
    for name in (*components, "draws_record"):
        monkeypatch.setattr(reference, name, Keyed(name))
    monkeypatch.setattr(vision_reference, "best_record", Keyed("best_record"))
    monkeypatch.setattr(reference, "lockstep_record", placeholder_record)
    record = reference.port_record()
    assert list(record) == [
        *components,
        f"draws_record/{reference.COMBINATIONS}",
        "best_record",
        "data/coarse_of_fine",
        *reference.COMBINATIONS,
    ]
    assert torch.equal(record["data/coarse_of_fine"], torch.tensor(COARSE_OF_FINE))


class _Sum(nn.Module):
    """A combination that adds its two losses."""

    @override
    def forward(
        self,
        loss_fine: torch.Tensor,
        loss_coarse: torch.Tensor,
        epoch: int,
        total_epochs: int,
    ) -> torch.Tensor:
        del epoch, total_epochs
        return loss_fine + loss_coarse


def test_the_spy_runs_before_first_on_the_first_fine_loss_only() -> None:
    seen: list[torch.Tensor] = []
    spy = reference.CombinationSpy(_Sum(), before_first=seen.append)
    first, second = torch.tensor(1.0), torch.tensor(2.0)
    assert spy(first, torch.tensor(10.0), 0, 5).item() == 11.0
    assert spy(second, torch.tensor(20.0), 1, 5).item() == 22.0
    assert len(seen) == 1
    assert seen[0] is first
    assert [loss.item() for loss in spy.losses] == [11.0, 22.0]
    assert spy.epochs == [[0, 5], [1, 5]]


def test_the_spy_runs_on_its_losses_device() -> None:
    inner = reference.COMBINATIONS["sum"]().step.mtl_loss.make()
    assert_forward_placed(
        reference.CombinationSpy(inner, before_first=None),
        (torch.tensor(1.0), torch.tensor(2.0)),
        _spy_call,
    )


def _spy_call(module: nn.Module, losses: tuple[Tensor, ...]) -> Tensor:
    return cast(torch.Tensor, module(losses[0], losses[1], 0, 5))


class _ObservedSum(_Sum):
    """Record the runner's inputs and add a differentiable parameter sum."""

    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(2))
        self.losses_fine: list[Tensor] = []
        self.epochs: list[tuple[int, int]] = []
        self.gradients_cleared: list[bool] = []

    @override
    def forward(
        self,
        loss_fine: Tensor,
        loss_coarse: Tensor,
        epoch: int,
        total_epochs: int,
    ) -> Tensor:
        self.losses_fine.append(loss_fine)
        self.epochs.append((epoch, total_epochs))
        self.gradients_cleared.append(self.offset.grad is None)
        return (
            super().forward(loss_fine, loss_coarse, epoch, total_epochs)
            + self.offset.sum()
        )


def test_run_combination_forwards_before_first_before_the_first_fine_loss() -> None:
    module = _ObservedSum()
    seen: list[tuple[Tensor, int]] = []

    def before_first(loss: Tensor) -> None:
        seen.append((loss, len(module.losses_fine)))

    reference.run_combination(module, "observed", before_first=before_first)

    assert len(seen) == 1
    assert seen[0][0] is module.losses_fine[0]
    assert seen[0][1] == 0


def test_run_combination_passes_epochs_and_horizon_with_cleared_gradients() -> None:
    module = _ObservedSum()

    record = reference.run_combination(module, "observed")

    assert module.epochs == [(0, 5), (1, 5), (1, 5)]
    assert module.gradients_cleared == [True, True, True]
    assert module.offset.grad is None
    assert torch.equal(
        record["combination/observed/grad"][:, -module.offset.numel() :],
        torch.ones(len(reference.CALL_EPOCHS), module.offset.numel()),
    )


def test_settings_record_joins_every_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reference, "setting_record", placeholder_record)
    assert list(reference.settings_record()) == list(reference.SETTINGS)


@pytest.mark.parametrize("name", ["reference.pt", "reference_settings.pt"])
def test_captured_goldens_fit_the_size_ceiling(name: str) -> None:
    assert (_DATA / name).stat().st_size <= capture_reference.CEILING


def test_the_settings_golden_bites_on_one_ulp() -> None:
    key = "settings/vgg16bn-cifar100mt/lockstep/uncertainty/loss"
    expected = stored_settings(key)
    bumped = expected[key].clone()
    bumped[1] = torch.nextafter(bumped[1], torch.tensor(torch.inf))
    port = reference.setting_lockstep_record("vgg16bn-cifar100mt/uncertainty")
    assert mismatches({key: bumped}, {key: port[key]}) == [f"{key}: 1/2 differ"]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
