"""Tests for the ``security-machine-unlearning`` capture.

The stand-in clone's harness trains another network and its edits put another
method in place, so a capture of it must report those differences and none it
shares with the port: the recipe and the split.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from torch import Tensor

import torch

from priml.baselines.mlsbench.dl.vision.reference import Captured
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference_test import run_main
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.tl.machine_unlearning import reference, upstream
from priml.baselines.mlsbench.tl.machine_unlearning.reference import MainTrace, Step
from priml.baselines.mlsbench.tl.machine_unlearning.scripts import capture_reference
from priml.baselines.mlsbench.tl.machine_unlearning.upstream_test import write_clone
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides


def drawing_main(
    script: upstream.Driver,
    module: upstream.MethodModule,
) -> tuple[MainTrace, bool]:
    """Stand in for ``main``: one step, a teacher and a reference site per edited method.

    ``upstream_test`` runs the harness's ``main``; here only the glue is tested.
    """
    edited = hasattr(module.UnlearningMethod(), "teacher")
    batches = (torch.zeros(1),) * 4
    trace = MainTrace(
        initial=state(0),
        pretrained=state(0),
        steps=[Step(loss=0.0, state=state(0), batches=batches)],
        teachers={"teacher": state(0)} if edited else {},
        sites={f"randperm@{script}:f": 1},
    )
    return trace, not edited


def method_lockstep(
    script: upstream.Driver,
    module: upstream.MethodModule,
    name: str,
    *,
    harnesses: list[upstream.Driver],
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Stand in for the harness's lockstep: one probe, a state per update and teacher.

    Adds the harness it is given to ``harnesses``.
    """
    harnesses.append(script)
    teachers = int(hasattr(module.UnlearningMethod(), "teacher"))
    states = [state(0)] * (len(reference.SCHEDULE) + teachers)
    return {f"methods/{name}/probe": torch.zeros(2)}, states


def port_method_lockstep(
    name: str,
) -> tuple[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Stand in for the port's lockstep: the harness's probe, no states."""
    return {f"methods/{name}/probe": torch.zeros(2)}, []


def port_main_in(name: str, directory: Path) -> MainTrace:
    """Stand in for the port's ``main``: two steps, and a site named by the run."""
    step = Step(loss=0.0, state=state(0), batches=(torch.zeros(1),) * 4)
    return MainTrace(steps=[step, step], sites={f"{name} in {directory}": 1})


def full_forward_differs(script: object, key: str, *, sides: object) -> list[str]:
    """Stand in for a full network's forward comparison: one line naming its inputs."""
    del sides
    return [f"full/{key}/train: {script} differs"]


def port_recipe(
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], dict[str, dict[str, Tensor]]]:
    """Stand in for the port's record: its recipe, and a state per setting."""
    return sides(reference.recipe_record), dict.fromkeys(reference.SETTINGS, state(0))


def test_capture_runs_every_harness_comparison_against_the_port(tmp_path: Path) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    no_values: dict[str, Tensor] = {}
    driver = upstream.driver(root)
    harnesses: list[upstream.Driver] = []
    sides = ScriptedSides(
        {
            upstream.driver: {root: driver}.__getitem__,
            reference.method_lockstep: port_method_lockstep,
            reference.port_main: port_main_in,
            reference.port_record: port_recipe,
            reference.recipe_record: Returning(no_values),
            upstream.upstream_main: drawing_main,
            upstream.upstream_method_lockstep: functools.partial(
                method_lockstep,
                harnesses=harnesses,
            ),
            capture_reference.compare_full_forward: full_forward_differs,
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    variants = list(reference.VARIANTS)
    assert len(harnesses) == len(variants)
    assert all(harness is driver for harness in harnesses)
    differs = f"/train: {driver} differs"
    assert [line for line in captured.report if line.endswith(differs)] == [
        f"full/{key}{differs}" for key in reference.SETTINGS
    ]
    assert {k.split("/")[0] for k in captured.record} == {
        "recipe",
        "split",
        "evaluation",
        "full",
        "settings",
        "methods",
        "main",
    }
    for name in variants:
        assert f"methods/{name}/probe" in captured.record
        assert f"main/{name}/loss" in captured.record
        assert captured.sites[f"port-{name}"] == {f"{name} in {scratch}": 1}
        assert captured.sites[f"reference-{name}"] == {f"randperm@{driver}:f": 1}
    report = captured.report
    port_side = ("missing methods/", "missing main/", "unexpected ")
    assert not [line for line in report if line.startswith(port_side)]
    drawn = [line for line in report if "generator was drawn" in line]
    assert drawn == [
        f"main/{name}: Python's or NumPy's generator was drawn" for name in variants[1:]
    ]
    assert [line for line in report if line.startswith("main/pristine: ")] == [
        "main/pristine: 2 steps against 1",
        *(
            f"main/pristine: {side}: random call site {site} was never reached"
            for side, sites in (
                ("reference", capture_reference.REQUIRED_UPSTREAM),
                ("port", capture_reference.REQUIRED_PORT),
            )
            for site in sites
        ),
    ]
    states = {"pristine": len(reference.SCHEDULE)} | {
        name: len(reference.SCHEDULE) + 1 for name in variants[1:]
    }
    for name in variants:
        assert f"methods/{name}: 0 states against {states[name]}" in report
        assert f"main/{name}: 2 steps against 1" in report
    assert any(
        line.startswith("full/resnet20-cifar10-class0/state: ") for line in report
    )
    assert "unexpected recipe/values" not in report
    assert any(line.startswith("missing recipe/values") for line in report)


def state(value: float) -> dict[str, torch.Tensor]:
    """Return a one-tensor state holding ``value``."""
    return {"w": torch.tensor([value])}


def flattened(model: torch.nn.Module, draws: Tensor, *, key: str) -> dict[str, Tensor]:
    """Stand in for a full network's values: its draws and weight under the key."""
    weight = cast(Tensor, model.get_parameter("weight"))
    return {f"full/{key}/draws": draws, f"full/{key}/train": weight.detach()}


def test_the_full_forward_compares_each_sides_full_network() -> None:
    torch.manual_seed(0)
    ours, theirs = torch.nn.Linear(4, 3), torch.nn.Linear(4, 3)
    script = cast("upstream.Driver", object())
    key = "resnet20-cifar10-class0"
    port = ScriptedSides(
        {
            reference.full_network: {key: (ours, torch.zeros(2))}.__getitem__,
            reference.full_size_values: flattened,
        },
    )
    networks = {(script, key): (theirs, torch.ones(2))}
    sides = port.replacing(
        {upstream.upstream_full_network: functools.partial(looked_up, networks)},
    )
    assert capture_reference.compare_full_forward(script, key, sides=sides) == [
        f"full/{key}/draws: 2/2 differ",
        f"full/{key}/train: 12/12 differ",
    ]
    sides = port.replacing(
        {upstream.upstream_full_network: Returning((ours, torch.zeros(2)))},
    )
    assert capture_reference.compare_full_forward(script, key, sides=sides) == []


def looked_up[*Ts, T](values: Mapping[tuple[*Ts], T], *inputs: *Ts) -> T:
    """Stand in for a step: the value kept for its inputs."""
    return values[inputs]


def test_compare_lockstep_reports_counts_and_tensors() -> None:
    assert capture_reference.compare_lockstep("m", [state(1)], []) == [
        "methods/m: 0 states against 1",
    ]
    assert capture_reference.compare_lockstep("m", [state(1)], [state(2)]) == [
        "methods/m/1: w: 1/1 differ",
    ]


def trace(value: float, *, teachers: tuple[str, ...] = ()) -> MainTrace:
    """Return a trace of one step whose every tensor holds ``value``."""
    batches = (torch.tensor([value]),) * 4
    return MainTrace(
        initial=state(value),
        pretrained=state(value),
        steps=[Step(loss=value, state=state(value), batches=batches)],
        teachers={name: state(value) for name in teachers},
    )


def test_compare_main_reports_every_state_batch_and_teacher() -> None:
    assert capture_reference.compare_main("v", trace(1), trace(1)) == []
    report = capture_reference.compare_main(
        "v",
        trace(1, teachers=("teacher",)),
        trace(2, teachers=("teacher",)),
    )
    assert report == [
        "main/v/initial: w: 1/1 differ",
        "main/v/pretrained: w: 1/1 differ",
        "main/v/step0: fx: 1/1 differ",
        "main/v/step0: fy: 1/1 differ",
        "main/v/step0: rx: 1/1 differ",
        "main/v/step0: ry: 1/1 differ",
        "main/v/step0: w: 1/1 differ",
        "main/v/teacher: w: 1/1 differ",
    ]
    short = MainTrace(initial=state(1), pretrained=state(1))
    assert capture_reference.compare_main("v", trace(1), short)[-1] == (
        "main/v: 0 steps against 1"
    )
    assert capture_reference.compare_main("v", trace(1, teachers=("a",)), trace(1)) == [
        "main/v: teachers [] against ['a']",
    ]


def test_the_golden_holds_every_value(tmp_path: Path) -> None:
    record = {"x": torch.arange(3), "settings/y": torch.arange(2)}
    capture_reference.write_goldens(
        tmp_path,
        Captured(record=record, sites={"port-x": {"a@b.py:c": 2}}, report=[]),
    )
    assert read_tensors(tmp_path / "reference.pt").keys() == record.keys()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reference.pt"]


def test_main_captures_the_root_it_is_given_and_writes_the_golden(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2), "settings/y": torch.ones(2)}
    out = run_main(
        capture_reference.main,
        capture_reference.capture,
        Captured(record=record, sites={}, report=[]),
        directory=tmp_path,
    )
    assert read_tensors(out / "reference.pt").keys() == record.keys()


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
