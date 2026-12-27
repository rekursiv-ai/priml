"""Tests for the ``dl-residual-connection`` capture, against a stand-in clone.

The clone's network differs from ResNet-56 and its baselines' blocks are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the schedule and the optimizer. The other tests stand in for every
run, to follow each script and trace through the capture.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

from torch import Tensor

import pytest
import torch

from priml.baselines.mlsbench.dl.residual import reference, upstream
from priml.baselines.mlsbench.dl.residual.scripts import capture_reference
from priml.baselines.mlsbench.dl.residual.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.model import ResNet
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference_test import (
    Pooled,
    after_writing,
    edited_scripts,
    named_scripts,
    network_differs,
    port_record,
    port_updates,
    reference_passes,
    run_main,
    script_record,
    script_updates,
    signature,
    task_settings,
    traced,
    write_script,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep
    from priml.baselines.mlsbench.dl.vision.upstream import Batches


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"

DRAWS: Final = "block/stochastic_depth/identity/draws"
"""The key whose draws show which branches stochastic depth took."""


def passes(fill: float) -> tuple[Batches, Batches]:
    """Return one training and one test pass of a single ``(2, 3)`` batch."""
    batch = {"media": torch.full((2, 3), fill), "label": torch.arange(2)}
    return [[batch]], [[batch]]


def port_lockstep(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for the port's lockstep: one update to a state of ones."""
    states.append({"w": torch.ones(2)})
    return {f"lockstep/{name}/loss": torch.zeros(2)}


def full_network_differs(
    script: object,
    name: str,
    trace: object,
    *,
    sides: object,
) -> list[str]:
    """Stand in for ``compare_full_network``: one line naming the variant."""
    del script, trace, sides
    return [f"full/{name} differs"]


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its variant."""
    record = {"block/x": torch.zeros(2), DRAWS: torch.tensor([0.25, 0.75])}
    return ScriptedSides(
        {
            upstream.variants: Returning({name: name for name in reference.VARIANTS}),
            vision_upstream.trace_main: "trace of {}".format,
            upstream.upstream_lockstep: Returning(("record", [{"w": torch.zeros(2)}])),
            upstream.upstream_record: Returning(record),
            vision_upstream.upstream_batches: Returning(passes(0.0)),
            vision_capture_reference.compare_full_size: Returning(
                ["full size differs"],
            ),
            capture_reference.compare_full_network: full_network_differs,
            capture_reference.capture_settings: Returning(
                ({"settings/x": torch.zeros(2)}, ["settings differ"]),
            ),
            reference.settings_record: Returning({"settings/x": torch.ones(2)}),
            reference.port_record: Returning(record | {"block/x": torch.ones(2)}),
            reference.lockstep_record: port_lockstep,
            vision_reference.loader_batches: Returning(passes(1.0)),
        },
    )


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert captured.sites == {}
    expected = {
        "block/x": torch.zeros(2),
        DRAWS: torch.tensor([0.25, 0.75]),
        "settings/x": torch.zeros(2),
    }
    assert mismatches(expected, captured.record) == []
    assert captured.report == [
        "full size differs",
        *(f"full/{name} differs" for name in upstream.EDITED),
        "settings differ",
        "settings/x: 2/2 differ",
        "block/x: 2/2 differ",
        *(f"lockstep/{name}/1: w: 2/2 differ" for name in reference.VARIANTS),
        "loader/train/0: 0/media: 6/6 differ",
        "loader/test/0: 0/media: 6/6 differ",
    ]


def test_a_capture_of_the_stand_in_clone_names_only_what_it_does_not_share(
    tmp_path: Path,
) -> None:
    root, scratch = tmp_path / "clone", tmp_path / "scratch"
    write_clone(root)
    scratch.mkdir()
    port = read_tensors(_DATA / "reference.pt")
    sides = ScriptedSides(
        {
            reference.port_record: Returning(port),
            reference.lockstep_record: port_lockstep,
            reference.settings_record: Returning(dict[str, Tensor]()),
            vision_reference.full_step: shallow_step,
            vision_reference.loader_batches: Returning(passes(1.0)),
            vision_upstream.upstream_batches: Returning(passes(1.0)),
            vision_capture_reference.compare_full_size: Returning(list[str]()),
            capture_reference.capture_settings: Returning(
                (dict[str, Tensor](), list[str]()),
            ),
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    assert captured.record.keys() == port.keys()
    one_branch = "block/stochastic_depth: the draws reach only one branch"
    assert one_branch not in captured.report
    differing = {line.split(": ")[0] for line in captured.report}
    assert differing.isdisjoint({"schedule/lr", "optimizer/settings"})
    assert {"block/basic/identity/train", "draws/basic"} <= differing
    differing = {": ".join(line.split(": ")[:2]) for line in captured.report}
    assert {
        f"full/{name}: {part}"
        for name in upstream.EDITED
        for part in ("state", "forward/train", "forward/eval")
    } <= differing
    assert {f"lockstep/{name}/1: state" for name in reference.VARIANTS} <= differing


def block_differs(
    script: object,
    name: str,
    trace: vision_upstream.MainTrace,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for ``compare_full_network``: the variant's network and trace."""
    return sides(network_differs, script, trace, port=name)


def scripted_settings(
    scripts: Mapping[str, object],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for ``capture_settings``: every fork's network and the loaders."""
    settings = reference.SETTINGS
    return task_settings(scripts, settings, scratch, pristine="basic", sides=sides)


def block_record(
    scripts: Mapping[str, object],
    traces: Mapping[str, vision_upstream.MainTrace],
    lockstep: Mapping[str, vision_upstream.Lockstep],
) -> dict[str, Tensor]:
    """Stand in for the scripts' record, whose draws reach both branches."""
    draws = {DRAWS: torch.tensor([0.25, 0.75])}
    return draws | script_record(scripts, traces, lockstep)


def port_settings(scratch: Path) -> dict[str, Tensor]:
    """Stand in for the port's settings: those of scripts equal to it."""
    scripts = named_scripts(reference.VARIANTS)
    return scripted_settings(scripts, scratch, sides=ScriptedSides({}))[0]


def test_a_capture_of_scripts_equal_to_the_port_reports_nothing(tmp_path: Path) -> None:
    port = block_record({}, {}, {}) | port_record(reference.VARIANTS)
    sides = ScriptedSides(
        {
            upstream.variants: partial(edited_scripts, names=reference.VARIANTS),
            vision_upstream.trace_main: traced,
            upstream.upstream_lockstep: script_updates,
            upstream.upstream_record: block_record,
            vision_upstream.upstream_batches: reference_passes,
            vision_capture_reference.compare_full_size: partial(
                network_differs,
                port="basic",
            ),
            capture_reference.compare_full_network: block_differs,
            capture_reference.capture_settings: scripted_settings,
            reference.settings_record: port_settings,
            reference.port_record: Returning(port),
            reference.lockstep_record: port_updates,
            vision_reference.loader_batches: partial(
                after_writing,
                value=reference_passes("basic"),
            ),
        },
    )
    captured = capture_reference.capture(write_script(tmp_path), tmp_path, sides=sides)
    assert captured.report == []


def shallow_step(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
    """Build ``factory``'s step with one identity and one projected block."""
    config = factory()
    assert isinstance(config.step.model, ResNet.Config)
    config.step.model.channels_hidden = (2, 3)
    config.step.model.blocks_per_stage = (1, 1)
    return vision_reference.full_step(lambda: config)


def stand_in_script(resnet: Returning[torch.nn.Module]) -> vision_upstream.Upstream:
    """Return a script that builds its network with ``resnet``."""
    script = SimpleNamespace(
        CustomBlock="block",
        ResNet=resnet,
        initialize_weights=Returning(None),
        train_epoch=Returning(None),
    )
    return cast("vision_upstream.Upstream", script)


def test_a_full_network_equal_to_the_ports_is_passed() -> None:
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        twin = shallow_step(reference.VARIANTS["stochastic_depth"]).model
    state = {name: value.clone() for name, value in twin.state_dict().items()}
    resnet = Returning(twin)
    report = capture_reference.compare_full_network(
        stand_in_script(resnet),
        "stochastic_depth",
        vision_upstream.MainTrace(state=state),
        sides=ScriptedSides({vision_reference.full_step: shallow_step}),
    )
    assert report == []
    assert resnet.calls == [(("block", [9, 9, 9], 100), {})]


@pytest.mark.parametrize("mode", ["train", "eval"])
def test_a_full_network_is_run_in_each_mode(mode: str) -> None:
    ours = Pooled(3, shifted=mode)
    sides = ScriptedSides(
        {vision_reference.full_step: Returning(SimpleNamespace(model=ours))},
    )
    report = capture_reference.compare_full_network(
        stand_in_script(Returning(Pooled(3))),
        "basic",
        vision_upstream.MainTrace(state=ours.state_dict()),
        sides=sides,
    )
    assert report == [f"full/basic: forward/{mode}: 6/6 differ"]


def setting_trace(
    script: object,
    *,
    arch: str,
    dataset: str,
    classes: int,
) -> vision_upstream.MainTrace:
    """Stand in for ``main`` at a setting: its rate and settings tell what was run."""
    setting, optimizer = (
        signature(f"{arch} {dataset} {classes}"),
        signature(str(script)),
    )
    return vision_upstream.MainTrace(
        rates=[setting.sum().item()],
        settings=dict.fromkeys(
            vision_reference.HYPERPARAMETERS,
            optimizer.sum().item(),
        ),
    )


def port_trace(setting: str) -> vision_upstream.MainTrace:
    """Return the trace of the pristine script at ``setting``."""
    spec = vision_reference.SETTINGS[setting]
    return setting_trace(
        "basic",
        arch=spec.arch,
        dataset=spec.dataset,
        classes=spec.classes,
    )


def port_recipe(
    factory: Callable[[], VisionTrainLoop],
    *,
    key: str,
) -> dict[str, Tensor]:
    """Stand in for the port's recipe: that of the setting ``factory`` is pristine at."""
    [setting] = [s for s, v in reference.SETTINGS.items() if v["basic"] is factory]
    return {key: vision_upstream.recipe(port_trace(setting))[key]}


def keyed_lockstep(
    script: object,
    name: str,
    trace: vision_upstream.MainTrace,
    *,
    classes: int,
    key: str,
) -> vision_upstream.Lockstep:
    """Stand in for the script's lockstep at a setting: one update at the traced rate."""
    del name
    state = {"w": signature(f"{script} {classes}") * trace.settings["lr"]}
    return {f"{key}/loss": state["w"]}, [state]


def setting_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
    setting: str = "",
) -> dict[str, Tensor]:
    """Stand in for the port's lockstep at a setting: its variant's update."""
    record, updates = keyed_lockstep(
        name,
        name,
        port_trace(setting),
        classes=vision_reference.SETTINGS[setting].classes,
        key=reference.lockstep_key(name, setting=setting),
    )
    states += updates
    return record


def block_positions(script: object, setting: str) -> Tensor:
    """Stand in for a script's block positions at a setting."""
    return signature(f"{script} {setting}")


def setting_sides() -> ScriptedSides:
    """Return sides for the other settings, whose scripts equal the port."""
    return ScriptedSides(
        {
            vision_capture_reference.compare_task_settings: task_settings,
            upstream.block_positions: block_positions,
            vision_upstream.trace_main: setting_trace,
            vision_reference.schedule_record: partial(port_recipe, key="schedule/lr"),
            vision_reference.optimizer_record: partial(
                port_recipe,
                key="optimizer/settings",
            ),
            upstream.upstream_lockstep: keyed_lockstep,
            reference.lockstep_record: setting_lockstep,
        },
    )


def test_settings_equal_to_the_ports_are_recorded_and_not_reported(
    tmp_path: Path,
) -> None:
    record, report = capture_reference.capture_settings(
        named_scripts(reference.VARIANTS),
        tmp_path,
        sides=setting_sides(),
    )
    expected = port_settings(tmp_path)
    for setting in reference.SETTINGS:
        positions = block_positions("stochastic_depth", setting)
        expected[f"settings/{setting}/stochastic_depth/positions"] = positions
        for name in reference.VARIANTS:
            expected |= setting_lockstep(name, states=[], setting=setting)
    assert mismatches(expected, record) == []
    assert report == []


def test_a_settings_other_optimizer_and_network_are_reported(tmp_path: Path) -> None:
    count = len(vision_reference.HYPERPARAMETERS)
    optimizer = torch.zeros(count, dtype=torch.float64)
    _, report = capture_reference.capture_settings(
        named_scripts(reference.VARIANTS),
        tmp_path,
        sides=setting_sides().replacing(
            {
                vision_capture_reference.compare_task_settings: Returning(
                    ({"shared": torch.arange(3)}, ["shared"]),
                ),
                vision_reference.optimizer_record: Returning(
                    {"optimizer/settings": optimizer},
                ),
            },
        ),
    )
    assert report == [
        "shared",
        *(
            f"settings/{s}/optimizer/settings: {count}/{count} differ"
            for s in reference.SETTINGS
        ),
    ]


@pytest.mark.parametrize(
    ("draws", "one_branch"),
    [
        ([0.25, 0.75], False),
        ([0.25, 0.375], True),
        ([0.625, 0.75], True),
        ([0.25, 0.5], False),
        ([0.5, 0.75], True),
    ],
)
def test_draws_that_reach_only_one_branch_are_reported(
    draws: list[float],
    one_branch: bool,
) -> None:
    report = capture_reference.check_branches({DRAWS: torch.tensor(draws)})
    assert bool(report) is one_branch


def test_branches_are_counted_over_every_stochastic_depth_run_and_no_other() -> None:
    keep, drop = torch.tensor([0.25]), torch.tensor([0.75])
    projected = "block/stochastic_depth/projected/draws"
    basic = "block/basic/identity/draws"
    assert capture_reference.check_branches({DRAWS: keep, projected: drop}) == []
    assert capture_reference.check_branches({DRAWS: keep, basic: drop}) == [
        "block/stochastic_depth: the draws reach only one branch",
    ]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2), "settings/x": torch.ones(2)}
    out = run_main(
        capture_reference.main,
        capture_reference.capture,
        vision_reference.Captured(record=record, sites={}, report=[]),
        directory=tmp_path,
    )
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/x"}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
