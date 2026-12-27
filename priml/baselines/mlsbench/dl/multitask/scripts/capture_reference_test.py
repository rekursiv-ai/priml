"""Tests for the ``cv-multitask-loss`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines'
combinations are not the real ones, so a capture of it must name those and
nothing it shares with the port: the superclass-free schedule and optimizer.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast, override

from torch import Tensor, nn

import torch

from priml.baselines.mlsbench.dl.multitask import reference, upstream
from priml.baselines.mlsbench.dl.multitask.scripts import capture_reference
from priml.baselines.mlsbench.dl.multitask.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference_test import (
    after_writing,
    edited_scripts,
    network_differs,
    port_record,
    port_updates,
    reference_passes,
    run_main,
    script_record,
    script_updates,
    traced,
    write_script,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from priml.baselines.mlsbench.dl.multitask.experiments import MultiTaskTrainLoop
    from priml.baselines.mlsbench.dl.multitask.train_step import MultiTaskStep
    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
    from priml.baselines.mlsbench.dl.vision.upstream import Lockstep, MainTrace


def shallow(factory: Callable[[], MultiTaskTrainLoop]) -> MultiTaskStep:
    """Build ``factory``'s step one block per stage, in place of the full network."""
    return reference.tiny_step(factory, epochs=vision_reference.EPOCHS)


def test_the_full_size_comparison_names_the_stand_ins_other_network(
    tmp_path: Path,
) -> None:
    """The stand-in's network is not ResNet-56; its state and forwards differ."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    scripts = upstream.variants(root, scratch)
    trace = upstream.trace_main(scripts["sum"])
    report = capture_reference.compare_full_size(
        scripts,
        trace,
        sides=ScriptedSides({reference.full_step: shallow}),
    )
    (state,) = (line for line in report if line.startswith("state: "))
    assert state.endswith("tensors against 6")
    for mode in ("train", "eval"):
        assert any(line.startswith(f"forward/{mode}/0: ") for line in report)
        assert any(line.startswith(f"forward/{mode}/1: ") for line in report)


def test_the_full_size_comparison_passes_a_resnet56_equal_to_the_ports(
    tmp_path: Path,
) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        twin = shallow(reference.COMBINATIONS["sum"]).model
    state = {name: value.clone() for name, value in twin.state_dict().items()}
    resnet = Returning(twin)
    pristine = SimpleNamespace(BasicBlock="block", ResNet=resnet)
    scripts = upstream.variants(root, scratch)
    scripts["sum"] = cast("upstream.Script", pristine)
    report = capture_reference.compare_full_size(
        scripts,
        upstream.Trace(state=state),
        sides=ScriptedSides({reference.full_step: shallow}),
    )
    assert resnet.calls == [(("block", [9, 9, 9]), {})]
    assert [line for line in report if not line.startswith("pcgrad: ")] == []


class Built(nn.Module):
    """A coarse head, named as ``arch`` names its own, built in evaluation mode."""

    def __init__(self, arch: str) -> None:
        super().__init__()
        name = {"resnet20": "fc_coarse", "vgg16bn": "classifier_coarse"}[arch]
        self.add_module(name, nn.Linear(3, 2, bias=False))
        self.eval()

    @override
    def forward(self, media: Tensor) -> Tensor:
        [head] = self.children()
        return cast(Tensor, head(media.mean(dim=(-2, -1))))


class NamedScript:
    """A stand-in script that knows its variant and builds a ``Built`` network."""

    def __init__(self, name: str) -> None:
        self.name = name

    def build_model(self, arch: str) -> Built:
        """Build the network an ``--arch`` names."""
        return Built(arch)


def setting_run(
    scripts: Mapping[str, object],
    setting: str,
) -> tuple[dict[str, upstream.Trace], dict[str, Tensor], dict[str, Lockstep]]:
    """Stand in for one setting's upstream run: one value, one lockstep."""
    lockstep: Lockstep = ({}, [{"w": torch.zeros(2)}])
    return (
        {"sum": upstream.Trace(state=Built(reference.SETTINGS[setting]).state_dict())},
        {f"settings/{setting}/x": torch.zeros(len(scripts))},
        {f"{setting}/sum": lockstep},
    )


def walk(pcgrad: NamedScript, model: Built, *, coarse: str, media: Tensor) -> list[str]:
    """Stand in for ``check_walk``: one line of the parameters it misses."""
    missed = [n for n, _ in model.named_parameters() if not n.startswith(coarse)]
    mode = "training" if model.training else "evaluation"
    images = f"{len(model(media))} images in {mode}"
    return [f"{pcgrad.name}: {images} miss {missed} outside {coarse}"]


def setting_differs(
    scripts: Mapping[str, object],
    traces: Mapping[str, object],
    setting: str,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for ``compare_setting``: one line counting the scripts and traces."""
    return [f"{setting}: {sides(len, traces)} of {len(scripts)} states differ"]


def port_lockstep(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for a port lockstep run: one update to a state of ones."""
    del name
    states.append({"w": torch.ones(2)})
    return {}


def test_capture_settings_joins_every_settings_runs() -> None:
    scripts = {
        name: cast("upstream.Script", NamedScript(name)) for name in ("sum", "pcgrad")
    }
    sides = ScriptedSides(
        {
            upstream.upstream_setting: setting_run,
            upstream.check_walk: walk,
            capture_reference.compare_setting: setting_differs,
            reference.settings_record: Returning(
                {f"settings/{s}/x": torch.ones(2) for s in reference.SETTINGS},
            ),
            reference.setting_lockstep_record: port_lockstep,
        },
    )
    record, report = capture_reference.capture_settings(scripts, sides=sides)
    assert record.keys() == {f"settings/{s}/x" for s in reference.SETTINGS}
    coarse = {"resnet20": "fc_coarse.", "vgg16bn": "classifier_coarse."}
    per_setting = [
        line
        for s, arch in reference.SETTINGS.items()
        for line in (
            f"settings/{s}/main/sum: epoch arguments differ",
            f"{s}: 1 of 2 states differ",
            f"settings/{s}/pcgrad: 2 images in training miss [] outside {coarse[arch]}",
        )
    ]
    assert report == [
        *per_setting,
        *(f"settings/{s}/x: 2/2 differ" for s in sorted(reference.SETTINGS)),
        *(f"lockstep/{s}/sum/1: w: 2/2 differ" for s in reference.SETTINGS),
    ]


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its variant."""
    no_batches: tuple[reference.Batches, reference.Batches] = ([], [])
    return ScriptedSides(
        {
            upstream.variants: Returning({"sum": "sum", "pcgrad": "pcgrad"}),
            upstream.trace_main: wired_trace,
            upstream.upstream_lockstep: Returning(("record", [{"w": torch.zeros(2)}])),
            upstream.upstream_record: Returning({"theirs": torch.ones(2)}),
            upstream.upstream_batches: Returning(no_batches),
            capture_reference.compare_full_size: Returning(["full size differs"]),
            reference.port_record: Returning({"theirs": torch.zeros(2)}),
            reference.lockstep_record: port_lockstep,
            reference.loader_batches: Returning(no_batches),
            capture_reference.capture_settings: Returning(
                ({"settings/x": torch.zeros(3)}, ["setting differs"]),
            ),
        },
    )


def wired_trace(script: object) -> upstream.Trace:
    """Stand in for tracing ``main``: the script's state and 200 wired epochs."""
    trace = traced(script)
    return upstream.Trace(
        epochs=[(epoch, 200) for epoch in range(200)],
        settings=trace.settings,
        state=trace.state,
    )


def sum_differs(
    scripts: Mapping[str, object],
    trace: MainTrace,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for ``compare_full_size``: the summing script's network and trace."""
    return sides(network_differs, scripts["sum"], trace, port="sum")


def scripted_settings(
    scripts: Mapping[str, object],
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for ``capture_settings``: a value of the summing script."""
    passes, _ = sides(reference_passes, scripts["sum"])
    return {"settings/x": passes[0][0]["label"]}, []


def test_a_capture_of_scripts_equal_to_the_port_reports_nothing(tmp_path: Path) -> None:
    names = ("sum", "pcgrad")
    loaders = reference_passes("sum")
    sides = ScriptedSides(
        {
            upstream.variants: partial(edited_scripts, names=names),
            upstream.trace_main: wired_trace,
            upstream.upstream_lockstep: script_updates,
            upstream.upstream_record: script_record,
            upstream.upstream_batches: reference_passes,
            capture_reference.compare_full_size: sum_differs,
            reference.port_record: Returning(port_record(names)),
            reference.lockstep_record: port_updates,
            reference.loader_batches: partial(after_writing, value=loaders),
            capture_reference.capture_settings: scripted_settings,
        },
    )
    captured = capture_reference.capture(write_script(tmp_path), tmp_path, sides=sides)
    assert captured.report == []
    assert torch.equal(captured.record["settings/x"], loaders[0][0][0]["label"])


def test_capture_joins_both_sides_and_every_setting(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert captured.record.keys() == {"theirs", "settings/x"}
    assert captured.sites == {}
    assert captured.report == [
        "full size differs",
        "theirs: 2/2 differ",
        "lockstep/sum/1: w: 2/2 differ",
        "lockstep/pcgrad/1: w: 2/2 differ",
        "setting differs",
    ]


def test_compare_setting_names_each_combinations_state_that_differs() -> None:
    setting = next(iter(reference.SETTINGS))
    combinations = reference.SETTING_COMBINATIONS[setting]
    states: dict[str, dict[str, Tensor]] = {}
    for name, factory in combinations.items():
        with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
            states[name] = shallow(factory).model.state_dict()
    moved = {k: v + 1 if v.is_floating_point() else v for k, v in states["dwa"].items()}
    traces = {name: upstream.Trace(state=s) for name, s in states.items()}
    traces["dwa"] = upstream.Trace(state=moved)
    scripts = dict.fromkeys(combinations, cast("upstream.Script", object()))
    report = capture_reference.compare_setting(
        scripts,
        traces,
        setting,
        sides=ScriptedSides({reference.full_step: shallow}),
    )
    assert report
    assert all(line.startswith(f"settings/{setting}/dwa/state: ") for line in report)


def test_wiring_reports_a_variant_told_the_wrong_epochs() -> None:
    good = upstream.Trace(epochs=[(e, 200) for e in range(200)])
    bad = upstream.Trace(epochs=[(0, 200)])
    assert capture_reference.compare_wiring({"sum": good, "dwa": bad}) == [
        "main/dwa: epoch arguments differ",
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
