"""Tests for the ``cv-multitask-loss`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines'
combinations are not the real ones, so a capture of it must name those and
nothing it shares with the port: the superclass-free schedule and optimizer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import nn

import torch

from priml.baselines.mlsbench.dl.multitask import reference, upstream
from priml.baselines.mlsbench.dl.multitask.scripts import capture_reference
from priml.baselines.mlsbench.dl.multitask.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor

    from priml.baselines.mlsbench.dl.multitask.experiments import MultiTaskTrainLoop
    from priml.baselines.mlsbench.dl.multitask.train_step import MultiTaskStep
    from priml.baselines.mlsbench.dl.vision.upstream import Lockstep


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


class Builder:
    """Stands in for a script: builds a network with no state."""

    def build_model(self, arch: str) -> nn.Module:
        """Return a network with no state, whatever ``arch``."""
        del arch
        return nn.Module()


def setting_run(
    scripts: object,
    setting: str,
) -> tuple[dict[str, upstream.Trace], dict[str, Tensor], dict[str, Lockstep]]:
    """Stand in for one setting's upstream run: one value, one lockstep."""
    del scripts
    lockstep: Lockstep = ({}, [{"w": torch.zeros(2)}])
    return (
        {"sum": upstream.Trace()},
        {f"settings/{setting}/x": torch.zeros(2)},
        {f"{setting}/sum": lockstep},
    )


def walk(pcgrad: object, model: object, *, coarse: str, media: object) -> list[str]:
    """Stand in for ``check_walk``: one line naming the coarse head."""
    del pcgrad, model, media
    return [f"walk {coarse}"]


def setting_differs(
    scripts: object,
    traces: object,
    setting: str,
    *,
    sides: object,
) -> list[str]:
    """Stand in for ``compare_setting``: one line naming the setting."""
    del scripts, traces, sides
    return [f"{setting} state differs"]


def port_lockstep(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for a port lockstep run: one update to a state of ones."""
    del name
    states.append({"w": torch.ones(2)})
    return {}


def test_capture_settings_joins_every_settings_runs() -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    script = cast("upstream.Script", cast(object, Builder()))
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
    record, report = capture_reference.capture_settings(
        {"sum": script, "pcgrad": script},
        sides=sides,
    )
    assert record.keys() == {f"settings/{s}/x" for s in reference.SETTINGS}
    coarse = {"resnet20": "fc_coarse.", "vgg16bn": "classifier_coarse."}
    per_setting = [
        line
        for s, arch in reference.SETTINGS.items()
        for line in (
            f"settings/{s}/main/sum: epoch arguments differ",
            f"{s} state differs",
            f"settings/{s}/walk {coarse[arch]}",
        )
    ]
    assert report == [
        *per_setting,
        *(f"settings/{s}/x: 2/2 differ" for s in sorted(reference.SETTINGS)),
        *(f"lockstep/{s}/sum/1: w: 2/2 differ" for s in reference.SETTINGS),
    ]


def test_capture_joins_both_sides_and_every_setting(tmp_path: Path) -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    no_batches: tuple[reference.Batches, reference.Batches] = ([], [])
    lockstep = ({"lockstep/x": torch.zeros(2)}, [{"w": torch.zeros(2)}])
    sides = ScriptedSides(
        {
            upstream.variants: Returning({"sum": object(), "dwa": object()}),
            upstream.trace_main: Returning(
                upstream.Trace(epochs=[(e, 200) for e in range(200)]),
            ),
            upstream.upstream_lockstep: Returning(lockstep),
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
    captured = capture_reference.capture(
        tmp_path / "root",
        tmp_path / "scratch",
        sides=sides,
    )
    assert captured.record.keys() == {"theirs", "settings/x"}
    assert captured.sites == {}
    assert captured.report == [
        "full size differs",
        "theirs: 2/2 differ",
        "lockstep/sum/1: w: 2/2 differ",
        "lockstep/dwa/1: w: 2/2 differ",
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
    record = {"x": torch.zeros(2), "settings/a": torch.ones(2)}
    stand_in = Returning(vision_reference.Captured(record=record, sites={}, report=[]))
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/a"}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
