"""Tests for the ``security-backdoor-defense`` capture, against a stand-in clone."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import functools

import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.tl.backdoor_defense import reference, upstream
from priml.baselines.mlsbench.tl.backdoor_defense.scripts import capture_reference
from priml.testing.golden import read_tensors, rng_fingerprint


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
    from priml.baselines.mlsbench.dl.vision.upstream import Batches


def stand_in_lockstep(
    name: str = "pristine",
    *,
    states: list[dict[str, Tensor]] | None = None,
) -> dict[str, Tensor]:
    """Stand in for the port's lockstep: a one-tensor state per update."""
    assert states is not None
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"lockstep/{name}/loss": torch.ones(2)}


def poisoned(trace: object, setting: str) -> dict[str, Tensor]:
    """Stand in for a run's record: its first of two images carries the backdoor."""
    del trace
    return {"main/x": torch.zeros(2), f"main/{setting}/is_poison": torch.tensor([1, 0])}


def tied_filters() -> dict[str, Tensor]:
    """Return filters whose cut ties a poisoned image with a clean one, kept second."""
    return {
        key: value
        for name in reference.VARIANTS
        for key, value in (
            (f"filter/{name}/scores", torch.ones(2)),
            (f"filter/{name}/kept", torch.tensor([1])),
        )
    }


def shared_values() -> dict[str, Tensor]:
    """Return the stand-in runs' values that both sides agree on."""
    return dict.fromkeys(
        (
            "tiny/x",
            "settings/x/state",
            "decode/x",
            "poison/x",
            "trigger/x",
            "defense/x",
            "lockstep/x/loss",
        ),
        torch.zeros(2),
    ) | {
        f"main/{setting}/is_poison": torch.tensor([1, 0])
        for setting in reference.SETTINGS
    }


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each trace named by its run."""
    zero = torch.zeros(2)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.variants: Returning({"pristine": "p", "spectral": "s"}),
            upstream.trace_driver: "{} at {}".format,
            upstream.filter_record: Returning(tied_filters()),
            upstream.filter_inputs: Returning({"inputs/x": zero}),
            upstream.main_record: poisoned,
            upstream.tiny_record: Returning({"tiny/x": zero}),
            upstream.setting_record: Returning(
                (torch.nn.Sequential(), torch.arange(2), {"settings/x/state": zero}),
            ),
            upstream.poisoned_batches: Returning(([[batch]], [[batch]])),
            reference.decode_record: Returning({"decode/x": zero}),
            reference.loader_batches: Returning(([[moved]], [[batch]])),
            upstream.poison_record: Returning({"poison/x": zero}),
            upstream.trigger_record: Returning({"trigger/x": zero}),
            upstream.defense_record: Returning({"defense/x": zero}),
            upstream.lockstep: Returning(
                ({"lockstep/x/loss": zero}, [{"w": zero}] * vision_reference.STEPS),
            ),
            upstream.upstream_sites: Returning(
                dict.fromkeys(capture_reference.REQUIRED_UPSTREAM[1:], 1),
            ),
            reference.draw_sites: Returning(
                dict.fromkeys(capture_reference.REQUIRED_PORT, 1),
            ),
            reference.port_record: Returning(
                {"main/x": torch.ones(2), **shared_values()},
            ),
            reference.filter_record: Returning(tied_filters()),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.full_step: Returning(
                SimpleNamespace(model=torch.nn.Linear(2, 3)),
            ),
        },
    )


def test_capture_records_every_run_of_its_own_script_and_setting(
    tmp_path: Path,
) -> None:
    sides = scripted_sides().replacing(
        {
            upstream.filter_record: filtered,
            upstream.filter_inputs: Keyed("inputs"),
            upstream.main_record: traced,
            upstream.tiny_record: Keyed("tiny"),
            upstream.setting_record: setting_run,
            upstream.poisoned_batches: functools.partial(keyed_passes, "batch"),
            reference.decode_record: decoded,
            upstream.poison_record: Keyed("poison"),
            upstream.trigger_record: Keyed("trigger"),
            upstream.defense_record: defended,
            upstream.lockstep: lockstep_run,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    first = f"p at {reference.FIRST}"
    assert captured.record.keys() == {
        *tied_filters(),
        *(f"main/{setting}/is_poison" for setting in reference.SETTINGS),
        *("main/x", "poison/p", "trigger/p", "defense/p/s"),
        *(f"filter/{first}/s at {reference.FIRST}", f"inputs/{first}"),
        f"lockstep/p/{first}",
        *(f"trace/p at {setting}/{setting}" for setting in reference.SETTINGS),
        *(f"{run}/p/{s}" for run in ("tiny", "network") for s in reference.SETTINGS),
        *(f"decode/{setting}/batch/p/{setting}" for setting in reference.SETTINGS),
    }


def filtered(traces: dict[str, str]) -> dict[str, Tensor]:
    """Stand in for the filters: tied cuts, and a value named by the traces."""
    return tied_filters() | Keyed("filter")(*traces.values())


def traced(trace: str, setting: str) -> dict[str, Tensor]:
    """Stand in for a run's record: a poisoned image, and a value named by the run."""
    return poisoned(trace, setting) | Keyed("trace")(trace, setting)


def setting_run(
    script: str,
    setting: str,
) -> tuple[torch.nn.Module, Tensor, dict[str, Tensor]]:
    """Stand in for a setting's networks: no state, and a value named by the run."""
    return torch.nn.Sequential(), torch.arange(2), Keyed("network")(script, setting)


def keyed_passes(name: str, *inputs: object) -> tuple[Batches, Batches]:
    """Stand in for loaders: one training batch named by their inputs."""
    return [[Keyed(name)(*inputs)]], [[]]


def decoded(setting: str, passes: tuple[Batches, Batches]) -> dict[str, Tensor]:
    """Stand in for the decoder: a value named by the setting and the batch."""
    return Keyed("decode")(setting, *passes[0][0][0])


def defended(scripts: dict[str, str]) -> dict[str, Tensor]:
    """Stand in for the defenses' scores: one value, named by every script."""
    return Keyed("defense")(*scripts.values())


def lockstep_run(script: str, trace: str) -> tuple[dict[str, Tensor], list[object]]:
    """Stand in for the driver's lockstep: a value named by the run, and no states."""
    return Keyed("lockstep")(script, trace), []


def test_capture_runs_both_sides_in_the_directories_it_is_given(tmp_path: Path) -> None:
    root, scratch = tmp_path / "root", tmp_path / "scratch"
    sides = scripted_sides().replacing(
        {
            upstream.variants: directory_scripts,
            upstream.poisoned_batches: functools.partial(keyed_passes, "theirs"),
            upstream.upstream_sites: named_site,
            reference.loader_batches: functools.partial(keyed_passes, "ours"),
            reference.port_record: Keyed("port"),
            reference.filter_record: Keyed("refiltered"),
            reference.draw_sites: named_site,
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    script = f"p of {root} in {scratch}"
    assert captured.sites == {"reference": {script: 1}, "port": {str(scratch): 1}}
    assert f"unexpected port/{scratch}" in captured.report
    for setting in reference.SETTINGS:
        loader = f"loader/{setting}/loader/train/0"
        assert f"{loader}: missing 0/theirs/{script}/{setting}" in captured.report
        assert f"{loader}: unexpected 0/ours/{setting}/{scratch}" in captured.report


def directory_scripts(root: Path, scratch: Path) -> dict[str, str]:
    """Stand in for the drivers: the pristine one, named by its directories."""
    return {"pristine": f"p of {root} in {scratch}"}


def named_site(name: object) -> dict[str, int]:
    """Stand in for a count of draws: one call site, named by the input."""
    return {str(name): 1}


def test_the_port_filters_on_the_drivers_own_inputs(tmp_path: Path) -> None:
    sides = scripted_sides().replacing({reference.filter_record: refiltered})
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert "unexpected refiltered/inputs/x" in captured.report


def refiltered(inputs: dict[str, Tensor]) -> dict[str, Tensor]:
    """Stand in for the port's filters: a value named by the inputs."""
    return Keyed("refiltered")(*inputs)


def test_each_setting_is_compared_with_its_own_full_network() -> None:
    steps = {
        spec.factory: SimpleNamespace(
            model=torch.nn.Sequential(*(torch.nn.PReLU() for _ in range(3 + index))),
        )
        for index, spec in enumerate(reference.SETTINGS.values())
    }
    sides = ScriptedSides({vision_reference.full_step: steps.__getitem__})
    for index, setting in enumerate(reference.SETTINGS):
        report = capture_reference.compare_network(
            torch.nn.Linear(4, 5),
            rng_fingerprint(),
            setting,
            sides=sides,
        )
        line = f"settings/{setting}/state: state: {3 + index} tensors against 2"
        assert line in report


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert set(captured.record) == {
        "main/x",
        "inputs/x",
        *tied_filters(),
        *shared_values(),
    }
    assert captured.sites == {
        "reference": dict.fromkeys(capture_reference.REQUIRED_UPSTREAM[1:], 1),
        "port": dict.fromkeys(capture_reference.REQUIRED_PORT, 1),
    }
    assert captured.report == [
        *(
            line
            for setting in reference.SETTINGS
            for line in (
                f"settings/{setting}/state: state: 2 tensors against 0",
                f"settings/{setting}/full/draws: torch.int64[8] vs torch.int64[2]",
                f"loader/{setting}/loader/train/0: 0/media: 2/2 differ",
            )
        ),
        "main/x: 2/2 differ",
        *(f"lockstep/pristine/{step}: w: 2/2 differ" for step in (1, 2)),
        "reference: random call site uniform_@nn/init.py was never reached",
        *(
            f"filter/{name}: a poisoned image is tied at the cut"
            for name in reference.VARIANTS
        ),
    ]


def test_the_networks_records_are_split_into_their_own_golden(tmp_path: Path) -> None:
    record = {
        "settings/x/train": torch.zeros(2),
        "tiny/x/features": torch.ones(3),
        "poison/x/indices": torch.arange(3),
    }
    capture_reference.write_goldens(
        tmp_path,
        vision_reference.Captured(
            record=record,
            sites={"port": {"a@b.py:c": 2}},
            report=[],
        ),
    )
    assert read_tensors(tmp_path / "reference.pt").keys() == {"poison/x/indices"}
    assert read_tensors(tmp_path / "reference_networks.pt").keys() == {
        "settings/x/train",
        "tiny/x/features",
    }
    assert (tmp_path / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({capture_reference.capture: captured_from})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    assert read_tensors(out / "reference.pt").keys() == {f"poison/{root}/True"}
    assert read_tensors(out / "reference_networks.pt").keys() == {"tiny/x"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def captured_from(
    root: Path,
    scratch: Path,
    *,
    sides: CaptureSides,
) -> vision_reference.Captured:
    """Stand in for the capture: a value named by the root and if scratch exists."""
    del sides
    return vision_reference.Captured(
        record=Keyed("poison")(root, scratch.is_dir()) | {"tiny/x": torch.ones(2)},
        sites={"port": {"a@b.py:c": 2}},
        report=[],
    )


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
