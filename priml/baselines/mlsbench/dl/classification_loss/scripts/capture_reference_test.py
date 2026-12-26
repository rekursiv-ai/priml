"""Tests for the ``cv-classification-loss`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its focal and PolyLoss edits
are not the real ones, so a capture of it must name those and nothing it shares
with the port: cross-entropy and label smoothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import torch

from priml.baselines.mlsbench.dl.classification_loss import reference, upstream
from priml.baselines.mlsbench.dl.classification_loss.scripts import capture_reference
from priml.baselines.mlsbench.dl.classification_loss.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.golden import mismatches, read_tensors


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"

STAND_IN_LOSSES: Final = {
    "loss/focal/value",
    "loss/focal/grad",
    "loss/poly/value",
    "loss/poly/grad",
}
"""The loss values the stand-in's edits, not the real ones, get wrong."""


def clone(tmp_path: Path) -> tuple[Path, Path]:
    """Write the stand-in clone; return its root and an empty scratch directory."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return root, scratch


def test_the_stand_in_shares_cross_entropy_and_label_smoothing(tmp_path: Path) -> None:
    record = upstream.upstream_record(upstream.variants(*clone(tmp_path)), {})
    port = reference.loss_record()
    assert record.keys() == port.keys()
    shared = ("loss/cross_entropy/", "loss/label_smoothing/")
    assert (
        mismatches(
            {k: v for k, v in record.items() if k.startswith(shared)},
            {k: v for k, v in port.items() if k.startswith(shared)},
        )
        == []
    )
    report = mismatches(record, port)
    assert {line.split(":")[0] for line in report} == STAND_IN_LOSSES


def port_lockstep(
    name: str,
    *,
    states: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update."""
    if states is not None:
        states += [{"w": torch.zeros(2)}] * vision_reference.STEPS
    return {name: torch.zeros(2)}


def resnet_lockstep(
    script: vision_upstream.Upstream,
    name: str,
    trace: vision_upstream.MainTrace,
    *,
    arch: str = "resnet56",
    prefix: str = "",
) -> vision_upstream.Lockstep:
    """Run the script's lockstep on its ResNet, the stand-in's only network.

    A setting's record also names the network asked for; ``tiny_model``'s own
    tests cover building it.
    """
    record, states = upstream.upstream_lockstep(script, name, trace, prefix=prefix)
    if prefix:
        record[f"{prefix}lockstep/{name}/{arch}"] = torch.zeros(2)
    return record, states


def stand_in_settings(
    *args: object,
    pristine: str,
    sides: object,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Stand in for the settings' comparison, naming the script it takes as pristine."""
    del args, sides
    key = f"settings/{pristine}"
    return {f"{key}/draws": torch.zeros(2)}, [f"{key}/state: differs"]


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """The port-side runs are tested elsewhere; here they are stand-ins, to test the glue."""
    stored = read_tensors(_DATA / "reference.pt")
    sides = ScriptedSides(
        {
            reference.port_record: Returning(stored),
            reference.lockstep_record: port_lockstep,
            reference.settings_port_record: Returning(dict[str, torch.Tensor]()),
            reference.setting_lockstep_record: port_lockstep,
            upstream.upstream_lockstep: resnet_lockstep,
            vision_capture_reference.compare_task_settings: stand_in_settings,
        },
    )
    root, scratch = clone(tmp_path)
    captured = capture_reference.capture(root, scratch, sides=sides)
    setting_records = {
        f"settings/{setting}/{kind}/{name}/{field}"
        for setting in reference.SETTING_LOSSES
        for name in reference.LOSSES
        for kind, field in (
            ("loss", "value"),
            ("loss", "grad"),
            ("lockstep", "loss"),
            ("lockstep", "logits"),
            ("lockstep", "probe"),
            ("lockstep", "context"),
            ("lockstep", vision_reference.SETTINGS[setting].arch),
        )
    }
    assert captured.record.keys() == (
        stored.keys() | setting_records | {"settings/cross_entropy/draws"}
    )
    assert captured.sites == {}
    keys = {line.split(":")[0] for line in captured.report}
    assert {key for key in keys if key.startswith("loss/")} == STAND_IN_LOSSES
    assert "lockstep/cross_entropy/logits" in keys
    assert "lockstep/poly/1" in keys
    assert "lockstep/vgg16bn-cifar100/poly/1" in keys
    assert "settings/cross_entropy/state" in keys


def test_a_lockstep_run_that_matches_reports_nothing_and_one_that_drifts_is_named() -> (
    None
):
    ours: list[dict[str, torch.Tensor]] = []
    reference.lockstep_record("cross_entropy", states=ours)
    run = reference.lockstep_record
    record: dict[str, torch.Tensor] = {}
    lockstep = {"cross_entropy": (record, ours)}
    assert vision_capture_reference.compare_lockstep(lockstep, run=run) == []
    drifted = [dict(state) for state in ours]
    weight = drifted[1]["stem.weight"].clone()
    weight.view(-1)[0] = torch.nextafter(weight.view(-1)[0], torch.tensor(torch.inf))
    drifted[1]["stem.weight"] = weight
    assert vision_capture_reference.compare_lockstep(
        {"cross_entropy": ({}, drifted)},
        run=run,
    ) == ["lockstep/cross_entropy/2: stem.weight: 1/108 differ"]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({capture_reference.capture: captured_root})
    out = tmp_path / "out"
    argv = ["--root", str(tmp_path / "clone"), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    assert read_tensors(out / "reference.pt").keys() == {"clone"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/clone"}


def captured_root(
    root: Path,
    scratch: Path,
    *,
    sides: object,
) -> vision_reference.Captured:
    """Stand in for the capture: a value and a setting's, both keyed by the root."""
    del scratch, sides
    record = {root.name: torch.zeros(2), f"settings/{root.name}": torch.ones(2)}
    return vision_reference.Captured(record=record, sites={}, report=[])


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
