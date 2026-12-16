"""Tests for the ``security-backdoor-defense`` capture, against a stand-in clone."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.tl.backdoor_defense import reference, upstream
from priml.baselines.mlsbench.tl.backdoor_defense.scripts import capture_reference
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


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


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    zero = torch.zeros(2)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    # Both images score alike and the second is kept, so every filter's cut ties
    # a poisoned image with a clean one.
    filters = {
        key: value
        for name in reference.VARIANTS
        for key, value in (
            (f"filter/{name}/scores", torch.ones(2)),
            (f"filter/{name}/kept", torch.tensor([1])),
        )
    }
    shared = dict.fromkeys(
        (
            "tiny/x",
            "settings/x/state",
            "decode/x",
            "poison/x",
            "trigger/x",
            "defense/x",
            "lockstep/x/loss",
        ),
        zero,
    ) | {
        f"main/{setting}/is_poison": torch.tensor([1, 0])
        for setting in reference.SETTINGS
    }
    sides = ScriptedSides(
        {
            upstream.variants: Returning({"pristine": "p", "spectral": "s"}),
            upstream.trace_driver: Returning("trace"),
            upstream.filter_record: Returning(filters),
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
            reference.port_record: Returning({"main/x": torch.ones(2), **shared}),
            reference.filter_record: Returning(filters),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.full_step: Returning(
                SimpleNamespace(model=torch.nn.Linear(2, 3)),
            ),
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert set(captured.record) == {"main/x", "inputs/x", *filters, *shared}
    assert captured.sites["port"] == dict.fromkeys(capture_reference.REQUIRED_PORT, 1)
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
    record = {"poison/x": torch.zeros(2), "tiny/x": torch.ones(2)}
    sites = {"port": {"a@b.py:c": 2}}
    captured = vision_reference.Captured(record=record, sites=sites, report=[])
    stand_in = Returning(captured)
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"poison/x"}
    assert read_tensors(out / "reference_networks.pt").keys() == {"tiny/x"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
