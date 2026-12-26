"""Tests for the ``dl-lr-schedule`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and two of its baselines'
schedules are not the real ones, so a capture of it must name those and
nothing it shares with the port: the pristine constant schedule, the real
cosine expression and the optimizer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from priml.baselines.mlsbench.dl.lr_schedule import reference, upstream
from priml.baselines.mlsbench.dl.lr_schedule.scripts import capture_reference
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
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def script_lockstep(
    script: object,
    name: str,
    trace: object,
    *,
    setting: str = "",
) -> vision_upstream.Lockstep:
    """Stand in for the script's lockstep: a loss keyed by the setting, zero states."""
    del script, trace
    loss = {f"settings/{setting}/{name}/loss": torch.zeros(2)}
    return loss, [{"w": torch.zeros(2)}] * vision_reference.STEPS


def stand_in_settings(
    *args: object,
    pristine: str,
    sides: object,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for the settings' comparison, naming the script it takes as pristine."""
    del args, sides
    key = f"settings/s/{pristine}"
    return {f"{key}/train": torch.zeros(2)}, [f"{key}/state: differs"]


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    losses = {
        f"settings/{setting}/{name}/loss": torch.zeros(2)
        for setting in reference.SETTING_SCHEDULES
        for name in reference.SCHEDULES
    }
    trace = vision_upstream.MainTrace()
    trace.draws = torch.zeros(8)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    sides = ScriptedSides(
        {
            upstream.variants: Returning(dict.fromkeys(reference.SCHEDULES, object())),
            vision_upstream.trace_main: Returning(trace),
            upstream.upstream_lockstep: script_lockstep,
            upstream.upstream_record: Returning({"schedule/x": torch.zeros(2)}),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            upstream.upstream_setting_schedules: Returning(
                {"settings/s/schedule/x": torch.zeros(2)},
            ),
            reference.port_record: Returning(
                {"schedule/x": torch.ones(2), "draws/exp000": torch.zeros(8)},
            ),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
            reference.settings_port_record: Returning(
                losses | {"settings/s/schedule/x": torch.ones(2)},
            ),
            reference.setting_lockstep_record: stand_in_lockstep,
            vision_capture_reference.compare_task_settings: stand_in_settings,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert captured.sites == {}
    assert set(captured.record) == {
        "schedule/x",
        "draws/exp000",
        "settings/s/schedule/x",
        "settings/s/constant/train",
        *losses,
    }
    assert captured.report == [
        "state: 1 tensors against 2",
        "schedule/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.SCHEDULES
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/schedule/x: 2/2 differ",
        *(
            f"lockstep/{setting}/{name}/{step}: w: 2/2 differ"
            for setting in reference.SETTING_SCHEDULES
            for name in reference.SCHEDULES
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "settings/s/constant/state: differs",
    ]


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
