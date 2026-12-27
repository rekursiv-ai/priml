"""Tests for the ``cv-pooling-aggregation`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines' pools are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the pristine pool, the schedule and the optimizer.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch

from priml.baselines.mlsbench.dl.pooling import reference, upstream
from priml.baselines.mlsbench.dl.pooling.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference_test import (
    after_writing,
    edited_scripts,
    network_differs,
    port_losses,
    port_record,
    port_updates,
    reference_passes,
    run_main,
    script_record,
    script_updates,
    task_settings,
    traced,
    write_script,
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


def zero_lockstep(
    script: object,
    name: str,
    trace: object,
    *,
    arch: str = "",
    prefix: str = "",
) -> vision_upstream.Lockstep:
    """Stand in for a script's lockstep: a zero state per update, a loss."""
    del script, trace, arch
    states = [{"w": torch.zeros(2)} for _ in range(vision_reference.STEPS)]
    return {f"{prefix}lockstep/{name}/loss": torch.zeros(2)}, states


def setting_losses() -> list[str]:
    """Return the key of each setting fork's lockstep loss."""
    return [
        f"settings/{setting}/lockstep/{name}/loss"
        for setting in reference.SETTING_POOLS
        for name in reference.POOLS
    ]


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its pool."""
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.variants: Returning({name: name for name in reference.POOLS}),
            vision_upstream.trace_main: "trace of {}".format,
            upstream.upstream_lockstep: zero_lockstep,
            upstream.upstream_record: Returning({"pool/x": torch.zeros(2)}),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning({"pool/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            reference.settings_lockstep_record: Returning(
                dict.fromkeys(setting_losses(), torch.ones(2)),
            ),
            reference.setting_lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
            vision_capture_reference.compare_task_settings: Returning(
                (
                    {"settings/s/x/train": torch.zeros(2)},
                    ["settings/s/x/state: differs"],
                ),
            ),
        },
    )


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert captured.sites == {}
    assert set(captured.record) == {"pool/x", *setting_losses(), "settings/s/x/train"}
    assert captured.report == [
        "state: 1 tensors against 2",
        "pool/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.POOLS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        *(f"{loss}: 2/2 differ" for loss in sorted(setting_losses())),
        *(
            f"lockstep/{setting}/{name}/{step}: w: 2/2 differ"
            for setting in reference.SETTING_POOLS
            for name in reference.POOLS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/x/state: differs",
    ]


def pool_updates(
    script: object,
    name: str,
    trace: vision_upstream.MainTrace,
    *,
    arch: str = "resnet56",
    prefix: str = "",
) -> vision_upstream.Lockstep:
    """Stand in for a pool's lockstep, keyed under ``prefix`` and its name."""
    key = f"{prefix}lockstep/{name}/"
    return script_updates(script, name, trace, arch=arch, prefix=key)


def test_a_capture_of_scripts_equal_to_the_port_reports_nothing(tmp_path: Path) -> None:
    forks = [f"{s}/{n}" for s, names in reference.SETTING_POOLS.items() for n in names]
    sides = ScriptedSides(
        {
            upstream.variants: partial(edited_scripts, names=reference.POOLS),
            vision_upstream.trace_main: traced,
            upstream.upstream_lockstep: pool_updates,
            upstream.upstream_record: script_record,
            vision_upstream.upstream_batches: reference_passes,
            vision_capture_reference.compare_full_size: partial(
                network_differs,
                port="avg",
            ),
            reference.port_record: Returning(port_record(reference.POOLS)),
            reference.lockstep_record: port_updates,
            reference.settings_lockstep_record: Returning(port_losses(forks)),
            reference.setting_lockstep_record: port_updates,
            vision_reference.loader_batches: partial(
                after_writing,
                value=reference_passes("avg"),
            ),
            vision_capture_reference.compare_task_settings: task_settings,
        },
    )
    captured = capture_reference.capture(write_script(tmp_path), tmp_path, sides=sides)
    assert captured.report == []
    loader = reference_passes("avg")[0][0][0]["label"]
    assert torch.equal(captured.record["settings/loader"], loader)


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
