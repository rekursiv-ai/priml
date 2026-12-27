"""Tests for the ``dl-normalization`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines' norms are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the schedule, the optimizer and the reported accuracy.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from torch import Tensor

import torch

from priml.baselines.mlsbench.dl.normalization import reference, upstream
from priml.baselines.mlsbench.dl.normalization.scripts import capture_reference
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
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its norm."""
    zero = {"w": torch.zeros(2)}
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.variants: Returning({name: name for name in reference.NORMS}),
            vision_upstream.trace_main: "trace of {}".format,
            upstream.upstream_lockstep: Returning(
                (dict[str, Tensor](), [zero] * vision_reference.STEPS),
            ),
            upstream.upstream_record: Returning({"norm/x": torch.zeros(2)}),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning({"norm/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
            vision_capture_reference.compare_task_settings: Returning(
                (
                    {"settings/s/x/train": torch.zeros(2)},
                    ["settings/s/x/state: differs"],
                ),
            ),
            vision_upstream.setting_lockstep: Returning(
                {"s/x": ({"settings/s/lockstep/x/loss": torch.zeros(2)}, [zero] * 2)},
            ),
            reference.settings_record: Returning(
                {"settings/s/lockstep/x/loss": torch.ones(2)},
            ),
            reference.setting_lockstep_record: stand_in_lockstep,
        },
    )


def norm_differs(
    script: object,
    trace: vision_upstream.MainTrace,
    factory: Callable[[], VisionTrainLoop],
) -> list[str]:
    """Stand in for the full-size comparison with the norm ``factory`` builds."""
    [port] = [name for name, norm in reference.NORMS.items() if norm is factory]
    return network_differs(script, trace, port=port)


def setting_updates(
    lockstep: Callable[..., object],
    scripts: dict[str, vision_upstream.Upstream],
    settings: Iterable[str],
    trace: vision_upstream.MainTrace,
) -> dict[str, vision_upstream.Lockstep]:
    """Run every setting's lockstep with the stand-in for the task's own."""
    stand_ins: dict[Callable[..., object], vision_upstream.TaskLockstep] = {
        upstream.upstream_lockstep: script_updates,
    }
    run = stand_ins[lockstep]
    return vision_upstream.setting_lockstep(run, scripts, settings, trace)


def test_a_capture_of_scripts_equal_to_the_port_reports_nothing(tmp_path: Path) -> None:
    setting_names = [
        f"{s}/{n}" for s, names in reference.SETTING_NORMS.items() for n in names
    ]
    sides = ScriptedSides(
        {
            upstream.variants: partial(edited_scripts, names=reference.NORMS),
            vision_upstream.trace_main: traced,
            upstream.upstream_lockstep: script_updates,
            upstream.upstream_record: script_record,
            vision_upstream.upstream_batches: reference_passes,
            vision_capture_reference.compare_full_size: norm_differs,
            reference.port_record: Returning(port_record(reference.NORMS)),
            reference.lockstep_record: port_updates,
            vision_reference.loader_batches: partial(
                after_writing,
                value=reference_passes("batch_norm"),
            ),
            vision_capture_reference.compare_task_settings: task_settings,
            vision_upstream.setting_lockstep: setting_updates,
            reference.settings_record: Returning(port_losses(setting_names)),
            reference.setting_lockstep_record: port_updates,
        },
    )
    captured = capture_reference.capture(write_script(tmp_path), tmp_path, sides=sides)
    assert captured.report == []
    loader = reference_passes("batch_norm")[0][0][0]["label"]
    assert torch.equal(captured.record["settings/loader"], loader)


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert captured.sites == {}
    assert set(captured.record) == {
        "norm/x",
        "settings/s/x/train",
        "settings/s/lockstep/x/loss",
    }
    assert captured.report == [
        *(f"full/{name}: state: 1 tensors against 2" for name in reference.NORMS),
        "norm/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.NORMS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/x/state: differs",
        "settings/s/lockstep/x/loss: 2/2 differ",
        *(f"lockstep/s/x/{step}: w: 2/2 differ" for step in (1, 2)),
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
