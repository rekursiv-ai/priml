#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the dl-lr-schedule script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``dl-lr-schedule`` script and each baseline's edit
of it from a clone of the benchmark, runs the port on the same inputs under the
same pins, and compares with exact equality: the rate of all 200 epochs of
every schedule, the optimizer, ResNet-56's initial state and forward, where
the generator stands after building it, every pixel the loaders produce, and
every parameter after each update of a short run per schedule. At the
``resnet20-cifar10`` and ``mobilenetv2-fmnist`` settings it compares each
schedule's fork: the rate of all 200 epochs as ``main`` sets it there, two
updates of the setting's shallowest network with every parameter after each,
the full network's initial state, forwards and draws, and the Fashion-MNIST
loaders' every pixel. Any mismatch is printed and the exit code is 1; otherwise the values the default test replays
are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.lr_schedule import reference, upstream
from priml.baselines.mlsbench.dl.lr_schedule.experiments import exp000
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import CaptureSides, RunSides
from priml.testing.golden import mismatches


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def main(argv: Sequence[str] | None = None, *, sides: CaptureSides) -> int:
    """Capture and compare; return the process exit code.

    Args:
      argv: The command-line arguments; the process's by default.
      sides: Runs the capture and each of its steps; :class:`RunSides` for real.

    Returns:
      code: As :func:`capture_reference.run`.

    """
    flags = cast(
        capture_reference.Flags,
        capture_reference.parser(__doc__).parse_args(argv),
    )
    return capture_reference.run(
        lambda scratch: sides(capture, flags.root, scratch, sides=sides),
        flags.out,
        write=capture_reference.write_split,
    )


def capture(
    root: Path,
    scratch: Path,
    *,
    sides: CaptureSides,
) -> vision_reference.Captured:
    """Run both sides and compare them.

    Args:
      root: Clone of the benchmark.
      scratch: Directory the edited scripts and the loader split go to.
      sides: Runs each step of either side.

    Returns:
      captured: The script's values, keyed as the port's are.

    """
    scripts = sides(upstream.variants, root, scratch)
    with vision_upstream.hidden_accelerators():
        traces = {
            name: sides(vision_upstream.trace_main, script)
            for name, script in scripts.items()
        }
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name, traces["constant"])
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, traces, lockstep)
        record["draws/exp000"] = traces["constant"].draws
        batches = sides(vision_upstream.upstream_batches, scripts["constant"])
        report = sides(
            capture_reference.compare_full_size,
            scripts["constant"],
            traces["constant"],
            exp000,
        )
        schedules = sides(
            upstream.upstream_setting_schedules,
            scripts,
            reference.SETTING_SCHEDULES,
        )
        setting_lockstep = {
            f"{setting}/{name}": sides(
                upstream.upstream_lockstep,
                script,
                name,
                traces["constant"],
                setting=setting,
            )
            for setting in reference.SETTING_SCHEDULES
            for name, script in scripts.items()
        }
    for values, _ in setting_lockstep.values():
        schedules |= values
    report += mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += capture_reference.compare_loaders(
        batches,
        sides(vision_reference.loader_batches, scratch),
    )
    report += mismatches(schedules, sides(reference.settings_port_record))
    report += capture_reference.compare_lockstep(
        setting_lockstep,
        run=functools.partial(sides, reference.setting_lockstep_record),
    )
    settings, settings_report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTING_SCHEDULES,
        scratch,
        pristine="constant",
        sides=sides,
    )
    report += settings_report
    return vision_reference.Captured(
        record=record | schedules | settings,
        sites={},
        report=report,
    )


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
