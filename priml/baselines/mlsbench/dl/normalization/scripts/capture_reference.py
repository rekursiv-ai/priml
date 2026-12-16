#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the dl-normalization script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``dl-normalization`` script and each baseline's
edit of it from a clone of the benchmark, runs the port on the same inputs
under the same pins, and compares with exact equality: each normalization
layer's output and gradients on fixed features, ResNet-56's initial state and
forward with every normalization, where the generator stands after building
it, the rate of all 200 epochs, the optimizer, the reported accuracy, every
pixel the loaders produce, and every parameter after each update of a short
run per normalization. At the ``resnet110-cifar100`` and
``mobilenetv2-fmnist`` settings it compares, per normalization, the full
network's initial state and where it leaves the generator, the shallowest
network's forwards, and
every pixel of the Fashion-MNIST loaders. Any mismatch is printed and the exit code is 1;
otherwise the values the default test replays are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.normalization import reference, upstream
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
            name: sides(upstream.upstream_lockstep, script, name, traces["batch_norm"])
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, scripts, traces, lockstep)
        batches = sides(vision_upstream.upstream_batches, scripts["batch_norm"])
        report = [
            f"full/{name}: {line}"
            for name, factory in reference.NORMS.items()
            for line in sides(
                capture_reference.compare_full_size,
                scripts[name],
                traces[name],
                factory,
            )
        ]
    report += mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += capture_reference.compare_loaders(
        batches,
        sides(vision_reference.loader_batches, scratch),
    )
    settings, settings_report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTING_NORMS,
        scratch,
        pristine="batch_norm",
        sides=sides,
    )
    with vision_upstream.hidden_accelerators():
        setting_lockstep = sides(
            vision_upstream.setting_lockstep,
            upstream.upstream_lockstep,
            scripts,
            reference.SETTING_NORMS,
            traces["batch_norm"],
        )
    for values, _ in setting_lockstep.values():
        settings |= values
    settings_report += mismatches(
        {k: v for k, v in settings.items() if "/lockstep/" in k},
        sides(reference.settings_record),
    )
    settings_report += capture_reference.compare_lockstep(
        setting_lockstep,
        run=functools.partial(sides, reference.setting_lockstep_record),
    )
    return vision_reference.Captured(
        record=record | settings,
        sites={},
        report=report + settings_report,
    )


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
