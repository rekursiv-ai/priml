#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the cv-pooling-aggregation script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``cv-pooling-aggregation`` script and each
baseline's edit of it from a clone of the benchmark, runs the port on the same
inputs under the same pins, and compares with exact equality: every pool on
fixed features with its gradients, the learning rate of all 200 epochs, the
optimizer, the reported accuracy, ResNet-56's initial state and forward, where
the generator stands after building it with each pool, every pixel the loaders
produce, and every parameter after each update of a short run per pool. At
the ``vgg16bn-cifar100`` and ``mobilenetv2-fmnist`` settings it compares each
pool's fork: two updates of the setting's shallowest network with every
parameter after each, the full network's initial state and draws, the
shallowest network's forwards through the pool, and the Fashion-MNIST loaders' every pixel. Any
mismatch is
printed and the exit code is 1; otherwise the values the default
test replays are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.pooling import reference, upstream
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

    from torch import Tensor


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
            name: sides(upstream.upstream_lockstep, script, name, traces["avg"])
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, scripts, traces, lockstep)
        batches = sides(vision_upstream.upstream_batches, scripts["avg"])
        report = sides(
            capture_reference.compare_full_size,
            scripts["avg"],
            traces["avg"],
        )
        # Every setting's script runs the same SGD flags, so the resnet56
        # trace's optimizer settings are each setting's.
        setting_lockstep = {
            f"{setting}/{name}": sides(
                upstream.upstream_lockstep,
                script,
                name,
                traces["avg"],
                arch=vision_reference.SETTINGS[setting].arch,
                prefix=f"settings/{setting}/",
            )
            for setting in reference.SETTING_POOLS
            for name, script in scripts.items()
        }
    report += mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    lockstep_values: dict[str, Tensor] = {}
    for values, _ in setting_lockstep.values():
        lockstep_values |= values
    report += mismatches(lockstep_values, sides(reference.settings_lockstep_record))
    report += capture_reference.compare_lockstep(
        setting_lockstep,
        run=functools.partial(sides, reference.setting_lockstep_record),
    )
    record |= lockstep_values
    report += capture_reference.compare_loaders(
        batches,
        sides(vision_reference.loader_batches, scratch),
    )
    settings, settings_report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTING_POOLS,
        scratch,
        pristine="avg",
        sides=sides,
    )
    report += settings_report
    return vision_reference.Captured(record=record | settings, sites={}, report=report)


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
