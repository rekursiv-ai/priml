#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the cv-classification-loss script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``cv-classification-loss`` script and each
baseline's edit of it from a clone of the benchmark, runs the port on the same
inputs under the same pins, and compares with exact equality: every loss on
fixed logits with its gradient, and per loss two updates of the shallowest
network, their losses, logits and probes, what the loss was told, and every
parameter after each. At the ``vgg16bn-cifar100`` and ``mobilenetv2-fmnist``
settings it also compares each loss's fork: the loss and its gradient at the
setting's class count, two updates of the setting's shallowest network with
every parameter after each, the full network's initial state, forwards and
draws, and the Fashion-MNIST loaders' every pixel. Any mismatch is
printed and the exit code is 1; otherwise the values the default test replays
are written under ``--out``.
The network, data, schedule and optimizer are the shared recipe's, proven by
the vision package's capture.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.classification_loss import reference, upstream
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
      scratch: Directory the edited scripts go to.
      sides: Runs each step of either side.

    Returns:
      captured: The script's values, keyed as the port's are.

    """
    scripts = sides(upstream.variants, root, scratch)
    with vision_upstream.hidden_accelerators():
        trace = sides(vision_upstream.trace_main, scripts["cross_entropy"])
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name, trace)
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, scripts, lockstep)
        losses = sides(
            upstream.upstream_setting_losses,
            scripts,
            reference.SETTING_LOSSES,
        )
        # Every setting's script runs the same SGD flags, so the resnet56
        # trace's optimizer settings are each setting's.
        setting_lockstep = {
            f"{setting}/{name}": sides(
                upstream.upstream_lockstep,
                script,
                name,
                trace,
                arch=vision_reference.SETTINGS[setting].arch,
                prefix=f"settings/{setting}/",
            )
            for setting in reference.SETTING_LOSSES
            for name, script in scripts.items()
        }
    for values, _ in setting_lockstep.values():
        losses |= values
    report = mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += mismatches(losses, sides(reference.settings_port_record))
    report += capture_reference.compare_lockstep(
        setting_lockstep,
        run=functools.partial(sides, reference.setting_lockstep_record),
    )
    settings, settings_report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTING_LOSSES,
        scratch,
        pristine="cross_entropy",
        sides=sides,
    )
    report += settings_report
    return vision_reference.Captured(
        record=record | losses | settings,
        sites={},
        report=report,
    )


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
