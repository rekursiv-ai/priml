#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the dl-activation-function script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``dl-activation-function`` script and each
baseline's edit of it from a clone of the benchmark, runs the port on the same
inputs under the same pins, and compares with exact equality: every activation
and its gradient on fixed inputs, the rate of all 200 epochs, the optimizer,
the initial state and forward of ResNet-20 (the setting's) and ResNet-56,
where the generator stands after building the network, every pixel the
CIFAR-10 loaders produce, and every parameter after each update of a short run
per activation. At the ``vgg16bn-cifar100`` and ``mobilenetv2-fmnist``
settings it compares, per activation, the full network's initial state and
where it leaves the generator, the shallowest network's forwards, and every pixel of each setting's
loaders. Any mismatch is printed and the exit code is 1; otherwise the
values the default test replays are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.activation import reference, upstream
from priml.baselines.mlsbench.dl.activation.experiments import exp000
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import CaptureSides, RunSides
from priml.testing.bfb import host_agnostic_numerics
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
    pristine = scripts["relu"]
    with vision_upstream.hidden_accelerators():
        trace = sides(upstream.trace_setting, pristine)
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name, trace)
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, scripts, trace, lockstep)
        batches = sides(
            vision_upstream.upstream_batches,
            pristine,
            dataset=upstream.DATASET,
        )
        report = sides(compare_setting, pristine, trace, sides=sides)
        report += sides(
            capture_reference.compare_full_size,
            pristine,
            sides(vision_upstream.trace_main, pristine),
        )
    report += mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += capture_reference.compare_loaders(
        batches,
        sides(
            vision_reference.dataset_batches,
            exp000().dataset,
            scratch,
            split=vision_reference.synthetic_split(),
        ),
    )
    settings, settings_report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTING_ACTIVATIONS,
        scratch,
        pristine="relu",
        sides=sides,
    )
    with vision_upstream.hidden_accelerators():
        setting_lockstep = sides(
            vision_upstream.setting_lockstep,
            upstream.upstream_lockstep,
            scripts,
            reference.SETTING_ACTIVATIONS,
            trace,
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


def compare_setting(
    script: vision_upstream.Upstream,
    trace: vision_upstream.MainTrace,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Compare ResNet-20's initial state and forward with the script's.

    Args:
      script: The pristine script.
      trace: Its ``main``'s initial state at the ``resnet20-cifar10`` setting.
      sides: Runs each step of either side.

    Returns:
      report: One line per tensor that differs.

    """
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        ours = sides(vision_reference.full_step, exp000).model
        theirs = script.ResNet(script.BasicBlock, [3, 3, 3], upstream.CLASSES)
        theirs.load_state_dict(trace.state)
        report = capture_reference.compare_states(trace.state, ours.state_dict())
        media = vision_reference.fixed_media(0)
        for mode in ("train", "eval"):
            ours.train(mode == "train")
            theirs.train(mode == "train")
            report += mismatches(
                {
                    f"setting/{mode}": vision_reference.model_logits(
                        theirs,
                        media,
                    ).detach(),
                },
                {
                    f"setting/{mode}": vision_reference.model_logits(
                        ours,
                        media,
                    ).detach(),
                },
            )
    return report


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
