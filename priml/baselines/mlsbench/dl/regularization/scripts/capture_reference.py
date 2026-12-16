#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the dl-regularization script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``dl-regularization`` script and each baseline's
edit of it from a clone of the benchmark, runs the port on the same inputs
under the same pins, and compares with exact equality: each regularizer's value
and gradients on a probe network, the setting's batch size, the rate of all 200
epochs, the optimizer, ResNet-56's initial state and forward, where the
generator stands after building it, every pixel the loaders produce, and every
parameter after each update of a short run per regularizer. ``main`` is traced
with the arguments of the setting's launch script. At the ``vgg16bn-cifar100``
and ``mobilenetv2-fmnist`` settings, ``main`` is traced once with each
setting's launch script and compared: the full network's initial state,
forwards and draws against each regularizer's fork, the rates (VGG's warmup
included), optimizer and batch size, each regularizer's value and gradients
on the setting's shallowest network, two updates of that network per
regularizer, and every Fashion-MNIST loader pixel. Any mismatch is printed and
the exit code is 1; otherwise the values the default test replays are written
under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import dataclasses
import functools

from priml.baselines.mlsbench.dl.regularization import reference, upstream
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

    from priml.baselines.mlsbench.dl.vision.upstream import Lockstep, Upstream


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
        write=write_goldens,
    )


def write_goldens(out: Path, captured: vision_reference.Captured) -> None:
    """Write the values as ``write_split`` does, but no setting's parameter gradients.

    Args:
      out: The ``testdata`` directory.
      captured: The result of :func:`capture`.

    """
    capture_reference.write_split(
        out,
        dataclasses.replace(
            captured,
            record={
                k: v
                for k, v in captured.record.items()
                # The script hardcodes 512- and 1280-wide layers that even the
                # shallowest network keeps; their gradients are compared in
                # ``capture`` and would fill the golden a thousand times over.
                if not (k.startswith("settings/") and k.endswith("/parameters_grad"))
            },
        ),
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
    raises = sides(upstream.pristine_raises, root)
    report = [] if raises else ["pristine: does not raise"]
    scripts = sides(upstream.variants, root, scratch)
    argv = sides(upstream.setting_argv, root)
    with vision_upstream.hidden_accelerators():
        trace = sides(upstream.trace_setting, scripts["zero"], argv)
        short = sides(
            upstream.trace_setting,
            scripts["zero"],
            upstream.with_epochs(argv, vision_reference.EPOCHS),
        )
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name, short)
            for name, script in scripts.items()
        }
        record = sides(
            upstream.upstream_record,
            trace,
            sides(upstream.upstream_regularizers, scripts),
            lockstep,
        )
        record["setting/batch_size"] = sides(reference.setting_batch_size, argv)
        batches = sides(vision_upstream.upstream_batches, scripts["zero"])
        report += capture_reference.compare_wiring(trace)
        report += sides(capture_reference.compare_full_size, scripts["zero"], trace)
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
        capture_settings,
        root,
        scripts,
        scratch,
        sides=sides,
    )
    return vision_reference.Captured(
        record=record | settings,
        sites={},
        report=report + settings_report,
    )


def capture_settings(
    root: Path,
    scripts: dict[str, Upstream],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Compare every regularizer at the task's other settings with its script.

    ``main`` is traced once per setting, with its launch arguments: what it
    builds before the first epoch does not depend on the regularizer, so one
    trace's network is every variant's.

    Args:
      root: Clone of the benchmark, for the settings' launch scripts.
      scripts: Each variant's script, keyed as :func:`upstream.variants`.
      scratch: Directory the Fashion-MNIST loader split goes to.
      sides: Runs each step of either side.

    Returns:
      record: The scripts' values, keyed as :func:`reference.settings_record`
        and the vision ``task_settings_record``; :func:`main` stores all but
        the parameter gradients.
      report: One line per mismatch.

    """
    record: dict[str, Tensor] = {}
    report: list[str] = []
    lockstep: dict[str, Lockstep] = {}
    pristine = scripts["zero"]
    with vision_upstream.hidden_accelerators():
        for setting, variants in reference.SETTING_REGULARIZERS.items():
            spec = vision_reference.SETTINGS[setting]
            argv = sides(upstream.setting_argv, root, upstream.SETTING_SCRIPTS[setting])
            trace = sides(upstream.trace_setting, pristine, argv, classes=spec.classes)
            report += [
                f"settings/{setting}/{line}"
                for line in capture_reference.compare_wiring(
                    trace,
                    classes=spec.classes,
                )
            ]
            record |= sides(upstream.upstream_setting_recipe, trace, setting, argv)
            forward = sides(
                vision_upstream.tiny_setting_record,
                pristine,
                spec.arch,
                setting,
            )
            for name, factory in variants.items():
                key = f"{setting}/{name}"
                report += sides(
                    capture_reference.compare_setting,
                    trace,
                    setting,
                    factory,
                    key=key,
                    sides=sides,
                )
                record |= {
                    k.replace(f"settings/{setting}/", f"settings/{key}/"): v
                    for k, v in forward.items()
                }
            tiny = sides(upstream.tiny_network, pristine, spec.arch)
            report += [
                f"settings/{setting}/tiny/{line}"
                for line in capture_reference.compare_states(
                    tiny.state_dict(),
                    sides(reference.tiny_network, setting).state_dict(),
                )
            ]
            record |= sides(
                upstream.upstream_setting_regularizers,
                scripts,
                setting,
                tiny,
            )
            short = sides(
                upstream.trace_setting,
                pristine,
                upstream.with_epochs(argv, vision_reference.EPOCHS),
                classes=spec.classes,
            )
            for name, script in scripts.items():
                key = f"{setting}/{name}"
                lockstep[key] = sides(
                    upstream.upstream_lockstep,
                    script,
                    name,
                    short,
                    arch=spec.arch,
                    prefix=f"settings/{setting}/lockstep/{name}/",
                )
                record |= lockstep[key][0]
            if spec.dataset != "cifar100":
                batches = sides(
                    vision_upstream.upstream_batches,
                    pristine,
                    dataset=spec.dataset,
                )
                decoded = sides(
                    vision_reference.decode_batches,
                    batches[0],
                    config=spec.experiment().dataset,
                    source=spec.split()[0],
                )
                record |= {f"settings/{setting}/{k}": v for k, v in decoded.items()}
                report += [
                    f"settings/{setting}/{line}"
                    for line in capture_reference.compare_loaders(
                        batches,
                        sides(vision_reference.setting_batches, scratch, setting),
                    )
                ]
    port = sides(reference.settings_record) | sides(
        vision_reference.task_settings_record,
        reference.SETTING_REGULARIZERS,
        scratch,
    )
    report += mismatches(record, port)
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.setting_lockstep_record),
    )
    return record, report


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
