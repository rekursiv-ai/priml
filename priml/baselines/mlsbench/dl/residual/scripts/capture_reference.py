#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the dl-residual-connection script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``dl-residual-connection`` script and each
baseline's edit of it from a clone of the benchmark, runs the port on the same
inputs under the same pins, and compares with exact equality: every block alone
on fixed features, identity and projected, over four training forwards with
their gradients and random draws and one evaluation forward; the learning rate
of all 200 epochs, the optimizer and the reported accuracy; ResNet-56's initial
state and its training and evaluation forwards with every block; where the
generator stands after building each; every pixel the loaders produce; and
every parameter after each update of a short run per block. At the
``resnet20-cifar10`` and hidden ``resnet110-cifar100`` settings it compares,
per block, the full network's initial state, generator position and forwards,
each stochastic-depth block's position, the schedule and optimizer, and the
CIFAR-10 loaders' every pixel. Any mismatch is
printed and the exit code is 1; otherwise the values the default test replays
are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools

from priml.baselines.mlsbench.dl.residual import reference, upstream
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

    from torch import Tensor

    import torch
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")  # ~1050 ms.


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
            name: sides(upstream.upstream_lockstep, script, name, traces["basic"])
            for name, script in scripts.items()
        }
        record = sides(upstream.upstream_record, scripts, traces, lockstep)
        batches = sides(vision_upstream.upstream_batches, scripts["basic"])
        report = sides(
            capture_reference.compare_full_size,
            scripts["basic"],
            traces["basic"],
        )
        for name in upstream.EDITED:
            report += sides(
                compare_full_network,
                scripts[name],
                name,
                traces[name],
                sides=sides,
            )
        settings, settings_report = sides(
            capture_settings,
            scripts,
            scratch,
            sides=sides,
        )
    report += settings_report
    report += mismatches(settings, sides(reference.settings_record, scratch))
    report += mismatches(record, sides(reference.port_record))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += capture_reference.compare_loaders(
        batches,
        sides(vision_reference.loader_batches, scratch),
    )
    report += check_branches(record)
    return vision_reference.Captured(record=record | settings, sites={}, report=report)


def capture_settings(
    scripts: dict[str, vision_upstream.Upstream],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Run every variant's ``main`` at each other setting and compare its network.

    Args:
      scripts: Each variant of the script, keyed as :data:`reference.VARIANTS`.
      scratch: Directory the loader splits go to.
      sides: Runs each step of either side.

    Returns:
      record: The script's values, keyed as :func:`reference.settings_record`.
      report: One line per tensor that differs: the full initial state, the
        schedule and optimizer ``main`` used, and every loader pixel.

    """
    record, report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTINGS,
        scratch,
        pristine="basic",
        sides=sides,
    )
    for setting, variants in reference.SETTINGS.items():
        record[f"settings/{setting}/stochastic_depth/positions"] = sides(
            upstream.block_positions,
            scripts["stochastic_depth"],
            setting,
        )
        known = vision_reference.SETTINGS[setting]
        trace = sides(
            vision_upstream.trace_main,
            scripts["basic"],
            arch=known.arch,
            dataset=known.dataset,
            classes=known.classes,
        )
        factory = variants["basic"]
        report += [
            f"settings/{setting}/{line}"
            for line in mismatches(
                vision_upstream.recipe(trace),
                sides(vision_reference.schedule_record, factory)
                | sides(vision_reference.optimizer_record, factory),
            )
        ]
        lockstep = {
            name: sides(
                upstream.upstream_lockstep,
                scripts[name],
                name,
                trace,
                classes=known.classes,
                key=reference.lockstep_key(name, setting=setting),
            )
            for name in variants
        }
        for values, _ in lockstep.values():
            record |= values
        report += [
            f"settings/{setting}/{line}"
            for line in capture_reference.compare_lockstep(
                lockstep,
                run=functools.partial(
                    sides,
                    reference.lockstep_record,
                    setting=setting,
                ),
            )
        ]
    return record, report


def check_branches(record: dict[str, Tensor]) -> list[str]:
    """Report if the stochastic-depth block runs never kept, or never dropped, a branch.

    Args:
      record: The reference's values.

    Returns:
      report: A line if the draws of every standalone stochastic-depth run
        together fall on one side of 0.5, the survival of each such block.

    """
    draws = torch.cat(
        [
            value
            for key, value in record.items()
            if key.startswith("block/stochastic_depth/") and key.endswith("/draws")
        ],
    )
    if bool((draws < 0.5).any()) and bool((draws >= 0.5).any()):
        return []
    return ["block/stochastic_depth: the draws reach only one branch"]


def compare_full_network(
    script: vision_upstream.Upstream,
    name: str,
    trace: vision_upstream.MainTrace,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Compare ResNet-56 with one variant's block: initial state and both forwards.

    Each side's training forward runs from the task's seed, so a block that
    draws in its forward draws the same numbers on both sides.

    Args:
      script: The script carrying the block.
      name: A key of :data:`reference.VARIANTS`.
      trace: That script's ``main``, whose initial state is compared.
      sides: Runs each step of either side.

    Returns:
      report: One line per tensor that differs, prefixed with ``name``.

    """
    task = vision_upstream.narrowed(script, upstream.Script)
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        ours = sides(vision_reference.full_step, reference.VARIANTS[name]).model
        # Built after the port, so a block that reads a class-wide counter in
        # its forward sees this network's count.
        theirs = task.ResNet(task.CustomBlock, [9, 9, 9], 100)
    theirs.load_state_dict(trace.state)
    report = capture_reference.compare_states(trace.state, ours.state_dict())
    media = vision_reference.fixed_media(0)
    for mode in ("train", "eval"):
        outputs: list[dict[str, Tensor]] = []
        for model in (theirs, ours):
            model.train(mode == "train")
            with (
                vision_reference.seeded(vision_reference.SEED),
                host_agnostic_numerics(),
            ):
                outputs.append(
                    {
                        f"forward/{mode}": vision_reference.model_logits(
                            model,
                            media,
                        ).detach(),
                    },
                )
        report += mismatches(*outputs)
    return [f"full/{name}: {line}" for line in report]


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
