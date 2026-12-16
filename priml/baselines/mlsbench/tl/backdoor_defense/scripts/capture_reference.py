#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the security-backdoor-defense driver's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``security-backdoor-defense`` driver, once per
defense (the pristine one and each baseline's edit), from a clone of the
benchmark, runs the port on the same inputs under the same pins, and compares
with exact equality: the poisoned positions and Python's generator after them;
both triggers' pixels; every defense's scores on fixed features; ``main`` run
whole at each setting on a small split with training skipped -- which images
it poisons, when it evaluates, its rates and optimizer, and, for every
defense, the scores, the images kept and the recall; each setting's shallowest
network built, featurized and measured for clean accuracy and attack success;
each full network's initial state and forward; every pixel the poisoned and
analysis loaders produce; and every parameter after two updates. It counts the
torch draws on both sides. Any mismatch is printed and the exit code is 1;
otherwise the values the default test replays are written under ``--out``.

The driver is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import functools

from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import CaptureSides, RunSides
from priml.baselines.mlsbench.tl.backdoor_defense import reference, upstream
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import mismatches, rng_fingerprint


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor, nn


REQUIRED_UPSTREAM: Final = (
    "uniform_@nn/init.py",
    "normal_@nn/init.py",
    "random_@data/dataloader.py",
    "randperm@data/sampler.py",
    "randint@transforms/transforms.py",
    "rand@transforms/transforms.py",
)
"""Random call sites of the driver's stack that a capture run must reach."""

REQUIRED_PORT: Final = (
    "uniform_@nn/init.py",
    "normal_@nn/init.py",
    "random_@vision/data.py",
    "randperm@vision/data.py",
    "randint@vision/data.py",
    "rand@vision/data.py",
)
"""Random call sites of the port that a capture run must reach."""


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


def capture(
    root: Path,
    scratch: Path,
    *,
    sides: CaptureSides,
) -> vision_reference.Captured:
    """Run both sides and compare them.

    Args:
      root: Clone of the benchmark.
      scratch: Directory the edited defenses and the splits go to.
      sides: Runs each step of either side.

    Returns:
      captured: The driver's values, keyed as the port's are.

    """
    scripts = sides(upstream.variants, root, scratch)
    pristine = scripts["pristine"]
    record: dict[str, Tensor] = {}
    report: list[str] = []
    with vision_upstream.hidden_accelerators():
        filters = {
            name: sides(upstream.trace_driver, script, reference.FIRST)
            for name, script in scripts.items()
        }
        record |= sides(upstream.filter_record, filters)
        inputs = sides(upstream.filter_inputs, filters["pristine"])
        for setting in reference.SETTINGS:
            trace = (
                filters["pristine"]
                if setting == reference.FIRST
                else sides(upstream.trace_driver, pristine, setting)
            )
            record |= sides(upstream.main_record, trace, setting)
            record |= sides(upstream.tiny_record, pristine, setting)
            model, draws, network = sides(upstream.setting_record, pristine, setting)
            record |= network
            report += sides(compare_network, model, draws, setting, sides=sides)
            passes = sides(upstream.poisoned_batches, pristine, setting)
            record |= sides(reference.decode_record, setting, passes)
            report += [
                f"loader/{setting}/{line}"
                for line in capture_reference.compare_loaders(
                    passes,
                    sides(reference.loader_batches, setting, scratch),
                )
            ]
        record |= sides(upstream.poison_record, pristine)
        record |= sides(upstream.trigger_record, pristine)
        record |= sides(upstream.defense_record, scripts)
        lockstep = sides(upstream.lockstep, pristine, filters["pristine"])
        record |= lockstep[0]
        sites = sides(upstream.upstream_sites, pristine)
    port_sites = sides(reference.draw_sites, scratch)
    report += mismatches(
        record,
        sides(reference.port_record, scratch) | sides(reference.filter_record, inputs),
    )
    report += capture_reference.compare_lockstep(
        {"pristine": lockstep},
        run=functools.partial(sides, reference.lockstep_record),
    )
    report += capture_reference.check_sites(
        sites,
        port_sites,
        required=(REQUIRED_UPSTREAM, REQUIRED_PORT),
    )
    report += reference.poison_at_tied_cut(record | inputs)
    return vision_reference.Captured(
        record=record | inputs,
        sites={"reference": sites, "port": port_sites},
        report=report,
    )


def compare_network(
    model: nn.Module,
    draws: Tensor,
    setting: str,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Compare a setting's full network, as the driver initialized it, with the port's.

    Args:
      model: The driver's network at the task's seed.
      draws: Where the generator stood after the driver's build.
      setting: A key of :data:`reference.SETTINGS`.
      sides: Runs each step of either side.

    Returns:
      report: One line per tensor that differs, in registration order, then
        one if the generator stands elsewhere after the build.

    """
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        ours = sides(
            vision_reference.full_step,
            reference.SETTINGS[setting].factory,
        ).model
        ours_draws = rng_fingerprint()
    return [
        f"settings/{setting}/state: {line}"
        for line in capture_reference.compare_states(
            model.state_dict(),
            ours.state_dict(),
        )
    ] + [
        f"settings/{setting}/full/{line}"
        for line in mismatches({"draws": draws}, {"draws": ours_draws})
    ]


def write_goldens(out: Path, captured: vision_reference.Captured) -> None:
    """Write the driver's values under ``out``, within the size ceiling.

    The networks' records, whose features fill most of a file, are stored
    apart from the poisoning, defense and filter records.

    Args:
      out: The ``testdata`` directory.
      captured: The result of :func:`capture`.

    """
    record = captured.record
    networks = ("settings/", "tiny/")
    capture_reference.write_records(
        out,
        {
            "reference.pt": {
                k: v for k, v in record.items() if not k.startswith(networks)
            },
            "reference_networks.pt": {
                k: v for k, v in record.items() if k.startswith(networks)
            },
        },
    )
    capture_reference.write_sites(out, captured.sites)


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
