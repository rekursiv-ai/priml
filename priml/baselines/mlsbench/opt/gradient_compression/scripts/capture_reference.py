#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the optimization-gradient-compression script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``optimization-gradient-compression`` script and
each baseline's edit of it from a clone of the benchmark, runs the port on the
same inputs under the same pins, and compares with exact equality: every
compressor on three rounds of fixed gradients with its error-feedback
residuals, every setting's network (ResNet-20, VGG-11, ResNet-56) initial state
and forward, where the generator stands after building each, the rate of all
200 epochs and the optimizer of each setting, the epochs evaluated, the
reported accuracy, the test metrics, the test pipeline, every pixel both
datasets' loaders produce, and every parameter after each update of a short
run of the script's own ``train`` per compressor. It counts the random draws
on both sides. Any mismatch is printed and the exit code is 1; otherwise the
values the default test replays are written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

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
from priml.baselines.mlsbench.opt.gradient_compression import reference, upstream
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import mismatches


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor


REQUIRED_UPSTREAM: Final = (
    "uniform_@nn/init.py",
    "random_@data/dataloader.py",
    "randperm@data/sampler.py",
    "randint@transforms/transforms.py",
    "rand@transforms/transforms.py",
    "rand_like@",
)
"""Random call sites of the script's stack that a capture run must reach."""

REQUIRED_PORT: Final = (
    "uniform_@nn/init.py",
    "random_@vision/data.py",
    "randperm@vision/data.py",
    "randint@vision/data.py",
    "rand@vision/data.py",
    "rand_like@gradient_compression/compressors.py",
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
        write=capture_reference.write_with_sites,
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
      scratch: Directory the edited scripts and the loader splits go to.
      sides: Runs each step of either side.

    Returns:
      captured: The script's values, keyed as the port's are.

    """
    scripts = sides(upstream.variants, root, scratch)
    pristine = scripts["none"]
    record: dict[str, Tensor] = {}
    report: list[str] = []
    with vision_upstream.hidden_accelerators():
        for name in reference.COMPRESSORS:
            record |= sides(upstream.upstream_compressor, scripts[name], name)
        for name in reference.SETTINGS:
            network, state = sides(upstream.upstream_network, pristine, name)
            record |= network
            report += sides(compare_full_size, name, state, sides=sides)
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name)
            for name, script in scripts.items()
        }
        for values, _ in lockstep.values():
            record |= values
        record |= sides(upstream.upstream_trace, pristine)
        record |= sides(upstream.upstream_metrics, pristine)
        record |= sides(upstream.upstream_transforms, pristine)
        batches = {
            name: sides(upstream.upstream_batches, pristine, upstream.SETTINGS[name][1])
            for name in ("exp000", "exp004")
        }
        record |= sides(
            vision_reference.decode_batches,
            batches["exp004"][0],
            config=reference.SETTINGS["exp004"]().dataset,
            source=vision_reference.synthetic_split()[0],
        )
        sites = sides(upstream.upstream_sites, pristine, scripts["qsgd"])
    report += mismatches(record, sides(reference.port_record, scratch, sides=sides))
    report += capture_reference.compare_lockstep(
        lockstep,
        run=functools.partial(sides, reference.lockstep_record),
    )
    for name, theirs in batches.items():
        report += [
            f"{name}/{line}"
            for line in capture_reference.compare_loaders(
                theirs,
                sides(reference.loader_batches, name, scratch),
            )
        ]
    port_sites = sides(reference.draw_sites, scratch)
    report += capture_reference.check_sites(
        sites,
        port_sites,
        required=(REQUIRED_UPSTREAM, REQUIRED_PORT),
    )
    return vision_reference.Captured(
        record=record,
        sites={"reference": sites, "port": port_sites},
        report=report,
    )


def compare_full_size(
    name: str,
    theirs: dict[str, Tensor],
    *,
    sides: CaptureSides,
) -> list[str]:
    """Compare one setting's whole initial state with the script's.

    Args:
      name: A key of :data:`~priml.baselines.mlsbench.opt.gradient_compression.reference.SETTINGS`.
      theirs: The script's network state after its seeded build.
      sides: Runs each step of either side.

    Returns:
      report: One line per tensor that differs.

    """
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        ours = sides(reference.full_step, reference.SETTINGS[name]).model.state_dict()
    return [f"{name}/{line}" for line in capture_reference.compare_states(theirs, ours)]


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
