#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Generate ListOps' three files for the long_range_arena baseline.

Long Range Arena's released files (``lra_release.gz``) are no longer
downloadable, so this runs their generator's port
(``priml.baselines.long_range_arena.generator``) at their default flags
from ``random.Random(0)``, the draw ``lra_parity.py`` proves equal to theirs,
and checks each file's SHA-256. Files already present with the right digests
are left alone.

Examples:
  prepare_data.py
  prepare_data.py --directory /data/root/datasets/long_range_arena/listops

'''
# fmt: on

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import argparse
import hashlib

from priml.baselines.long_range_arena import generator


if TYPE_CHECKING:
    from collections.abc import Mapping


SEED: Final = 0
"""Seed of the generator's ``random.Random``."""

FLAGS: Final = {
    "num_train": 96_000,
    "num_valid": 2_000,
    "num_test": 2_000,
    "max_depth": 10,
    "max_args": 10,
    "min_length": 500,
    "max_length": 2_000,
}
"""Their generator's default flags."""

SHA256: Final = {
    "train": "4e224f77e844c6be6e3df7b23704359e6da069fde11d9c164cfea340687560d1",
    "val": "bacd62f5900e2e0f46021703defabb78bcd8d3326e68edc9c31e1d7cadbbc265",
    "test": "80916b0067d998ca3f00dc3a1cbf85913e195f9cdb139a22f15bdd63925c68e2",
}
"""Digest of each split's file."""


def main() -> int:
    """Generate the files.

    Returns:
      result: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    for path in prepare(flags.directory, digests=SHA256):
        print(path)
    return 0


def prepare(
    directory: Path,
    *,
    task_name: str = "basic",
    flags: Mapping[str, int] = FLAGS,
    digests: Mapping[str, str] = SHA256,
) -> list[Path]:
    """Write ``<task_name>_{train,val,test}.tsv`` into ``directory`` unless already there.

    Args:
      directory: Destination.
      task_name: File prefix (their ``--task``).
      flags: The generator's flags.
      digests: Each split's expected SHA-256.

    Returns:
      paths: The three files.

    Raises:
      ValueError: A generated file's digest is not its expected one.

    """
    paths = {split: directory / f"{task_name}_{split}.tsv" for split in digests}
    if all(p.exists() and _digest(p) == digests[s] for s, p in paths.items()):
        return list(paths.values())
    splits = generator.generate(generator.seeded(SEED), **flags)
    directory.mkdir(parents=True, exist_ok=True)
    for split, path in paths.items():
        # Written beside the file and renamed: an interrupted write must not leave
        # a truncated file that the check above would later read.
        staging = path.with_suffix(".tsv.partial")
        generator.write_tsv(staging, splits[split])
        digest = _digest(staging)
        if digest != digests[split]:
            raise ValueError(f"{split} has digest {digest}; expected {digests[split]}.")
        staging.replace(path)
    return list(paths.values())


class Flags(Protocol):
    """Parsed command-line flags."""

    directory: Path


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("/opt/scratch/datasets/long_range_arena/listops"),
        help="Where the three files are written.",
    )


def _digest(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
