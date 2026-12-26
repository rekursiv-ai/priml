#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Capture the cv-data-augmentation script's values and prove the port reproduces them.

Runs the pristine MLS-Bench ``cv-data-augmentation`` script and each baseline's
edit of it from a clone of the benchmark, runs the port on the same inputs
under the same pins, and compares with exact equality: every pixel of each
variant's training pipeline over many images and of the fixed test pipeline,
every pixel and label each variant's loaders produce over two passes,
ResNet-56's initial state and forward, where the generator stands after
building it, the 200 learning rates, the optimizer, and every parameter after
each update of a short run per variant. It also checks that every policy
operation, and each signed one with both signs, was reached on both sides. At
the ``resnet20-cifar10`` and hidden ``mobilenetv2-fmnist`` settings it repeats,
per variant, the full network, the training pipeline, the loaders and the test
pipeline, Fashion-MNIST's on grayscale images. Any mismatch is printed
and the exit code is 1; otherwise the values the default test replays are
written under ``--out``.

The script is imported from the clone, not vendored. Nothing runs on a GPU.

Examples:
  capture_reference.py --root /opt/scratch/mlsbench --out testdata

'''
# fmt: on

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import torch

from priml.baselines.mlsbench.dl.augmentation import reference, upstream
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.data import normalize
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import CaptureSides, RunSides
from priml.testing.golden import mismatches


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from PIL import Image
    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.upstream import Lockstep, Upstream

POLICIES: Final = ("randaugment", "trivialaugment")
"""The variants whose operations the census counts."""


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
        trace = sides(vision_upstream.trace_main, scripts["pad_crop_flip"])
        lockstep = {
            name: sides(upstream.upstream_lockstep, script, name, trace)
            for name, script in scripts.items()
        }
        batches = {
            name: sides(upstream.upstream_batches, script)
            for name, script in scripts.items()
        }
        report = sides(
            capture_reference.compare_full_size,
            scripts["pad_crop_flip"],
            trace,
        )
    settings, settings_report = sides(capture_settings, scripts, scratch, sides=sides)
    report += settings_report
    pipelines, census, test = sides(compare_pipelines, scripts, sides=sides)
    report += pipelines
    record = {
        "schedule/lr": torch.tensor(trace.rates, dtype=torch.float64),
        "optimizer/settings": torch.tensor(
            [trace.settings[name] for name in vision_reference.HYPERPARAMETERS],
            dtype=torch.float64,
        ),
        "draws/exp000": trace.draws,
    } | test
    for name, script in scripts.items():
        train, _ = sides(upstream.pipelines, script)
        media = sides(
            upstream.upstream_pipeline,
            train,
            sides(reference.pipeline_images, reference.GOLDEN_IMAGES),
            seed=vision_reference.SEED,
        )
        record[f"augment/{name}/logits"] = sides(reference.classified, media)
        record |= reference.stored(lockstep[name][0])
    report += mismatches(record, sides(reference.port_record))
    report += compare_lockstep(lockstep, sides=sides)
    for name in scripts:
        report += [
            f"{name}: {line}"
            for line in capture_reference.compare_loaders(
                batches[name],
                sides(reference.loader_batches, name, scratch),
            )
        ]
    report += census
    return vision_reference.Captured(record=record | settings, sites={}, report=report)


def capture_settings(
    scripts: dict[str, Upstream],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Compare every variant at each other setting with its script.

    Args:
      scripts: Each variant of the script, keyed as :data:`reference.AUGMENTS`.
      scratch: Directory the loader splits go to.
      sides: Runs each step of either side.

    Returns:
      record: The script's values, keyed as :func:`reference.settings_record`.
      report: One line per mismatch: each full network, every pixel of each
        variant's training pipeline and loaders and of the test pipeline, and
        every policy operation either side never reached on the setting.

    """
    record, report = sides(
        capture_reference.compare_task_settings,
        scripts,
        reference.SETTINGS,
        scratch,
        pristine="pad_crop_flip",
        sides=sides,
    )
    with vision_upstream.hidden_accelerators():
        for setting, variants in reference.SETTINGS.items():
            dataset = vision_reference.SETTINGS[setting].dataset
            for name in variants:
                key = f"settings/{setting}/{name}"
                train, _ = sides(upstream.pipelines, scripts[name], dataset=dataset)
                pixels, census = sides(
                    compare_pipeline,
                    setting,
                    name,
                    train,
                    sides=sides,
                )
                report += pixels + census
                media = sides(
                    upstream.upstream_pipeline,
                    train,
                    sides(reference.source_images, setting, reference.GOLDEN_IMAGES),
                    seed=vision_reference.SEED,
                )
                record[f"{key}/augment"] = sides(reference.classified, media)
                report += [
                    f"{key}/{line}"
                    for line in capture_reference.compare_loaders(
                        sides(
                            upstream.upstream_batches,
                            scripts[name],
                            dataset=dataset,
                        ),
                        sides(reference.setting_loader_batches, setting, name, scratch),
                    )
                ]
                report += mismatches(
                    {f"{key}/augment": record[f"{key}/augment"]},
                    sides(reference.setting_pipeline_record, setting, name),
                )
            report += sides(
                compare_test_pipeline,
                scripts["pad_crop_flip"],
                setting,
                sides=sides,
            )
            known = vision_reference.SETTINGS[setting]
            trace = sides(
                vision_upstream.trace_main,
                scripts["pad_crop_flip"],
                arch=known.arch,
                dataset=known.dataset,
                classes=known.classes,
            )
            lockstep = {
                name: sides(
                    upstream.upstream_lockstep,
                    scripts[name],
                    name,
                    trace,
                    setting=setting,
                    images=reference.lockstep_images(setting),
                    key=reference.lockstep_key(name, setting=setting),
                )
                for name in variants
            }
            for values, _ in lockstep.values():
                record |= reference.stored(values)
            report += compare_lockstep(lockstep, setting=setting, sides=sides)
    return record, report


def compare_pipeline(
    setting: str,
    name: str,
    train: Callable[[Image.Image], Tensor],
    *,
    sides: CaptureSides,
) -> tuple[list[str], list[str]]:
    """Compare one variant's training pipeline at a setting, pixel by pixel.

    Args:
      setting: A key of :data:`reference.SETTINGS`.
      name: A key of :data:`reference.AUGMENTS`.
      train: The script's training pipeline at the setting.
      sides: Runs each step of either side.

    Returns:
      report: A line if the pixels differ.
      census: One line per policy operation and sign a side never reached, and
        one if the two sides applied different operations.

    """
    key = f"settings/{setting}/{name}/pipeline"
    images = sides(reference.source_images, setting, reference.PIPELINE_IMAGES)
    with sides(upstream.op_census) as theirs:
        want = sides(
            upstream.upstream_pipeline,
            train,
            images,
            seed=vision_reference.SEED,
        )
    with sides(reference.op_census) as ours:
        got = sides(
            reference.augmented,
            name,
            sides(reference.prepared, setting, images),
            seed=vision_reference.SEED,
            factory=reference.SETTINGS[setting][name],
        )
    census: list[str] = []
    if name in POLICIES:
        census += [
            f"reference {key}: {k} never reached" for k in upstream.census_gaps(theirs)
        ]
        census += [f"port {key}: {k} never reached" for k in upstream.census_gaps(ours)]
        census += [] if theirs == ours else [f"{key}: operation counts differ"]
    return mismatches({key: want}, {key: got}), census


def compare_test_pipeline(
    script: Upstream,
    setting: str,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Compare the script's fixed test pipeline at a setting with normalization.

    Args:
      script: The pristine script.
      setting: A key of :data:`reference.SETTINGS`.
      sides: Runs each step of either side.

    Returns:
      report: A line if the pixels differ.

    """
    _, test = sides(
        upstream.pipelines,
        script,
        dataset=vision_reference.SETTINGS[setting].dataset,
    )
    images = sides(reference.source_images, setting, reference.PIPELINE_IMAGES)
    config = reference.SETTINGS[setting]["pad_crop_flip"]().dataset
    key = f"settings/{setting}/test/pipeline"
    return mismatches(
        {
            key: sides(
                upstream.upstream_pipeline,
                test,
                images,
                seed=vision_reference.SEED,
            ),
        },
        {
            key: normalize(
                sides(reference.prepared, setting, images),
                mean=torch.tensor(config.mean),
                std=torch.tensor(config.std),
            ),
        },
    )


def compare_pipelines(
    scripts: dict[str, Upstream],
    *,
    sides: CaptureSides,
) -> tuple[list[str], list[str], dict[str, Tensor]]:
    """Compare every variant's training pipeline and the test pipeline, pixel by pixel.

    Args:
      scripts: Each variant of the script, keyed as :data:`reference.AUGMENTS`.
      sides: Runs each step of either side.

    Returns:
      report: One line per pipeline whose pixels differ.
      census: One line per policy operation and sign a side never reached, and
        one if the two sides applied different operations.
      test: ``augment/test/logits``, the classified test pipeline's output.

    """
    images = sides(reference.pipeline_images, reference.PIPELINE_IMAGES)
    report: list[str] = []
    census: list[str] = []
    for name, script in scripts.items():
        train, _ = sides(upstream.pipelines, script)
        with sides(upstream.op_census) as theirs:
            want = sides(
                upstream.upstream_pipeline,
                train,
                images,
                seed=vision_reference.SEED,
            )
        with sides(reference.op_census) as ours:
            got = sides(reference.augmented, name, images, seed=vision_reference.SEED)
        report += mismatches({f"pipeline/{name}": want}, {f"pipeline/{name}": got})
        if name in POLICIES:
            census += [
                f"reference {name}: {k} never reached"
                for k in upstream.census_gaps(theirs)
            ]
            census += [
                f"port {name}: {k} never reached" for k in upstream.census_gaps(ours)
            ]
            census += [] if theirs == ours else [f"{name}: operation counts differ"]
    _, test = sides(upstream.pipelines, scripts["pad_crop_flip"])
    config = reference.AUGMENTS["pad_crop_flip"]().dataset
    want = sides(upstream.upstream_pipeline, test, images, seed=vision_reference.SEED)
    got = normalize(
        images,
        mean=torch.tensor(config.mean),
        std=torch.tensor(config.std),
    )
    report += mismatches({"pipeline/test": want}, {"pipeline/test": got})
    return (
        report,
        census,
        {
            "augment/test/logits": sides(
                reference.classified,
                want[: reference.GOLDEN_IMAGES],
            ),
        },
    )


def compare_lockstep(
    lockstep: dict[str, Lockstep],
    *,
    setting: str = "",
    sides: CaptureSides,
) -> list[str]:
    """Compare each update's batch and every parameter and buffer after it.

    Args:
      lockstep: Each variant's :func:`upstream.upstream_lockstep`.
      setting: A key of :data:`reference.SETTINGS`, or empty for ``exp000``'s.
      sides: Runs each step of either side.

    Returns:
      report: One line per tensor that differs, prefixed with the setting.

    """
    run = _Recorded(setting, sides=sides)
    prefix = f"settings/{setting}/" if setting else ""
    report = [
        f"{prefix}{line}"
        for line in capture_reference.compare_lockstep(lockstep, run=run)
    ]
    for name, (theirs, _) in lockstep.items():
        key = f"{reference.lockstep_key(name, setting=setting)}/media"
        report += mismatches({key: theirs[key]}, {key: run.record[key]})
    return report


class _Recorded:
    """The port's lockstep run at one setting, keeping every record it returned."""

    def __init__(self, setting: str, *, sides: CaptureSides) -> None:
        self.setting = setting
        self.sides = sides
        self.record: dict[str, Tensor] = {}

    def __call__(
        self,
        name: str,
        *,
        states: list[dict[str, Tensor]] | None = None,
    ) -> dict[str, Tensor]:
        """Run ``name``'s lockstep and keep its record."""
        record = self.sides(
            reference.lockstep_record,
            name,
            states=states,
            setting=self.setting,
        )
        self.record |= record
        return record


if __name__ == "__main__":
    raise SystemExit(main(sides=RunSides()))
# vim: ft=python
