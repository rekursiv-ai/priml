"""Tests for the ``cv-data-augmentation`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines' pipelines are
not the real ones, so a capture of it must name those and nothing it shares
with the port: the pristine pipeline, the test pipeline, the schedule and the
optimizer.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import functools

import pytest
import torch

from priml.baselines.mlsbench.dl.augmentation import reference, upstream
from priml.baselines.mlsbench.dl.augmentation.scripts import capture_reference
from priml.baselines.mlsbench.dl.augmentation.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.data import normalize
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from PIL import Image
    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.upstream import Batches, Lockstep, Upstream


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"


SCRIPTS: Final = {name: cast("Upstream", object()) for name in reference.AUGMENTS}
"""Stand-in scripts, one per variant; only their identity is checked."""

TRAIN: Final = cast("Callable[[Image.Image], Tensor]", object())
"""A stand-in training pipeline; only its identity is checked."""


def passes(fill: float) -> tuple[Batches, Batches]:
    """Return one training and one test pass of a single ``(2, 3)`` batch."""
    batch = {"media": torch.full((2, 3), fill), "label": torch.arange(2)}
    return [[batch]], [[batch]]


def port_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]] | None = None,
    setting: str = "",
) -> dict[str, Tensor]:
    """Stand in for the port's lockstep at ``exp000``'s setting: one tensor per state."""
    assert not setting
    if states is not None:
        states += [{"w": torch.zeros(2)} for _ in range(vision_reference.STEPS)]
    return {
        f"lockstep/{name}/media": torch.zeros(2),
        f"lockstep/{name}/loss": torch.zeros(2),
    }


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """The port-side runs are tested in ``reference_test``; here they are stand-ins."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stored = read_tensors(_DATA / "reference.pt")
    settings = {"settings/x": torch.zeros(2)}
    sides = ScriptedSides(
        {
            reference.pipeline_images: Returning(reference.pipeline_images(2)),
            reference.port_record: Returning(stored),
            reference.lockstep_record: port_lockstep,
            reference.loader_batches: Returning(passes(1.0)),
            upstream.upstream_batches: Returning(passes(0.0)),
            vision_capture_reference.compare_full_size: Returning(
                ["full size differs"],
            ),
            # The real one trains every setting; its own test below covers it.
            capture_reference.capture_settings: Returning(
                (settings, ["settings differ"]),
            ),
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    assert captured.sites == {}
    assert captured.record.keys() == stored.keys() | settings.keys()
    recipe = ("schedule/lr", "optimizer/settings")
    assert {captured.record[key].dtype for key in recipe} == {torch.float64}
    report = captured.report
    assert report[:2] == ["full size differs", "settings differ"]
    names = ("pad_crop_flip", *upstream.EDITED)
    for name in names:
        assert f"lockstep/{name}/1: state: 1 tensors against" in "\n".join(report)
        assert any(line.startswith(f"lockstep/{name}/media: ") for line in report)
        assert f"{name}: loader/train/0: 0/media: 6/6 differ" in report
        assert f"{name}: loader/test/0: 0/media: 6/6 differ" in report
    # The stand-in's policies are not torchvision's, so it reaches no operation,
    # and two images are too few for the port to reach every one.
    census = {line.rsplit(": ", 1)[0] for line in report if "never reached" in line}
    policies = capture_reference.POLICIES
    assert census == {
        f"{side} {name}" for side in ("reference", "port") for name in policies
    }
    assert "reference randaugment: posterize+ never reached" in report
    assert [line for line in report if line.endswith("operation counts differ")] == [
        f"{name}: operation counts differ" for name in policies
    ]
    assert any(line.startswith("pipeline/randaugment: ") for line in report)
    shared = ("pipeline/test", "pipeline/pad_crop_flip")
    assert not any(line.startswith(shared) for line in report)


@contextmanager
def counting(counts: dict[str, int]) -> Generator[dict[str, int]]:
    """Stand in for an operation census that saw ``counts``."""
    yield counts


def dataset_passes(dataset: str) -> tuple[Batches, Batches]:
    """Return one training and one test pass whose labels name ``dataset``."""
    batch = {"label": torch.tensor([len(dataset), sum(map(ord, dataset))])}
    return [[batch]], [[batch]]


def reference_passes(script: object, *, dataset: str) -> tuple[Batches, Batches]:
    """Stand in for the script's loaders: passes naming the dataset."""
    del script
    return dataset_passes(dataset)


def setting_passes(setting: str, name: str, scratch: Path) -> tuple[Batches, Batches]:
    """Stand in for the port's loaders at a setting: passes naming its dataset."""
    del name, scratch
    return dataset_passes(vision_reference.SETTINGS[setting].dataset)


def setting_augment(setting: str, name: str) -> dict[str, Tensor]:
    """Stand in for the port's classified augmentation: zeros under its key."""
    return {f"settings/{setting}/{name}/augment": torch.zeros(2)}


def setting_lockstep(
    script: object,
    name: str,
    trace: object,
    *,
    key: str,
    setting: str = "",
    images: Tensor | None = None,
) -> Lockstep:
    """Stand in for the script's lockstep: its images, and a loss naming the setting."""
    del script, name, trace
    media = torch.zeros(2) if images is None else images
    return {f"{key}/media": media, f"{key}/loss/{setting}": torch.ones(2)}, []


def port_setting_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]] | None = None,
    setting: str = "",
) -> dict[str, Tensor]:
    """Stand in for the port's lockstep at a setting: the setting's images, no update."""
    del states
    key = reference.lockstep_key(name, setting=setting)
    return {f"{key}/media": reference.lockstep_images(setting)}


def dataset_pipelines(script: object, *, dataset: str = "cifar100") -> tuple[str, str]:
    """Stand in for a script's pipelines: each one's dataset and split."""
    del script
    return f"{dataset} train", f"{dataset} test"


def setting_pixels(
    setting: str,
    name: str,
    train: str,
    *,
    sides: object,
) -> tuple[list[str], list[str]]:
    """Stand in for a pipeline's comparison: one line of pixels and one of census."""
    del sides
    return [f"{setting}/{name}: {train}"], ["census"]


def stand_in_settings(
    *args: object,
    pristine: str,
    sides: object,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for the settings' comparison, naming the script it takes as pristine."""
    del args, sides
    return {pristine: torch.zeros(2)}, [pristine]


def test_capture_settings_joins_every_settings_comparison(tmp_path: Path) -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    logits = torch.zeros(2)
    sides = ScriptedSides(
        {
            vision_capture_reference.compare_task_settings: stand_in_settings,
            upstream.pipelines: dataset_pipelines,
            capture_reference.compare_pipeline: setting_pixels,
            upstream.upstream_pipeline: Returning(torch.ones(2)),
            reference.source_images: Returning(torch.ones(2)),
            reference.classified: Returning(logits),
            upstream.upstream_batches: reference_passes,
            reference.setting_loader_batches: setting_passes,
            reference.setting_pipeline_record: setting_augment,
            capture_reference.compare_test_pipeline: Returning(["test"]),
            vision_upstream.trace_main: Returning(vision_upstream.MainTrace()),
            upstream.upstream_lockstep: setting_lockstep,
            reference.lockstep_record: port_setting_lockstep,
        },
    )
    record, report = capture_reference.capture_settings(
        dict(SCRIPTS),
        tmp_path,
        sides=sides,
    )
    settings = reference.SETTINGS
    variants = list(reference.AUGMENTS)
    expected = {"pad_crop_flip": logits} | {
        f"settings/{s}/{n}/augment": logits for s in settings for n in variants
    }
    expected |= {
        f"{reference.lockstep_key(n, setting=s)}/loss/{s}": torch.ones(2)
        for s in settings
        for n in variants
    }
    assert mismatches(expected, record) == []
    lines = ["pad_crop_flip"]
    for setting in settings:
        train = f"{vision_reference.SETTINGS[setting].dataset} train"
        for name in variants:
            lines += [f"{setting}/{name}: {train}", "census"]
        lines.append("test")
    assert report == lines


FULL: Final = {f"{op}+": 1 for op in upstream.OPS.values()} | {
    f"{op}-": 1 for op in upstream.SIGNED
}
"""An operation census that reached every operation, with both signs."""


def test_compare_pipeline_reports_pixels_and_the_census_of_a_policy() -> None:
    pipelines = ScriptedSides(
        {
            reference.source_images: Returning(torch.zeros(2)),
            reference.prepared: Returning(torch.zeros(2)),
            upstream.upstream_pipeline: Returning(torch.zeros(2)),
            reference.augmented: Returning(torch.ones(2)),
            reference.op_census: functools.partial(counting, FULL),
        },
    )
    sides = pipelines.replacing(
        {upstream.op_census: functools.partial(counting, {"identity+": 1})},
    )
    setting = "mobilenetv2-fmnist"
    key = f"settings/{setting}/randaugment/pipeline"
    pixels, census = capture_reference.compare_pipeline(
        setting,
        "randaugment",
        TRAIN,
        sides=sides,
    )
    assert pixels == [f"{key}: 2/2 differ"]
    gaps = upstream.census_gaps({"identity+": 1})
    assert census == [f"reference {key}: {k} never reached" for k in gaps] + [
        f"{key}: operation counts differ",
    ]
    sides = pipelines.replacing({upstream.op_census: functools.partial(counting, FULL)})
    for name in ("randaugment", "cutout"):
        _, census = capture_reference.compare_pipeline(
            setting,
            name,
            TRAIN,
            sides=sides,
        )
        assert census == []


def test_compare_pipeline_runs_the_settings_own_experiment() -> None:
    setting, name = "mobilenetv2-fmnist", "pad_crop_flip"
    images = reference.source_images(setting, 2)
    want = reference.augmented(
        name,
        reference.prepared(setting, images),
        seed=vision_reference.SEED,
        factory=reference.SETTINGS[setting][name],
    )
    sides = ScriptedSides(
        {
            reference.source_images: Returning(images),
            upstream.upstream_pipeline: Returning(want),
        },
    )
    assert capture_reference.compare_pipeline(setting, name, TRAIN, sides=sides) == (
        [],
        [],
    )


def pipeline_media(
    media: dict[str, Tensor],
    pipeline: str,
    images: Tensor,
    *,
    seed: int,
) -> Tensor:
    """Stand in for running a pipeline of :func:`dataset_pipelines`: its ``media``."""
    del images, seed
    return media[pipeline]


def test_compare_test_pipeline_normalizes_the_prepared_images() -> None:
    setting = "mobilenetv2-fmnist"
    images = reference.source_images(setting, 2)
    config = reference.SETTINGS[setting]["pad_crop_flip"]().dataset
    want = normalize(
        reference.prepared(setting, images),
        mean=torch.tensor(config.mean),
        std=torch.tensor(config.std),
    )
    pipelines = ScriptedSides(
        {
            reference.source_images: Returning(images),
            upstream.pipelines: dataset_pipelines,
        },
    )
    script = SCRIPTS["pad_crop_flip"]
    run = functools.partial(pipeline_media, {"fmnist test": want})
    sides = pipelines.replacing({upstream.upstream_pipeline: run})
    assert capture_reference.compare_test_pipeline(script, setting, sides=sides) == []
    run = functools.partial(pipeline_media, {"fmnist test": want + 1})
    sides = pipelines.replacing({upstream.upstream_pipeline: run})
    key = f"settings/{setting}/test/pipeline"
    assert capture_reference.compare_test_pipeline(script, setting, sides=sides) == [
        f"{key}: {want.numel()}/{want.numel()} differ",
    ]


IMAGES: Final = reference.pipeline_images(2)
"""Two images the pipelines of ``compare_pipelines``'s test run over."""

SHIFTS: Final = {name: float(i) for i, name in enumerate(reference.AUGMENTS)}
"""What each variant's stand-in pipeline adds to every pixel."""


def named_pipelines(script: object) -> tuple[str, str]:
    """Stand in for a script's pipelines: the variant's name and ``test``."""
    (name,) = (n for n, s in SCRIPTS.items() if s is script)
    return name, "test"


def shifted(run: str, source: Tensor, *, seed: int) -> Tensor:
    """Stand in for a pipeline: the test pipeline, or the images shifted per variant."""
    assert seed == vision_reference.SEED
    if run == "test":
        config = reference.AUGMENTS["pad_crop_flip"]().dataset
        return normalize(
            source,
            mean=torch.tensor(config.mean),
            std=torch.tensor(config.std),
        )
    return source.float() + SHIFTS[run]


def summed(media: Tensor) -> Tensor:
    """Stand in for the classifier: the sum of every pixel."""
    return media.sum()


def test_compare_pipelines_counts_the_census_and_matches_the_test_pipeline() -> None:
    pipelines = ScriptedSides(
        {
            reference.pipeline_images: Returning(IMAGES),
            upstream.pipelines: named_pipelines,
            upstream.upstream_pipeline: shifted,
            reference.augmented: shifted,
            upstream.op_census: functools.partial(counting, FULL),
            reference.classified: summed,
        },
    )
    sides = pipelines.replacing(
        {reference.op_census: functools.partial(counting, FULL)},
    )
    report, census, record = capture_reference.compare_pipelines(
        dict(SCRIPTS),
        sides=sides,
    )
    assert (report, census) == ([], [])
    assert torch.equal(
        record["augment/test/logits"],
        shifted("test", IMAGES, seed=vision_reference.SEED).sum(),
    )
    sides = pipelines.replacing({reference.op_census: functools.partial(counting, {})})
    _, census, _ = capture_reference.compare_pipelines(dict(SCRIPTS), sides=sides)
    gaps = upstream.census_gaps({})
    assert census == [
        line
        for name in capture_reference.POLICIES
        for line in [
            *(f"port {name}: {k} never reached" for k in gaps),
            f"{name}: operation counts differ",
        ]
    ]


@pytest.mark.parametrize("setting", ["", "mobilenetv2-fmnist"])
def test_a_lockstep_report_names_its_setting_once(setting: str) -> None:
    key = reference.lockstep_key("cutout", setting=setting)
    theirs = {"cutout": ({f"{key}/media": torch.zeros(2)}, [{"w": torch.zeros(2)}])}
    ours = Returning({f"{key}/media": torch.ones(2)})
    report = capture_reference.compare_lockstep(
        theirs,
        setting=setting,
        sides=ScriptedSides({reference.lockstep_record: ours}),
    )
    assert [line.split(": ")[0] for line in report] == [key, f"{key}/media"]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({capture_reference.capture: captured_root})
    out = tmp_path / "out"
    argv = ["--root", str(tmp_path / "clone"), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    assert read_tensors(out / "reference.pt").keys() == {"clone"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/clone"}


def captured_root(
    root: Path,
    scratch: Path,
    *,
    sides: object,
) -> vision_reference.Captured:
    """Stand in for the capture: a value and a setting's, both keyed by the root."""
    del scratch, sides
    record = {root.name: torch.zeros(2), f"settings/{root.name}": torch.ones(2)}
    return vision_reference.Captured(record=record, sites={}, report=[])


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
