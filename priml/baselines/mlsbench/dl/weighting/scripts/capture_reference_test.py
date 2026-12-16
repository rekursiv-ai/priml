"""Tests for the ``cv-sample-weighting`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-32 and its baselines' weightings are
not the real ones, so a capture of it must name those and nothing it shares
with the port: the long-tail cut, the uniform weights, the schedule and the
optimizer.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.data import Cifar100Data, normalize
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.dl.weighting import reference, upstream
from priml.baselines.mlsbench.dl.weighting.scripts import capture_reference
from priml.baselines.mlsbench.dl.weighting.upstream_test import write_clone
from priml.testing.golden import read_tensors, rng_fingerprint


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep
    from priml.baselines.mlsbench.dl.vision.upstream import Batches, Lockstep


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"


def passes(order: list[int]) -> tuple[Batches, Batches]:
    """Return one training and one test pass of the split's images in ``order``."""
    config = Cifar100Data.Config()
    media, label = reference.long_tail_split()
    codes = normalize(
        media,
        mean=torch.tensor(config.mean),
        std=torch.tensor(config.std),
    )
    batch = {"media": codes[order], "label": label[order]}
    return [[batch]], [[batch]]


def port_lockstep(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for the port's lockstep: one tensor per state."""
    states += [{"w": torch.zeros(2)} for _ in range(vision_reference.STEPS)]
    return {f"lockstep/{name}/loss": torch.zeros(2)}


def shallow_step(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
    """Build ``factory``'s full step at the vision reference's shallow widths."""
    config = factory()
    vision_reference.tiny_model(config.step.model, blocks=(1, 1, 1))
    return vision_reference.full_step(lambda: config)


@pytest.mark.parametrize("cifar100", [None, Path("cifar")])
def test_capture_assembles_both_sides_into_one_report(
    tmp_path: Path,
    cifar100: Path | None,
) -> None:
    """The port-side runs are tested in ``reference_test``; here they are stand-ins."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    real = (torch.arange(2), torch.ones(2), torch.tensor([0, 1, 1]))
    no_settings: tuple[dict[str, Tensor], list[str]] = ({}, [])
    sides = ScriptedSides(
        {
            reference.port_record: Returning(read_tensors(_DATA / "reference.pt")),
            reference.lockstep_record: port_lockstep,
            reference.loader_batches: Returning(passes([1, 0])),
            vision_reference.full_step: shallow_step,
            upstream.upstream_batches: Returning(passes([0, 1])),
            upstream.real_subset: Returning(real),
            # The settings are joined in ``test_capture_joins_both_sides_and_every_setting``.
            capture_reference.capture_settings: Returning(no_settings),
        },
    )
    report = capture_reference.capture(
        root,
        scratch,
        cifar100=cifar100,
        sides=sides,
    ).report
    keys = {line.split(":")[0] for line in report}
    assert {"weights/inverse_freq", "draws/exp000", "state"} <= keys
    assert not {"main/indices", "schedule/lr", "optimizer/settings"} & keys
    assert any(line.startswith("forward/train: ") for line in report)
    assert any(line.startswith("forward/eval: ") for line in report)
    for name in ("uniform", *upstream.EDITED):
        assert any(line.startswith(f"lockstep/{name}/1: state: ") for line in report)
    assert any(line.startswith("loader/train/0: 0/media: ") for line in report)
    assert any(line.startswith("loader/test/0: 0/media: ") for line in report)
    # The faked cut's two counts and positions are not the port's cut of its labels.
    assert ({"real/indices", "real/counts"} <= keys) == (cifar100 is not None)


class EmptyStep:
    """Stands in for a full step: a network with no state."""

    model: Final = torch.nn.Module()


def setting_run(
    scripts: object,
    name: str,
) -> tuple[dict[str, upstream.Trace], dict[str, Tensor], dict[str, Lockstep]]:
    """Stand in for one setting's upstream run: one value, and VGG's one update."""
    del scripts
    trace = upstream.Trace(indices=torch.arange(2))
    trace.main.state = {"w": torch.zeros(2)}
    with vision_reference.seeded(vision_reference.SEED):
        trace.main.draws = rng_fingerprint()
    lockstep: Lockstep = ({}, [{"w": torch.zeros(2)}])
    return (
        {"uniform": trace},
        {f"settings/{name}/x": torch.zeros(2)},
        {f"{name}/uniform": lockstep} if reference.SETTINGS[name].lockstep else {},
    )


def one_update(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for a port lockstep: one update to a state of ones."""
    del name
    states.append({"w": torch.ones(2)})
    return {}


def test_capture_settings_joins_every_settings_runs(tmp_path: Path) -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    no_batches: tuple[Batches, Batches] = ([], [])
    no_counts: dict[str, Tensor] = {}
    sides = ScriptedSides(
        {
            upstream.upstream_setting: setting_run,
            reference.setting_counts_record: Returning((no_counts, torch.arange(3))),
            vision_reference.full_step: Returning(EmptyStep()),
            upstream.upstream_batches: Returning(no_batches),
            reference.loader_batches: Returning(no_batches),
            reference.decode_indices: Returning({"loader/index": torch.arange(2)}),
            reference.settings_record: Returning(
                {f"settings/{s}/x": torch.ones(2) for s in reference.SETTINGS},
            ),
            reference.setting_lockstep_record: one_update,
        },
    )
    scripts = {"uniform": cast("upstream.Script", object())}
    record, report = capture_reference.capture_settings(scripts, tmp_path, sides=sides)
    loader = "settings/resnet32-cifar10lt/loader/index"
    assert record.keys() == {loader} | {f"settings/{s}/x" for s in reference.SETTINGS}
    per_setting = [
        line
        for s in reference.SETTINGS
        for line in (
            f"settings/{s}/uniform/state: state: 0 tensors against 1",
            f"settings/{s}/uniform/indices: torch.int64[3] vs torch.int64[2]",
        )
    ]
    assert report == [
        *per_setting,
        *(f"settings/{s}/x: 2/2 differ" for s in sorted(reference.SETTINGS)),
        "lockstep/vgg16bn-cifar100lt/uniform/1: w: 2/2 differ",
    ]


@pytest.mark.parametrize("real", [False, True], ids=["no-real", "real"])
def test_capture_joins_both_sides_and_every_setting(
    tmp_path: Path,
    *,
    real: bool,
) -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    theirs: tuple[Batches, Batches] = ([[{"label": torch.zeros(2)}]], [])
    ours: tuple[Batches, Batches] = ([[{"label": torch.ones(2)}]], [])
    no_counts: dict[str, Tensor] = {}
    sides = ScriptedSides(
        {
            upstream.variants: Returning({"uniform": object(), "other": object()}),
            upstream.trace_main: Returning(upstream.Trace(indices=torch.arange(3))),
            upstream.upstream_lockstep: Returning(
                ({"lockstep/x": torch.zeros(2)}, [{"w": torch.zeros(2)}]),
            ),
            upstream.upstream_batches: Returning(theirs),
            upstream.upstream_weights: Returning({"weights": torch.zeros(1)}),
            upstream.upstream_subset: Returning({"subset": torch.zeros(1)}),
            upstream.upstream_record: Returning({"theirs": torch.ones(2)}),
            capture_reference.compare_full_size: Returning(["full size differs"]),
            reference.counts_record: Returning((no_counts, torch.arange(2))),
            reference.port_record: Returning({"theirs": torch.zeros(2)}),
            reference.lockstep_record: one_update,
            reference.loader_batches: Returning(ours),
            capture_reference.compare_real: Returning(["real differs"]),
            capture_reference.capture_settings: Returning(
                ({"settings/x": torch.zeros(3)}, ["setting differs"]),
            ),
        },
    )
    captured = capture_reference.capture(
        tmp_path / "root",
        tmp_path / "scratch",
        cifar100=tmp_path / "cifar" if real else None,
        sides=sides,
    )
    assert captured.record.keys() == {"theirs", "settings/x"}
    assert captured.sites == {}
    assert captured.report == [
        "full size differs",
        "theirs: 2/2 differ",
        "main/indices: torch.int64[2] vs torch.int64[3]",
        "lockstep/uniform/1: w: 2/2 differ",
        "lockstep/other/1: w: 2/2 differ",
        "loader/train/0: 0/label: 2/2 differ",
        *(["real differs"] if real else []),
        "setting differs",
    ]


@pytest.mark.parametrize("real", [False, True], ids=["no-real", "real"])
def test_main_captures_the_root_and_cifar100_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
    *,
    real: bool,
) -> None:
    record = {"x": torch.zeros(2), "settings/a": torch.ones(2)}
    stand_in = Returning(vision_reference.Captured(record=record, sites={}, report=[]))
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out, cifar100 = tmp_path / "root", tmp_path / "out", tmp_path / "cifar"
    argv = ["--root", str(root), "--out", str(out)]
    argv += ["--cifar100", str(cifar100)] if real else []
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert given == root
    assert keywords == {"cifar100": cifar100 if real else None, "sides": sides}
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/a"}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
