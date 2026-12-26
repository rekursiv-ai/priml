"""Tests for the ``cv-sample-weighting`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-32 and its baselines' weightings are
not the real ones, so a capture of it must name those and nothing it shares
with the port: the long-tail cut, the uniform weights, the schedule and the
optimizer.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

import functools

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.data import Cifar100Data, normalize
from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.dl.weighting import reference, upstream
from priml.baselines.mlsbench.dl.weighting.data import long_tail_indices
from priml.baselines.mlsbench.dl.weighting.scripts import capture_reference
from priml.baselines.mlsbench.dl.weighting.upstream_test import write_clone
from priml.testing.golden import read_tensors, rng_fingerprint


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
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
    scripts: dict[str, upstream.Script],
    name: str,
) -> tuple[dict[str, upstream.Trace], dict[str, Tensor], dict[str, Lockstep]]:
    """Stand in for one setting's upstream run: one value, and VGG's one update."""
    trace = upstream.Trace(indices=torch.arange(2))
    trace.main.state = {"w": torch.zeros(2)}
    with vision_reference.seeded(vision_reference.SEED):
        trace.main.draws = rng_fingerprint()
    lockstep: Lockstep = ({}, [{"w": torch.zeros(2)}])
    return (
        dict.fromkeys(scripts, trace),
        {f"settings/{name}/x": torch.zeros(2)},
        {f"{name}/uniform": lockstep} if reference.SETTINGS[name].lockstep else {},
    )


def one_update(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for a port lockstep: one update to a state of ones."""
    del name
    states.append({"w": torch.ones(2)})
    return {}


def settings_sides() -> ScriptedSides:
    """Return sides whose every run at the other settings is a stand-in."""
    theirs: tuple[Batches, Batches] = ([[{"label": torch.zeros(2)}]], [])
    ours: tuple[Batches, Batches] = ([[{"label": torch.ones(2)}]], [])
    no_counts: dict[str, Tensor] = {}
    return ScriptedSides(
        {
            upstream.upstream_setting: setting_run,
            reference.setting_counts_record: Returning((no_counts, torch.arange(3))),
            vision_reference.full_step: Returning(EmptyStep()),
            upstream.upstream_batches: Returning(theirs),
            reference.loader_batches: Returning(ours),
            reference.decode_indices: Returning({"loader/index": torch.arange(2)}),
            reference.settings_record: Returning(
                {f"settings/{s}/x": torch.ones(2) for s in reference.SETTINGS},
            ),
            reference.setting_lockstep_record: one_update,
        },
    )


def test_each_setting_is_compared_with_its_own_cut_and_network(tmp_path: Path) -> None:
    settings = reference.SETTINGS
    cuts = {name: (None, torch.arange(9 + i)) for i, name in enumerate(settings)}
    steps = {
        setting.experiments["uniform"]: SimpleNamespace(
            model=torch.nn.Sequential(*(torch.nn.PReLU() for _ in range(5 + i))),
        )
        for i, setting in enumerate(settings.values())
    }
    sides = settings_sides().replacing(
        {
            reference.setting_counts_record: cuts.__getitem__,
            vision_reference.full_step: steps.__getitem__,
        },
    )
    scripts = {"uniform": cast("upstream.Script", object())}
    _, report = capture_reference.capture_settings(scripts, tmp_path, sides=sides)
    for i, name in enumerate(settings):
        prefix = f"settings/{name}/uniform"
        assert f"{prefix}/state: state: {5 + i} tensors against 1" in report
        assert f"{prefix}/indices: torch.int64[{9 + i}] vs torch.int64[2]" in report


def test_the_settings_loaders_are_cut_and_decoded_as_cifar10(tmp_path: Path) -> None:
    sides = settings_sides().replacing(
        {
            upstream.upstream_batches: upstream_loaders,
            reference.loader_batches: port_loaders,
            reference.decode_indices: decoded,
        },
    )
    script = cast("upstream.Script", SimpleNamespace(name="uniform"))
    record, report = capture_reference.capture_settings(
        {"uniform": script},
        tmp_path,
        sides=sides,
    )
    name, ratio = "resnet32-cifar10lt", reference.SPLIT_RATIO_10
    mean = reference.SETTINGS[name].experiments["uniform"]().dataset.mean
    loader = f"settings/{name}/loader/train/0"
    assert f"{loader}: missing 0/theirs/{script}/resnet32/{ratio}" in report
    assert f"{loader}: unexpected 0/ours/{tmp_path}/{mean}/{ratio}" in report
    index = f"settings/{name}/loader/index"
    assert record[index].tolist() == pytest.approx(mean)
    assert not [line for line in report if index in line]


def upstream_loaders(
    script: object,
    setting: reference.Setting,
    *,
    imbalance_ratio: float,
) -> tuple[Batches, Batches]:
    """Stand in for the script's loaders: one batch named by their inputs."""
    return keyed_passes("theirs", script, setting.arch, imbalance_ratio)


def port_loaders(
    directory: Path,
    factory: Callable[[], VisionTrainLoop],
    *,
    imbalance_ratio: float,
) -> tuple[Batches, Batches]:
    """Stand in for the port's loaders: one batch named by their inputs."""
    return keyed_passes("ours", directory, factory().dataset.mean, imbalance_ratio)


def keyed_passes(name: str, *inputs: object) -> tuple[Batches, Batches]:
    """Stand in for loaders: one training batch named by their inputs."""
    return [[Keyed(name)(*inputs)]], []


def decoded(passes: Batches, dataset: Cifar100Data.Config) -> dict[str, Tensor]:
    """Stand in for the decoder: the statistics it reads the batches with."""
    return {"loader/index": torch.tensor(dataset.mean) * len(passes)}


def test_capture_settings_joins_every_settings_runs(tmp_path: Path) -> None:
    sides = settings_sides()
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
        *per_setting[:2],
        "settings/resnet32-cifar10lt/loader/train/0: 0/label: 2/2 differ",
        *per_setting[2:],
        *(f"settings/{s}/x: 2/2 differ" for s in sorted(reference.SETTINGS)),
        "lockstep/vgg16bn-cifar100lt/uniform/1: w: 2/2 differ",
    ]


def test_the_full_size_comparison_runs_both_networks_in_the_same_mode() -> None:
    networks = [
        torch.nn.Sequential(
            torch.nn.BatchNorm2d(3),
            torch.nn.Flatten(),
            torch.nn.Linear(3 * 8 * 10, 4),
        )
        for _ in range(2)
    ]
    ours, theirs = networks
    trace = upstream.Trace()
    trace.main.state = {k: v.clone() for k, v in ours.state_dict().items()}
    script = cast(
        "upstream.Script",
        SimpleNamespace(BasicBlock=torch.nn.Identity, ResNet=Returning(theirs)),
    )
    sides = ScriptedSides(
        {vision_reference.full_step: Returning(SimpleNamespace(model=ours))},
    )
    assert capture_reference.compare_full_size(script, trace, sides=sides) == []
    with torch.no_grad():
        ours[2].get_parameter("bias").add_(1)
    report = capture_reference.compare_full_size(script, trace, sides=sides)
    assert {"2.bias: 4/4 differ", "forward/train: 8/8 differ"} <= set(report)


def test_the_real_cut_is_compared_with_the_ports_cut_of_the_same_labels() -> None:
    label = torch.tensor([0, 1, 0, 1, 0, 0])
    indices, counts = long_tail_indices(
        label,
        imbalance_ratio=reference.RATIO,
        num_classes=reference.CLASSES,
        seed=vision_reference.SEED,
    )
    script, cifar100 = cast("upstream.Script", object()), Path("cifar")
    cuts = {(script, cifar100): (indices, counts, label)}
    sides = ScriptedSides({upstream.real_subset: functools.partial(looked_up, cuts)})
    assert capture_reference.compare_real(script, cifar100, sides=sides) == []


def looked_up[*Ts, T](values: Mapping[tuple[*Ts], T], *inputs: *Ts) -> T:
    """Stand in for a step: the value kept for its inputs."""
    return values[inputs]


def scripted_sides(trace: upstream.Trace) -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its variant."""
    theirs: tuple[Batches, Batches] = ([[{"label": torch.zeros(2)}]], [])
    ours: tuple[Batches, Batches] = ([[{"label": torch.ones(2)}]], [])
    no_counts: dict[str, Tensor] = {}
    return ScriptedSides(
        {
            upstream.variants: Returning({"uniform": "uniform", "other": "other"}),
            upstream.trace_main: Returning(trace),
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


def test_capture_records_every_run_of_its_own_script_and_trace(tmp_path: Path) -> None:
    sides = scripted_sides(upstream.Trace(indices=torch.arange(3))).replacing(
        {
            upstream.upstream_lockstep: lockstep_run,
            upstream.upstream_batches: functools.partial(keyed_passes, "batch"),
            upstream.upstream_weights: weighed,
            upstream.upstream_subset: Keyed("subset"),
            upstream.upstream_record: joined,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, cifar100=None, sides=sides)
    assert captured.record.keys() == {
        "trace of 3",
        "weights/uniform/other",
        "lockstep/uniform/uniform/3",
        "lockstep/other/other/3",
        "subset/uniform",
        "batch/uniform",
        "settings/x",
    }


def lockstep_run(script: str, name: str, trace: upstream.Trace) -> Lockstep:
    """Stand in for a script's lockstep: a value named by its inputs, and no states."""
    return Keyed("lockstep")(script, name, len(trace.indices)), []


def weighed(scripts: dict[str, str]) -> dict[str, Tensor]:
    """Stand in for the weightings: one value, named by every script."""
    return Keyed("weights")(*scripts.values())


def joined(
    trace: upstream.Trace,
    weights: dict[str, Tensor],
    lockstep: dict[str, Lockstep],
    subset: dict[str, Tensor],
    train: Batches,
) -> dict[str, Tensor]:
    """Stand in for the script's record: every value it is given, and the trace's."""
    record = {f"trace of {len(trace.indices)}": torch.zeros(2)} | weights | subset
    for values, _ in lockstep.values():
        record |= values
    return record | train[0][0]


def test_capture_runs_both_sides_in_the_directories_it_is_given(tmp_path: Path) -> None:
    root, scratch, cifar100 = (tmp_path / name for name in ("root", "scratch", "cifar"))
    script = f"uniform of {root} in {scratch}"
    trace = upstream.Trace(indices=torch.arange(3))
    sides = scripted_sides(trace).replacing(
        {
            upstream.variants: directory_scripts,
            upstream.trace_main: {script: trace}.__getitem__,
            upstream.upstream_batches: functools.partial(keyed_passes, "theirs"),
            reference.loader_batches: functools.partial(keyed_passes, "ours"),
            reference.port_record: Keyed("port"),
            capture_reference.compare_full_size: full_size_differs,
            capture_reference.compare_real: real_differs,
            capture_reference.capture_settings: settings_differ,
        },
    )
    captured = capture_reference.capture(root, scratch, cifar100=cifar100, sides=sides)
    assert {
        f"{script} of 3 differs",
        f"unexpected port/{scratch}",
        f"loader/train/0: missing 0/theirs/{script}",
        f"loader/train/0: unexpected 0/ours/{scratch}",
        f"{script} differs on {cifar100}",
        f"{script} differs in {scratch}",
    } <= set(captured.report)


def directory_scripts(root: Path, scratch: Path) -> dict[str, str]:
    """Stand in for the scripts: the pristine one, named by its directories."""
    return {"uniform": f"uniform of {root} in {scratch}"}


def full_size_differs(
    script: str,
    trace: upstream.Trace,
    *,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for the full network's comparison: one line naming its inputs."""
    del sides
    return [f"{script} of {len(trace.indices)} differs"]


def real_differs(script: str, cifar100: Path, *, sides: CaptureSides) -> list[str]:
    """Stand in for the real split's comparison: one line naming its inputs."""
    del sides
    return [f"{script} differs on {cifar100}"]


def settings_differ(
    scripts: dict[str, str],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for the other settings: no values, and a line per script."""
    del sides
    return {}, [f"{script} differs in {scratch}" for script in scripts.values()]


@pytest.mark.parametrize("real", [False, True], ids=["no-real", "real"])
def test_capture_joins_both_sides_and_every_setting(
    tmp_path: Path,
    *,
    real: bool,
) -> None:
    sides = scripted_sides(upstream.Trace(indices=torch.arange(3)))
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
    sides = ScriptedSides({capture_reference.capture: captured_from})
    root, out, cifar100 = tmp_path / "root", tmp_path / "out", tmp_path / "cifar"
    argv = ["--root", str(root), "--out", str(out)]
    argv += ["--cifar100", str(cifar100)] if real else []
    assert capture_reference.main(argv, sides=sides) == 0
    given = "cifar" if real else None
    assert read_tensors(out / "reference.pt").keys() == {f"x/{root}/True/{given}"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/a"}


def captured_from(
    root: Path,
    scratch: Path,
    *,
    cifar100: Path | None,
    sides: CaptureSides,
) -> vision_reference.Captured:
    """Stand in for the capture: a value named by the paths and if scratch exists."""
    del sides
    return vision_reference.Captured(
        record=Keyed("x")(root, scratch.is_dir(), cifar100 and cifar100.name)
        | {"settings/a": torch.ones(2)},
        sites={},
        report=[],
    )


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
