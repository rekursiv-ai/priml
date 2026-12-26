"""Tests for the ``optimization-gradient-compression`` capture, against a stand-in clone.

The stand-in's network, loaders and baseline compressors differ from the real
ones, so a capture of it must name those and nothing it shares with the port's
recipe: the pristine compressor, the schedule and the evaluation cadence.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import functools

import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.opt.gradient_compression import reference, upstream
from priml.baselines.mlsbench.opt.gradient_compression.scripts import capture_reference
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.data import Cifar100Data
    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
    from priml.baselines.mlsbench.dl.vision.upstream import Batches


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(2)]
    return {f"lockstep/{name}/loss": torch.ones(2)}


def full_size_differs(
    name: str,
    theirs: dict[str, Tensor],
    *,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for a full network's comparison: one line per tensor of the setting."""
    del sides
    return [f"{name}: {key} differs" for key in theirs]


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its compressor."""
    zero = {"w": torch.zeros(2)}
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.variants: Returning(
                {name: name for name in reference.COMPRESSORS},
            ),
            upstream.upstream_compressor: Returning({"compressor/x": torch.zeros(2)}),
            upstream.upstream_network: Returning(({"draws/x": torch.zeros(2)}, zero)),
            upstream.upstream_lockstep: Returning(
                ({"lockstep/x/loss": torch.zeros(2)}, [zero] * 2),
            ),
            upstream.upstream_trace: Returning({"schedule/x": torch.zeros(2)}),
            upstream.upstream_metrics: Returning({"metric/x": torch.zeros(2)}),
            upstream.upstream_transforms: Returning({"transform/x": torch.zeros(2)}),
            upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            upstream.upstream_sites: Returning({"rand_like@x": 1}),
            vision_reference.decode_batches: Returning({"loader/x": torch.zeros(2)}),
            capture_reference.compare_full_size: full_size_differs,
            reference.port_record: Returning({"compressor/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            reference.loader_batches: Returning(([[moved]], [[batch]])),
            reference.draw_sites: Returning({"rand_like@y": 1}),
        },
    )


def test_capture_records_every_run_of_its_own_script_and_setting(
    tmp_path: Path,
) -> None:
    sides = scripted_sides().replacing(
        {
            upstream.upstream_compressor: Keyed("compressor"),
            upstream.upstream_network: functools.partial(keyed_run, "network"),
            upstream.upstream_lockstep: functools.partial(keyed_run, "lockstep"),
            upstream.upstream_trace: Keyed("trace"),
            upstream.upstream_metrics: Keyed("metrics"),
            upstream.upstream_transforms: Keyed("transforms"),
            upstream.upstream_batches: functools.partial(keyed_passes, "batch"),
            vision_reference.decode_batches: decoded,
        },
    )
    record = capture_reference.capture(tmp_path, tmp_path, sides=sides).record
    images = f"batch/none/cifar100/{reference.SETTINGS['exp004']().dataset.mean}"
    assert record.keys() == {
        *(f"compressor/{name}/{name}" for name in reference.COMPRESSORS),
        *(f"network/none/{setting}" for setting in reference.SETTINGS),
        *(f"lockstep/{name}/{name}" for name in reference.COMPRESSORS),
        *(f"{run}/none" for run in ("trace", "metrics", "transforms")),
        images,
    }
    assert torch.equal(record[images], vision_reference.synthetic_split()[0])


def keyed_run(name: str, *inputs: object) -> tuple[dict[str, Tensor], list[object]]:
    """Stand in for a run: a value named by its inputs, and no states."""
    return Keyed(name)(*inputs), []


def keyed_passes(name: str, *inputs: object) -> tuple[Batches, Batches]:
    """Stand in for loaders: one training batch named by their inputs."""
    return [[Keyed(name)(*inputs)]], [[]]


def decoded(
    passes: Batches,
    *,
    config: Cifar100Data.Config,
    source: Tensor,
) -> dict[str, Tensor]:
    """Stand in for the decoder: the source, named by the batch and its statistics."""
    return {f"{name}/{config.mean}": source for name in passes[0][0]}


def test_capture_runs_both_sides_in_the_directories_it_is_given(tmp_path: Path) -> None:
    root, scratch = tmp_path / "root", tmp_path / "scratch"
    sides = scripted_sides().replacing(
        {
            upstream.variants: directory_scripts,
            upstream.upstream_batches: functools.partial(keyed_passes, "theirs"),
            upstream.upstream_sites: named_site,
            reference.loader_batches: functools.partial(keyed_passes, "ours"),
            reference.port_record: port_run,
            reference.draw_sites: named_site,
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    none, qsgd = (f"{name} of {root} in {scratch}" for name in ("none", "qsgd"))
    assert captured.sites == {
        "reference": {f"{none}, {qsgd}": 1},
        "port": {str(scratch): 1},
    }
    assert f"unexpected port/{scratch}" in captured.report
    for name, dataset in (("exp000", "cifar10"), ("exp004", "cifar100")):
        loader = f"{name}/loader/train/0"
        assert f"{loader}: missing 0/theirs/{none}/{dataset}" in captured.report
        assert f"{loader}: unexpected 0/ours/{name}/{scratch}" in captured.report


def directory_scripts(root: Path, scratch: Path) -> dict[str, str]:
    """Stand in for the scripts: each named by its compressor and directories."""
    return {name: f"{name} of {root} in {scratch}" for name in reference.COMPRESSORS}


def named_site(*inputs: object) -> dict[str, int]:
    """Stand in for a count of draws: one call site, named by the inputs."""
    return {", ".join(map(str, inputs)): 1}


def port_run(directory: Path, *, sides: CaptureSides) -> dict[str, Tensor]:
    """Stand in for the port's record: one value, named by its directory."""
    del sides
    return Keyed("port")(directory)


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert set(captured.record) == {
        "compressor/x",
        "draws/x",
        "lockstep/x/loss",
        "schedule/x",
        "metric/x",
        "transform/x",
        "loader/x",
    }
    assert captured.sites == {
        "reference": {"rand_like@x": 1},
        "port": {"rand_like@y": 1},
    }
    unreached = [
        f"reference: random call site {site} was never reached"
        for site in capture_reference.REQUIRED_UPSTREAM
        if site != "rand_like@"
    ] + [
        f"port: random call site {site} was never reached"
        for site in capture_reference.REQUIRED_PORT
    ]
    assert captured.report == [
        *(f"{name}: w differs" for name in reference.SETTINGS),
        "missing draws/x",
        "missing loader/x",
        "missing lockstep/x/loss",
        "missing metric/x",
        "missing schedule/x",
        "missing transform/x",
        "compressor/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.COMPRESSORS
            for step in (1, 2)
        ),
        *(
            f"{name}/loader/train/0: 0/media: 2/2 differ"
            for name in ("exp000", "exp004")
        ),
        *unreached,
    ]


def test_compare_full_size_names_the_setting_of_each_differing_tensor() -> None:
    model = torch.nn.Linear(2, 3)
    steps = {reference.SETTINGS["exp004"]: SimpleNamespace(model=model)}
    sides = ScriptedSides({reference.full_step: steps.__getitem__})
    theirs = {k: v.clone() for k, v in model.state_dict().items()}
    assert capture_reference.compare_full_size("exp004", theirs, sides=sides) == []
    theirs["bias"] = theirs["bias"] + 1
    assert capture_reference.compare_full_size("exp004", theirs, sides=sides) == [
        "exp004/bias: 3/3 differ",
    ]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({capture_reference.capture: captured_from})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    assert read_tensors(out / "reference.pt").keys() == {f"{root}/True"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def captured_from(
    root: Path,
    scratch: Path,
    *,
    sides: CaptureSides,
) -> vision_reference.Captured:
    """Stand in for the capture: a value named by the root and if scratch exists."""
    del sides
    return vision_reference.Captured(
        record={f"{root}/{scratch.is_dir()}": torch.zeros(2)},
        sites={"port": {"a@b.py:c": 2}},
        report=[],
    )


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
