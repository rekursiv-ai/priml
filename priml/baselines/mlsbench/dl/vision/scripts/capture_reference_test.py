"""Tests for the reference capture, against a stand-in clone of the benchmark.

The stand-in script has the reference's interface and a different network, so a
capture of it must report the network's mismatches and none of the components
whose recipe it shares with the port.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

import re

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference, upstream
from priml.baselines.mlsbench.dl.vision.experiments import exp000
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import RunSides
from priml.baselines.mlsbench.dl.vision.testing import Returning, ScriptedSides
from priml.baselines.mlsbench.dl.vision.upstream_test import write_clone
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """Write the stand-in clone and return its root."""
    root = tmp_path / "clone"
    write_clone(root)
    return root


def stand_in(clone: Path) -> tuple[upstream.Upstream, upstream.MainTrace]:
    """Return the stand-in script and a trace of its ``main``."""
    script = upstream.load_script(clone / upstream.PRISTINE)
    with upstream.hidden_accelerators():
        return script, upstream.trace_main(script)


def test_the_stand_in_shares_the_recipes_schedule_optimizer_and_loss_wiring(
    clone: Path,
) -> None:
    script, trace = stand_in(clone)
    record = upstream.upstream_record(script, trace, [])
    shared = {
        k: v for k, v in record.items() if k.startswith(("schedule/", "optimizer/"))
    }
    port = reference.schedule_record() | reference.optimizer_record()
    assert shared.keys() == port.keys()
    assert mismatches(shared, port) == []
    assert capture_reference.compare_wiring(trace) == []


def test_the_stand_in_differs_in_the_network_and_the_draws(clone: Path) -> None:
    script, trace = stand_in(clone)
    network = mismatches(upstream.upstream_network(script), reference.network_record())
    assert [line.split(":")[0] for line in network] == [
        "network/draws",
        "network/eval",
        "network/train",
    ]
    draws = mismatches({"draws/exp000": trace.draws}, reference.draws_record())
    assert draws == ["draws/exp000: 8/8 differ"]


def test_the_stand_in_loader_draws_other_streams_than_the_ports(
    clone: Path,
    tmp_path: Path,
) -> None:
    script, _ = stand_in(clone)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with upstream.hidden_accelerators():
        theirs = upstream.upstream_batches(script)
    report = capture_reference.compare_loaders(
        theirs,
        reference.loader_batches(scratch),
    )
    assert report
    assert all(line.startswith("loader/train/") for line in report)


def test_capture_assembles_both_sides_into_one_report(
    clone: Path,
    tmp_path: Path,
) -> None:
    """The port-side runs are tested above; here they are stored values, to test the glue."""
    stored = read_tensors(_DATA / "reference.pt")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sites = {"uniform_@nn/init.py:f": 1}
    settings = {"settings/x": torch.zeros(2)}
    sides = ScriptedSides(
        {
            reference.port_record: Returning(stored),
            reference.draw_sites: Returning(sites),
            reference.fmnist_draw_sites: Returning(sites),
            capture_reference.compare_full_size: Returning(["full size differs"]),
            capture_reference.compare_tiny_settings: Returning(["tiny differs"]),
            capture_reference.capture_settings: Returning(
                (settings, ["setting differs"]),
            ),
        },
    )
    captured = capture_reference.capture(clone, scratch, sides=sides)
    assert captured.record.keys() == stored.keys() | settings.keys() | {
        "transform/train",
        "transform/test",
    }
    assert captured.sites["port"] == captured.sites["port-fmnist"] == sites
    assert captured.sites["reference"]
    assert captured.sites["reference-fmnist"]
    lines = captured.report
    assert lines[:2] == ["full size differs", "tiny differs"]
    assert lines[-1] == "setting differs"
    assert any(line.startswith("fmnist port: random call site") for line in lines)
    assert [line for line in lines if line.startswith("network/")]
    assert [line for line in lines if line.startswith("loader/")]
    assert not [line for line in lines if line.startswith(("schedule/", "optimizer/"))]
    assert any(line.startswith("port: random call site") for line in lines)


def wired(classes: int) -> upstream.MainTrace:
    """Return a trace whose loss was told each of 200 epochs with ``classes`` classes."""
    trace = upstream.MainTrace()
    trace.configs = [
        {"num_classes": classes, "epoch": epoch, "total_epochs": 200}
        for epoch in range(200)
    ]
    return trace


def dataset_passes(dataset: str) -> tuple[upstream.Batches, upstream.Batches]:
    """Return one training pass whose labels name ``dataset``."""
    label = torch.tensor([len(dataset), sum(map(ord, dataset))])
    return [[{"label": label}]], []


def reference_passes(
    script: object,
    *,
    dataset: str,
) -> tuple[upstream.Batches, upstream.Batches]:
    """Stand in for the reference's loaders: a pass naming the dataset."""
    del script
    return dataset_passes(dataset)


def setting_passes(
    scratch: Path,
    name: str,
) -> tuple[upstream.Batches, upstream.Batches]:
    """Stand in for the port's loaders at a setting: a pass naming its dataset."""
    del scratch
    return dataset_passes(reference.SETTINGS[name].dataset)


def setting_differs(
    trace: object,
    name: str,
    *args: object,
    key: str | None = None,
    **kwargs: object,
) -> list[str]:
    """Stand in for a full network's comparison: one line naming its key."""
    del trace, args, kwargs
    return [f"settings/{key or name}/state: differs"]


def test_capture_settings_joins_each_captured_settings_comparisons(
    tmp_path: Path,
) -> None:
    traces = {
        name: wired(reference.SETTINGS[name].classes) for name in reference.CAPTURED
    }
    record = {"settings/a/draws": torch.arange(2)}
    port = {"settings/a/draws": torch.arange(3)}
    sides = ScriptedSides(
        {
            upstream.upstream_settings: Returning((traces, record)),
            reference.settings_record: Returning(port),
            capture_reference.compare_setting: setting_differs,
            upstream.upstream_batches: reference_passes,
            reference.setting_batches: setting_passes,
        },
    )
    script = cast(upstream.Upstream, object())
    got, report = capture_reference.capture_settings(script, tmp_path, sides=sides)
    assert got is record
    assert report == [
        *mismatches(record, port),
        *(f"settings/{name}/state: differs" for name in reference.CAPTURED),
    ]


class Initializer:
    """Stands in for a script whose initialization zeroes every parameter."""

    def initialize_weights(self, model: torch.nn.Module) -> None:
        """Zero ``model``'s parameters."""
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()


def pooled(fill: float) -> torch.nn.Module:
    """Return a pooled linear classifier of three channels, every parameter ``fill``."""
    model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(3, 2),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(fill)
    return model


def test_compare_tiny_settings_reports_each_setting_under_its_name() -> None:
    script = cast(upstream.Upstream, Initializer())
    sides = ScriptedSides(
        {
            upstream.tiny_model: Returning(pooled(1.0)),
            reference.tiny_step: Returning(SimpleNamespace(model=pooled(0.0))),
        },
    )
    assert capture_reference.compare_tiny_settings(script, sides=sides) == []
    sides = ScriptedSides(
        {
            upstream.tiny_model: Returning(pooled(1.0)),
            reference.tiny_step: Returning(SimpleNamespace(model=pooled(0.5))),
        },
    )
    report = capture_reference.compare_tiny_settings(script, sides=sides)
    assert {line.split(": ")[0] for line in report} == {
        "tiny/vgg16bn-cifar100",
        "tiny/mobilenetv2-fmnist",
    }


def keyed_network(
    script: object,
    setting: str,
    *,
    key: str,
    build: object,
) -> tuple[upstream.MainTrace, dict[str, torch.Tensor]]:
    """Stand in for a setting's run: the shallowest network's draws under ``key``."""
    del script, setting, build
    return upstream.MainTrace(), {f"settings/{key}/draws": torch.zeros(2)}


VARIANTS: Final = {
    "a": cast(upstream.Upstream, object()),
    "b": cast(upstream.Upstream, object()),
}
"""Stand-in scripts of two variants; ``a`` is the pristine one."""


def variant_passes(
    script: object,
    *,
    dataset: str,
) -> tuple[upstream.Batches, upstream.Batches]:
    """Stand in for the reference's loaders: a pass naming the dataset and variant."""
    (train,), test = dataset_passes(dataset)
    return [[{"label": train[0]["label"] + (script is VARIANTS["b"])}]], test


def task_record(
    experiments: dict[str, dict[str, object]],
    scratch: Path,
) -> dict[str, torch.Tensor]:
    """Stand in for the port's record: each variant's draws at each setting."""
    del scratch
    return {
        f"settings/{setting}/{name}/draws": torch.zeros(2)
        for setting, names in experiments.items()
        for name in names
    }


def test_compare_task_settings_runs_each_variant_and_each_non_cifar100_loader(
    tmp_path: Path,
) -> None:
    experiments = {
        "vgg16bn-cifar100": {"a": exp000},
        "mobilenetv2-fmnist": {"a": exp000, "b": exp000},
    }
    sides = ScriptedSides(
        {
            upstream.upstream_setting: keyed_network,
            capture_reference.compare_setting: setting_differs,
            upstream.upstream_batches: variant_passes,
            reference.decode_batches: decoded_labels,
            reference.setting_batches: setting_passes,
            reference.task_settings_record: task_record,
        },
    )
    # The pristine script is not the last variant, so a loader run on whichever
    # variant the loop ended on is caught.
    record, report = capture_reference.compare_task_settings(
        VARIANTS,
        experiments,
        tmp_path,
        pristine="a",
        sides=sides,
    )
    loader = "settings/mobilenetv2-fmnist/loader/label"
    assert torch.equal(record[loader], dataset_passes("fmnist")[0][0][0]["label"])
    assert report == [
        "settings/vgg16bn-cifar100/a/state: differs",
        "settings/mobilenetv2-fmnist/a/state: differs",
        "settings/mobilenetv2-fmnist/b/state: differs",
        f"missing {loader}",
    ]


def decoded_labels(
    passes: upstream.Batches,
    **kwargs: object,
) -> dict[str, torch.Tensor]:
    """Stand in for decoding a loader: the first batch's labels."""
    del kwargs
    return {"loader/label": passes[0][0]["label"]}


def test_run_prints_the_report_and_writes_nothing_when_something_differs(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    result = reference.Captured(record={}, sites={}, report=["a differs", "b differs"])
    out = tmp_path / "out"
    assert (
        capture_reference.run(
            Returning(result),
            out,
            write=capture_reference.write_goldens,
        )
        == 1
    )
    assert (
        capsys.readouterr().out
        == "a differs\nb differs\n2 mismatches; nothing written.\n"
    )
    assert not out.exists()


def test_run_writes_the_goldens_when_every_comparison_is_exact(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    record = {
        "transform/train": torch.zeros(2),
        "transform/test": torch.ones(2),
        "transform/fmnist/train": torch.zeros(3),
        "transform/fmnist/test": torch.ones(3),
        "settings/a/draws": torch.arange(2),
        "x": torch.arange(3),
    }
    result = reference.Captured(
        record=record,
        sites={"port": {"a@b.py:c": 2}},
        report=[],
    )
    out = tmp_path / "out"
    assert (
        capture_reference.run(
            Returning(result),
            out,
            write=capture_reference.write_goldens,
        )
        == 0
    )
    assert f"0 mismatches; wrote 6 values to {out}." in capsys.readouterr().out
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/a/draws"}
    assert read_tensors(out / "reference_fmnist_train_pipeline.pt").keys() == {
        "transform/fmnist/train",
    }
    assert read_tensors(out / "reference_fmnist_test_pipeline.pt").keys() == {
        "transform/fmnist/test",
    }
    assert read_tensors(out / "reference_train_pipeline.pt").keys() == {
        "transform/train",
    }
    assert read_tensors(out / "reference_test_pipeline.pt").keys() == {"transform/test"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def test_a_golden_over_the_ceiling_is_refused_and_writes_nothing(
    tmp_path: Path,
) -> None:
    previous = tmp_path / "reference.pt"
    previous.write_bytes(b"previous")
    record = {
        "transform/train": torch.zeros(capture_reference.CEILING),
        "transform/test": torch.zeros(2),
        "transform/fmnist/train": torch.zeros(2),
        "transform/fmnist/test": torch.zeros(2),
    }
    with pytest.raises(ValueError, match=re.escape("reference_train_pipeline.pt is")):
        capture_reference.write_goldens(
            tmp_path,
            reference.Captured(record=record, sites={}, report=[]),
        )
    assert previous.read_bytes() == b"previous"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["reference.pt"]


def test_a_run_whose_golden_is_refused_prints_why_and_fails(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(capture_reference.CEILING)}
    capture = ScratchCapture(reference.Captured(record=record, sites={}, report=[]))
    out = tmp_path / "out"
    assert capture_reference.run(capture, out, write=capture_reference.write_split) == 1
    assert capsys.readouterr().out.startswith("reference.pt is ")
    assert not out.exists()
    (scratch,) = capture.scratches
    assert scratch.name.startswith("capture-reference-")
    assert not scratch.exists()


class ScratchCapture:
    """Stands in for a capture: notes each scratch directory, which must exist."""

    def __init__(self, captured: reference.Captured) -> None:
        self.captured = captured
        self.scratches: list[Path] = []

    def __call__(self, scratch: Path) -> reference.Captured:
        """Note ``scratch`` and return the capture."""
        assert scratch.is_dir()
        self.scratches.append(scratch)
        return self.captured


def test_the_parser_requires_both_paths_and_describes_from_the_third_line() -> None:
    parsed = capture_reference.parser("Title.\n\nBody line.\nMore.")
    assert parsed.description == "Body line.\nMore."
    flags = cast(
        capture_reference.Flags,
        parsed.parse_args(["--root", "a", "--out", "b"]),
    )
    assert (flags.root, flags.out) == (Path("a"), Path("b"))
    for argv in (["--root", "a"], ["--out", "b"]):
        with pytest.raises(SystemExit):
            parsed.parse_args(argv)
    assert capture_reference.parser(None).description is None


def test_the_split_and_site_writers_place_each_value_in_its_golden(
    tmp_path: Path,
) -> None:
    captured = reference.Captured(
        record={"x": torch.zeros(2), "settings/a/y": torch.ones(2)},
        sites={"port": {"a@b.py:c": 2}},
        report=[],
    )
    capture_reference.write_split(tmp_path / "split", captured)
    assert read_tensors(tmp_path / "split/reference.pt").keys() == {"x"}
    assert read_tensors(tmp_path / "split/reference_settings.pt").keys() == {
        "settings/a/y",
    }
    capture_reference.write_with_sites(tmp_path / "sites", captured)
    assert read_tensors(tmp_path / "sites/reference.pt").keys() == {"x", "settings/a/y"}
    assert capture_reference.read_sites(tmp_path / "sites") == captured.sites


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {
        "transform/train": torch.zeros(2),
        "transform/test": torch.ones(2),
        "transform/fmnist/train": torch.zeros(3),
        "transform/fmnist/test": torch.ones(3),
        "x": torch.arange(3),
    }
    stand_in = Returning(reference.Captured(record=record, sites={}, report=[]))
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    (((given, scratch), keywords),) = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert given == root
    assert keywords == {"sides": sides}
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_test_pipeline.pt").keys() == {"transform/test"}


def test_help_describes_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="0"):
        capture_reference.main(["--help"], sides=RunSides())
    help_text = capsys.readouterr().out
    assert (
        "Capture the reference's values and prove the port reproduces them."
        in help_text
    )
    assert "--root" in help_text
    assert "--out" in help_text


def test_a_call_site_that_a_side_never_reached_is_reported_for_that_side() -> None:
    port: dict[str, int] = dict.fromkeys(capture_reference.REQUIRED_PORT, 1)
    reference_side: dict[str, int] = dict.fromkeys(
        capture_reference.REQUIRED_UPSTREAM,
        1,
    )
    assert capture_reference.check_sites(reference_side, port) == []
    del reference_side["rand@transforms/transforms.py"]
    port["randint@vision/data.py"] = 0
    assert capture_reference.check_sites(reference_side, port) == [
        "reference: random call site rand@transforms/transforms.py was never reached",
        "port: random call site randint@vision/data.py was never reached",
    ]
    assert capture_reference.check_sites(
        {"x@a.py:f": 1},
        {},
        required=(["x@a.py", "y@a.py"], ["z@b.py"]),
        prefix="main/v: ",
    ) == [
        "main/v: reference: random call site y@a.py was never reached",
        "main/v: port: random call site z@b.py was never reached",
    ]


def test_states_are_compared_in_registration_order_whatever_the_names() -> None:
    want = {"a": torch.arange(3.0), "b": torch.ones(2)}
    same = {"x": torch.arange(3.0), "y": torch.ones(2)}
    assert capture_reference.compare_states(want, same) == []
    off = {"x": torch.arange(3.0), "y": torch.nextafter(torch.ones(2), torch.zeros(2))}
    assert capture_reference.compare_states(want, off) == ["b: 2/2 differ"]
    assert capture_reference.compare_states(want, {"x": torch.arange(3.0)}) == [
        "state: 1 tensors against 2",
    ]


def test_the_loss_configuration_must_be_zero_based_over_200_epochs() -> None:
    trace = upstream.MainTrace()
    trace.configs = [
        {"num_classes": 100, "epoch": epoch, "total_epochs": 200}
        for epoch in range(200)
    ]
    assert capture_reference.compare_wiring(trace) == []
    trace.configs[0]["epoch"] = 1
    assert capture_reference.compare_wiring(trace) == [
        "main: loss configuration differs",
    ]


def test_the_loss_configuration_is_checked_against_the_settings_classes() -> None:
    trace = upstream.MainTrace()
    trace.configs = [
        {"num_classes": 10, "epoch": epoch, "total_epochs": 200} for epoch in range(200)
    ]
    assert capture_reference.compare_wiring(trace, classes=10) == []
    assert capture_reference.compare_wiring(trace) == [
        "main: loss configuration differs",
    ]


def shallow(factory: Callable[[], reference.VisionLoop]) -> VisionTrainStep:
    """Build ``factory``'s step one block per stage, in place of the full network."""
    return reference.tiny_step(
        factory,
        blocks=(1, 1, 1),
        classes=reference.CLASSES,
        epochs=reference.EPOCHS,
    )


def test_a_setting_whose_network_differs_is_reported_by_name(clone: Path) -> None:
    """The full MobileNetV2 is compared only in the capture; here the port's is shallow."""
    pristine = upstream.load_script(clone / upstream.PRISTINE)
    with upstream.hidden_accelerators():
        trace, _ = upstream.upstream_setting(pristine, "mobilenetv2-fmnist")
    sides = ScriptedSides({reference.full_step: shallow})
    report = capture_reference.compare_setting(trace, "mobilenetv2-fmnist", sides=sides)
    assert report[0].startswith("settings/mobilenetv2-fmnist/state: state: ")
    keyed = capture_reference.compare_setting(
        trace,
        "mobilenetv2-fmnist",
        reference.SETTINGS["mobilenetv2-fmnist"].experiment,
        key="mobilenetv2-fmnist/x",
        sides=sides,
    )
    assert keyed[0].startswith("settings/mobilenetv2-fmnist/x/state: state: ")


def test_an_upstream_setting_record_is_keyed_as_asked(clone: Path) -> None:
    pristine = upstream.load_script(clone / upstream.PRISTINE)
    with upstream.hidden_accelerators():
        _, record = upstream.upstream_setting(
            pristine,
            "resnet110-cifar100",
            key="resnet110-cifar100/x",
        )
    assert set(record) == {
        f"settings/resnet110-cifar100/x/{part}" for part in ("draws", "train", "eval")
    }


def test_loader_passes_are_compared_pixel_by_pixel() -> None:
    batch = {"media": torch.zeros(2, 3), "label": torch.arange(2)}
    passes = ([[batch]], [[batch]])
    assert capture_reference.compare_loaders(passes, passes) == []
    moved = {
        "media": torch.nextafter(batch["media"], torch.ones(2, 3)),
        "label": batch["label"],
    }
    assert capture_reference.compare_loaders(passes, ([[moved]], [[batch]])) == [
        "loader/train/0: 0/media: 6/6 differ",
    ]


def test_a_lockstep_comparison_runs_the_port_it_is_given() -> None:
    state = {"w": torch.zeros(2)}
    calls: list[str] = []

    def run(
        name: str,
        *,
        states: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        calls.append(name)
        states.append({"w": torch.ones(2)})
        return {}

    report = capture_reference.compare_lockstep({"x": ({}, [state])}, run=run)
    assert calls == ["x"]
    assert report == ["lockstep/x/1: w: 2/2 differ"]
    report = capture_reference.compare_lockstep({"x": ({}, [state] * 3)}, run=run)
    assert report == ["lockstep/x: 1 updates against 3", "lockstep/x/1: w: 2/2 differ"]


def test_the_full_size_comparison_names_a_network_that_has_another_shape(
    clone: Path,
) -> None:
    pristine = upstream.load_script(clone / upstream.PRISTINE)
    with upstream.hidden_accelerators():
        trace = upstream.trace_main(pristine)
    report = capture_reference.compare_full_size(pristine, trace)
    assert report[0].startswith("state: ")
    assert report[0].endswith(f"against {len(trace.state)}")
    assert [line.split(":")[0] for line in report[1:]] == [
        "forward/train",
        "forward/eval",
    ]


def test_the_sites_file_reads_back_as_written(tmp_path: Path) -> None:
    sites = {"reference": {"a@b.py:c": 2, "d@e.py:f": 1}, "port": {"a@b.py:c": 3}}
    capture_reference.write_sites(tmp_path, sites)
    assert capture_reference.read_sites(tmp_path) == sites


def test_sites_are_reached_when_both_sides_reach_them_and_the_port_replays(
    tmp_path: Path,
) -> None:
    sites = {"reference": {"draw@a.py:f": 1}, "port": {"draw@b.py:g": 2}}
    capture_reference.write_sites(tmp_path, sites)
    reached = (["draw@a.py"], ["draw@b.py"])
    capture_reference.assert_sites_reached(
        tmp_path,
        port=lambda: {"draw@b.py:g": 2},
        required=reached,
    )
    with pytest.raises(
        AssertionError,
        match=re.escape("port: random call site draw@c.py"),
    ):
        capture_reference.assert_sites_reached(
            tmp_path,
            port=lambda: {"draw@b.py:g": 2},
            required=(["draw@a.py"], ["draw@c.py"]),
        )
    with pytest.raises(AssertionError, match="replays"):
        capture_reference.assert_sites_reached(
            tmp_path,
            port=lambda: {"draw@b.py:g": 3},
            required=reached,
        )


def test_a_score_in_both_sets_of_an_auc_is_reported() -> None:
    record = {
        "a/member": torch.tensor([0.25, 0.5, 0.5]),
        "a/nonmember": torch.tensor([0.125, 0.75]),
        "b/member": torch.tensor([0.25, 0.5]),
        "b/nonmember": torch.tensor([0.5, 0.375]),
    }
    pairs = {"a/member": "a/nonmember", "b/member": "b/nonmember"}
    assert capture_reference.shared_scores(record, pairs=pairs) == [
        "b/member: 1 scores also in b/nonmember; their order is the host's",
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
