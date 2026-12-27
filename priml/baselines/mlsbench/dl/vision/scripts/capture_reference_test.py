"""Tests for the reference capture, against a stand-in clone of the benchmark.

The stand-in script has the reference's interface and a different network, so a
capture of it must report the network's mismatches and none of the components
whose recipe it shares with the port.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, override

import re

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference, upstream
from priml.baselines.mlsbench.dl.vision.experiments import exp000
from priml.baselines.mlsbench.dl.vision.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision.sides import RunSides
from priml.baselines.mlsbench.dl.vision.testing import Returning, ScriptedSides
from priml.baselines.mlsbench.dl.vision.upstream_test import write_clone
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from priml.baselines.mlsbench.dl.vision.data import Cifar100Data
    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
    from priml.baselines.mlsbench.dl.vision.testing import CaptureMain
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
    sites = {"uniform_@nn/init.py:f": 1}
    sides = clone_sides(stored, sites=sites)
    captured = capture_reference.capture(clone, tmp_path, sides=sides)
    assert captured.record.keys() == stored.keys() | {
        "settings/x",
        "transform/train",
        "transform/test",
    }
    assert captured.sites["port"] == captured.sites["port-fmnist"] == sites
    assert captured.sites["reference"]
    assert captured.sites["reference-fmnist"]
    lines = captured.report
    assert lines[:2] == ["full size: 4 tensors of 4 differ", "tiny ResNet differs"]
    assert lines[-1] == "setting ResNet differs"
    assert any(line.startswith("fmnist port: random call site") for line in lines)
    assert [line for line in lines if line.startswith("network/")]
    assert [line for line in lines if line.startswith("loader/")]
    assert not [line for line in lines if line.startswith(("schedule/", "optimizer/"))]
    assert any(line.startswith("port: random call site") for line in lines)


def test_capture_records_the_training_passes(clone: Path, tmp_path: Path) -> None:
    passes = named_passes("train")[0], named_passes("test")[0]
    sides = clone_sides({}, sites={}).replacing(
        {
            upstream.upstream_batches: Returning(passes),
            upstream.upstream_record: first_labels,
            reference.loader_batches: Returning(passes),
        },
    )
    captured = capture_reference.capture(clone, tmp_path, sides=sides)
    assert torch.equal(captured.record["loader/label"], signature("train"))


def first_labels(
    script: object,
    trace: object,
    train_batches: upstream.Batches,
) -> dict[str, torch.Tensor]:
    """Stand in for the reference's record: the first training batch's labels."""
    del script, trace
    return {"loader/label": train_batches[0][0]["label"]}


def clone_sides(
    record: dict[str, torch.Tensor],
    *,
    sites: dict[str, int],
) -> ScriptedSides:
    """Return sides that run the clone's script, and give the port ``record``."""
    return ScriptedSides(
        {
            reference.port_record: partial(after_writing, value=record),
            reference.draw_sites: partial(after_writing, value=sites),
            reference.fmnist_draw_sites: partial(after_writing, value=sites),
            capture_reference.compare_full_size: full_size_differs,
            capture_reference.compare_tiny_settings: tiny_differs,
            capture_reference.capture_settings: settings_differ,
        },
    )


def after_writing[T](directory: Path, *, value: T) -> T:
    """Stand in for a run that writes its split to ``directory``, then gives ``value``."""
    (directory / "split").touch()
    return value


def full_size_differs(
    script: upstream.Upstream,
    trace: upstream.MainTrace,
) -> list[str]:
    """Stand in for the full-size comparison: the trace's state against the network's."""
    state = script.build_model("resnet56", 100).state_dict()
    return [f"full size: {len(trace.state)} tensors of {len(state)} differ"]


def tiny_differs(script: upstream.Upstream, *, sides: CaptureSides) -> list[str]:
    """Stand in for the shallowest networks' comparison: one line naming a network."""
    network = sides(script.build_model, "vgg16bn", reference.CLASSES)
    return [f"tiny {type(network).__name__} differs"]


def settings_differ(
    script: upstream.Upstream,
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Stand in for the settings' capture: one value, one line naming a network."""
    network = sides(script.build_model, "vgg16bn", 100)
    record = after_writing(scratch, value={"settings/x": torch.zeros(2)})
    return record, [f"setting {type(network).__name__} differs"]


def signature(name: str) -> torch.Tensor:
    """Return two numbers that tell ``name`` from the tests' other names."""
    return torch.tensor([len(name), sum(map(ord, name))])


def named_scripts(names: Iterable[str]) -> dict[str, upstream.Upstream]:
    """Return a stand-in script per variant: its name."""
    return {name: cast(upstream.Upstream, name) for name in names}


def wired(classes: int) -> upstream.MainTrace:
    """Return a trace whose loss was told each of 200 epochs with ``classes`` classes."""
    trace = upstream.MainTrace()
    trace.configs = [
        {"num_classes": classes, "epoch": epoch, "total_epochs": 200}
        for epoch in range(200)
    ]
    return trace


def named_passes(name: str) -> tuple[upstream.Batches, upstream.Batches]:
    """Return one training pass whose labels spell ``name``."""
    return [[{"label": signature(name)}]], []


def reference_passes(
    script: object,
    *,
    dataset: str = "cifar100",
) -> tuple[upstream.Batches, upstream.Batches]:
    """Stand in for the loaders of ``script``, itself a name, over ``dataset``."""
    return named_passes(f"{script} {dataset}")


def setting_passes(
    scratch: Path,
    name: str,
    *,
    pristine: str,
) -> tuple[upstream.Batches, upstream.Batches]:
    """Stand in for the port's loaders at a setting: the pristine script's passes."""
    dataset = reference.SETTINGS[name].dataset
    return after_writing(scratch, value=reference_passes(pristine, dataset=dataset))


def setting_differs(
    trace: upstream.MainTrace,
    name: str,
    factory: Callable[[], VisionTrainLoop] | None = None,
    *,
    key: str | None = None,
    sides: CaptureSides,
) -> list[str]:
    """Stand in for a full network's comparison: its key, classes and experiment."""
    port = sides(factory or reference.SETTINGS[name].experiment)
    classes = trace.configs[0]["num_classes"]
    experiment = f"{port.experiment_name} on {Path(port.dataset.working_dir).name}"
    return [f"settings/{key or name}: {classes} classes against {experiment}"]


def scripted_settings(
    script: object,
) -> tuple[dict[str, upstream.MainTrace], dict[str, torch.Tensor]]:
    """Stand in for the script's run of each setting: wired traces, one value."""
    traces = {
        name: wired(reference.SETTINGS[name].classes) for name in reference.CAPTURED
    }
    return traces, {"settings/a/draws": signature(str(script))}


def test_capture_settings_joins_each_captured_settings_comparisons(
    tmp_path: Path,
) -> None:
    port = {"settings/a/draws": torch.arange(3)}
    sides = ScriptedSides(
        {
            upstream.upstream_settings: scripted_settings,
            reference.settings_record: partial(after_writing, value=port),
            capture_reference.compare_setting: setting_differs,
            upstream.upstream_batches: reference_passes,
            reference.setting_batches: partial(setting_passes, pristine="script"),
        },
    )
    record, report = capture_reference.capture_settings(
        named_scripts(["script"])["script"],
        tmp_path,
        sides=sides,
    )
    expected = {"settings/a/draws": signature("script")}
    assert mismatches(expected, record) == []
    assert report == [
        *mismatches(expected, port),
        "settings/vgg16bn-cifar100: 100 classes against exp000 on cifar100",
        "settings/mobilenetv2-fmnist: 10 classes against exp000 on fmnist",
        "settings/resnet20-cifar10: 10 classes against exp000 on cifar10",
    ]


class Initializer:
    """Stands in for a script that builds every parameter one and initializes it zero."""

    def build_model(self, arch: str, num_classes: int) -> Pooled:
        """Build a network whose every parameter is one."""
        return Pooled(num_classes, fill=1.0, arch=arch)

    def initialize_weights(self, model: torch.nn.Module) -> None:
        """Zero ``model``'s parameters."""
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()


class Pooled(torch.nn.Module):
    """A pooled linear classifier, every parameter ``fill``.

    Its scores shift by one half in the mode ``shifted`` names, and its state
    names the ``arch`` it stands in for.
    """

    def __init__(
        self,
        classes: int,
        *,
        fill: float = 0.0,
        shifted: str = "",
        arch: str = "",
    ) -> None:
        super().__init__()
        self.arch = torch.nn.Buffer(signature(arch))
        self.head = torch.nn.Linear(3, classes)
        with torch.no_grad():
            for parameter in self.head.parameters():
                parameter.fill_(fill)
        self.shifted = shifted

    @override
    def forward(self, media: torch.Tensor) -> torch.Tensor:
        scores = self.head(media.mean(dim=(-2, -1)))
        mode = "train" if self.training else "eval"
        return scores + 0.5 if mode == self.shifted else scores


TINY_SETTINGS: Final = ("vgg16bn-cifar100", "mobilenetv2-fmnist")
"""The settings whose shallowest networks are compared whole."""


def tiny_network(script: upstream.Upstream, arch: str, classes: int) -> torch.nn.Module:
    """Stand in for the script's shallowest network, which the caller initializes."""
    return script.build_model(arch, classes)


def tiny_step(
    experiment: Callable[[], VisionTrainLoop],
    *,
    blocks: tuple[int, ...],
    classes: int,
    epochs: int,
    fill: float,
    shifted: str,
) -> SimpleNamespace:
    """Stand in for the port's step: a network of the arch ``experiment`` builds."""
    del blocks, epochs
    [arch] = [s.arch for s in reference.SETTINGS.values() if s.experiment == experiment]
    return SimpleNamespace(model=Pooled(classes, fill=fill, shifted=shifted, arch=arch))


@pytest.mark.parametrize(
    ("fill", "shifted", "parts"),
    [
        (0.0, "", []),
        (0.5, "", ["head.weight", "head.bias", "eval", "train"]),
        (0.0, "train", ["train"]),
        (0.0, "eval", ["eval"]),
    ],
    ids=["equal", "state", "train", "eval"],
)
def test_compare_tiny_settings_reports_the_state_and_each_modes_forward(
    fill: float,
    shifted: str,
    parts: list[str],
) -> None:
    sides = ScriptedSides(
        {
            upstream.tiny_model: tiny_network,
            reference.tiny_step: partial(tiny_step, fill=fill, shifted=shifted),
        },
    )
    script = cast(upstream.Upstream, Initializer())
    report = capture_reference.compare_tiny_settings(script, sides=sides)
    assert [line.rsplit(": ", 1)[0] for line in report] == [
        f"tiny/{name}: {part}" for name in TINY_SETTINGS for part in parts
    ]


def built_network(script: object, arch: str) -> Pooled:
    """Stand in for building the shallowest network of ``script``, itself a name."""
    return Pooled(2, arch=f"{script} {arch}")


def keyed_network(
    script: upstream.Upstream,
    setting: str,
    *,
    key: str,
    build: Callable[[upstream.Upstream, str], Pooled],
) -> tuple[upstream.MainTrace, dict[str, torch.Tensor]]:
    """Stand in for a setting's run: a wired trace, the built network's draws."""
    spec = reference.SETTINGS[setting]
    return wired(spec.classes), {f"settings/{key}/draws": build(script, spec.arch).arch}


def task_record(
    experiments: Mapping[str, Mapping[str, object]],
    scratch: Path,
) -> dict[str, torch.Tensor]:
    """Stand in for the port's record: each variant's draws at each setting."""
    record: dict[str, torch.Tensor] = {
        f"settings/{setting}/{name}/draws": built_network(
            name,
            reference.SETTINGS[setting].arch,
        ).arch
        for setting, names in experiments.items()
        for name in names
    }
    return after_writing(scratch, value=record)


def decoded_batches(
    passes: upstream.Batches,
    *,
    config: Cifar100Data.Config,
    source: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Stand in for decoding a loader: the first labels, the statistics, the images."""
    return {
        "loader/label": passes[0][0]["label"],
        "loader/mean": torch.tensor(config.mean),
        "loader/source": source,
    }


def test_compare_task_settings_joins_each_variant_and_each_non_cifar100_loader(
    tmp_path: Path,
) -> None:
    vgg, fmnist = (reference.SETTINGS[name] for name in TINY_SETTINGS)
    record, report = capture_reference.compare_task_settings(
        named_scripts(["a", "b"]),
        {
            "vgg16bn-cifar100": {"a": vgg.experiment},
            "mobilenetv2-fmnist": {"a": fmnist.experiment, "b": exp000},
        },
        tmp_path,
        pristine="a",
        build=built_network,
        sides=ScriptedSides(
            {
                upstream.upstream_setting: keyed_network,
                capture_reference.compare_setting: setting_differs,
                upstream.upstream_batches: reference_passes,
                reference.decode_batches: decoded_batches,
                reference.setting_batches: partial(setting_passes, pristine="a"),
                reference.task_settings_record: task_record,
            },
        ),
    )
    prefix = "settings/mobilenetv2-fmnist/loader/"
    loader = {
        f"{prefix}label": signature("a fmnist"),
        f"{prefix}mean": torch.tensor(fmnist.experiment().dataset.mean),
        f"{prefix}source": fmnist.split()[0],
    }
    assert mismatches(loader, {k: v for k, v in record.items() if k in loader}) == []
    assert report == [
        "settings/vgg16bn-cifar100/a: 100 classes against exp000 on cifar100",
        "settings/mobilenetv2-fmnist/a: 10 classes against exp000 on fmnist",
        "settings/mobilenetv2-fmnist/b: 10 classes against exp000 on cifar100",
        *(f"missing {key}" for key in loader),
    ]


def test_compare_task_settings_runs_the_initialized_shallowest_network_by_default(
    clone: Path,
    tmp_path: Path,
) -> None:
    pristine = upstream.load_script(clone / upstream.PRISTINE)
    setting = reference.SETTINGS["resnet110-cifar100"]
    record, _ = capture_reference.compare_task_settings(
        {"a": pristine},
        {"resnet110-cifar100": {"a": setting.experiment}},
        tmp_path,
        pristine="a",
        sides=ScriptedSides(
            {
                capture_reference.compare_setting: Returning(list[str]()),
                reference.task_settings_record: Returning(dict[str, torch.Tensor]()),
            },
        ),
    )
    expected = upstream.tiny_setting_record(
        pristine,
        setting.arch,
        "resnet110-cifar100/a",
        build=upstream.initialized_tiny,
    )
    assert mismatches(expected, record) == []


def edited_scripts(
    root: Path,
    scratch: Path,
    *,
    names: Iterable[str],
) -> dict[str, upstream.Upstream]:
    """Stand in for a task's ``variants``: copy the clone's script to ``scratch``."""
    (scratch / "script.py").write_bytes((root / "script.py").read_bytes())
    return named_scripts(names)


def write_script(directory: Path) -> Path:
    """Write the script ``edited_scripts`` reads and return its new clone's root."""
    root = directory / "clone"
    root.mkdir()
    (root / "script.py").touch()
    return root


def traced(script: object) -> upstream.MainTrace:
    """Stand in for tracing the ``main`` of ``script``, itself a name."""
    return upstream.MainTrace(state={"w": signature(str(script))}, settings={"lr": 0.5})


def script_updates(
    script: object,
    name: str,
    trace: upstream.MainTrace,
    *,
    arch: str = "resnet56",
    prefix: str = "",
) -> upstream.Lockstep:
    """Stand in for a task's lockstep: one update, at the traced rate, of ``arch``."""
    state = {"w": signature(f"{script} {arch}") * trace.settings["lr"]}
    return {f"{prefix or f'lockstep/{name}/'}loss": state["w"]}, [state]


def port_updates(
    name: str,
    *,
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Stand in for the port's lockstep, ``name`` a variant or ``<setting>/<variant>``."""
    setting, _, variant = name.rpartition("/")
    arch = reference.SETTINGS[setting].arch if setting else "resnet56"
    prefix = f"settings/{setting}/lockstep/{variant}/" if setting else ""
    record, updates = script_updates(
        variant,
        variant,
        upstream.MainTrace(settings={"lr": 0.5}),
        arch=arch,
        prefix=prefix,
    )
    states += updates
    return record


def port_losses(names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Return the loss the port's lockstep records for each of ``names``."""
    return {k: v for name in names for k, v in port_updates(name, states=[]).items()}


def script_record(
    scripts: Mapping[str, object],
    traces: Mapping[str, upstream.MainTrace],
    lockstep: Mapping[str, upstream.Lockstep],
) -> dict[str, torch.Tensor]:
    """Stand in for a task's record: each script's layer, draws and losses."""
    record = {f"layer/{name}": signature(str(s)) for name, s in scripts.items()}
    record |= {f"draws/{name}": trace.state["w"] for name, trace in traces.items()}
    return record | {k: v for loss, _ in lockstep.values() for k, v in loss.items()}


def port_record(names: Iterable[str]) -> dict[str, torch.Tensor]:
    """Return what the port records of variants equal to the scripts of their names."""
    variants = list(names)
    record = {
        f"{part}/{n}": signature(n) for part in ("layer", "draws") for n in variants
    }
    return record | port_losses(variants)


def network_differs(
    script: object,
    trace: upstream.MainTrace,
    *,
    port: str,
) -> list[str]:
    """Stand in for a full network's comparison: the script's and its trace's ``port``."""
    ours = signature(port)
    return mismatches(
        {"state": trace.state["w"], "forward": signature(str(script))},
        {"state": ours, "forward": ours},
    )


def task_settings(
    scripts: Mapping[str, object],
    experiments: dict[str, dict[str, Callable[[], VisionTrainLoop]]],
    scratch: Path,
    *,
    pristine: str,
    sides: CaptureSides,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Stand in for the settings' comparison: each network, the pristine loaders."""
    record = {
        f"settings/{setting}/{name}/draws": built_network(
            scripts[name],
            reference.SETTINGS[setting].arch,
        ).arch
        for setting, names in experiments.items()
        for name in names
    }
    report = mismatches(record, task_record(experiments, scratch))
    passes, _ = sides(reference_passes, scripts[pristine])
    return record | {"settings/loader": passes[0][0]["label"]}, report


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
    out = tmp_path / "missing" / "out"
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


def test_a_golden_may_fill_the_ceiling_and_replaces_the_one_before(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    golden = tmp_path / "x.pt"
    capture_reference.write_records(tmp_path, {"x.pt": {"x": torch.zeros(3)}})
    size = golden.stat().st_size
    monkeypatch.setattr(capture_reference, "CEILING", size)
    capture_reference.write_records(tmp_path, {"x.pt": {"x": torch.ones(3)}})
    assert golden.stat().st_size == size
    assert read_tensors(golden)["x"].tolist() == [1.0] * 3
    monkeypatch.setattr(capture_reference, "CEILING", size - 1)
    with pytest.raises(ValueError, match=f"the ceiling is {size - 1}"):
        capture_reference.write_records(tmp_path, {"x.pt": {"x": torch.zeros(3)}})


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
    keys = [
        "x",
        "settings/x",
        "transform/train",
        "transform/test",
        "transform/fmnist/train",
        "transform/fmnist/test",
    ]
    out = run_main(
        capture_reference.main,
        capture_reference.capture,
        reference.Captured(
            record=dict.fromkeys(keys, torch.zeros(2)),
            sites={},
            report=[],
        ),
        directory=tmp_path,
    )
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/x"}
    assert read_tensors(out / "reference_test_pipeline.pt").keys() == {"transform/test"}


def run_main(
    main: CaptureMain,
    capture: Callable[..., reference.Captured],
    captured: reference.Captured,
    *,
    directory: Path,
    argv: Sequence[str] = (),
    **options: object,
) -> Path:
    """Run a capture's ``main`` with ``captured`` as its result; return ``--out``.

    ``main`` must hand the capture its whole ``--root``, ``options`` and a
    directory outside ``--out`` that lasts only as long as the run;
    ``ScriptedSides`` holds it to its own runner.
    """
    handed: list[dict[str, object]] = []
    scratches: list[Path] = []
    stand_in = partial(
        given_result,
        captured=captured,
        handed=handed,
        scratches=scratches,
    )
    root, out = directory / "clone", directory / "out"
    given = ["--root", str(root), "--out", str(out), *argv]
    assert main(given, sides=ScriptedSides({capture: stand_in})) == 0
    assert handed == [{"root": root, **options}]
    (scratch,) = scratches
    assert not scratch.is_relative_to(out)
    assert not scratch.exists()
    return out


def given_result(
    root: Path,
    scratch: Path,
    *,
    sides: CaptureSides,
    captured: reference.Captured,
    handed: list[dict[str, object]],
    scratches: list[Path],
    **options: object,
) -> reference.Captured:
    """Stand in for a capture: note what it is handed, and write to ``scratch``."""
    del sides
    handed.append({"root": root, **options})
    scratches.append(scratch)
    return after_writing(scratch, value=captured)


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
    both = {"x": torch.full((3,), 4.0), "y": torch.zeros(2)}
    assert capture_reference.compare_states(want, both) == [
        "a: 3/3 differ",
        "b: 2/2 differ",
    ]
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
    assert report[1:] == ["settings/mobilenetv2-fmnist/full/draws: 8/8 differ"]
    keyed = capture_reference.compare_setting(
        trace,
        "mobilenetv2-fmnist",
        reference.SETTINGS["mobilenetv2-fmnist"].experiment,
        key="mobilenetv2-fmnist/x",
        sides=sides,
    )
    assert keyed[0].startswith("settings/mobilenetv2-fmnist/x/state: state: ")
    assert keyed[1:] == ["settings/mobilenetv2-fmnist/x/full/draws: 8/8 differ"]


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
    assert capture_reference.compare_loaders(passes, ([[batch]], [[moved]])) == [
        "loader/test/0: 0/media: 6/6 differ",
    ]
    with pytest.raises(ValueError, match=r"zip\(\)"):
        capture_reference.compare_loaders(passes, ([[batch], [batch]], [[batch]]))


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


def tiny_exp000() -> VisionTrainLoop:
    """Return ``exp000`` on the shallowest network."""
    experiment = exp000()
    reference.tiny_model(experiment.step.model)
    return experiment


def test_the_full_size_comparison_passes_a_resnet56_equal_to_the_ports() -> None:
    with reference.seeded(reference.SEED), host_agnostic_numerics():
        twin = reference.full_step(tiny_exp000).model
    state = {name: value.clone() for name, value in twin.state_dict().items()}
    resnet = Returning(twin)
    script = SimpleNamespace(BasicBlock="block", ResNet=resnet)
    report = capture_reference.compare_full_size(
        cast(upstream.Upstream, script),
        upstream.MainTrace(state=state),
        tiny_exp000,
    )
    assert report == []
    assert resnet.calls == [(("block", [9, 9, 9], 100), {})]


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
