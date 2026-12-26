"""Tests for the runs of the reference script.

The script is a stand-in with the reference's interface and a different, tiny
network. These tests pin what the runs observe of it: the recorded rates, the
configurations and the batches. ``write_clone`` is shared with the capture's
tests, which need the same clone, and ``SCRIPT`` with the task packages, whose
stand-ins are edits of it.

The script it stands in for, whose repository publishes no license:
https://github.com/Imbernoulli/MLS-Bench/blob/80cf5c5cc8f70fb1b09f185e59ebf5eca04f610c/harbor/tasks-docker/mls-bench__cv-classification-loss/tests/meta/pristine/pytorch-vision/custom_loss.py
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, Protocol, cast, runtime_checkable
from unittest import mock

import functools
import importlib
import inspect
import sys
import types
import warnings

from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import reference, upstream
from priml.baselines.mlsbench.dl.vision.data import Cifar100Data, normalize
from priml.baselines.mlsbench.dl.vision.model import ResNet
from priml.testing.golden import (
    mismatches,
    read_tensors,
    rng_fingerprint,
    write_tensors,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

    from torch import Tensor
    from torch.utils.data import Dataset

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD / "testdata"

SCRIPT: Final = '''\
"""A stand-in for the reference script."""

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torchvision
import torchvision.transforms as transforms


class BasicBlock(nn.Module):
    pass


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.stages = nn.ModuleList(
            nn.ModuleList(block() for _ in range(count)) for count in num_blocks
        )
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(F.relu(self.conv(x)), 1).flatten(1))


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)


def compute_loss(logits, targets, config):
    return F.cross_entropy(logits, targets)


def get_dataloaders(dataset, data_root, batch_size=128, num_workers=4):
    stats = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*stats)])
    train = torchvision.datasets.CIFAR100(
        root=data_root, train=True, download=False, transform=train_transform
    )
    test = torchvision.datasets.CIFAR100(
        root=data_root, train=False, download=False, transform=test_transform
    )
    return (
        torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True),
        torch.utils.data.DataLoader(test, batch_size=batch_size),
        100,
    )


def train_epoch(model, loader, optimizer, device, config):
    model.train()
    for x, y in loader:
        optimizer.zero_grad()
        compute_loss(model(x), y, config).backward()
        optimizer.step()
    return 0.0, 0.0


def evaluate(model, loader, device, config):
    return 0.0, 50.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch")
    parser.add_argument("--dataset")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    train_loader, test_loader, classes = get_dataloaders(args.dataset, "unused")
    model = ResNet(BasicBlock, [1, 1, 1], classes)
    initialize_weights(model)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {"num_classes": classes, "epoch": 0, "total_epochs": args.epochs}
    best = 0.0
    for epoch in range(args.epochs):
        config["epoch"] = epoch
        train_epoch(model, train_loader, optimizer, None, config)
        best = max(best, evaluate(model, test_loader, None, config)[1])
        scheduler.step()
    print(f"TEST_METRICS: test_acc={best:.2f}")
'''


SETTINGS_SCRIPT: Final = (
    SCRIPT
    + """

class VGG(nn.Module):
    VGG16_CFG = []


class MobileNetV2(nn.Module):
    CFG = []


def build_model(arch, num_classes):
    if arch is None:
        raise ValueError(arch)
    return ResNet(BasicBlock, [1, 1, 1], num_classes)


_cifar_dataloaders = get_dataloaders


def get_dataloaders(dataset, data_root, batch_size=128, num_workers=4):
    if dataset != "fmnist":
        return _cifar_dataloaders(dataset, data_root, batch_size, num_workers)
    stats = ((0.2860, 0.2860, 0.2860), (0.3530, 0.3530, 0.3530))
    repeat = transforms.Lambda(lambda x: x.repeat(3, 1, 1))
    train_transform = transforms.Compose([
        transforms.Resize(32),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        repeat,
        transforms.Normalize(*stats),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(32), transforms.ToTensor(), repeat, transforms.Normalize(*stats)
    ])
    train = torchvision.datasets.FashionMNIST(
        root=data_root, train=True, download=False, transform=train_transform
    )
    test = torchvision.datasets.FashionMNIST(
        root=data_root, train=False, download=False, transform=test_transform
    )
    return (
        torch.utils.data.DataLoader(train, batch_size=batch_size, shuffle=True),
        torch.utils.data.DataLoader(test, batch_size=batch_size),
        10,
    )
"""
)
"""The stand-in with the reference's ``build_model`` and its Fashion-MNIST pipelines."""


TINY_SCRIPT: Final = (
    SETTINGS_SCRIPT
    + """

class VGG(nn.Module):
    VGG16_CFG = [64, "M", 64, "M", 64, "M"]

    def __init__(self, num_classes=100):
        super().__init__()
        self.seen = list(self.VGG16_CFG)


class MobileNetV2(nn.Module):
    CFG = [[1, 16, 1, 1]]

    def __init__(self, num_classes=10):
        super().__init__()
        self.seen = [list(row) for row in self.CFG]


def build_model(arch, num_classes):
    if arch == "vgg16bn":
        return VGG(num_classes)
    if arch == "mobilenetv2":
        return MobileNetV2(num_classes)
    return ResNet(BasicBlock, [9, 9, 9], num_classes)
"""
)
"""The stand-in with architecture tables that record what they were built from."""

LITERAL_SCRIPT: Final = """\
import torch.nn as nn


class CustomNorm(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.width = num_features


def build():
    return [
        nn.Conv2d(3, 32, 3, padding=1, bias=False),
        nn.Conv2d(320, 1280, 1, bias=False),
        nn.BatchNorm2d(1280),
        nn.Linear(512, 512),
        nn.Linear(in_features=512, out_features=10),
        CustomNorm(32),
        nn.Conv2d(24, 40, 3),
    ]
"""
"""A stand-in whose layers carry the reference's hardcoded widths."""


def write_clone(root: Path) -> None:
    """Write the stand-in pristine script, with its settings, under ``root``.

    Args:
      root: Directory to hold the clone.

    """
    script = root / upstream.PRISTINE
    script.parent.mkdir(parents=True)
    script.write_text(SETTINGS_SCRIPT)


def stored_record(port: ModuleType) -> dict[str, Tensor]:
    """Read the golden a task's ``reference_test`` replays its port against.

    Args:
      port: The task's ``reference`` module.

    Returns:
      record: ``testdata/reference.pt`` beside it.

    """
    assert isinstance(port.__file__, str)
    return read_tensors(Path(port.__file__).parent / "testdata" / "reference.pt")


class StoredPart:
    """A port-side run answered from a golden: its keys under one prefix.

    ``prefix`` is formatted with the run's positional arguments, so
    ``"lockstep/{}/"`` answers ``lockstep_record(name)``; a string argument is
    split on ``/`` first, so ``"settings/{}/lockstep/{}/"`` answers
    ``setting_lockstep_record("<setting>/<variant>")``. With ``count``, a
    ``states`` list the caller passes receives that many placeholder states.
    """

    def __init__(
        self,
        golden: Mapping[str, Tensor],
        prefix: str,
        *,
        count: int = 0,
    ) -> None:
        self.golden = golden
        self.prefix = prefix
        self.count = count

    def __call__(
        self,
        *args: object,
        states: list[dict[str, Tensor]] | None = None,
    ) -> dict[str, Tensor]:
        """Return the golden's keys under the formatted prefix."""
        if states is not None:
            states += [{"stored": torch.zeros(1)} for _ in range(self.count)]
        parts = [p for a in args for p in (a.split("/") if isinstance(a, str) else [a])]
        prefix = self.prefix.format(*parts)
        return {k: v for k, v in self.golden.items() if k.startswith(prefix)}


def assert_port_record_joins(
    port: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    parts: Mapping[ModuleType, Mapping[str, str]],
    *args: object,
) -> None:
    """Require ``port.port_record`` to return exactly its stored golden.

    Each named part is answered from the golden by :class:`StoredPart`, so
    the check is that ``port_record`` calls every part, for every name, and
    adds nothing the golden lacks.

    Args:
      port: The task's ``reference`` module.
      monkeypatch: The test's.
      parts: Per module, each record function's name and its golden prefix.
      args: Passed to ``port_record``.

    """
    golden = stored_record(port)
    for module, prefixes in parts.items():
        for name, prefix in prefixes.items():
            monkeypatch.setattr(module, name, StoredPart(golden, prefix))
    record = cast("Callable[..., dict[str, Tensor]]", port.port_record)(*args)
    assert mismatches(golden, record) == []


def test_a_port_record_missing_a_stored_part_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    golden = {"draws/a": torch.zeros(1), "lockstep/x/loss": torch.ones(1)}
    port = types.ModuleType("port")
    port.__file__ = str(tmp_path / "reference.py")
    (tmp_path / "testdata").mkdir()
    write_tensors(tmp_path / "testdata" / "reference.pt", golden)
    names = vars(port)
    names["draws_record"] = dict
    names["lockstep_record"] = dict
    names["port_record"] = functools.partial(
        _joined,
        names,
        ("draws_record", ()),
        ("lockstep_record", ("x",)),
    )
    assert_port_record_joins(
        port,
        monkeypatch,
        {port: {"draws_record": "draws/", "lockstep_record": "lockstep/{}/"}},
    )
    names["port_record"] = functools.partial(_joined, names, ("draws_record", ()))
    with pytest.raises(AssertionError, match="lockstep/x/loss"):
        assert_port_record_joins(
            port,
            monkeypatch,
            {port: {"draws_record": "draws/", "lockstep_record": "lockstep/{}/"}},
        )


def _joined(
    names: Mapping[str, object],
    *calls: tuple[str, tuple[object, ...]],
) -> dict[str, Tensor]:
    """Call each named record function of a fake port and join their records."""
    record: dict[str, Tensor] = {}
    for name, args in calls:
        record |= cast("Callable[..., dict[str, Tensor]]", names[name])(*args)
    return record


def stand_in_port(port: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer a task's port-side runs from its stored record, for a capture test.

    Each task's ``reference_test`` pins those runs against the record, so a
    capture test of a stand-in clone checks only what the capture compares:
    ``port_record`` returns the record, a lockstep or network run its stored
    values and placeholder states, and the full-size network is built at one
    block per stage, which names the stand-in's other shape as nine blocks do.

    Args:
      port: The task's ``reference`` module.
      monkeypatch: The test's.

    """
    stored = stored_record(port)
    lockstep = StoredPart(stored, "lockstep/{}/", count=reference.STEPS)
    monkeypatch.setattr(port, "port_record", lambda: dict(stored))
    monkeypatch.setattr(port, "lockstep_record", lockstep)
    if hasattr(port, "network_record"):
        network = StoredPart(stored, "network/{}/", count=1)
        monkeypatch.setattr(port, "network_record", network)
    shallow = functools.partial(_shallow_step, full_step=reference.full_step)
    monkeypatch.setattr(reference, "full_step", shallow)


def clone(tmp_path: Path) -> Path:
    """Write the stand-in clone and return its root."""
    root = tmp_path / "clone"
    write_clone(root)
    return root


def script(tmp_path: Path) -> upstream.Upstream:
    """Return the stand-in pristine script."""
    return upstream.load_script(clone(tmp_path) / upstream.PRISTINE)


class RecordingLoaders:
    """Forwards to a script's ``get_dataloaders``, keeping each count and dataset.

    The stand-in builds its loaders without workers, so the ``num_workers`` a
    run asks for is visible only here.
    """

    def __init__(self, script: upstream.Upstream) -> None:
        self.get_dataloaders = script.get_dataloaders
        self.workers: list[int] = []
        self.datasets: list[str] = []

    def __call__(
        self,
        dataset: str,
        data_root: str,
        *,
        batch_size: int,
        num_workers: int,
    ) -> tuple[
        DataLoader[tuple[Tensor, Tensor]],
        DataLoader[tuple[Tensor, Tensor]],
        int,
    ]:
        """Note ``num_workers`` and ``dataset`` and return the script's loaders."""
        self.workers.append(num_workers)
        self.datasets.append(dataset)
        return self.get_dataloaders(
            dataset,
            data_root,
            batch_size=batch_size,
            num_workers=num_workers,
        )


def requested_loaders(
    run: Callable[[upstream.Upstream], object],
    tmp_path: Path,
) -> RecordingLoaders:
    """Return a record of each loader ``run`` asks the stand-in for."""
    pristine = script(tmp_path)
    recording = RecordingLoaders(pristine)
    with mock.patch.object(pristine, "get_dataloaders", recording):
        run(pristine)
    return recording


def test_an_imported_script_names_its_own_file(tmp_path: Path) -> None:
    path = clone(tmp_path) / upstream.PRISTINE
    imported = upstream.load_script(path)
    assert isinstance(imported, types.ModuleType)
    assert imported.__file__ == str(path)


@pytest.mark.parametrize("present", [False, True])
def test_a_module_is_importable_by_name_only_inside_the_block(
    monkeypatch: pytest.MonkeyPatch,
    *,
    present: bool,
) -> None:
    held, given = types.ModuleType("custom"), types.ModuleType("custom")
    if present:
        monkeypatch.setitem(sys.modules, "custom", held)
    with upstream.importable_module("custom", given):
        assert importlib.import_module("custom") is given
    assert sys.modules.get("custom") is (held if present else None)


@pytest.mark.parametrize("present", [False, True])
def test_the_module_name_is_restored_when_the_block_raises(
    monkeypatch: pytest.MonkeyPatch,
    *,
    present: bool,
) -> None:
    held = types.ModuleType("custom")
    if present:
        monkeypatch.setitem(sys.modules, "custom", held)
    with (
        pytest.raises(ImportError, match="broken"),
        upstream.importable_module("custom", types.ModuleType("custom")),
    ):
        raise ImportError("broken")
    assert sys.modules.get("custom") is (held if present else None)


def test_an_edit_replaces_exactly_the_lines_it_names(tmp_path: Path) -> None:
    root = clone(tmp_path)
    line = "    return F.cross_entropy(logits, targets)\n"
    doubled = line.replace(")\n", ") * 2\n")
    first = SCRIPT[: SCRIPT.index(line)].count("\n") + 1
    edits = Path("edits")
    (root / edits).mkdir()
    (root / edits / "doubled.edit.py").write_text(
        f"OPS = [{{'start_line': {first}, 'end_line': {first}, "
        f"'content': {doubled!r}}}]\n",
    )
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    edited = upstream.edited_script(
        root,
        "doubled",
        scratch,
        pristine=upstream.PRISTINE,
        edits=edits,
    )
    logits, targets = reference.fixed_logits()
    config = {"num_classes": 4, "epoch": 0, "total_epochs": 1}
    plain = upstream.load_script(root / upstream.PRISTINE).compute_loss(
        logits,
        targets,
        config,
    )
    assert edited.compute_loss(logits, targets, config) == plain * 2
    assert (scratch / "doubled.py").read_text() == SETTINGS_SCRIPT.replace(
        line,
        doubled,
        1,
    )


@runtime_checkable
class _Loss(Protocol):
    """A script member the stand-in has."""

    def compute_loss(self, logits: object, targets: object, config: object) -> object:
        """Return the loss."""
        raise NotImplementedError


@runtime_checkable
class _Absent(Protocol):
    """A script member the stand-in lacks."""

    def no_such_function(self) -> None:
        """Do nothing."""


def test_a_script_is_narrowed_only_to_a_protocol_whose_members_it_has(
    tmp_path: Path,
) -> None:
    script = upstream.load_script(clone(tmp_path) / upstream.PRISTINE)
    assert upstream.narrowed(script, _Loss) is script
    with pytest.raises(TypeError, match="lacks a member of _Absent"):
        upstream.narrowed(script, _Absent)


def test_the_reference_sees_a_cpu_only_machine() -> None:
    with upstream.hidden_accelerators():
        assert not torch.cuda.is_available()
        assert not torch.accelerator.is_available()


class Launchable(Protocol):
    """A task's script, as :func:`launched_flags` uses it."""

    def main(self) -> None:
        """Run the whole script."""


def launched_flags[S: Launchable](
    pristine: S,
    run: Callable[[S], object],
) -> list[dict[str, str]]:
    """Return the command-line flags of each launch ``run`` makes of a script's ``main``."""
    flags: list[dict[str, str]] = []
    launch = pristine.main

    def main() -> None:
        flags.append(dict(zip(sys.argv[1::2], sys.argv[2::2], strict=True)))
        launch()

    with mock.patch.object(pristine, "main", main):
        run(pristine)
    return flags


def test_main_is_launched_at_the_scored_setting_by_default(tmp_path: Path) -> None:
    assert launched_flags(script(tmp_path), upstream.trace_main) == [
        {
            "--arch": "resnet56",
            "--dataset": "cifar100",
            "--epochs": "200",
            "--seed": str(reference.SEED),
        },
    ]


def test_tracing_main_silences_only_the_schedulers_warning(tmp_path: Path) -> None:
    pristine = script(tmp_path)
    launch = pristine.main

    def main() -> None:
        warnings.warn("The script says something else.", UserWarning, stacklevel=1)
        launch()

    with (
        mock.patch.object(pristine, "main", main),
        pytest.warns(UserWarning, match="something else"),
    ):
        upstream.trace_main(pristine)


def test_a_script_that_tells_its_loss_nothing_is_traced_with_empty_configs(
    tmp_path: Path,
) -> None:
    path = clone(tmp_path) / upstream.PRISTINE
    path.write_text(SCRIPT.replace("optimizer, None, config)", "optimizer, None)"))
    trace = upstream.trace_main(upstream.load_script(path))
    assert trace.configs == [{}] * 200


def test_main_is_traced_for_every_epoch(tmp_path: Path) -> None:
    trace = upstream.trace_main(script(tmp_path))
    assert len(trace.rates) == len(trace.configs) == 200
    assert trace.rates[0] == trace.settings["lr"] == 0.1
    assert torch.equal(
        torch.tensor(trace.rates, dtype=torch.float64),
        reference.schedule_record()["schedule/lr"],
    )
    assert trace.configs[199] == {"num_classes": 100, "epoch": 199, "total_epochs": 200}
    assert trace.settings["momentum"] == 0.9
    assert trace.settings["weight_decay"] == 5e-4
    assert trace.settings["initial_lr"] == 0.1
    assert list(trace.state) == ["conv.weight", "conv.bias", "fc.weight", "fc.bias"]
    assert trace.draws.shape == (8,)


def test_main_is_traced_for_any_setting(tmp_path: Path) -> None:
    trace = upstream.trace_main(
        script(tmp_path),
        arch="resnet20",
        dataset="cifar10",
        classes=10,
    )
    assert trace.configs[0] == {"num_classes": 10, "epoch": 0, "total_epochs": 200}


def test_batches_of_cifar10_read_the_synthetic_split(tmp_path: Path) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    path = root / upstream.PRISTINE
    path.write_text(SCRIPT.replace("datasets.CIFAR100(", "datasets.CIFAR10("))
    train, evaluation = upstream.upstream_batches(
        upstream.load_script(path),
        dataset="cifar10",
    )
    assert len(train) == len(evaluation) == reference.LOADER_PASSES
    labels = torch.cat([batch["label"] for batch in evaluation[0]])
    assert labels.tolist() == list(range(reference.LOADER_IMAGES))


def test_the_reported_accuracy_is_the_best_scripted_one(tmp_path: Path) -> None:
    trace = upstream.trace_main(script(tmp_path))
    best = 100.0 * max(reference.SCRIPTED_CORRECT) / reference.SCRIPTED_TOTAL
    assert trace.best == float(f"{best:.2f}")
    assert (
        trace.best != 100.0 * reference.SCRIPTED_CORRECT[-1] / reference.SCRIPTED_TOTAL
    )


def test_the_network_run_has_the_shape_the_port_gives_its_own(tmp_path: Path) -> None:
    record = upstream.upstream_network(script(tmp_path))
    assert record.keys() == reference.network_record().keys()
    assert record["network/train"].shape == (2, reference.CLASSES)
    assert record["network/draws"].shape == (8,)


def test_batches_alternate_training_and_test_passes(tmp_path: Path) -> None:
    train, evaluation = upstream.upstream_batches(script(tmp_path))
    config = Cifar100Data.Config()
    images = normalize(
        reference.synthetic_split()[0],
        mean=torch.tensor(config.mean),
        std=torch.tensor(config.std),
    )
    assert len(train) == len(evaluation) == reference.LOADER_PASSES
    for training, testing in zip(train, evaluation, strict=True):
        assert [len(batch["label"]) for batch in training] == [2, 2, 2, 1]
        labels = torch.cat([batch["label"] for batch in training])
        assert labels.sort().values.tolist() == list(range(reference.LOADER_IMAGES))
        assert torch.cat([batch["label"] for batch in testing]).tolist() == list(
            range(reference.LOADER_IMAGES),
        )
        assert torch.equal(torch.cat([batch["media"] for batch in testing]), images)


@pytest.mark.parametrize("workers", [4, 3])
def test_batches_come_from_loaders_with_the_scripts_own_worker_count(
    tmp_path: Path,
    workers: int,
) -> None:
    # Each worker seeds its own transforms, so the crops a pass draws depend on
    # the count, which is the script's ``get_dataloaders`` default.
    pristine = script(tmp_path)
    recording = RecordingLoaders(pristine)
    vars(recording)["__signature__"] = inspect.signature(
        pristine.get_dataloaders,
    ).replace(
        parameters=[
            parameter.replace(default=workers) if name == "num_workers" else parameter
            for name, parameter in inspect.signature(
                pristine.get_dataloaders,
            ).parameters.items()
        ],
    )
    with mock.patch.object(pristine, "get_dataloaders", recording):
        upstream.upstream_batches(pristine)
        upstream.upstream_batches(pristine, num_workers=0)
    assert recording.workers == [workers, 0]


@pytest.mark.parametrize(
    ("run", "dataset"),
    [(upstream.upstream_sites, "cifar100"), (upstream.upstream_fmnist_sites, "fmnist")],
)
def test_draws_are_counted_with_the_loaders_in_this_process(
    tmp_path: Path,
    run: Callable[[upstream.Upstream], object],
    dataset: str,
) -> None:
    # A worker process's draws never reach the counter, so the pipelines'
    # loaders and the counted passes both run without workers.
    recording = requested_loaders(run, tmp_path)
    assert recording.workers == [0, 0]
    assert recording.datasets == [dataset] * 2


def test_pipelines_normalize_two_fixed_images(tmp_path: Path) -> None:
    record = upstream.upstream_pipelines(script(tmp_path))
    config = Cifar100Data.Config()
    expected = normalize(
        reference.fixed_images(2),
        mean=torch.tensor(config.mean),
        std=torch.tensor(config.std),
    )
    assert torch.equal(record["transform/test"], expected)
    assert record["transform/train"].shape == (2, 3, 32, 32)


def test_the_record_has_every_key_the_goldens_hold(tmp_path: Path) -> None:
    pristine = script(tmp_path)
    trace = upstream.trace_main(pristine)
    batches = upstream.upstream_batches(pristine)
    record = upstream.upstream_record(pristine, trace, batches[0])
    stored = read_tensors(_DATA / "reference.pt").keys() | {
        "transform/train",
        "transform/test",
    }
    assert record.keys() == stored
    assert record["schedule/lr"].shape == (200,)
    assert torch.equal(record["draws/exp000"], trace.draws)
    assert record["best/accuracy"].dtype == torch.float64
    assert record["best/accuracy"].item() == trace.best


def test_the_stand_in_draws_from_the_samplers_it_uses(tmp_path: Path) -> None:
    counts = upstream.upstream_sites(script(tmp_path))
    assert counts["uniform_@nn/init.py:kaiming_uniform_"] == 2
    assert counts["normal_@nn/init.py:kaiming_normal_"] == 2
    assert counts["random_@data/dataloader.py:__init__"] == 4
    assert counts["randperm@data/sampler.py:__iter__"] == 2 * reference.LOADER_PASSES
    assert counts["randint@transforms/transforms.py:get_params"] == 2 * (
        reference.LOADER_PASSES * reference.LOADER_IMAGES + 2
    )


def test_the_fmnist_loaders_serve_the_grayscale_split_resized_into_three_channels(
    tmp_path: Path,
) -> None:
    train, evaluation = upstream.upstream_batches(script(tmp_path), dataset="fmnist")
    media, label = reference.prepared_gray_split()
    expected = normalize(
        media,
        mean=torch.tensor((0.2860,) * 3),
        std=torch.tensor((0.3530,) * 3),
    )
    assert torch.cat([b["label"] for b in evaluation[0]]).tolist() == label.tolist()
    assert torch.equal(torch.cat([b["media"] for b in evaluation[0]]), expected)
    assert train[0][0]["media"].shape == (2, 3, 32, 32)


def test_the_fmnist_pipelines_and_their_draws_are_seen(tmp_path: Path) -> None:
    pristine = script(tmp_path)
    record = upstream.upstream_fmnist_pipelines(pristine)
    assert mismatches(reference.fmnist_transform_record(), record) == []
    counts = upstream.upstream_fmnist_sites(pristine)
    assert counts["randint@transforms/transforms.py:get_params"] == 2 * (
        reference.LOADER_PASSES * reference.LOADER_IMAGES + 2
    )


def test_the_tiny_model_patches_the_architecture_table_only_while_building(
    tmp_path: Path,
) -> None:
    path = tmp_path / "script.py"
    path.write_text(TINY_SCRIPT)
    pristine = upstream.load_script(path)
    vgg = upstream.tiny_model(pristine, "vgg16bn", reference.CLASSES)
    mobilenet = upstream.tiny_model(pristine, "mobilenetv2", reference.CLASSES)
    assert vars(vgg)["seen"] == reference.TINY_ARCHS["vgg16bn"]
    assert vars(mobilenet)["seen"] == reference.TINY_ARCHS["mobilenetv2"]
    assert vars(pristine.VGG)["VGG16_CFG"] == [64, "M", 64, "M", 64, "M"]
    resnet = upstream.tiny_model(pristine, "resnet56", reference.CLASSES)
    assert [name for name, _ in resnet.named_parameters()][:2] == [
        "conv.weight",
        "conv.bias",
    ]
    assert isinstance(upstream.initialized_tiny(pristine, "vgg16bn"), pristine.VGG)


def test_the_tiny_resnet_has_one_basic_block_per_stage(tmp_path: Path) -> None:
    pristine = script(tmp_path)
    model = upstream.tiny_model(pristine, "resnet56", reference.CLASSES)
    blocks = [
        name
        for name, module in model.named_modules()
        if isinstance(module, pristine.BasicBlock)
    ]
    assert blocks == [f"stages.{stage}.0" for stage in range(3)]


@pytest.mark.parametrize(
    ("dataset", "fake", "split"),
    [
        ("cifar100", upstream.FakeCifar100, reference.synthetic_split),
        ("cifar10", upstream.FakeCifar100, reference.synthetic_split),
        ("fmnist", upstream.FakeFashionMNIST, reference.synthetic_gray_split),
    ],
)
def test_synthetic_datasets_stand_in_for_the_scripts_torchvision_class(
    tmp_path: Path,
    dataset: str,
    fake: type[upstream.FakeCifar100],
    split: Callable[[], tuple[Tensor, Tensor]],
) -> None:
    pristine = script(tmp_path)
    module = cast(dict[str, object], vars(pristine.torchvision.datasets))
    name = upstream.DATASETS[dataset]
    original = module[name]
    with upstream.synthetic_datasets(pristine, dataset):
        stand_in = module[name]
    assert stand_in is fake
    assert module[name] is original
    built = fake(root="unused", train=True, download=False, transform=pil_to_tensor)
    assert torch.equal(built.media, split()[0])
    image, label = built[1]
    assert torch.equal(image, split()[0][1])
    assert label == 1


def test_upstream_settings_traces_each_captured_setting_and_decodes_its_loader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The stand-in's CIFAR-10 loaders read CIFAR-100's class, so only the
    # Fashion-MNIST setting, whose pipeline is the reference's, runs here.
    monkeypatch.setattr(reference, "CAPTURED", ("mobilenetv2-fmnist",))
    traces, record = upstream.upstream_settings(script(tmp_path))
    assert list(traces) == ["mobilenetv2-fmnist"]
    prefix = "settings/mobilenetv2-fmnist/"
    loader = {k: v for k, v in record.items() if k.startswith(f"{prefix}loader/")}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert set(loader) == {
        f"{prefix}loader/{k}" for k in ("label", "top", "left", "flip")
    }
    ours = reference.setting_loader_record(scratch, "mobilenetv2-fmnist")
    assert loader.keys() == ours.keys()
    assert (
        loader[f"{prefix}loader/label"].sort().values.tolist()
        == [list(range(reference.LOADER_IMAGES))] * reference.LOADER_PASSES
    )
    assert set(record) - set(loader) == {
        "transform/fmnist/train",
        "transform/fmnist/test",
        f"{prefix}draws",
        f"{prefix}train",
        f"{prefix}eval",
    }


def test_a_setting_is_traced_at_its_arch_dataset_and_classes(tmp_path: Path) -> None:
    trace, record = upstream.upstream_setting(script(tmp_path), "mobilenetv2-fmnist")
    assert trace.configs[0] == {"num_classes": 10, "epoch": 0, "total_epochs": 200}
    assert set(record) == {
        "settings/mobilenetv2-fmnist/draws",
        "settings/mobilenetv2-fmnist/train",
        "settings/mobilenetv2-fmnist/eval",
    }
    assert trace.state["fc.weight"].shape == (10, 4)
    assert record["settings/mobilenetv2-fmnist/train"].shape == (
        reference.PROBE_SHAPE[0],
        reference.CLASSES,
    )


def test_a_setting_is_launched_with_its_own_arch_and_dataset(tmp_path: Path) -> None:
    (flags,) = launched_flags(
        script(tmp_path),
        lambda pristine: upstream.upstream_setting(
            pristine,
            "mobilenetv2-fmnist",
            key="task",
        ),
    )
    assert (flags["--arch"], flags["--dataset"]) == ("mobilenetv2", "fmnist")


def test_a_setting_records_the_network_its_builder_gives(tmp_path: Path) -> None:
    _, record = upstream.upstream_setting(
        script(tmp_path),
        "mobilenetv2-fmnist",
        key="task",
        build=built_at_arch,
    )
    with reference.seeded(len("mobilenetv2")):
        draws = rng_fingerprint()
    assert torch.equal(record["settings/task/draws"], draws)


def built_at_arch(pristine: upstream.Upstream, arch: str) -> torch.nn.Module:
    """Build the tiny network and leave the generator seeded by its arch's name."""
    model = upstream.initialized_tiny(pristine, arch)
    torch.manual_seed(len(arch))
    return model


def test_narrowed_widths_shrinks_each_hardcoded_width_while_building(
    tmp_path: Path,
) -> None:
    path = tmp_path / "literal.py"
    path.write_text(LITERAL_SCRIPT)
    module = upstream.load_script(path)
    build = cast("Callable[[], list[torch.nn.Module]]", vars(module)["build"])
    with upstream.narrowed_widths(module):
        built = build()
    stem, last, norm, hidden, head, custom, kept = built
    widths = reference.TINY_WIDTHS
    assert isinstance(stem, torch.nn.Conv2d)
    assert isinstance(last, torch.nn.Conv2d)
    assert isinstance(norm, torch.nn.BatchNorm2d)
    assert isinstance(hidden, torch.nn.Linear)
    assert isinstance(head, torch.nn.Linear)
    assert isinstance(kept, torch.nn.Conv2d)
    assert stem.weight.shape == (widths[32], 3, 3, 3)
    assert last.weight.shape == (widths[1280], widths[320], 1, 1)
    assert norm.num_features == widths[1280]
    assert hidden.weight.shape == (widths[512], widths[512])
    assert head.weight.shape == (10, widths[512])
    assert vars(custom)["width"] == widths[32]
    assert kept.weight.shape == (40, 24, 3, 3)
    after = build()[0]
    assert isinstance(after, torch.nn.Conv2d)
    assert after.out_channels == 32


def test_narrowed_widths_pass_non_integer_arguments_through() -> None:
    with upstream.narrowed_widths(SimpleNamespace()):
        norm = torch.nn.BatchNorm2d(1280, eps=0.5, affine=False)
        conv = torch.nn.Conv2d(3, 32, 3, padding_mode="reflect", padding=1)
    assert norm.num_features == reference.TINY_WIDTHS[1280]
    assert norm.eps == 0.5
    assert norm.affine is False
    assert conv.padding_mode == "reflect"
    assert conv.out_channels == reference.TINY_WIDTHS[32]


def test_a_forked_loader_forks_only_a_loader_with_workers() -> None:
    built: list[dict[str, object]] = []

    def loader(
        dataset: Dataset[tuple[Tensor, Tensor]],
        **kwargs: object,
    ) -> DataLoader[tuple[Tensor, Tensor]]:
        built.append(kwargs)
        return DataLoader(dataset)

    forked = upstream.ForkedLoader(loader)
    images = cast("Dataset[tuple[Tensor, Tensor]]", [])
    assert forked(images, batch_size=2, num_workers=4).dataset is images
    assert forked(images, shuffle=True).dataset is images
    assert built == [
        {
            "batch_size": 2,
            "shuffle": False,
            "num_workers": 4,
            "pin_memory": False,
            "multiprocessing_context": "fork",
        },
        {
            "batch_size": 1,
            "shuffle": True,
            "num_workers": 0,
            "pin_memory": False,
            "multiprocessing_context": None,
        },
    ]


def test_an_image_reaches_pil_in_its_own_mode() -> None:
    # One channel: upstream.pil squeezes it to the 2-D array PIL.Image.fromarray
    # reads as mode L, Fashion-MNIST's; three channels are fromarray's RGB.
    gray = torch.arange(8, dtype=torch.uint8).reshape(1, 2, 4)
    color = torch.arange(24, dtype=torch.uint8).reshape(3, 2, 4)
    as_gray, as_color = upstream.pil(gray), upstream.pil(color)
    assert (as_gray.mode, as_gray.size) == ("L", (4, 2))
    assert (as_color.mode, as_color.size) == ("RGB", (4, 2))
    assert as_color.getpixel((1, 0)) == tuple(color[:, 0, 1].tolist())


def test_the_criterion_spy_is_cross_entropy_and_keeps_what_it_saw() -> None:
    spy = upstream.CriterionSpy()
    logits, targets = reference.fixed_logits()
    loss = spy(logits, targets)
    assert torch.equal(loss, torch.nn.functional.cross_entropy(logits, targets))
    weighted = upstream.CriterionSpy(
        torch.nn.CrossEntropyLoss(weight=torch.ones(4) * 2),
    )
    assert torch.equal(weighted(logits, targets), loss)
    assert [x.shape for x in spy.logits] == [logits.shape]
    assert spy.losses[0].requires_grad is False


@pytest.mark.parametrize(("dampening", "nesterov"), [(0.0, True), (0.75, False)])
def test_sgd_takes_each_setting_main_was_traced_with(
    dampening: float,
    *,
    nesterov: bool,
) -> None:
    weight = torch.nn.Parameter(torch.zeros(2))
    settings = {
        "lr": 0.5,
        "momentum": 0.25,
        "dampening": dampening,
        "weight_decay": 0.125,
        "nesterov": float(nesterov),
    }
    (group,) = upstream.sgd([weight], settings).param_groups
    assert {name: group[name] for name in settings} == settings
    assert group["nesterov"] is nesterov
    assert group["params"] == [weight]


def test_train_updates_runs_each_epoch_on_its_batch_then_probes_and_steps() -> None:
    linear = torch.nn.Linear(240, reference.CLASSES)
    model = torch.nn.Sequential(torch.nn.Flatten(), linear)
    seen: list[tuple[int, Tensor, Tensor]] = []
    before: list[tuple[bool, Tensor, Tensor]] = []
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    probe_media = reference.fixed_media(reference.STEPS)

    def train(index: int, batch: list[tuple[Tensor, Tensor]]) -> None:
        ((media, label),) = batch
        seen.append((index, media, label))
        with torch.no_grad():
            logits = reference.model_logits(model, probe_media)
        before.append((model.training, logits, linear.weight.clone()))
        model.train()
        with torch.no_grad():
            linear.weight.add_(index + 1)
        optimizer.step()

    probes, states = upstream.train_updates(model, train, scheduler=scheduler)
    assert [index for index, _, _ in seen] == list(range(reference.STEPS))
    for index, media, label in seen:
        assert torch.equal(media, reference.fixed_media(index))
        assert torch.equal(label, reference.fixed_label(index))
    assert [training for training, _, _ in before[1:]] == [False]
    assert not model.training
    assert scheduler.get_last_lr() == [0.5**reference.STEPS]
    assert torch.equal(states[0]["1.weight"], before[1][2])
    assert torch.equal(states[1]["1.weight"], linear.weight)
    assert torch.equal(probes[0], before[1][1])
    with torch.no_grad():
        assert torch.equal(probes[1], reference.model_logits(model, probe_media))


def test_train_updates_trains_on_the_given_media_in_order() -> None:
    model = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(240, reference.CLASSES),
    )
    media = [reference.fixed_media(5), reference.fixed_media(7)]
    seen: list[Tensor] = []
    upstream.train_updates(
        model,
        lambda _, batch: seen.append(batch[0][0]),
        media=media,
    )
    assert seen == media


def test_setting_lockstep_runs_each_variant_on_each_settings_network() -> None:
    scripts = {
        name: cast("upstream.Upstream", SimpleNamespace(name=name))
        for name in ("a", "b")
    }
    settings = ["vgg16bn-cifar100", "mobilenetv2-fmnist"]
    lockstep = upstream.setting_lockstep(
        named_lockstep,
        scripts,
        settings,
        upstream.MainTrace(best=0.5),
    )
    assert list(lockstep) == [f"{s}/{name}" for s in settings for name in scripts]
    for setting in settings:
        arch = reference.SETTINGS[setting].arch
        for name, script in scripts.items():
            record, states = lockstep[f"{setting}/{name}"]
            prefix = f"settings/{setting}/lockstep/{name}/"
            assert list(record) == [f"{prefix}{name} of {script} at 0.5 on {arch}"]
            assert [list(state) for state in states] == [list(record)]


def named_lockstep(
    script: upstream.Upstream,
    name: str,
    trace: upstream.MainTrace,
    *,
    arch: str,
    prefix: str,
) -> upstream.Lockstep:
    """Stand in for a task's lockstep: a value and a state, both named by its inputs."""
    key = f"{prefix}{name} of {script} at {trace.best} on {arch}"
    return {key: torch.zeros(2)}, [{key: torch.zeros(2)}]


def test_recipe_keys_the_rates_and_every_compared_setting() -> None:
    settings = {name: i / 8 for i, name in enumerate(reference.HYPERPARAMETERS)}
    trace = upstream.MainTrace(rates=[0.5, 0.25], settings=settings)
    record = upstream.recipe(trace)
    assert record["schedule/lr"].tolist() == [0.5, 0.25]
    assert record["optimizer/settings"].tolist() == list(settings.values())
    assert {v.dtype for v in record.values()} == {torch.float64}


def _shallow_step(
    factory: Callable[[], VisionTrainLoop],
    *,
    full_step: Callable[[Callable[[], VisionTrainLoop]], VisionTrainStep],
) -> VisionTrainStep:
    """Build ``factory``'s full-size step at one block per stage."""
    return full_step(functools.partial(_shallow, factory))


def _shallow(factory: Callable[[], VisionTrainLoop]) -> VisionTrainLoop:
    """Return ``factory``'s experiment at one block per stage."""
    config = factory()
    assert isinstance(config.step.model, ResNet.Config)
    config.step.model.blocks_per_stage = (1, 1, 1)
    return config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
