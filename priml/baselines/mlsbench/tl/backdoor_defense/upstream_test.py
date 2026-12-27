"""Tests for the runs of the driver, against a stand-in clone.

The stand-in has the driver's interface with a tiny network; its defense module
holds the pristine scorer, and one baseline's edit replaces it. ``write_clone``
is shared with the capture's tests.

The driver it stands in for, whose repository publishes no license:
https://github.com/Imbernoulli/MLS-Bench/blob/80cf5c5cc8f70fb1b09f185e59ebf5eca04f610c/harbor/tasks-docker/mls-bench__security-backdoor-defense/tests/meta/pristine/pytorch-vision/bench/backdoor/run_backdoor_defense.py
"""

from __future__ import annotations

from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Final
from unittest import mock

import math
import sys
import warnings

from torch.utils.data import DataLoader

import numpy as np
import pytest
import torch

from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.testing import EpochSpy
from priml.baselines.mlsbench.tl.backdoor_defense import reference, upstream
from priml.testing.golden import mismatches


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from torch.utils.data import Dataset

    from priml.baselines.mlsbench.dl.vision.upstream import Upstream

DEFENSE: Final = '''\
"""A stand-in defense module."""

import numpy as np
import torch

class BackdoorDefense:
    def fit(self, features, labels, poison_fraction, **kwargs):
        self.labels = np.asarray(labels)

    def score_samples(self, features, logits):
        probs = torch.softmax(torch.as_tensor(logits), dim=1).cpu().numpy()
        return probs.max(axis=1)
'''
"""The stand-in's pristine defense: top softmax probability, as upstream's."""

EDITED: Final = (
    "class BackdoorDefense:\n"
    "    def fit(self, features, labels, poison_fraction, **kwargs):\n"
    "        self.shift = poison_fraction * features[labels == 0, 0].sum()\n"
    "    def score_samples(self, features, logits):\n"
    "        return self.shift - features[:, 0]\n"
)
"""The class each baseline's edit puts in place of the defense: it reads all it is fit on."""

DRIVER: Final = '''\
"""A stand-in for the backdoor-defense driver."""

import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset

from custom_backdoor_defense import BackdoorDefense


class BasicBlock(nn.Module):
    pass


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4, num_classes)

    def forward_features(self, x):
        return F.adaptive_avg_pool2d(F.relu(self.conv(x)), 1).flatten(1)

    def forward(self, x):
        return self.fc(self.forward_features(x))


class VGG(ResNet):
    VGG16_CFG = [64, "M"]


class MobileNetV2(ResNet):
    CFG = [[1, 16, 1, 1]]

    def __init__(self, num_classes):
        super().__init__(BasicBlock, [1], num_classes)
        self.last = nn.Conv2d(4, 5, 1)


def build_model(arch, num_classes):
    if arch == "vgg16bn":
        return VGG(BasicBlock, [1], num_classes)
    if arch == "mobilenetv2":
        return MobileNetV2(num_classes)
    if arch != "resnet20":
        raise ValueError(arch)
    return ResNet(BasicBlock, [1, 1, 1], num_classes)


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            nn.init.zeros_(m.bias)


DATASETS = {
    "cifar10": ("CIFAR10", 10, ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))),
    "cifar100": ("CIFAR100", 100, ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))),
    "fmnist": ("FashionMNIST", 10, ((0.2860,) * 3, (0.3530,) * 3)),
}


def get_dataloaders(dataset, data_root, batch_size=128, num_workers=4):
    name, classes, stats = DATASETS[dataset]
    normalize = [transforms.ToTensor(), transforms.Normalize(*stats)]
    crop = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    resize = []
    if dataset == "fmnist":
        resize = [transforms.Resize(32)]
        normalize.insert(1, transforms.Lambda(lambda x: x.repeat(3, 1, 1)))
    Images = getattr(torchvision.datasets, name)
    train_set = Images(
        root=data_root, train=True, download=False,
        transform=transforms.Compose(resize + crop + normalize),
    )
    test_set = Images(
        root=data_root, train=False, download=False,
        transform=transforms.Compose(resize + normalize),
    )
    return (
        train_set,
        test_set,
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=batch_size),
        classes,
    )


def apply_trigger(image, trigger, mean, std):
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    pixels = image * std + mean
    if trigger == "badnets":
        pixels[:, -3:, -3:] = 1.0
    elif trigger == "blend":
        rows = torch.arange(image.shape[1]).view(-1, 1)
        board = ((rows + torch.arange(image.shape[2])) % 2 == 0).float()
        pixels = (1 - 0.2) * pixels + 0.2 * board
    else:
        raise ValueError(trigger)
    return (pixels.clamp(0.0, 1.0) - mean) / std


class PoisonedDataset(Dataset):
    def __init__(self, base_dataset, poison_indices, target_class, trigger, mean, std):
        self.base_dataset = base_dataset
        self.poison_set = set(poison_indices)
        self.target_class = target_class
        self.trigger = trigger, mean, std
        self.is_poison = [i in self.poison_set for i in range(len(base_dataset))]

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        if idx in self.poison_set:
            return apply_trigger(image, *self.trigger), self.target_class
        return image, label


def select_poison_indices(dataset, poison_fraction, target_class):
    eligible = [i for i in range(len(dataset)) if dataset[i][1] != target_class]
    random.shuffle(eligible)
    return eligible[:max(1, int(len(dataset) * poison_fraction))]


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    for x, y in loader:
        optimizer.zero_grad()
        criterion(model(x), y).backward()
        optimizer.step()
    return 0.0, 0.0


def evaluate(model, loader, criterion, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            criterion(model(x), y)
            correct += model(x).max(1)[1].eq(y).sum().item()
            total += x.size(0)
    return 0.0, 100.0 * correct / total


@torch.no_grad()
def collect_features_logits(model, loader, device):
    model.eval()
    features, logits, labels = [], [], []
    for x, y in loader:
        f = model.forward_features(x)
        features.append(f.numpy())
        logits.append(model.fc(f).numpy())
        labels.append(y.numpy())
    return np.concatenate(features), np.concatenate(logits), np.concatenate(labels)


@torch.no_grad()
def evaluate_asr(model, test_set, device, batch_size, target_class, trigger, mean, std):
    model.eval()
    hits, total = 0, 0
    for i in range(len(test_set)):
        image, label = test_set[i]
        if label == target_class:
            continue
        image = apply_trigger(image, trigger, mean, std)
        hits += int(model(image[None]).argmax(1).item() == target_class)
        total += 1
    return hits / max(total, 1)


def main():
    parser = argparse.ArgumentParser()
    for flag in ("--arch", "--dataset", "--trigger"):
        parser.add_argument(flag)
    parser.add_argument("--poison-fraction", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_set, test_set, _, test_loader, classes = get_dataloaders(args.dataset, "x", 4)
    indices = select_poison_indices(train_set, args.poison_fraction, 0)
    poisoned = PoisonedDataset(train_set, indices, 0, args.trigger, (0.5,) * 3, (0.25,) * 3)
    loader = DataLoader(poisoned, batch_size=4, shuffle=True, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    model = build_model(args.arch, classes)
    initialize_weights(model)
    optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(args.epochs):
        train_epoch(model, loader, criterion, optimizer, None)
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            evaluate(model, test_loader, criterion, None)
    analysis = DataLoader(poisoned, batch_size=4, shuffle=False, num_workers=0)
    features, logits, labels = collect_features_logits(model, analysis, None)
    defense = BackdoorDefense()
    defense.fit(features, labels, args.poison_fraction)
    scores = np.asarray(defense.score_samples(features, logits), dtype=np.float64)
    n_remove = max(1, int(len(scores) * args.poison_fraction * 1.5))
    remove_idx = np.argsort(scores)[-n_remove:]
    is_poison = np.array(poisoned.is_poison, dtype=bool)
    recall = float(is_poison[remove_idx].sum()) / max(float(is_poison.sum()), 1.0)
    print(f"Defense removed {int(is_poison[remove_idx].sum())}/{int(is_poison.sum())} "
          f"poison samples out of {n_remove} flagged "
          f"(recall={recall:.4f}, filter_ratio=1.5*eps)")
    keep = np.ones(len(scores), dtype=bool)
    keep[remove_idx] = False

    class FilteredDataset(Dataset):
        def __init__(self, base_dataset, indices):
            self.base_dataset = base_dataset
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, idx):
            return self.base_dataset[self.indices[idx]]

    filtered = FilteredDataset(poisoned, np.nonzero(keep)[0].tolist())
    retrained = build_model(args.arch, classes)
    initialize_weights(retrained)
    optimizer = optim.SGD(retrained.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    train_epoch(retrained, DataLoader(filtered, batch_size=4), criterion, optimizer, None)
'''
"""A stand-in for the driver: the interface the capture calls, a tiny network."""


def write_clone(root: Path) -> None:
    """Write the stand-in driver, its defense module and one baseline's edit under ``root``.

    Args:
      root: Directory to hold the clone.

    """
    driver = root / upstream.DRIVER
    driver.parent.mkdir(parents=True)
    driver.write_text(DRIVER)
    (root / upstream.DEFENSE).write_text(DEFENSE)
    edits = root / upstream.EDITS
    edits.mkdir(parents=True)
    first = DEFENSE[: DEFENSE.index("class BackdoorDefense")].count("\n") + 1
    last = DEFENSE.count("\n")
    for name in reference.VARIANTS:
        (edits / f"{name}.edit.py").write_text(
            f"OPS = [{{'start_line': {first}, 'end_line': {last}, "
            f"'content': {EDITED!r}}}]\n",
        )


def scripts(tmp_path: Path) -> dict[str, Upstream]:
    """Write the stand-in clone and import every variant of its driver."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return upstream.variants(root, scratch)


def edited_scores(
    features: NDArray[np.float32],
    labels: NDArray[np.int64],
    fraction: float,
) -> torch.Tensor:
    """Return the scores of the edited stand-in defense, fit on what it scores."""
    zero: NDArray[np.bool_] = np.equal(labels, 0)
    shift = fraction * features[zero, 0].sum()
    return torch.from_numpy((shift - features[:, 0]).astype(np.float64))


def test_each_variant_imports_the_driver_with_its_own_defense(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    assert list(variants) == list(reference.VARIANTS)
    features, logits, labels = reference.defense_inputs()
    pristine = vision_upstream.narrowed(
        variants["pristine"],
        upstream.Driver,
    ).BackdoorDefense()
    edited = vision_upstream.narrowed(
        variants["zscore_outlier"],
        upstream.Driver,
    ).BackdoorDefense()
    pristine.fit(features, labels, 0.25)
    edited.fit(features, labels, 0.25)
    expected = torch.softmax(torch.as_tensor(logits), dim=1).numpy().max(axis=1)
    np.testing.assert_array_equal(pristine.score_samples(features, logits), expected)
    np.testing.assert_array_equal(
        edited.score_samples(features, logits),
        edited_scores(features, labels, 0.25).numpy(),
    )


def test_main_is_traced_through_poisoning_filtering_and_retraining(
    tmp_path: Path,
) -> None:
    script = scripts(tmp_path)["pristine"]
    trace = upstream.trace_driver(script, reference.FIRST)
    victim, retrained = trace.networks
    assert len(victim.rates) == reference.EPOCHS_MAIN
    assert victim.evaluated == [1, 10, 20]
    assert victim.settings["momentum"] == 0.9
    assert sum(trace.is_poison) == 2
    assert victim.indices == list(range(reference.MAIN_IMAGES))
    assert len(retrained.indices) == reference.MAIN_IMAGES - 3
    assert trace.features.shape == (reference.MAIN_IMAGES, 4)
    assert trace.scores.dtype == torch.float64
    assert 0.0 <= trace.recall <= 1.0
    record = upstream.main_record(trace, reference.FIRST)
    assert mismatches(reference.main_record(reference.FIRST), record) == []
    inputs = upstream.filter_inputs(trace)
    key = f"main/{reference.FIRST}/is_poison"
    assert mismatches({key: record[key]}, {key: inputs[key]}) == []
    port = reference.filter_record(inputs)
    kept = upstream.filter_record({"pristine": trace})
    assert kept.keys() == {f"filter/pristine/{k}" for k in ("scores", "kept", "recall")}
    assert mismatches({k: port[k] for k in kept}, kept) == []


def test_an_edited_defense_is_fit_and_scored_on_what_main_gives_it(
    tmp_path: Path,
) -> None:
    trace = upstream.trace_driver(scripts(tmp_path)["zscore_outlier"], reference.FIRST)
    expected = edited_scores(
        trace.features.numpy(),
        trace.labels.numpy(),
        reference.SETTINGS[reference.FIRST].fraction,
    )
    assert torch.equal(trace.scores, expected)


def test_tracing_main_silences_only_the_schedulers_warning(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    launch = script.main

    def main() -> None:
        warnings.warn("The driver says something else.", UserWarning, stacklevel=1)
        launch()

    with (
        mock.patch.object(script, "main", main),
        pytest.warns(UserWarning, match="something else"),
    ):
        upstream.trace_driver(script, reference.FIRST)


def test_the_epoch_spy_records_and_reports_no_training() -> None:
    trace = upstream.DriverTrace()
    spy = upstream._EpochSpy(trace, evaluate=mock.Mock())
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    loader = mock.Mock(dataset=SimpleNamespace(is_poison=[False, True]))
    result = spy.train_epoch(model, loader, None, optimizer, torch.device("cpu"))
    assert result == (0.0, 0.0)
    (network,) = trace.networks
    assert network.rates == [0.5]
    assert network.indices == [0, 1]


def test_main_reads_fashion_mnist_from_the_grayscale_split(tmp_path: Path) -> None:
    trace = upstream.trace_driver(
        scripts(tmp_path)["pristine"],
        "mobilenetv2-fmnist-badnets",
    )
    assert sum(trace.is_poison) == 3


def test_every_defense_of_the_driver_is_scored_and_but_clustering_on_a_prefix(
    tmp_path: Path,
) -> None:
    record = upstream.defense_record(scripts(tmp_path))
    port = reference.defense_record()
    assert record.keys() == port.keys()
    assert "defense/activation_clustering/subset" not in record
    pristine = {f"defense/pristine/{part}" for part in ("scores", "subset")}
    assert (
        mismatches({k: port[k] for k in pristine}, {k: record[k] for k in pristine})
        == []
    )
    for name in reference.VARIANTS.keys() - {"pristine"}:
        features, _, labels = reference.defense_inputs(name)
        expected = edited_scores(features, labels, reference.DEFENSE_FRACTION)
        assert torch.equal(record[f"defense/{name}/scores"], expected)


def test_a_setting_builds_its_full_network_and_runs_its_shallowest(
    tmp_path: Path,
) -> None:
    model, draws, record = upstream.setting_record(
        scripts(tmp_path)["pristine"],
        reference.FIRST,
    )
    assert record.keys() == {
        f"settings/{reference.FIRST}/{key}" for key in ("draws", "train", "eval")
    }
    assert draws.shape == (8,)
    assert not torch.equal(draws, record[f"settings/{reference.FIRST}/draws"])
    assert all(not torch.isnan(p).any() for p in model.parameters())


class InProcessLoaders:
    """Builds each ``DataLoader`` without workers, keeping the count it was asked for."""

    def __init__(self) -> None:
        self.workers: list[int] = []

    def __call__(
        self,
        dataset: Dataset[object],
        *,
        num_workers: int = 0,
        batch_size: int = 1,
        shuffle: bool = False,
    ) -> DataLoader[object]:
        """Note ``num_workers`` and return a loader in this process."""
        self.workers.append(num_workers)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def test_the_poisoned_loaders_have_the_drivers_four_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each worker seeds its own transforms, so the draws depend on the count.
    loaders = InProcessLoaders()
    monkeypatch.setattr(upstream, "DataLoader", loaders)
    upstream.poisoned_batches(scripts(tmp_path)["pristine"], reference.FIRST)
    assert loaders.workers == [4] * 3


def test_the_draws_are_counted_in_this_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaders = InProcessLoaders()
    monkeypatch.setattr(upstream, "DataLoader", loaders)
    counts = upstream.upstream_sites(scripts(tmp_path)["pristine"])
    assert loaders.workers == [0] * 3
    assert counts["normal_@nn/init.py:kaiming_normal_"] == 2
    assert any(key.startswith("randperm@data/sampler.py") for key in counts)


def test_importing_a_driver_restores_a_defense_module_already_imported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = ModuleType("custom_backdoor_defense")
    monkeypatch.setitem(sys.modules, "custom_backdoor_defense", sentinel)
    scripts(tmp_path)
    assert sys.modules["custom_backdoor_defense"] is sentinel


def test_poisoning_and_triggers_are_run_through_the_driver(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    poison = upstream.poison_record(script)
    assert mismatches(reference.poison_record(), poison) == []
    triggers = upstream.trigger_record(script)
    assert mismatches(reference.trigger_record(), triggers) == []


def test_the_tiny_record_has_the_ports_keys(tmp_path: Path) -> None:
    record = upstream.tiny_record(scripts(tmp_path)["pristine"], reference.FIRST)
    assert record.keys() == {
        f"tiny/{reference.FIRST}/{key}"
        for key in ("draws", "features", "logits", "labels", "clean_acc", "asr")
    }


def test_every_record_is_of_its_settings_own_network(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    resnet, mobilenet = reference.FIRST, "mobilenetv2-fmnist-badnets"
    draws = [
        upstream.tiny_record(script, setting)[f"tiny/{setting}/draws"]
        for setting in (resnet, mobilenet)
    ] + [
        upstream.setting_record(script, setting)[2][f"settings/{setting}/draws"]
        for setting in (resnet, mobilenet)
    ]
    assert not torch.equal(draws[0], draws[1])
    assert not torch.equal(draws[2], draws[3])


def test_the_tiny_record_holds_the_drivers_accuracies_as_fractions(
    tmp_path: Path,
) -> None:
    script = scripts(tmp_path)["pristine"]
    with (
        mock.patch.object(script, "evaluate", return_value=(0.0, 62.5)),
        mock.patch.object(script, "evaluate_asr", asr_of_target),
    ):
        record = upstream.tiny_record(script, reference.FIRST)
    prefix = f"tiny/{reference.FIRST}/"
    target = reference.SETTINGS[reference.FIRST].target
    expected = {
        f"{prefix}clean_acc": torch.tensor(0.625, dtype=torch.float64),
        f"{prefix}asr": torch.tensor((target + 1) / 16, dtype=torch.float64),
    }
    assert mismatches(expected, {key: record[key] for key in expected}) == []


def asr_of_target(*_args: object, target_class: int, **_options: object) -> float:
    """Stand in for the driver's attack success rate: one rate per target class."""
    return (target_class + 1) / 16


def loaded_pass(batches: list[dict[str, torch.Tensor]]) -> tuple[torch.Tensor, ...]:
    """Return a pass's pixels, labels and source indices, coded in the centre pixel."""
    mean, std = (torch.tensor(s)[:, None, None] for s in upstream.STATS["cifar10"])
    pixels = torch.cat([batch["media"] for batch in batches]) * std + mean
    source = (pixels[:, 2, 16, 16] * 255).round().long() - 1
    return pixels, torch.cat([batch["label"] for batch in batches]), source


def test_the_poisoned_loaders_shuffle_only_to_train(tmp_path: Path) -> None:
    train, analysis = upstream.poisoned_batches(
        scripts(tmp_path)["pristine"],
        reference.FIRST,
        num_workers=0,
    )
    assert (len(train), len(analysis)) == (2, 1)
    assert [len(b["label"]) for b in analysis[0]] == [2, 2, 2, 1]
    order = torch.arange(vision_reference.LOADER_IMAGES)
    assert torch.equal(loaded_pass(analysis[0])[2], order)
    for batches in train:
        _, _, source = loaded_pass(batches)
        assert not torch.equal(source, order)
        assert torch.equal(source.sort().values, order)


def test_the_poisoned_loaders_trigger_the_picked_images(tmp_path: Path) -> None:
    train, analysis = upstream.poisoned_batches(
        scripts(tmp_path)["pristine"],
        reference.FIRST,
        num_workers=0,
    )
    port = reference.setting_data(
        reference.FIRST,
        tmp_path,
        split=reference.synthetic("cifar10"),
        fraction=reference.LOADER_FRACTION,
    )
    for batches in (*train, *analysis):
        pixels, label, source = loaded_pass(batches)
        triggered = (pixels[..., -3:, -3:] > 0.99).flatten(-3).all(dim=-1)
        assert torch.equal(label, port.train_label[source])
        assert torch.equal(triggered, port.is_poison[source])


def test_the_lockstep_trains_with_the_victims_settings(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    task = vision_upstream.narrowed(script, upstream.Driver)
    settings = {str(name): 0.0 for name in vision_reference.HYPERPARAMETERS}
    victim = settings | {"lr": 0.5, "momentum": 0.25, "weight_decay": 0.125}
    trace = upstream.DriverTrace(
        networks=[
            upstream.Network(settings=victim),
            upstream.Network(settings=settings),
        ],
    )
    spy = EpochSpy(task.train_epoch)
    with mock.patch.object(script, "train_epoch", spy):
        upstream.lockstep(script, trace)
    decay = (1 + math.cos(math.pi / vision_reference.EPOCHS)) / 2
    assert spy.rates == pytest.approx([0.5, 0.5 * decay])


@pytest.mark.parametrize("member", ["ResNet", "BasicBlock"])
def test_a_driver_without_the_networks_classes_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    member: str,
) -> None:
    script = scripts(tmp_path)["pristine"]
    monkeypatch.delattr(script, member)
    with pytest.raises(TypeError, match="lacks a member"):
        upstream.poison_record(script)


def test_the_lockstep_records_each_updates_loss_and_state(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    trace = upstream.trace_driver(script, reference.FIRST)
    record, states = upstream.lockstep(script, trace)
    assert record.keys() == reference.lockstep_record().keys()
    assert record["lockstep/loss"].shape == (vision_reference.STEPS,)
    assert record["lockstep/logits"].shape == record["lockstep/probe"].shape
    assert record["lockstep/probe"].shape[-1] == vision_reference.CLASSES
    for index, loss in enumerate(record["lockstep/loss"]):
        expected = torch.nn.functional.cross_entropy(
            record["lockstep/logits"][index],
            vision_reference.fixed_label(index),
        )
        torch.testing.assert_close(loss, expected)
    assert len(states) == vision_reference.STEPS
    assert mismatches(states[0], states[1])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
