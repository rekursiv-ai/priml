"""Tests for the runs of the ``optimization-gradient-compression`` script, against a stand-in.

The stand-in has the script's interface: its own tiny network, loaders over
torchvision datasets (cropping with less padding than the script), a warmup cosine, an editable ``Compressor`` and a
``train`` that evaluates on the first, every tenth and the last epoch. Its
baselines' edits replace the ``Compressor`` class. ``write_clone`` is shared
with the capture's tests.

The script it stands in for, whose repository publishes no license:
https://github.com/Imbernoulli/MLS-Bench/blob/80cf5c5cc8f70fb1b09f185e59ebf5eca04f610c/harbor/tasks-docker/mls-bench__optimization-gradient-compression/tests/meta/pristine/pytorch-vision/custom_compressor.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast
from unittest import mock

from treekle import from_plain

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.opt.gradient_compression import reference, upstream


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor
    from torch.utils.data import DataLoader


COMPRESSOR: Final = """\
class Compressor:
    def __init__(self, compress_ratio=0.01):
        self.compress_ratio = compress_ratio

    def compress(self, tensor, name):
        return [tensor.clone()], tensor.shape

    def decompress(self, compressed_tensors, ctx):
        return compressed_tensors[0].view(ctx)
"""
"""The stand-in's pristine compressor, which the baselines' edits replace."""

SCRIPT: Final = (
    '''\
"""A stand-in for the optimization-gradient-compression script."""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class BasicBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("block", torch.ones(1))


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3, padding=1)
        self.stages = nn.ModuleList(
            nn.ModuleList(block() for _ in range(count)) for count in num_blocks
        )
        self.linear = nn.Linear(2, num_classes)

    def forward(self, x):
        return self.linear(F.adaptive_avg_pool2d(F.relu(self.conv(x)), 1).flatten(1))


def build_model(model_name, num_classes, device):
    if model_name not in ("resnet20", "resnet56", "vgg11"):
        raise ValueError(model_name)
    return ResNet(BasicBlock, [1, 1, 1], num_classes).to(device)


def get_dataloaders(dataset_name, batch_size, num_workers=2):
    Dataset = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    stats = (
        ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        if dataset_name == "cifar10"
        else ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    )
    train_set = Dataset("/unused", train=True, download=False, transform=transforms.Compose([
        transforms.RandomCrop(32, padding=2),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ]))
    test_set = Dataset("/unused", train=False, download=False, transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(*stats),
    ]))
    return (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(test_set, batch_size=256, shuffle=False),
        10 if dataset_name == "cifar10" else 100,
    )


'''
    + COMPRESSOR
    + """

def cosine_lr(optimizer, epoch, total_epochs, warmup_epochs, base_lr, min_lr=0.0):
    if epoch < warmup_epochs:
        lr = base_lr * (epoch + 1) / (warmup_epochs + 1)
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        lr = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def evaluate(model, test_loader, device):
    model.eval()
    correct, total, total_loss = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            total_loss += F.cross_entropy(outputs, labels, reduction="sum").item()
            correct += outputs.max(1)[1].eq(labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total, total_loss / total


def train(args):
    torch.manual_seed(args.seed)
    train_loader, test_loader, num_classes = get_dataloaders(args.dataset, args.batch_size)
    device = torch.device("cpu")
    model = build_model(args.model, num_classes, device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=args.weight_decay)
    compressor = Compressor(compress_ratio=args.compress_ratio)
    best_acc = 0.0
    for epoch in range(args.epochs):
        cosine_lr(optimizer, epoch, args.epochs, args.warmup_epochs, args.lr,
                  min_lr=args.lr * 0.01)
        model.train()
        assert len(train_loader) == 1
        for images, labels in train_loader:
            optimizer.zero_grad()
            F.cross_entropy(model(images), labels).backward()
            for name, param in model.named_parameters():
                compressed, ctx = compressor.compress(param.grad.data, name)
                param.grad.data = compressor.decompress(compressed, ctx)
            optimizer.step()
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == args.epochs - 1:
            best_acc = max(best_acc, evaluate(model, test_loader, device)[0])
            print(f"epoch={epoch + 1} best_acc={best_acc:.2f} so far")
    test_acc, test_loss = evaluate(model, test_loader, device)
    best_acc = max(best_acc, test_acc)
    print(f"TEST_METRICS test_acc={test_acc:.2f} best_acc={best_acc:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet20')
    parser.add_argument('--dataset', type=str, default='cifar10')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--warmup-epochs', type=int, default=WARMUP)
    parser.add_argument('--compress-ratio', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=42)
    train(parser.parse_args())
"""
)
"""A stand-in for the ``optimization-gradient-compression`` script."""

CLASSES: Final = {
    "topk_ef": COMPRESSOR.replace(
        "        self.compress_ratio = compress_ratio\n",
        "        self.compress_ratio = compress_ratio\n        self.residuals = {}\n",
    ).replace(
        "        return [tensor.clone()], tensor.shape\n",
        "        self.residuals[name] = tensor * self.compress_ratio\n"
        "        return [tensor / 2], tensor.shape\n",
    ),
    "qsgd": COMPRESSOR.replace(
        "        return [tensor.clone()], tensor.shape\n",
        "        return [tensor * torch.rand_like(tensor)], tensor.shape\n",
    ),
    "signsgd": COMPRESSOR.replace("tensor.clone()", "tensor.sign()"),
}
"""The class each baseline's edit puts in place of the compressor."""


def write_clone(root: Path, *, warmup: int = 5) -> None:
    """Write the stand-in script and the three baselines' edits under ``root``.

    Args:
      root: Directory to hold the clone.
      warmup: The stand-in's ``--warmup-epochs`` default.

    """
    script = root / upstream.PRISTINE
    script.parent.mkdir(parents=True)
    script.write_text(SCRIPT.replace("default=WARMUP", f"default={warmup}"))
    edits = root / upstream.EDITS
    edits.mkdir(parents=True)
    first = SCRIPT[: SCRIPT.index(COMPRESSOR)].count("\n") + 1
    last = first + COMPRESSOR.count("\n") - 1
    for name, content in CLASSES.items():
        (edits / f"{name}.edit.py").write_text(
            f"OPS = [{{'start_line': {first}, 'end_line': {last}, "
            f"'content': {content!r}}}]\n",
        )


def scripts(tmp_path: Path) -> dict[str, upstream.Script]:
    """Write the stand-in clone and import every variant of its script."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return upstream.variants(root, scratch)


def test_each_variant_carries_its_baselines_compressor(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    assert list(variants) == ["none", *upstream.EDITED]
    none = upstream.upstream_compressor(variants["none"], "none")
    signs = upstream.upstream_compressor(variants["signsgd"], "signsgd")
    assert torch.equal(
        none["compressor/none/weight"][0],
        reference.fixed_gradients(0)["weight"],
    )
    assert torch.equal(
        signs["compressor/signsgd/bias"],
        none["compressor/none/bias"].sign(),
    )
    assert not any("residual" in key for key in none)


def test_a_stateful_compressor_records_its_residuals(tmp_path: Path) -> None:
    record = upstream.upstream_compressor(scripts(tmp_path)["topk_ef"], "topk_ef")
    last = reference.COMPRESSION_STEPS - 1
    assert torch.equal(
        record["compressor/topk_ef/residual/weight"],
        reference.fixed_gradients(last)["weight"] * upstream.COMPRESS_RATIO,
    )


def test_a_random_compressor_draws_from_the_seeded_generator(tmp_path: Path) -> None:
    script = scripts(tmp_path)["qsgd"]
    first = upstream.upstream_compressor(script, "qsgd")
    again = upstream.upstream_compressor(script, "qsgd")
    assert torch.equal(first["compressor/qsgd/weight"], again["compressor/qsgd/weight"])


def test_lockstep_records_one_update_per_epoch(tmp_path: Path) -> None:
    record, states = upstream.upstream_lockstep(scripts(tmp_path)["none"], "none")
    epochs = reference.LOCKSTEP_EPOCHS
    assert record["lockstep/none/loss"].shape == (epochs,)
    assert record["lockstep/none/probe"].shape == (epochs, 2, vision_reference.CLASSES)
    assert len(states) == epochs
    assert not torch.equal(states[0]["conv.weight"], states[1]["conv.weight"])
    for index in range(epochs):
        torch.testing.assert_close(
            record["lockstep/none/loss"][index],
            torch.nn.functional.cross_entropy(
                record["lockstep/none/logits"][index],
                vision_reference.fixed_label(index),
            ),
        )


def test_lockstep_trains_one_basic_block_per_stage(tmp_path: Path) -> None:
    _, states = upstream.upstream_lockstep(scripts(tmp_path)["none"], "none")
    blocks = [name for name in states[0] if name.endswith(".block")]
    assert blocks == [f"stages.{stage}.0.block" for stage in range(3)]


def test_lockstep_warms_up_for_the_lockstep_epochs(tmp_path: Path) -> None:
    script = scripts(tmp_path)["none"]
    record, _ = upstream.upstream_lockstep(script, "none")
    run = upstream.run_train(
        script,
        epochs=reference.LOCKSTEP_EPOCHS,
        scripted=False,
        warmup=reference.LOCKSTEP_WARMUP,
    )
    assert torch.equal(record["lockstep/none/loss"], torch.stack(run.losses))


def test_a_scripted_run_reports_each_evaluated_epoch_once(tmp_path: Path) -> None:
    script = scripts(tmp_path)["none"]
    run = upstream.run_train(script, epochs=12, scripted=True)
    assert run.eval_epochs == [1, 10, 12, 12]
    assert run.accuracies == [
        100.0 * correct / vision_reference.SCRIPTED_TOTAL
        for correct in vision_reference.SCRIPTED_CORRECT[:3]
    ]


def test_the_trace_sees_the_schedule_cadence_and_best_accuracy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vision_reference, "PROBE_SHAPE", (2, 3, 2, 3))
    root = tmp_path / "clone"
    write_clone(root)
    script = vision_upstream.narrowed(
        vision_upstream.load_script(root / upstream.PRISTINE),
        upstream.Script,
    )
    record = upstream.upstream_trace(script, epochs=12)
    assert record["schedule/exp000"][0].item() == 0.1 / 6
    assert record["schedule/exp004"][5].item() == 0.05
    assert record["eval/epochs"].tolist() == [1, 10, 12]
    evaluations = len(record["eval/epochs"])
    best = (
        100.0
        * max(vision_reference.SCRIPTED_CORRECT[:evaluations])
        / vision_reference.SCRIPTED_TOTAL
    )
    assert record["best/accuracy"].item() == float(f"{best:.2f}")
    assert torch.equal(
        record["optimizer/exp000"],
        reference.schedule_record("exp000")["optimizer/exp000"],
    )


@pytest.mark.parametrize("warmup", [5, 3])
def test_the_trace_runs_at_the_scripts_own_argument_defaults(
    tmp_path: Path,
    warmup: int,
) -> None:
    root = tmp_path / "clone"
    write_clone(root, warmup=warmup)
    script = upstream.variants(root, tmp_path)["none"]
    args = upstream.script_arguments(script, [])
    assert from_plain(cast(object, args.warmup_epochs), int) == warmup
    run = upstream.run_train(script, epochs=1, scripted=True)
    assert run.rates == [0.1 / (warmup + 1)]


def test_metrics_run_the_scripts_evaluate(tmp_path: Path) -> None:
    record = upstream.upstream_metrics(scripts(tmp_path)["none"])
    assert record.keys() == {"metric/accuracy", "metric/loss"}
    assert {value.dtype for value in record.values()} == {torch.float64}
    assert record["metric/loss"].item() > 0


def network_size(
    model: torch.nn.Module,
    test_loader: object,
    device: torch.device,
) -> tuple[float, float]:
    """Stand in for the script's ``evaluate``: the network's class and block counts."""
    del test_loader, device
    return len(model.get_parameter("linear.weight")), len(list(model.buffers()))


def test_metrics_evaluate_the_shallowest_network(tmp_path: Path) -> None:
    script = scripts(tmp_path)["none"]
    with mock.patch.object(script, "evaluate", network_size):
        record = upstream.upstream_metrics(script)
    assert record["metric/accuracy"].item() == vision_reference.CLASSES
    assert record["metric/loss"].item() == len([1, 1, 1])


def test_the_network_record_matches_the_ports_keys(tmp_path: Path) -> None:
    record, state = upstream.upstream_network(scripts(tmp_path)["none"], "exp004")
    assert record["draws/exp004"].shape == (8,)
    assert set(record) == {
        "draws/exp004",
        "forward/exp004/train",
        "forward/exp004/eval",
    }
    assert [name for name in state if not name.startswith("stages.")] == [
        "conv.weight",
        "conv.bias",
        "linear.weight",
        "linear.bias",
    ]


def test_loaders_and_transforms_read_the_synthetic_split(tmp_path: Path) -> None:
    script = scripts(tmp_path)["none"]
    train, evaluation = upstream.upstream_batches(script, "cifar100", num_workers=0)
    assert len(train) == len(evaluation) == vision_reference.LOADER_PASSES
    labels = torch.cat([batch["label"] for batch in evaluation[0]])
    assert labels.tolist() == list(range(vision_reference.LOADER_IMAGES))
    record = upstream.upstream_transforms(script)
    assert record["transform/exp000"].shape == reference.TEST_IMAGE_SHAPE


def requested_workers(
    script: upstream.Script,
    monkeypatch: pytest.MonkeyPatch,
) -> list[int]:
    """Serve ``script``'s loaders in this process; return the counts it is asked for."""
    requested: list[int] = []
    get_dataloaders = script.get_dataloaders

    def recording(
        dataset_name: str,
        batch_size: int,
        num_workers: int = 2,
    ) -> tuple[
        DataLoader[tuple[Tensor, Tensor]],
        DataLoader[tuple[Tensor, Tensor]],
        int,
    ]:
        requested.append(num_workers)
        return get_dataloaders(dataset_name, batch_size, num_workers=0)

    monkeypatch.setattr(script, "get_dataloaders", recording)
    return requested


def test_batches_come_from_the_scripts_two_worker_loaders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The script's own count: each worker seeds its own transforms, so the crops
    # a pass draws depend on it. Recording the request avoids spawning workers.
    script = scripts(tmp_path)["none"]
    requested = requested_workers(script, monkeypatch)
    train, evaluation = upstream.upstream_batches(script, "cifar10")
    assert requested == [2]
    assert [set(batch) for batch in train[0]] == [{"media", "label"}] * 4
    assert [set(batch) for batch in evaluation[0]] == [{"media", "label"}]


def test_draws_are_counted_with_the_loaders_in_this_process(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    variants = scripts(tmp_path)
    requested = requested_workers(variants["none"], monkeypatch)
    upstream.upstream_sites(variants["none"], variants["qsgd"])
    assert requested == [0]


def test_the_sites_name_the_edit_not_its_scratch_directory(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    counts = upstream.upstream_sites(variants["none"], variants["qsgd"])
    assert (
        counts["rand_like@edits/qsgd.py:compress"]
        == len(reference.GRADIENT_SHAPES) * reference.COMPRESSION_STEPS
    )
    assert (
        counts["randperm@data/sampler.py:__iter__"]
        == 2 * vision_reference.LOADER_PASSES
    )
    assert any(site.startswith("randint@transforms/transforms.py") for site in counts)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
