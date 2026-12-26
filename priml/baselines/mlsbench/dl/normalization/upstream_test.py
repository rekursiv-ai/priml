"""Tests for the runs of the ``dl-normalization`` script, against a stand-in clone.

The stand-in has the script's interface with a tiny network whose one norm is a
``CustomNorm`` wrapping batch norm; its baselines' edits replace that class.
``write_clone`` is shared with the capture's tests.

The script it stands in for, whose repository publishes no license:
https://github.com/Imbernoulli/MLS-Bench/blob/80cf5c5cc8f70fb1b09f185e59ebf5eca04f610c/harbor/tasks-docker/mls-bench__dl-normalization/tests/meta/pristine/pytorch-vision/custom_norm.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, override
from unittest import mock

from torch import nn

import torch

from priml.baselines.mlsbench.dl.normalization import upstream
from priml.baselines.mlsbench.dl.vision import (
    reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.testing import EpochSpy, Recording
from priml.baselines.mlsbench.dl.vision.train_step import cosine_annealing
from priml.baselines.mlsbench.dl.vision.upstream_test import SETTINGS_SCRIPT
from priml.testing.golden import mismatches, read_tensors


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD / "testdata"

CUSTOM_NORM: Final = (
    "class CustomNorm(nn.Module):\n"
    "    def __init__(self, num_features):\n"
    "        super().__init__()\n"
    "        self.norm = nn.BatchNorm2d(num_features)\n"
    "\n"
    "    def forward(self, x):\n"
    "        return self.norm(x)\n"
)
"""The stand-in's normalization class, which the baselines' edits replace."""

SCRIPT: Final = (
    SETTINGS_SCRIPT.replace(
        "def compute_loss(logits, targets, config):\n"
        "    return F.cross_entropy(logits, targets)\n",
        CUSTOM_NORM,
    )
    .replace(
        "        self.fc = nn.Linear(4, num_classes)\n",
        "        self.bn = CustomNorm(4)\n        self.fc = nn.Linear(4, num_classes)\n",
    )
    .replace("F.relu(self.conv(x))", "F.relu(self.bn(self.conv(x)))")
    .replace(
        "def train_epoch(model, loader, optimizer, device, config):",
        "def train_epoch(model, loader, criterion, optimizer, device):",
    )
    .replace("compute_loss(model(x), y, config)", "criterion(model(x), y)")
    .replace("def evaluate(model, loader, device, config):", "def evaluate(*args):")
    .replace(
        '    config = {"num_classes": classes, "epoch": 0, "total_epochs": args.epochs}\n',
        "    criterion = nn.CrossEntropyLoss()\n",
    )
    .replace(
        '        config["epoch"] = epoch\n'
        "        train_epoch(model, train_loader, optimizer, None, config)\n"
        "        best = max(best, evaluate(model, test_loader, None, config)[1])\n",
        "        train_epoch(model, train_loader, criterion, optimizer, None)\n"
        "        best = max(best, evaluate(model, test_loader, criterion, None)[1])\n",
    )
    + """

class VGG(nn.Module):
    VGG16_CFG = [64, "M"]


class MobileNetV2(nn.Module):
    CFG = [[1, 16, 1, 1]]
"""
)
"""A stand-in for the ``dl-normalization`` script.

Its ``build_model`` builds the stand-in ResNet for every ``--arch``; the
architecture tables exist so the shallowest-network build can patch them."""

BODIES: Final = {
    "group_norm": "nn.GroupNorm(1, num_features)",
    "batch_instance_norm": "nn.InstanceNorm2d(num_features, affine=True)",
    "switchable_norm": "nn.BatchNorm2d(num_features, eps=0.5)",
}
"""The layer each baseline's edit wraps in ``CustomNorm``."""


def write_clone(root: Path) -> None:
    """Write the stand-in script and the three baselines' edits under ``root``.

    Args:
      root: Directory to hold the clone.

    """
    script = root / upstream.PRISTINE
    script.parent.mkdir(parents=True)
    script.write_text(SCRIPT)
    edits = root / upstream.EDITS
    edits.mkdir(parents=True)
    first = SCRIPT.split(CUSTOM_NORM)[0].count("\n") + 1
    last = first + CUSTOM_NORM.count("\n") - 1
    for name, body in BODIES.items():
        content = CUSTOM_NORM.replace("nn.BatchNorm2d(num_features)", body)
        (edits / f"{name}.edit.py").write_text(
            f"OPS = [{{'start_line': {first}, 'end_line': {last}, "
            f"'content': {content!r}}}]\n",
        )


def scripts(tmp_path: Path) -> dict[str, vision_upstream.Upstream]:
    """Write the stand-in clone and import every variant of its script."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return upstream.variants(root, scratch)


def test_each_variant_carries_its_baselines_norm(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    assert list(variants) == ["batch_norm", *upstream.EDITED]
    traces = {
        name: vision_upstream.trace_main(script) for name, script in variants.items()
    }
    assert "bn.norm.running_mean" in traces["batch_norm"].state
    assert "bn.norm.running_mean" not in traces["group_norm"].state
    assert upstream.upstream_groups(variants["group_norm"])[
        "norm/group_norm/groups"
    ].tolist() == [1] * len(upstream.GROUP_CHANNELS)


def test_the_norm_run_records_output_and_every_gradient(tmp_path: Path) -> None:
    record = upstream.upstream_norm(scripts(tmp_path)["batch_norm"], "batch_norm")
    assert record["norm/batch_norm/train"].shape == upstream.FEATURES_SHAPE
    assert record["norm/batch_norm/grad_input"].shape == upstream.FEATURES_SHAPE
    assert record["norm/batch_norm/grad_params"].shape == (
        2 * upstream.FEATURES_SHAPE[1],
    )
    assert not torch.equal(
        record["norm/batch_norm/train"],
        record["norm/batch_norm/eval"],
    )


class ScaledInTraining(nn.Module):
    """Scales each channel by a learned weight while training, and not in evaluation."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.arange(num_features) + 2.0)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight[:, None, None] if self.training else x


def test_the_norm_run_is_one_weighted_backward_then_an_evaluation() -> None:
    features, cotangent = upstream.fixed_features()
    record = upstream.norm_run(ScaledInTraining, "x")
    weight = torch.arange(upstream.FEATURES_SHAPE[1]) + 2.0
    expected = {
        "norm/x/train": features * weight[:, None, None],
        "norm/x/grad_input": cotangent * weight[:, None, None],
        "norm/x/grad_params": (features * cotangent).sum(dim=(0, 2, 3)),
        "norm/x/eval": features,
    }
    assert mismatches(expected, record) == []


def test_the_fixed_features_are_the_pattern_the_reference_was_run_on() -> None:
    features, cotangent = upstream.fixed_features()
    assert features.shape == cotangent.shape == upstream.FEATURES_SHAPE
    assert features.flatten()[:5].tolist() == [-1.375, -0.5, 0.375, 1.25, -0.75]
    assert cotangent.flatten()[:5].tolist() == [-1.5, -0.25, 1.0, -1.0, 0.25]


def test_lockstep_builds_the_settings_arch(tmp_path: Path) -> None:
    script = scripts(tmp_path)["batch_norm"]
    trace = vision_upstream.trace_main(script)
    building = Recording(script.build_model)
    with mock.patch.object(script, "build_model", building):
        upstream.upstream_lockstep(script, "x", trace, arch="vgg16bn")
    assert building.calls == [(("vgg16bn", reference.CLASSES), {})]


def test_lockstep_trains_on_the_cpu_at_the_annealed_rate(tmp_path: Path) -> None:
    script = scripts(tmp_path)["batch_norm"]
    trace = vision_upstream.trace_main(script)
    training = EpochSpy(vision_upstream.narrowed(script, upstream.Script).train_epoch)
    with mock.patch.object(script, "train_epoch", training):
        upstream.upstream_lockstep(script, "x", trace)
    assert training.devices == [torch.device("cpu")] * reference.STEPS
    assert training.rates == [
        cosine_annealing(epoch, base_lr=0.1, total_epochs=reference.EPOCHS)
        for epoch in range(reference.STEPS)
    ]


def test_lockstep_records_two_updates(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    trace = vision_upstream.trace_main(variants["batch_norm"])
    record, states = upstream.upstream_lockstep(variants["group_norm"], "g", trace)
    assert record["lockstep/g/loss"].shape == (reference.STEPS,)
    assert record["lockstep/g/probe"].shape == (reference.STEPS, 2, reference.CLASSES)
    assert len(states) == reference.STEPS
    assert not torch.equal(states[0]["fc.weight"], states[1]["fc.weight"])


def test_the_setting_lockstep_runs_every_norm_at_every_setting(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    trace = vision_upstream.trace_main(variants["batch_norm"])
    lockstep = vision_upstream.setting_lockstep(
        upstream.upstream_lockstep,
        variants,
        ["mobilenetv2-fmnist"],
        trace,
    )
    assert set(lockstep) == {f"mobilenetv2-fmnist/{name}" for name in variants}
    record, states = lockstep["mobilenetv2-fmnist/group_norm"]
    assert set(record) == {
        f"settings/mobilenetv2-fmnist/lockstep/group_norm/{part}"
        for part in ("loss", "logits", "probe")
    }
    assert len(states) == reference.STEPS


def test_the_record_holds_every_norm_and_the_recipe(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    traces = {
        name: vision_upstream.trace_main(script) for name, script in variants.items()
    }
    lockstep = {
        name: upstream.upstream_lockstep(script, name, traces["batch_norm"])
        for name, script in variants.items()
    }
    record = upstream.upstream_record(variants, traces, lockstep)
    golden = read_tensors(_DATA / "reference.pt")
    assert {k: v.dtype for k, v in record.items()} == {
        k: v.dtype for k, v in golden.items()
    }
    assert record["schedule/lr"].shape == (200,)
    assert record["optimizer/settings"].shape == (len(reference.HYPERPARAMETERS),)
    assert record["best/accuracy"].item() == traces["batch_norm"].best
    for name, trace in traces.items():
        assert record[f"draws/{name}"] is trace.draws


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
