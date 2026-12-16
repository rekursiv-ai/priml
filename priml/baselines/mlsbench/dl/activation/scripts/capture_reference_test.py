"""Tests for the ``dl-activation-function`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-20 and one baseline's activation is
not the real one, so a capture of it must name those and nothing it shares
with the port: ReLU, GELU, Mish, the schedule and the optimizer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest import mock

import sys

import torch

from priml.baselines.mlsbench.dl.activation import reference, upstream
from priml.baselines.mlsbench.dl.activation.experiments import exp000
from priml.baselines.mlsbench.dl.activation.scripts import capture_reference
from priml.baselines.mlsbench.dl.activation.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.model import ResNet
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor

    import pytest

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def test_capture_assembles_both_sides_into_one_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    scripts = {name: object() for name in reference.ACTIVATIONS}
    trace = vision_upstream.MainTrace(best=1.0)
    full = vision_upstream.MainTrace(best=2.0)
    zero = {"w": torch.zeros(2)}
    lockstep = ({"lockstep/x/loss": torch.zeros(2)}, [zero] * vision_reference.STEPS)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    stand_ins = {
        (upstream, "variants"): scripts,
        (upstream, "trace_setting"): trace,
        (vision_upstream, "trace_main"): full,
        (upstream, "upstream_lockstep"): lockstep,
        (upstream, "upstream_record"): {"activation/x": torch.zeros(2)},
        (vision_upstream, "upstream_batches"): ([[batch]], [[batch]]),
        (capture_reference, "compare_setting"): ["setting/train: differs"],
        (vision_capture_reference, "compare_full_size"): ["state: 1 tensors against 2"],
        (reference, "port_record"): {"activation/x": torch.ones(2)},
        (vision_reference, "dataset_batches"): ([[moved]], [[batch]]),
        (vision_capture_reference, "compare_task_settings"): (
            {"settings/s/x/train": torch.zeros(2)},
            ["settings/s/x/state: differs"],
        ),
        (vision_upstream, "setting_lockstep"): {
            "s/x": ({"settings/s/lockstep/x/loss": torch.zeros(2)}, [zero] * 2),
        },
        (reference, "settings_record"): {"settings/s/lockstep/x/loss": torch.ones(2)},
    }
    mocks = {key: mock.Mock(return_value=value) for key, value in stand_ins.items()}
    for (module, name), stand_in in mocks.items():
        monkeypatch.setattr(module, name, stand_in)
    monkeypatch.setattr(reference, "lockstep_record", stand_in_lockstep)
    monkeypatch.setattr(reference, "setting_lockstep_record", stand_in_lockstep)
    root, scratch = tmp_path / "root", tmp_path / "scratch"
    captured = capture_reference.capture(root, scratch)
    relu = scripts["relu"]
    called = {key: m.call_args_list for key, m in mocks.items()}
    run_lockstep = mocks[upstream, "upstream_lockstep"]
    assert called == {
        (upstream, "variants"): [mock.call(root, scratch)],
        (upstream, "trace_setting"): [mock.call(relu)],
        (vision_upstream, "trace_main"): [mock.call(relu)],
        (upstream, "upstream_lockstep"): [
            mock.call(script, name, trace) for name, script in scripts.items()
        ],
        (upstream, "upstream_record"): [
            mock.call(scripts, trace, dict.fromkeys(scripts, lockstep)),
        ],
        (vision_upstream, "upstream_batches"): [
            mock.call(relu, dataset=upstream.DATASET),
        ],
        (capture_reference, "compare_setting"): [mock.call(relu, trace)],
        (vision_capture_reference, "compare_full_size"): [mock.call(relu, full)],
        (reference, "port_record"): [mock.call()],
        (vision_reference, "dataset_batches"): [
            mock.call(exp000().dataset, scratch, split=mock.ANY),
        ],
        (vision_capture_reference, "compare_task_settings"): [
            mock.call(scripts, reference.SETTING_ACTIVATIONS, scratch, pristine="relu"),
        ],
        (vision_upstream, "setting_lockstep"): [
            mock.call(run_lockstep, scripts, reference.SETTING_ACTIVATIONS, trace),
        ],
        (reference, "settings_record"): [mock.call()],
    }
    split = cast(
        "tuple[Tensor, Tensor]",
        mocks[vision_reference, "dataset_batches"].call_args.kwargs["split"],
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(split, vision_reference.synthetic_split(), strict=True)
    )
    assert captured.sites == {}
    assert set(captured.record) == {
        "activation/x",
        "settings/s/x/train",
        "settings/s/lockstep/x/loss",
    }
    assert captured.report == [
        "setting/train: differs",
        "state: 1 tensors against 2",
        "activation/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.ACTIVATIONS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/x/state: differs",
        "settings/s/lockstep/x/loss: 2/2 differ",
        *(f"lockstep/s/x/{step}: w: 2/2 differ" for step in (1, 2)),
    ]


def test_the_setting_comparison_names_a_network_that_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    script = upstream.variants(root, scratch)["relu"]
    with vision_upstream.hidden_accelerators():
        trace = upstream.trace_setting(script)
    full_step = vision_reference.full_step

    def shallow(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
        def build() -> VisionTrainLoop:
            config = factory()
            assert isinstance(config.step.model, ResNet.Config)
            config.step.model.blocks_per_stage = (1, 1, 1)
            return config

        return full_step(build)

    monkeypatch.setattr(vision_reference, "full_step", shallow)
    report = capture_reference.compare_setting(script, trace)
    assert report[0].startswith("state: ")
    assert [line.split(":")[0] for line in report[1:]] == [
        "setting/train",
        "setting/eval",
    ]


def test_main_writes_the_golden_when_every_comparison_is_exact(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    record = {"x": torch.arange(3)}
    result = vision_reference.Captured(record=record, sites={}, report=[])
    monkeypatch.setattr(capture_reference, "capture", mock.Mock(return_value=result))
    out = tmp_path / "out"
    argv = ["capture", "--root", str(tmp_path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert capture_reference.main() == 0
    assert f"0 mismatches; wrote 1 values to {out}." in capsys.readouterr().out
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == set()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
