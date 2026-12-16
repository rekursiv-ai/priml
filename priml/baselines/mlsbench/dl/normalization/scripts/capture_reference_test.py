"""Tests for the ``dl-normalization`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines' norms are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the schedule, the optimizer and the reported accuracy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest import mock

import sys

import torch

from priml.baselines.mlsbench.dl.normalization import reference, upstream
from priml.baselines.mlsbench.dl.normalization.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor

    import pytest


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
    scripts = {name: object() for name in reference.NORMS}
    traces = {
        name: vision_upstream.MainTrace(best=float(index))
        for index, name in enumerate(scripts)
    }
    zero = {"w": torch.zeros(2)}
    lockstep = ({"lockstep/x/loss": torch.zeros(2)}, [zero] * vision_reference.STEPS)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    stand_ins = {
        (upstream, "variants"): scripts,
        (upstream, "upstream_lockstep"): lockstep,
        (upstream, "upstream_record"): {"norm/x": torch.zeros(2)},
        (vision_upstream, "upstream_batches"): ([[batch]], [[batch]]),
        (vision_capture_reference, "compare_full_size"): ["state: 1 tensors against 2"],
        (reference, "port_record"): {"norm/x": torch.ones(2)},
        (vision_reference, "loader_batches"): ([[moved]], [[batch]]),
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
    mocks[vision_upstream, "trace_main"] = mock.Mock(side_effect=list(traces.values()))
    for (module, name), stand_in in mocks.items():
        monkeypatch.setattr(module, name, stand_in)
    monkeypatch.setattr(reference, "lockstep_record", stand_in_lockstep)
    monkeypatch.setattr(reference, "setting_lockstep_record", stand_in_lockstep)
    root, scratch = tmp_path / "root", tmp_path / "scratch"
    captured = capture_reference.capture(root, scratch)
    pristine = traces["batch_norm"]
    run_lockstep = mocks[upstream, "upstream_lockstep"]
    assert {key: m.call_args_list for key, m in mocks.items()} == {
        (upstream, "variants"): [mock.call(root, scratch)],
        (vision_upstream, "trace_main"): [mock.call(s) for s in scripts.values()],
        (upstream, "upstream_lockstep"): [
            mock.call(s, n, pristine) for n, s in scripts.items()
        ],
        (upstream, "upstream_record"): [
            mock.call(scripts, traces, dict.fromkeys(scripts, lockstep)),
        ],
        (vision_upstream, "upstream_batches"): [mock.call(scripts["batch_norm"])],
        (vision_capture_reference, "compare_full_size"): [
            mock.call(scripts[n], traces[n], factory)
            for n, factory in reference.NORMS.items()
        ],
        (reference, "port_record"): [mock.call()],
        (vision_reference, "loader_batches"): [mock.call(scratch)],
        (vision_capture_reference, "compare_task_settings"): [
            mock.call(scripts, reference.SETTING_NORMS, scratch, pristine="batch_norm"),
        ],
        (vision_upstream, "setting_lockstep"): [
            mock.call(run_lockstep, scripts, reference.SETTING_NORMS, pristine),
        ],
        (reference, "settings_record"): [mock.call()],
    }
    assert captured.sites == {}
    assert set(captured.record) == {
        "norm/x",
        "settings/s/x/train",
        "settings/s/lockstep/x/loss",
    }
    assert captured.report == [
        *(f"full/{name}: state: 1 tensors against 2" for name in reference.NORMS),
        "norm/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.NORMS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/x/state: differs",
        "settings/s/lockstep/x/loss: 2/2 differ",
        *(f"lockstep/s/x/{step}: w: 2/2 differ" for step in (1, 2)),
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
