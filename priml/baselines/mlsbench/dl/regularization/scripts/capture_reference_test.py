"""Tests for the ``dl-regularization`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56, its launch script passes another
rate and momentum, and its baselines' regularizers are not the real ones, so a
capture of it must name those and nothing it shares with the port.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

import torch

from priml.baselines.mlsbench.dl.regularization import reference, upstream
from priml.baselines.mlsbench.dl.regularization.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path


def stand_in_forward(script: object, arch: str, setting: str) -> dict[str, Tensor]:
    """Stand in for a setting's forward: one value under the setting's prefix."""
    del script, arch
    return {f"settings/{setting}/train": torch.zeros(2)}


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def test_capture_assembles_both_sides_and_every_setting_into_one_report(
    tmp_path: Path,
) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    zero = {"w": torch.zeros(2)}
    lockstep: vision_upstream.Lockstep = ({}, [zero] * vision_reference.STEPS)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    tiny = torch.nn.Linear(2, 3)
    sides = ScriptedSides(
        {
            upstream.pristine_raises: Returning(False),
            upstream.variants: Returning(
                dict.fromkeys(reference.REGULARIZERS, object()),
            ),
            upstream.setting_argv: Returning(["script.py", "--epochs", "200"]),
            upstream.trace_setting: Returning(vision_upstream.MainTrace()),
            upstream.upstream_lockstep: Returning(lockstep),
            upstream.upstream_regularizers: Returning(dict[str, Tensor]()),
            upstream.upstream_record: Returning({"regularizer/x": torch.zeros(2)}),
            reference.setting_batch_size: Returning(torch.ones(2)),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning(
                {"regularizer/x": torch.ones(2), "setting/batch_size": torch.ones(2)},
            ),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
            upstream.upstream_setting_recipe: Returning(
                {"settings/s/recipe": torch.zeros(2)},
            ),
            vision_upstream.tiny_setting_record: stand_in_forward,
            vision_capture_reference.compare_setting: Returning(list[str]()),
            upstream.tiny_network: Returning(tiny),
            reference.tiny_network: Returning(tiny),
            upstream.upstream_setting_regularizers: Returning(dict[str, Tensor]()),
            vision_reference.decode_batches: Returning(
                {"loader/index": torch.zeros(2)},
            ),
            vision_reference.setting_batches: Returning(([[batch]], [[batch]])),
            reference.settings_record: Returning(dict[str, Tensor]()),
            vision_reference.task_settings_record: Returning(dict[str, Tensor]()),
            reference.setting_lockstep_record: stand_in_lockstep,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    settings = list(reference.SETTING_REGULARIZERS)
    fmnist = [s for s in settings if vision_reference.SETTINGS[s].dataset != "cifar100"]
    assert set(captured.record) == {
        "regularizer/x",
        "setting/batch_size",
        "settings/s/recipe",
        *(
            f"settings/{s}/{name}/train"
            for s, variants in reference.SETTING_REGULARIZERS.items()
            for name in variants
        ),
        *(f"settings/{s}/loader/index" for s in fmnist),
    }
    assert captured.report == [
        "pristine: does not raise",
        "main: loss configuration differs",
        "state: 1 tensors against 2",
        "regularizer/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.REGULARIZERS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        *(f"settings/{s}/main: loss configuration differs" for s in settings),
        *(f"missing {k}" for k in sorted(captured.record) if k.startswith("settings/")),
        *(
            f"lockstep/{s}/{name}/{step}: w: 2/2 differ"
            for s in settings
            for name in reference.REGULARIZERS
            for step in range(1, vision_reference.STEPS + 1)
        ),
    ]


def test_the_batch_size_is_the_settings_for_both_loaders() -> None:
    argv = ["script.py", "--batch-size", "128", "--lr", "0.1"]
    assert torch.equal(reference.setting_batch_size(argv), reference.port_batch_size())


def test_the_goldens_hold_every_value_but_the_settings_parameter_gradients(
    tmp_path: Path,
) -> None:
    record = {
        "x/parameters_grad": torch.arange(3),
        "settings/s/x": torch.arange(2),
        "settings/s/x/parameters_grad": torch.arange(4),
    }
    capture_reference.write_goldens(
        tmp_path,
        vision_reference.Captured(record=record, sites={}, report=[]),
    )
    assert read_tensors(tmp_path / "reference.pt").keys() == {"x/parameters_grad"}
    assert read_tensors(tmp_path / "reference_settings.pt").keys() == {"settings/s/x"}


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2), "settings/a/parameters_grad": torch.ones(2)}
    stand_in = Returning(vision_reference.Captured(record=record, sites={}, report=[]))
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == set()


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
