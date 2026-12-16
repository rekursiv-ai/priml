"""Tests for the ``dl-residual-connection`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its baselines' blocks are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the schedule and the optimizer.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import torch

from priml.baselines.mlsbench.dl.residual import reference, upstream
from priml.baselines.mlsbench.dl.residual.scripts import capture_reference
from priml.baselines.mlsbench.dl.residual.upstream_test import write_clone
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.model import ResNet
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep
    from priml.baselines.mlsbench.dl.vision.upstream import Batches


_CWD: Final[Path] = Path(__file__).resolve().parent

_DATA: Final = _CWD.parent / "testdata"


def passes(fill: float) -> tuple[Batches, Batches]:
    """Return one training and one test pass of a single ``(2, 3)`` batch."""
    batch = {"media": torch.full((2, 3), fill), "label": torch.arange(2)}
    return [[batch]], [[batch]]


def port_lockstep(name: str, *, states: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """Stand in for the port's lockstep: one tensor per state."""
    states += [{"w": torch.zeros(2)} for _ in range(vision_reference.STEPS)]
    return {f"lockstep/{name}/loss": torch.zeros(2)}


def shallow_step(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
    """Build ``factory``'s step with one identity and one projected block."""
    config = factory()
    assert isinstance(config.step.model, ResNet.Config)
    config.step.model.channels_hidden = (2, 3)
    config.step.model.blocks_per_stage = (1, 1)
    return vision_reference.full_step(lambda: config)


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """The port-side runs are tested in ``reference_test``; here they are stand-ins."""
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    stored = read_tensors(_DATA / "reference.pt")
    settings = {"settings/x": torch.zeros(2)}
    sides = ScriptedSides(
        {
            reference.port_record: Returning(stored),
            reference.lockstep_record: port_lockstep,
            vision_reference.full_step: shallow_step,
            vision_reference.loader_batches: Returning(passes(1.0)),
            vision_upstream.upstream_batches: Returning(passes(0.0)),
            vision_capture_reference.compare_full_size: Returning(
                ["full size differs"],
            ),
            # The real one trains every setting; its own test below covers it.
            capture_reference.capture_settings: Returning(
                (settings, ["settings differ"]),
            ),
            reference.settings_record: Returning(settings),
        },
    )
    captured = capture_reference.capture(root, scratch, sides=sides)
    assert settings.items() <= captured.record.items()
    report = captured.report
    assert report[0] == "full size differs"
    assert "settings differ" in report
    assert {"block/basic/identity/train", "draws/basic"} <= {
        line.split(":")[0] for line in report
    }
    shared = ("schedule/lr", "optimizer/settings")
    assert not any(line.startswith(shared) for line in report)
    for name in ("pre_activation", "gated_residual", "stochastic_depth"):
        assert any(line.startswith(f"full/{name}: state: ") for line in report)
        for mode in ("train", "eval"):
            assert any(
                line.startswith(f"full/{name}: forward/{mode}: ") for line in report
            )
        assert any(line.startswith(f"lockstep/{name}/1: state: ") for line in report)
    assert not any(line.startswith("full/basic: ") for line in report)
    assert "loader/train/0: 0/media: 6/6 differ" in report
    assert "block/stochastic_depth: the draws reach only one branch" not in report


def keyed_lockstep(
    script: object,
    name: str,
    trace: object,
    *,
    classes: int,
    key: str,
) -> vision_upstream.Lockstep:
    """Stand in for the script's lockstep at a setting: a loss under ``key``, one update."""
    del script, name, trace, classes
    return {f"{key}/loss": torch.ones(2)}, [{"w": torch.zeros(2)}]


def setting_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
    setting: str = "",
) -> dict[str, Tensor]:
    """Stand in for the port's lockstep: the script's one update, at a setting only."""
    del name
    if setting:
        states.append({"w": torch.zeros(2)})
    return {}


def test_capture_settings_joins_every_settings_comparison(tmp_path: Path) -> None:
    """The runs are tested elsewhere; here they are stubbed, to test the glue."""
    trace = vision_upstream.MainTrace(
        rates=[0.25],
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.5),
    )
    positions = torch.arange(3)
    sides = ScriptedSides(
        {
            vision_capture_reference.compare_task_settings: Returning(
                ({"shared": positions}, ["shared"]),
            ),
            upstream.block_positions: Returning(positions),
            vision_upstream.trace_main: Returning(trace),
            vision_reference.schedule_record: Returning(
                {"schedule/lr": torch.tensor([0.25], dtype=torch.float64)},
            ),
            vision_reference.optimizer_record: Returning(
                {
                    "optimizer/settings": torch.zeros(
                        len(vision_reference.HYPERPARAMETERS),
                        dtype=torch.float64,
                    ),
                },
            ),
            upstream.upstream_lockstep: keyed_lockstep,
            reference.lockstep_record: setting_lockstep,
        },
    )
    scripts = {
        name: cast("vision_upstream.Upstream", object()) for name in reference.VARIANTS
    }
    record, report = capture_reference.capture_settings(scripts, tmp_path, sides=sides)
    settings = reference.SETTINGS
    expected = {"shared": positions} | {
        f"settings/{s}/stochastic_depth/positions": positions for s in settings
    }
    expected |= {
        f"{reference.lockstep_key(n, setting=s)}/loss": torch.ones(2)
        for s in settings
        for n in reference.VARIANTS
    }
    assert mismatches(expected, record) == []
    hyperparameters = len(vision_reference.HYPERPARAMETERS)
    assert report == [
        "shared",
        *(
            f"settings/{s}/optimizer/settings: "
            f"{hyperparameters}/{hyperparameters} differ"
            for s in settings
        ),
    ]


def test_branches_are_reported_unless_the_draws_together_fall_on_both_sides() -> None:
    keep = torch.tensor([0.25, 0.375])
    drop = torch.tensor([0.75])
    assert (
        capture_reference.check_branches(
            {
                "block/stochastic_depth/identity/draws": keep,
                "block/stochastic_depth/projected/draws": drop,
            },
        )
        == []
    )
    assert capture_reference.check_branches(
        {
            "block/stochastic_depth/identity/draws": keep,
            "block/basic/identity/draws": drop,
        },
    ) == ["block/stochastic_depth: the draws reach only one branch"]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2), "settings/a": torch.ones(2)}
    stand_in = Returning(vision_reference.Captured(record=record, sites={}, report=[]))
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/a"}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
