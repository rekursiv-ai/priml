"""Tests for the ``dl-activation-function`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-20 and one baseline's activation is
not the real one, so a capture of it must name those and nothing it shares
with the port: ReLU, GELU, Mish, the schedule and the optimizer.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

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
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from torch import Tensor, nn

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.baselines.mlsbench.dl.vision.train_step import VisionTrainStep
    from priml.baselines.mlsbench.dl.vision.upstream import Batches


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def script_passes(
    script: object,
    *,
    dataset: str = "cifar100",
) -> tuple[Batches, Batches]:
    """Stand in for the script's loaders: one batch per split, keyed by the dataset."""
    del script
    return [[{dataset: torch.zeros(2)}]], [[{dataset: torch.zeros(2)}]]


def stand_in_settings(
    *args: object,
    pristine: str,
    sides: object,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for the settings' comparison, naming the script it takes as pristine."""
    del args, sides
    key = f"settings/s/{pristine}"
    return {f"{key}/train": torch.zeros(2)}, [f"{key}/state: differs"]


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    scripts = {name: object() for name in reference.ACTIVATIONS}
    zero = {"w": torch.zeros(2)}
    lockstep = ({"lockstep/x/loss": torch.zeros(2)}, [zero] * vision_reference.STEPS)
    batch, moved = {"cifar10": torch.zeros(2)}, {"cifar10": torch.ones(2)}
    sides = ScriptedSides(
        {
            upstream.variants: Returning(scripts),
            upstream.trace_setting: Returning(vision_upstream.MainTrace(best=1.0)),
            vision_upstream.trace_main: Returning(vision_upstream.MainTrace(best=2.0)),
            upstream.upstream_lockstep: Returning(lockstep),
            upstream.upstream_record: Returning({"activation/x": torch.zeros(2)}),
            vision_upstream.upstream_batches: script_passes,
            capture_reference.compare_setting: Returning(["setting/train: differs"]),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning({"activation/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.dataset_batches: Returning(([[moved]], [[batch]])),
            vision_capture_reference.compare_task_settings: stand_in_settings,
            vision_upstream.setting_lockstep: Returning(
                {"s/x": ({"settings/s/lockstep/x/loss": torch.zeros(2)}, [zero] * 2)},
            ),
            reference.settings_record: Returning(
                {"settings/s/lockstep/x/loss": torch.ones(2)},
            ),
            reference.setting_lockstep_record: stand_in_lockstep,
        },
    )
    captured = capture_reference.capture(
        tmp_path / "root",
        tmp_path / "scratch",
        sides=sides,
    )
    assert captured.sites == {}
    assert set(captured.record) == {
        "activation/x",
        "settings/s/relu/train",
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
        "loader/train/0: 0/cifar10: 2/2 differ",
        "settings/s/relu/state: differs",
        "settings/s/lockstep/x/loss: 2/2 differ",
        *(f"lockstep/s/x/{step}: w: 2/2 differ" for step in (1, 2)),
    ]


def shallow(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
    """Build ``factory``'s full step one block per stage."""
    config = factory()
    assert isinstance(config.step.model, ResNet.Config)
    config.step.model.blocks_per_stage = (1, 1, 1)
    return vision_reference.full_step(lambda: config)


def test_the_setting_comparison_names_a_network_that_differs(tmp_path: Path) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    script = upstream.variants(root, scratch)["relu"]
    with vision_upstream.hidden_accelerators():
        trace = upstream.trace_setting(script)
    sides = ScriptedSides({vision_reference.full_step: shallow})
    report = capture_reference.compare_setting(script, trace, sides=sides)
    assert report[0].startswith("state: ")
    assert [line.split(":")[0] for line in report[1:]] == [
        "setting/train",
        "setting/eval",
    ]


def test_the_setting_comparison_runs_resnet20_alike_in_both_modes() -> None:
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        twin = shallow(exp000).model
    state = {k: v.clone() for k, v in twin.state_dict().items()}
    modes: list[bool] = []

    def note(module: nn.Module, args: object) -> None:
        del args
        modes.append(module.training)

    twin.register_forward_pre_hook(note)
    resnet, block = Returning(twin), object()
    script = SimpleNamespace(ResNet=resnet, BasicBlock=block)
    report = capture_reference.compare_setting(
        cast("vision_upstream.Upstream", script),
        vision_upstream.MainTrace(state=state),
        sides=ScriptedSides({vision_reference.full_step: shallow}),
    )
    assert report == []
    assert resnet.calls == [((block, [3, 3, 3], 10), {})]
    assert modes == [True, False]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({capture_reference.capture: captured_root})
    out = tmp_path / "out"
    argv = ["--root", str(tmp_path / "clone"), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    assert read_tensors(out / "reference.pt").keys() == {"clone"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/clone"}


def captured_root(
    root: Path,
    scratch: Path,
    *,
    sides: object,
) -> vision_reference.Captured:
    """Stand in for the capture: a value and a setting's, both keyed by the root."""
    del scratch, sides
    record = {root.name: torch.zeros(2), f"settings/{root.name}": torch.ones(2)}
    return vision_reference.Captured(record=record, sites={}, report=[])


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
