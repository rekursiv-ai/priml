"""Tests for the ``dl-weight-initialization`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56 and its initializations are not
the real ones, so a capture of it must name those and nothing it shares with
the port: the learning rates and the optimizer.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import torch

from priml.baselines.mlsbench.dl.initialization import reference, upstream
from priml.baselines.mlsbench.dl.initialization.scripts import capture_reference
from priml.baselines.mlsbench.dl.initialization.upstream_test import write_clone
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


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def stand_in_full_size(
    script: object,
    trace: object,
    name: str,
    *,
    sides: object,
) -> list[str]:
    """Stand in for the full-size comparison: one line naming the variant."""
    del script, trace, sides
    return [f"full/{name}/state: differs"]


def stand_in_settings(
    *args: object,
    pristine: str,
    build: Callable[..., nn.Module] = vision_upstream.initialized_tiny,
    sides: object,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for the settings' comparison, naming its pristine script and its build."""
    del args, sides
    network = "task" if build is upstream.initialized else "shared"
    key = f"settings/s/{pristine}/{network}"
    return {f"{key}/train": torch.zeros(2)}, [f"{key}/state: differs"]


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    scripts = {name: object() for name in reference.INITIALIZATIONS}
    zero = {"w": torch.zeros(2)}
    lockstep = ({"lockstep/x/loss": torch.zeros(2)}, [zero] * vision_reference.STEPS)
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    sides = ScriptedSides(
        {
            upstream.variants: Returning(scripts),
            vision_upstream.trace_main: Returning(vision_upstream.MainTrace()),
            upstream.upstream_network: Returning(
                ({"network/x/train": torch.zeros(2)}, zero),
            ),
            upstream.upstream_lockstep: Returning(lockstep),
            upstream.upstream_record: Returning({"network/x/train": torch.zeros(2)}),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            capture_reference.compare_full_size: stand_in_full_size,
            capture_reference.compare_networks: Returning(["network/x/state: differs"]),
            reference.port_record: Returning({"network/x/train": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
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
        "network/x/train",
        "settings/s/normal/task/train",
        "settings/s/lockstep/x/loss",
    }
    assert captured.report == [
        *(f"full/{name}/state: differs" for name in reference.INITIALIZATIONS),
        "network/x/train: 2/2 differ",
        "network/x/state: differs",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.INITIALIZATIONS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "settings/s/normal/task/state: differs",
        "settings/s/lockstep/x/loss: 2/2 differ",
        *(f"lockstep/s/x/{step}: w: 2/2 differ" for step in (1, 2)),
    ]


def shallow(factory: Callable[[], VisionTrainLoop]) -> VisionTrainStep:
    """Build ``factory``'s full step one block per stage."""
    config = factory()
    assert isinstance(config.step.model, ResNet.Config)
    config.step.model.blocks_per_stage = (1, 1, 1)
    return vision_reference.full_step(lambda: config)


def test_the_full_size_comparison_names_a_network_that_differs(tmp_path: Path) -> None:
    root = tmp_path / "clone"
    write_clone(root)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    script = upstream.variants(root, scratch)["normal"]
    with vision_upstream.hidden_accelerators():
        trace = vision_upstream.trace_main(script)
    report = capture_reference.compare_full_size(
        script,
        trace,
        "normal",
        sides=ScriptedSides({vision_reference.full_step: shallow}),
    )
    assert report[0].startswith("full/normal/state: ")
    assert [line.split(":")[0] for line in report[1:]] == [
        "full/normal/forward",
        "full/normal/forward",
    ]


def test_the_full_size_comparison_runs_resnet56_alike_in_both_modes() -> None:
    with vision_reference.seeded(vision_reference.SEED), host_agnostic_numerics():
        twin = shallow(reference.INITIALIZATIONS["fixup"]).model
    state = {k: v.clone() for k, v in twin.state_dict().items()}
    modes: list[bool] = []

    def note(module: nn.Module, args: object) -> None:
        del args
        modes.append(module.training)

    twin.register_forward_pre_hook(note)
    resnet, block = Returning(twin), object()
    script = SimpleNamespace(ResNet=resnet, BasicBlock=block)
    report = capture_reference.compare_full_size(
        cast("vision_upstream.Upstream", script),
        vision_upstream.MainTrace(state=state),
        "fixup",
        sides=ScriptedSides({vision_reference.full_step: shallow}),
    )
    assert report == []
    assert resnet.calls == [((block, [9, 9, 9], 100), {})]
    assert modes == [True, False]


def test_the_network_comparison_names_each_initialization_that_differs() -> None:
    ours = len(reference.tiny_model("normal").state_dict())
    theirs = {"normal": {"w": torch.zeros(2)}, "fixup": {"w": torch.zeros(2)}}
    assert capture_reference.compare_networks(theirs) == [
        f"network/normal/state: state: {ours} tensors against 1",
        f"network/fixup/state: state: {ours} tensors against 1",
    ]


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
