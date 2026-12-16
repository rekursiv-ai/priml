"""Tests for the ``optimization-gradient-compression`` capture, against a stand-in clone.

The stand-in's network, loaders and baseline compressors differ from the real
ones, so a capture of it must name those and nothing it shares with the port's
recipe: the pristine compressor, the schedule and the evaluation cadence.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch

from priml.baselines.mlsbench.dl.vision import reference as vision_reference
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.opt.gradient_compression import reference, upstream
from priml.baselines.mlsbench.opt.gradient_compression.scripts import capture_reference
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(2)]
    return {f"lockstep/{name}/loss": torch.ones(2)}


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    zero = {"w": torch.zeros(2)}
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    sides = ScriptedSides(
        {
            upstream.variants: Returning(
                dict.fromkeys(reference.COMPRESSORS, object()),
            ),
            upstream.upstream_compressor: Returning({"compressor/x": torch.zeros(2)}),
            upstream.upstream_network: Returning(({"draws/x": torch.zeros(2)}, zero)),
            upstream.upstream_lockstep: Returning(
                ({"lockstep/x/loss": torch.zeros(2)}, [zero] * 2),
            ),
            upstream.upstream_trace: Returning({"schedule/x": torch.zeros(2)}),
            upstream.upstream_metrics: Returning({"metric/x": torch.zeros(2)}),
            upstream.upstream_transforms: Returning({"transform/x": torch.zeros(2)}),
            upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            upstream.upstream_sites: Returning({"rand_like@x": 1}),
            vision_reference.decode_batches: Returning({"loader/x": torch.zeros(2)}),
            capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning({"compressor/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            reference.loader_batches: Returning(([[moved]], [[batch]])),
            reference.draw_sites: Returning({"rand_like@y": 1}),
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert set(captured.record) == {
        "compressor/x",
        "draws/x",
        "lockstep/x/loss",
        "schedule/x",
        "metric/x",
        "transform/x",
        "loader/x",
    }
    assert captured.sites == {
        "reference": {"rand_like@x": 1},
        "port": {"rand_like@y": 1},
    }
    unreached = [
        f"reference: random call site {site} was never reached"
        for site in capture_reference.REQUIRED_UPSTREAM
        if site != "rand_like@"
    ] + [
        f"port: random call site {site} was never reached"
        for site in capture_reference.REQUIRED_PORT
    ]
    assert captured.report == [
        *(["state: 1 tensors against 2"] * len(reference.SETTINGS)),
        "missing draws/x",
        "missing loader/x",
        "missing lockstep/x/loss",
        "missing metric/x",
        "missing schedule/x",
        "missing transform/x",
        "compressor/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.COMPRESSORS
            for step in (1, 2)
        ),
        *(
            f"{name}/loader/train/0: 0/media: 2/2 differ"
            for name in ("exp000", "exp004")
        ),
        *unreached,
    ]


def test_compare_full_size_names_the_setting_of_each_differing_tensor() -> None:
    model = torch.nn.Linear(2, 3)
    sides = ScriptedSides(
        {reference.full_step: Returning(SimpleNamespace(model=model))},
    )
    theirs = {k: v.clone() for k, v in model.state_dict().items()}
    assert capture_reference.compare_full_size("exp004", theirs, sides=sides) == []
    theirs["bias"] = theirs["bias"] + 1
    assert capture_reference.compare_full_size("exp004", theirs, sides=sides) == [
        "exp004/bias: 3/3 differ",
    ]


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2)}
    sites = {"port": {"a@b.py:c": 2}}
    captured = vision_reference.Captured(record=record, sites=sites, report=[])
    stand_in = Returning(captured)
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
