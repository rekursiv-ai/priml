"""Tests for the launch recorder and the dispatch log."""

from __future__ import annotations

import torch

from priml.testing.launches import DispatchLog, RecordingKernel


def test_a_recording_kernel_keeps_each_grid_and_call_in_order() -> None:
    kernel = RecordingKernel()
    first = torch.zeros(2)
    kernel[(2,)](first, 3, block=4)
    kernel[(5, 6)]()
    assert kernel.grids == [(2,), (5, 6)]
    assert kernel.calls[0][0][0] is first
    assert kernel.calls == [((first, 3), {"block": 4}), ((), {})]


def test_the_dispatch_log_names_each_op_and_returns_its_result() -> None:
    log = DispatchLog()
    with log:
        total = torch.ones(2, 3, dtype=torch.float64).sum(dim=0)
    assert torch.equal(total, torch.full((3,), 2.0, dtype=torch.float64))
    assert log.names == ["aten::ones", "aten::sum.dim_IntList"]
    assert log.calls[0][1]["dtype"] == torch.float64


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
