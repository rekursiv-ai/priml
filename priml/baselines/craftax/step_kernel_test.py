"""Tests of the rollout step's two launches against its torch ops."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.craftax import (
    rollout as rollout_module,
    step_kernel,
)
from priml.baselines.craftax.rollout_test import _fp32_rollout, _stored_rows
from priml.baselines.craftax.step_kernel import (
    _emit_triton,
    _ingest_triton,
    _kernels,
    launch_emit,
    launch_ingest,
)
from priml.testing.launches import RecordingKernel
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def interpreted_kernels() -> Iterator[None]:
    """Run the module's Triton kernels through Triton's CPU interpreter, uncached."""
    with triton_interpreter(_kernels):
        yield


def test_the_step_kernels_jit_their_bodies_once() -> None:
    kernels = _kernels()
    assert _kernels() is kernels
    assert kernels.ingest.fn.__code__ is _ingest_triton.__code__
    assert kernels.emit.fn.__code__ is _emit_triton.__code__


@pytest.mark.usefixtures("interpreted_kernels")
@pytest.mark.parametrize("step", [0, 1], ids=("snapshot", "later"))
def test_the_interpreted_ingest_and_emit_store_as_the_torch_ops(step: int) -> None:
    """The step's two launches store, reset and snapshot as its host ops do.

    Each runs on its own copy of a buffer's tensors, the slot's rows as views
    into the whole slot, as the step hands them over. In fp32: the
    interpreter's bf16 store truncates where a GPU's rounds.
    """
    rollout, env = _fp32_rollout()
    try:
        graph = rollout.graphs[0][1]
        env.terminals[graph.rows] = torch.tensor([1.0, 0.0, 0.0, 1.0])
        graph.uploaded_observations.copy_(env.observations[graph.rows])
        graph.uploaded_mask.copy_(env.action_mask[graph.rows])
        graph.uploaded_rewards.copy_(torch.randn_like(graph.uploaded_rewards))
        graph.uploaded_terminals.copy_(env.terminals[graph.rows])
        graph.state.copy_(torch.randn_like(graph.state))
        graph.step.fill_(step)
        sampled = [torch.randn(4), torch.randn(4), torch.randn(4)]
        stored = [
            _stored_rows(graph, ingest=ingest, emit=emit, sampled=sampled)
            for ingest, emit in (
                (rollout_module._ingest_torch, rollout_module._emit_torch),
                (launch_ingest, launch_emit),
            )
        ]
    finally:
        rollout.close()
    torch_rows, kernel_rows = stored
    assert not torch.equal(torch_rows[0], graph.state)
    assert bool(torch_rows[3][step].any())
    for index, (want, got) in enumerate(zip(torch_rows, kernel_rows, strict=True)):
        assert torch.equal(got, want), index


def test_the_launches_section_their_programs_by_the_buffers_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three agents of a slot of six, at a horizon of four, 1,024 values a program."""
    ingest, emit = RecordingKernel(), RecordingKernel()
    kernels = SimpleNamespace(ingest=ingest, emit=emit)
    monkeypatch.setattr(step_kernel, "_kernels", lambda: kernels)
    step, zero = torch.zeros(1, dtype=torch.int64), torch.zeros(())
    launch_ingest(
        [
            torch.empty(3, 700),
            torch.empty(3, 400),
            torch.empty(3),
            torch.empty(3),
            step,
            zero,
        ],
        [
            torch.empty(2, 3, 800),
            torch.empty(3, 700),
            torch.empty(3, 400),
            torch.empty(4, 3, 700),
            torch.empty(4, 3, 400),
            torch.empty(4, 3),
            torch.empty(4, 3),
            torch.empty(2, 3, 800),
        ],
        agents_total=6,
    )
    launch_emit(
        [torch.empty(3), torch.empty(3), torch.empty(3), step],
        [torch.empty(4, 3), torch.empty(4, 3), torch.empty(4, 3)],
        agents_total=6,
    )
    # Programs: 3 for the observations, 2 for the mask, 1 for the scalars, 5 for
    # the carry.
    assert ingest.grids == [(3 + 2 + 1 + 5,)]
    args, options = ingest.calls[0]
    assert args[13:] == (3, 700, 400, 800, 2, 3, 2, 1, 6, 4)
    assert options == {"block": 1024, "num_warps": 4}
    assert emit.grids == [(1,)]
    args, options = emit.calls[0]
    assert args[7:] == (3, 6, 4)
    assert options == {"block": 1024, "num_warps": 4}


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
