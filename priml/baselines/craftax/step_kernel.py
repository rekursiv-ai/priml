"""The rollout step's uploads and stores as two Triton launches.

Each does what its torch op in :mod:`priml.baselines.craftax.rollout` does, which
registers the pair as one custom op: :func:`launch_ingest` rounds the uploads, stores
them, resets the carry and snapshots it; :func:`launch_emit` stores the sampler's rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from torch import Tensor
    from triton import language

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")


@dataclass(frozen=True, slots=True, kw_only=True)
class _StepKernels:
    ingest: triton.JITFunction[..., object]
    emit: triton.JITFunction[..., object]


def launch_ingest(
    inputs: list[Tensor],
    outputs: list[Tensor],
    *,
    agents_total: int,
) -> None:
    """Do what ``rollout._ingest_torch`` does, in one launch.

    Args:
      inputs: The four uploads, the step counter and the carry's zero.
      outputs: The carry, the rounded observations and mask, then the slot's five
        rows at the step.
      agents_total: Agents in the slot: the stride of its rows.

    """
    observations_in, mask_in, rewards_in, terminals_in, step, _ = inputs
    state = outputs[0]
    agents, obs_size = observations_in.shape
    num_actions = mask_in.shape[1]
    layers, _, width = state.shape
    block = 1024
    counts = [
        -(-agents * obs_size // block),
        -(-agents * num_actions // block),
        -(-agents // block),
        -(-layers * agents * width // block),
    ]
    _kernels().ingest[(sum(counts),)](
        observations_in,
        mask_in,
        rewards_in,
        terminals_in,
        state,
        step,
        *outputs[1:],
        agents,
        obs_size,
        num_actions,
        width,
        layers,
        counts[0],
        counts[1],
        counts[2],
        agents_total,
        outputs[3].shape[0],
        block=block,
        num_warps=4,
    )


def launch_emit(
    inputs: list[Tensor],
    outputs: list[Tensor],
    *,
    agents_total: int,
) -> None:
    """Store the sampler's three rows at ``step`` in one launch.

    Args:
      inputs: The sampler's actions, log-probabilities and values, then the step
        counter.
      outputs: The slot's three rows they are stored at.
      agents_total: Agents in the slot: the stride of its rows.

    """
    agents = inputs[0].shape[0]
    block = 1024
    _kernels().emit[(-(-agents // block),)](
        *inputs,
        *outputs,
        agents,
        agents_total,
        outputs[0].shape[0],
        block=block,
        num_warps=4,
    )


@lru_cache(maxsize=1)
def _kernels() -> _StepKernels:
    """Jit the step's kernels once, on first use, so importing needs no Triton."""
    return _StepKernels(
        ingest=jit_kernel(_ingest_triton),
        emit=jit_kernel(_emit_triton),
    )


# Programs are sectioned: the observations, the mask, the two scalar rows, then the
# carry. No value is cast before its stores: a store rounds to its tensor's dtype, so the
# storage decides, bf16 for exp000 and fp32 for experiments.exp010, as the torch path
# rounds them.
# The carry rows of ended episodes are zeroed in place, and at ``step == 0`` the
# (zeroed) carry is also written to the initial states.
def _ingest_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    obs_ptr: language.tensor,
    mask_ptr: language.tensor,
    rewards_ptr: language.tensor,
    terminals_ptr: language.tensor,
    state_ptr: language.tensor,
    step_ptr: language.tensor,
    obs_out_ptr: language.tensor,
    mask_out_ptr: language.tensor,
    row_obs_ptr: language.tensor,
    row_mask_ptr: language.tensor,
    row_rewards_ptr: language.tensor,
    row_terminals_ptr: language.tensor,
    initial_ptr: language.tensor,
    agents: int,
    obs_size: int,
    num_actions: int,
    width: int,
    layers: int,
    obs_programs: int,
    mask_programs: int,
    scalar_programs: int,
    row_stride: int,
    horizon: int,
    block: language.constexpr,
) -> None:
    """One launch for the step's uploads: rounds, stores, resets, snapshots."""
    pid = language.program_id(0)
    step = language.load(step_ptr)
    # The storage has ``horizon`` rows; a store is bounded by them whatever the
    # counter holds.
    in_rows = step < horizon
    lane = language.arange(0, block)
    if pid < obs_programs:
        idx = pid * block + lane
        live = idx < agents * obs_size
        value = language.load(obs_ptr + idx, mask=live, other=0.0)
        language.store(obs_out_ptr + idx, value, mask=live)
        language.store(
            row_obs_ptr + step * (row_stride * obs_size) + idx,
            value,
            mask=live & in_rows,
        )
    elif pid < obs_programs + mask_programs:
        idx = (pid - obs_programs) * block + lane
        live = idx < agents * num_actions
        value = language.load(mask_ptr + idx, mask=live, other=0)
        language.store(mask_out_ptr + idx, value, mask=live)
        language.store(
            row_mask_ptr + step * (row_stride * num_actions) + idx,
            value,
            mask=live & in_rows,
        )
    elif pid < obs_programs + mask_programs + scalar_programs:
        idx = (pid - obs_programs - mask_programs) * block + lane
        live = idx < agents
        rewards = language.load(rewards_ptr + idx, mask=live, other=0.0)
        terminals = language.load(terminals_ptr + idx, mask=live, other=0.0)
        language.store(
            row_rewards_ptr + step * row_stride + idx,
            rewards,
            mask=live & in_rows,
        )
        language.store(
            row_terminals_ptr + step * row_stride + idx,
            terminals,
            mask=live & in_rows,
        )
    else:
        idx = (pid - obs_programs - mask_programs - scalar_programs) * block + lane
        per_layer = agents * width
        live = idx < layers * per_layer
        layer = idx // per_layer
        within = idx % per_layer
        agent = within // width
        terminal = language.load(terminals_ptr + agent, mask=live, other=0.0)
        carry = language.load(state_ptr + idx, mask=live, other=0.0)
        carry = language.where(terminal != 0.0, 0.0, carry)
        language.store(state_ptr + idx, carry, mask=live)
        language.store(
            initial_ptr + layer * (row_stride * width) + within,
            carry,
            mask=live & (step == 0),
        )


def _emit_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    actions_ptr: language.tensor,
    logprobs_ptr: language.tensor,
    values_ptr: language.tensor,
    step_ptr: language.tensor,
    row_actions_ptr: language.tensor,
    row_logprobs_ptr: language.tensor,
    row_values_ptr: language.tensor,
    agents: int,
    row_stride: int,
    horizon: int,
    block: language.constexpr,
) -> None:
    """Store the sampler's actions, log-probabilities and values at row ``step``."""
    idx = language.program_id(0) * block + language.arange(0, block)
    step = language.load(step_ptr)
    live = (idx < agents) & (step < horizon)
    at = step * row_stride + idx
    language.store(
        row_actions_ptr + at,
        language.load(actions_ptr + idx, mask=live),
        mask=live,
    )
    language.store(
        row_logprobs_ptr + at,
        language.load(logprobs_ptr + idx, mask=live),
        mask=live,
    )
    language.store(
        row_values_ptr + at,
        language.load(values_ptr + idx, mask=live),
        mask=live,
    )
