"""Tests of the sampler's kernel against the torch sampler on the same streams.

On the CPU Triton's interpreter runs it; ``rollout_test`` holds the torch sampler to
Random123's known answers, and both samplers to one golden.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast, override

import functools

from torch import Tensor

import numpy as np
import pytest
import torch

from priml.baselines.craftax import sample_kernel
from priml.baselines.craftax.lib import exact_kernel
from priml.baselines.craftax.lib.compat import ExactPhiloxSampler
from priml.baselines.craftax.rollout import Sampled, TorchPhiloxSampler, philox_uniforms
from priml.baselines.craftax.rollout_test import (
    _assert_rounded_once,
    _portable_draw_inputs,
)
from priml.baselines.craftax.sample_kernel import (
    PhiloxSampler,
    _accumulate_exp_triton,
    _philox_triton,
    _sample_kernel,
    _sample_triton,
)
from priml.loss import policy_gradient_kernel
from priml.loss.policy_gradient import TorchPPO
from priml.testing.devices import fake_accelerator
from priml.testing.launches import DispatchLog, RecordingKernel
from priml.testing.triton_interpreter import is_jit, triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import FunctionType

    from triton.runtime import jit

    from priml.triton_jit import Kernel


@pytest.mark.parametrize(
    ("sampler", "add_log", "accumulate"),
    [
        (PhiloxSampler, policy_gradient_kernel.add_log_triton, _accumulate_exp_triton),
        (
            ExactPhiloxSampler,
            exact_kernel.add_log_fma_triton,
            exact_kernel.accumulate_expf_triton,
        ),
    ],
)
def test_the_sampler_kernel_binds_its_classs_helpers_by_name(
    sampler: type[PhiloxSampler],
    add_log: FunctionType,
    accumulate: FunctionType,
) -> None:
    kernel = _sample_kernel(**sampler.helpers)
    assert kernel.fn.__code__ is _sample_triton.__code__
    logsumexp = _bound(kernel, "masked_logsumexp_triton")
    assert _bound(logsumexp, "add_log_triton").fn.__code__ is add_log.__code__
    assert _bound(kernel, "_accumulate_exp_triton").fn.__code__ is accumulate.__code__
    uniform = _bound(kernel, "_uniform_triton")
    assert _bound(uniform, "_philox_triton").fn.__code__ is _philox_triton.__code__


def _bound(
    kernel: jit.JITFunction[..., object],
    name: str,
) -> jit.JITFunction[..., object]:
    """Return the jitted helper ``kernel`` binds under ``name``."""
    helper = cast(object, kernel.fn.__globals__[name])
    assert is_jit(helper)
    return helper


@pytest.mark.usefixtures("interpreted_kernels")
def test_the_interpreted_sampler_draws_as_the_torch_sampler() -> None:
    """The kernel's streams, masked CDF and snap to the last legal action.

    Agent 0's last action is masked, so a fall-through snaps; 5 agents leave
    a block of 8 three dead lanes. The agents start at draws 0 through 4, so
    one launch reads each stream at a different offset and advances it. The
    interpreter unrolls one step per action, so 7 actions keep it fast.
    """
    decoded, mask, draws = _portable_draw_inputs(5, actions=7)
    assert draws.unique().numel() == 5
    assert decoded.is_contiguous()
    assert mask.is_contiguous()
    key = PhiloxSampler.Config().make().key(3)
    kernel_draws, torch_draws = draws.clone(), draws.clone()
    kernel = Sampled(
        actions=torch.empty(5),
        logprobs=torch.empty(5),
        values=torch.empty(5),
    )
    # The logsumexp's ``where`` evaluates the rescale it discards, whose
    # ``exp`` overflows to inf on a GPU too; numpy would otherwise raise.
    with np.errstate(over="ignore"):
        sample_kernel._launch_sample(
            [decoded, mask],
            kernel_draws,
            [kernel.actions, kernel.logprobs, kernel.values],
            sampler=PhiloxSampler,
            key_low=key & 0xFFFFFFFF,
            key_high=key >> 32,
            block=8,
            num_warps=1,
        )
    reference = TorchPhiloxSampler.Config().make()(
        decoded,
        mask,
        torch_draws,
        buffer=3,
        dtype=torch.float32,
    )
    assert torch.equal(kernel.actions, reference.actions)
    assert torch.equal(kernel.values, reference.values)
    assert torch.equal(kernel_draws, draws + 1)
    assert torch.equal(kernel_draws, torch_draws)
    # The one-pass logsumexp and torch's differ in their last bits, as the
    # class docstrings say; fp32's default tolerance is a few ulp.
    torch.testing.assert_close(kernel.logprobs, reference.logprobs)


def test_the_sampler_runs_its_own_op_with_its_key_on_cuda_rows() -> None:
    """On a fake accelerator the sampler reaches its op, which writes what it allocated."""
    config = PhiloxSampler.Config()
    config.seed = (5 << 32) + 7
    config.block = 8
    config.num_warps = 1
    decoded, mask, draws = _portable_draw_inputs(10, actions=7)
    log = DispatchLog()
    with fake_accelerator("PhiloxSampler") as cuda:
        sampler = config.make()
        with log:
            sampled = sampler(
                decoded.to(cuda),
                mask.to(cuda),
                draws.to(cuda),
                buffer=3,
                dtype=torch.float32,
            )
    module = PhiloxSampler.__module__.replace(".", "_")
    prefix = f"priml_craftax::{module}_PhiloxSampler_"
    assert [
        (name.removeprefix(prefix), keywords)
        for name, keywords in log.calls
        if name.startswith("priml_craftax::")
    ] == [("sample", {"key_low": 10, "key_high": 5, "block": 8, "num_warps": 1})]
    for value, dtype in (
        (sampled.actions, torch.float32),
        (sampled.logprobs, torch.float32),
        (sampled.values, torch.float32),
    ):
        assert (value.shape, value.dtype, value.device.type) == ((10,), dtype, "cuda")


def test_the_sample_launch_hands_the_kernel_its_buffers_key_and_options() -> None:
    """Ten agents at a block of eight make two programs."""
    decoded, mask, draws = _portable_draw_inputs(10, actions=7)
    outputs = [torch.empty(10), torch.empty(10), torch.empty(10)]
    sample_kernel._launch_sample(
        [decoded, mask],
        draws,
        outputs,
        sampler=_RecordedSampler,
        key_low=10,
        key_high=5,
        block=8,
        num_warps=1,
    )
    kernel = _recorded_sampler_kernel()
    args, kwargs = kernel.calls[-1]
    assert kernel.grids[-1] == (2,)
    buffers, written = cast("tuple[tuple[Tensor, ...], tuple[Tensor, ...]]", args[:2])
    assert [*map(id, buffers)] == [id(decoded), id(mask), id(draws)]
    assert [*map(id, written)] == [*map(id, outputs)]
    assert args[2:] == (10, 10, 5)
    assert kwargs == {
        "num_actions": 7,
        "block": 8,
        "num_warps": 1,
        "enable_fp_fusion": False,
    }


class _RecordedSampler(PhiloxSampler):
    """A sampler whose launch reaches a recording kernel, with a launch option of its own."""

    launch_options: ClassVar[dict[str, bool]] = {"enable_fp_fusion": False}

    @classmethod
    @override
    def kernel(cls) -> Kernel:
        return _recorded_sampler_kernel()


@functools.cache
def _recorded_sampler_kernel() -> RecordingKernel:
    """Return :class:`_RecordedSampler`'s kernel, one for the process."""
    return RecordingKernel()


@pytest.fixture
def interpreted_kernels() -> Iterator[None]:
    """Run the module's Triton kernels through Triton's CPU interpreter, uncached."""
    with triton_interpreter(_sample_kernel):
        yield


@pytest.mark.parametrize("size", ["block", "num_warps"])
def test_the_kernel_sampler_refuses_a_size_triton_cannot_tile(size: str) -> None:
    config = PhiloxSampler.Config()
    setattr(config, size, 3)
    with pytest.raises(ValueError, match=f"{size} must be a positive power of two"):
        config.make()


def test_the_kernel_refuses_a_cpu_batch_rather_than_changing_its_bits() -> None:
    philox = PhiloxSampler.Config().make()
    draws = philox.draws(2, device="cpu")
    with pytest.raises(
        ValueError,
        match=(
            r"^PhiloxSampler runs on a CUDA device, not cpu; "
            r"select TorchPhiloxSampler to sample elsewhere$"
        ),
    ):
        philox(torch.zeros(2, 44).bfloat16(), torch.ones(2, 43), draws, buffer=0)
    assert not draws.any()


def _cuda_batch(agents: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    generator = torch.Generator(device="cuda").manual_seed(0)
    decoded = (
        torch.randn(agents, 44, device="cuda", generator=generator) * 2
    ).bfloat16()
    mask = (torch.rand(agents, 43, device="cuda", generator=generator) > 0.3).bfloat16()
    mask[:, 5] = 1
    mask[::7, 42] = 0
    return decoded, mask


@pytest.mark.gpu_triton
def test_the_kernel_draws_the_reference_streams_and_a_legal_action() -> None:
    decoded, mask = _cuda_batch(512)
    philox = PhiloxSampler.Config().make()
    draws = philox.draws(512, device="cuda")
    reference = TorchPPO.Config().make()
    for step in range(3):
        sampled = philox(decoded, mask, draws, buffer=1)
        assert torch.equal(draws, torch.full_like(draws, step + 1))
        assert torch.equal(sampled.values, decoded[:, 43])
        actions = sampled.actions.long().cpu()
        assert (mask.cpu()[torch.arange(512), actions] != 0).all()
        # The draw decides the action through the masked CDF: replay it on
        # the CPU with the reference stream and the reference probabilities.
        logps = reference.log_probs(decoded[None], sampled.actions[None], mask[None])
        cdf = logps.logps[0].float().exp().cumsum(-1).cpu()
        uniform = torch.tensor(
            [philox_uniforms(74, agent, step + 1)[step] for agent in range(512)],
        )
        expected = (uniform[:, None] < cdf).int().argmax(-1)
        fell_through = (uniform[:, None] >= cdf).all(-1)
        legal = mask.cpu() != 0
        last_legal = 42 - legal.flip(-1).int().argmax(-1)
        expected = torch.where(fell_through, last_legal, expected)
        # The two CDFs agree except within an ulp of the draw; a handful of
        # agents may differ there, never more.
        assert int((expected != actions).sum()) <= 2
        torch.testing.assert_close(
            sampled.logprobs.float().cpu(),
            logps.logps[0].float().cpu()[torch.arange(512), actions],
            rtol=1e-2,
            atol=1e-2,
        )


@pytest.mark.gpu_triton
def test_the_kernel_keys_on_the_seeds_high_word() -> None:
    """A seed past 2^32 draws curand's stream, not its low word's (SAMP-1)."""
    decoded, mask = _cuda_batch(512)
    config = PhiloxSampler.Config()
    config.seed = 2**32 + 73
    philox = config.make()
    torch_config = TorchPhiloxSampler.Config()
    torch_config.seed = config.seed
    torch_philox = torch_config.make()
    kernel_draws = philox.draws(512, device="cuda")
    cpu_draws = torch_philox.draws(512, device="cpu")
    for _ in range(3):
        kernel = philox(decoded, mask, kernel_draws, buffer=1)
        reference = torch_philox(decoded.cpu(), mask.cpu(), cpu_draws, buffer=1)
        # The two paths share the stream and differ only by the exp's ulps.
        assert int((kernel.actions.cpu() != reference.actions).sum()) <= 2


@pytest.mark.gpu_triton
def test_the_kernel_rounds_its_logprobs_and_values_to_the_dtype_asked() -> None:
    """The kernel's fp32 log-probabilities, rounded, are its bf16 ones."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    decoded, mask, draws = (value.cuda() for value in _portable_draw_inputs(512))
    sampler = PhiloxSampler.Config().make()
    exact = sampler(decoded, mask, draws.clone(), buffer=1, dtype=torch.float32)
    rounded = sampler(decoded, mask, draws.clone(), buffer=1)
    _assert_rounded_once(exact, rounded)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
