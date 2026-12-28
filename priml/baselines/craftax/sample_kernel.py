"""The masked inverse-CDF sampler on Philox streams, as one Triton kernel.

:class:`PhiloxSampler` implements :class:`~priml.baselines.craftax.rollout.Sampler`
on a CUDA device only, with Triton's ``exp`` and ``log``; a subclass replaces the
logsumexp's last step and the CDF's accumulation by name
(:attr:`PhiloxSampler.helpers`), with its launch options, for another implementation's
rounding. The kernel refuses a CPU tensor rather than falling back to
:class:`~priml.baselines.craftax.rollout.TorchPhiloxSampler`, so one config gives
one set of bits on every host.

References:
    https://github.com/PufferAI/PufferLib
        Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``sample_logits`` in
        ``src/pufferl.cu``, pin ``6ffa5b10``.

"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import TYPE_CHECKING, ClassVar, NoReturn, override

import re

from configgle import Makes
from torch import Tensor

import torch

from priml.baselines.craftax.rollout import Sampled, TorchPhiloxSampler
from priml.loss.policy_gradient_kernel import add_log_triton, masked_logsumexp_triton
from priml.triton_jit import Kernel, jit_kernel, registered_once, require_power_of_two


if TYPE_CHECKING:
    from collections.abc import Callable

    from triton import language

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")


class PhiloxSampler(TorchPhiloxSampler):
    """Sample by masked inverse CDF from one Philox stream per agent, as one kernel.

    CUDA only. It takes :class:`TorchPhiloxSampler`'s seed, counts and keys,
    but not its sampling: that is the algorithm on other devices, with other
    bits.
    """

    class Config(Makes["PhiloxSampler"], TorchPhiloxSampler.Config):
        """The stream seed and the kernel's launch geometry."""

        block: int = 256
        """Agents per program."""

        num_warps: int = 8
        """Warps per program: one agent per thread at the default block."""

    helpers: ClassVar[dict[str, Callable[..., object]]] = {}
    """Device functions the kernel calls, by name, in place of its own
    (``add_log_triton``, ``_accumulate_exp_triton``); empty for Triton's
    standard arithmetic."""

    launch_options: ClassVar[dict[str, bool]] = {}
    """Keywords the launch adds to Triton's defaults."""

    def __init__(self, config: Config) -> None:
        """Keep the seed and the launch geometry.

        Args:
          config: The seed and the geometry.

        Raises:
          ValueError: The seed is not a 64-bit unsigned value, or the geometry
            is not a power of two.

        """
        super().__init__(config)
        require_power_of_two(block=config.block, num_warps=config.num_warps)
        self.block = config.block
        self.num_warps = config.num_warps

    @override
    def __call__(
        self,
        decoded: Tensor,
        action_mask: Tensor,
        draws: Tensor,
        *,
        buffer: int,
        dtype: torch.dtype | None = None,
    ) -> Sampled:
        """Draw one action per agent and advance every agent's stream, in one launch.

        Args:
          decoded: ``[agents, num_actions + 1]``, logits then value, on a
            CUDA device.
          action_mask: ``[agents, num_actions]``, nonzero where legal.
          draws: The buffer's draw counts from :meth:`draws`; incremented.
          buffer: Which buffer these agents are, for the stream seed.
          dtype: The log-probabilities' and values' dtype; ``decoded``'s if
            None.

        Returns:
          sampled: Actions, log-probabilities and values.

        Raises:
          ValueError: ``decoded`` is not on a CUDA device.

        """
        agents = decoded.shape[0]
        actions = torch.empty(agents, dtype=torch.float32, device=decoded.device)
        logprobs = torch.empty(
            agents,
            dtype=dtype or decoded.dtype,
            device=decoded.device,
        )
        values = torch.empty_like(logprobs)
        key = self.key(buffer)
        _sample_op(type(self))(
            [decoded.contiguous(), action_mask.contiguous()],
            draws,
            [actions, logprobs, values],
            key_low=key & 0xFFFFFFFF,
            key_high=key >> 32,
            block=self.block,
            num_warps=self.num_warps,
        )
        return Sampled(actions=actions, logprobs=logprobs, values=values)

    @classmethod
    def kernel(cls) -> Kernel:
        """Return the kernel every launch runs: this module's, jitted with :attr:`helpers`."""
        return _sample_kernel(**cls.helpers)


# Torch's dispatcher, not the sampler, tells the rows apart: CUDA rows run the launch,
# host rows the refusal. One op per sampler class, since a subclass's helpers and
# launch options are part of its arithmetic.
@registered_once
def _sample_op(sampler: type[PhiloxSampler]) -> Callable[..., None]:
    """Register ``sampler``'s launch as a torch custom op."""
    module = re.sub(r"\W", "_", f"{sampler.__module__}.{sampler.__qualname__}")
    op = torch.library.custom_op(
        f"priml_craftax::{module}_sample",
        partial(_launch_sample, sampler=sampler),
        mutates_args=("draws", "outputs"),
        schema=(
            "(Tensor[] inputs, Tensor(a!) draws, Tensor(b!)[] outputs, *, "
            "int key_low, int key_high, int block, int num_warps) -> ()"
        ),
    )
    op.register_kernel("cpu", _refuse_host)
    return op


@lru_cache(maxsize=2)
def _sample_kernel(**helpers: Callable[..., object]) -> triton.JITFunction[..., object]:
    """Jit the sampler once per helper set, on first use; importing needs no Triton."""
    device = {
        "add_log_triton": add_log_triton,
        "_accumulate_exp_triton": _accumulate_exp_triton,
    } | helpers
    return jit_kernel(
        _sample_triton,
        _uniform_triton=jit_kernel(
            _uniform_triton,
            _philox_triton=jit_kernel(_philox_triton),
        ),
        masked_logsumexp_triton=jit_kernel(
            masked_logsumexp_triton,
            add_log_triton=jit_kernel(device["add_log_triton"]),
        ),
        _accumulate_exp_triton=jit_kernel(device["_accumulate_exp_triton"]),
    )


def _sample_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    inputs: language.tuple,
    outputs: language.tuple,
    count: int,
    key0: int,
    key1: int,
    num_actions: language.constexpr,
    block: language.constexpr,
) -> None:
    """Sample one agent per lane: the masked inverse CDF at its next draw."""
    decoded_ptr, mask_ptr, draws_ptr = inputs
    actions_ptr, logprobs_ptr, values_ptr = outputs
    idx = language.program_id(0) * block + language.arange(0, block)
    lanes = idx < count
    fused = idx * (num_actions + 1)
    flat = idx * num_actions
    language.store(
        values_ptr + idx,
        language.load(decoded_ptr + fused + num_actions, mask=lanes),
        mask=lanes,
    )
    lse = masked_logsumexp_triton(
        decoded_ptr + fused,
        mask_ptr + flat,
        lanes,
        num_actions,
    )
    draw = language.load(draws_ptr + idx, mask=lanes, other=0)
    uniform = _uniform_triton(key0, key1, idx, draw)
    cumsum = language.zeros([block], dtype=language.float32)
    sampled = language.full([block], num_actions - 1, dtype=language.int32)
    chosen = language.zeros([block], dtype=language.float32)
    found = language.zeros([block], dtype=language.int32)
    last_legal = language.zeros([block], dtype=language.int32)
    last_logit = language.zeros([block], dtype=language.float32)
    for action in language.static_range(num_actions):
        logit = language.load(decoded_ptr + fused + action, mask=lanes, other=0.0)
        legal = language.load(mask_ptr + flat + action, mask=lanes, other=0.0)
        logit = language.where(
            legal.to(language.float32) == 0.0,
            -1e4,
            logit.to(language.float32),
        )
        cumsum = _accumulate_exp_triton(cumsum, logit - lse)
        hit = (uniform < cumsum) & (found == 0)
        sampled = language.where(hit, action, sampled)
        chosen = language.where(hit, logit, chosen)
        found = language.where(hit, 1, found)
        is_legal = legal.to(language.float32) != 0.0
        last_legal = language.where(is_legal, action, last_legal)
        last_logit = language.where(is_legal, logit, last_logit)
    # A fall-through lands on the last action, which may be masked; snap to
    # the last legal one. A legitimate last pick is legal, so this is exact.
    snap = sampled == num_actions - 1
    sampled = language.where(snap, last_legal, sampled)
    chosen = language.where(snap, last_logit, chosen)
    language.store(actions_ptr + idx, sampled.to(language.float32), mask=lanes)
    # The store rounds the log-probability to the decoder's dtype, as the value's is.
    language.store(logprobs_ptr + idx, chosen - lse, mask=lanes)
    language.store(draws_ptr + idx, draw + 1, mask=lanes)


def _uniform_triton(
    key0: int,
    key1: int,
    agent: language.tensor,
    draw: language.tensor,
) -> language.tensor:
    """Draw ``draw`` of agent ``agent``'s stream as ``curand_uniform`` maps it."""
    words = _philox_triton(
        (draw // 4).to(language.uint32),
        agent.to(language.uint32),
        (language.zeros(agent.shape, dtype=language.int64) + key0).to(language.uint32),
        (language.zeros(agent.shape, dtype=language.int64) + key1).to(language.uint32),
    )
    index = draw % 4
    word = language.where(index == 0, words[0], words[1])
    word = language.where(index == 2, words[2], word)
    word = language.where(index == 3, words[3], word)
    return language.fma(
        word.to(language.float32),
        2.3283064365386963e-10,
        1.1641532182693481e-10,
    )


def _philox_triton(
    counter0: language.tensor,
    counter2: language.tensor,
    key0: language.tensor,
    key1: language.tensor,
) -> tuple[language.tensor, language.tensor, language.tensor, language.tensor]:
    """Philox4x32-10 with counter ``(counter0, 0, counter2, 0)`` and key ``(key0, key1)``."""
    c0 = counter0
    c1 = language.zeros(counter0.shape, dtype=language.uint32)
    c2 = counter2
    c3 = language.zeros(counter0.shape, dtype=language.uint32)
    k0 = key0
    k1 = key1
    m0 = language.full(counter0.shape, 0xD2511F53, dtype=language.uint32)
    m1 = language.full(counter0.shape, 0xCD9E8D57, dtype=language.uint32)
    for round_index in language.static_range(10):
        hi0 = language.umulhi(m0, c0)
        lo0 = m0 * c0
        hi1 = language.umulhi(m1, c2)
        lo1 = m1 * c2
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        if round_index < 9:
            k0 = k0 + 0x9E3779B9
            k1 = k1 + 0xBB67AE85
    return c0, c1, c2, c3


# ``PhiloxSampler.helpers`` replaces this by name to round the CDF's terms and their
# sum as another implementation does.
def _accumulate_exp_triton(
    total: language.tensor,
    a: language.tensor,
) -> language.tensor:
    """Return ``total + exp(a)``, the inverse CDF's next partial sum."""
    return total + language.exp(a)


def _launch_sample(
    inputs: list[Tensor],
    draws: Tensor,
    outputs: list[Tensor],
    *,
    sampler: type[PhiloxSampler],
    key_low: int,
    key_high: int,
    block: int,
    num_warps: int,
) -> None:
    """Launch the sampler into the actions, log-probabilities and values; advance ``draws``."""
    decoded, action_mask = inputs
    agents, fused = decoded.shape
    sampler.kernel()[(triton.cdiv(agents, block),)](
        (decoded, action_mask, draws),
        tuple(outputs),
        agents,
        key_low,
        key_high,
        num_actions=fused - 1,
        block=block,
        num_warps=num_warps,
        **sampler.launch_options,
    )


def _refuse_host(inputs: list[Tensor], *operands: object, **launch: object) -> NoReturn:
    """Refuse host rows, the sampler op's kernel on the CPU: no bit-equal fallback."""
    del operands, launch
    msg = (
        f"PhiloxSampler runs on a CUDA device, not {inputs[0].device}; "
        "select TorchPhiloxSampler to sample elsewhere"
    )
    raise ValueError(msg)
