"""``gumbel_max``'s NVIDIA path: the Gumbel-max trick in one pass, in Triton.

``argmax(x / T - log E)``, with ``E`` exponential, draws from ``softmax(x / T)``. On
an NVIDIA GPU a Triton kernel splits each row's vocabulary into blocks: a program
draws its block's noise from a hash of the draw's keys and each token's index,
keeps its block's best score, and the row's best block is picked after, as vLLM's
Gumbel kernel does. Torch's compiled draw reduced each row in one program and
spent most of its time drawing noise: 560 rows of Qwen3's 151,936 tokens took
526 us on an H200, this kernel 134. ``probability.gumbel_max`` calls it on an
NVIDIA GPU when no generator pins the noise. Asked for the drawn token's
log-probability too, the same pass sums each block's softmax under its own maximum,
so the row's log-normalizer costs no second read of the logits.

Triton is imported at first launch, so importing this module needs nothing.

References:
  https://arxiv.org/abs/1411.0030
    Maddison, Tarlow and Minka 2014, "A* Sampling": the Gumbel-max trick.
  https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/gumbel.py
    vLLM's blockwise Gumbel kernel with hashed noise.

"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Final, cast

import math

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from collections.abc import Sequence

    from triton import language
    from triton.language.extra.cuda import libdevice

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")
    libdevice = lazy_import("triton.language.extra.cuda.libdevice")


def gumbel_max_triton(logits: Tensor, *, temperature: float) -> Tensor:
    """Sample one index per row of ``softmax(logits / temperature)`` on an NVIDIA GPU.

    The two keys of the noise come from torch's default generator, so
    ``torch.manual_seed`` repeats a draw.

    Args:
      logits: Scores ``[..., V]`` on an NVIDIA GPU; ``-inf`` entries are never
        drawn.
      temperature: Positive divisor of the logits.

    Returns:
      index: Sampled index into the last axis, long ``[...]``.

    """
    keys = cast("Sequence[int]", torch.randint(2**31, (2,)).tolist())
    return _launch(
        logits.reshape(-1, logits.shape[-1]),
        temperature=temperature,
        keys=(keys[0], keys[1]),
    ).view(logits.shape[:-1])


def gumbel_max_log_prob_triton(
    logits: Tensor,
    *,
    temperature: float,
) -> tuple[Tensor, Tensor]:
    """Draw as :func:`gumbel_max_triton` does, and return each draw's log-probability.

    At temperature 0 the likeliest token is drawn, with no noise and no key
    taken from the generator, and scored untempered.

    Args:
      logits: Scores ``[..., V]`` on an NVIDIA GPU; ``-inf`` entries are never
        drawn.
      temperature: Nonnegative divisor of the logits.

    Returns:
      index: Sampled index into the last axis, long ``[...]``.
      log_prob: Float32 ``log_softmax(logits / temperature)`` at ``index``, or
        ``log_softmax(logits)`` at temperature 0.

    """
    keys = (
        cast("Sequence[int]", torch.randint(2**31, (2,)).tolist())
        if temperature
        else (0, 0)
    )
    index, log_prob = _launch_log_prob(
        logits.reshape(-1, logits.shape[-1]),
        temperature=temperature,
        keys=(keys[0], keys[1]),
    )
    shape = logits.shape[:-1]
    return index.view(shape), log_prob.view(shape)


_BLOCK: Final = 4_096
"""Tokens one program scores. On an H200, 560 rows of 151,936 tokens took 134 us at
4,096 and 151 at 1,024; a shorter block leaves the join more blocks to read."""


def _launch(
    logits: Tensor,
    *,
    temperature: float,
    keys: tuple[int, int],
    block: int = _BLOCK,
) -> Tensor:
    """Run the blockwise kernel, then pick each row's best block."""
    best, where, _, _ = _scored(
        logits,
        temperature=temperature,
        keys=keys,
        block=block,
        normalized=False,
        noisy=True,
    )
    return where.gather(1, best.argmax(dim=1, keepdim=True)).squeeze(1).long()


# One join launch in place of torch's eight: at one row on an RTX 5090 the torch join
# cost 60 us of launches against the 28 us whole draw.
def _launch_log_prob(
    logits: Tensor,
    *,
    temperature: float,
    keys: tuple[int, int],
    block: int = _BLOCK,
) -> tuple[Tensor, Tensor]:
    """Run the blockwise kernel with its normalizers; join each row in one program."""
    best, where, peaks, totals = _scored(
        logits,
        temperature=temperature or 1.0,
        keys=keys,
        block=block,
        normalized=True,
        noisy=bool(temperature),
    )
    rows, blocks = best.shape
    index = logits.new_empty(rows, dtype=torch.long)
    log_prob = logits.new_empty(rows, dtype=torch.float32)
    _join_kernels()[(rows,)](
        best,
        where,
        logits,
        peak_ptr=peaks,
        total_ptr=totals,
        index_ptr=index,
        log_prob_ptr=log_prob,
        stride=logits.stride(0),
        blocks=blocks,
        scale=math.log2(math.e) / (temperature or 1.0),
        span=triton.next_power_of_2(blocks),
    )
    return index, log_prob


def _scored(
    logits: Tensor,
    *,
    temperature: float,
    keys: tuple[int, int],
    block: int,
    normalized: bool,
    noisy: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Each block's best score and index; normalized, its peak and total too."""
    rows, vocab = logits.shape
    blocks = -(-vocab // block)
    best = logits.new_empty((rows, blocks), dtype=torch.float32)
    where = logits.new_empty((rows, blocks), dtype=torch.int32)
    peaks = totals = best
    if normalized:
        peaks, totals = torch.empty_like(best), torch.empty_like(best)
    _kernels()[(rows, blocks)](
        logits,
        best,
        where,
        stride=logits.stride(0),
        vocab=vocab,
        blocks=blocks,
        key1=keys[0],
        key2=keys[1],
        scale=math.log2(math.e) / temperature,
        block=block,
        peak_ptr=peaks,
        total_ptr=totals,
        normalized=normalized,
        noisy=noisy,
    )
    return best, where, peaks, totals


@cache
def _kernels() -> triton.JITFunction[..., object]:
    """Jit the kernel once, on first use; importing needs no Triton."""
    return jit_kernel(_best_triton)


@cache
def _join_kernels() -> triton.JITFunction[..., object]:
    """Jit the join once, on first use."""
    return jit_kernel(_join_triton)


# Base 2 throughout ranks the tokens as ``x / T - ln E`` does. ``E = -ln(1 - U)`` is a
# series where ``U`` is small: that is the tail that wins, and ``1 - U`` rounds it away.
# The hash takes one key, mixes, then the other, so two draws' noise is no relabeling of
# each other's.
# ``normalized`` also keeps the block's largest ``x * log2(e) / T`` and its ``sum 2**(x
# * log2(e) / T - largest)``.
def _best_triton(
    logits_ptr: language.tensor,
    best_ptr: language.tensor,
    where_ptr: language.tensor,
    *,
    peak_ptr: language.tensor,
    total_ptr: language.tensor,
    stride: int,
    vocab: int,
    blocks: int,
    key1: language.tensor,
    key2: language.tensor,
    scale: float,
    block: language.constexpr,
    normalized: language.constexpr,
    noisy: language.constexpr,
) -> None:
    """Score one block of one row, ``x * log2(e) / T - log2 E``; keep its best."""
    row = language.program_id(0)
    chunk = language.program_id(1)
    cols = chunk * block + language.arange(0, block)
    held = cols < vocab
    x = language.load(
        logits_ptr + row.to(language.int64) * stride + cols,
        mask=held,
        other=0.0,
    ).to(language.float32)
    tempered = language.where(held, x * scale, float("-inf"))
    score = tempered
    if noisy:
        bits = (row.to(language.int64) * vocab + cols).to(language.uint32)
        bits ^= key1.to(language.uint32)
        bits ^= bits >> 16
        bits = (bits * 0x85EBCA6B).to(language.uint32)
        bits ^= bits >> 13
        bits = (bits * 0xC2B2AE35).to(language.uint32)
        bits ^= bits >> 16
        bits ^= key2.to(language.uint32)
        bits ^= bits >> 16
        bits = (bits * 0x85EBCA6B).to(language.uint32)
        bits ^= bits >> 13
        bits = (bits * 0xC2B2AE35).to(language.uint32)
        bits ^= bits >> 16
        # Both 16-bit halves convert exactly: U is (bits + 0.5) / 2**32, never 0 or 1.
        u = (bits >> 16).to(language.int32).to(language.float32) * (1.0 / 65_536) + (
            (bits & 0xFFFF).to(language.int32).to(language.float32) + 0.5
        ) * (1.0 / 4_294_967_296)
        exponential = language.where(
            u < 0.0625,
            u * (1.0 + u * (0.5 + u * (1.0 / 3.0 + u * 0.25))),
            -0.6931471805599453 * libdevice.fast_log2f(1.0 - u),
        )
        score = tempered - libdevice.fast_log2f(exponential)
    value, index = language.max(score, axis=0, return_indices=True)
    language.store(best_ptr + row * blocks + chunk, value)
    language.store(where_ptr + row * blocks + chunk, chunk * block + index)
    if normalized:
        peak = language.max(tempered, axis=0)
        # A block of only masked tokens has no peak to subtract: -inf - -inf is NaN.
        shift = language.where(peak == float("-inf"), 0.0, peak)
        total = language.sum(language.exp2(tempered - shift), axis=0)
        language.store(peak_ptr + row * blocks + chunk, peak)
        language.store(total_ptr + row * blocks + chunk, total)


# A padded lane reads as a block of only masked tokens: no best, no peak, no total.
def _join_triton(
    best_ptr: language.tensor,
    where_ptr: language.tensor,
    logits_ptr: language.tensor,
    *,
    peak_ptr: language.tensor,
    total_ptr: language.tensor,
    index_ptr: language.tensor,
    log_prob_ptr: language.tensor,
    stride: int,
    blocks: int,
    scale: float,
    span: language.constexpr,
) -> None:
    """Pick one row's best block's token; score it against the row's normalizer."""
    row = language.program_id(0)
    lanes = language.arange(0, span)
    held = lanes < blocks
    best = language.load(
        best_ptr + row * blocks + lanes,
        mask=held,
        other=float("-inf"),
    )
    pick = language.argmax(best, axis=0)
    index = language.load(where_ptr + row * blocks + pick)
    peak = language.load(
        peak_ptr + row * blocks + lanes,
        mask=held,
        other=float("-inf"),
    )
    total = language.load(total_ptr + row * blocks + lanes, mask=held, other=0.0)
    top = language.max(peak, axis=0)
    normalizer = top + language.log2(
        language.sum(total * language.exp2(peak - top), axis=0),
    )
    x = language.load(logits_ptr + row.to(language.int64) * stride + index).to(
        language.float32,
    )
    language.store(index_ptr + row, index.to(language.int64))
    language.store(log_prob_ptr + row, (x * scale - normalizer) * 0.6931471805599453)
