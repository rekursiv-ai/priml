"""Draw a token per row of logits by the Gumbel-max trick, in one pass on an NVIDIA GPU.

``argmax(x / T - log E)``, with ``E`` exponential, draws from ``softmax(x / T)``. On
an NVIDIA GPU a Triton kernel splits each row's vocabulary into blocks: a program
draws its block's noise from a hash of the draw's keys and each token's index,
keeps its block's best score, and the row's best block is picked after, as vLLM's
Gumbel kernel does. Torch's compiled draw reduced each row in one program and
spent most of its time drawing noise: 560 rows of Qwen3's 151,936 tokens took
526 us on an H200, this kernel 134. Elsewhere ``gumbel_max`` draws in torch.

Triton is imported at first launch, so importing this module needs nothing.

References:
  https://arxiv.org/abs/1411.0030
    Maddison, Tarlow and Minka 2014, "A* Sampling": the Gumbel-max trick.
  https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/gumbel.py
    vLLM's blockwise Gumbel kernel with hashed noise.

"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, cast

import math

from torch import Tensor

import torch

from priml.kernel import jit_kernel
from priml.math.probability import gumbel_max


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


def gumbel_draw(logits: Tensor, *, temperature: float) -> Tensor:
    """Draw one token per ``[B, V]`` row of ``softmax(logits / temperature)``.

    The noise comes from torch's default generator, so ``torch.manual_seed``
    repeats a draw on any device.

    Args:
      logits: Scores ``[B, V]``; ``-inf`` entries are never drawn.
      temperature: Positive divisor of the logits.

    Returns:
      tokens: Long ``[B]`` drawn token ids.

    """
    if _on_nvidia(logits.device):
        keys = cast("Sequence[int]", torch.randint(2**31, (2,)).tolist())
        return _launch(logits, temperature=temperature, keys=(keys[0], keys[1]))
    return gumbel_max(logits.float() / temperature)


# ROCm calls its GPUs ``cuda`` too; libdevice's ``fast_log2f`` is NVIDIA's.
def _on_nvidia(device: torch.device) -> bool:
    """Whether ``device`` is an NVIDIA GPU, where the kernel runs."""
    return device.type == "cuda" and torch.version.hip is None


# Measured on an H200, 560 rows of 151,936 tokens: blocks of 4,096 took 134 us, of
# 1,024 151 (fast_log2f); a block too short leaves the join more blocks to read.
def _launch(
    logits: Tensor,
    *,
    temperature: float,
    keys: tuple[int, int],
    block: int = 4_096,
) -> Tensor:
    """Run the blockwise kernel, then pick each row's best block."""
    rows, vocab = logits.shape
    blocks = -(-vocab // block)
    best = logits.new_empty((rows, blocks), dtype=torch.float32)
    where = logits.new_empty((rows, blocks), dtype=torch.int32)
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
    )
    return where.gather(1, best.argmax(dim=1, keepdim=True)).squeeze(1).long()


@cache
def _kernels() -> triton.JITFunction[..., object]:
    """Jit the kernel once, on first use; importing needs no Triton."""
    return jit_kernel(_best_triton)


# Base 2 throughout ranks the tokens as ``x / T - ln E`` does. ``E = -ln(1 - U)`` is a
# series where ``U`` is small: that is the tail that wins, and ``1 - U`` rounds it away.
# The hash takes one key, mixes, then the other, so two draws' noise is no relabeling of
# each other's.
def _best_triton(
    logits_ptr: language.tensor,
    best_ptr: language.tensor,
    where_ptr: language.tensor,
    *,
    stride: int,
    vocab: int,
    blocks: int,
    key1: language.tensor,
    key2: language.tensor,
    scale: float,
    block: language.constexpr,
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
    score = language.where(
        held,
        x * scale - libdevice.fast_log2f(exponential),
        float("-inf"),
    )
    value, index = language.max(score, axis=0, return_indices=True)
    language.store(best_ptr + row * blocks + chunk, value)
    language.store(where_ptr + row * blocks + chunk, chunk * block + index)
