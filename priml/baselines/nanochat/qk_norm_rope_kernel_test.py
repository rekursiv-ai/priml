"""Tests of the fused QK/RoPE kernels against their fp32 reference."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.nanochat import qk_norm_rope_kernel
from priml.baselines.nanochat.attention import _qk_backward_reference, _qk_reference
from priml.testing.launches import RecordingKernel
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


def _unjitted(function: Callable[..., object]) -> Callable[..., object]:
    return function


def test_the_qk_kernels_autotune_over_every_block_and_warp_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tuned: list[tuple[int, list[str]]] = []

    def autotune(
        *,
        configs: list[object],
        key: list[str],
    ) -> Callable[[object], object]:
        tuned.append((len(configs), key))
        return lambda kernel: kernel

    def config(meta: dict[str, int], **options: int) -> object:
        return (meta, options)

    triton = SimpleNamespace(autotune=autotune, Config=config)
    monkeypatch.setattr(qk_norm_rope_kernel, "triton", triton)
    monkeypatch.setattr(qk_norm_rope_kernel, "jit_kernel", _unjitted)
    qk_norm_rope_kernel._compiled_qk_forward.cache_clear()
    qk_norm_rope_kernel._compiled_qk_backward.cache_clear()
    try:
        _ = qk_norm_rope_kernel._compiled_qk_forward()
        _ = qk_norm_rope_kernel._compiled_qk_backward()
    finally:
        qk_norm_rope_kernel._compiled_qk_forward.cache_clear()
        qk_norm_rope_kernel._compiled_qk_backward.cache_clear()
    assert tuned == [(12, ["n_rows"]), (12, ["n_rows"])]


@pytest.mark.parametrize(
    "shape",
    [(2, 4, 8, 16), (2, 3, 5, 4)],
    ids=["whole-blocks", "masked-rows"],
)
def test_the_qk_kernels_match_the_fp32_reference_under_the_triton_interpreter(
    shape: tuple[int, int, int, int],
) -> None:
    """Triton's CPU interpreter runs each launcher and kernel body.

    Sixty-four rows fill every block; thirty rows leave the last one masked.
    """
    batch, tokens, heads, width = shape
    # A strided query reaches the launchers' contiguous copies.
    q = torch.randn(batch, tokens, heads, 2 * width)[..., ::2]
    k = torch.randn(shape)
    dq, dk = torch.randn(shape), torch.randn(shape)
    # The launchers broadcast phase across the head axis.
    phase = torch.randn(tokens, 1, width // 2)
    cos, sin = phase.cos(), phase.sin()
    with triton_interpreter(
        qk_norm_rope_kernel._compiled_qk_forward,
        qk_norm_rope_kernel._compiled_qk_backward,
    ):
        outputs = qk_norm_rope_kernel.qk_forward_cuda(q, k, cos, sin)
        gradients = qk_norm_rope_kernel.qk_backward_cuda(dq, dk, q, k, cos=cos, sin=sin)
    for actual, value in zip(outputs, (q, k), strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, _qk_reference(value, cos, sin))
    for actual, gradient, value in zip(gradients, (dq, dk), (q, k), strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(
            actual,
            _qk_backward_reference(gradient, value, cos, sin),
        )


@pytest.mark.parametrize(
    ("shape", "whole"),
    [((2, 4, 8, 16), True), ((3, 11, 2, 4), False), ((3, 11, 1, 4), False)],
    ids=["64-rows", "66-rows", "33-rows"],
)
def test_the_qk_launches_mask_unless_every_block_is_whole(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, int, int, int],
    *,
    whole: bool,
) -> None:
    """The widest block tuned holds 32 rows, so only their multiples go unmasked."""
    forward, backward = RecordingKernel(), RecordingKernel()
    monkeypatch.setattr(qk_norm_rope_kernel, "_compiled_qk_forward", lambda: forward)
    monkeypatch.setattr(qk_norm_rope_kernel, "_compiled_qk_backward", lambda: backward)
    values = torch.empty(shape)
    phase = torch.empty(shape[1], 1, shape[3] // 2)
    qk_norm_rope_kernel.qk_forward_cuda(values, values, phase, phase)
    qk_norm_rope_kernel.qk_backward_cuda(
        values,
        values,
        values,
        values,
        cos=phase,
        sin=phase,
    )
    eps = torch.finfo(torch.float32).eps
    for kernel in (forward, backward):
        assert kernel.calls[0][1]["constants"] == (eps, shape[3] // 2, whole)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
