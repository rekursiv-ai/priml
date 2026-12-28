"""Tests of the n-gram mix kernels against the CPU reference."""

from __future__ import annotations

from typing import cast

from torch import Tensor

import pytest
import torch

from priml.baselines.nanochat import ngram, ngram_mix_kernel
from priml.baselines.nanochat.ngram import ngram_mix
from priml.testing.triton_interpreter import triton_interpreter


class _FakeKernel:
    def __init__(self) -> None:
        self.grid: tuple[int, ...] = ()
        self.args: tuple[object, ...] = ()
        self.kwargs: dict[str, object] = {}

    def __getitem__(self, grid: tuple[int, ...]) -> _FakeKernel:
        self.grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


def _kernel_buffers(kernel: _FakeKernel) -> list[Tensor]:
    return list(cast(list[Tensor] | tuple[Tensor, ...], kernel.kwargs["buffers"]))


def test_ngram_cuda_dispatch_pins_kernel_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("triton")
    values = torch.randn(2, 17, 3, 8)
    gates = [torch.randn(2, 17, 3) for _ in range(2)]
    weights = [torch.randn(16, 12) for _ in range(4)]
    indices = [torch.arange(34).reshape(2, 17).remainder(16) for _ in weights]
    sinks = [torch.zeros_like(weight) for weight in weights]
    bitmaps = [torch.zeros(16, dtype=torch.uint8) for _ in weights]
    forward_kernel = _FakeKernel()
    backward_kernel = _FakeKernel()
    clear_kernel = _FakeKernel()
    monkeypatch.setattr(
        ngram_mix_kernel,
        "_compiled_ngram_forward",
        lambda: forward_kernel,
    )
    monkeypatch.setattr(
        ngram_mix_kernel,
        "_compiled_ngram_backward",
        lambda: backward_kernel,
    )
    monkeypatch.setattr(ngram_mix_kernel, "_compiled_sink_clear", lambda: clear_kernel)

    ngram_mix_kernel.mix_forward_cuda(values, gates, weights, indices)
    assert forward_kernel.grid == (3,)
    assert isinstance(forward_kernel.grid[0], int)
    assert len(forward_kernel.args) == 0
    forward_buffers = _kernel_buffers(forward_kernel)
    assert len(forward_buffers) == 12
    assert forward_buffers[0] is values
    assert all(forward_buffers[i] is gates[i - 2] for i in (2, 3))
    assert all(forward_buffers[i] is weights[i - 4] for i in range(4, 8))
    assert all(forward_buffers[i] is indices[i - 8] for i in range(8, 12))
    assert all(
        isinstance(value, int)
        for value in cast(tuple[int, ...], forward_kernel.kwargs["dimensions"])
    )
    assert {
        key: forward_kernel.kwargs[key]
        for key in (
            "n_rows",
            "n_head",
            "dimensions",
            "block",
            "num_warps",
            "num_stages",
        )
    } == {
        "n_rows": 34,
        "n_head": 3,
        "dimensions": (12, 4, 6, 8, 2),
        "block": 16,
        "num_warps": 4,
        "num_stages": 1,
    }
    output = forward_buffers[1]
    assert output.shape == values.shape
    assert output.dtype == values.dtype

    ngram_mix_kernel.mix_backward_cuda(
        values,
        gates,
        weights,
        indices,
        sinks,
        bitmaps=bitmaps,
    )
    assert backward_kernel.grid == (3,)
    backward_buffers = _kernel_buffers(backward_kernel)
    assert len(backward_buffers) == 21
    assert backward_buffers[0] is values
    assert all(backward_buffers[i] is gates[i - 1] for i in (1, 2))
    assert all(backward_buffers[i] is weights[i - 3] for i in range(3, 7))
    assert all(backward_buffers[i] is indices[i - 7] for i in range(7, 11))
    assert all(backward_buffers[i].shape == gates[i - 11].shape for i in (11, 12))
    assert backward_buffers[11] is not backward_buffers[12]
    assert all(backward_buffers[i] is sinks[i - 13] for i in range(13, 17))
    assert all(backward_buffers[i] is bitmaps[i - 17] for i in range(17, 21))
    assert all(
        isinstance(value, int)
        for value in cast(tuple[int, ...], backward_kernel.kwargs["dimensions"])
    )
    assert {
        key: backward_kernel.kwargs[key]
        for key in (
            "mark",
            "n_rows",
            "n_head",
            "dimensions",
            "block",
            "num_warps",
            "num_stages",
        )
    } == {
        "mark": True,
        "n_rows": 34,
        "n_head": 3,
        "dimensions": (12, 4, 6, 8, 2),
        "block": 16,
        "num_warps": 4,
        "num_stages": 1,
    }

    ngram_mix_kernel.mix_backward_cuda(
        values,
        gates[:1],
        weights[:2],
        indices[:2],
        sinks[:2],
    )
    assert backward_kernel.kwargs["mark"] is False
    backward_buffers = _kernel_buffers(backward_kernel)
    assert all(backward_buffers[i] is sinks[i - 13] for i in (13, 14))
    assert all(backward_buffers[i] is sinks[i - 17] for i in (17, 18))

    ngram_mix_kernel.clear_marked_sinks_cuda(sinks, bitmaps)
    assert clear_kernel.grid == (2,)
    assert isinstance(clear_kernel.grid[0], int)
    clear_buffers = _kernel_buffers(clear_kernel)
    assert clear_buffers[0] is sinks[3]
    assert clear_buffers[1] is bitmaps[3]
    assert {
        key: clear_kernel.kwargs[key]
        for key in ("n_cols", "block", "rows_per_program", "num_warps")
    } == {"n_cols": 12, "block": 16, "rows_per_program": 8, "num_warps": 1}
    with pytest.raises(ValueError, match="shorter than argument"):
        ngram_mix_kernel.clear_marked_sinks_cuda(sinks[:2], bitmaps[:1])

    with pytest.raises(ValueError, match="7 rows is not divisible by 8") as exc_info:
        ngram_mix_kernel.clear_marked_sinks_cuda(
            [torch.zeros(7, 3)],
            [torch.zeros(7, dtype=torch.uint8)],
        )
    assert str(exc_info.value) == (
        "7 rows is not divisible by 8; the clear omits a bounds mask and would "
        "read past the table"
    )


def test_compiled_kernels_jit_their_triton_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jitted: list[object] = []

    def record(function: object) -> object:
        jitted.append(function)
        return function

    monkeypatch.setattr(ngram_mix_kernel, "jit_kernel", record)
    for compiled in (
        ngram_mix_kernel._compiled_ngram_forward,
        ngram_mix_kernel._compiled_ngram_backward,
        ngram_mix_kernel._compiled_sink_clear,
    ):
        compiled.cache_clear()
    try:
        assert (
            ngram_mix_kernel._compiled_ngram_forward()
            is ngram_mix_kernel._ngram_mix_fwd_triton
        )
        assert (
            ngram_mix_kernel._compiled_ngram_backward()
            is ngram_mix_kernel._ngram_mix_bwd_triton
        )
        assert (
            ngram_mix_kernel._compiled_sink_clear()
            is ngram_mix_kernel._clear_marked_sink_triton
        )
    finally:
        for compiled in (
            ngram_mix_kernel._compiled_ngram_forward,
            ngram_mix_kernel._compiled_ngram_backward,
            ngram_mix_kernel._compiled_sink_clear,
        ):
            compiled.cache_clear()
    assert jitted == [
        ngram_mix_kernel._ngram_mix_fwd_triton,
        ngram_mix_kernel._ngram_mix_bwd_triton,
        ngram_mix_kernel._clear_marked_sink_triton,
    ]


def test_pad_ngram_sources_repeats_first_source_to_requested_length() -> None:
    first = torch.tensor([2, 3])
    second = torch.tensor([5, 7])
    padded = ngram_mix_kernel._pad_ngram_sources([first, second], 4)
    assert len(padded) == 4
    assert padded[0] is first
    assert padded[1] is second
    assert padded[2] is first
    assert padded[3] is first
    padded = ngram_mix_kernel._pad_ngram_sources([first], 2)
    assert len(padded) == 2
    assert all(value is first for value in padded)


def test_ngram_cuda_launchers_match_the_cpu_reference_under_the_triton_interpreter() -> (
    None
):
    """Triton's CPU interpreter runs the launchers and kernels of one source.

    Six rows leave the sixteen-row program masked; the second source is padding.
    The kernels tile channels by powers of two, so a head holds eight.
    """
    values = torch.randn(2, 3, 4, 8)
    gate = torch.randn(2, 3, 4)
    weights = [torch.randn(24, 16) for _ in range(2)]
    indices = [
        torch.tensor([[1, 2, 3], [4, 5, 6]]),
        torch.tensor([[9, 2, 0], [4, 7, 23]]),
    ]
    sinks = [torch.zeros_like(weight) for weight in weights]
    reference_sinks = [torch.zeros_like(weight) for weight in weights]
    bitmaps = [torch.zeros(24, dtype=torch.uint8) for _ in weights]
    with triton_interpreter(
        ngram_mix_kernel._compiled_ngram_forward,
        ngram_mix_kernel._compiled_ngram_backward,
    ):
        mixed = ngram_mix_kernel.mix_forward_cuda(values, [gate], weights, indices)
        gradients = ngram_mix_kernel.mix_backward_cuda(
            values,
            [gate],
            weights,
            indices,
            sinks,
            bitmaps=bitmaps,
        )
    torch.testing.assert_close(
        mixed,
        ngram_mix(values, [gate], weights, indices, reference_sinks, []),
    )
    expected = ngram._mix_backward_reference(
        values,
        [gate],
        weights,
        indices,
        reference_sinks,
    )
    torch.testing.assert_close(gradients, expected)
    torch.testing.assert_close(sinks, reference_sinks)
    for bitmap, index in zip(bitmaps, indices, strict=True):
        assert torch.equal(bitmap.nonzero().flatten(), index.flatten().unique())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
