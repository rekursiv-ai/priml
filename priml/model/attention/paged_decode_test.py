"""Tests for the split-key Triton decode over a page pool, interpreted on the CPU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import functools

from torch import Tensor

import pytest
import torch

from priml.model.attention import paged_decode
from priml.model.attention.kernel import _gathered
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(1, 16), (8, 16), (16, 8), (32, 4), (64, 2), (128, 1)],
)
def test_keys_split_until_the_programs_fill_eight_per_processor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int,
    expected: int,
) -> None:
    """170 processors (RTX 5090) and 8 key heads: the fastest split count measured
    at 16-128 sequences of ~850 keys, within 7% of it at 1-8.
    """
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=170))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    device = torch.device("cuda", 0)
    assert paged_decode._splits(rows, 8, device) == expected
    properties.assert_called_once_with(device)


@pytest.mark.parametrize("window", [-1, 0, 5])
@pytest.mark.parametrize("splits", [1, 4])
def test_decode_matches_attention_over_gathered_pages(
    *,
    window: int,
    splits: int,
) -> None:
    """Three sequences: 9 keys over pages 4, 1 and 0, 2 keys, and none, as a graph's
    padding row, which reads zeros. Four splits of 9 keys leave three empty.
    """
    torch.manual_seed(0)
    k, v = torch.randn(2, 6, 4, 3, 16).unbind()
    q = torch.randn(3, 6, 16)
    seqused_k = torch.tensor([9, 2, 0], dtype=torch.int32)
    page_table = torch.tensor([[4, 1, 0], [2, 0, 0], [0, 0, 0]], dtype=torch.int32)
    with triton_interpreter(paged_decode._kernels):
        out = paged_decode._launch(
            q,
            k,
            v,
            seqused_k=seqused_k,
            page_table=page_table,
            window=window,
            scale=0.3,
            splits=splits,
        )
    expected = _gathered(
        q[:2],
        k,
        v,
        cu_seqlens=torch.arange(3, dtype=torch.int32),
        seqused_k=seqused_k[:2],
        page_table=page_table[:2],
        window=window,
        scale=0.3,
    )
    torch.testing.assert_close(out[:2], expected)
    assert torch.equal(out[2], torch.zeros_like(out[2]))


def test_the_op_splits_by_the_device_and_scales_by_the_width_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two processors split no key; strided queries come back contiguous."""
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=2))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    torch.manual_seed(0)
    k, v = torch.randn(2, 5, 4, 3, 16).unbind()
    q = torch.randn(6, 3, 16).transpose(0, 1)
    seqused_k = torch.tensor([7, 3, 5], dtype=torch.int32)
    page_table = torch.tensor([[1, 3], [2, 0], [0, 3]], dtype=torch.int32)
    with triton_interpreter(paged_decode._kernels):
        out = paged_decode.paged_decode(
            q,
            k,
            v,
            seqused_k,
            page_table,
            window=-1,
            scale=None,
        )
    expected = _gathered(
        q,
        k,
        v,
        cu_seqlens=torch.arange(4, dtype=torch.int32),
        seqused_k=seqused_k,
        page_table=page_table,
        window=-1,
        scale=None,
    )
    torch.testing.assert_close(out, expected)
    assert out.is_contiguous()


def test_split_spans_meet_in_float32_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    """bfloat16 queries: each span's output and lse stay float32, on the queries'
    device, until the join rounds them once.
    """
    launches: list[tuple[tuple[int, ...], tuple[object, ...]]] = []
    recorded = (_Recorded(launches), _Recorded(launches))
    monkeypatch.setattr(paged_decode, "_kernels", lambda: recorded)
    q = torch.randn(3, 4, 16, dtype=torch.bfloat16)
    pool = torch.randn(5, 3, 2, 16, dtype=torch.bfloat16)
    out = paged_decode._launch(
        q,
        pool,
        pool,
        seqused_k=torch.zeros(3, dtype=torch.int32),
        page_table=torch.zeros(3, 2, dtype=torch.int32),
        window=-1,
        scale=None,
        splits=8,
    )
    (split_grid, split_args), (join_grid, join_args) = launches
    assert (split_grid, join_grid) == ((3, 2, 8), (3 * 4,))
    partial, lse = (cast(Tensor, arg) for arg in split_args[5:7])
    assert (partial.shape, lse.shape) == ((3, 4, 8, 16), (3, 4, 8))
    assert {partial.dtype, lse.dtype} == {torch.float32}
    assert {partial.device, lse.device} == {q.device}
    assert join_args == (partial, lse, out)
    assert out.dtype == torch.bfloat16


def test_the_decode_fake_declares_a_contiguous_output() -> None:
    q = torch.empty(4, 3, 16).transpose(0, 1)
    pool = torch.empty(5, 3, 2, 16)
    out = paged_decode._paged_decode_fake(
        q,
        pool,
        pool,
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(3, 2, dtype=torch.int32),
        window=-1,
        scale=None,
    )
    assert out.shape == q.shape
    assert out.is_contiguous()


class _Recorded:
    """A jitted kernel's stand-in: each launch's grid and arguments, recorded."""

    def __init__(
        self,
        launches: list[tuple[tuple[int, ...], tuple[object, ...]]],
    ) -> None:
        self.launches = launches

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        return functools.partial(self._launch, grid)

    def _launch(self, grid: tuple[int, ...], *args: object, **kwargs: object) -> None:
        del kwargs
        self.launches.append((grid, args))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
