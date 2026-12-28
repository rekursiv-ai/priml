"""Tests for the split-key Triton decode over a page pool, interpreted on the CPU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import functools

from torch import Tensor

import pytest
import torch

from priml.model.attention import paged_decode_kernel
from priml.model.attention.kernel import _gathered
from priml.model.attention.paged_decode_kernel import PagedDecode
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    ("rows", "expected"),
    [(1, 16), (8, 16), (16, 8), (32, 4), (64, 2), (85, 2), (86, 1), (128, 1), (171, 1)],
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
    splits = paged_decode_kernel._splits(
        rows,
        8,
        device,
        programs_per_processor=8,
        max_splits=16,
    )
    assert splits == expected
    properties.assert_called_once_with(device)


@pytest.mark.parametrize(
    ("programs_per_processor", "max_splits", "expected"),
    [(32, 16, 4), (32, 2, 2), (2, 16, 1)],
)
def test_the_split_reads_its_programs_per_processor_and_most_splits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    programs_per_processor: int,
    max_splits: int,
    expected: int,
) -> None:
    """132 processors (H200), 8 key heads, 128 sequences: 32 programs a processor
    leave four splits (4,096 programs of 4,224), or two when two is the most, and
    two a processor leave one.
    """
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=132))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    splits = paged_decode_kernel._splits(
        128,
        8,
        torch.device("cuda", 0),
        programs_per_processor=programs_per_processor,
        max_splits=max_splits,
    )
    assert splits == expected


@pytest.mark.parametrize(
    ("rows", "dim", "block_n", "num_stages"),
    [
        (1, 128, 64, 3),
        (128, 128, 64, 3),
        (129, 128, 128, 2),
        (512, 128, 128, 2),
        (512, 256, 64, 3),
    ],
)
def test_steps_of_more_than_128_sequences_read_128_keys_a_block(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int,
    dim: int,
    block_n: int,
    num_stages: int,
) -> None:
    """H200, 209-360 sequences of ~3,900 keys, 128-wide heads:
    128 keys a block over two stages took 5-8% less than 64 over three, at 4 or 8
    key heads. At 128 sequences and fewer, 64 was 2-3% faster at 850-8,192 keys,
    and at 1-4 sequences 12%. 256-wide heads (Qwen3.8-27B) lost 5-7% at 128.
    """
    launches: list[_Launch] = []
    recorded = (_Recorded(launches), _Recorded(launches))
    monkeypatch.setattr(paged_decode_kernel, "_kernels", lambda: recorded)
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=132))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    _decoded(PagedDecode.Config(), rows=rows, dim=dim)
    split_kwargs = launches[0][2]
    assert (split_kwargs["block_n"], split_kwargs["num_stages"]) == (
        block_n,
        num_stages,
    )


@pytest.mark.parametrize(
    ("rows", "dim", "expected"),
    [(5, 32, (16, 5)), (6, 32, (32, 4)), (6, 64, (16, 5))],
)
def test_the_config_sets_every_launch_size_and_where_the_large_block_starts(
    monkeypatch: pytest.MonkeyPatch,
    *,
    rows: int,
    dim: int,
    expected: tuple[int, int],
) -> None:
    """No size is fixed in the kernel's module: another GPU's fastest are a config's."""
    launches: list[_Launch] = []
    recorded = (_Recorded(launches), _Recorded(launches))
    monkeypatch.setattr(paged_decode_kernel, "_kernels", lambda: recorded)
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=10))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    config = PagedDecode.Config()
    config.programs_per_processor = 20
    config.max_splits = 4
    config.block = 16
    config.num_stages = 5
    config.block_large = 32
    config.num_stages_large = 4
    config.large_min_rows = 6
    config.large_channels_head = 32
    _decoded(config, rows=rows, dim=dim)
    grid, _, kwargs = launches[0]
    # 200 programs hold 5 or 6 rows of 8 key heads split 4 ways, 160 or 192.
    assert grid == (rows, 8, 4)
    assert (kwargs["block_n"], kwargs["num_stages"]) == expected


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("programs_per_processor", 0, "programs_per_processor must be positive"),
        ("num_stages", 0, "num_stages must be positive"),
        ("num_stages_large", 0, "num_stages_large must be positive"),
        ("max_splits", 0, "max_splits must be a positive power of two"),
        ("max_splits", 12, "max_splits must be a positive power of two"),
        ("block", 48, "block must be a positive power of two"),
        ("block_large", 96, "block_large must be a positive power of two"),
    ],
)
def test_a_decode_refuses_a_size_no_launch_can_take(
    field: str,
    value: int,
    message: str,
) -> None:
    config = PagedDecode.Config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.make()


def test_a_decode_takes_the_smallest_sizes_and_the_callers_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches: list[_Launch] = []
    recorded = (_Recorded(launches), _Recorded(launches))
    monkeypatch.setattr(paged_decode_kernel, "_kernels", lambda: recorded)
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=1))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    config = PagedDecode.Config()
    config.programs_per_processor = config.num_stages = config.num_stages_large = 1
    pool = torch.empty(3, 4, 2, 16)
    config.make()(
        torch.empty(2, 6, 16),
        pool,
        pool,
        seqused_k=torch.tensor([5, 7], dtype=torch.int32),
        page_table=torch.zeros(2, 3, dtype=torch.int32),
        window=-1,
        scale=0.5,
    )
    [(grid, _, kwargs)] = launches
    assert grid == (2, 2, 1)
    assert (kwargs["logit_scale"], kwargs["num_stages"]) == (0.5, 1)


@pytest.mark.parametrize("window", [-1, 0, 5])
@pytest.mark.parametrize("splits", [1, 2, 4])
@pytest.mark.parametrize("block_n", [64, 128])
def test_decode_matches_attention_over_gathered_pages(
    *,
    window: int,
    splits: int,
    block_n: int,
) -> None:
    """Three sequences: 9 keys over pages 4, 1 and 0, 2 keys, and none, as a graph's
    padding row, which reads zeros. Four splits of 9 keys leave three empty.
    """
    torch.manual_seed(0)
    k, v = torch.randn(2, 6, 4, 3, 16).unbind()
    q = torch.randn(3, 6, 16)
    seqused_k = torch.tensor([9, 2, 0], dtype=torch.int32)
    page_table = torch.tensor([[4, 1, 0], [2, 0, 0], [0, 0, 0]], dtype=torch.int32)
    with triton_interpreter(paged_decode_kernel._kernels):
        out = paged_decode_kernel._launch(
            q,
            k,
            v,
            seqused_k=seqused_k,
            page_table=page_table,
            window=window,
            scale=0.3,
            splits=splits,
            block_n=block_n,
            num_stages=3,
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
    with triton_interpreter(paged_decode_kernel._kernels):
        out = PagedDecode.Config().make()(
            q,
            k,
            v,
            seqused_k=seqused_k,
            page_table=page_table,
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
    launches: list[_Launch] = []
    recorded = (_Recorded(launches), _Recorded(launches))
    monkeypatch.setattr(paged_decode_kernel, "_kernels", lambda: recorded)
    q = torch.randn(3, 4, 16, dtype=torch.bfloat16)
    pool = torch.randn(5, 3, 2, 16, dtype=torch.bfloat16)
    out = paged_decode_kernel._launch(
        q,
        pool,
        pool,
        seqused_k=torch.zeros(3, dtype=torch.int32),
        page_table=torch.zeros(3, 2, dtype=torch.int32),
        window=-1,
        scale=None,
        splits=8,
        block_n=64,
        num_stages=3,
    )
    (split_grid, split_args, _), (join_grid, join_args, _) = launches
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
    out = paged_decode_kernel._paged_decode_fake(
        q,
        pool,
        pool,
        torch.zeros(3, dtype=torch.int32),
        torch.zeros(3, 2, dtype=torch.int32),
        window=-1,
        scale=None,
        programs_per_processor=8,
        max_splits=16,
        block=64,
        num_stages=3,
        block_large=128,
        num_stages_large=2,
        large_min_rows=129,
        large_channels_head=128,
    )
    assert out.shape == q.shape
    assert out.is_contiguous()


def _decoded(config: PagedDecode.Config, *, rows: int, dim: int) -> None:
    """Decode ``rows`` sequences of no keys, 8 heads of ``dim`` channels each."""
    pool = torch.empty(5, 3, 8, dim)
    config.make()(
        torch.empty(rows, 8, dim),
        pool,
        pool,
        seqused_k=torch.zeros(rows, dtype=torch.int32),
        page_table=torch.zeros(rows, 2, dtype=torch.int32),
        window=-1,
        scale=None,
    )


_Launch = tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]


class _Recorded:
    """A jitted kernel's stand-in: each launch's grid and arguments, recorded."""

    def __init__(self, launches: list[_Launch]) -> None:
        self.launches = launches

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        return functools.partial(self._launch, grid)

    def _launch(self, grid: tuple[int, ...], *args: object, **kwargs: object) -> None:
        self.launches.append((grid, args, kwargs))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
