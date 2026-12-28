"""Tests of the multi-hot kernels against the torch lookup and gradient."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from torch import Tensor

import pytest
import torch

from priml.model import multi_hot_kernel
from priml.model.embedding import (
    MultiHotEmbedding,
    multi_hot_backward,
    multi_hot_backward_torch,
    multi_hot_forward_torch,
)
from priml.model.embedding_test import (
    _CudaInput,
    _draw_packed,
    _eight_field_layout,
    _mutation_layout,
    _small_layout,
)
from priml.model.multi_hot_kernel import (
    _power_of_two,
    backward_runs_triton,
    forward_runs_triton,
    multi_hot_backward_triton,
    multi_hot_forward_triton,
)
from priml.testing.launches import RecordingKernel
from priml.testing.triton_interpreter import triton_interpreter


def test_multi_hot_torch_paths_and_kernel_validation() -> None:
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=2)
    assert torch.equal(
        table(rows),
        multi_hot_forward_torch(rows, table.weight, table.offsets, config.num_cells),
    )
    with pytest.raises(TypeError, match="stores bf16"):
        multi_hot_forward_triton(
            rows,
            table.weight.float(),
            table.offsets,
            config.num_cells,
        )
    with pytest.raises(ValueError, match="8 fields"):
        multi_hot_backward_triton(
            rows,
            torch.ones(2, config.channels_concat).bfloat16(),
            table.weight,
            table.offsets,
            field_offsets=config.offsets,
            num_cells=config.num_cells,
        )
    wide = _eight_field_layout()
    wide.channels_out = 8
    invalid = wide.make()
    packed = _draw_packed(wide, batch=2)
    with pytest.raises(ValueError, match="2\\^k >= 16"):
        multi_hot_backward_triton(
            packed,
            torch.ones(2, wide.channels_concat).bfloat16(),
            invalid.weight,
            invalid.offsets,
            field_offsets=wide.offsets,
            num_cells=wide.num_cells,
        )


def test_power_of_two_and_non_cuda_backward_dispatch() -> None:
    assert [_power_of_two(value) for value in (2, 3, 8, 9)] == [2, 4, 8, 16]
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=2)
    gradient = torch.ones(2, config.channels_concat).bfloat16()
    offsets, cells = list(config.offsets), config.num_cells
    assert torch.equal(
        multi_hot_backward(
            rows,
            gradient,
            table.weight,
            table.offsets,
            field_offsets=offsets,
            num_cells=cells,
        ),
        multi_hot_backward_torch(
            rows,
            gradient,
            table.weight,
            table.offsets,
            field_offsets=offsets,
            num_cells=cells,
        ),
    )


@pytest.mark.gpu_triton
def test_the_triton_backward_matches_the_int64_reference() -> None:
    """Every digit plane, int64 wrap-around, ragged tiles, fields sharing rows."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _eight_field_layout()
    embedding = config.make().cuda()
    generator = torch.Generator().manual_seed(1)
    rows = _draw_packed(config, batch=37, time=5)
    # Ids outside their field's vocabulary land in row ``offset + id``: field 1's
    # id 10 and field 3's id 0 are both row 74, which gets the cell's gradient
    # twice, and field 5's id -1 is row 105.
    rows[0, 0, 8 + 1] = 10.0
    rows[0, 0, 8 + 3] = 0.0
    rows[3, 2, 16 + 5] = -1.0
    grad = torch.randn(37, 5, config.channels_concat, generator=generator)
    # Exponents from 2^-30 (below the fixed point's 2^-24) to 2^36, so every
    # byte of the int64 contributions is exercised; 185 contributions of 2^61
    # to cell 0's rows make those sums wrap.
    grad *= 2.0 ** torch.randint(-30, 37, grad.shape, generator=generator)
    grad[:, :, :16] = 2.0**37
    rows = rows.cuda()
    grad = grad.bfloat16().cuda()
    table, offsets = embedding.weight, embedding.offsets
    host, cells = list(config.offsets), config.num_cells
    reference = multi_hot_backward_torch(
        rows,
        grad,
        table,
        offsets,
        field_offsets=host,
        num_cells=cells,
    )
    assert torch.equal(
        multi_hot_backward_triton(
            rows,
            grad,
            table,
            offsets,
            field_offsets=host,
            num_cells=cells,
        ),
        reference,
    )
    assert torch.equal(
        multi_hot_backward(
            rows.bfloat16(),
            grad,
            table,
            offsets,
            field_offsets=host,
            num_cells=cells,
        ),
        reference,
    )


@pytest.mark.gpu_triton
def test_the_triton_forward_matches_the_torch_reference() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _eight_field_layout()
    embedding = config.make().cuda()
    rows = _draw_packed(config, batch=64, time=3).cuda()
    layout = (embedding.weight, embedding.offsets, config.num_cells)
    with torch.no_grad():
        reference = multi_hot_forward_torch(rows, *layout)
        assert torch.equal(multi_hot_forward_triton(rows, *layout), reference)
        assert torch.equal(embedding(rows), reference)
        assert torch.equal(embedding(rows.bfloat16()), reference)


@pytest.mark.gpu_triton
def test_an_id_above_256_reads_the_row_its_gradient_lands_on_cuda() -> None:
    """fp32 ids index exactly on every path, where bf16 would round 257 to 256."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = MultiHotEmbedding.Config()
    config.channels_in = 512
    config.channels_out = 16
    config.num_cells = 3
    config.num_scalars = 1
    config.dtype = torch.bfloat16
    embedding = config.make().cuda()
    rows = torch.tensor([[257.0, 301.0, 511.0, 0.1]], device="cuda")
    with torch.no_grad():
        features = embedding(rows)
        gradient = multi_hot_backward(
            rows,
            torch.ones_like(features),
            embedding.weight,
            embedding.offsets,
            field_offsets=list(config.offsets),
            num_cells=config.num_cells,
        )
        assert torch.equal(
            features,
            multi_hot_forward_torch(
                rows,
                embedding.weight,
                embedding.offsets,
                config.num_cells,
            ),
        )
        assert torch.equal(
            features[0, :48].reshape(3, 16),
            embedding.weight[[257, 301, 511]],
        )
    assert gradient.any(dim=1).nonzero().flatten().tolist() == [257, 301, 511]


@pytest.mark.gpu_triton
def test_an_embedding_of_any_width_runs_on_cuda_as_the_reference_does() -> None:
    """Rows of 3 lanes: the forward masks its lanes, the backward takes the torch sums."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _eight_field_layout()
    config.channels_out = 3
    embedding = config.make().cuda()
    rows = _draw_packed(config, batch=5, time=2).cuda()
    grad = torch.randn(5, 2, config.channels_concat, device="cuda").bfloat16()
    table, offsets = embedding.weight, embedding.offsets
    host, cells = list(config.offsets), config.num_cells
    with torch.no_grad():
        assert torch.equal(
            embedding(rows),
            multi_hot_forward_torch(rows, table, offsets, cells),
        )
        gradient = multi_hot_backward(
            rows,
            grad,
            table,
            offsets,
            field_offsets=host,
            num_cells=cells,
        )
        assert torch.equal(
            gradient,
            multi_hot_backward_torch(
                rows,
                grad,
                table,
                offsets,
                field_offsets=host,
                num_cells=cells,
            ),
        )


@pytest.mark.parametrize(
    ("offsets", "rows"),
    [
        ((0, 2, 4, 6, 8, 10, 12, 14), 31),
        ((0, 2, 66, 68, 70, 72, 74, 76), 80),
        ((0, 32, 34, 36, 38, 40, 42, 44), 46),
    ],
    ids=["last-field-of-17", "second-field-of-64", "first-field-of-32"],
)
def test_the_triton_backward_sums_every_fields_last_row_under_the_interpreter(
    offsets: tuple[int, ...],
    rows: int,
) -> None:
    """A vocabulary block narrower than its field would drop the field's last rows."""
    module = _mutation_layout(offsets=offsets, width=16, rows=rows)
    sizes = torch.diff(torch.tensor([*offsets, rows]))
    packed = torch.stack((sizes - 1, sizes // 2)).flatten().float().expand(2, 3, -1)
    grad = torch.randn(
        2,
        3,
        module.num_cells * 16,
        generator=torch.Generator().manual_seed(2),
    ).bfloat16()
    with triton_interpreter(multi_hot_kernel._backward_kernels):
        triton = multi_hot_backward(
            _CudaInput(packed),
            grad,
            module.weight,
            module.offsets,
            field_offsets=list(offsets),
            num_cells=module.num_cells,
        )
    assert torch.equal(
        triton.as_subclass(Tensor),
        multi_hot_backward_torch(
            packed,
            grad,
            module.weight,
            module.offsets,
            field_offsets=offsets,
            num_cells=module.num_cells,
        ),
    )


@pytest.mark.parametrize(
    ("pairs", "programs"),
    [(12, 2), (2**31 // 128 * 2, 2), (4 * (2**31 // 128) + 2, 5), (66_600_000, 4)],
)
def test_the_backward_runs_enough_programs_to_keep_each_sum_exact(
    pairs: int,
    programs: int,
) -> None:
    assert multi_hot_kernel._backward_programs(pairs, torch.device("cpu")) == programs


def test_kernels_are_jitted_once_from_their_bodies() -> None:
    embed = multi_hot_kernel._embed_kernel()
    backward = multi_hot_kernel._backward_kernels()
    assert multi_hot_kernel._embed_kernel() is embed
    assert multi_hot_kernel._backward_kernels() is backward
    assert "def _embed_triton(" in embed.src
    assert "def _embed_backward_triton(" in backward.accumulate.src
    assert "def _embed_decode_triton(" in backward.decode.src


@pytest.mark.gpu_triton
def test_multi_hot_triton_reads_a_row_outside_the_table_as_zero() -> None:
    """The kernel masks the bad row, as the backward skips it; torch raises."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _small_layout()
    model = config.make()
    rows = _draw_packed(config)
    rows[0, 0] = -1
    with pytest.raises(IndexError):
        multi_hot_forward_torch(rows, model.weight, model.offsets, config.num_cells)
    valid = rows.clone()
    valid[0, 0] = 0
    # The row just before the table is a live allocation the unmasked read
    # would sum; row 0 is zeroed so the masked read and the valid id agree.
    storage = torch.ones(
        1 + config.channels_in,
        config.channels_out,
        dtype=torch.bfloat16,
        device="cuda",
    )
    model = model.cuda()
    with torch.no_grad():
        model.weight.data = storage[1:]
        model.weight[0] = 0
        layout = (model.weight, model.offsets, config.num_cells)
        actual = multi_hot_forward_triton(rows.cuda(), *layout)
        expected = multi_hot_forward_triton(valid.cuda(), *layout)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("sizes", "blocks"),
    [
        ((2, 2, 2, 2, 2, 2, 2, 17), (16, 32)),
        ((2, 64, 2, 2, 2, 2, 2, 4), (16, 64)),
        ((32, 2, 2, 2, 2, 2, 2, 2), (32, 16)),
        ((64, 8, 2, 16, 16, 16, 16, 16), (64, 16)),
    ],
)
def test_the_vocabulary_blocks_cover_each_field_in_tensor_core_tiles(
    sizes: tuple[int, ...],
    blocks: tuple[int, int],
) -> None:
    assert multi_hot_kernel._vocab_blocks(sizes) == blocks


@pytest.mark.parametrize(
    ("cuda", "dtype", "expect_triton"),
    [
        (True, torch.bfloat16, True),
        (True, torch.float32, False),
        (False, torch.bfloat16, False),
    ],
)
def test_multi_hot_forward_launches_triton_only_for_a_cuda_bf16_table(
    cuda: bool,
    dtype: torch.dtype,
    expect_triton: bool,
) -> None:
    input = torch.zeros(2, 3)
    weight = torch.zeros(4, 5, dtype=dtype)
    rows = _CudaInput(input) if cuda else input
    assert forward_runs_triton(rows, weight) is expect_triton


@pytest.mark.parametrize(
    ("cuda", "dtype", "fields", "width", "expect_triton"),
    [
        (True, torch.bfloat16, 8, 16, True),
        (False, torch.bfloat16, 8, 16, False),
        (True, torch.float32, 8, 16, False),
        (True, torch.bfloat16, 7, 16, False),
        (True, torch.bfloat16, 9, 16, False),
        (True, torch.bfloat16, 8, 8, False),
        (True, torch.bfloat16, 8, 24, False),
    ],
)
def test_multi_hot_backward_launches_triton_only_in_its_kernels_layout(
    *,
    cuda: bool,
    dtype: torch.dtype,
    fields: int,
    width: int,
    expect_triton: bool,
) -> None:
    input = torch.zeros(2, 3)
    weight = torch.zeros(fields, width, dtype=dtype)
    rows = _CudaInput(input) if cuda else input
    runs = backward_runs_triton(rows, weight, list(range(fields)))
    assert runs is expect_triton


def test_the_backward_runs_two_programs_per_processor_of_its_own_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties = Mock(return_value=SimpleNamespace(multi_processor_count=84))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    device = torch.device("cuda:1")
    programs = multi_hot_kernel._backward_programs(12, device)
    assert programs == 168
    properties.assert_called_once_with(device)
    many = multi_hot_kernel._backward_programs(2**33, torch.device("cpu"))
    assert (many, type(many)) == (512, int)


def test_the_forward_launch_embeds_as_the_torch_path_under_the_interpreter() -> None:
    config = _small_layout()
    module = config.make()
    rows = _draw_packed(config, batch=2, time=3)
    layout = (module.weight, module.offsets, config.num_cells)
    with torch.no_grad(), triton_interpreter(multi_hot_kernel._embed_kernel):
        features = multi_hot_forward_triton(rows, *layout)
    assert torch.equal(features, multi_hot_forward_torch(rows, *layout))


def test_the_launches_hand_each_kernel_its_buffers_and_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the meta device, which each buffer a launch makes must follow."""
    embed, accumulate, decode = (RecordingKernel() for _ in range(3))
    backward = SimpleNamespace(accumulate=accumulate, decode=decode)
    monkeypatch.setattr(multi_hot_kernel, "_embed_kernel", lambda: embed)
    monkeypatch.setattr(multi_hot_kernel, "_backward_kernels", lambda: backward)
    config = _eight_field_layout()
    module = config.make().to("meta")
    rows = torch.empty(2, 3, config.observation_size, device="meta")

    features = multi_hot_forward_triton(
        rows,
        module.weight,
        module.offsets,
        config.num_cells,
    )
    gradient = multi_hot_backward_triton(
        rows,
        features,
        module.weight,
        module.offsets,
        field_offsets=config.offsets,
        num_cells=config.num_cells,
    )

    assert (features.device.type, features.dtype) == ("meta", torch.bfloat16)
    assert features.shape == (2, 3, config.channels_concat)
    assert embed.grids == [(6,)]
    assert embed.calls[0][1] == {
        "num_cells": 99,
        "num_scalars": 51,
        "num_fields": 8,
        "width": 16,
        "width_block": 16,
        "cell_block": 128,
        "scalar_block": 64,
        "table_rows": 154,
        "num_warps": 4,
    }
    assert (gradient.device.type, gradient.dtype) == ("meta", torch.bfloat16)
    assert gradient.shape == (154, 16)
    assert accumulate.grids == [(2,)]
    assert accumulate.calls[0][1] == {
        "pairs": 594,
        "tiles": 5,
        "observation_size": config.observation_size,
        "feature_size": config.channels_concat,
        "table_rows": 154,
        "num_cells": 99,
        "width": 16,
        "tile": 128,
        "vocab_first": 64,
        "vocab_rest": 16,
        "num_warps": 4,
    }
    (partials, _), sizes = decode.calls[0]
    assert isinstance(partials, Tensor)
    assert (partials.device.type, partials.dtype) == ("meta", torch.int64)
    assert decode.grids == [(20,)]
    assert sizes == {
        "programs": 2,
        "entries": 154 * 16,
        "stride": 154 * 16,
        "program_block": 64,
        "block": 128,
        "num_warps": 4,
    }


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
