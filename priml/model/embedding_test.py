"""Tests for embedding module."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Final

from torch import Tensor

import pytest
import torch

from priml.cost import cost
from priml.model import embedding
from priml.model.embedding import (
    Embedding,
    MultiHotEmbedding,
    _power_of_two,
    multi_hot_backward,
    multi_hot_backward_torch,
    multi_hot_backward_triton,
    multi_hot_forward_torch,
    multi_hot_forward_triton,
)
from priml.model.init import normal
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


class _FakeKernel:
    def __init__(self) -> None:
        self.grid: tuple[int, ...] | None = None
        self.args: tuple[object, ...] | None = None
        self.kwargs: dict[str, object] | None = None

    def __getitem__(self, grid: tuple[int, ...]) -> _FakeKernel:
        self.grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


class _FakeBackwardKernels:
    def __init__(self) -> None:
        self.accumulate = _FakeKernel()
        self.decode = _FakeKernel()


class _BackwardDispatch:
    def __init__(self) -> None:
        self.triton_calls: list[tuple[Tensor, Tensor]] = []
        self.torch_calls: list[tuple[Tensor, Tensor]] = []

    def triton(
        self,
        rows: Tensor,
        gradient: Tensor,
        *layout: object,
        **keywords: object,
    ) -> Tensor:
        del layout, keywords
        self.triton_calls.append((rows, gradient))
        return gradient

    def torch(
        self,
        rows: Tensor,
        gradient: Tensor,
        *layout: object,
        **keywords: object,
    ) -> Tensor:
        del layout, keywords
        self.torch_calls.append((rows, gradient))
        return gradient


class _FakeProperties:
    multi_processor_count = 2


def _fake_backward_kernels() -> _FakeBackwardKernels:
    return _FakeBackwardKernels()


def _fake_device_properties(device: object) -> _FakeProperties:
    del device
    return _FakeProperties()


def test_embedding_config_pprint() -> None:
    config = Embedding.Config(2, 4)
    assert_pprint_golden(test_file=__file__, name="embedding", config=config)


def test_embedding_bfb() -> None:
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="embedding",
        build_module=Embedding.Config(2, 4).make,
        build_input=lambda: torch.tensor([[0, 1, 0], [1, 0, 1]]),
        seed=0,
    )


def test_embedding():
    m = Embedding.Config(1000, 64).make()
    ids = torch.randint(0, 1000, (2, 8))
    assert m(ids).shape == (2, 8, 64)


def test_embedding_reset():
    m = Embedding.Config(1000, 64).make()
    m.reset_parameters()


def test_embedding_padding_idx():
    m = Embedding.Config(1000, 64, padding_idx=0).make()
    assert m(torch.zeros(1, dtype=torch.long)).abs().sum() == 0


def test_embedding_config_and_reset_dtype() -> None:
    config = Embedding.Config(8, 4, dtype=torch.float64, padding_idx=2)
    model = config.make()
    assert model.weight.dtype == torch.float64
    assert torch.equal(model.weight[2], torch.zeros(4, dtype=torch.float64))
    model.reset_parameters()
    assert torch.equal(model.weight[2], torch.zeros(4, dtype=torch.float64))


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


def test_the_table_realizes_the_spread_it_was_asked_for():
    """A table must not be drawn narrower than its own initializer states.

    Every initializer here divides by ``sqrt(depth + 1)`` and DEFAULTS that
    depth to 1, so a ``reset_parameters`` that simply omits it draws at 0.707
    of the request -- a real change to the model, and one no shape, name, or
    dtype assertion can see. ``depth`` therefore has to be forwarded, exactly
    as ``Linear`` and ``Conv`` forward theirs.
    """
    torch.manual_seed(0)
    m = Embedding.Config(4096, 256, init_weight=partial(normal, std=0.5)).make()
    assert abs(float(m.weight.detach().std()) / 0.5 - 1.0) < 0.02


def test_a_depth_scales_the_table_down():
    """The field is not decorative: a stated depth still scales.

    Nothing in this repo asks a lookup table for depth scaling -- a table has
    no residual branch -- but the field exists so the default is a CHOICE
    rather than an omission, and a choice has to be honored to be one.
    """
    torch.manual_seed(0)
    flat = Embedding.Config(4096, 256, init_weight=partial(normal, std=0.5)).make()
    torch.manual_seed(0)
    scaled = Embedding.Config(
        4096,
        256,
        depth_index=((3, 4),),
        init_weight=partial(normal, std=0.5),
    ).make()
    assert torch.allclose(scaled.weight.detach(), flat.weight.detach() / 2.0)


def test_embedding_traces_and_follows_its_input_device() -> None:
    config = Embedding.Config(8, 4)
    module = config.copy_tree().finalize().make()
    tokens = torch.randint(0, 8, (3,))
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, tokens)


def test_embedding_gathers_rows_at_the_lookup_dtype() -> None:
    config = Embedding.Config()
    config.channels_in = 5
    config.channels_out = 4
    config.lookup_dtype = torch.bfloat16
    module = config.make()
    assert module.weight.dtype == torch.float32
    assert module(torch.tensor([[0, 4, 2], [3, 1, 0]])).dtype == torch.bfloat16
    tokens = torch.randint(0, 5, (2, 3))
    assert cost(config, tokens).params == 5 * 4
    assert_forward_placed(module, tokens)


def test_a_multi_hot_embedding_is_as_wide_as_its_layout() -> None:
    config = _small_layout()
    assert config.observation_size == 3 * 4 + 2
    assert config.channels_concat == 3 * 2 + 2


def test_multi_hot_embedding_config_pprint() -> None:
    assert_pprint_golden(
        test_file=__file__,
        name="multi_hot_embedding",
        config=_small_layout(),
    )


def test_multi_hot_embedding_bfb() -> None:
    config = _small_layout()
    config.dtype = torch.float32
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="multi_hot_embedding",
        build_module=config.make,
        build_input=lambda: _draw_packed(config),
        seed=0,
    )


def test_a_multi_hot_embedding_sums_each_cells_rows_then_appends_scalars() -> None:
    config = _small_layout()
    embedding = config.make()
    rows = _draw_packed(config, batch=2)
    features = embedding(rows)
    assert features.shape == (2, config.channels_concat)
    assert features.dtype == torch.bfloat16
    ids = rows[:, :12].reshape(2, 3, 4).long() + torch.tensor(config.offsets)
    for row in range(2):
        for cell in range(3):
            total = torch.zeros(2)
            for field in range(4):
                total = total + embedding.weight[ids[row, cell, field]].float()
            assert torch.equal(features[row, 2 * cell : 2 * cell + 2], total.bfloat16())
    assert torch.equal(features[:, 6:], rows[:, 12:].bfloat16())


def test_a_multi_hot_backward_is_fixed_point_rounded_to_the_table_dtype() -> None:
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=2)
    grad = torch.randn(2, config.channels_concat).bfloat16()
    offsets, cells = list(config.offsets), config.num_cells
    result = multi_hot_backward(
        rows,
        grad,
        table.weight,
        table.offsets,
        field_offsets=offsets,
        num_cells=cells,
    )
    assert result.shape == (8, 2)
    assert result.dtype == torch.bfloat16
    # Every value is a multiple of 2^-24 rounded once to bf16, and the scalar
    # columns contribute nothing.
    zero = multi_hot_backward(
        rows,
        grad * 0,
        table.weight,
        table.offsets,
        field_offsets=offsets,
        num_cells=cells,
    )
    assert torch.equal(zero, torch.zeros(8, 2).bfloat16())
    ids = rows[:, :12].reshape(-1, 4).long() + torch.tensor(config.offsets)
    fixed = (grad[:, :6].float().reshape(-1, 2) * 2.0**24).round().to(torch.int64)
    total = torch.zeros(8, 2, dtype=torch.int64)
    for field in range(4):
        total.index_add_(0, ids[:, field], fixed)
    assert torch.equal(result, (total.double() * 2.0**-24).float().bfloat16())


def test_autograd_reaches_the_table_through_the_fixed_point_backward() -> None:
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=6).reshape(2, 3, -1)
    grad = torch.randn(2, 3, config.channels_concat).bfloat16()
    table(rows).backward(grad)
    assert table.weight.grad is not None
    assert torch.equal(
        table.weight.grad,
        multi_hot_backward(
            rows,
            grad,
            table.weight,
            table.offsets,
            field_offsets=list(config.offsets),
            num_cells=config.num_cells,
        ),
    )
    # The ids carry no gradient, even when asked for one.
    rows.requires_grad_()
    table(rows).backward(grad)
    assert rows.grad is None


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
        # On CUDA with a bf16 table, ``forward`` is the Triton path.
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


def _small_layout() -> MultiHotEmbedding.Config:
    """Return three cells of four fields, 2 lanes, and 2 scalars."""
    config = MultiHotEmbedding.Config()
    config.channels_in = 8
    config.channels_out = 2
    config.offsets = (0, 2, 4, 6)
    config.num_cells = 3
    config.num_scalars = 2
    config.dtype = torch.bfloat16
    return config


def _eight_field_layout() -> MultiHotEmbedding.Config:
    """Return eight fields, as the Triton backward unrolls them, at a production width."""
    config = MultiHotEmbedding.Config()
    config.channels_in = 154
    config.channels_out = 16
    config.offsets = (0, 64, 72, 74, 90, 106, 122, 138)
    config.num_cells = 99
    config.num_scalars = 51
    config.dtype = torch.bfloat16
    return config


def _draw_packed(
    config: MultiHotEmbedding.Config,
    *,
    batch: int = 2,
    time: int = 1,
) -> Tensor:
    """Draw packed rows, ``[batch, time, size]`` or ``[batch, size]``: ids, then scalars."""
    generator = torch.Generator().manual_seed(0)
    offsets = torch.tensor(config.offsets)
    widths = torch.diff(torch.cat((offsets, torch.tensor([config.channels_in]))))
    ids = torch.floor(
        torch.rand(
            batch,
            time,
            config.num_cells,
            len(config.offsets),
            generator=generator,
        )
        * widths,
    )
    scalars = torch.rand(batch, time, config.num_scalars, generator=generator)
    return torch.cat((ids.flatten(-2), scalars), dim=-1).squeeze(1)


def test_multi_hot_embedding_kernel_host_dispatch_with_fake_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _small_layout()
    embedding_module = config.make()
    rows = _draw_packed(config, batch=2, time=3).to("meta")
    embed_kernel = _FakeKernel()
    monkeypatch.setattr(embedding, "_embed_kernel", lambda: embed_kernel)
    features = multi_hot_forward_triton(
        rows,
        embedding_module.weight,
        embedding_module.offsets,
        config.num_cells,
    )
    assert features.shape == (2, 3, config.channels_concat)
    assert features.dtype == embedding_module.weight.dtype
    assert features.device == rows.device
    assert embed_kernel.grid == (6,)
    assert embed_kernel.args is not None
    observations, weight, offsets, output = embed_kernel.args[:4]
    assert isinstance(observations, Tensor)
    assert isinstance(output, Tensor)
    assert observations.shape == (6, config.observation_size)
    assert observations.device == rows.device
    assert weight is embedding_module.weight
    assert offsets is embedding_module.offsets
    assert output.shape == (6, config.channels_concat)
    assert output.dtype == features.dtype
    assert output.device == features.device
    assert len(embed_kernel.args) == 4
    assert embed_kernel.kwargs == {
        "num_cells": config.num_cells,
        "num_scalars": config.num_scalars,
        "num_fields": len(config.offsets),
        "width": config.channels_out,
        "width_block": 2,
        "cell_block": 4,
        "scalar_block": 2,
        "table_rows": config.channels_in,
        "num_warps": 4,
    }

    wide = _eight_field_layout()
    wide_embedding = wide.make()
    wide_rows = _draw_packed(wide, batch=2, time=3)
    kernels = _fake_backward_kernels()
    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_device_properties)
    gradient = torch.ones(
        2,
        3,
        wide.channels_concat,
        dtype=torch.bfloat16,
        device="meta",
    )
    result = multi_hot_backward_triton(
        wide_rows,
        gradient,
        wide_embedding.weight,
        wide_embedding.offsets,
        field_offsets=wide.offsets,
        num_cells=wide.num_cells,
    )
    assert result.shape == (wide.channels_in, wide.channels_out)
    assert result.dtype == wide_embedding.weight.dtype
    assert result.device == gradient.device
    accumulate = kernels.accumulate
    assert accumulate.grid == (4,)
    assert accumulate.args is not None
    assert isinstance(accumulate.args[0], tuple)
    assert isinstance(accumulate.args[0][0], Tensor)
    assert isinstance(accumulate.args[0][1], Tensor)
    assert isinstance(accumulate.args[0][2], Tensor)
    assert isinstance(accumulate.args[0][3], Tensor)
    observations = accumulate.args[0][0]
    grad = accumulate.args[0][1]
    offsets = accumulate.args[0][2]
    partials = accumulate.args[0][3]
    assert observations.shape == (6, wide.observation_size)
    assert observations.device == wide_rows.device
    assert grad.shape == (6, wide.channels_concat)
    assert grad.device == torch.device("meta")
    assert offsets is wide_embedding.offsets
    assert partials.shape == (4, wide.channels_in * wide.channels_out)
    assert partials.dtype == torch.int64
    assert partials.device == torch.device("meta")
    assert len(accumulate.args) == 1
    assert accumulate.kwargs == {
        "pairs": 594,
        "tiles": 5,
        "observation_size": wide.observation_size,
        "feature_size": wide.channels_concat,
        "table_rows": 154,
        "num_cells": 99,
        "width": 16,
        "tile": 128,
        "vocab_first": 64,
        "vocab_rest": 16,
        "num_warps": 4,
    }
    decode = kernels.decode
    assert decode.grid == ((2464 + 127) // 128,)
    assert decode.args is not None
    assert isinstance(decode.args[1], Tensor)
    assert decode.args[1].shape == (154, 16)
    assert isinstance(decode.args[0], Tensor)
    assert decode.args[0].shape == (4, 2464)
    assert len(decode.args) == 2
    assert decode.kwargs == {
        "programs": 4,
        "entries": 2464,
        "stride": 2464,
        "program_block": 64,
        "block": 128,
        "num_warps": 4,
    }


def test_multi_hot_backward_triton_uses_vocab_bounds_and_exact_program_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 31
    config.channels_out = 16
    config.offsets = (0, 2, 4, 6, 8, 10, 12, 14)
    config.num_cells = 2
    config.num_scalars = 1
    config.dtype = torch.bfloat16
    module = config.make()
    kernels = _fake_backward_kernels()
    property_devices: list[torch.device] = []

    def properties(device: torch.device) -> _FakeProperties:
        property_devices.append(device)
        return _FakeProperties()

    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    rows = torch.empty(2, 3, config.observation_size, device="meta")
    gradients = torch.empty(2, 3, config.channels_concat, device="meta")

    result = multi_hot_backward_triton(
        rows,
        gradients,
        module.weight,
        module.offsets,
        field_offsets=config.offsets,
        num_cells=config.num_cells,
    )

    accumulate = kernels.accumulate
    assert result.shape == module.weight.shape
    assert result.dtype == module.weight.dtype
    assert module.weight.device != gradients.device
    assert result.device == gradients.device
    assert accumulate.grid == (4,)
    assert accumulate.args is not None
    assert isinstance(accumulate.args[0], tuple)
    assert isinstance(accumulate.args[0][0], Tensor)
    assert isinstance(accumulate.args[0][1], Tensor)
    assert isinstance(accumulate.args[0][2], Tensor)
    assert isinstance(accumulate.args[0][3], Tensor)
    observations = accumulate.args[0][0]
    grad = accumulate.args[0][1]
    offsets = accumulate.args[0][2]
    partials = accumulate.args[0][3]
    assert observations.shape == (6, config.observation_size)
    assert observations.device == rows.device
    assert grad.shape == (6, config.channels_concat)
    assert grad.device == gradients.device
    assert offsets is module.offsets
    assert partials.shape == (4, module.weight.numel())
    assert partials.dtype == torch.int64
    assert partials.device == gradients.device
    assert property_devices == [gradients.device]
    assert len(accumulate.args) == 1
    assert accumulate.kwargs == {
        "pairs": 12,
        "tiles": 1,
        "observation_size": config.observation_size,
        "feature_size": config.channels_concat,
        "table_rows": 31,
        "num_cells": 2,
        "width": 16,
        "tile": 128,
        "vocab_first": 16,
        "vocab_rest": 32,
        "num_warps": 4,
    }


@pytest.mark.parametrize(
    ("pairs", "programs"),
    [(4 * (2**31 // 128) + 2, 5), (66_600_000, 4)],
)
def test_multi_hot_backward_triton_program_count_ceil_division(
    monkeypatch: pytest.MonkeyPatch,
    pairs: int,
    programs: int,
) -> None:
    config = _eight_field_layout()
    config.num_cells = 2
    module = config.make()
    kernels = _fake_backward_kernels()
    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_device_properties)
    rows = torch.empty(pairs // 2, config.observation_size, device="meta")
    gradients = torch.empty(pairs // 2, config.channels_concat, device="meta")

    multi_hot_backward_triton(
        rows,
        gradients,
        module.weight,
        module.offsets,
        field_offsets=config.offsets,
        num_cells=config.num_cells,
    )

    assert kernels.accumulate.grid == (programs,)
    assert kernels.accumulate.kwargs is not None
    assert kernels.accumulate.kwargs["pairs"] == pairs
    assert kernels.accumulate.kwargs["tiles"] == (pairs + 127) // 128


def test_kernels_are_jitted_once_from_their_bodies() -> None:
    embed = embedding._embed_kernel()
    backward = embedding._backward_kernels()
    assert embedding._embed_kernel() is embed
    assert embedding._backward_kernels() is backward
    assert "def _embed_triton(" in embed.src
    assert "def _embed_backward_triton(" in backward.accumulate.src
    assert "def _embed_decode_triton(" in backward.decode.src


def test_multi_hot_embedding_traces() -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 9
    config.channels_out = 2
    config.offsets = (0, 2, 5)
    config.num_cells = 4
    config.num_scalars = 5
    config.dtype = torch.bfloat16
    rows = _draw_packed(config, batch=7, time=6)
    assert cost(config, rows).params == 9 * 2


def test_multi_hot_ops_compute_the_direct_path_on_real_tensors() -> None:
    """Called on real tensors, the ops return what the direct functions return."""
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=2)
    grad = torch.randn(2, config.channels_concat).bfloat16()
    offsets, cells = list(config.offsets), config.num_cells
    assert torch.equal(
        embedding._multi_hot_forward_op(
            rows,
            table.weight,
            table.offsets,
            offsets,
            cells,
        ),
        multi_hot_forward_torch(rows, table.weight, table.offsets, cells),
    )
    assert torch.equal(
        embedding._multi_hot_backward_op(
            rows,
            grad,
            table.weight,
            table.offsets,
            field_offsets=offsets,
            num_cells=cells,
        ),
        multi_hot_backward_torch(
            rows,
            grad,
            table.weight,
            table.offsets,
            field_offsets=offsets,
            num_cells=cells,
        ),
    )


@pytest.mark.gpu_triton
def test_multi_hot_embedding_traces_its_triton_path_on_cuda() -> None:
    """A trace runs the ops' fakes; a Triton launch would receive fake tensors."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _eight_field_layout()
    rows = _draw_packed(config, batch=3, time=2).cuda()
    assert cost(config, rows).params == config.channels_in * config.channels_out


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


def test_multi_hot_materialization_rebuilds_offsets() -> None:
    config = _small_layout()
    model = config.make().to("meta")
    model.to_empty(device="cpu")
    model.offsets.fill_(-1)
    model.reset_parameters()
    assert torch.equal(model.offsets, torch.tensor(config.offsets))


@pytest.mark.parametrize("offsets", [(), (3, 1), (0, 2, 2), (0, 8), (0, 2, 8), (-1, 2)])
def test_multi_hot_invalid_field_offsets_rejected(offsets: tuple[int, ...]) -> None:
    config = _small_layout()
    config.offsets = offsets
    with pytest.raises(
        ValueError,
        match=r"^offsets must start at 0, increase strictly, and stay below "
        r"channels_in\.$",
    ):
        config.make()


def test_multi_hot_reset_builds_offsets_on_the_table_device() -> None:
    model = _small_layout().make().to("meta")
    model.reset_parameters()
    assert model.offsets.device.type == "meta"


def test_embedding_keeps_shard_and_requested_meta_device() -> None:
    model = Embedding.Config(
        3,
        2,
        device="meta",
        shard="vocab",
        init_weight=lambda _weight: None,
    ).make()
    assert model.shard == "vocab"
    assert model.weight.device == torch.device("meta")


def test_multi_hot_offsets_are_nonpersistent_buffers() -> None:
    model = _small_layout().make()
    assert torch.equal(model.offsets, torch.tensor((0, 2, 4, 6)))
    assert "offsets" not in model.state_dict()


def test_multi_hot_backward_dispatch_checks_every_triton_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = (
        (False, torch.bfloat16, 8, 16),
        (True, torch.float32, 8, 16),
        (True, torch.bfloat16, 7, 16),
        (True, torch.bfloat16, 9, 16),
        (True, torch.bfloat16, 8, 8),
        (True, torch.bfloat16, 8, 16),
        (True, torch.bfloat16, 8, 24),
    )

    for cuda, dtype, fields, width in cases:
        config = MultiHotEmbedding.Config()
        config.channels_in = fields
        config.channels_out = width
        config.offsets = tuple(range(fields))
        config.num_cells = 2
        config.dtype = dtype
        model = config.make()
        input = torch.zeros(2, config.observation_size)
        if cuda:
            input = _CudaInput(input)
        grad = torch.zeros(2, config.channels_concat)
        dispatch = _BackwardDispatch()
        monkeypatch.setattr(embedding, "multi_hot_backward_triton", dispatch.triton)
        monkeypatch.setattr(embedding, "multi_hot_backward_torch", dispatch.torch)

        result = multi_hot_backward(
            input,
            grad,
            model.weight,
            model.offsets,
            field_offsets=list(config.offsets),
            num_cells=config.num_cells,
        )

        should_use_triton = (
            cuda and dtype == torch.bfloat16 and fields == 8 and width == 16
        )
        assert result is grad
        assert len(dispatch.triton_calls) == should_use_triton
        assert len(dispatch.torch_calls) == (not should_use_triton)
        if should_use_triton:
            assert dispatch.triton_calls == [(input, grad)]
        else:
            assert dispatch.torch_calls == [(input, grad)]


def test_multi_hot_backward_torch_allocates_on_input_device() -> None:
    config = _small_layout()
    model = config.make()
    input = torch.empty(2, config.observation_size, device="meta")
    grad = torch.empty(2, config.channels_concat, device="meta")
    assert (
        multi_hot_backward_torch(
            input,
            grad,
            model.weight,
            model.offsets,
            field_offsets=config.offsets,
            num_cells=config.num_cells,
        ).device
        == input.device
    )


def test_multi_hot_backward_triton_uses_second_field_vocab_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 80
    config.channels_out = 16
    config.offsets = (0, 2, 66, 68, 70, 72, 74, 76)
    config.num_cells = 2
    config.dtype = torch.bfloat16
    model = config.make()
    kernels = _fake_backward_kernels()
    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_device_properties)
    rows = torch.empty(2, config.observation_size, device="meta")
    grad = torch.empty(2, config.channels_concat, device="meta")

    multi_hot_backward_triton(
        rows,
        grad,
        model.weight,
        model.offsets,
        field_offsets=config.offsets,
        num_cells=2,
    )

    assert kernels.accumulate.kwargs is not None
    assert kernels.accumulate.kwargs["vocab_rest"] == 64


def test_multi_hot_backward_triton_floors_small_vocab_tiles_at_sixteen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 46
    config.channels_out = 16
    config.offsets = (0, 32, 34, 36, 38, 40, 42, 44)
    config.num_cells = 2
    config.dtype = torch.bfloat16
    model = config.make()
    kernels = _fake_backward_kernels()
    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_device_properties)
    rows = torch.empty(2, config.observation_size, device="meta")
    grad = torch.empty(2, config.channels_concat, device="meta")

    multi_hot_backward_triton(
        rows,
        grad,
        model.weight,
        model.offsets,
        field_offsets=config.offsets,
        num_cells=2,
    )

    assert kernels.accumulate.kwargs is not None
    assert kernels.accumulate.kwargs["vocab_rest"] == 16


def test_multi_hot_forward_torch_sums_all_fields_with_multiple_leading_axes() -> None:
    config = _small_layout()
    model = config.make()
    with torch.no_grad():
        model.weight.copy_(torch.arange(16).reshape(8, 2).bfloat16())
    rows = _draw_packed(config, batch=2, time=3)
    features = multi_hot_forward_torch(rows, model.weight, model.offsets, 3)
    # MultiHotEmbedding packs three cells and four fields by contract.
    ids = rows[..., :12].reshape(2, 3, 3, 4).long() + model.offsets
    embedded = model.weight[ids].float()
    expected_cells = embedded[..., 0, :] + embedded[..., 1, :]
    expected_cells = expected_cells + embedded[..., 2, :] + embedded[..., 3, :]
    expected = torch.cat(
        (expected_cells.bfloat16().flatten(-2), rows[..., 12:].bfloat16()),
        dim=-1,
    )
    assert torch.equal(features, expected)


def test_multi_hot_reset_parameters_passes_empty_depth_index() -> None:
    seen: list[tuple[tuple[int, ...], ...]] = []
    config = _small_layout()

    def init_weight(
        weight: Tensor,
        *,
        depth_index: tuple[tuple[int, ...], ...] = ((1,),),
    ) -> None:
        del weight
        seen.append(depth_index)

    config.init_weight = init_weight
    model = config.make()
    model.reset_parameters()
    assert seen == [(), ()]


class _CudaInput(Tensor):
    """CPU storage with the CUDA flag set for dispatch-guard unit tests."""

    is_cuda = True


@pytest.mark.parametrize(
    ("cuda", "dtype", "expect_triton"),
    [
        (True, torch.bfloat16, True),
        (True, torch.float32, False),
        (False, torch.bfloat16, False),
    ],
)
def test_multi_hot_forward_launches_triton_only_for_a_cuda_bf16_table(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    dtype: torch.dtype,
    expect_triton: bool,
) -> None:
    config = _small_layout()
    config.dtype = dtype
    module = config.make()
    plain = _draw_packed(config, batch=2)
    rows = _CudaInput(plain) if cuda else plain
    launched: list[Tensor] = []

    def forward_triton(input: Tensor, *layout: object) -> Tensor:
        del layout
        launched.append(input)
        return multi_hot_forward_torch(
            input,
            module.weight,
            module.offsets,
            config.num_cells,
        )

    monkeypatch.setattr(embedding, "multi_hot_forward_triton", forward_triton)

    features = module(rows)

    assert len(launched) == int(expect_triton)
    assert torch.equal(
        features,
        multi_hot_forward_torch(plain, module.weight, module.offsets, config.num_cells),
    )


def test_multi_hot_backward_dispatch_uses_triton_for_eight_fields_at_width_sixteen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _mutation_layout(offsets=tuple(range(8)), width=16, rows=16)
    input = _CudaInput(torch.zeros(2, module.num_cells * 8))
    grad = torch.zeros(2, module.num_cells * 16)
    dispatch = _BackwardDispatch()
    monkeypatch.setattr(embedding, "multi_hot_backward_triton", dispatch.triton)
    monkeypatch.setattr(embedding, "multi_hot_backward_torch", dispatch.torch)

    assert (
        multi_hot_backward(
            input,
            grad,
            module.weight,
            module.offsets,
            field_offsets=list(module.field_offsets),
            num_cells=module.num_cells,
        )
        is grad
    )
    assert dispatch.triton_calls == [(input, grad)]
    assert dispatch.torch_calls == []


@pytest.mark.parametrize(
    ("cuda", "dtype", "fields", "width"),
    [
        (False, torch.bfloat16, 8, 16),
        (True, torch.float32, 8, 16),
        (True, torch.bfloat16, 7, 16),
        (True, torch.bfloat16, 9, 16),
        (True, torch.bfloat16, 8, 8),
        (True, torch.bfloat16, 8, 24),
    ],
)
def test_multi_hot_backward_dispatch_uses_torch_outside_triton_layout(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    dtype: torch.dtype,
    fields: int,
    width: int,
) -> None:
    module = _mutation_layout(
        offsets=tuple(range(fields)),
        width=width,
        rows=fields,
        dtype=dtype,
    )
    input = torch.zeros(2, module.num_cells * fields)
    if cuda:
        input = _CudaInput(input)
    grad = torch.zeros(2, module.num_cells * width)
    dispatch = _BackwardDispatch()
    monkeypatch.setattr(embedding, "multi_hot_backward_triton", dispatch.triton)
    monkeypatch.setattr(embedding, "multi_hot_backward_torch", dispatch.torch)

    assert (
        multi_hot_backward(
            input,
            grad,
            module.weight,
            module.offsets,
            field_offsets=list(module.field_offsets),
            num_cells=module.num_cells,
        )
        is grad
    )
    assert dispatch.triton_calls == []
    assert dispatch.torch_calls == [(input, grad)]


def test_multi_hot_offsets_move_with_module_but_stay_out_of_state_dict() -> None:
    module = _mutation_layout(offsets=tuple(range(8)), width=16, rows=16).to(
        device="meta",
        dtype=torch.float64,
    )
    assert module.offsets.device.type == "meta"
    assert module.offsets.dtype == torch.int64
    assert module.weight.dtype == torch.float64
    assert "offsets" not in module.state_dict()


def test_multi_hot_backward_torch_allocates_on_meta_input_device() -> None:
    module = _mutation_layout(offsets=(0, 2), width=2, rows=4).to("meta")
    # The torch backward accepts arbitrary leading rows; only device is under test.
    rows = torch.empty(2, 3, device="meta")
    gradients = torch.empty(2, 3, device="meta")
    assert (
        multi_hot_backward_torch(
            rows,
            gradients,
            module.weight,
            module.offsets,
            field_offsets=module.field_offsets,
            num_cells=module.num_cells,
        ).device.type
        == "meta"
    )


def test_multi_hot_forward_torch_sums_all_fields_and_preserves_scalars() -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 8
    config.channels_out = 2
    config.offsets = (0, 2, 4, 6)
    config.num_cells = 2
    config.num_scalars = 2
    model = config.make()
    with torch.no_grad():
        model.weight.copy_(torch.arange(16).reshape(8, 2).bfloat16())
    rows = torch.zeros(2, 3, config.observation_size)
    rows[..., -2] = 0.5
    rows[..., -1] = 0.25
    expected_row = torch.tensor([24, 28, 24, 28, 0.5, 0.25], dtype=torch.bfloat16)
    expected = expected_row.expand(2, 3, config.channels_concat)
    assert torch.equal(
        multi_hot_forward_torch(rows, model.weight, model.offsets, config.num_cells),
        expected,
    )


def test_multi_hot_forward_triton_preserves_leading_input_dimensions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 4
    config.channels_out = 4
    config.offsets = (0, 2)
    config.num_cells = 1
    config.num_scalars = 2
    config.dtype = torch.bfloat16
    model = config.make()
    kernel = _FakeKernel()
    monkeypatch.setattr(embedding, "_embed_kernel", lambda: kernel)
    rows = torch.empty(3, 5, config.observation_size, device="meta")

    features = multi_hot_forward_triton(rows, model.weight, model.offsets, 1)
    assert features.shape == (3, 5, config.channels_concat)


def test_multi_hot_backward_triton_uses_every_nonfirst_field_vocab_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MultiHotEmbedding.Config()
    config.channels_in = 80
    config.channels_out = 16
    config.offsets = (0, 2, 66, 68, 70, 72, 74, 76)
    config.num_cells = 1
    config.dtype = torch.bfloat16
    model = config.make()
    kernels = _FakeBackwardKernels()
    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_device_properties)
    rows = torch.empty(2, config.observation_size, device="meta")
    gradients = torch.empty(2, config.channels_concat, device="meta")

    multi_hot_backward_triton(
        rows,
        gradients,
        model.weight,
        model.offsets,
        field_offsets=config.offsets,
        num_cells=1,
    )

    assert kernels.accumulate.kwargs is not None
    assert kernels.accumulate.kwargs["vocab_rest"] == 64


def _mutation_layout(
    *,
    offsets: tuple[int, ...],
    width: int,
    rows: int,
    dtype: torch.dtype = torch.bfloat16,
) -> MultiHotEmbedding:
    config = MultiHotEmbedding.Config()
    config.channels_in = rows
    config.channels_out = width
    config.offsets = offsets
    config.num_cells = 2
    config.dtype = dtype
    return config.make()


def _launch_backward_mutation_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    offsets: tuple[int, ...],
    rows: int,
) -> tuple[_FakeKernel, Tensor, Tensor]:
    # The launch reads only metadata; a real 2^25-row table took 4.5s to draw.
    with torch.device("meta"):
        module = _mutation_layout(
            offsets=offsets,
            width=16,
            rows=max(rows, offsets[-1] + 1),
        )
    kernels = _FakeBackwardKernels()
    devices: list[torch.device] = []

    def properties(device: torch.device) -> _FakeProperties:
        devices.append(device)
        return _FakeProperties()

    monkeypatch.setattr(embedding, "_backward_kernels", lambda: kernels)
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    input = torch.empty(3, rows // 3, module.num_cells * len(offsets), device="meta")
    grad = torch.empty(
        3,
        rows // 3,
        module.num_cells * module.weight.shape[1],
        device="meta",
    )
    result = multi_hot_backward_triton(
        input,
        grad,
        module.weight,
        module.offsets,
        field_offsets=module.field_offsets,
        num_cells=module.num_cells,
    )

    assert result.shape == module.weight.shape
    assert result.dtype == module.weight.dtype
    assert kernels.accumulate.args is not None
    assert isinstance(kernels.accumulate.args[0], tuple)
    assert isinstance(kernels.accumulate.args[0][0], Tensor)
    assert isinstance(kernels.accumulate.args[0][1], Tensor)
    assert isinstance(kernels.accumulate.args[0][2], Tensor)
    assert isinstance(kernels.accumulate.args[0][3], Tensor)
    observations = kernels.accumulate.args[0][0]
    gradient = kernels.accumulate.args[0][1]
    used_offsets = kernels.accumulate.args[0][2]
    partials = kernels.accumulate.args[0][3]
    assert observations.shape == (rows, input.shape[-1])
    assert observations.device == input.device
    assert gradient.shape == (rows, grad.shape[-1])
    assert gradient.device == grad.device
    assert used_offsets is module.offsets
    assert kernels.accumulate.grid is not None
    assert partials.shape == (kernels.accumulate.grid[0], module.weight.numel())
    assert partials.dtype is torch.int64
    assert partials.device == grad.device
    assert devices == [grad.device]
    assert kernels.accumulate.kwargs is not None
    assert kernels.accumulate.kwargs["pairs"] == rows * module.num_cells
    assert kernels.accumulate.kwargs["tiles"] == (rows * module.num_cells + 127) // 128
    assert kernels.accumulate.kwargs["num_cells"] == module.num_cells
    assert kernels.accumulate.kwargs["width"] == module.weight.shape[1]
    assert kernels.accumulate.kwargs["tile"] == 128
    assert kernels.accumulate.kwargs["num_warps"] == 4
    return kernels.accumulate, input, grad


def test_multi_hot_backward_triton_reshapes_rank_three_inputs_and_clamps_vocab_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small, _, _ = _launch_backward_mutation_case(
        monkeypatch,
        offsets=(0, 2, 4, 6, 8, 10, 12, 14),
        rows=6,
    )
    assert small.grid == (4,)
    assert small.kwargs is not None
    assert small.kwargs["vocab_first"] == 16
    assert small.kwargs["vocab_rest"] == 16

    larger_second_field, _, _ = _launch_backward_mutation_case(
        monkeypatch,
        offsets=(0, 2, 19, 21, 23, 25, 27, 29),
        rows=6,
    )
    assert larger_second_field.kwargs is not None
    assert larger_second_field.kwargs["vocab_first"] == 16
    assert larger_second_field.kwargs["vocab_rest"] == 32


@pytest.mark.parametrize(
    ("pairs", "programs"),
    [(4 * (2**31 // 128) + 2, 5), (66_600_000, 4)],
)
def test_multi_hot_backward_triton_program_count_uses_signed_ceil_division(
    monkeypatch: pytest.MonkeyPatch,
    pairs: int,
    programs: int,
) -> None:
    rows = pairs // 2
    assert rows * 2 == pairs
    accumulate, _, _ = _launch_backward_mutation_case(
        monkeypatch,
        offsets=(0, 2, 4, 6, 8, 10, 12, 14),
        rows=rows,
    )
    assert accumulate.grid == (programs,)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
