"""Tests for embedding module."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Final, override

from configgle import InlineConfig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensorMode

import pytest
import torch

from priml.cost import cost
from priml.model import embedding, multi_hot_kernel
from priml.model.embedding import (
    Embedding,
    MultiHotEmbedding,
    multi_hot_backward,
    multi_hot_backward_torch,
    multi_hot_forward_torch,
)
from priml.model.init import normal
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden
from priml.testing.triton_interpreter import triton_interpreter


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_embedding_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="embedding",
        config=Embedding.Config(2, 4),
    )


def test_embedding_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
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
    module = config.make()
    tokens = torch.randint(0, 8, (3,))
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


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


def test_a_multi_hot_embedding_is_as_wide_as_its_layout() -> None:
    config = _small_layout()
    assert config.observation_size == 3 * 4 + 2
    assert config.channels_concat == 3 * 2 + 2


def test_multi_hot_embedding_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="multi_hot_embedding",
        config=_small_layout(),
    )


def test_multi_hot_embedding_bfb(regenerate_b4b: bool) -> None:
    config = _small_layout()
    config.dtype = torch.float32
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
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
    rows.requires_grad_()
    table(rows).backward(grad)
    assert rows.grad is None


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


def test_the_multi_hot_ops_cost_what_the_torch_path_traces() -> None:
    """Traced through the ops, both passes count as the gather-and-sum fallback."""
    config = _small_layout()
    rows = _draw_packed(config, batch=2)
    via_ops = cost(config, rows)
    traced_torch = cost(InlineConfig(_TorchMultiHot, config), rows)
    for phase in ("primal", "adjoint"):
        for kernel in ("elementwise", "selection", "copy"):
            assert via_ops["flops", phase, kernel].sum() == (
                traced_torch["flops", phase, kernel].sum()
            ), (phase, kernel)
    assert via_ops["flops", "primal", "elementwise"].sum() > 0
    assert via_ops["flops", "adjoint", "elementwise"].sum() > 0


class _TorchMultiHot(nn.Module):
    """The multi-hot lookup computed by the torch fallback alone."""

    def __init__(self, table: MultiHotEmbedding) -> None:
        super().__init__()
        self.table = table
        self.field_offsets = list(table.field_offsets)
        self.num_cells = table.num_cells

    @override
    def forward(self, rows: Tensor) -> Tensor:
        return _TorchMultiHotFunction.apply(
            rows,
            self.table.weight,
            self.table.offsets,
            self.field_offsets,
            self.num_cells,
        )


def _torch_lookup_backward(
    ctx: embedding._LookupContext,
    /,
    *grad_outputs: Tensor,
) -> tuple[None, Tensor, None, None, None]:
    (grad,) = grad_outputs
    rows, weight, offsets = ctx.saved_tensors
    return (
        None,
        multi_hot_backward_torch(
            rows,
            grad,
            weight,
            offsets,
            field_offsets=ctx.field_offsets,
            num_cells=ctx.num_cells,
        ),
        None,
        None,
        None,
    )


class _TorchMultiHotFunction(torch.autograd.Function):
    @staticmethod
    @override
    def forward(
        ctx: embedding._LookupContext,
        rows: Tensor,
        weight: Tensor,
        offsets: Tensor,
        field_offsets: list[int],
        num_cells: int,
    ) -> Tensor:
        ctx.save_for_backward(rows, weight, offsets)
        ctx.field_offsets = field_offsets
        ctx.num_cells = num_cells
        return multi_hot_forward_torch(rows, weight, offsets, num_cells)

    # Torch declares ``backward`` a staticmethod, and an override must stay one.
    backward = staticmethod(_torch_lookup_backward)


def test_multi_hot_ops_compute_the_direct_path_on_real_tensors() -> None:
    """Called on real tensors, the ops return what the direct functions return."""
    config = _small_layout()
    table = config.make()
    rows = _draw_packed(config, batch=2)
    grad = torch.randn(2, config.channels_concat).bfloat16()
    offsets, cells = list(config.offsets), config.num_cells
    assert torch.equal(
        embedding._multi_hot_forward_op(rows, table.weight, table.offsets, cells),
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


def test_multi_hot_backward_fake_allocates_a_table_shaped_gradient() -> None:
    config = _small_layout()
    table = config.make()
    with FakeTensorMode(allow_non_fake_inputs=True):
        gradient = embedding._multi_hot_backward_op(
            torch.empty(2, config.observation_size),
            torch.empty(2, config.channels_concat, dtype=torch.float64),
            table.weight,
            table.offsets,
            field_offsets=list(config.offsets),
            num_cells=config.num_cells,
        )
    assert gradient.shape == table.weight.shape
    assert gradient.dtype == table.weight.dtype


@pytest.mark.gpu_triton
def test_multi_hot_embedding_traces_its_triton_path_on_cuda() -> None:
    """A trace runs the ops' fakes; a Triton launch would receive fake tensors."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = _eight_field_layout()
    rows = _draw_packed(config, batch=3, time=2).cuda()
    assert cost(config, rows).params == config.channels_in * config.channels_out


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


def test_the_multi_hot_forward_kernel_matches_the_torch_path_under_the_interpreter() -> (
    None
):
    """Triton's CPU interpreter runs the launcher and kernel the dispatch chose."""
    config = _small_layout()
    module = config.make()
    plain = _draw_packed(config, batch=2, time=3)
    with triton_interpreter(multi_hot_kernel._embed_kernel):
        features = module(_CudaInput(plain))
    assert torch.equal(
        features.as_subclass(Tensor),
        multi_hot_forward_torch(plain, module.weight, module.offsets, config.num_cells),
    )


def test_the_multi_hot_backward_kernels_match_the_torch_path_under_the_interpreter() -> (
    None
):
    """Triton's CPU interpreter runs the backward the dispatch chose, to the bit."""
    config = _eight_field_layout()
    module = config.make()
    plain = _draw_packed(config, batch=2)
    grad = torch.randn(
        2,
        config.channels_concat,
        generator=torch.Generator().manual_seed(1),
    ).bfloat16()
    with triton_interpreter(
        multi_hot_kernel._embed_kernel,
        multi_hot_kernel._backward_kernels,
    ):
        module(_CudaInput(plain)).backward(grad)
    assert module.weight.grad is not None
    assert torch.equal(
        module.weight.grad.as_subclass(Tensor),
        multi_hot_backward_torch(
            plain,
            grad,
            module.weight,
            module.offsets,
            field_offsets=config.offsets,
            num_cells=config.num_cells,
        ),
    )


def test_multi_hot_offsets_move_with_module_but_stay_out_of_state_dict() -> None:
    module = _mutation_layout(offsets=tuple(range(8)), width=16, rows=16).to(
        device="meta",
        dtype=torch.float64,
    )
    assert module.offsets.device.type == "meta"
    assert module.offsets.dtype == torch.int64
    assert module.weight.dtype == torch.float64
    assert "offsets" not in module.state_dict()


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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
