"""Tests for NanoChat causal n-gram embeddings and fused value mixing."""

from __future__ import annotations

from functools import partial
from typing import cast

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.nanochat import ngram
from priml.baselines.nanochat.ngram import (
    HashedNgramTables,
    NgramEmbedding,
    clear_marked_sinks,
    ngram_mix,
)
from priml.cost import cost
from priml.model.embedding import Embedding
from priml.model.narrow_embedding import NarrowEmbedding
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


def test_ngram_embedding_zeros_incomplete_prefix_and_receives_gradients() -> None:
    config = NgramEmbedding.Config()
    config.channels_in = 13
    config.channels_out = 2
    config.multipliers = (1, 3, 5)
    config.scale = 0.25
    built = config.make()
    assert isinstance(built.inner, Embedding)
    with torch.no_grad():
        built.inner.weight.copy_(torch.arange(26).reshape(13, 2))

    tokens = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1], [2, 4, 1, 3]])
    output = built(tokens)
    expected = torch.zeros(3, 4, 2)
    for position in range(2, 4):
        for row in range(3):
            bucket = (
                sum(
                    int(tokens[row, position - lag]) * multiplier
                    for lag, multiplier in enumerate(config.multipliers)
                )
                % config.channels_in
            )
            expected[row, position] = torch.tensor([2 * bucket, 2 * bucket + 1]) * 0.25
    assert torch.equal(output, expected)
    output.sum().backward()
    assert isinstance(built.inner.weight.grad, Tensor)
    assert torch.count_nonzero(built.inner.weight.grad) > 0


def test_hash_indices_preserve_prefix_and_coefficient_order() -> None:
    config = HashedNgramTables.Config()
    config.channels_out = 4
    config.num_embeddings = 17
    config.hash_multipliers = ((3, 5, 7), (11, 13, 17))
    table = config.make()
    tokens = torch.tensor([[1, 2, 3, 4]])
    indices = table.indices(tokens)
    first = ((1 * 3) ^ (1 * 5) ^ (1 * 7)) % 17
    second = ((2 * 3) ^ (1 * 5) ^ (2 * 7)) % 17
    assert indices[0][0, :2].tolist() == [first, second]
    assert all(
        torch.equal(full[:, :3], prefix)
        for full, prefix in zip(indices, table.indices(tokens[:, :3]), strict=True)
    )


def test_hashed_tables_place_their_tensors_and_trace() -> None:
    config = HashedNgramTables.Config()
    config.channels_out = 4
    config.num_embeddings = 17
    config.hash_multipliers = ((3, 5, 7), (11, 13, 17))
    config = config.finalize()
    tokens = torch.randint(0, 17, (2, 5))
    assert cost(config, tokens).params == 2 * 17 * 2


def test_ngram_embedding_places_its_tensors_and_traces() -> None:
    config = NgramEmbedding.Config()
    config.channels_in = 13
    config.channels_out = 4
    config.multipliers = (1, 3, 5)
    config.scale = 0.25
    context = NgramEmbedding.Config()
    context.channels_in = 7
    config.contexts = {"context": context}
    config = config.finalize()
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    tokens = torch.randint(0, 7, (2, 4))
    assert cost(config, tokens).params == params


def test_ngram_finalize_gives_each_context_its_width_and_dtype() -> None:
    config = NgramEmbedding.Config()
    config.channels_in = 13
    config.channels_out = 2
    config.dtype = torch.bfloat16
    context = NarrowEmbedding.Config()
    context.channels_in = 7
    config.contexts = {"previous": context}
    config.finalize()
    assert context.channels_out == 2
    assert context.dtype == torch.bfloat16


def test_hashed_tables_finalize_sizes_and_draws_one_table_per_hash() -> None:
    """The default single hash spans the value width, drawn at variance 1 / width.

    Uniform on ``[-b, b]`` has variance ``b**2 / 3``.
    """
    config = HashedNgramTables.Config()
    config.channels_out = 12
    config.num_embeddings = 7
    config.finalize()
    assert (config.table.channels_in, config.table.channels_out) == (7, 12)
    draw = config.table.init_weight
    assert isinstance(draw, partial)
    assert draw.func is nn.init.uniform_
    assert draw.keywords == {"a": -0.5, "b": 0.5}


def test_table_initialization_transform_preserves_rng_draws() -> None:
    config = HashedNgramTables.Config()
    config.channels_out = 4
    config.num_embeddings = 7
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = config.make()
        expected_rng = torch.get_rng_state()
        config.init_after = nn.init.zeros_
        torch.manual_seed(42)
        candidate = config.make()
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert torch.count_nonzero(reference.tables[0].weight) > 0
        assert torch.count_nonzero(candidate.tables[0].weight) == 0
        with torch.no_grad():
            candidate.tables[0].weight.fill_(1)
        candidate.reset_parameters()
        assert torch.count_nonzero(candidate.tables[0].weight) == 0


def test_gradient_buffers_follow_placement_without_narrowing() -> None:
    """Eager placement moves non-persistent sinks without quantizing their values."""
    tables = HashedNgramTables.Config(channels_out=4, num_embeddings=7).make()
    tables.prepare_gradient_sinks(dirty_bitmaps=True)
    tables.gradient_sinks[0].fill_(1.001)
    expected = tables.gradient_sinks[0].clone()
    tables.to(dtype=torch.bfloat16)
    assert tables.tables[0].weight.dtype == torch.bfloat16
    assert tables.gradient_sinks[0].dtype == torch.float32
    assert torch.equal(tables.gradient_sinks[0], expected)
    tables.to("meta")
    assert tables.gradient_sinks[0].device.type == "meta"
    assert tables.gradient_bitmaps[0].device.type == "meta"
    tables.to_empty(device="cpu")
    tables.prepare_gradient_sinks(dirty_bitmaps=True)
    assert tables.gradient_sinks[0].device.type == "cpu"
    assert tables.gradient_sinks[0].dtype == torch.float32
    assert tables.gradient_bitmaps[0].dtype == torch.uint8
    assert not torch.count_nonzero(tables.gradient_sinks[0])


def test_fused_mix_accumulates_fp32_sinks_without_weight_gradients() -> None:
    torch.manual_seed(17)
    values = torch.randn(3, 4, 2, 5, requires_grad=True)
    gate = torch.randn(3, 4, 2, requires_grad=True)
    weights = [torch.randn(6, 5, requires_grad=True) for _ in range(2)]
    indices = [torch.tensor([[1, 1, 3, 2]]).expand(3, -1).contiguous() for _ in weights]
    sinks = [torch.zeros_like(weight, dtype=torch.float32) for weight in weights]
    bitmaps = [torch.zeros(weight.shape[0], dtype=torch.uint8) for weight in weights]

    output = ngram_mix(values, [gate], weights, indices, sinks, bitmaps)
    output.sum().backward()
    assert values.grad is not None
    assert gate.grad is not None
    assert all(weight.grad is None for weight in weights)
    assert all(sink.dtype == torch.float32 for sink in sinks)
    assert all(torch.count_nonzero(sink) > 0 for sink in sinks)
    assert [bitmap.nonzero().flatten().tolist() for bitmap in bitmaps] == [
        [1, 2, 3],
        [1, 2, 3],
    ]

    before = [weight.detach().clone() for weight in weights]
    with torch.no_grad():
        for weight, sink in zip(weights, sinks, strict=True):
            weight.add_(sink, alpha=-0.1)
    assert all(
        not torch.equal(weight, original)
        for weight, original in zip(weights, before, strict=True)
    )
    clear_marked_sinks(sinks, bitmaps)
    assert all(torch.count_nonzero(sink) == 0 for sink in sinks)
    assert all(torch.count_nonzero(bitmap) == 0 for bitmap in bitmaps)


@pytest.mark.gpu_torch_cuda
@pytest.mark.gpu_triton
@pytest.mark.parametrize("sources", [1, 2])
def test_cuda_fused_mix_matches_autograd_and_marks_rows(sources: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    torch.manual_seed(31)
    values = torch.randn(
        3,
        17,
        4,
        2,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    gates = [
        torch.randn(3, 17, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(sources)
    ]
    weights = [
        torch.randn(32, 4, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(2 * sources)
    ]
    indices = [
        (torch.arange(17, device="cuda")[None] % 5).expand(3, -1).contiguous()
        for _ in weights
    ]
    sinks = [torch.zeros_like(weight, dtype=torch.float32) for weight in weights]
    bitmaps = [
        torch.zeros(weight.shape[0], device="cuda", dtype=torch.uint8)
        for weight in weights
    ]
    upstream = torch.randn_like(values)

    reference = values.float()
    expected_sinks = [
        torch.zeros_like(weight, dtype=torch.float32) for weight in weights
    ]
    half = weights[0].shape[1]
    for source, gate in enumerate(gates):
        rows = (
            torch.cat(
                [
                    weights[2 * source + part][indices[2 * source + part]]
                    for part in (0, 1)
                ],
                dim=-1,
            )
            .view_as(values)
            .float()
        )
        sigmoid = gate.float().sigmoid()
        reference = reference + 2 * sigmoid.unsqueeze(-1) * rows
        contribution = (upstream.float() * (2 * sigmoid.detach()).unsqueeze(-1)).view(
            -1,
            values.shape[-2] * values.shape[-1],
        )
        for part in (0, 1):
            table = 2 * source + part
            expected_sinks[table].index_add_(
                0,
                indices[table].reshape(-1),
                contribution[:, part * half : (part + 1) * half],
            )
    reference = reference.to(values.dtype)
    expected = torch.autograd.grad(reference, [values, *gates], upstream)

    actual = ngram_mix(values, gates, weights, indices, sinks, bitmaps)
    torch.testing.assert_close(actual, reference)
    actual.backward(upstream)
    torch.testing.assert_close(values.grad, expected[0])
    for gate, gradient in zip(gates, expected[1 : 1 + sources], strict=True):
        torch.testing.assert_close(gate.grad, gradient)
    for weight, sink, gradient in zip(weights, sinks, expected_sinks, strict=True):
        assert weight.grad is None
        torch.testing.assert_close(sink, gradient)
    assert all(
        bitmap.nonzero().flatten().tolist() == list(range(5)) for bitmap in bitmaps
    )
    clear_marked_sinks(sinks, bitmaps)
    assert all(torch.count_nonzero(sink) == 0 for sink in sinks)
    assert all(torch.count_nonzero(bitmap) == 0 for bitmap in bitmaps)


def test_ngram_configs_validate_hash_geometry() -> None:
    with pytest.raises(ValueError, match=r"^Hash count must divide the value width\.$"):
        HashedNgramTables.Config(channels_out=3, hash_multipliers=((1,), (1,))).make()
    with pytest.raises(ValueError, match=r"^Hash count must divide the value width\.$"):
        HashedNgramTables.Config(channels_out=4, hash_multipliers=()).make()
    printed = HashedNgramTables.Config(channels_out=3, hash_multipliers=((1,), (1,)))
    assert printed.copy_tree().finalize().table.channels_out == 1
    with pytest.raises(
        ValueError,
        match=r"^All hashes must have the same n-gram order\.$",
    ):
        HashedNgramTables.Config(channels_out=4, hash_multipliers=((1,), (1, 2))).make()


def test_ngram_mix_rejects_bad_inputs() -> None:
    value = torch.zeros(2, 3, 4, 6)
    gate = torch.zeros(2, 3, 4)
    weight = torch.zeros(5, 12)
    index = torch.zeros(2, 3, dtype=torch.long)
    sink = torch.zeros_like(weight)
    pair = [weight, weight]
    with pytest.raises(ValueError, match=r"^Need one or two gate tensors, got 0\.$"):
        ngram_mix(value, [], [], [], [], [])
    with pytest.raises(ValueError, match=r"^Need one or two gate tensors, got 3\.$"):
        ngram_mix(value, [gate] * 3, pair * 3, [index] * 6, [sink] * 6, [])
    with pytest.raises(
        ValueError,
        match=r"^Values must be \[batch, tokens, heads, channels\], got 3 dims\.$",
    ):
        ngram_mix(torch.zeros(2, 3, 4), [gate], pair, [index, index], [sink, sink], [])
    with pytest.raises(
        ValueError,
        match=r"^Gradient sinks must be float32, got torch\.float16\.$",
    ):
        ngram_mix(value, [gate], pair, [index, index], [sink.half(), sink], [])
    with pytest.raises(
        ValueError,
        match=r"^Each gradient sink must match its table's shape\.$",
    ):
        ngram_mix(value, [gate], pair, [index, index], [torch.zeros(4, 2), sink], [])
    with pytest.raises(ValueError, match=r"^Indices need 6 entries, got 8\.$"):
        ngram_mix(
            value,
            [gate],
            pair,
            [torch.zeros(2, 4, dtype=torch.long), index],
            [sink, sink],
            [],
        )
    with pytest.raises(ValueError, match=r"^Gates need 4 heads last, got 5\.$"):
        ngram_mix(value, [torch.zeros(2, 3, 5)], pair, [index, index], [sink, sink], [])
    with pytest.raises(
        ValueError,
        match=r"^Each gate needs two tables, two indices and two sinks\.$",
    ):
        ngram_mix(value, [gate], [weight], [index], [sink], [])
    with pytest.raises(ValueError, match=r"^Values must be contiguous\.$"):
        ngram_mix(
            value.transpose(-1, -2),
            [gate],
            pair,
            [index, index],
            [sink, sink],
            [],
        )
    with pytest.raises(
        ValueError,
        match=r"^Indices must be int64, got torch\.int32\.$",
    ):
        ngram_mix(value, [gate], pair, [index.to(torch.int32), index], [sink, sink], [])
    with pytest.raises(
        ValueError,
        match=r"^Each gradient sink must match its table's shape\.$",
    ):
        ngram_mix(
            value,
            [gate],
            [torch.zeros(3, 12), weight],
            [index, index],
            [sink, sink],
            [],
        )
    noncontiguous_sink = torch.zeros(12, 5).transpose(0, 1)
    with pytest.raises(ValueError, match=r"^Gradient sinks must be contiguous\.$"):
        ngram_mix(value, [gate], pair, [index, index], [noncontiguous_sink, sink], [])
    with pytest.raises(
        ValueError,
        match=r"^Tables must have dtype torch\.float16, got torch\.float32\.$",
    ):
        ngram_mix(value.half(), [gate], pair, [index, index], [sink, sink], [])
    with pytest.raises(ValueError, match=r"^Indices must be contiguous\.$"):
        ngram_mix(value, [gate], pair, [index.t(), index], [sink, sink], [])
    with pytest.raises(ValueError, match=r"^Gates need 24 entries, got 48\.$"):
        ngram_mix(value, [torch.zeros(2, 6, 4)], pair, [index, index], [sink, sink], [])
    narrow = torch.zeros(5, 10)
    with pytest.raises(
        ValueError,
        match=r"^Table width 10 must be half of heads x channels 24\.$",
    ):
        ngram_mix(value, [gate], [narrow, weight], [index, index], [narrow, sink], [])
    # The CUDA kernel strides every table by the first one's width.
    with pytest.raises(
        ValueError,
        match=r"^Table width 10 must be half of heads x channels 24\.$",
    ):
        ngram_mix(value, [gate], [weight, narrow], [index, index], [sink, narrow], [])
    strided = torch.zeros(12, 5).t()
    with pytest.raises(ValueError, match=r"^Tables must be contiguous\.$"):
        ngram_mix(value, [gate], [strided, weight], [index, index], [sink, sink], [])
    with pytest.raises(ValueError, match=r"^Gates must be contiguous\.$"):
        ngram_mix(
            value,
            [torch.zeros(2, 4, 3).transpose(-1, -2)],
            pair,
            [index, index],
            [sink, sink],
            [],
        )


def test_cpu_fused_mix_of_two_sources_matches_autograd_of_the_unfused_sum() -> None:
    """Each source's tables, indices and sinks are its own pair, not the first's."""
    backward = ngram._mix_autograd
    assert ngram._register_mix_autograd(backward) is backward
    torch.manual_seed(23)
    values = torch.randn(2, 3, 4, 5, requires_grad=True)
    gates = [torch.randn(2, 3, 4, requires_grad=True) for _ in range(2)]
    weights = [torch.randn(7, 10, requires_grad=True) for _ in range(4)]
    indices = [torch.randint(0, 7, (2, 3)) for _ in weights]
    sinks = [torch.zeros(7, 10) for _ in weights]
    upstream = torch.randn_like(values)

    reference = values
    for source, gate in enumerate(gates):
        rows = torch.cat(
            [weights[2 * source + part][indices[2 * source + part]] for part in (0, 1)],
            dim=-1,
        ).view_as(values)
        reference = reference + 2 * gate.sigmoid().unsqueeze(-1) * rows
    expected = torch.autograd.grad(reference, [values, *gates, *weights], upstream)

    actual = ngram_mix(values, gates, weights, indices, sinks, [])
    torch.testing.assert_close(actual, reference)
    actual.backward(upstream)
    torch.testing.assert_close(values.grad, expected[0])
    for gate, gradient in zip(gates, expected[1:3], strict=True):
        torch.testing.assert_close(gate.grad, gradient)
    for weight, sink, gradient in zip(weights, sinks, expected[3:], strict=True):
        assert weight.grad is None
        torch.testing.assert_close(sink, gradient)


def test_hash_indices_shift_along_the_last_axis_of_any_rank() -> None:
    config = HashedNgramTables.Config()
    config.channels_out = 4
    config.num_embeddings = 17
    config.hash_multipliers = ((3, 5), (11, 13))
    table = config.make()
    tokens = torch.arange(24).reshape(2, 3, 4)
    stacked = table.indices(tokens)
    flat = table.indices(tokens.reshape(6, 4))
    for nested, rows in zip(stacked, flat, strict=True):
        assert torch.equal(nested, rows.reshape(2, 3, 4))


def test_hash_indices_refuse_a_hash_of_another_order_than_the_first() -> None:
    """The shifted ids are built for the first hash's order; a longer one is refused."""
    config = HashedNgramTables.Config()
    config.channels_out = 4
    config.hash_multipliers = ((3, 5), (11, 13))
    table = config.make()
    table.hash_multipliers = ((3, 5), (11, 13, 17))
    with pytest.raises(ValueError, match="zip"):
        table.indices(torch.arange(8).reshape(2, 4))


def test_clear_marked_sinks_clears_only_marked_rows_of_matching_buffers() -> None:
    sinks = [torch.ones(5, 2), torch.ones(5, 2)]
    bitmaps = [torch.zeros(5, dtype=torch.uint8) for _ in sinks]
    bitmaps[0][3] = 1
    clear_marked_sinks(sinks, bitmaps)
    expected = torch.ones(5, 2)
    expected[3] = 0
    assert torch.equal(sinks[0], expected)
    assert torch.equal(sinks[1], torch.ones(5, 2))
    assert all(torch.count_nonzero(bitmap) == 0 for bitmap in bitmaps)
    with pytest.raises(ValueError, match="shorter than argument"):
        clear_marked_sinks(sinks, bitmaps[:1])


def test_clear_marked_sinks_hands_cuda_buffers_to_the_kernel_by_the_first_sink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kernel runs in Triton's CPU interpreter; only it refuses a partial program."""

    class CudaLooking(Tensor):
        """A CPU tensor whose ``is_cuda`` is patched on, to reach the CUDA dispatch."""

    monkeypatch.setattr(CudaLooking, "is_cuda", property(_always_cuda))
    sinks = [torch.ones(8, 3).as_subclass(CudaLooking), torch.ones(8, 3)]
    bitmaps = [torch.zeros(8, dtype=torch.uint8) for _ in sinks]
    bitmaps[0][[2, 5]] = 1
    bitmaps[1][7] = 1
    with triton_interpreter(ngram._compiled_sink_clear):
        clear_marked_sinks(sinks, bitmaps)
    for sink, cleared in zip(sinks, ([2, 5], [7]), strict=True):
        expected = torch.ones(8, 3)
        expected[cleared] = 0
        assert torch.equal(sink.as_subclass(Tensor), expected)
    assert all(torch.count_nonzero(bitmap) == 0 for bitmap in bitmaps)
    uneven: list[Tensor] = [torch.ones(5, 3).as_subclass(CudaLooking)]
    with pytest.raises(ValueError, match="5 rows is not divisible by 8"):
        clear_marked_sinks(uneven, [torch.zeros(5, dtype=torch.uint8)])


def test_cpu_backward_reference_and_empty_sink_clear() -> None:
    values = torch.randn(2, 3, 4, 6)
    gate = torch.randn(2, 3, 4)
    weights = [torch.randn(13, 12) for _ in range(2)]
    indices = [torch.tensor([[1, 2, 3], [4, 5, 6]]) for _ in weights]
    sinks = [torch.zeros_like(weight) for weight in weights]
    gradients = ngram._mix_backward_reference(values, [gate], weights, indices, sinks)
    assert gradients[0].shape == gate.shape
    assert gradients[0].dtype == gate.dtype
    narrow = ngram._mix_backward_reference(
        values,
        [gate.bfloat16()],
        weights,
        indices,
        sinks,
    )
    assert narrow[0].dtype == torch.bfloat16
    assert all(torch.count_nonzero(sink) > 0 for sink in sinks)
    clear_marked_sinks([], [])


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
    monkeypatch.setattr(ngram, "_compiled_ngram_forward", lambda: forward_kernel)
    monkeypatch.setattr(ngram, "_compiled_ngram_backward", lambda: backward_kernel)
    monkeypatch.setattr(ngram, "_compiled_sink_clear", lambda: clear_kernel)

    ngram._mix_forward_cuda(values, gates, weights, indices)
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

    ngram._mix_backward_cuda(values, gates, weights, indices, sinks, bitmaps=bitmaps)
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

    ngram._mix_backward_cuda(values, gates[:1], weights[:2], indices[:2], sinks[:2])
    assert backward_kernel.kwargs["mark"] is False
    backward_buffers = _kernel_buffers(backward_kernel)
    assert all(backward_buffers[i] is sinks[i - 13] for i in (13, 14))
    assert all(backward_buffers[i] is sinks[i - 17] for i in (17, 18))

    ngram._clear_marked_sinks_cuda(sinks, bitmaps)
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
        ngram._clear_marked_sinks_cuda(sinks[:2], bitmaps[:1])

    with pytest.raises(ValueError, match="7 rows is not divisible by 8") as exc_info:
        ngram._clear_marked_sinks_cuda(
            [torch.zeros(7, 3)],
            [torch.zeros(7, dtype=torch.uint8)],
        )
    assert str(exc_info.value) == (
        "7 rows is not divisible by 8; the clear omits a bounds mask and would "
        "read past the table"
    )


def test_ngram_embedding_reset_redraws_its_contexts() -> None:
    config = NgramEmbedding.Config()
    config.channels_in = 5
    config.channels_out = 2
    context = NgramEmbedding.Config()
    context.channels_in = 7
    config.contexts = {"previous": context}
    built = config.make()
    previous = built.contexts["previous"]
    assert isinstance(previous, NgramEmbedding)
    assert isinstance(previous.inner, Embedding)
    with torch.no_grad():
        previous.inner.weight.fill_(float("nan"))
    built.reset_parameters()
    assert bool(torch.isfinite(previous.inner.weight).all())


def test_cuda_dispatch_routes_mix_backward_and_clear_to_the_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The custom ops branch on ``is_cuda``; a CPU tensor reporting CUDA takes it."""
    values = torch.randn(2, 3, 4, 6)
    gate = torch.randn(2, 3, 4)
    weights = [torch.randn(16, 12) for _ in range(2)]
    indices = [torch.tensor([[1, 2, 3], [4, 5, 6]]) for _ in weights]
    sinks = [torch.zeros_like(weight) for weight in weights]
    bitmaps = [torch.zeros(16, dtype=torch.uint8) for _ in weights]
    calls: list[str] = []
    forward_out = torch.full_like(values, 7.0)
    gate_grad = torch.full_like(gate, 3.0)

    def forward(*args: object) -> Tensor:
        del args
        calls.append("forward")
        return forward_out

    def backward(*args: object, bitmaps: list[Tensor] | None) -> list[Tensor]:
        del args
        calls.append(f"backward:{bitmaps is not None}")
        return [gate_grad]

    def clear(*args: object) -> None:
        del args
        calls.append("clear")

    monkeypatch.setattr(ngram, "_mix_forward_cuda", forward)
    monkeypatch.setattr(ngram, "_mix_backward_cuda", backward)
    monkeypatch.setattr(ngram, "_clear_marked_sinks_cuda", clear)
    monkeypatch.setattr(Tensor, "is_cuda", property(_always_cuda))

    assert ngram_mix(values, [gate], weights, indices, sinks, bitmaps) is forward_out
    first, second = ngram._mix_backward(values, [gate], weights, indices, sinks, [])
    assert first is gate_grad
    assert second.numel() == 0
    ngram._mix_backward(values, [gate], weights, indices, sinks, bitmaps)
    clear_marked_sinks(sinks, bitmaps)
    assert calls == ["forward", "backward:False", "backward:True", "clear"]


def test_fake_kernels_report_the_real_output_shapes() -> None:
    values = torch.randn(2, 3, 4, 6)
    gates = [torch.randn(2, 3, 4) for _ in range(2)]
    weights = [torch.randn(13, 12) for _ in range(4)]
    indices = [torch.tensor([[1, 2, 3], [4, 5, 6]]) for _ in weights]
    sinks = [torch.zeros_like(weight) for weight in weights]
    mixed = ngram._mix_fake(values, gates[:1], weights[:2], indices[:2], sinks[:2], [])
    assert mixed.shape == values.shape
    assert mixed.dtype == values.dtype
    one = ngram._mix_backward_fake(values, gates[:1], weights, indices, sinks, [])
    assert one[0].shape == gates[0].shape
    assert one[1].numel() == 0
    two = ngram._mix_backward_fake(values, gates, weights, indices, sinks, [])
    assert [grad.shape for grad in two] == [gate.shape for gate in gates]


def test_compiled_kernels_jit_their_triton_bodies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jitted: list[object] = []

    def record(function: object) -> object:
        jitted.append(function)
        return function

    monkeypatch.setattr(ngram, "jit_kernel", record)
    for compiled in (
        ngram._compiled_ngram_forward,
        ngram._compiled_ngram_backward,
        ngram._compiled_sink_clear,
    ):
        compiled.cache_clear()
    try:
        assert ngram._compiled_ngram_forward() is ngram._ngram_mix_fwd_triton
        assert ngram._compiled_ngram_backward() is ngram._ngram_mix_bwd_triton
        assert ngram._compiled_sink_clear() is ngram._clear_marked_sink_triton
    finally:
        for compiled in (
            ngram._compiled_ngram_forward,
            ngram._compiled_ngram_backward,
            ngram._compiled_sink_clear,
        ):
            compiled.cache_clear()
    assert jitted == [
        ngram._ngram_mix_fwd_triton,
        ngram._ngram_mix_bwd_triton,
        ngram._clear_marked_sink_triton,
    ]


def test_prepare_gradient_sinks_allocates_exact_shapes_and_dtypes() -> None:
    tables = HashedNgramTables.Config(
        channels_out=4,
        num_embeddings=7,
        hash_multipliers=((3, 5), (11, 13)),
    ).make()
    tables.prepare_gradient_sinks()
    assert [sink.shape for sink in tables.gradient_sinks] == [(7, 2), (7, 2)]
    assert all(sink.dtype == torch.float32 for sink in tables.gradient_sinks)
    assert all(
        sink.device == table.weight.device
        for sink, table in zip(tables.gradient_sinks, tables.tables, strict=True)
    )
    assert tables.gradient_bitmaps == []

    tables.prepare_gradient_sinks(dirty_bitmaps=True)
    assert [bitmap.shape for bitmap in tables.gradient_bitmaps] == [(7,), (7,)]
    assert all(bitmap.dtype == torch.uint8 for bitmap in tables.gradient_bitmaps)
    assert all(
        bitmap.device == table.weight.device
        for bitmap, table in zip(tables.gradient_bitmaps, tables.tables, strict=True)
    )
    tables.to("meta")
    tables.prepare_gradient_sinks(dirty_bitmaps=True)
    assert all(sink.device.type == "meta" for sink in tables.gradient_sinks)
    assert all(bitmap.device.type == "meta" for bitmap in tables.gradient_bitmaps)


def test_pad_ngram_sources_repeats_first_source_to_requested_length() -> None:
    first = torch.tensor([2, 3])
    second = torch.tensor([5, 7])
    padded = ngram._pad_ngram_sources([first, second], 4)
    assert len(padded) == 4
    assert padded[0] is first
    assert padded[1] is second
    assert padded[2] is first
    assert padded[3] is first
    padded = ngram._pad_ngram_sources([first], 2)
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
        ngram._compiled_ngram_forward,
        ngram._compiled_ngram_backward,
    ):
        mixed = ngram._mix_forward_cuda(values, [gate], weights, indices)
        gradients = ngram._mix_backward_cuda(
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


def _always_cuda(tensor: Tensor) -> bool:
    del tensor
    return True


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
