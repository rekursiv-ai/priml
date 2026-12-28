"""The multi-hot table's lookup and its fixed-point gradient, as Triton kernels.

:func:`~priml.model.embedding.multi_hot_forward` and
:func:`~priml.model.embedding.multi_hot_backward` launch these where
:func:`forward_runs_triton` and :func:`backward_runs_triton` say they run; the torch
versions there are the reference. The kernels transcribe PufferLib's embedding bag.
Triton is imported at first launch, so importing this module needs nothing.

References:
    https://github.com/PufferAI/PufferLib
        Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``ocean/craftax/craftax.cu``, pin
        ``6ffa5b10``.

"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import itertools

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


def forward_runs_triton(input: Tensor, weight: Tensor) -> bool:
    """Whether the forward launches Triton: a CUDA input and a bf16 table.

    Args:
      input: The packed rows.
      weight: The table.

    Returns:
      runs: True where :func:`multi_hot_forward_triton` takes them.

    """
    return input.is_cuda and weight.dtype == torch.bfloat16


# The kernels unroll eight fields over rows a power of two of at least 16 lanes.
def backward_runs_triton(
    input: Tensor,
    weight: Tensor,
    field_offsets: Sequence[int],
) -> bool:
    """Whether the backward launches Triton: the forward's case, in its kernels' layout.

    Args:
      input: The forward's packed rows.
      weight: The forward's table.
      field_offsets: Each field's first table row, on the host.

    Returns:
      runs: True where :func:`multi_hot_backward_triton` takes them.

    """
    width = weight.shape[1]
    return (
        forward_runs_triton(input, weight)
        and len(field_offsets) == 8
        and width >= 16
        and _power_of_two(width) == width
    )


def multi_hot_forward_triton(
    input: Tensor,
    weight: Tensor,
    offsets: Tensor,
    num_cells: int,
) -> Tensor:
    """Embed with one Triton launch per batch (CUDA, bf16 table).

    Args:
      input: As for :func:`multi_hot_forward`, on the table's device.
      weight: As for :func:`multi_hot_forward`.
      offsets: As for :func:`multi_hot_forward`.
      num_cells: As for :func:`multi_hot_forward`.

    Returns:
      features: As for :func:`multi_hot_forward`.

    Raises:
      TypeError: The table is not bf16.

    """
    if weight.dtype != torch.bfloat16:
        msg = f"the Triton embedding stores bf16, not {weight.dtype}"
        raise TypeError(msg)
    width = weight.shape[1]
    fields = offsets.shape[0]
    num_scalars = input.shape[-1] - num_cells * fields
    # The input's own dtype, as the backward and the torch path read the ids: a
    # cast to bf16 would round every id above 256 (fp32 holds them exactly up
    # to 2^24), and the forward would read another row than the backward writes.
    packed = input.reshape(-1, input.shape[-1]).contiguous()
    output = torch.empty(
        packed.shape[0],
        num_cells * width + num_scalars,
        dtype=weight.dtype,
        device=packed.device,
    )
    _embed_kernel()[(packed.shape[0],)](
        packed,
        weight,
        offsets,
        output,
        num_cells=num_cells,
        num_scalars=num_scalars,
        num_fields=fields,
        width=width,
        width_block=_power_of_two(width),
        cell_block=_power_of_two(num_cells),
        scalar_block=_power_of_two(num_scalars),
        table_rows=weight.shape[0],
        num_warps=4,
    )
    return output.reshape(*input.shape[:-1], num_cells * width + num_scalars)


def multi_hot_backward_triton(
    input: Tensor,
    grad_output: Tensor,
    weight: Tensor,
    offsets: Tensor,
    *,
    field_offsets: Sequence[int],
    num_cells: int,
) -> Tensor:
    """Return the table's gradient as exact int8 tensor-core products.

    A CUDA device runs two programs per multiprocessor; any other device, such
    as Triton's interpreter on the host, runs two. Either way a program holds
    fewer than ``2^31 / 128`` pairs. Every program owns a share of the
    ``(row, cell)`` pairs. Per tile of
    pairs and per field, ``hits[value, pair]`` is 1 where the pair's id is
    ``value``, and each pair's fixed-point contributions are split into a
    balanced low digit in ``[-128, 127]`` and the rest; ``hits @ digit`` is
    an int8 GEMM whose int32 sums are exact. The rest, and any id outside
    its field's vocabulary (added to row ``offset + id`` wherever that
    is), are zero on a normal tile; a tile where they are not adds its
    higher digits' products, and those rows, into the program's int64
    partials directly. A second launch adds the programs' partials and
    decodes them. Integer sums modulo 2^64 in any order are
    :func:`multi_hot_backward_torch`'s sums, so the result is its to the bit.

    Args:
      input: As for :func:`multi_hot_backward`, on the gradient's device.
      grad_output: As for :func:`multi_hot_backward`.
      weight: As for :func:`multi_hot_backward`.
      offsets: As for :func:`multi_hot_backward`.
      field_offsets: As for :func:`multi_hot_backward`.
      num_cells: As for :func:`multi_hot_backward`.

    Returns:
      grad_weight: As for :func:`multi_hot_backward`.

    Raises:
      ValueError: The layout is not the eight fields the kernel unrolls,
        or a row is not a power of two of at least 16 lanes, as its int8
        products need.

    """
    rows, width = weight.shape
    starts = [*field_offsets, rows]
    sizes = [end - start for start, end in itertools.pairwise(starts)]
    if len(sizes) != 8:
        msg = f"the Triton embedding backward unrolls 8 fields, not {len(sizes)}"
        raise ValueError(msg)
    if width < 16 or _power_of_two(width) != width:
        msg = f"the Triton embedding backward needs 2^k >= 16 lanes, not {width}"
        raise ValueError(msg)
    observations = input.reshape(-1, input.shape[-1]).contiguous()
    grad = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
    pairs = observations.shape[0] * num_cells
    tile = 128
    programs = _backward_programs(pairs, grad.device)
    vocab_first, vocab_rest = _vocab_blocks(sizes)
    partials = torch.zeros(
        programs,
        rows * width,
        dtype=torch.int64,
        device=grad.device,
    )
    kernels = _backward_kernels()
    kernels.accumulate[(programs,)](
        (observations, grad, offsets, partials),
        pairs=pairs,
        tiles=-(-pairs // tile),
        observation_size=observations.shape[1],
        feature_size=grad.shape[1],
        table_rows=rows,
        num_cells=num_cells,
        width=width,
        tile=tile,
        vocab_first=vocab_first,
        vocab_rest=vocab_rest,
        num_warps=4,
    )
    output = torch.empty(weight.shape, dtype=weight.dtype, device=grad.device)
    block = 128
    kernels.decode[(-(-output.numel() // block),)](
        partials,
        output,
        programs=programs,
        entries=output.numel(),
        stride=partials.shape[1],
        program_block=64,
        block=block,
        num_warps=4,
    )
    return output


def _backward_programs(pairs: int, device: torch.device) -> int:
    """Return the backward's program count: two per multiprocessor, or more if needed."""
    processors = (
        torch.cuda.get_device_properties(device).multi_processor_count
        if device.type == "cuda"
        else 1
    )
    # A program's int32 low-digit sums stay exact below 2^31 / 128 pairs.
    return max(2 * processors, -(-pairs // (2**31 // 128)))


def _vocab_blocks(sizes: Sequence[int]) -> tuple[int, int]:
    """Return the first field's and the other fields' vocabulary blocks, each 16+."""
    return _power_of_two(max(sizes[0], 16)), _power_of_two(max(*sizes[1:], 16))


def _power_of_two(n: int) -> int:
    """Return the smallest power of two that is at least ``n``."""
    return 1 << (n - 1).bit_length()


@lru_cache(maxsize=1)
def _embed_kernel() -> triton.JITFunction[..., object]:
    """Jit the embedding kernel once, on first use, so importing needs no Triton."""
    return jit_kernel(_embed_triton)


@dataclass(frozen=True, slots=True, kw_only=True)
class _BackwardKernels:
    accumulate: triton.JITFunction[..., object]
    decode: triton.JITFunction[..., object]


@lru_cache(maxsize=1)
def _backward_kernels() -> _BackwardKernels:
    """Jit the backward's kernels once, on first use."""
    rows = jit_kernel(_field_rows_triton)
    add_rows = jit_kernel(_add_rows_triton, _field_rows_triton=rows)
    hits_dot = jit_kernel(_hits_dot_triton)
    return _BackwardKernels(
        accumulate=jit_kernel(
            _embed_backward_triton,
            _hits_dot_triton=hits_dot,
            _add_rows_triton=add_rows,
            _spill_triton=jit_kernel(
                _spill_triton,
                _field_rows_triton=rows,
                _higher_rows_triton=jit_kernel(
                    _higher_rows_triton,
                    _hits_dot_triton=hits_dot,
                    _add_rows_triton=add_rows,
                ),
            ),
        ),
        decode=jit_kernel(_embed_decode_triton),
    )


# Each cell's table rows are added in field order from ``0.0``, in fp32, then rounded
# once to bf16; the scalars are copied through, rounded to bf16 by the store as
# torch's cast rounds them.
def _embed_triton(
    input_ptr: language.tensor,
    table_ptr: language.tensor,
    offsets_ptr: language.tensor,
    output_ptr: language.tensor,
    *,
    num_cells: int,
    num_scalars: int,
    num_fields: language.constexpr,
    width: language.constexpr,
    width_block: language.constexpr,
    cell_block: language.constexpr,
    scalar_block: language.constexpr,
    table_rows: language.constexpr,
) -> None:
    """Embed one packed row per program: sum each cell's rows, copy the scalars."""
    row = language.program_id(0)
    observation = input_ptr + row * (num_cells * num_fields + num_scalars)
    features = output_ptr + row * (num_cells * width + num_scalars)
    cell = language.arange(0, cell_block)
    lane = language.arange(0, width_block)
    live = cell < num_cells
    lanes = live[:, None] & (lane < width)[None, :]
    total = language.zeros([cell_block, width_block], dtype=language.float32)
    for field in language.static_range(num_fields):
        ids = language.load(
            observation + cell * num_fields + field,
            mask=live,
            other=0.0,
        )
        rows = language.load(offsets_ptr + field) + ids.to(language.float32).to(
            language.int32,
        )
        # A row outside the table reads zero, as the backward skips it: no
        # device assert, which would need a debug build of every launch.
        valid = (rows >= 0) & (rows < table_rows)
        entry = language.load(
            table_ptr + rows[:, None] * width + lane[None, :],
            mask=lanes & valid[:, None],
            other=0.0,
        )
        total = total + entry.to(language.float32)
    language.store(
        features + cell[:, None] * width + lane[None, :],
        total.to(language.bfloat16),
        mask=lanes,
    )
    scalar = language.arange(0, scalar_block)
    live_scalar = scalar < num_scalars
    language.store(
        features + num_cells * width + scalar,
        language.load(observation + num_cells * num_fields + scalar, mask=live_scalar),
        mask=live_scalar,
    )


# A pair is one (observation row, cell). Per tile and per field, ``hits[value, pair]``
# is 1 where the pair's id is ``value``, and ``digit[pair, lane]`` is the balanced low
# digit of the lane's fixed-point gradient, so ``hits @ digit`` sums the field's rows
# exactly in int32. The eight fields are unrolled by hand: each keeps its own sums.
def _embed_backward_triton(
    tensors: language.tuple,
    *,
    pairs: int,
    tiles: int,
    observation_size: int,
    feature_size: int,
    table_rows: int,
    num_cells: language.constexpr,
    width: language.constexpr,
    tile: language.constexpr,
    vocab_first: language.constexpr,
    vocab_rest: language.constexpr,
) -> None:
    """Sum the fixed-point contributions of one program's tiles as integers."""
    observations_ptr, grad_ptr, offsets_ptr, partials_ptr = tensors
    partials = partials_ptr + language.program_id(0) * (table_rows * width)
    lane = language.arange(0, width)
    sums0 = language.zeros([vocab_first, width], dtype=language.int32)
    sums1 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums2 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums3 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums4 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums5 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums6 = language.zeros([vocab_rest, width], dtype=language.int32)
    sums7 = language.zeros([vocab_rest, width], dtype=language.int32)
    for index in range(language.program_id(0), tiles, language.num_programs(0)):
        pair = index * tile + language.arange(0, tile)
        live = pair < pairs
        row = pair // num_cells
        cell = pair - row * num_cells
        ids = observations_ptr + row * observation_size + cell * 8
        gradient = language.load(
            grad_ptr
            + row[:, None] * feature_size
            + cell[:, None] * width
            + lane[None, :],
            mask=live[:, None],
            other=0.0,
        )
        fixed = libdevice.float2ll_rn(gradient.to(language.float32) * 16777216.0)
        low = ((fixed + 128) & 255) - 128
        digit = low.to(language.int8)
        sums0 = _hits_dot_triton(ids, live, digit, sums0, field=0, vocab=vocab_first)
        sums1 = _hits_dot_triton(ids, live, digit, sums1, field=1, vocab=vocab_rest)
        sums2 = _hits_dot_triton(ids, live, digit, sums2, field=2, vocab=vocab_rest)
        sums3 = _hits_dot_triton(ids, live, digit, sums3, field=3, vocab=vocab_rest)
        sums4 = _hits_dot_triton(ids, live, digit, sums4, field=4, vocab=vocab_rest)
        sums5 = _hits_dot_triton(ids, live, digit, sums5, field=5, vocab=vocab_rest)
        sums6 = _hits_dot_triton(ids, live, digit, sums6, field=6, vocab=vocab_rest)
        sums7 = _hits_dot_triton(ids, live, digit, sums7, field=7, vocab=vocab_rest)
        _spill_triton(
            partials,
            ids,
            offsets_ptr,
            live,
            fixed,
            rest=(fixed - low) >> 8,
            table_rows=table_rows,
            width=width,
            vocab_first=vocab_first,
            vocab_rest=vocab_rest,
        )
    _add_rows_triton(
        partials,
        sums0,
        offsets_ptr,
        table_rows,
        field=0,
        vocab=vocab_first,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums1,
        offsets_ptr,
        table_rows,
        field=1,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums2,
        offsets_ptr,
        table_rows,
        field=2,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums3,
        offsets_ptr,
        table_rows,
        field=3,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums4,
        offsets_ptr,
        table_rows,
        field=4,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums5,
        offsets_ptr,
        table_rows,
        field=5,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums6,
        offsets_ptr,
        table_rows,
        field=6,
        vocab=vocab_rest,
        width=width,
    )
    _add_rows_triton(
        partials,
        sums7,
        offsets_ptr,
        table_rows,
        field=7,
        vocab=vocab_rest,
        width=width,
    )


def _hits_dot_triton(
    ids: language.tensor,
    live: language.tensor,
    digit: language.tensor,
    sums: language.tensor,
    *,
    field: language.constexpr,
    vocab: language.constexpr,
) -> language.tensor:
    """Add ``hits @ digit`` for one field to its int32 sums."""
    identity = language.load(ids + field, mask=live, other=-1.0)
    hits = (
        language.arange(0, vocab)[:, None]
        == (identity.to(language.float32).to(language.int32)[None, :])
    )
    return language.dot(
        hits.to(language.int8),
        digit,
        acc=sums,
        out_dtype=language.int32,
    )


# What the low digits leave: the higher digits, and ids outside their field's
# vocabulary, which land in row ``offset + id`` wherever that falls. Both are zero
# on a normal tile, so one reduction skips them; where they are not, this adds
# them to the program's int64 partials with atomics, which keep repeated rows exact.
def _spill_triton(
    partials: language.tensor,
    ids: language.tensor,
    offsets_ptr: language.tensor,
    live: language.tensor,
    fixed: language.tensor,
    *,
    rest: language.tensor,
    table_rows: int,
    width: language.constexpr,
    vocab_first: language.constexpr,
    vocab_rest: language.constexpr,
) -> None:
    """Add a tile's higher digits and out-of-vocabulary rows, if it has any."""
    lane = language.arange(0, width)
    flags = language.max((rest != 0).to(language.int32), axis=1)
    for field in language.static_range(8):
        first, size = _field_rows_triton(offsets_ptr, table_rows, field)
        identity = language.load(ids + field, mask=live, other=0.0)
        identity = identity.to(language.float32).to(language.int32)
        flags |= (live & ((identity < 0) | (identity >= size))).to(language.int32)
    if language.max(flags, axis=0) > 0:
        for plane in language.range(1, 8):
            if (
                language.max(
                    language.max((rest != 0).to(language.int32), axis=1),
                    axis=0,
                )
                > 0
            ):
                digit = ((rest + 128) & 255) - 128
                rest = (rest - digit) >> 8
                _higher_rows_triton(
                    partials,
                    ids,
                    offsets_ptr,
                    live,
                    digit.to(language.int8),
                    shift=8 * plane,
                    table_rows=table_rows,
                    field=0,
                    vocab=vocab_first,
                    width=width,
                )
                for field in language.static_range(1, 8):
                    _higher_rows_triton(
                        partials,
                        ids,
                        offsets_ptr,
                        live,
                        digit.to(language.int8),
                        shift=8 * plane,
                        table_rows=table_rows,
                        field=field,
                        vocab=vocab_rest,
                        width=width,
                    )
        for field in language.static_range(8):
            first, size = _field_rows_triton(offsets_ptr, table_rows, field)
            identity = language.load(ids + field, mask=live, other=0.0)
            identity = identity.to(language.float32).to(language.int32)
            target = first + identity
            outside = (
                live
                & ((identity < 0) | (identity >= size))
                & (target >= 0)
                & (target < table_rows)
            )
            language.atomic_add(
                partials + target[:, None] * width + lane[None, :],
                fixed,
                mask=outside[:, None],
                sem="relaxed",
            )


def _higher_rows_triton(
    partials: language.tensor,
    ids: language.tensor,
    offsets_ptr: language.tensor,
    live: language.tensor,
    digit: language.tensor,
    *,
    shift: language.tensor,
    table_rows: int,
    field: language.constexpr,
    vocab: language.constexpr,
    width: language.constexpr,
) -> None:
    """Add one field's ``hits @ digit``, weighted by ``2^shift``, to its rows."""
    sums = language.zeros([vocab, width], dtype=language.int32)
    sums = _hits_dot_triton(ids, live, digit, sums, field=field, vocab=vocab)
    _add_rows_triton(
        partials,
        sums.to(language.int64) << shift,
        offsets_ptr,
        table_rows,
        field=field,
        vocab=vocab,
        width=width,
    )


def _add_rows_triton(
    partials: language.tensor,
    sums: language.tensor,
    offsets_ptr: language.tensor,
    table_rows: int,
    *,
    field: language.constexpr,
    vocab: language.constexpr,
    width: language.constexpr,
) -> None:
    """Add a field's per-value sums, as int64, to its rows of the partials."""
    first, size = _field_rows_triton(offsets_ptr, table_rows, field)
    value = language.arange(0, vocab)
    language.atomic_add(
        partials
        + (first + value)[:, None] * width
        + language.arange(0, width)[None, :],
        sums.to(language.int64),
        mask=(value < size)[:, None],
        sem="relaxed",
    )


def _field_rows_triton(
    offsets_ptr: language.tensor,
    table_rows: int,
    field: language.constexpr,
) -> tuple[language.tensor, language.tensor]:
    """Return a field's first table row and its vocabulary size."""
    first = language.load(offsets_ptr + field)
    if field < 7:
        size = language.load(offsets_ptr + field + 1) - first
    else:
        size = table_rows - first
    return first, size


def _embed_decode_triton(
    partials_ptr: language.tensor,
    output_ptr: language.tensor,
    *,
    programs: int,
    entries: int,
    stride: int,
    program_block: language.constexpr,
    block: language.constexpr,
) -> None:
    """Add the programs' int64 partials, then decode them through double to bf16."""
    entry = language.program_id(0) * block + language.arange(0, block)
    live = entry < entries
    total = language.zeros([block], dtype=language.int64)
    for start in range(0, programs, program_block):
        program = start + language.arange(0, program_block)
        total += language.sum(
            language.load(
                partials_ptr + program[:, None] * stride + entry[None, :],
                mask=(program[:, None] < programs) & live[None, :],
                other=0,
            ),
            axis=0,
        )
    value = (total.to(language.float64) * (1.0 / 16777216.0)).to(language.float32)
    language.store(output_ptr + entry, value.to(language.bfloat16), mask=live)
