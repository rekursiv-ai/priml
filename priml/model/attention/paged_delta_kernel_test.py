"""Tests for the in-place delta decode over a state pool, interpreted on the CPU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import functools

from torch import Tensor
from torch.nn import functional

import pytest
import torch

from priml.math.gated_delta_rule import recurrent_gated_delta_rule
from priml.model.attention import paged_delta_kernel
from priml.model.attention.paged_delta_kernel import PagedDelta
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("kernel_size", [1, 4])
@pytest.mark.parametrize("lengths", [[1, 1, 1], [1, 2, 5]])
def test_each_sequence_convolves_after_its_slot_s_history_and_leaves_its_last_inputs(
    lengths: list[int],
    kernel_size: int,
) -> None:
    """A decode; then one beside a prompt shorter than the kernel and one of five tokens,
    in blocks of four. Six channels take two blocks. Slots 0 and 2 are others'.
    """
    torch.manual_seed(0)
    config = PagedDelta.Config()
    config.conv_block = config.conv_block_tokens = 4
    x = torch.randn(sum(lengths), 6)
    conv = torch.randn(5, 6, kernel_size - 1)
    # The 1: GatedDeltaNet's conv1d groups by channel, so each has one input.
    weight = torch.randn(6, 1, kernel_size)
    slots = torch.tensor([3, 1, 4])
    bounds = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    before = conv.clone()
    with triton_interpreter(paged_delta_kernel._kernels):
        out = config.make().convolve(
            x,
            conv=conv,
            weight=weight,
            slots=slots,
            bounds=bounds,
        )
    for slot, piece, got in zip(
        slots,
        x.split(lengths),
        out.split(lengths),
        strict=True,
    ):
        inputs = torch.cat((before[slot], piece.T), dim=-1)
        mixed = functional.conv1d(inputs[None], weight, groups=6)[0]
        torch.testing.assert_close(got, functional.silu(mixed).T)
        assert torch.equal(conv[slot], inputs[:, len(piece) :])
    assert torch.equal(conv[[0, 2]], before[[0, 2]])


@pytest.mark.parametrize("lengths", [[1, 1], [2, 5]])
def test_rows_that_lie_apart_convolve_as_rows_side_by_side(lengths: list[int]) -> None:
    """A fused projection's q, k and v are the first columns of wider rows."""
    wide = torch.randn(sum(lengths), 9)
    # The 1: GatedDeltaNet's conv1d groups by channel, so each has one input.
    weight = torch.randn(6, 1, 3)
    history = torch.randn(3, 6, 2)
    bounds = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    delta = PagedDelta.Config().make()
    results: list[tuple[Tensor, Tensor]] = []
    for x in (wide[:, :6], wide[:, :6].contiguous()):
        conv = history.clone()
        with triton_interpreter(paged_delta_kernel._kernels):
            out = delta.convolve(
                x,
                conv=conv,
                weight=weight,
                slots=torch.tensor([2, 1]),
                bounds=bounds,
            )
        results.append((out, conv))
    (apart, apart_conv), (dense, dense_conv) = results
    assert torch.equal(apart, dense)
    assert torch.equal(apart_conv, dense_conv)


def test_a_float32_convolution_answers_in_the_layer_s_dtype() -> None:
    """Qwen's bfloat16 layer may convolve in float32, and keeps its history so."""
    x = torch.randn(3, 5, dtype=torch.bfloat16)
    conv = torch.zeros(4, 5, 2)
    slots = torch.tensor([1, 3, 2])
    with triton_interpreter(paged_delta_kernel._kernels):
        out = (
            PagedDelta.Config()
            .make()
            .convolve(
                x,
                conv=conv,
                # The 1: GatedDeltaNet's conv1d groups by channel, so each has one input.
                weight=torch.ones(5, 1, 3),
                slots=slots,
                bounds=torch.arange(4, dtype=torch.int32),
            )
        )
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, functional.silu(x.float()).bfloat16())
    assert torch.equal(conv[slots, :, 1], x.float())


@pytest.mark.parametrize(("width_k", "width_v"), [(8, 9), (6, 5)])
def test_a_step_matches_the_recurrent_rule_and_writes_only_its_slots(
    width_k: int,
    width_v: int,
) -> None:
    """Two key heads serve four value heads; 9 values take two programs of 8 a head. A
    parked sequence's slot, 2, and the never-used 0 keep every bit.
    """
    torch.manual_seed(0)
    config = PagedDelta.Config()
    config.block = 8
    qkv = torch.randn(3, 2 * 2 * width_k + 4 * width_v)
    recurrent = torch.randn(6, 4, width_k, width_v)
    g = -torch.rand(3, 4)
    beta = torch.rand(3, 4)
    slots = torch.tensor([4, 1, 5])
    before = recurrent.clone()
    with triton_interpreter(paged_delta_kernel._kernels):
        out = config.make().step(qkv, recurrent=recurrent, g=g, beta=beta, slots=slots)
    expected, state = _stepped(qkv, before[slots], g=g, beta=beta)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(recurrent[slots], state)
    others = [0, 2, 3]
    assert torch.equal(recurrent[others], before[others])


def test_a_bfloat16_step_keeps_its_state_in_float32() -> None:
    torch.manual_seed(0)
    qkv = torch.randn(2, 2 * 8 + 3 * 5, dtype=torch.bfloat16)
    recurrent = torch.randn(4, 3, 8, 5)
    g = -torch.rand(2, 3)
    beta = torch.rand(2, 3, dtype=torch.bfloat16)
    slots = torch.tensor([2, 1])
    expected, state = _stepped(qkv, recurrent[slots], g=g, beta=beta)
    with triton_interpreter(paged_delta_kernel._kernels):
        out = (
            PagedDelta.Config()
            .make()
            .step(qkv, recurrent=recurrent, g=g, beta=beta, slots=slots)
        )
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(recurrent[slots], state)


@pytest.mark.parametrize(
    ("lengths", "block_t", "warps"),
    [([1, 1, 1], 1, [2]), ([1, 2, 5], 4, [8, 2])],
)
def test_the_config_sets_every_launch_size(
    monkeypatch: pytest.MonkeyPatch,
    lengths: list[int],
    block_t: int,
    warps: list[int],
) -> None:
    """No size is fixed in the kernels' module. A step of one token a sequence takes
    the decode's warps, one with a prompt the prompt's, then shifts the histories.
    """
    launches: list[tuple[tuple[int, ...], dict[str, object]]] = []
    recorded = _Recorded(launches)
    monkeypatch.setattr(paged_delta_kernel, "_kernels", lambda: (recorded,) * 3)
    config = PagedDelta.Config()
    config.block = 2
    config.num_warps = 4
    config.conv_block = 2
    config.conv_block_tokens = 4
    config.conv_num_warps = 2
    config.conv_num_warps_prompt = 8
    delta = config.make()
    tokens = sum(lengths)
    slots = torch.arange(3)
    delta.convolve(
        torch.empty(tokens, 5),
        conv=torch.empty(4, 5, 3),
        # The 1: GatedDeltaNet's conv1d groups by channel, so each has one input.
        weight=torch.empty(5, 1, 4),
        slots=slots,
        bounds=torch.tensor([0, *lengths], dtype=torch.int32).cumsum(
            0,
            dtype=torch.int32,
        ),
    )
    assert launches[0][0] == (-(-tokens // block_t), 3)
    assert launches[0][1]["block_t"] == block_t
    assert [kwargs["block_c"] for _, kwargs in launches] == [2] * len(warps)
    assert [kwargs["num_warps"] for _, kwargs in launches] == warps
    launches.clear()
    delta.step(
        torch.empty(3, 2 * 2 * 8 + 4 * 5),
        recurrent=torch.empty(6, 4, 8, 5),
        g=torch.empty(3, 4),
        beta=torch.empty(3, 4),
        slots=slots,
    )
    ((grid, kwargs),) = launches
    # 5 values take three blocks of 2 for each of 3 x 4 heads.
    assert grid == (3 * 4 * 3,)
    assert (kwargs["block_v"], kwargs["num_warps"]) == (2, 4)


@pytest.mark.parametrize(
    "field",
    [
        "block",
        "num_warps",
        "conv_block",
        "conv_block_tokens",
        "conv_num_warps",
        "conv_num_warps_prompt",
    ],
)
def test_a_delta_refuses_a_size_no_launch_can_take(field: str) -> None:
    config = PagedDelta.Config()
    setattr(config, field, 3)
    with pytest.raises(ValueError, match=f"{field} must be a positive power of two"):
        config.make()


def test_the_fakes_declare_each_output() -> None:
    x = torch.empty(2, 21)
    slots = torch.zeros(2, dtype=torch.long)
    mixed = paged_delta_kernel._convolve_slots_fake(
        x,
        torch.empty(4, 21, 2),
        # The 1: GatedDeltaNet's conv1d groups by channel, so each has one input.
        torch.empty(21, 1, 3, dtype=torch.float64),
        slots,
        torch.arange(3, dtype=torch.int32),
        block=256,
        block_tokens=16,
        num_warps=1,
        num_warps_prompt=4,
    )
    assert (mixed.shape, mixed.dtype) == (x.shape, x.dtype)
    out = paged_delta_kernel._step_slots_fake(
        x,
        torch.empty(4, 3, 8, 5),
        g=torch.empty(2, 3),
        beta=torch.empty(2, 3),
        slots=slots,
        block=64,
        num_warps=2,
    )
    assert (out.shape, out.dtype) == ((2, 3, 5), x.dtype)


class _Recorded:
    """A jitted kernel's stand-in: each launch's grid and named arguments, recorded."""

    def __init__(
        self,
        launches: list[tuple[tuple[int, ...], dict[str, object]]],
    ) -> None:
        self.launches = launches

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        return functools.partial(self._launch, grid)

    def _launch(self, grid: tuple[int, ...], *args: object, **kwargs: object) -> None:
        del args
        self.launches.append((grid, kwargs))


def _stepped(
    qkv: Tensor,
    state: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
) -> tuple[Tensor, Tensor]:
    """Step gathered states ``[B, H_v, D_k, D_v]`` by priml's torch rule."""
    rows, heads_v, dim_k, dim_v = state.shape
    keyed = (qkv.shape[1] - heads_v * dim_v) // 2
    q, k, v = qkv.split((keyed, keyed, heads_v * dim_v), dim=1)
    repeats = heads_v * dim_k // keyed
    q, k = (
        t.reshape(rows, 1, -1, dim_k).repeat_interleave(repeats, dim=2) for t in (q, k)
    )
    out, final = recurrent_gated_delta_rule(
        q,
        k,
        v.reshape(rows, 1, heads_v, dim_v),
        g=g[:, None],
        beta=beta[:, None],
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert final is not None
    return out[:, 0], final


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
