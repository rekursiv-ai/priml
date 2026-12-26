"""Tests for ``gumbel_max``'s Triton kernel, interpreted on the CPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import functools
import math

import pytest
import torch

from priml.math import gumbel_kernel
from priml.math.probability import gumbel_max
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor


def test_the_kernel_draws_with_two_keys_from_torch_s_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two keys, no more: the generator then stands where two draws leave it. Leading
    axes flatten into the kernel's rows and come back.
    """
    launch = Mock(return_value=torch.tensor([2, 0, 1, 1, 0, 2]))
    monkeypatch.setattr(gumbel_kernel, "_launch", launch)
    logits = torch.randn(2, 3, 4)
    torch.manual_seed(7)
    keys = cast("Sequence[int]", torch.randint(0, 2**31, (2,)).tolist())
    after = torch.randint(0, 2**31, (1,))
    torch.manual_seed(7)
    drawn = gumbel_kernel.gumbel_max_triton(logits, temperature=0.5)
    assert drawn.tolist() == [[2, 0, 1], [1, 0, 2]]
    (rows,) = cast("tuple[Tensor]", launch.call_args.args)
    assert torch.equal(rows, logits.reshape(2 * 3, 4))
    assert launch.call_args.kwargs == {"temperature": 0.5, "keys": (keys[0], keys[1])}
    assert torch.equal(torch.randint(0, 2**31, (1,)), after)


def test_each_key_fits_the_kernel_s_int32_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over 32 draws every key is below 2**31; keys up to 2**32 would pass half."""
    launch = Mock(return_value=torch.tensor([1, 0]))
    monkeypatch.setattr(gumbel_kernel, "_launch", launch)
    for _ in range(32):
        gumbel_kernel.gumbel_max_triton(torch.zeros(2, 3), temperature=1.0)
    keys = [
        key
        for call in launch.call_args_list
        for key in cast("tuple[int, int]", call.kwargs["keys"])
    ]
    assert len(keys) == 64
    assert max(keys) < 2**31


def test_blocks_of_4096_keep_float32_scores_and_int32_indices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """bfloat16 logits of 8,193 tokens: three blocks, each keeping its best score in
    float32 and its index in int32, scaled by log2(e) / T.
    """
    launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(gumbel_kernel, "_kernels", lambda: _Recorded(launches))
    gumbel_kernel._launch(
        torch.zeros(2, 8_193, dtype=torch.bfloat16),
        temperature=0.7,
        keys=(5, 11),
    )
    ((grid, (_, best, where), kwargs),) = launches
    assert grid == (2, 3)
    assert (cast("Tensor", best).dtype, cast("Tensor", where).dtype) == (
        torch.float32,
        torch.int32,
    )
    assert kwargs["scale"] == math.log2(math.e) / 0.7
    assert kwargs["block"] == 4_096


def test_the_kernel_finds_a_row_s_best_token_in_any_block() -> None:
    """Blocks of 4 over 10 tokens: the third block holds 2, and a masked token,
    ``-inf``, never wins.
    """
    logits = torch.full((3, 10), -torch.inf)
    logits[0, 9] = 0.0
    logits[1, 2] = 0.0
    logits[1, 5] = -60.0
    logits[2, 6] = 60.0
    logits[2, :6] = 0.0
    with triton_interpreter(gumbel_kernel._kernels, gumbel_kernel._join_kernels):
        tokens = gumbel_kernel._launch(logits, temperature=0.7, keys=(5, 11), block=4)
    assert tokens.tolist() == [9, 2, 6]
    assert tokens.dtype == torch.long


def test_the_kernel_steps_by_the_stride_of_a_slice_of_wider_rows() -> None:
    wider = torch.tensor([[0.0, 60.0, 0.0, 1_000.0], [60.0, 0.0, 0.0, 1_000.0]])
    with triton_interpreter(gumbel_kernel._kernels):
        tokens = gumbel_kernel._launch(
            wider[:, :3],
            temperature=0.7,
            keys=(5, 11),
            block=2,
        )
    assert tokens.tolist() == [1, 0]


def test_the_kernel_s_draws_follow_the_seed() -> None:
    """Uniform rows: the same keys draw the same tokens, either key changed others."""
    logits = torch.zeros(6, 7)
    with triton_interpreter(gumbel_kernel._kernels, gumbel_kernel._join_kernels):
        draws = [
            gumbel_kernel._launch(logits, temperature=1.0, keys=keys, block=4).tolist()
            for keys in [(5, 11), (5, 11), (6, 11), (5, 12)]
        ]
    assert draws[0] == draws[1]
    assert draws[2] != draws[0]
    assert draws[3] != draws[0]


def test_the_join_scores_the_drawn_token_against_every_block_a_masked_one_too() -> None:
    """Blocks of 4 over 10 bfloat16 tokens, the second all masked: the same keys draw
    the same tokens as the plain join, and each scores ``log_softmax(x / T)`` there.
    """
    logits = torch.randn(3, 10, generator=torch.Generator().manual_seed(2)).bfloat16()
    logits[:, 4:8] = -torch.inf
    with triton_interpreter(gumbel_kernel._kernels, gumbel_kernel._join_kernels):
        alone = gumbel_kernel._launch(logits, temperature=0.7, keys=(5, 11), block=4)
        index, log_prob = gumbel_kernel._launch_log_prob(
            logits,
            temperature=0.7,
            keys=(5, 11),
            block=4,
        )
    assert torch.equal(index, alone)
    expected = (logits.float() / 0.7).log_softmax(-1).gather(-1, alone[:, None])
    torch.testing.assert_close(log_prob, expected.squeeze(-1))


def test_a_draw_s_log_probability_is_the_tempered_log_softmax_at_it() -> None:
    """The same seed draws the same tokens as ``gumbel_max_triton``; leading axes
    flatten into rows and come back.
    """
    logits = torch.randn(
        2,
        3,
        10,
        generator=torch.Generator().manual_seed(2),
    ).bfloat16()
    with triton_interpreter(gumbel_kernel._kernels, gumbel_kernel._join_kernels):
        torch.manual_seed(7)
        drawn = gumbel_kernel.gumbel_max_triton(logits, temperature=0.7)
        torch.manual_seed(7)
        index, log_prob = gumbel_kernel.gumbel_max_log_prob_triton(
            logits,
            temperature=0.7,
        )
    assert torch.equal(index, drawn)
    expected = (logits.float() / 0.7).log_softmax(-1).gather(-1, drawn[..., None])
    torch.testing.assert_close(log_prob, expected.squeeze(-1))


def test_at_temperature_0_the_kernel_takes_the_likeliest_token_and_no_key() -> None:
    """Blocks of 4 over 10 tokens: each row's argmax, scored untempered; the default
    generator stands where it stood.
    """
    logits = torch.randn(3, 10, generator=torch.Generator().manual_seed(4)).bfloat16()
    torch.manual_seed(7)
    after = torch.randint(0, 2**31, (1,))
    torch.manual_seed(7)
    with triton_interpreter(gumbel_kernel._kernels, gumbel_kernel._join_kernels):
        index, log_prob = gumbel_kernel.gumbel_max_log_prob_triton(
            logits,
            temperature=0,
        )
    assert torch.equal(torch.randint(0, 2**31, (1,)), after)
    assert torch.equal(index, logits.argmax(-1))
    expected = logits.float().log_softmax(-1).gather(-1, index[:, None])
    torch.testing.assert_close(log_prob, expected.squeeze(-1))


@pytest.mark.gpu_triton
@pytest.mark.gpu_torch_cuda
def test_on_a_gpu_gumbel_max_draws_the_tempered_softmax_across_blocks() -> None:
    """Through the kernel, 200,000 rows of 9,000 tokens, three of them live in three different blocks of
    4,096: each share within 4 standard errors (0.0045) of its probability.
    """
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    torch.manual_seed(0)
    live = torch.tensor([0, 4_100, 8_999], device="cuda")
    logits = torch.full((200_000, 9_000), -torch.inf, device="cuda").bfloat16()
    logits[:, live] = torch.tensor([1.0, 0.5, 0.0], device="cuda").bfloat16()
    tokens = gumbel_max(logits, temperature=0.5)
    share = torch.stack([(tokens == token).float().mean() for token in live])
    expected = (torch.tensor([1.0, 0.5, 0.0], device="cuda") / 0.5).softmax(-1)
    torch.testing.assert_close(share, expected, atol=0.0045, rtol=0)


class _Recorded:
    """A jitted kernel's stand-in: each launch's grid and arguments, recorded."""

    def __init__(
        self,
        launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]],
    ) -> None:
        self.launches = launches

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        return functools.partial(self._launch, grid)

    def _launch(self, grid: tuple[int, ...], *args: object, **kwargs: object) -> None:
        self.launches.append((grid, args, kwargs))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
