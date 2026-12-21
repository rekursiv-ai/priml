"""Tests for the one-pass Gumbel-max draw, its kernel interpreted on the CPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest
import torch

from priml.inference import gumbel_draw
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Sequence


def test_off_an_nvidia_gpu_the_draw_follows_the_tempered_softmax(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over 4,000 draws each share sits within 4 standard errors of its probability."""
    launch = Mock()
    monkeypatch.setattr(gumbel_draw, "_launch", launch)
    torch.manual_seed(0)
    logits = torch.tensor([1.0, 0.5, 0.0])
    tokens = gumbel_draw.gumbel_draw(logits.expand(4000, 3), temperature=0.5)
    share = torch.bincount(tokens, minlength=3) / 4000
    torch.testing.assert_close(share, (logits / 0.5).softmax(-1), atol=0.03, rtol=0)
    launch.assert_not_called()


def test_on_an_nvidia_gpu_the_kernel_draws_with_two_keys_from_torch_s_generator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two keys, no more: the generator then stands where two draws leave it."""
    drawn = torch.tensor([1])
    launch = Mock(return_value=drawn)
    monkeypatch.setattr(gumbel_draw, "_launch", launch)
    monkeypatch.setattr(gumbel_draw, "_on_nvidia", Mock(return_value=True))
    logits = torch.zeros(2, 3)
    torch.manual_seed(7)
    keys = cast("Sequence[int]", torch.randint(0, 2**31, (2,)).tolist())
    after = torch.randint(0, 2**31, (1,))
    torch.manual_seed(7)
    assert gumbel_draw.gumbel_draw(logits, temperature=0.5) is drawn
    launch.assert_called_once_with(logits, temperature=0.5, keys=(keys[0], keys[1]))
    assert torch.equal(torch.randint(0, 2**31, (1,)), after)


def test_each_key_fits_the_kernel_s_int32_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over 32 draws every key is below 2**31; keys up to 2**32 would pass half."""
    launch = Mock(return_value=torch.tensor([1]))
    monkeypatch.setattr(gumbel_draw, "_launch", launch)
    monkeypatch.setattr(gumbel_draw, "_on_nvidia", Mock(return_value=True))
    for _ in range(32):
        gumbel_draw.gumbel_draw(torch.zeros(2, 3), temperature=1.0)
    keys = [
        key
        for call in launch.call_args_list
        for key in cast("tuple[int, int]", call.kwargs["keys"])
    ]
    assert len(keys) == 64
    assert max(keys) < 2**31


@pytest.mark.parametrize(
    ("device", "hip", "expected"),
    [("cuda", None, True), ("cpu", None, False), ("cuda", "6.2", False)],
)
def test_only_an_nvidia_gpu_runs_the_kernel(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device: str,
    hip: str | None,
    expected: bool,
) -> None:
    """ROCm calls its GPUs ``cuda`` too; libdevice and its PTX are NVIDIA's."""
    monkeypatch.setattr(torch.version, "hip", hip)
    assert gumbel_draw._on_nvidia(torch.device(device)) is expected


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
    with triton_interpreter(gumbel_draw._kernels):
        tokens = gumbel_draw._launch(logits, temperature=0.7, keys=(5, 11), block=4)
    assert tokens.tolist() == [9, 2, 6]
    assert tokens.dtype == torch.long


def test_the_kernel_s_draws_follow_the_seed() -> None:
    """Uniform rows: the same keys draw the same tokens, either key changed others."""
    logits = torch.zeros(6, 7)
    with triton_interpreter(gumbel_draw._kernels):
        draws = [
            gumbel_draw._launch(logits, temperature=1.0, keys=keys, block=4).tolist()
            for keys in [(5, 11), (5, 11), (6, 11), (5, 12)]
        ]
    assert draws[0] == draws[1]
    assert draws[2] != draws[0]
    assert draws[3] != draws[0]


@pytest.mark.gpu_triton
@pytest.mark.gpu_torch_cuda
def test_on_a_gpu_the_kernel_draws_the_tempered_softmax_across_blocks() -> None:
    """200,000 rows of 9,000 tokens, three of them live in three different blocks of
    4,096: each share within 4 standard errors (0.0045) of its probability.
    """
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    torch.manual_seed(0)
    live = torch.tensor([0, 4_100, 8_999], device="cuda")
    logits = torch.full((200_000, 9_000), -torch.inf, device="cuda").bfloat16()
    logits[:, live] = torch.tensor([1.0, 0.5, 0.0], device="cuda").bfloat16()
    tokens = gumbel_draw.gumbel_draw(logits, temperature=0.5)
    share = torch.stack([(tokens == token).float().mean() for token in live])
    expected = (torch.tensor([1.0, 0.5, 0.0], device="cuda") / 0.5).softmax(-1)
    torch.testing.assert_close(share, expected, atol=0.0045, rtol=0)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
