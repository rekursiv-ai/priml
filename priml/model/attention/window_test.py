"""Tests for attention module."""

from __future__ import annotations

from pathlib import Path
from typing import Final, override

import math

from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.attention.kernel import Sdpa
from priml.model.attention.window import (
    causal_chunk_mask,
    combined_mask,
    layer_window,
    segment_mask,
    window_mask,
    window_sizes,
)
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_text_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


class _Window(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return _window_contract(x)


def _window_contract(x: Tensor) -> Tensor:
    local = window_mask(x, x, window=2)
    chunk = causal_chunk_mask(x[..., -2:, :, :], x)
    assert local is not None
    assert chunk is not None
    return torch.cat([local.flatten(), chunk.flatten()])


def test_window_sizes_always_end_long() -> None:
    """The last layer predicts the next token, so it must see everything."""
    assert window_sizes(num_layers=5, max_seq_len=64, pattern="SSSL") == [
        32,
        32,
        32,
        64,
        64,
    ]


def test_layer_window_flattens_nested_depth_index() -> None:
    assert (
        layer_window(depth_index=((1, 2), (1, 2)), max_seq_len=64, pattern="SSSL") == 64
    )


def test_layer_window_rejects_unspecified_depth_index() -> None:
    with pytest.raises(
        ValueError,
        match=r"^depth_index must specify a stack position\.$",
    ):
        layer_window(depth_index=(), max_seq_len=64, pattern="SSSL")


def test_layer_window_uses_floor_for_odd_short_context() -> None:
    assert layer_window(depth_index=((0, 2),), max_seq_len=9, pattern="SL") == 4


def test_window_sizes_rejects_an_unknown_symbol() -> None:
    """A typo would otherwise cycle silently into a KeyError per layer."""
    with pytest.raises(ValueError, match="only S and L"):
        window_sizes(num_layers=2, max_seq_len=8, pattern="SX")


def test_a_window_admits_its_own_position_and_w_before_it() -> None:
    """``<=``, not ``<``.

    A fused kernel's ``window_size=(w, 0)`` admits w keys of history IN
    ADDITION to the query's own, so the exclusive form attends to one key fewer
    per row -- a different model rather than a rounding difference.
    """
    q = k = torch.zeros(2, 8, 3, 4)
    mask = window_mask(q, k, window=2)
    assert mask is not None
    admitted = torch.isfinite(mask)
    assert admitted[5].tolist() == [False, False, False, True, True, True, False, False]


def test_zero_window_admits_only_current_key() -> None:
    q = torch.zeros(2, 4, 3, 5)
    k = torch.zeros(2, 7, 3, 5)
    mask = window_mask(q, k, window=0)
    assert mask is not None
    assert mask.tolist() == [
        [
            float("-inf"),
            float("-inf"),
            float("-inf"),
            0.0,
            float("-inf"),
            float("-inf"),
            float("-inf"),
        ],
        [
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            0.0,
            float("-inf"),
            float("-inf"),
        ],
        [
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            0.0,
            float("-inf"),
        ],
        [
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            float("-inf"),
            0.0,
        ],
    ]


def test_combined_mask_without_window_preserves_causal_flag() -> None:
    q = torch.zeros(2, 4, 3, 5)
    mask, is_causal = combined_mask(q, q, is_causal=True, attn_mask=None, window=-1)
    assert mask is None
    assert is_causal is True


def test_combined_window_mask_disables_kernel_causal_flag() -> None:
    q = torch.zeros(2, 4, 3, 5)
    mask, is_causal = combined_mask(q, q, is_causal=True, attn_mask=None, window=1)
    assert mask is not None
    assert mask.tolist() == [
        [0.0, float("-inf"), float("-inf"), float("-inf")],
        [0.0, 0.0, float("-inf"), float("-inf")],
        [float("-inf"), 0.0, 0.0, float("-inf")],
        [float("-inf"), float("-inf"), 0.0, 0.0],
    ]
    assert is_causal is False


def test_combined_mask_folds_causality_into_a_callers_mask() -> None:
    q = torch.zeros(2, 5, 3, 4)
    # Attention requires square [sequence, sequence] masks.
    caller_mask = torch.zeros(5, 5)
    caller_mask[:, 0] = float("-inf")
    mask, is_causal = combined_mask(
        q,
        q,
        is_causal=True,
        attn_mask=caller_mask,
        window=-1,
    )
    assert mask is not None
    assert not is_causal
    assert mask.tolist() == [
        [float("-inf"), float("-inf"), float("-inf"), float("-inf"), float("-inf")],
        [float("-inf"), 0.0, float("-inf"), float("-inf"), float("-inf")],
        [float("-inf"), 0.0, 0.0, float("-inf"), float("-inf")],
        [float("-inf"), 0.0, 0.0, 0.0, float("-inf")],
        [float("-inf"), 0.0, 0.0, 0.0, 0.0],
    ]


def test_the_package_fill_is_negative_infinity() -> None:
    """Every mask this module builds fills with ``-inf``, never ``finfo.min``.

    The two are not interchangeable once a row is fully masked: finite fills
    leave a uniform average, ``-inf`` beside a finite fill makes the finite
    entry win outright. One fill per package, or the combination is a bug.
    """
    q = torch.zeros(4, 3, 2)
    k = torch.zeros(8, 3, 2)
    windowed = window_mask(q, k, window=1)
    chunked = causal_chunk_mask(q, k)
    assert windowed is not None
    assert chunked is not None
    for mask in (windowed, chunked):
        assert set(mask.unique().tolist()) == {0.0, float("-inf")}
    assert chunked.tolist() == [
        [0.0, 0.0, 0.0, 0.0, 0.0, float("-inf"), float("-inf"), float("-inf")],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("-inf"), float("-inf")],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float("-inf")],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]


def test_causal_chunk_mask_is_none_when_query_and_key_lengths_match() -> None:
    """The square case is the one ``is_causal`` already handles."""
    q = torch.zeros(2, 4, 3, 5)
    assert causal_chunk_mask(q, q) is None


def test_fully_masked_row_semantics_differ_by_fill() -> None:
    """Pin the softmax behaviour the fill convention rests on.

    A row filled entirely with ``finfo.min`` averages uniformly; one finite
    fill among ``-inf`` takes all the weight. Any caller mixing the two gets
    the second, which is why the package uses one fill.
    """
    finite = torch.finfo(torch.float32).min
    uniform = torch.tensor([finite] * 4).softmax(-1)
    torch.testing.assert_close(uniform, torch.full((4,), 0.25))
    mixed = torch.tensor([finite, -math.inf, -math.inf, -math.inf]).softmax(-1)
    torch.testing.assert_close(mixed, torch.tensor([1.0, 0.0, 0.0, 0.0]))


def test_a_window_reaching_the_context_needs_no_mask() -> None:
    """Masking there costs a kernel dispatch and admits exactly the same keys."""
    q = k = torch.zeros(2, 8, 3, 4)
    assert window_mask(q, k, window=8) is None
    assert window_mask(q, k, window=-1) is None


def test_masks_preserve_the_query_device_and_dtype() -> None:
    q = torch.empty(2, 4, 3, 5, device="meta", dtype=torch.float64)
    k = torch.empty(2, 7, 3, 5, device="meta", dtype=torch.float64)
    masks = (
        window_mask(q, k, window=2),
        causal_chunk_mask(q, k),
        combined_mask(
            q,
            k,
            is_causal=True,
            attn_mask=torch.zeros(4, 7, device="meta", dtype=torch.float64),
            window=2,
        )[0],
    )
    for mask in masks:
        assert mask is not None
        assert mask.device.type == "meta"
        assert mask.dtype == torch.float64

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        float32 = torch.zeros(4, 3, 2, 6, dtype=torch.float32)
        mask, _ = combined_mask(
            float32,
            torch.zeros(4, 5, 2, 6, dtype=torch.float32),
            is_causal=True,
            attn_mask=torch.zeros(3, 5, dtype=torch.float32),
            window=2,
        )
    finally:
        torch.set_default_dtype(default_dtype)
    assert mask is not None
    assert mask.dtype == torch.float32


def test_combined_mask_window_is_bottom_right_aligned() -> None:
    q = torch.zeros(4, 3, 2, 6)
    k = torch.zeros(4, 5, 2, 6)
    mask, is_causal = combined_mask(
        q,
        k,
        is_causal=False,
        attn_mask=torch.zeros(3, 5),
        window=0,
    )
    assert mask is not None
    assert not is_causal
    assert mask.tolist() == [
        [float("-inf"), float("-inf"), 0.0, float("-inf"), float("-inf")],
        [float("-inf"), float("-inf"), float("-inf"), 0.0, float("-inf")],
        [float("-inf"), float("-inf"), float("-inf"), float("-inf"), 0.0],
    ]


def test_a_window_and_is_causal_together_are_accepted() -> None:
    """SDPA refuses a mask beside ``is_causal``, and the window IS a mask.

    Every windowed caller passes both -- the window is the recipe, the causal
    flag is the model -- so a kernel forwarding them unchanged raises
    ``Explicit attn_mask should not be set when is_causal=True``.

    Pinned to the MATH backend, which is the only one that refuses: flash
    accepts both and silently ignores the flag, so a test at free dispatch
    passes on a kernel that is broken for every caller pinning MATH -- the bfb
    harness among them.
    """
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 8, 3, 4) for _ in range(3))
    with sdpa_kernel(SDPBackend.MATH):
        windowed = Sdpa()(q, k, v, is_causal=True, window=3)
        torch.testing.assert_close(
            windowed,
            Sdpa()(q, k, v, is_causal=False, window=3),
            rtol=0,
            atol=0,
        )


def test_window_text(regenerate_golden: bool) -> None:
    output = _window_contract(torch.zeros(2, 4, 3, 5))
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="window",
        rendered=repr(output.tolist()),
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_window_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="window",
        build_module=lambda: _Window().to(device),
        # Sequence 4 is required: window=2 must produce a partial mask.
        build_input=lambda: weyl_randn(2, 3, 4, 5),
        seed=0,
    )


def test_a_segment_mask_is_causal_within_segments_only() -> None:
    cu_seqlens = torch.tensor([0, 2, 3, 3, 5, 6], dtype=torch.int32)
    mask = segment_mask(cu_seqlens, rows=2, length=3)
    first = [[True, False, False], [True, True, False], [False, False, True]]
    assert mask.tolist() == [first, first]


def test_a_segment_mask_window_admits_that_many_earlier_keys() -> None:
    cu_seqlens = torch.tensor([0, 4, 5], dtype=torch.int32)
    mask = segment_mask(cu_seqlens, rows=1, length=5, window=1)
    assert mask[0].tolist() == [
        [True, False, False, False, False],
        [True, True, False, False, False],
        [False, True, True, False, False],
        [False, False, True, True, False],
        [False, False, False, False, True],
    ]


def test_a_zero_segment_mask_window_admits_only_the_query_itself() -> None:
    cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
    mask = segment_mask(cu_seqlens, rows=2, length=3, window=0)
    # segment_mask is square over a row's queries and keys.
    assert torch.equal(mask, torch.eye(3, dtype=torch.bool).expand(2, 3, 3))


def test_a_segment_mask_is_built_beside_its_boundaries() -> None:
    with fake_accelerator("segment_mask") as device:
        cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32, device=device)
        mask = segment_mask(cu_seqlens, rows=2, length=3, window=1)
    assert mask.device.type == device.type


def test_a_lone_layer_sees_the_whole_context() -> None:
    assert window_sizes(num_layers=1, max_seq_len=8, pattern="S") == [8]


@pytest.mark.parametrize("num_layers", [0, -2])
def test_window_sizes_rejects_empty_stack(num_layers: int) -> None:
    with pytest.raises(ValueError, match="num_layers"):
        window_sizes(num_layers=num_layers, max_seq_len=8, pattern="SL")


def test_window_causality_does_not_depend_on_context_coverage() -> None:
    query = torch.randn(2, 4, 3, 5)
    with sdpa_kernel(SDPBackend.MATH):
        limited = Sdpa()(query, query, query, is_causal=False, window=3)
        full = Sdpa()(query, query, query, is_causal=False, window=4)
    torch.testing.assert_close(limited, full, rtol=0, atol=0)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
