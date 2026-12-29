"""Tests for the attention kernels: Sdpa, SdpaTorch and the SdpaNaive reference."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast, override
from unittest.mock import Mock

import itertools

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional
from torch.nn.attention import SDPBackend, sdpa_kernel

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention import flash, kernel
from priml.model.attention.kernel import (
    Sdpa,
    SdpaNaive,
    SdpaPaged,
    SdpaTorch,
    WithoutCudnn,
    divide_by_root,
    multiply_by_inverse_root,
)
from priml.model.attention.paged_decode_kernel import PagedDecode
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent

CU_SEQLENS: Final = (0, 3, 7, 8, 8, 8, 12, 16)
"""Two rows of 8: segments of 3, 4 and 1, two empty ones, then 4 and 4."""

PAGES: Final = 9
PAGE_SIZE: Final = 3
PAGE_TABLE: Final = ((4, 0, 7, 2), (5, 1, 6, 3))
"""Two sequences of four 3-token pages, scattered over the pool."""

SEQUSED_K: Final = (5, 11)
"""Keys each sequence holds: a partial second page, and a partial fourth."""


class _Kernel(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.anchor = nn.Parameter(torch.zeros(()))

    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return cast(Tensor, self.inner(q, k, v, is_causal=True, window=2))


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("sdpa", Sdpa.Config()),
        ("sdpa_torch", SdpaTorch.Config()),
        ("sdpa_naive", SdpaNaive.Config()),
    ],
)
def test_kernel_config_pprint(
    name: str,
    config: Sdpa.Config | SdpaTorch.Config | SdpaNaive.Config,
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        config=config,
    )


def test_sdpa_forward():
    kernel = Sdpa.Config().make()
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    out = kernel(q, k, v)
    assert out.shape == (2, 4, 8, 16)


def test_sdpa_naive_forward():
    kernel = SdpaNaive.Config().make()
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    out = kernel(q, k, v)
    assert out.shape == (2, 4, 8, 16)


def test_naive_matches_sdpa_noncausal():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    sdp = Sdpa()(q, k, v)
    eager = SdpaNaive()(q, k, v)
    assert torch.allclose(sdp, eager, atol=1e-6)


def test_naive_matches_sdpa_causal():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    sdp = Sdpa()(q, k, v, is_causal=True)
    eager = SdpaNaive()(q, k, v, is_causal=True)
    assert torch.allclose(sdp, eager, atol=1e-6)


def test_naive_causal_masking() -> None:
    """Verify future tokens don't influence past positions."""
    kernel = SdpaNaive()
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 3, 8)
    v = torch.randn(2, 4, 3, 8)
    out_full = kernel(q, k, v, is_causal=True)
    k2, v2 = k.clone(), v.clone()
    k2[:, 3, :, :] = 999.0
    v2[:, 3, :, :] = 999.0
    out_mod = kernel(q, k2, v2, is_causal=True)
    assert torch.equal(out_full[:, 0, :, :], out_mod[:, 0, :, :])


def test_naive_matches_sdpa_causal_non_square() -> None:
    """Match Sdpa's non-square causal masking against SdpaNaive's reference.

    Asserts a 3-token query against a 5-token key cache produces numerically
    close output for both kernels under ``is_causal=True``.
    """
    torch.manual_seed(0)
    q = torch.randn(2, 3, 4, 16)
    k = torch.randn(2, 5, 4, 16)
    v = torch.randn(2, 5, 4, 16)
    sdp = Sdpa()(q, k, v, is_causal=True)
    eager = SdpaNaive()(q, k, v, is_causal=True)
    assert torch.allclose(sdp, eager, atol=1e-6)


@pytest.mark.parametrize(
    "config",
    [Sdpa.Config(), SdpaTorch.Config(), SdpaNaive.Config()],
)
@pytest.mark.parametrize(
    ("query_length", "window", "expected"),
    [
        (1, -1, (8.0,)),
        (1, 0, (20.0,)),
        (1, 1, (16.0,)),
        (2, -1, (4.0, 8.0)),
        (2, 0, (12.0, 20.0)),
        (2, 1, (6.0, 16.0)),
        (3, -1, (0.0, 4.0, 8.0)),
        (3, 0, (0.0, 12.0, 20.0)),
        (3, 1, (0.0, 6.0, 16.0)),
    ],
)
def test_cached_kernel_matches_independent_prefix_means(
    config: Sdpa.Config | SdpaTorch.Config | SdpaNaive.Config,
    query_length: int,
    window: int,
    expected: tuple[float, ...],
) -> None:
    values = (
        torch.stack([torch.full((3, 5), value) for value in (0.0, 0.0, 12.0, 20.0)])
        .unsqueeze(0)
        .expand(2, -1, -1, -1)
    )
    queries = torch.zeros(2, query_length, 3, 5)
    keys = torch.zeros_like(values)
    with sdpa_kernel(SDPBackend.MATH):
        actual = config.make()(queries, keys, values, is_causal=True, window=window)
    expected_output = torch.tensor(expected)[:, None, None].expand(2, -1, 3, 5)
    assert torch.equal(actual, expected_output)


def test_the_kernels_agree_when_causality_and_a_mask_are_both_supplied() -> None:
    """A caller's mask must not silently switch causality off in one kernel.

    SDPA refuses ``is_causal`` beside ``attn_mask``, so the fused kernel used to
    drop causality whenever a mask arrived while the naive kernel kept it. The
    two are one algorithm: both fold causality into the mask.
    """
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 6, 3, 8) for _ in range(3))
    # A padding mask that fills only INSIDE the causal cone and trusts
    # ``is_causal`` for the rest -- the Qwen 3.5 shape. Key 1, not key 0, so
    # every query keeps at least one admissible key.
    mask = torch.zeros(6, 6)
    mask[:, 1] = float("-inf")
    fused = Sdpa()(q, k, v, is_causal=True, attn_mask=mask)
    naive = SdpaNaive()(q, k, v, is_causal=True, attn_mask=mask)
    torch.testing.assert_close(fused, naive, rtol=1e-5, atol=1e-5)
    k2, v2 = k.clone(), v.clone()
    k2[:, -1] = 999.0
    v2[:, -1] = 999.0
    assert torch.equal(
        Sdpa()(q, k, v, is_causal=True, attn_mask=mask)[:, :-1],
        Sdpa()(q, k2, v2, is_causal=True, attn_mask=mask)[:, :-1],
    )


def test_the_kernels_agree_on_a_windowed_forward() -> None:
    """The fused and manual kernels are one algorithm.

    A window cannot change only one of them.
    """
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 16, 4, 8) for _ in range(3))
    fused = Sdpa()(q, k, v, is_causal=True, window=3)
    naive = SdpaNaive()(q, k, v, is_causal=True, window=3)
    torch.testing.assert_close(fused, naive, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "config",
    [Sdpa.Config(), SdpaTorch.Config(), SdpaNaive.Config()],
)
@pytest.mark.parametrize("query_length", [1, 3])
def test_the_kernels_group_key_heads_as_copied_heads(
    config: Sdpa.Config | SdpaTorch.Config | SdpaNaive.Config,
    query_length: int,
) -> None:
    """Query head ``h`` reads key head ``h // groups``, as a head-major copy pairs them."""
    torch.manual_seed(0)
    q = torch.randn(3, query_length, 4, 8)
    k, v = (torch.randn(3, 5, 2, 8) for _ in range(2))
    copied = (t.repeat_interleave(2, dim=-2) for t in (k, v))
    kernel = config.make()
    torch.testing.assert_close(
        kernel(q, k, v, is_causal=True),
        kernel(q, *copied, is_causal=True),
    )


def test_a_single_causal_query_takes_sdpas_unmasked_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decode query is the cache's last position, so no mask keeps flash eligible."""
    calls: list[tuple[Tensor | None, bool, bool]] = []
    sdpa = functional.scaled_dot_product_attention

    def spy(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        attn_mask: Tensor | None,
        dropout_p: float,
        is_causal: bool,
        scale: float | None,
        enable_gqa: bool,
    ) -> Tensor:
        calls.append((attn_mask, is_causal, enable_gqa))
        return sdpa(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    monkeypatch.setattr(functional, "scaled_dot_product_attention", spy)
    # One query: the case Sdpa.forward sends down SDPA's unmasked path.
    q = torch.randn(3, 1, 4, 8)
    k, v = (torch.randn(3, 5, 2, 8) for _ in range(2))
    Sdpa()(q, k, v, is_causal=True)
    assert calls == [(None, False, True)]


@pytest.mark.parametrize(
    "config",
    [SdpaNaive.Config(), SdpaTorch.Config(), Sdpa.Config()],
)
def test_kernel_traces_on_fake_tensors(
    config: SdpaNaive.Config | SdpaTorch.Config | Sdpa.Config,
) -> None:
    q, k, v = (torch.randn(2, 8, 3, 5, requires_grad=True) for _ in range(3))
    assert cost(config, q, k, v).params == 0


@pytest.mark.parametrize(
    "config",
    [SdpaNaive.Config(), SdpaTorch.Config(), Sdpa.Config()],
)
@pytest.mark.parametrize("window", [-1, 0, 1, 4, 8, 12])
def test_kernel_places_its_masks_on_the_inputs_device(
    config: SdpaNaive.Config | SdpaTorch.Config | Sdpa.Config,
    window: int,
) -> None:
    inputs = tuple(torch.randn(2, 8, 3, 5, requires_grad=True) for _ in range(3))
    assert_forward_placed(
        config.make(),
        inputs,
        lambda module, moved: cast(
            Tensor,
            module(*moved, is_causal=True, window=window),
        ),
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
@pytest.mark.parametrize(
    ("name", "kernel"),
    [("sdpa", Sdpa.Config()), ("sdpa_naive", SdpaNaive.Config())],
)
def test_kernel_bfb(
    device: str,
    name: str,
    kernel: Sdpa.Config | SdpaNaive.Config,
    regenerate_b4b: bool,
) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name=name,
        build_module=lambda: _Kernel(kernel.make()).to(device),
        build_input=lambda: tuple(weyl_randn(2, 3, 4, 5, salt=i) for i in range(3)),
        seed=0,
    )


@pytest.mark.parametrize("window", [-1, 0, 2])
@pytest.mark.parametrize("scale", [None, 0.3])
def test_sdpa_segments_attends_within_each_segment_with_grouped_heads(
    *,
    window: int,
    scale: float | None,
) -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q = torch.randn(2, 8, 6, 4)
    k, v = torch.randn(2, 8, 3, 4), torch.randn(2, 8, 3, 4)
    out = Sdpa.Config().make()(
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        window=window,
        scale=scale,
    )
    expected = _segment_reference(q, k, v, window=window, scale=scale)
    torch.testing.assert_close(out, expected)


def test_sdpa_segments_flattens_any_leading_axes_into_rows() -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q, k, v = (torch.randn(2, 8, 3, 4) for _ in range(3))
    kernel = Sdpa.Config().make()
    rows = kernel(q, k, v, cu_seqlens=cu_seqlens, record_max_logit=True)
    max_logit = kernel.max_logit
    nested = kernel(
        *(t.unflatten(0, (1, 2)) for t in (q, k, v)),
        cu_seqlens=cu_seqlens,
        record_max_logit=True,
    )
    torch.testing.assert_close(nested, rows.unflatten(0, (1, 2)))
    torch.testing.assert_close(kernel.max_logit, max_logit)


def test_sdpa_segments_records_the_exact_max_logit_of_admitted_pairs() -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q = torch.randn(2, 8, 6, 4)
    k = torch.randn(2, 8, 3, 4)
    # A key aligned with an earlier query scores only through the mask; the one
    # query that may attend it is zeroed.
    k[0, 2, 1] = 20 * q[0, 0, 3]
    q[0, 2] = 0
    # Query head 1 reads KV head 0 (SDPA's grouping), not KV head 1 (a tiling).
    k[0, 4, 0] = 5 * q[0, 5, 1]
    v = torch.randn(2, 8, 3, 4)
    kernel = Sdpa.Config().make()
    assert kernel.max_logit is None
    kernel(q, k, v, cu_seqlens=cu_seqlens)
    assert kernel.max_logit is None
    kernel(q, k, v, cu_seqlens=cu_seqlens, record_max_logit=True)
    expected = _segment_max_logit(q, k)
    unmasked = torch.einsum("bqhd,bkhd->bhqk", q, k.repeat_interleave(2, dim=-2))
    assert float(expected) < float(unmasked.amax() * 4**-0.5)
    assert kernel.max_logit is not None
    assert kernel.max_logit.dtype == torch.float32
    torch.testing.assert_close(kernel.max_logit, expected)


def test_sdpa_segments_scales_the_max_logit_it_records() -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q, k = torch.randn(2, 8, 6, 4), torch.randn(2, 8, 3, 4)
    kernel = Sdpa.Config().make()
    kernel(q, k, k, cu_seqlens=cu_seqlens, record_max_logit=True, scale=2.0)
    expected = _segment_max_logit(q, k) * (2.0 / 4**-0.5)
    torch.testing.assert_close(kernel.max_logit, expected)


@pytest.mark.parametrize("window", [-1, 0, 3])
@pytest.mark.parametrize("query_lengths", [(1, 1), (2, 4)])
def test_sdpa_segments_attends_each_sequence_over_its_pages(
    query_lengths: tuple[int, int],
    window: int,
) -> None:
    """Each sequence's queries are its last positions; its keys are scattered pages."""
    torch.manual_seed(0)
    k_pool, v_pool = (torch.randn(PAGES, PAGE_SIZE, 2, 6) for _ in range(2))
    q = torch.randn(sum(query_lengths), 4, 6)
    out = Sdpa.Config().make()(
        q,
        k_pool,
        v_pool,
        cu_seqlens=torch.tensor(
            [0, *itertools.accumulate(query_lengths)],
            dtype=torch.int32,
        ),
        seqused_k=torch.tensor(SEQUSED_K, dtype=torch.int32),
        page_table=torch.tensor(PAGE_TABLE, dtype=torch.int32),
        window=window,
        scale=0.3,
    )
    bounds = itertools.pairwise([0, *itertools.accumulate(query_lengths)])
    for pages, used, (start, end) in zip(PAGE_TABLE, SEQUSED_K, bounds, strict=True):
        k, v = (pool[list(pages)].flatten(0, 1)[:used] for pool in (k_pool, v_pool))
        torch.testing.assert_close(
            out[start:end],
            Sdpa()(q[start:end], k, v, is_causal=True, window=window, scale=0.3),
        )


def test_sdpa_over_pages_places_its_indices_and_reads_no_device_values() -> None:
    assert_forward_placed(
        Sdpa.Config().make(),
        (
            torch.randn(6, 4, 8),
            torch.randn(PAGES, PAGE_SIZE, 2, 8),
            torch.tensor([0, 2, 6], dtype=torch.int32),
            torch.tensor(SEQUSED_K, dtype=torch.int32),
            torch.tensor(PAGE_TABLE, dtype=torch.int32),
        ),
        _attend_pages,
    )


def _attend_pages(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Attend ``(q, pool, cu_seqlens, seqused_k, page_table)``, the pool as keys and values."""
    q, pool, cu_seqlens, seqused_k, page_table = inputs
    return cast(Sdpa, module)(
        q,
        pool,
        pool,
        cu_seqlens=cu_seqlens,
        seqused_k=seqused_k,
        page_table=page_table,
    )


@pytest.mark.parametrize(
    ("record_max_logit", "paged", "message"),
    [(True, True, "max_logit"), (False, False, "seqused_k, page_table and cu_seqlens")],
)
def test_sdpa_segments_over_pages_refuses_what_it_cannot_do(
    *,
    record_max_logit: bool,
    paged: bool,
    message: str,
) -> None:
    pool = torch.randn(PAGES, PAGE_SIZE, 2, 6)
    page_table = torch.tensor(PAGE_TABLE, dtype=torch.int32)
    with pytest.raises(ValueError, match=message):
        Sdpa.Config().make()(
            torch.randn(2, 4, 6),
            pool,
            pool,
            cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32),
            seqused_k=torch.tensor(SEQUSED_K, dtype=torch.int32),
            page_table=page_table if paged else None,
            record_max_logit=record_max_logit,
        )


def test_sdpa_paged_launches_its_decode_at_its_config_s_sizes() -> None:
    config = SdpaPaged.Config()
    config.decode.block = 32
    attention = config.make()
    assert attention.decode.config.block == 32
    assert Sdpa().decode.config.pformat() == PagedDecode.Config().pformat()


@pytest.mark.parametrize(
    ("is_causal", "attn_mask", "dropout_p"),
    [(False, None, 0.0), (True, torch.zeros(2, 3), 0.0), (True, None, 0.1)],
)
def test_sdpa_segments_refuses_what_its_segments_cannot_express(
    *,
    is_causal: bool,
    attn_mask: Tensor | None,
    dropout_p: float,
) -> None:
    q = torch.randn(2, 8, 3, 4)
    with pytest.raises(ValueError, match="causal"):
        Sdpa.Config().make()(
            q,
            q,
            q,
            cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32),
            is_causal=is_causal,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )


@pytest.mark.parametrize(
    ("capability", "dtype", "records", "call", "expected"),
    [
        (None, torch.bfloat16, False, "rows", "sdpa"),
        (None, torch.bfloat16, False, "segments", "segments"),
        (None, torch.bfloat16, False, "pages", "gather"),
        ((9, 0), torch.bfloat16, True, "rows", "flash"),
        ((9, 0), torch.float16, True, "segments", "flash"),
        ((9, 0), torch.bfloat16, False, "pages", "flash"),
        ((9, 0), torch.float32, False, "rows", "sdpa"),
        ((9, 0), torch.float32, False, "segments", "segments"),
        ((9, 0), torch.bfloat16, False, "masked rows", "sdpa"),
        ((12, 0), torch.bfloat16, False, "rows", "sdpa"),
        ((12, 0), torch.bfloat16, False, "segments", "flash"),
        ((12, 0), torch.bfloat16, True, "segments", "segments"),
        ((12, 0), torch.bfloat16, False, "pages", "flash"),
        ((12, 1), torch.bfloat16, True, "pages", "gather"),
    ],
)
def test_each_call_runs_where_it_is_fastest_and_its_gradients_are_right(
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability: tuple[int, int] | None,
    dtype: torch.dtype,
    records: bool,
    call: str,
    expected: str,
) -> None:
    """FlashAttention takes half-precision causal calls without a mask, on SM90
    and SM100 always, and on SM120 segments and pages that record no gradients.
    """
    monkeypatch.setattr(flash, "capability", Mock(return_value=capability))
    q, k, v = (
        torch.randn(2, 3, 4, 5, dtype=dtype, requires_grad=records) for _ in range(3)
    )
    assert (
        kernel._backend(
            q,
            k,
            v,
            packed=call in {"segments", "pages"},
            paged=call == "pages",
            plain=call != "masked rows",
        )
        == expected
    )


def test_recording_gradients_needs_autograd_on() -> None:
    """Under ``no_grad`` a leaf that requires gradients records none."""
    q = torch.randn(2, 3, 4, 5, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad(), pytest.MonkeyPatch.context() as patch:
        patch.setattr(flash, "capability", Mock(return_value=(12, 0)))
        assert kernel._backend(q, q, q, packed=True, paged=False, plain=True) == "flash"


def test_the_kernel_names_the_backend_each_call_ran() -> None:
    attention = Sdpa()
    q = torch.randn(2, 8, 3, 4)
    attention(q, q, q, is_causal=True)
    assert attention.backend == "sdpa"
    attention(q, q, q, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32))
    assert attention.backend == "segments"


def test_flash_calls_reach_its_backend_with_their_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows and segments go to ``flash.attention``, pages to ``flash.paged_attention``."""
    calls: list[tuple[object, ...]] = []

    def attention(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens: Tensor | None,
        window: int,
        scale: float | None,
    ) -> tuple[Tensor, Tensor]:
        del k, v
        calls.append(("attention", cu_seqlens is None, window, scale))
        return q + 1, torch.tensor([2.0, 3.0])

    def paged_attention(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens: Tensor,
        seqused_k: Tensor,
        page_table: Tensor,
        max_seqlen_q: int,
        window: int,
        scale: float | None,
        decode: PagedDecode,
        decode_rows: int,
    ) -> Tensor:
        del k, v, cu_seqlens, seqused_k, page_table
        calls.append(
            ("pages", max_seqlen_q, window, scale, decode is attn.decode, decode_rows),
        )
        return q - 1

    monkeypatch.setattr(kernel, "_backend", Mock(return_value="flash"))
    monkeypatch.setattr(flash, "attention", attention)
    monkeypatch.setattr(flash, "paged_attention", paged_attention)
    q = torch.randn(2, 8, 3, 4)
    attn = Sdpa()
    torch.testing.assert_close(
        attn(q, q, q, is_causal=True, window=2, scale=0.5),
        q + 1,
    )
    assert attn.max_logit is None
    segments = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    attn(q, q, q, cu_seqlens=segments, record_max_logit=True)
    assert attn.max_logit is not None
    assert float(attn.max_logit) == 3.0
    pool = torch.randn(PAGES, PAGE_SIZE, 3, 4)
    out = attn(
        q[0, :2],
        pool,
        pool,
        cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32),
        seqused_k=torch.tensor(SEQUSED_K, dtype=torch.int32),
        page_table=torch.tensor(PAGE_TABLE, dtype=torch.int32),
        max_seqlen_q=1,
        decode_rows=2,
    )
    torch.testing.assert_close(out, q[0, :2] - 1)
    assert calls == [
        ("attention", True, 2, 0.5),
        ("attention", False, -1, None),
        ("pages", 1, -1, None, True, 2),
    ]


def test_sdpa_torch_runs_torchs_attention_where_sdpa_would_run_flash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching a reference's bits takes the kernel the reference ran."""
    q = weyl_randn(2, 3, 4, 5).bfloat16()
    k = weyl_randn(2, 3, 2, 5, salt=1).bfloat16()
    expected = Sdpa()(q, k, k, is_causal=True)
    monkeypatch.setattr(flash, "capability", Mock(return_value=(9, 0)))
    fused = Mock(return_value=(q, torch.zeros(2)))
    monkeypatch.setattr(flash, "attention", fused)
    assert torch.equal(SdpaTorch()(q, k, k, is_causal=True), expected)
    fused.assert_not_called()
    Sdpa()(q, k, k, is_causal=True)
    fused.assert_called_once()


def test_sdpa_torch_refuses_segments() -> None:
    """Ignoring them would let a query attend into another sequence."""
    q = torch.randn(2, 8, 3, 4)
    with pytest.raises(ValueError, match="attends rows"):
        SdpaTorch()(q, q, q, cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32))


def test_sdpa_records_no_max_logit_over_rows() -> None:
    q = torch.randn(2, 8, 3, 4)
    with pytest.raises(ValueError, match="no max_logit over pages or SDPA rows"):
        Sdpa()(q, q, q, is_causal=True, record_max_logit=True)


def test_sdpa_naive_scales_its_logits_as_configured_unless_the_call_does() -> None:
    q, k, v = (weyl_randn(2, 5, 3, 7, salt=salt) for salt in range(3))
    heads = [t.movedim(-3, -2) for t in (q, k, v)]
    logits = heads[0] @ heads[1].mT
    for scale_logits, scaled in (
        (multiply_by_inverse_root, logits * 7**-0.5),
        (divide_by_root, logits / 7**0.5),
    ):
        module = SdpaNaive.Config(scale_logits=scale_logits).make()
        expected = (scaled.softmax(-1) @ heads[2]).movedim(-3, -2)
        assert torch.equal(module(q, k, v), expected)
        expected = ((logits * 0.25).softmax(-1) @ heads[2]).movedim(-3, -2)
        assert torch.equal(module(q, k, v, scale=0.25), expected)
    assert not torch.equal(divide_by_root(logits, 7), logits * 7**-0.5)


def test_sdpa_naive_full_dropout_zeroes_the_output() -> None:
    q, k, v = (torch.randn(2, 3, 4, 5) for _ in range(3))
    out = SdpaNaive.Config().make()(q, k, v, dropout_p=1.0)
    assert torch.equal(out, torch.zeros_like(out))


def _segment_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    window: int,
    scale: float | None,
) -> Tensor:
    """Attend inside each segment of ``CU_SEQLENS`` alone, through ``Sdpa``."""
    flat = [t.flatten(0, 1) for t in (q, k, v)]
    groups = q.shape[-2] // k.shape[-2]
    fused = Sdpa.Config().make()
    out = torch.zeros_like(flat[0])
    for start, end in itertools.pairwise(CU_SEQLENS):
        if end > start:
            sq, sk, sv = (t[start:end] for t in flat)
            sk, sv = (t.repeat_interleave(groups, dim=-2) for t in (sk, sv))
            out[start:end] = fused(
                sq,
                sk,
                sv,
                is_causal=True,
                window=window,
                scale=scale,
            )
    return out.view_as(q)


def _segment_max_logit(q: Tensor, k: Tensor) -> Tensor:
    """Return the largest scaled ``q·k`` a query gives a key of its own segment."""
    flat_q, flat_k = q.flatten(0, 1), k.flatten(0, 1)
    groups = q.shape[-2] // k.shape[-2]
    best = torch.tensor(float("-inf"))
    for start, end in itertools.pairwise(CU_SEQLENS):
        if end > start:
            sq = flat_q[start:end].movedim(-2, -3)
            sk = flat_k[start:end].movedim(-2, -3).repeat_interleave(groups, dim=-3)
            scores = sq @ sk.transpose(-1, -2) * float(cast(float, q.shape[-1] ** -0.5))
            causal = torch.ones(end - start, end - start, dtype=torch.bool).tril()
            best = torch.maximum(
                best,
                scores.masked_fill(~causal, float("-inf")).amax(),
            )
    return best


def test_without_cudnn_turns_off_only_cudnn_and_restores_it() -> None:
    attention = WithoutCudnn.Config(inner=_Backends.Config()).make()
    assert isinstance(attention.inner, _Backends)
    q = torch.zeros(2, 3, 4, 5)
    cuda = torch.backends.cuda
    before = _enabled_backends()
    try:
        cuda.enable_cudnn_sdp(True)
        # A caller's choice, as enable_determinism makes it, survives the call.
        cuda.enable_flash_sdp(False)
        cuda.enable_mem_efficient_sdp(False)
        cuda.enable_math_sdp(True)
        assert attention(q, q, q, scale=2.0) is q
        assert attention.inner.seen == [(False, False, False, True)]
        assert attention.inner.keywords == [{"scale": 2.0}]
        assert _enabled_backends() == (True, False, False, True)
        attention.inner.fails = True
        with pytest.raises(RuntimeError, match="asked to fail"):
            attention(q, q, q)
        assert _enabled_backends() == (True, False, False, True)
        cuda.enable_cudnn_sdp(False)
        attention.inner.fails = False
        attention(q, q, q)
        assert _enabled_backends() == (False, False, False, True)
    finally:
        for enable, enabled in zip(
            (
                cuda.enable_cudnn_sdp,
                cuda.enable_flash_sdp,
                cuda.enable_mem_efficient_sdp,
                cuda.enable_math_sdp,
            ),
            before,
            strict=True,
        ):
            enable(enabled)


def test_without_cudnn_attends_as_the_kernel_it_runs() -> None:
    q, k, v = weyl_randn(3, 2, 5, 4, 3).unbind()
    config = WithoutCudnn.Config()
    assert isinstance(config.inner, Sdpa.Config)
    mask = torch.arange(5)[:, None] >= torch.arange(5)
    expected = Sdpa()(q, k, v, attn_mask=mask)
    assert torch.equal(config.make()(q, k, v, attn_mask=mask), expected)


class _Backends(nn.Module):
    """A kernel returning its queries; it notes the backends on and its keywords."""

    class Config(Fig["_Backends"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.seen: list[tuple[bool, bool, bool, bool]] = []
        self.keywords: list[dict[str, object]] = []
        self.fails = False

    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        del k, v
        if self.fails:
            raise RuntimeError("asked to fail")
        self.seen.append(_enabled_backends())
        self.keywords.append(kwargs)
        return q


def _enabled_backends() -> tuple[bool, bool, bool, bool]:
    """Return which SDPA backends are on: cuDNN, flash, memory-efficient, math."""
    cuda = torch.backends.cuda
    return (
        cuda.cudnn_sdp_enabled(),
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
