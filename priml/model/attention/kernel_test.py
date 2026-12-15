"""Tests for attention module."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast, override

import itertools

from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.kernel import SdpaFused, SdpaNaive, SdpaVarlen
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent

CU_SEQLENS: Final = (0, 3, 7, 8, 8, 8, 12, 16)
"""Two rows of 8: segments of 3, 4 and 1, two empty ones, then 4 and 4."""


class _Kernel(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.anchor = nn.Parameter(torch.zeros(()))

    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        return cast(Tensor, self.inner(q, k, v, is_causal=True, window=2))


@pytest.mark.parametrize("config", [SdpaFused.Config(), SdpaNaive.Config()])
def test_kernel_config_pprint(config: SdpaFused.Config | SdpaNaive.Config) -> None:
    name = "sdpa_fused" if isinstance(config, SdpaFused.Config) else "sdpa_naive"
    assert_pprint_golden(test_file=__file__, name=name, config=config)


def test_sdpa_fused_forward():
    kernel = SdpaFused.Config().make()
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


def test_naive_matches_fused_noncausal():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    sdp = SdpaFused()(q, k, v)
    eager = SdpaNaive()(q, k, v)
    assert torch.allclose(sdp, eager, atol=1e-6), (
        f"max diff: {(sdp - eager).abs().max().item():.3e}"
    )


def test_naive_matches_fused_causal():
    torch.manual_seed(0)
    q = torch.randn(2, 4, 8, 16)
    k = torch.randn(2, 4, 8, 16)
    v = torch.randn(2, 4, 8, 16)
    sdp = SdpaFused()(q, k, v, is_causal=True)
    eager = SdpaNaive()(q, k, v, is_causal=True)
    assert torch.allclose(sdp, eager, atol=1e-6), (
        f"max diff: {(sdp - eager).abs().max().item():.3e}"
    )


def test_naive_causal_masking() -> None:
    """Verify future tokens don't influence past positions."""
    kernel = SdpaNaive()
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 3, 8)
    v = torch.randn(2, 4, 3, 8)
    out_full = kernel(q, k, v, is_causal=True)
    # Changing k/v at position 3 shouldn't affect output at position 0.
    k2, v2 = k.clone(), v.clone()
    k2[:, 3, :, :] = 999.0
    v2[:, 3, :, :] = 999.0
    out_mod = kernel(q, k2, v2, is_causal=True)
    assert torch.equal(out_full[:, 0, :, :], out_mod[:, 0, :, :])


def test_naive_matches_fused_causal_non_square() -> None:
    """Match SdpaFused's non-square causal masking against SdpaNaive's reference.

    Asserts a 3-token query against a 5-token key cache produces numerically
    close output for both kernels under ``is_causal=True``.
    """
    torch.manual_seed(0)
    q = torch.randn(2, 3, 4, 16)
    k = torch.randn(2, 5, 4, 16)
    v = torch.randn(2, 5, 4, 16)
    sdp = SdpaFused()(q, k, v, is_causal=True)
    eager = SdpaNaive()(q, k, v, is_causal=True)
    assert torch.allclose(sdp, eager, atol=1e-6), (
        f"max diff: {(sdp - eager).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("config", [SdpaFused.Config(), SdpaNaive.Config()])
@pytest.mark.parametrize(
    ("query_length", "window", "expected"),
    [
        (2, -1, (4.0, 8.0)),
        (2, 0, (12.0, 20.0)),
        (2, 1, (6.0, 16.0)),
        (3, -1, (0.0, 4.0, 8.0)),
        (3, 0, (0.0, 12.0, 20.0)),
        (3, 1, (0.0, 6.0, 16.0)),
    ],
)
def test_cached_kernel_matches_independent_prefix_means(
    config: SdpaFused.Config | SdpaNaive.Config,
    query_length: int,
    window: int,
    expected: tuple[float, ...],
) -> None:
    # Zero scores give uniform weights over the permitted cached suffix/prefix.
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
    fused = SdpaFused()(q, k, v, is_causal=True, attn_mask=mask)
    naive = SdpaNaive()(q, k, v, is_causal=True, attn_mask=mask)
    torch.testing.assert_close(fused, naive, rtol=1e-5, atol=1e-5)
    # And causality actually held: the future must not reach a past query.
    k2, v2 = k.clone(), v.clone()
    k2[:, -1] = 999.0
    v2[:, -1] = 999.0
    assert torch.equal(
        SdpaFused()(q, k, v, is_causal=True, attn_mask=mask)[:, :-1],
        SdpaFused()(q, k2, v2, is_causal=True, attn_mask=mask)[:, :-1],
    )


def test_the_kernels_agree_on_a_windowed_forward() -> None:
    """The fused and manual kernels are one algorithm.

    A window cannot change only one of them.
    """
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 16, 4, 8) for _ in range(3))
    fused = SdpaFused()(q, k, v, is_causal=True, window=3)
    naive = SdpaNaive()(q, k, v, is_causal=True, window=3)
    torch.testing.assert_close(fused, naive, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("config", [SdpaNaive.Config(), SdpaFused.Config()])
def test_kernel_traces_on_fake_tensors(
    config: SdpaNaive.Config | SdpaFused.Config,
) -> None:
    q, k, v = (torch.randn(2, 8, 3, 5, requires_grad=True) for _ in range(3))
    assert cost(config, q, k, v).params == 0


@pytest.mark.parametrize("config", [SdpaNaive.Config(), SdpaFused.Config()])
@pytest.mark.parametrize("window", [-1, 0, 1, 4, 8, 12])
def test_kernel_places_its_masks_on_the_inputs_device(
    config: SdpaNaive.Config | SdpaFused.Config,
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
    [("sdpa_fused", SdpaFused.Config()), ("sdpa_naive", SdpaNaive.Config())],
)
def test_kernel_bfb(device: str, name: str, kernel: object) -> None:
    assert isinstance(kernel, (SdpaFused.Config, SdpaNaive.Config))
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name=name,
        build_module=lambda: _Kernel(kernel.make()).to(device),
        build_input=lambda: tuple(weyl_randn(2, 3, 4, 5, salt=i) for i in range(3)),
        seed=0,
    )


@pytest.mark.parametrize("window", [-1, 0, 2])
def test_sdpa_varlen_attends_within_each_segment_with_grouped_heads(
    window: int,
) -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q = torch.randn(2, 8, 6, 4)
    k, v = torch.randn(2, 8, 3, 4), torch.randn(2, 8, 3, 4)
    out = SdpaVarlen.Config().make()(q, k, v, cu_seqlens=cu_seqlens, window=window)
    torch.testing.assert_close(out, _segment_reference(q, k, v, window=window))


def test_sdpa_varlen_flattens_any_leading_axes_into_rows() -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q, k, v = (torch.randn(2, 8, 3, 4) for _ in range(3))
    kernel = SdpaVarlen.Config().make()
    rows = kernel(q, k, v, cu_seqlens=cu_seqlens)
    nested = kernel(*(t.unflatten(0, (1, 2)) for t in (q, k, v)), cu_seqlens=cu_seqlens)
    torch.testing.assert_close(nested, rows.unflatten(0, (1, 2)))


def test_sdpa_varlen_records_the_exact_max_logit_of_admitted_pairs() -> None:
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
    kernel = SdpaVarlen.Config().make()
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


@pytest.mark.parametrize(
    ("is_causal", "attn_mask", "dropout_p"),
    [(False, None, 0.0), (True, torch.zeros(2, 3), 0.0), (True, None, 0.1)],
)
def test_sdpa_varlen_refuses_what_its_segments_cannot_express(
    *,
    is_causal: bool,
    attn_mask: Tensor | None,
    dropout_p: float,
) -> None:
    q = torch.randn(2, 8, 3, 4)
    with pytest.raises(ValueError, match="causal"):
        SdpaVarlen.Config().make()(
            q,
            q,
            q,
            cu_seqlens=torch.tensor(CU_SEQLENS, dtype=torch.int32),
            is_causal=is_causal,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
        )


def test_sdpa_naive_full_dropout_zeroes_the_output() -> None:
    q, k, v = (torch.randn(2, 3, 4, 5) for _ in range(3))
    out = SdpaNaive.Config().make()(q, k, v, dropout_p=1.0)
    assert torch.equal(out, torch.zeros_like(out))


def _segment_reference(q: Tensor, k: Tensor, v: Tensor, *, window: int) -> Tensor:
    """Attend inside each segment of ``CU_SEQLENS`` alone, through ``SdpaFused``."""
    flat = [t.flatten(0, 1) for t in (q, k, v)]
    groups = q.shape[-2] // k.shape[-2]
    fused = SdpaFused.Config().make()
    out = torch.zeros_like(flat[0])
    for start, end in itertools.pairwise(CU_SEQLENS):
        if end > start:
            sq, sk, sv = (t[start:end] for t in flat)
            sk, sv = (t.repeat_interleave(groups, dim=-2) for t in (sk, sv))
            out[start:end] = fused(sq, sk, sv, is_causal=True, window=window)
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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
