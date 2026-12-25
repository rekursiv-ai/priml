"""Tests for the FlashAttention backends of ``Sdpa``, on a stand-in FA4 and on the GPU."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock, patch

import functools
import itertools
import math
import re
import sys

from torch import Tensor, nn
from torch.nn import functional
from torch.utils.flop_counter import FlopCounterMode, sdpa_backward_flop_count

import pytest
import torch

from priml.cost import MixedDeviceError, cost
from priml.model.attention import flash, kernel
from priml.model.attention.flash import (
    Flash4UnavailableError,
    _flash4_backward,
    _flash4_backward_fake,
    _flash4_forward_fake,
    _flash4_paged_forward_fake,
)
from priml.model.attention.kernel import Sdpa
from priml.model.attention.window import segment_mask
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from collections.abc import Generator, Iterator


CU_SEQLENS: Final = (0, 3, 7, 8, 8, 8, 12, 16)
"""Two rows of 8: segments of 3, 4 and 1, two empty ones, then 4 and 4."""

FA4_WARNINGS: Final = pytest.mark.filterwarnings(
    "ignore::DeprecationWarning:flash_attn",
    "ignore::DeprecationWarning:cutlass",
    "ignore::DeprecationWarning:quack",
    "ignore::UserWarning:cutlass",
)
"""What a real FA4 run warns from its own and CUTLASS's code, not this repo's.

flash-attn-4 (4.0.0b32 when this was written) imports names CUTLASS deprecates
(``arch.Arch``, ``warpgroup.OperandMajorMode``), and its kernels' JIT hands
CUTLASS an argument it cannot convert; under the suite's warnings-as-errors each
would fail the test. Scoped by module, a warning from priml still fails it."""


@pytest.fixture
def fake_flash4(monkeypatch: pytest.MonkeyPatch) -> Iterator[_FakeInterface]:
    """Serve ``_FakeInterface`` as FA4 and route every ``Sdpa`` call to it.

    The device reads as SM90, one FA4 runs on, whatever the host has; the
    import and Dynamo cache start fresh.
    """
    module = _FakeInterface()
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", module)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _sm90)
    monkeypatch.setattr(kernel, "_backend", _flash_backend)
    flash._interface.cache_clear()
    torch.compiler.reset()
    yield module
    torch.compiler.reset()
    flash._interface.cache_clear()


def test_fa4_runs_only_on_a_cuda_device_it_supports_with_it_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", _FakeInterface())
    monkeypatch.setattr(torch.cuda, "is_initialized", Mock(return_value=True))
    cuda = torch.device("cuda", 0)
    for found, expected in (((9, 0), (9, 0)), ((12, 0), (12, 0)), ((8, 0), None)):
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            Mock(return_value=found),
        )
        flash._interface.cache_clear()
        assert flash.capability(cuda) == expected
    assert flash.capability(torch.device("cpu")) is None
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _sm90)
    flash._interface.cache_clear()
    assert flash.capability(cuda) is None
    monkeypatch.setattr(torch.cuda, "is_initialized", Mock(return_value=False))
    assert flash.capability(cuda) is None
    flash._interface.cache_clear()


def test_a_compiled_forward_reads_the_capability_without_tracing_the_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``Sdpa`` asks every call, inside the sampler's compiled forward."""
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", _FakeInterface())
    monkeypatch.setattr(torch.cuda, "get_device_capability", _sm90)
    # Dynamo saves the CUDA RNG state on a host with a GPU, which a context
    # claimed initialized but never created has none of.
    if torch.cuda.is_available():
        torch.cuda.init()
    else:
        monkeypatch.setattr(torch.cuda, "is_initialized", Mock(return_value=True))
    flash._interface.cache_clear()
    cuda = torch.device("cuda", 0)

    @torch.compile(fullgraph=True, backend="eager")
    def found(x: Tensor) -> Tensor:
        return x + len(flash.capability(cuda) or ())

    torch.compiler.reset()
    assert torch.equal(found(torch.zeros(3)), torch.full((3,), 2.0))
    torch.compiler.reset()
    flash._interface.cache_clear()


def test_fa4_trains_only_where_its_gradients_are_right() -> None:
    assert [flash.trains(c) for c in ((9, 0), (10, 0), (12, 0), (12, 1))] == [
        True,
        True,
        False,
        False,
    ]


def test_an_fa4_without_the_entry_points_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "flash_attn.cute.interface",
        ModuleType("flash_attn.cute.interface"),
    )
    flash._interface.cache_clear()
    with pytest.raises(TypeError, match="FA4 must provide"):
        flash._interface()
    flash._interface.cache_clear()


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_sm120_attends_but_refuses_to_record_gradients(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    attention = Sdpa.Config().make()
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    torch.testing.assert_close(attention(q, k, v), q + 2 * k + 3 * v)
    message = (
        "FlashAttention 4's key and value gradients are wrong on SM12"
        f"{capability[1]}; it runs there without gradients only, and Sdpa sends a "
        "forward that records them to SDPA."
    )
    with pytest.raises(Flash4UnavailableError, match=f"^{re.escape(message)}$"):
        attention(q.requires_grad_(), k, v)


@pytest.mark.parametrize("window", [-1, 3])
def test_seq_packing_attends_pages_through_fa4s_paged_forward(
    fake_flash4: _FakeInterface,
    window: int,
) -> None:
    torch.manual_seed(0)
    k, v = (torch.randn(9, 3, 2, 8) for _ in range(2))
    q = torch.randn(6, 4, 8)
    cu_seqlens = torch.tensor([0, 2, 6], dtype=torch.int32)
    seqused_k = torch.tensor([5, 11], dtype=torch.int32)
    page_table = torch.tensor([[4, 0, 7, 2], [5, 1, 6, 3]], dtype=torch.int32)
    with _on_sdpa():
        expected = Sdpa.Config().make()(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=seqused_k,
            page_table=page_table,
            window=window,
            scale=0.3,
        )
    attention = Sdpa.Config().make()
    for max_seqlen_q in (4, -1):
        actual = attention(
            q.unflatten(0, (2, 3)),
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=seqused_k,
            page_table=page_table,
            window=window,
            scale=0.3,
            max_seqlen_q=max_seqlen_q,
        )
        torch.testing.assert_close(actual, expected.unflatten(0, (2, 3)))
    assert fake_flash4.paged == [4, 6]
    assert fake_flash4.windows == [(None, None) if window < 0 else (window, 0)] * 2
    assert fake_flash4.scales == [0.3, 0.3]


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize(
    ("record_max_logit", "paged", "message"),
    [(True, True, "max_logit"), (False, False, "seqused_k, page_table and cu_seqlens")],
)
def test_seq_packing_over_pages_refuses_what_it_cannot_do(
    *,
    record_max_logit: bool,
    paged: bool,
    message: str,
) -> None:
    pool = torch.randn(9, 3, 2, 6)
    page_table = torch.tensor([[4, 0, 7, 2], [5, 1, 6, 3]], dtype=torch.int32)
    with pytest.raises(ValueError, match=message):
        Sdpa.Config().make()(
            torch.randn(2, 4, 6),
            pool,
            pool,
            cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32),
            seqused_k=torch.tensor([5, 11], dtype=torch.int32),
            page_table=page_table if paged else None,
            record_max_logit=record_max_logit,
        )


@pytest.mark.parametrize(
    ("capability", "max_seqlen_q", "decoded"),
    [
        ((12, 0), 1, True),
        ((12, 1), 1, True),
        ((9, 0), 1, True),
        ((12, 0), -1, False),
        ((9, 0), -1, False),
        ((10, 0), 1, False),
    ],
)
def test_a_measured_device_decodes_in_triton_and_the_rest_in_fa4(
    fake_flash4: _FakeInterface,
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability: tuple[int, int],
    max_seqlen_q: int,
    decoded: bool,
) -> None:
    """One query a sequence splits its keys in Triton where that was measured to win:
    one layer of a Qwen3-0.6B decode at 1 sequence took 3.6 us against FA4's 20.6
    (RTX 5090) and 4.5 against 12.5 (H200), and 1,024 sequences ran 23% faster on
    the H200. SM100 is unmeasured, so FA4 keeps it.
    """
    found = Mock(return_value=capability)
    monkeypatch.setattr(torch.cuda, "get_device_capability", found)
    out = torch.randn(3, 16, 4)
    decode = Mock(return_value=out)
    q, pool = torch.randn(3, 16, 4), torch.randn(5, 2, 8, 4)
    seqused_k = torch.tensor([3, 4, 0], dtype=torch.int32)
    page_table = torch.tensor([[1, 2], [3, 4], [0, 0]], dtype=torch.int32)
    got = flash.paged_attention(
        q,
        pool,
        pool,
        cu_seqlens=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        seqused_k=seqused_k,
        page_table=page_table,
        max_seqlen_q=max_seqlen_q,
        window=2,
        scale=0.5,
        decode=decode,
    )
    assert torch.equal(got, out) == decoded
    assert fake_flash4.paged == ([] if decoded else [3 if max_seqlen_q < 0 else 1])
    if decoded:
        (args,) = [cast(tuple[object, ...], c.args) for c in decode.call_args_list]
        assert torch.equal(cast(Tensor, args[0]), q)
        assert args[1:] == (pool, pool)
        assert decode.call_args.kwargs == {
            "seqused_k": seqused_k,
            "page_table": page_table,
            "window": 2,
            "scale": 0.5,
        }
        found.assert_called_once_with(q.device)


@pytest.mark.parametrize(
    ("capability", "decode_rows", "decoded_rows"),
    [((9, 0), 2, [2]), ((9, 0), 1, [1]), ((9, 0), 0, []), ((10, 0), 2, [])],
)
def test_leading_one_query_rows_decode_in_triton_beside_a_prefill(
    fake_flash4: _FakeInterface,
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability: tuple[int, int],
    decode_rows: int,
    decoded_rows: list[int],
) -> None:
    """A mixed step's leading decodes split their keys in Triton, as a decode step's
    do, and FA4 attends only the rows that prefill: one FA4 call over ~270 decodes of
    ~2,500 keys and one prefill took 845 us a layer, the split 723 (H200). SM100's
    decode stays FA4's.
    """
    torch.manual_seed(0)
    k, v = (torch.randn(9, 3, 2, 8) for _ in range(2))
    q = torch.randn(6, 4, 8)
    cu_seqlens = torch.tensor([0, 1, 2, 6], dtype=torch.int32)
    seqused_k = torch.tensor([5, 11, 7], dtype=torch.int32)
    page_table = torch.tensor(
        [[4, 0, 7, 2], [5, 1, 6, 3], [8, 2, 1, 0]],
        dtype=torch.int32,
    )
    with _on_sdpa():
        expected = Sdpa.Config().make()(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=seqused_k,
            page_table=page_table,
            scale=0.3,
        )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        Mock(return_value=capability),
    )
    attention = Sdpa.Config().make()
    decode = Mock(side_effect=_gathered_decode)
    monkeypatch.setattr(attention, "decode", decode)
    actual = attention(
        q,
        k,
        v,
        cu_seqlens=cu_seqlens,
        seqused_k=seqused_k,
        page_table=page_table,
        scale=0.3,
        max_seqlen_q=4,
        decode_rows=decode_rows,
    )
    torch.testing.assert_close(actual, expected)
    assert [len(cast(Tensor, c.args[0])) for c in decode.call_args_list] == decoded_rows
    assert fake_flash4.paged == [4]


@pytest.mark.parametrize("window", [-1, 0, 1, 5, 16])
def test_dense_windows_and_gradients_reach_fa4(
    fake_flash4: _FakeInterface,
    window: int,
) -> None:
    attention = Sdpa.Config().make()
    assert attention.max_logit is None
    q, k, v = (torch.randn(2, 5, 3, 8, requires_grad=True) for _ in range(3))
    output = attention(q, k, v, window=window)
    torch.testing.assert_close(output, q + 2 * k + 3 * v)
    output.sum().backward()
    for tensor, scale in zip((q, k, v), (1, 2, 3), strict=True):
        torch.testing.assert_close(tensor.grad, torch.full_like(tensor, scale))
    history = None if window < 0 or window >= q.shape[1] else window
    assert fake_flash4.windows == [
        (None, None) if history is None else (history, 0),
        (history, 0),
    ]


def test_unmasked_attention_reaches_fa4_without_a_window(
    fake_flash4: _FakeInterface,
) -> None:
    q = torch.randn(2, 5, 3, 8, requires_grad=True)
    k, v = (torch.randn(2, 4, 3, 8, requires_grad=True) for _ in range(2))
    out = flash.unmasked_attention(q, k, v)
    read = 2 * k.sum(1, keepdim=True) + 3 * v.sum(1, keepdim=True)
    torch.testing.assert_close(out, q + read)
    gradients = torch.autograd.grad(out.sum(), (q, k, v))
    for tensor, got, scale in zip((q, k, v), gradients, (1, 10, 15), strict=True):
        torch.testing.assert_close(got, torch.full_like(tensor, scale))
    assert fake_flash4.causal == [False, False]
    assert fake_flash4.windows == [(None, None), (None, None)]
    assert fake_flash4.scales == [None, None]


@pytest.mark.usefixtures("fake_flash4")
def test_unmasked_attention_counts_every_key() -> None:
    q = torch.randn(2, 5, 3, 4, requires_grad=True)
    k, v = (torch.randn(2, 7, 3, 4, requires_grad=True) for _ in range(2))
    with FlopCounterMode(display=False) as counter:
        out = flash.unmasked_attention(q, k, v)
    rows = 2 * 5 * 3
    assert counter.get_total_flops() == 2 * rows * 7 * (4 + 4)
    with FlopCounterMode(display=False) as counter:
        out.sum().backward()
    assert counter.get_total_flops() == 2 * rows * 7 * (3 * 4 + 2 * 4)


def test_segments_with_keys_of_their_own_reach_fa4_as_given(
    fake_flash4: _FakeInterface,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: list[tuple[tuple[Tensor, ...], dict[str, object]]] = []

    def varlen(*tensors: Tensor, **options: object) -> tuple[Tensor, None]:
        given.append((tensors, options))
        return 2 * tensors[0], None

    monkeypatch.setattr(fake_flash4, "flash_attn_varlen_func", varlen)
    q = torch.randn(3, 2, 8, requires_grad=True)
    k, v = torch.randn(9, 2, 8), torch.randn(9, 2, 8)
    options: dict[str, Tensor] = {
        "cu_seqlens_q": torch.tensor([0, 1, 3]),
        "cu_seqlens_k": torch.tensor([0, 4, 9]),
        "seqused_k": torch.tensor([4, 2]),
    }
    out = flash.segment_attention(q, k, v, **options, max_seqlen_q=2, max_seqlen_k=5)
    assert torch.equal(out, 2 * q)
    # FA4's gradients of keys that are left out were never held to any others.
    assert not out.requires_grad
    ((tensors, seen),) = given
    assert all(a is b for a, b in zip(tensors, (q, k, v), strict=True))
    assert all(seen.pop(name) is value for name, value in options.items())
    assert seen == {
        "max_seqlen_q": 2,
        "max_seqlen_k": 5,
        "softmax_scale": None,
        "causal": False,
        "window_size": (None, None),
        "return_lse": False,
    }


def test_an_fa4_returning_no_lse_is_refused(
    fake_flash4: _FakeInterface,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backward needs the lse, so a forward that drops it cannot train."""

    def _no_lse(q: Tensor, *args: object, **kwargs: object) -> tuple[Tensor, None]:
        del args, kwargs
        return q, None

    monkeypatch.setattr(fake_flash4, "flash_attn_func", _no_lse)
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    with pytest.raises(ValueError, match="FA4 returns lse"):
        Sdpa.Config().make()(q, k, v)


def test_dense_hands_its_scale_to_both_directions(fake_flash4: _FakeInterface) -> None:
    q, k, v = (torch.randn(2, 5, 3, 8, requires_grad=True) for _ in range(3))
    Sdpa.Config().make()(q, k, v, scale=0.3).sum().backward()
    assert fake_flash4.scales == [0.3, 0.3]


@pytest.mark.usefixtures("fake_flash4")
def test_dense_flattens_any_leading_axes_into_rows() -> None:
    q, k, v = (torch.randn(2, 3, 5, 4, 8) for _ in range(3))
    out = Sdpa.Config().make()(q, k, v)
    torch.testing.assert_close(out, q + 2 * k + 3 * v)


@pytest.mark.compute_torch_compile
def test_dense_compiles_as_one_opaque_op_under_fullgraph(
    fake_flash4: _FakeInterface,
) -> None:
    # The stand-in refuses to run while Dynamo traces, so passing shows that
    # compile kept each direction as one opaque op and ran it afterwards.
    compiled = torch.compile(Sdpa.Config().make(), fullgraph=True, backend="aot_eager")
    q, k, v = (torch.randn(2, 5, 3, 8, requires_grad=True) for _ in range(3))
    out = compiled(q, k, v, window=2)
    torch.testing.assert_close(out, q + 2 * k + 3 * v)
    out.square().sum().backward()
    for tensor, scale in zip((q, k, v), (1, 2, 3), strict=True):
        torch.testing.assert_close(tensor.grad, 2 * scale * out.detach())
    assert fake_flash4.windows == [(2, 0), (2, 0)]


def test_the_paged_forward_fake_declares_a_contiguous_output() -> None:
    q = torch.empty(3, 5, 4).transpose(0, 1)
    pool = torch.empty(6, 2, 3, 4)
    table = torch.zeros(5, 2, dtype=torch.int32)
    lengths = torch.zeros(5, dtype=torch.int32)
    out = _flash4_paged_forward_fake(
        q,
        pool,
        pool,
        lengths,
        lengths,
        table,
        1,
        -1,
        None,
    )
    assert out.is_contiguous()
    assert out.shape == q.shape


def test_the_dense_forward_fake_declares_a_contiguous_output() -> None:
    # Head-major storage seen through the kernel's [B, S, H, D] layout.
    q = torch.empty(2, 3, 5, 4).transpose(1, 2)
    out, lse = _flash4_forward_fake(q, q, q, None, 0, -1, None, True)
    assert out.is_contiguous()
    assert out.shape == q.shape
    assert lse.shape == (2, 3, 5)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "layout",
    ["contiguous", "transposed", "aligned", "misaligned"],
)
def test_the_backward_owns_the_contiguous_layout_its_fake_declares(
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype,
    layout: str,
) -> None:
    """Check the backward against FA4's input normalization, without native execution."""
    value = torch.arange(192, dtype=dtype).reshape(2, 4, 3, 8)
    if layout == "transposed":
        value = value.reshape(2, 4, 8, 3).transpose(-1, -2)
    elif layout == "aligned":
        value = value.reshape(2, 3, 4, 8).transpose(1, 2)
    elif layout == "misaligned":
        value = torch.arange(193, dtype=dtype)[1:].reshape(2, 3, 4, 8).transpose(1, 2)
    gradient = torch.randn(value.shape, dtype=dtype)
    saved = [value, value, value, torch.empty_like(gradient), torch.empty(2, 3, 4)]
    backend = _LayoutInterface()
    monkeypatch.setitem(sys.modules, "flash_attn.cute.interface", backend)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _sm90)
    flash._interface.cache_clear()
    actual = _flash4_backward(saved, gradient, 0, -1, None, True)
    declared = _flash4_backward_fake(saved, gradient, 0, -1, None, True)
    flash._interface.cache_clear()
    for result, fake, reference in zip(
        actual,
        declared,
        backend.gradients,
        strict=True,
    ):
        assert result.is_contiguous()
        assert result.stride() == fake.stride()
        assert result.dtype == fake.dtype == dtype
        assert result.shape == fake.shape == value.shape
        assert torch.equal(
            result.view(torch.int16),
            reference.contiguous().view(torch.int16),
        )


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize("window", [-1, 0, 2])
@pytest.mark.parametrize("scale", [None, 0.3])
def test_seq_packing_matches_sdpa_seq_packing_with_grouped_heads(
    *,
    window: int,
    scale: float | None,
) -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    inputs = [torch.randn(2, 8, heads, 4) for heads in (6, 3, 3)]
    cotangent = torch.randn(2, 8, 6, 4)
    with _on_sdpa():
        expected = _output_and_grads(
            Sdpa.Config().make(),
            inputs,
            cotangent,
            cu_seqlens=cu_seqlens,
            window=window,
            scale=scale,
        )
    actual = _output_and_grads(
        Sdpa.Config().make(),
        inputs,
        cotangent,
        cu_seqlens=cu_seqlens,
        window=window,
        scale=scale,
    )
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.usefixtures("fake_flash4")
def test_seq_packing_bounds_the_max_logit_by_its_log_normalizer() -> None:
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    q, k, v = torch.randn(2, 8, 6, 4), torch.randn(2, 8, 3, 4), torch.randn(2, 8, 3, 4)
    reference = Sdpa.Config().make()
    with _on_sdpa():
        reference(q, k, v, cu_seqlens=cu_seqlens, record_max_logit=True)
    attention = Sdpa.Config().make()
    assert attention.max_logit is None
    attention(q, k, v, cu_seqlens=cu_seqlens)
    assert attention.max_logit is None
    attention(q, k, v, cu_seqlens=cu_seqlens, record_max_logit=True)
    assert attention.backend == "flash"
    assert reference.max_logit is not None
    assert attention.max_logit is not None
    exact, bound = float(reference.max_logit), float(attention.max_logit)
    assert exact <= bound <= exact + math.log(4)

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        *qkv, segments = inputs
        return _run_varlen_on(module, tuple(qkv), cu_seqlens=segments)

    assert_forward_placed(attention, (q, k, v, cu_seqlens), run)


@pytest.mark.usefixtures("fake_flash4")
def test_seq_packing_refuses_segments_left_on_the_host() -> None:
    """A ``cu_seqlens`` the caller never moved fails placement, as on a GPU."""
    q, k, v = torch.randn(2, 8, 6, 4), torch.randn(2, 8, 3, 4), torch.randn(2, 8, 3, 4)
    host_segments = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    with pytest.raises(MixedDeviceError, match="same device"):
        assert_forward_placed(
            Sdpa.Config().make(),
            (q, k, v),
            functools.partial(_run_varlen_on, cu_seqlens=host_segments),
        )


@pytest.mark.compute_torch_compile
@pytest.mark.usefixtures("fake_flash4")
def test_seq_packing_compiles_as_one_opaque_op_under_fullgraph() -> None:
    # The stand-in's forward is ``torch.compiler.disable``d, as FA4's CuTe DSL is
    # opaque to Dynamo, so tracing into it fails under ``fullgraph=True``.
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    inputs = [torch.randn(2, 8, heads, 4) for heads in (6, 3, 3)]
    cotangent = torch.randn(2, 8, 6, 4)
    attention = Sdpa.Config().make()
    compiled = torch.compile(attention, fullgraph=True, backend="eager")
    expected = _output_and_grads(attention, inputs, cotangent, cu_seqlens=cu_seqlens)
    actual = _output_and_grads(compiled, inputs, cotangent, cu_seqlens=cu_seqlens)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize(
    ("is_causal", "attn_mask", "dropout_p"),
    [(False, None, 0.0), (True, torch.zeros(2, 3), 0.0), (True, None, 0.1)],
)
def test_segments_refuse_what_they_cannot_express(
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


@pytest.mark.usefixtures("fake_flash4")
def test_a_traced_cost_counts_fa4s_products_both_ways() -> None:
    """Two rows of five queries, three heads, width four: every key, both products."""
    q, k, v = (torch.randn(2, 5, 3, 4, requires_grad=True) for _ in range(3))
    config = Sdpa.Config()
    table = cost(config, q, k, v)
    rows = 2 * 5 * 3
    assert table["flops", "primal", "matmul"].sum() == 2 * rows * 5 * (4 + 4)
    assert table["flops", "adjoint", "matmul"].sum() == 2 * rows * 5 * (3 * 4 + 2 * 4)
    assert table.params == sum(p.numel() for p in config.make().parameters())


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize(("window", "keys"), [(-1, 5), (0, 1), (2, 3), (4, 5), (7, 5)])
def test_the_dense_flop_formula_counts_the_keys_a_window_reaches(
    window: int,
    keys: int,
) -> None:
    q, k, v = (torch.randn(2, 5, 3, 4, requires_grad=True) for _ in range(3))
    with FlopCounterMode(display=False) as counter:
        Sdpa.Config().make()(q, k, v, window=window).sum().backward()
    rows = 2 * 5 * 3
    assert counter.get_total_flops() == 2 * rows * keys * ((4 + 4) + (3 * 4 + 2 * 4))


@pytest.mark.usefixtures("fake_flash4")
def test_the_backward_formula_matches_torchs_sdpa_backward_count() -> None:
    """Unwindowed, FA4's backward is counted exactly as torch counts SDPA's."""
    q, k, v = (torch.randn(2, 5, 3, 4, requires_grad=True) for _ in range(3))
    with FlopCounterMode(display=False) as forward_only:
        Sdpa.Config().make()(q, k, v, window=-1)
    with FlopCounterMode(display=False) as both:
        Sdpa.Config().make()(q, k, v, window=-1).sum().backward()
    backward = both.get_total_flops() - forward_only.get_total_flops()
    # SDPA's layout is [batch, heads, sequence, width]; FA4's puts heads third.
    shape = (2, 3, 5, 4)
    assert backward == sdpa_backward_flop_count(shape, shape, shape, shape)


@pytest.mark.usefixtures("fake_flash4")
@pytest.mark.parametrize(("window", "keys"), [(-1, 8), (2, 3)])
def test_the_seq_packing_flop_formula_bounds_each_segment_by_the_row(
    window: int,
    keys: int,
) -> None:
    """Six query heads over three key heads; a segment is priced as the whole row."""
    inputs = [torch.randn(2, 8, heads, 4, requires_grad=True) for heads in (6, 3, 3)]
    cu_seqlens = torch.tensor(CU_SEQLENS, dtype=torch.int32)
    with FlopCounterMode(display=False) as counter:
        Sdpa.Config().make()(
            *inputs,
            cu_seqlens=cu_seqlens,
            window=window,
        ).sum().backward()
    rows = 2 * 8 * 6
    assert counter.get_total_flops() == 2 * rows * keys * ((4 + 4) + (3 * 4 + 2 * 4))


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
@pytest.mark.compute_torch_compile
@pytest.mark.parametrize("window", [64, 256])
@pytest.mark.parametrize("transposed", [False, True])
def test_cuda_dense_matches_fa4s_own_autograd_eager_and_compiled(
    *,
    window: int,
    transposed: bool,
) -> None:
    _cuda_interface()
    torch.manual_seed(42)
    shape = (3, 2, 129, 128) if transposed else (3, 129, 2, 128)
    tensors = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    if transposed:
        # Head-major storage, which FA4 normalizes before its kernels run.
        tensors = [tensor.transpose(1, 2) for tensor in tensors]
    cotangent = torch.randn_like(tensors[0])
    expected = _output_and_grads(_fa4_dense, tensors, cotangent, window=window)
    attention = Sdpa.Config().make()
    eager = _output_and_grads(attention, tensors, cotangent, window=window)
    # Inductor trusts the gradients' declared layout; a mismatch shows here.
    compiled = _output_and_grads(
        torch.compile(attention, fullgraph=True),
        tensors,
        cotangent,
        window=window,
    )
    for got, eager_got, want in zip(compiled, eager, expected, strict=True):
        torch.testing.assert_close(eager_got, want, rtol=0, atol=0)
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
@pytest.mark.parametrize("window", [-1, 0, 64])
def test_cuda_dense_with_grouped_heads_matches_sdpa(window: int) -> None:
    _cuda_interface()
    torch.manual_seed(42)
    q = torch.randn(3, 129, 6, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(3, 129, 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    inputs, cotangent = [q, k, v], torch.randn_like(q)
    _assert_within_flash_attention_error(
        _output_and_grads(Sdpa.Config().make(), inputs, cotangent, window=window),
        exact=_output_and_grads(
            functools.partial(_in_float32, kernel=_grouped_sdpa),
            inputs,
            cotangent,
            window=window,
        ),
        rounded=_output_and_grads(_grouped_sdpa, inputs, cotangent, window=window),
    )


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
def test_cuda_unmasked_attention_matches_sdpa() -> None:
    _cuda_interface()
    torch.manual_seed(42)
    q = torch.randn(3, 129, 2, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(3, 200, 2, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )

    def every_key(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        q, k, v = (x.transpose(1, 2) for x in (q, k, v))
        return functional.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    inputs, cotangent = [q, k, v], torch.randn_like(q)
    _assert_within_flash_attention_error(
        _output_and_grads(flash.unmasked_attention, inputs, cotangent),
        exact=_output_and_grads(
            functools.partial(_in_float32, kernel=every_key),
            inputs,
            cotangent,
        ),
        rounded=_output_and_grads(every_key, inputs, cotangent),
    )


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
def test_cuda_segments_read_only_the_leading_keys_of_their_own() -> None:
    _cuda_interface()
    counts, room, used = (300, 512, 40), (700, 600, 900), (700, 45, 512)
    torch.manual_seed(42)
    q = torch.randn(sum(counts), 4, 64, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(sum(room), 4, 64, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    starts_q, starts_k = (
        torch.tensor([0, *itertools.accumulate(sizes)], dtype=torch.int32).cuda()
        for sizes in (counts, room)
    )
    out = flash.segment_attention(
        q,
        k,
        v,
        cu_seqlens_q=starts_q,
        cu_seqlens_k=starts_k,
        seqused_k=torch.tensor(used, dtype=torch.int32).cuda(),
        max_seqlen_q=max(counts),
        max_seqlen_k=max(room),
    )
    parts = [
        functional.scaled_dot_product_attention(
            ask.transpose(0, 1).float(),
            key[:count].transpose(0, 1).float(),
            value[:count].transpose(0, 1).float(),
        ).transpose(0, 1)
        for ask, key, value, count in zip(
            q.split(counts),
            k.split(room),
            v.split(room),
            used,
            strict=True,
        )
    ]
    expected = torch.cat(parts)
    assert float((out.float() - expected).abs().max()) < 0.03


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
@pytest.mark.parametrize("window", [0, 64])
def test_cuda_seq_packing_window_matches_sdpa_seq_packing(window: int) -> None:
    _cuda_interface()
    torch.manual_seed(42)
    lengths = torch.tensor([0, 37, 128, 129, 256], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.cat([lengths, lengths[1:] + 256])
    q = torch.randn(2, 256, 6, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(2, 256, 3, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    inputs, cotangent = [q, k, v], torch.randn_like(q)
    reference = functools.partial(_portable, Sdpa.Config().make())
    _assert_within_flash_attention_error(
        _output_and_grads(
            Sdpa.Config().make(),
            inputs,
            cotangent,
            cu_seqlens=cu_seqlens,
            window=window,
        ),
        exact=_output_and_grads(
            functools.partial(_in_float32, kernel=reference),
            inputs,
            cotangent,
            cu_seqlens=cu_seqlens,
            window=window,
        ),
        rounded=_output_and_grads(
            reference,
            inputs,
            cotangent,
            cu_seqlens=cu_seqlens,
            window=window,
        ),
    )


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
@pytest.mark.compute_torch_compile
def test_cuda_seq_packing_matches_fa4s_own_autograd_eager_and_compiled() -> None:
    interface = _cuda_interface()
    torch.manual_seed(42)
    lengths = torch.tensor([0, 37, 128, 129, 256], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.cat([lengths, lengths[1:] + 256])
    q = torch.randn(2, 256, 6, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (
        torch.randn(2, 256, 3, 128, device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    cotangent = torch.randn_like(q)
    leaves = [t.flatten(0, 1).detach().requires_grad_() for t in (q, k, v)]
    reference, _ = interface.flash_attn_varlen_func(
        *leaves,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=256,
        max_seqlen_k=256,
        softmax_scale=None,
        causal=True,
        window_size=(None, None),
        return_lse=True,
    )
    reference.backward(cotangent.flatten(0, 1))
    expected = [reference.unflatten(0, (2, 256))] + [
        t.grad.unflatten(0, (2, 256)) for t in leaves if t.grad is not None
    ]
    attention = Sdpa.Config().make()
    eager = _output_and_grads(attention, [q, k, v], cotangent, cu_seqlens=cu_seqlens)
    # Inductor trusts the gradients' declared layout; a mismatch shows here.
    compiled = _output_and_grads(
        torch.compile(attention),
        [q, k, v],
        cotangent,
        cu_seqlens=cu_seqlens,
    )
    for got, eager_got, want in zip(compiled, eager, expected, strict=True):
        torch.testing.assert_close(eager_got, want, rtol=0, atol=0)
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@FA4_WARNINGS
@pytest.mark.gpu_flash_attention
@pytest.mark.gpu_torch_cuda
@pytest.mark.parametrize("page_size", [16, 128, 256])
@pytest.mark.parametrize("query_lengths", [(1, 1, 1), (37, 1, 129)])
def test_cuda_seq_packing_over_pages_matches_sdpa_seq_packing(
    page_size: int,
    query_lengths: tuple[int, int, int],
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device and flash-attn-4.")
    if torch.cuda.get_device_capability() not in {(9, 0), (10, 0), (12, 0), (12, 1)}:
        pytest.skip("Requires an SM90, SM100 or SM120 CUDA device.")
    pytest.importorskip("flash_attn.cute.interface", reason="Requires flash-attn-4.")
    flash._interface.cache_clear()
    torch.manual_seed(42)
    seqused_k = (37, 300, 129)
    pages_each = -(-max(seqused_k) // page_size)
    pages = torch.randperm(3 * pages_each + 5, device="cuda")[: 3 * pages_each]
    k, v = (
        torch.randn(3 * pages_each + 5, page_size, 2, 128, device="cuda").bfloat16()
        for _ in range(2)
    )
    q = torch.randn(sum(query_lengths), 4, 128, device="cuda").bfloat16()
    cu_seqlens = torch.tensor(
        [0, *itertools.accumulate(query_lengths)],
        device="cuda",
        dtype=torch.int32,
    )
    used = torch.tensor(seqused_k, device="cuda", dtype=torch.int32)
    page_table = pages.view(3, pages_each).int()
    reference = functools.partial(_portable, Sdpa.Config().make())
    with torch.no_grad():
        actual = Sdpa.Config().make()(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=used,
            page_table=page_table,
            max_seqlen_q=max(query_lengths),
        )
        exact = reference(
            q.float(),
            k.float(),
            v.float(),
            cu_seqlens=cu_seqlens,
            seqused_k=used,
            page_table=page_table,
        ).bfloat16()
        rounded = reference(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            seqused_k=used,
            page_table=page_table,
        )
    _assert_within_flash_attention_error([actual], exact=[exact], rounded=[rounded])


def _gathered_decode(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    seqused_k: Tensor,
    page_table: Tensor,
    window: int,
    scale: float | None,
) -> Tensor:
    """Stand in for the Triton decode: attend each sequence's gathered pages."""
    return kernel._gathered(
        q,
        k,
        v,
        cu_seqlens=torch.arange(q.shape[0] + 1, dtype=torch.int32),
        seqused_k=seqused_k,
        page_table=page_table,
        window=window,
        scale=scale,
    )


def _output_and_grads(
    kernel: Callable[..., Tensor],
    inputs: list[Tensor],
    cotangent: Tensor,
    **kwargs: object,
) -> list[Tensor]:
    """Return a kernel's output and the gradients of ``q``, ``k``, ``v``."""
    leaves = [tensor.clone().requires_grad_() for tensor in inputs]
    out = kernel(*leaves, **kwargs)
    return [out.detach(), *torch.autograd.grad(out, leaves, cotangent)]


def _run_varlen_on(
    module: nn.Module,
    qkv: tuple[Tensor, ...],
    *,
    cu_seqlens: Tensor,
) -> Tensor:
    """Attend over ``q, k, v`` with the given segments, wherever they live."""
    return cast(Sdpa, module)(*qkv, cu_seqlens=cu_seqlens, record_max_logit=True)


def _fa4_dense(q: Tensor, k: Tensor, v: Tensor, *, window: int) -> Tensor:
    """Attend through FA4's own autograd; a window reaching the whole row is none."""
    whole = window < 0 or window >= q.shape[1]
    out, _ = flash._interface().flash_attn_func(
        q,
        k,
        v,
        softmax_scale=None,
        causal=True,
        window_size=(None, None) if whole else (window, 0),
        return_lse=True,
    )
    return out


def _grouped_sdpa(q: Tensor, k: Tensor, v: Tensor, *, window: int) -> Tensor:
    """Attend causally with each key and value head repeated for the queries it serves."""
    groups = q.shape[-2] // k.shape[-2]
    keys, values = (t.repeat_interleave(groups, dim=-2) for t in (k, v))
    return _portable(
        Sdpa.Config().make(),
        q,
        keys,
        values,
        is_causal=True,
        window=window,
    )


def _in_float32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    kernel: Callable[..., Tensor],
    **kwargs: object,
) -> Tensor:
    """Run ``kernel`` in float32 and round its output to the inputs' dtype."""
    return kernel(q.float(), k.float(), v.float(), **kwargs).to(q.dtype)


# Each may stray from the float32 reference, rounded to its dtype, at most twice as far
# as the same reference computed in that dtype does, plus twice the dtype's rounding
# near the reference's values: the bound FlashAttention's own forward and backward
# checks use (flash-attention's tests/cute/test_flash_attn.py).
def _assert_within_flash_attention_error(
    actual: list[Tensor],
    *,
    exact: list[Tensor],
    rounded: list[Tensor],
) -> None:
    """Hold each FA4 tensor to FlashAttention's own accuracy criterion."""
    for got, want, baseline in zip(actual, exact, rounded, strict=True):
        error = float((got - want).abs().max())
        bound = float(
            2 * (baseline - want).abs().max()
            + 2 * (want + 0.3 - 0.3 - want).abs().max(),
        )
        assert error <= bound


def _cuda_interface() -> flash._Flash4Interface:
    """Return the installed FA4, skipping where it cannot run."""
    if not torch.cuda.is_available():
        pytest.skip("Requires an SM90 or SM100 CUDA device and flash-attn-4.")
    if torch.cuda.get_device_capability() not in {(9, 0), (10, 0)}:
        pytest.skip("Requires an SM90 or SM100 CUDA device.")
    pytest.importorskip("flash_attn.cute.interface", reason="Requires flash-attn-4.")
    flash._interface.cache_clear()
    return flash._interface()


@contextmanager
def _on_sdpa() -> Generator[None]:
    """Run ``Sdpa`` on its SDPA paths, whatever device and fixture say."""
    with patch.object(kernel, "_backend", _sdpa_backend):
        yield


def _portable(module: Sdpa, *args: Tensor, **kwargs: object) -> Tensor:
    """Call ``module`` on its SDPA paths."""
    with _on_sdpa():
        return cast(Callable[..., Tensor], module)(*args, **kwargs)


def _sdpa_backend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    packed: bool,
    paged: bool,
    plain: bool,
) -> kernel.Backend:
    del q, k, v, plain
    return "gather" if paged else "segments" if packed else "sdpa"


def _flash_backend(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    packed: bool,
    paged: bool,
    plain: bool,
) -> kernel.Backend:
    del q, k, v, packed, paged, plain
    return "flash"


def _sm90(device: object = None) -> tuple[int, int]:
    """Stand in for ``get_device_capability``; CUDA's lazy init passes a device."""
    del device
    return 9, 0


class _FakeInterface(ModuleType):
    """A stand-in FA4: arithmetic over rows, and real attention over segments.

    The dense entry points compute ``q + 2k + 3v`` and its gradients, so a test
    sees the layout, the windows and the scales the kernel hands over. The varlen
    ones compute segment attention densely at the given scale, with its gradients
    written out from the saved lse, so the kernel can be held to ``Sdpa``.
    """

    def __init__(self) -> None:
        super().__init__("flash_attn.cute.interface")
        self.windows: list[tuple[int | None, int | None]] = []
        self.scales: list[float | None] = []
        self.causal: list[bool] = []
        self.paged: list[int] = []

    def flash_attn_func(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        softmax_scale: float | None,
        causal: bool,
        window_size: tuple[int | None, int | None],
        return_lse: bool,
    ) -> tuple[Tensor, Tensor]:
        # FA4's CuTe DSL is opaque to Dynamo; only the custom op may call it.
        assert not torch.compiler.is_compiling()
        assert return_lse
        self.causal.append(causal)
        self.windows.append(window_size)
        self.scales.append(softmax_scale)
        # Fewer or more keys than queries are read by their sum.
        same = k.shape[1] == q.shape[1]
        k, v = (x if same else x.sum(1, keepdim=True) for x in (k, v))
        return q + 2 * k + 3 * v, torch.zeros(q.shape[0], q.shape[2], q.shape[1])

    def flash_attn_varlen_func(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor | None = None,
        max_seqlen_q: int,
        max_seqlen_k: int | None = None,
        seqused_k: Tensor | None = None,
        page_table: Tensor | None = None,
        softmax_scale: float | None,
        causal: bool,
        window_size: tuple[int | None, int | None],
        return_lse: bool,
    ) -> tuple[Tensor, Tensor | None]:
        assert causal
        self.windows.append(window_size)
        self.scales.append(softmax_scale)
        window = -1 if window_size[0] is None else window_size[0]
        if page_table is not None:
            assert seqused_k is not None
            assert cu_seqlens_k is None
            self.paged.append(max_seqlen_q)
            out = kernel._gathered(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens_q,
                seqused_k=seqused_k,
                page_table=page_table,
                window=window,
                scale=softmax_scale,
            )
            return out, None
        assert return_lse
        assert cu_seqlens_k is cu_seqlens_q
        assert max_seqlen_q == max_seqlen_k
        return _opaque_segment_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            window=window,
            scale=softmax_scale,
        )

    def _flash_attn_bwd(  # noqa: PLR0917 -- FA4's backward takes six positional tensors.
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        /,
        *,
        softmax_scale: float | None,
        causal: bool,
        window_size_left: int | None,
        window_size_right: int | None,
        cu_seqlens_q: Tensor | None,
        cu_seqlens_k: Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert not torch.compiler.is_compiling()
        assert causal or cu_seqlens_q is None
        self.causal.append(causal)
        assert cu_seqlens_k is cu_seqlens_q
        assert max_seqlen_q == max_seqlen_k
        self.windows.append((window_size_left, window_size_right))
        self.scales.append(softmax_scale)
        if cu_seqlens_q is None:
            read = grad_out
            if k.shape[1] != q.shape[1]:
                read = grad_out.sum(1, keepdim=True).expand_as(k)
            return grad_out.clone(), 2 * read, 3 * read
        # A custom op's body runs below autograd, so the gradient is written out:
        # P from the saved lse, dS = P * (dO V^T - rowsum(dO * O)), then GQA sums.
        window = -1 if window_size_left is None else window_size_left
        mask = segment_mask(cu_seqlens_q, rows=1, length=len(q), window=window)[0]
        groups = q.shape[-2] // k.shape[-2]
        keys, values = (t.repeat_interleave(groups, dim=-2) for t in (k, v))
        scale = float(q.shape[-1]) ** -0.5 if softmax_scale is None else softmax_scale
        scores = torch.einsum("qhd,khd->hqk", q, keys) * scale
        probs = (scores - lse[..., None]).exp().masked_fill(~mask, 0.0)
        d_probs = torch.einsum("qhd,khd->hqk", grad_out, values)
        d_scores = probs * (d_probs - (grad_out * out).sum(-1).T[..., None])
        dq = torch.einsum("hqk,khd->qhd", d_scores * scale, keys)
        dk, dv = (
            torch.einsum("hqk,qhd->khd", p, x).unflatten(-2, (-1, groups)).sum(-2)
            for p, x in ((d_scores * scale, q), (probs, grad_out))
        )
        return dq, dk, dv


class _LayoutInterface(ModuleType):
    """Emulate only FA4's input normalization and gradient allocation."""

    def __init__(self) -> None:
        super().__init__("flash_attn.cute.interface")
        self.gradients: list[Tensor] = []

    def flash_attn_func(self, *args: object, **kwargs: object) -> tuple[Tensor, Tensor]:
        del args, kwargs
        raise NotImplementedError

    def flash_attn_varlen_func(
        self,
        *args: object,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor]:
        del args, kwargs
        raise NotImplementedError

    def _flash_attn_bwd(  # noqa: PLR0917 -- FA4's backward takes six positional tensors.
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        /,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor, Tensor]:
        del out, lse, kwargs
        # flash-attn-4 4.0.0b32: cute_dsl_utils.py:70-99; interface.py:2080-2081,
        # 2208-2219.
        for scale, value in enumerate((q, k, v), start=1):
            aligned = value.data_ptr() % 16 == 0
            strides_aligned = value.stride(-1) == 1 and all(
                stride % (16 // value.element_size()) == 0
                for stride in value.stride()[:-1]
            )
            if not aligned:
                normalized = value.clone(memory_format=torch.contiguous_format)
            elif value.is_contiguous() or strides_aligned:
                normalized = value
            else:
                normalized = value.contiguous()
            self.gradients.append(torch.empty_like(normalized).copy_(grad_out * scale))
        return self.gradients[0], self.gradients[1], self.gradients[2]


# Both are detached, so a gradient can only come from ``_flash_attn_bwd``.
@torch.compiler.disable
def _opaque_segment_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    *,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor]:
    """Return segment attention of ``[N, H, D]`` inputs and each query's lse ``[H, N]``."""
    out, _ = kernel._segmented(
        q[None],
        k[None],
        v[None],
        cu_seqlens=cu_seqlens,
        window=window,
        scale=scale,
        record_max_logit=False,
    )
    mask = segment_mask(cu_seqlens, rows=1, length=len(q), window=window)[0]
    keys = k.repeat_interleave(q.shape[-2] // k.shape[-2], dim=-2)
    logit_scale = cast(float, q.shape[-1] ** -0.5) if scale is None else scale
    scores = torch.einsum("qhd,khd->hqk", q, keys) * logit_scale
    lse = scores.masked_fill(~mask, float("-inf")).logsumexp(-1)
    return out[0].detach(), lse.detach()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
