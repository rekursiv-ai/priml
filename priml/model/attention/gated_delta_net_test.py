r"""Tests for gated_delta_net module.

Regenerate the numerical golden after an intentional change with::

    uv --quiet run --frozen pytest priml/model/attention/gated_delta_net_test.py --regenerate-b4b

Run regeneration through pytest so Priml's deterministic math setup applies.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, Unpack, cast, override
from unittest.mock import Mock

import itertools
import math
import sys

from configgle import Fig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional
from torch.utils.flop_counter import FlopCounterMode

import pytest
import torch

from priml.cost import cost
from priml.math import gated_delta_rule
from priml.math.probability import weyl_randn
from priml.model.attention import gated_delta_net, paged_delta_kernel
from priml.model.attention.gated_attention_test import spied
from priml.model.attention.gated_delta_net import GatedDeltaNet, _fla_chunk
from priml.model.attention.paged_kvcache import PagedDeltaState, PageSlots
from priml.model.custom_types import Compiler
from priml.model.init import log_uniform
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.model.transformer.qwen3_5 import qwen35_delta_net
from priml.testing.bfb import (
    assert_bfb_against_golden,
    bfb_devices,
    first_tensor,
    move_to_device,
    portable_half_precision,
)
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_pprint_golden
from priml.testing.qwen3_5 import hf_tensor, torch_reference


if TYPE_CHECKING:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
else:
    from wrapt import lazy_import

    chunk_gated_delta_rule = lazy_import(
        "fla.ops.gated_delta_rule",
        "chunk_gated_delta_rule",
    )
    # 3.4s fresh-process import.
    DynamicCache = lazy_import("transformers.cache_utils", "DynamicCache")
    LinearAttentionCacheLayerMixin = lazy_import(
        "transformers.cache_utils",
        "LinearAttentionCacheLayerMixin",
    )
    Qwen3_5TextConfig = lazy_import(
        "transformers.models.qwen3_5.configuration_qwen3_5",
        "Qwen3_5TextConfig",
    )
    Qwen3_5GatedDeltaNet = lazy_import(
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "Qwen3_5GatedDeltaNet",
    )


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_gated_delta_net_rejects_non_multiple_v_heads():
    """``num_heads_v`` must be an integer multiple of ``num_heads_k``.

    Regression for MODEL-004: the GQA replication
    ``num_heads_v // num_heads_k`` silently truncated for non-multiples.
    """
    with pytest.raises(ValueError, match="multiple"):
        GatedDeltaNet.Config(
            channels_in=64,
            num_heads_k=4,
            num_heads_v=6,
            channels_k_head=16,
            channels_v_head=16,
        ).make()


@pytest.mark.parametrize(
    "name",
    [
        "num_heads_k",
        "num_heads_v",
        "channels_in",
        "channels_k_head",
        "channels_v_head",
        "conv_kernel_size",
    ],
)
def test_gated_delta_net_names_the_count_that_is_not_positive(name: str) -> None:
    config = GatedDeltaNet.Config()
    config.channels_in = 7
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 6
    config.channels_v_head = 5
    config.conv_kernel_size = 3
    match name:
        case "num_heads_k":
            config.num_heads_k = 0
        case "num_heads_v":
            config.num_heads_v = 0
        case "channels_in":
            config.channels_in = config.channels_out = 0
        case "channels_k_head":
            config.channels_k_head = 0
        case "channels_v_head":
            config.channels_v_head = 0
        case _:
            config.conv_kernel_size = 0

    with pytest.raises(ValueError, match="must be positive") as error:
        config.make()
    assert str(error.value) == f"{name} must be positive; got 0."


def test_gated_delta_net_builds_each_projection_from_its_config() -> None:
    config = GatedDeltaNet.Config()
    config.channels_in = 7
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 6
    config.channels_v_head = 5
    config.conv_kernel_size = 3
    config.init_weight = torch.nn.init.ones_
    config.depth_index = ((1, 3),)

    model = config.make()

    projections = (
        model.proj_qkv,
        model.proj_z,
        model.proj_b,
        model.proj_a,
        model.proj_out,
    )
    for projection in projections:
        assert projection.bias is None
        assert torch.equal(projection.weight, torch.ones_like(projection.weight))
    assert model.proj_out.depth_index == ((1, 3),)


def test_gated_delta_net_default_slots_build_todays_projections_bit_for_bit() -> None:
    torch.manual_seed(0)
    default = _slotted_delta().make()
    config = _slotted_delta()
    config.proj_qkv = Linear.Config()
    config.proj_z = Linear.Config()
    config.proj_b = Linear.Config()
    config.proj_a = Linear.Config()
    config.proj_out = Linear.Config()
    torch.manual_seed(0)
    slotted = config.make()
    assert default.state_dict().keys() == slotted.state_dict().keys()
    for name, value in default.state_dict().items():
        assert torch.equal(slotted.state_dict()[name], value), name


def test_gated_delta_net_slots_reach_every_projection() -> None:
    config = _slotted_delta()
    config.proj_qkv = LoraLinear.Config()
    config.proj_z = Linear.Config()
    config.proj_z.dtype = torch.bfloat16
    config.proj_b = Linear.Config()
    config.proj_b.dtype = torch.bfloat16
    config.proj_a = LoraLinear.Config()
    config.proj_out = LoraLinear.Config()
    model = config.make()
    assert model.proj_z.weight.dtype == model.proj_b.weight.dtype == torch.bfloat16
    for projection, shape in (
        (model.proj_qkv, (7, 2 * 2 * 6 + 4 * 5)),
        (model.proj_a, (7, 4)),
        (model.proj_out, (4 * 5, 7)),
    ):
        assert isinstance(projection, LoraLinear)
        assert (projection.in_features, projection.out_features) == shape
    assert (model.proj_z.out_features, model.proj_b.out_features) == (4 * 5, 4)


def test_gated_delta_net_loads_a_state_dict_with_the_old_projection_names() -> None:
    config = _slotted_delta()
    source = config.make()
    renames = {
        "proj_qkv": "in_proj_qkv",
        "proj_z": "in_proj_z",
        "proj_b": "in_proj_b",
        "proj_a": "in_proj_a",
        "proj_out": "out_proj",
    }
    legacy = {
        ".".join((renames.get(head, head), *rest)): value
        for (head, *rest), value in (
            (name.split("."), value) for name, value in source.state_dict().items()
        )
    }
    assert "in_proj_qkv.weight" in legacy

    target = config.make()
    target.load_state_dict(legacy)

    for name, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[name], value), name


def test_gated_delta_net_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="gated_delta_net",
        config=GatedDeltaNet.Config(
            channels_in=16,
            num_heads_k=2,
            num_heads_v=2,
            channels_k_head=8,
            channels_v_head=8,
        ),
    )


def test_gated_delta_net_mismatched_widths_reject_at_make() -> None:
    config = GatedDeltaNet.Config()
    config.channels_in = 8
    config.channels_out = 16

    with pytest.raises(ValueError, match="channels_in=8 must equal channels_out=16"):
        config.make()


def test_finalize_sizes_an_unsized_norm_and_keeps_a_stated_width() -> None:
    unsized = GatedDeltaNet.Config()
    unsized.channels_in = 6
    unsized.channels_v_head = 5
    unsized.norm = Linear.Config()
    finalized = unsized.finalize()
    assert isinstance(finalized.norm, Linear.Config)
    assert finalized.norm.channels_in == 5

    stated = GatedDeltaNet.Config()
    stated.channels_in = 6
    stated.channels_v_head = 5
    stated.norm = Linear.Config()
    stated.norm.channels_in = 3
    stated.norm.channels_out = 5
    finalized = stated.finalize()
    assert isinstance(finalized.norm, Linear.Config)
    assert finalized.norm.channels_in == 3


def test_the_norm_takes_the_output_gate_and_nothing_else_applies_it() -> None:
    config = _slotted_delta()
    config.norm = _GateOnly.Config()
    model = config.make()
    x = torch.randn(2, 3, 7)
    with torch.no_grad():
        assert torch.equal(model(x), model.proj_out(model.proj_z(x)))


def test_gated_delta_net_forward():
    m = GatedDeltaNet.Config(
        channels_in=64,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=16,
        channels_v_head=16,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_gated_delta_net_single_token():
    m = GatedDeltaNet.Config(
        channels_in=32,
        num_heads_k=2,
        num_heads_v=2,
        channels_k_head=8,
        channels_v_head=8,
    ).make()
    x = torch.randn(2, 3, 32)
    out = m(x)
    assert out.shape == (2, 3, 32)


def test_gated_delta_net_arbitrary_leading_dims():
    m = GatedDeltaNet.Config(
        channels_in=64,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=16,
        channels_v_head=16,
    ).make()
    x = torch.randn(2, 3, 8, 64)
    out = m(x)
    assert out.shape == (2, 3, 8, 64)


def test_gated_delta_net_never_initializes_a_closed_gate():
    """``A_log`` must stay finite: ``log(0)`` would close a head forever.

    ``uniform_(0, 16)`` is half-open and really does return exactly 0.0
    (measured once in 10M draws); the forward exponentiates ``A_log``, so a
    single ``-inf`` is a head that can never open again.
    """
    model = GatedDeltaNet.Config(channels_in=64, num_heads_k=2, num_heads_v=2).make()
    for _ in range(20):
        model.reset_parameters()
        assert bool(torch.isfinite(model.A_log).all())


def test_default_decay_init_is_the_log_of_a_draw_from_zero_to_sixteen() -> None:
    torch.manual_seed(0)
    weight = torch.empty(4096)

    GatedDeltaNet.Config().init_decay(weight)

    assert float(weight.max()) <= math.log(16)
    assert float(weight.max()) > math.log(15.9)
    assert float(weight.min()) < math.log(0.1)


@pytest.mark.gpu_triton
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_gated_delta_net_cuda_kernel_matches_the_torch_fallback() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    model = GatedDeltaNet.Config(
        channels_in=16,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=16,
        channels_v_head=8,
    ).make()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        expected = model(x)
        actual = model.cuda()(x.cuda()).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def test_gated_delta_net_routes_cuda_input_through_the_fla_kernels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chunk reaches fla's chunked kernel; a cached decode its recurrent one."""
    model = GatedDeltaNet.Config(
        channels_in=8,
        num_heads_k=1,
        num_heads_v=2,
        channels_k_head=2,
        channels_v_head=2,
    ).make()
    x = torch.randn(2, 4, 8)
    calls: list[tuple[str, bool, bool]] = []
    for name, kernel in (
        ("chunk_gated_delta_rule", gated_delta_rule.chunk_gated_delta_rule),
        (
            "fused_recurrent_gated_delta_rule",
            gated_delta_rule.recurrent_gated_delta_rule,
        ),
    ):
        monkeypatch.setattr(
            gated_delta_net,
            name,
            partial(_recorded, kernel, name=name, calls=calls),
        )

    with torch.no_grad():
        cached: dict[str, Tensor] = {}
        actual = [model(_CudaInput(x))] + [
            model(_CudaInput(x[:, chunk]), cache={(): cached})
            for chunk in (slice(0, 3), slice(3, 4))
        ]
        dense: dict[str, Tensor] = {}
        expected = [model(x)] + [
            model(x[:, chunk], cache={(): dense})
            for chunk in (slice(0, 3), slice(3, 4))
        ]

    assert calls == [
        ("chunk_gated_delta_rule", False, False),
        ("chunk_gated_delta_rule", False, True),
        ("fused_recurrent_gated_delta_rule", True, True),
    ]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got.as_subclass(Tensor), want, rtol=0, atol=0)


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_gated_delta_net_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="gated_delta_net",
        build_module=lambda: (
            GatedDeltaNet.Config(
                channels_in=8,
                num_heads_k=2,
                num_heads_v=2,
                channels_k_head=2,
                channels_v_head=2,
            )
            .make()
            .to(device)
        ),
        build_input=lambda: move_to_device(weyl_randn(2, 3, 8), device=device),
        seed=0,
        run=lambda m, x: first_tensor(m(x)),  # pyright: ignore[reportAny] -- the test helper accepts the model's untyped tuple output.
    )


def test_gated_delta_net_traces_and_places() -> None:
    """A fake accelerator input reaches fla only through its fake-backed op."""
    config = GatedDeltaNet.Config(
        channels_in=16,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=4,
        channels_v_head=3,
        conv_kernel_size=3,
    )
    module = config.make()
    x = torch.randn(2, 5, 16)
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())


def test_the_reference_configuration_traces() -> None:
    """Placement is not checked: the gated delta rule uses a compiled scan."""
    config = _qwen(key_heads=2, value_heads=4)
    module = config.make()
    assert cost(config, torch.randn(2, 3, 8)).params == sum(
        p.numel() for p in module.parameters()
    )


def test_a_fake_accelerator_input_reaches_fla_through_its_fake_backed_op() -> None:
    """A Triton launch would fail on fake tensors; the op's fake shapes the output."""
    module = GatedDeltaNet.Config(
        channels_in=16,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=4,
        channels_v_head=3,
        conv_kernel_size=3,
    ).make()
    x = torch.randn(2, 5, 16)
    with fake_accelerator("GatedDeltaNet") as device:
        out = module.to(device)(x.to(device))
    assert out.device.type == device.type
    assert out.shape == x.shape


def test_fla_chunk_wires_fla_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The op normalizes q and k, saves fla's internals, and casts each gradient back."""
    fakes = _FlaFakes()
    module = sys.modules[GatedDeltaNet.__module__]
    for name, fake in (
        ("custom_device_ctx", fakes.device_ctx),
        ("l2norm_fwd", fakes.l2norm_fwd),
        ("l2norm_bwd", fakes.l2norm_bwd),
        ("chunk_gated_delta_rule_fwd", fakes.chunk_fwd),
        ("chunk_gated_delta_rule_bwd", fakes.chunk_bwd),
    ):
        monkeypatch.setattr(module, name, fake)
    q, k = (torch.randn(2, 3, 4, 5).transpose(1, 2) for _ in range(2))
    v = torch.randn(2, 4, 3, 6)
    g, beta = torch.randn(2, 4, 3), torch.rand(2, 4, 3)
    grad_out = torch.randn(2, 4, 3, 6)
    leaves = q_, k_, v_, g_, beta_ = [
        t.clone().requires_grad_() for t in (q, k, v, g, beta)
    ]

    out = _fla_chunk(q_, k_, v_, g_, beta_)[0]
    dq, dk, dv, dg, dbeta = torch.autograd.grad(out, leaves, grad_out)

    assert fakes.scales == [5**-0.5, 5**-0.5]
    assert fakes.devices == [None, None]
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, v + 2 * q.sum(-1, keepdim=True) * beta[..., None])
    torch.testing.assert_close(fakes.normed[0], 2 * q)
    torch.testing.assert_close(fakes.normed[1], 2 * k)
    torch.testing.assert_close(dq, 3 * (2 * q + 1))
    torch.testing.assert_close(dk, 3 * (2 * k + 2))
    torch.testing.assert_close(dv, v + grad_out)
    torch.testing.assert_close(dg, g + 5)
    torch.testing.assert_close(dbeta, beta + 3)
    assert {t.dtype for t in (dq, dk, dv, dg, dbeta)} == {torch.float32}


@pytest.mark.parametrize(("length", "chunks"), [(64, 1), (65, 2)])
def test_fla_chunk_counts_eight_products_per_padded_chunk(
    length: int,
    chunks: int,
) -> None:
    """Fake inputs reach the formula; a 65th token pays a whole second chunk.

    Per 64-row chunk and value head, with key width 4 and value width 5:
    ``K K^T``, ``W = A (beta K)`` and ``Q K^T`` multiply 64 x 4 x 64; ``U = A V``
    and ``P V'`` multiply 64 x 64 x 5; ``Q S``, ``W S`` and ``K^T V'`` multiply
    64 x 4 x 5. The backward counts each product's two input gradients.
    """
    batch, heads, width_k, width_v = 2, 3, 4, 5
    products = (
        3 * 64 * 64 * width_k + 2 * 64 * 64 * width_v + 3 * 64 * width_k * width_v
    )
    with FakeTensorMode():
        q = torch.empty(batch, length, heads, width_k, requires_grad=True)
        k = torch.empty(batch, length, heads, width_k, requires_grad=True)
        v = torch.empty(batch, length, heads, width_v, requires_grad=True)
        g = torch.empty(batch, length, heads, requires_grad=True)
        beta = torch.empty(batch, length, heads, requires_grad=True)
        with FlopCounterMode(display=False) as forward:
            out = _fla_chunk(q, k, v, g, beta)[0]
        with FlopCounterMode(display=False) as backward:
            grads = torch.autograd.grad(out, (q, k, v, g, beta), torch.ones_like(out))

    assert out.shape == v.shape
    assert [grad.shape for grad in grads] == [t.shape for t in (q, k, v, g, beta)]
    assert forward.get_total_flops() == 2 * batch * heads * chunks * products
    assert backward.get_total_flops() == 2 * forward.get_total_flops()


@pytest.mark.gpu_triton
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_gated_delta_net_traces_on_cuda() -> None:
    """Fake CUDA tensors reach fla only through its op, never its Triton launch."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = GatedDeltaNet.Config(
        channels_in=16,
        num_heads_k=2,
        num_heads_v=4,
        channels_k_head=16,
        channels_v_head=8,
        conv_kernel_size=3,
    )

    traced = cost(config, torch.randn(2, 5, 16, device="cuda"))

    assert traced.params == sum(p.numel() for p in config.make().parameters())
    assert traced["flops", "primal", "matmul"].sum() > 0


@pytest.mark.gpu_triton
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_fla_chunk_op_matches_the_direct_fla_call_bit_for_bit() -> None:
    """The op's forward and its saved-internals backward equal fla's own autograd."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    q = torch.randn(2, 70, 3, 16, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 70, 3, 16, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(2, 70, 3, 8, device="cuda", dtype=torch.bfloat16)
    g = -torch.rand(2, 70, 3, device="cuda")
    beta = torch.rand(2, 70, 3, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn(2, 70, 3, 8, device="cuda", dtype=torch.bfloat16)
    results: list[tuple[Tensor, ...]] = []
    for wrapped in (False, True):
        leaves = q_, k_, v_, g_, beta_ = [
            t.clone().requires_grad_() for t in (q, k, v, g, beta)
        ]
        out = (
            _fla_chunk(q_, k_, v_, g_, beta_)[0]
            if wrapped
            else chunk_gated_delta_rule(
                q_,
                k_,
                v_,
                g=g_,
                beta=beta_,
                use_qk_l2norm_in_kernel=True,
            )[0]
        )
        results.append((out, *torch.autograd.grad(out, leaves, grad_out)))

    direct, through_op = results
    for expected, actual in zip(direct, through_op, strict=True):
        assert torch.equal(expected, actual)


def test_packed_rows_equal_each_row_run_alone_bit_for_bit() -> None:
    native = _qwen().make()
    # Batch 1: GatedDeltaNet.forward refuses packed rows in more than one row.
    x = torch.randn(1, 3 + 6 + 2, 8, requires_grad=True)
    bounds = torch.tensor([0, 3, 9, 11], dtype=torch.int32)
    packed = native(x, cu_seqlens=bounds)
    alone = torch.cat(
        [native(x[:, start:end]) for start, end in itertools.pairwise([0, 3, 9, 11])],
        dim=1,
    )
    assert torch.equal(packed, alone)
    # Run as one sequence, the later rows inherit the first row's state.
    whole = native(x).detach()
    assert (whole[:, :3] - packed[:, :3]).abs().max() < 1e-6
    assert (whole[:, 3:] - packed[:, 3:]).abs().max() > 1e-3
    (gradient,) = torch.autograd.grad(packed.square().sum(), x)
    (expected,) = torch.autograd.grad(alone.square().sum(), x)
    assert torch.equal(gradient, expected)


def test_packed_rows_refuse_a_cache_or_a_batch() -> None:
    native = _qwen().make()
    bounds = torch.tensor([0, 3, 5], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"cu_seqlens packs one row"):
        native(torch.randn(2, 5, 8), cu_seqlens=bounds)
    cache = {native.depth_index: native.alloc_kv_cache(batch=1, max_seq=5)}
    with pytest.raises(ValueError, match=r"cu_seqlens with a cache"):
        # Batch 1, so the cache is refused rather than the batch.
        native(torch.randn(1, 5, 8), cu_seqlens=bounds, cache=cache)
    with pytest.raises(TypeError, match=r"cu_seqlens must be a Tensor"):
        native(torch.randn(2, 5, 8), cu_seqlens=[0, 3, 5])


def test_packed_cuda_rows_reach_fla_once_with_their_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _qwen().make()
    # Batch 1: GatedDeltaNet.forward refuses packed rows in more than one row.
    x = torch.randn(1, 3 + 6 + 2, 8)
    bounds = torch.tensor([0, 3, 9, 11], dtype=torch.int32)
    calls: list[Tensor] = []
    monkeypatch.setattr(
        gated_delta_net,
        "chunk_gated_delta_rule",
        partial(_rows_alone, calls=calls),
    )
    with torch.no_grad():
        actual = native(_CudaInput(x), cu_seqlens=bounds)
        expected = native(x, cu_seqlens=bounds)
    assert len(calls) == 1
    assert calls[0].dtype == torch.int64
    assert calls[0].tolist() == [0, 3, 9, 11]
    torch.testing.assert_close(actual.as_subclass(Tensor), expected)


@pytest.mark.gpu_triton
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_packed_rows_on_cuda_equal_each_row_through_fla_alone() -> None:
    # Fla on both sides: against the torch kernels it drifts with row length.
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    native = _qwen().make().cuda()
    # Rows longer than one 64-token chunk, so fla's varlen chunking is exercised.
    lengths = (70, 130, 5)
    bounds = [0, *itertools.accumulate(lengths)]
    x = torch.randn(1, sum(lengths), 8, device="cuda")
    with torch.no_grad():
        packed = native(x, cu_seqlens=torch.tensor(bounds, device="cuda").int())
        alone = torch.cat(
            [
                native(
                    x[:, start:end],
                    cu_seqlens=torch.tensor([0, end - start], device="cuda").int(),
                )
                for start, end in itertools.pairwise(bounds)
            ],
            dim=1,
        )
    torch.testing.assert_close(packed, alone, rtol=0, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_delta_reference_forward_and_gradients(dtype: torch.dtype) -> None:
    reference = _reference().to(dtype=dtype)
    native = _qwen().make().to(dtype=dtype)
    native.load_state_dict(reference.state_dict(), strict=True)
    input_ref = torch.randn(2, 5, 8, dtype=dtype, requires_grad=True)
    input_native = input_ref.detach().clone().requires_grad_()
    with portable_half_precision():
        expected = hf_tensor(cast(object, reference(input_ref)))
        actual = native(input_native)
        assert torch.equal(actual, expected)
        expected.float().square().sum().backward()
        actual.float().square().sum().backward()
    assert input_native.grad is not None
    assert input_ref.grad is not None
    assert torch.equal(input_native.grad, input_ref.grad)
    hf_names = {
        "proj_qkv.weight": "in_proj_qkv.weight",
        "proj_z.weight": "in_proj_z.weight",
        "proj_b.weight": "in_proj_b.weight",
        "proj_a.weight": "in_proj_a.weight",
        "proj_out.weight": "out_proj.weight",
    }
    for name, parameter in native.named_parameters():
        expected_parameter = reference.get_parameter(hf_names.get(name, name))
        assert parameter.grad is not None
        assert expected_parameter.grad is not None
        assert torch.equal(parameter.grad, expected_parameter.grad), name


def test_delta_cache_continuation_and_serialization(tmp_path: Path) -> None:
    reference = _reference()
    native = _qwen().make()
    native.load_state_dict(reference.state_dict(), strict=True)
    config = Qwen3_5TextConfig(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
    )
    reference_cache = DynamicCache(config=config)
    cache = native.alloc_kv_cache(batch=2, max_seq=9)
    assert not cache
    reference_layer = reference_cache.layers[0]
    assert isinstance(reference_layer, LinearAttentionCacheLayerMixin)
    for length in (2, 1, 3, 1):
        x = torch.randn(2, length, 8)
        expected = hf_tensor(cast(object, reference(x, cache=reference_cache)))
        actual = native(x, cache={native.depth_index: cache})
        assert torch.equal(actual, expected)
        assert reference_layer.conv_states[0] is not None
        assert reference_layer.recurrent_states[0] is not None
        assert torch.equal(cache["conv_state"], reference_layer.conv_states[0])
        assert torch.equal(
            cache["recurrent_state"],
            reference_layer.recurrent_states[0],
        )
    path = tmp_path / "delta.pt"
    torch.save(cache, path)
    reloaded = torch.load(path, weights_only=True)
    assert isinstance(reloaded, dict)
    raw_cache = cast(dict[object, object], reloaded)
    assert all(
        isinstance(name, str) and isinstance(tensor, Tensor)
        for name, tensor in raw_cache.items()
    )
    tensor_cache = cast(dict[str, Tensor], reloaded)
    x = torch.randn(2, 3, 8)
    expected = native(x, cache={native.depth_index: cache})
    actual = native(x, cache={native.depth_index: tensor_cache})
    assert torch.equal(actual, expected)


def test_delta_warm_chunk_matches_the_reference_rounding() -> None:
    """Warm chunks of 2 and 33 tokens round SiLU as Hugging Face does."""
    reference = _reference()
    native = _qwen().make()
    native.load_state_dict(reference.state_dict(), strict=True)
    reference_cache = DynamicCache(
        config=Qwen3_5TextConfig(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        ),
    )
    cache = native.alloc_kv_cache(batch=2, max_seq=40)
    generator = torch.Generator().manual_seed(0)
    for length in (4, 1, 2, 33):
        x = torch.randn(2, length, 8, generator=generator)
        expected = hf_tensor(cast(object, reference(x, cache=reference_cache)))
        assert torch.equal(native(x, cache={native.depth_index: cache}), expected)


def test_delta_cold_chunk_shorter_than_a_long_kernel_matches_the_reference() -> None:
    """A cached first chunk shorter than the kernel is left-padded to one kernel.

    With a 40-tap convolution, a 20-token row is long enough that its SiLU
    rounding depends on the padded length.
    """
    reference = _reference(kernel=40)
    native = _qwen(kernel=40).make()
    native.load_state_dict(reference.state_dict(), strict=True)
    reference_cache = DynamicCache(
        config=Qwen3_5TextConfig(
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        ),
    )
    cache = native.alloc_kv_cache(batch=2, max_seq=20)
    x = torch.randn(2, 20, 8, generator=torch.Generator().manual_seed(0))
    expected = hf_tensor(cast(object, reference(x, cache=reference_cache)))
    assert torch.equal(native(x, cache={native.depth_index: cache}), expected)
    assert cache["conv_state"].shape == (2, 2 * 4 + 2 * 3, 40)


def test_delta_grouped_key_heads_match_the_reference() -> None:
    """Two key heads, each shared by two value heads, split and repeat per head."""
    reference = _reference(key_heads=2, value_heads=4)
    native = _qwen(key_heads=2, value_heads=4).make()
    native.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(0))
    expected = hf_tensor(cast(object, reference(x)))
    assert torch.equal(native(x), expected)


def test_delta_masking_and_arbitrary_batch_shape() -> None:
    reference = _reference()
    native = _qwen().make()
    native.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 3, 4, 8)
    mask = torch.tensor([[[0, 0, 1, 1]]]).expand(2, 3, 4)
    expected = hf_tensor(
        cast(object, reference(x.reshape(6, 4, 8), attention_mask=mask.reshape(6, 4))),
    )
    actual = native(x, attention_mask=mask)
    assert torch.equal(actual.reshape(6, 4, 8), expected)


@pytest.mark.parametrize("attention_mask", [object(), "padding"])
def test_delta_rejects_non_tensor_attention_mask(attention_mask: object) -> None:
    native = _qwen().make()
    with pytest.raises(TypeError, match=r"^attention_mask must be a Tensor or None\.$"):
        native(torch.randn(2, 3, 8), attention_mask=attention_mask)


def test_delta_float64_mask_keeps_the_input_dtype() -> None:
    native = _qwen().make()
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(0))
    output = native(x, attention_mask=torch.ones(2, 3, dtype=torch.float64))
    assert output.dtype == torch.float32
    assert torch.equal(output, native(x))


def test_delta_float32_convolution_in_a_bfloat16_layer_keeps_the_layer_dtype() -> None:
    """The depthwise convolution runs at its own dtype; the chunk keeps the input's."""
    native = _qwen().make().to(dtype=torch.bfloat16)
    native.conv1d.float()
    cache = native.alloc_kv_cache(batch=2, max_seq=3)
    output = native(
        torch.randn(2, 3, 8, dtype=torch.bfloat16),
        cache={native.depth_index: cache},
    )
    assert output.dtype == torch.bfloat16
    assert cache["conv_state"].dtype == torch.bfloat16


def test_delta_cache_is_keyed_by_the_configured_depth_index() -> None:
    config = _qwen(key_heads=2, value_heads=4)
    config.depth_index = ((1, 2),)
    native = config.make()
    cache: dict[str, Tensor] = {}
    native(torch.randn(2, 3, 8), cache={((1, 2),): cache})
    assert set(cache) == {"conv_state", "recurrent_state"}


def test_delta_layer_with_no_cached_state_runs_uncached() -> None:
    native = _qwen().make()
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(0))
    cache: dict[tuple[tuple[int, int], ...], object] = {native.depth_index: None}
    assert torch.equal(native(x, cache=cache), native(x))


@pytest.mark.parametrize("state_name", ["conv_state", "recurrent_state"])
def test_delta_rejects_partial_cache_without_mutation(state_name: str) -> None:
    native = _qwen().make()
    cache = {state_name: torch.randn(2, 3, 4, 5)}
    original = cache[state_name].clone()
    with pytest.raises(
        TypeError,
        match=r"^cache must be empty or contain only Tensor conv_state and "
        r"recurrent_state\.$",
    ):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
    assert cache.keys() == {state_name}
    assert torch.equal(cache[state_name], original)


@pytest.mark.parametrize(
    ("state_name", "axis", "dtype_or_layout", "device"),
    [
        ("conv_state", 0, None, None),
        ("conv_state", 1, None, None),
        ("conv_state", 2, None, None),
        ("recurrent_state", 0, None, None),
        ("recurrent_state", 1, None, None),
        ("recurrent_state", 2, None, None),
        ("recurrent_state", 3, None, None),
        ("conv_state", None, torch.bfloat16, None),
        ("recurrent_state", None, torch.bfloat16, None),
        ("conv_state", None, None, torch.device("meta")),
        ("recurrent_state", None, None, torch.device("meta")),
        ("conv_state", None, torch.sparse_coo, None),
        ("recurrent_state", None, torch.sparse_coo, None),
    ],
    ids=(
        "conv-batch",
        "conv-channels",
        "conv-kernel",
        "recurrent-batch",
        "recurrent-heads",
        "recurrent-key-width",
        "recurrent-value-width",
        "conv-dtype",
        "recurrent-dtype",
        "conv-device",
        "recurrent-device",
        "conv-layout",
        "recurrent-layout",
    ),
)
def test_delta_rejects_incompatible_cache_state_without_mutation(
    state_name: str,
    axis: int | None,
    dtype_or_layout: torch.dtype | torch.layout | None,
    device: torch.device | None,
) -> None:
    native = _qwen().make()
    cache = native.alloc_kv_cache(batch=2, max_seq=3)
    native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
    state = cache[state_name]
    if axis is not None:
        cache[state_name] = state.narrow(axis, start=0, length=1).clone()
    elif dtype_or_layout is torch.sparse_coo:
        cache[state_name] = state.to_sparse()
    elif dtype_or_layout is not None:
        assert isinstance(dtype_or_layout, torch.dtype)
        cache[state_name] = state.to(dtype=dtype_or_layout)
    else:
        assert device is not None
        cache[state_name] = state.to(device=device)
    original = dict(cache)
    original_values = {
        name: tensor.clone()
        for name, tensor in cache.items()
        if tensor.device.type != "meta"
    }
    with pytest.raises(ValueError, match=r"^cache state is incompatible with input\.$"):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
    assert cache.keys() == original.keys()
    for name, tensor in cache.items():
        assert tensor is original[name]
        if name in original_values:
            assert torch.equal(
                tensor.to_dense(),
                other=original_values[name].to_dense(),
            )


@pytest.mark.parametrize("autocast", [False, True])
def test_delta_cache_matches_projection_and_recurrence_dtypes(autocast: bool) -> None:
    native = _qwen().make()
    cache = native.alloc_kv_cache(batch=1, max_seq=2)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
    expected_conv_dtype = torch.bfloat16 if autocast else torch.float32
    assert cache["conv_state"].dtype == expected_conv_dtype
    assert cache["recurrent_state"].dtype == torch.float32


def test_delta_cache_requires_the_rule_to_return_its_final_state() -> None:
    config = _qwen()
    config.delta_rule = _stateless
    native = config.make()
    cache = native.alloc_kv_cache(batch=2, max_seq=4)
    with pytest.raises(ValueError, match=r"^Delta kernel returned no cache state\.$"):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})


@pytest.mark.parametrize("family", ["default", "reference", "reference-ungated"])
def test_paged_rows_continue_each_slot_as_a_dense_cache_does(family: str) -> None:
    """The sampler keeps a state slot per sequence; each step continues it."""
    config = (
        GatedDeltaNet.Config()
        if family == "default"
        else _qwen(key_heads=2, value_heads=4, width_k=3, width_v=5)
    )
    config.channels_in = 8
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 3
    config.channels_v_head = 5
    if family == "reference-ungated":
        config.norm = GatedDeltaNet.Config().norm
    # Slow decays, so a row's state still matters at its next step.
    config.init_decay = partial(log_uniform, low=0.01, high=0.1)
    torch.manual_seed(0)
    native = config.make().eval()
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        actual, state, lengths = _paged_run(native, xs)
        for row, slot in ((0, 2), (1, 1)):
            expected, cache = _dense_run(native, xs[row], lengths[row])
            torch.testing.assert_close(actual[row], expected)
            torch.testing.assert_close(
                state.recurrent[slot],
                cache["recurrent_state"][0],
            )
            # The packed projection rounds unlike each row's alone on a CPU.
            torch.testing.assert_close(state.conv[slot], cache["conv_state"][0, :, 1:])
    assert not state.conv[0].any()
    assert not state.recurrent[0].any()


@pytest.mark.parametrize("fused", [["qkvz"], ["ba"], ["qkvz", "ba"]])
def test_a_fused_projection_holds_the_two_it_replaces_and_changes_no_output(
    fused: list[str],
) -> None:
    """Over a dense cache, packed rows, and a state pool on the host."""
    config = _slotted_delta()
    config.channels_in = 8
    apart = config.make().eval()
    state = apart.state_dict()
    for name in fused:
        setattr(config, f"proj_{name}", Linear.Config())
        # ``qkvz`` is qkv then z; ``ba``, b then a.
        state[f"proj_{name}.weight"] = torch.cat(
            [state.pop(f"proj_{part}.weight") for part in (name[:-1], name[-1])],
        )
    joined = config.make().eval()
    joined.load_state_dict(state)
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    bounds = torch.tensor([0, 5, 12], dtype=torch.int32)
    with torch.no_grad():
        runs = [
            [
                _dense_run(net, xs[1], [4, 2, 1])[0],
                net(torch.cat(xs)[None], cu_seqlens=bounds),
                *_paged_run(net, xs)[0],
            ]
            for net in (joined, apart)
        ]
    torch.testing.assert_close(*runs)


def test_resetting_draws_each_fused_projection_again() -> None:
    config = _slotted_delta()
    config.proj_qkvz = Linear.Config(init_weight=nn.init.ones_)
    config.proj_ba = Linear.Config(init_weight=nn.init.ones_)
    config.init_weight = nn.init.ones_
    net = config.make()
    with torch.no_grad():
        for parameter in net.parameters():
            parameter.zero_()
    net.reset_parameters()
    for projection in (net.proj_qkvz, net.proj_ba, net.proj_out):
        assert projection is not None
        assert torch.equal(projection.weight, torch.ones_like(projection.weight))


@pytest.mark.parametrize(
    ("fused", "slot"),
    [
        ("proj_qkvz", "proj_qkv"),
        ("proj_qkvz", "proj_z"),
        ("proj_ba", "proj_b"),
        ("proj_ba", "proj_a"),
    ],
)
def test_a_fused_projection_refuses_one_it_takes_the_place_of(
    fused: str,
    slot: str,
) -> None:
    """Its weight would be left out of the forward."""
    config = _slotted_delta()
    setattr(config, fused, Linear.Config())
    setattr(config, slot, Linear.Config())
    with pytest.raises(ValueError, match=f"{fused} takes the place of proj_"):
        config.make()


def test_paged_cuda_rows_reach_fla_with_each_slot_s_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rows of many tokens chunk; those of one, a mixed step's too, update their slots."""
    calls: list[tuple[Tensor, Tensor | None]] = []
    monkeypatch.setattr(
        gated_delta_net,
        "chunk_gated_delta_rule",
        partial(_varlen_rows, calls=calls),
    )
    stepped = _decode_on_the_host(monkeypatch)
    torch.manual_seed(0)
    native = _qwen().make().eval()
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        expected, host, _ = _paged_run(native, xs)
        actual, state, _ = _paged_run(native, (_CudaInput(xs[0]), _CudaInput(xs[1])))
    # Both rows prefill together; then the second prefills beside a decode, alone.
    assert [tuple(initial.shape) for initial, _ in calls] == [
        (2, 2, 4, 3),
        (1, 2, 4, 3),
    ]
    assert not calls[0][0].any()
    assert calls[1][0].any()
    assert calls[0][1] is not None
    assert calls[0][1].tolist() == [0, 3, 7]
    assert calls[1][1] is None
    assert [len(cast(Tensor, call.args[0])) for call in stepped.call_args_list] == [
        1,
        2,
    ]
    # The kernel steps the pool itself, not a copy of the rows' slots.
    assert stepped.call_args.args[1] is state.recurrent
    torch.testing.assert_close(state.recurrent, host.recurrent)
    torch.testing.assert_close(state.conv, host.conv)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got.as_subclass(Tensor), want)


def test_one_paged_row_reaches_fla_as_a_batch_of_one_without_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One sequence takes fla's dense path, which reads no bounds back to the host."""
    bounds: list[object] = []
    monkeypatch.setattr(
        gated_delta_net,
        "chunk_gated_delta_rule",
        partial(_unbounded_rows, bounds=bounds),
    )
    _decode_on_the_host(monkeypatch)
    torch.manual_seed(0)
    native = _qwen().make().eval()
    x = torch.randn(5, 8)
    slots = PageSlots(
        mapping=torch.zeros(0, dtype=torch.long),
        states=torch.tensor([1]),
    )
    state = native.alloc_paged_state(num_states=2, slots=slots)
    outputs: list[Tensor] = []
    with torch.no_grad():
        for start, end, longest in ((0, 4, 4), (4, 5, 1)):
            outputs.append(
                native(
                    _CudaInput(x[start:end]),
                    cache={native.depth_index: state},
                    cu_seqlens=torch.tensor([0, end - start], dtype=torch.int32),
                    max_seqlen_q=longest,
                    prompts=_prompts([end - start]),
                ).as_subclass(Tensor),
            )
        expected, _ = _dense_run(native, x, [4, 1])
    assert bounds == [None]
    torch.testing.assert_close(torch.cat(outputs), expected)


def test_a_decode_steps_every_row_in_one_call_reading_no_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A captured decode graph may not read the boundaries back to the host."""
    stepped = Mock(wraps=gated_delta_rule.recurrent_gated_delta_rule)
    chunked = Mock(wraps=gated_delta_rule.chunk_gated_delta_rule)
    monkeypatch.setattr(gated_delta_rule, "recurrent_gated_delta_rule", stepped)
    monkeypatch.setattr(gated_delta_rule, "chunk_gated_delta_rule", chunked)
    torch.manual_seed(0)
    native = _qwen().make().eval()
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        _paged_run(native, xs)
    # The prefill's 2 rows and the mixed step's 2 chunk; the decode steps once.
    assert chunked.call_count == 4
    assert stepped.call_count == 1
    query = cast(Tensor, stepped.call_args.kwargs["query"])
    assert query.shape[:2] == (2, 1)
    slots = PageSlots(
        mapping=torch.zeros(0, dtype=torch.long),
        states=torch.tensor([1, 2]),
    )
    state = native.alloc_paged_state(num_states=3, slots=slots)
    with torch.no_grad():
        # A meta tensor has no values to read.
        output = native(
            torch.randn(2, 8),
            cache={native.depth_index: state},
            cu_seqlens=torch.empty(3, dtype=torch.int32, device="meta"),
            max_seqlen_q=1,
        )
    assert output.device.type == "cpu"


def test_a_cuda_decode_copies_no_lone_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Joining one tensor copies it: a launch more in every layer of every decode."""
    _decode_on_the_host(monkeypatch)
    native = _qwen().make().eval()
    slots = PageSlots(
        mapping=torch.zeros(0, dtype=torch.long),
        states=torch.tensor([1, 2]),
    )
    state = native.alloc_paged_state(num_states=3, slots=slots)
    joined = Mock(wraps=torch.cat)
    monkeypatch.setattr(torch, "cat", joined)
    with torch.no_grad():
        native(
            _CudaInput(torch.randn(2, 8)),
            cache={native.depth_index: state},
            cu_seqlens=torch.arange(3, dtype=torch.int32),
            max_seqlen_q=1,
        )
    sizes = [len(cast("Sequence[Tensor]", c.args[0])) for c in joined.call_args_list]
    assert 1 not in sizes


def test_the_compiler_runs_the_rates_and_the_gated_norm_and_changes_no_bit() -> None:
    """Two compiled functions run beside the kernels of a state pool's rows."""
    torch.manual_seed(0)
    config = _qwen()
    eager = config.make().eval()
    compiler = Mock(side_effect=spied)
    config.compiler = cast(Compiler, compiler)
    compiled = config.make().eval()
    compiled.load_state_dict(eager.state_dict())
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        expected, _, _ = _paged_run(eager, xs)
        actual, _, _ = _paged_run(compiled, xs)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    assert compiler.call_count == 2
    for piece in (compiled._rates, compiled._gated):
        assert [len(call.args) for call in cast(Mock, piece).call_args_list] == [3] * 3


def test_a_state_pool_needs_the_rows_boundaries() -> None:
    native = _qwen().make()
    slots = PageSlots(mapping=torch.zeros(0, dtype=torch.long))
    state = native.alloc_paged_state(num_states=2, slots=slots)
    with pytest.raises(TypeError, match="needs cu_seqlens"):
        native(torch.randn(3, 8), cache={native.depth_index: state})


def test_a_state_pool_on_cuda_needs_its_prompts_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _decode_on_the_host(monkeypatch)
    native = _qwen().make()
    slots = PageSlots(
        mapping=torch.zeros(0, dtype=torch.long),
        states=torch.tensor([1]),
    )
    state = native.alloc_paged_state(num_states=2, slots=slots)
    message = r"^A state pool needs its prompts' chunks\.$"
    with torch.no_grad(), pytest.raises(TypeError, match=message):
        native(
            _CudaInput(torch.randn(3, 8)),
            cache={native.depth_index: state},
            cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
            max_seqlen_q=3,
        )


def test_a_state_pool_requires_the_kernel_to_return_its_final_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gated_delta_rule, "chunk_gated_delta_rule", _stateless)
    native = _qwen().make()
    slots = PageSlots(
        mapping=torch.zeros(0, dtype=torch.long),
        states=torch.tensor([1, 2]),
    )
    state = native.alloc_paged_state(num_states=3, slots=slots)
    with pytest.raises(ValueError, match=r"^Delta kernel returned no cache state\.$"):
        native(
            torch.randn(5, 8),
            cache={native.depth_index: state},
            cu_seqlens=torch.tensor([0, 2, 5], dtype=torch.int32),
            max_seqlen_q=3,
        )


def test_paged_rows_keep_the_layer_dtype_around_a_float32_convolution() -> None:
    native = _qwen(key_heads=2, value_heads=4).make().to(dtype=torch.bfloat16)
    native.conv1d.float()
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        outputs, state, _ = _paged_run(native, (xs[0].bfloat16(), xs[1].bfloat16()))
    assert {output.dtype for output in outputs} == {torch.bfloat16}
    assert state.conv.dtype == torch.float32


@pytest.mark.parametrize(
    ("device", "dtype", "expected"),
    [
        (None, None, ("cpu", torch.bfloat16)),
        ("meta", torch.float16, ("meta", torch.float16)),
    ],
    ids=["weights", "placed"],
)
def test_a_state_pool_follows_the_weights_unless_placed(
    device: str | None,
    dtype: torch.dtype | None,
    expected: tuple[str, torch.dtype],
) -> None:
    native = _qwen().make().to(dtype=torch.bfloat16)
    state = native.alloc_paged_state(
        num_states=2,
        slots=PageSlots(),
        device=device,
        dtype=dtype,
    )
    assert (state.conv.device.type, state.conv.dtype) == expected
    assert state.recurrent.device == state.conv.device


def test_a_recurrent_state_pool_is_float32_whatever_the_default_dtype() -> None:
    native = _qwen().make()
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        state = native.alloc_paged_state(num_states=2, slots=PageSlots())
    finally:
        torch.set_default_dtype(default)
    assert state.recurrent.dtype == torch.float32


@pytest.mark.parametrize("decode", [False, True])
def test_paged_rows_run_wholly_on_the_pool_s_device(
    monkeypatch: pytest.MonkeyPatch,
    *,
    decode: bool,
) -> None:
    """Every index the rows' convolution builds lives beside the pool."""
    monkeypatch.setattr(gated_delta_net, "chunk_gated_delta_rule", _held)
    native = _qwen().make()
    with fake_accelerator("GatedDeltaNet") as device:
        native = native.to(device)
        slots = PageSlots(
            mapping=torch.zeros(0, dtype=torch.long, device=device),
            states=torch.tensor([2, 1], device=device),
        )
        state = native.alloc_paged_state(num_states=3, slots=slots)
        output = native(
            torch.randn(2, 8, device=device),
            cache={native.depth_index: state},
            cu_seqlens=torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            max_seqlen_q=1 if decode else 2,
            prompts=_prompts([1, 1], device=device),
        )
    assert (output.device.type, output.shape) == (device.type, (2, 8))


@pytest.mark.gpu_triton
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_paged_rows_on_cuda_continue_as_on_the_host() -> None:
    """Fla's varlen kernels, from gathered states, against priml's own per row."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    native = _qwen().make().eval()
    xs = (torch.randn(5, 8), torch.randn(7, 8))
    with torch.no_grad():
        expected, host, _ = _paged_run(native, xs)
        actual, device, _ = _paged_run(native.cuda(), (xs[0].cuda(), xs[1].cuda()))
    # fla's dots round in TF32; a row continued from the wrong state is off by tenths.
    close = partial(torch.testing.assert_close, rtol=0, atol=1e-3)
    for got, want in zip(actual, expected, strict=True):
        close(got.cpu(), want)
    close(device.recurrent.cpu(), host.recurrent)
    close(device.conv.cpu(), host.conv)


def _slotted_delta() -> GatedDeltaNet.Config:
    config = GatedDeltaNet.Config()
    config.channels_in = 7
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 6
    config.channels_v_head = 5
    config.conv_kernel_size = 3
    return config


def _qwen(
    *,
    key_heads: int = 1,
    value_heads: int = 2,
    kernel: int = 4,
    width_k: int = 4,
    width_v: int = 3,
) -> GatedDeltaNet.Config:
    """Return the delta layer as ``Qwen35.Config.from_hf`` configures it."""
    config = qwen35_delta_net(eps=1e-6)
    config.channels_in = 8
    config.num_heads_k = key_heads
    config.num_heads_v = value_heads
    config.channels_k_head = width_k
    config.channels_v_head = width_v
    config.conv_kernel_size = kernel
    return config


def _reference(
    *,
    key_heads: int = 1,
    value_heads: int = 2,
    kernel: int = 4,
) -> nn.Module:
    pytest.importorskip("transformers")
    config = Qwen3_5TextConfig(
        hidden_size=8,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        linear_key_head_dim=4,
        linear_value_head_dim=3,
        linear_num_key_heads=key_heads,
        linear_num_value_heads=value_heads,
        linear_conv_kernel_dim=kernel,
    )
    return torch_reference(Qwen3_5GatedDeltaNet(config, layer_idx=0))


# A 3-token and a 4-token prefill run packed together, then one decodes while the other
# prefills 2 more, then both decode: 5 and 7 tokens in all.
def _paged_run(
    native: GatedDeltaNet,
    xs: tuple[Tensor, Tensor],
) -> tuple[list[Tensor], PagedDeltaState, list[list[int]]]:
    """Run two sequences' packed rows through state slots 2 and 1."""
    steps = (((3, 4), 4), ((1, 2), 2), ((1, 1), 1))
    slots = PageSlots(mapping=torch.zeros(0, dtype=torch.long))
    state = native.alloc_paged_state(num_states=3, slots=slots)
    slots.states = torch.tensor([2, 1], device=xs[0].device)
    done = [0, 0]
    outputs: list[list[Tensor]] = [[], []]
    for lengths, longest in steps:
        rows = [
            x[start : start + n] for x, start, n in zip(xs, done, lengths, strict=True)
        ]
        bounds = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
        packed = native(
            torch.cat(rows),
            cache={native.depth_index: state},
            cu_seqlens=bounds.to(xs[0].device),
            max_seqlen_q=longest,
            decode_rows=int(lengths[0] == 1) + int(longest == 1),
            prompts=_prompts([n for n in lengths if n > 1], device=xs[0].device),
        )
        for row, output in enumerate(packed.split(lengths)):
            outputs[row].append(output)
        done = [start + n for start, n in zip(done, lengths, strict=True)]
    return (
        [torch.cat(row) for row in outputs],
        state,
        [[step[0][row] for step in steps] for row in range(2)],
    )


def _prompts(
    lengths: Sequence[int],
    *,
    device: torch.device | None = None,
) -> tuple[Tensor, Tensor]:
    """Return the bounds and the chunks of rows of at most 64 tokens each."""
    bounds = list(itertools.accumulate(lengths, initial=0))
    chunks = [[row, 0] for row in range(len(lengths))]
    return (
        torch.tensor(bounds, dtype=torch.int32, device=device),
        torch.tensor(chunks, dtype=torch.int32, device=device),
    )


def _dense_run(
    native: GatedDeltaNet,
    x: Tensor,
    lengths: Sequence[int],
) -> tuple[Tensor, dict[str, Tensor]]:
    """Run one sequence's ``[T, C]`` tokens through a dense cache in chunks."""
    # A dense cache holds one length for every row, so each sequence runs alone.
    cache = native.alloc_kv_cache(batch=1, max_seq=x.shape[0])
    outputs: list[Tensor] = []
    start = 0
    for length in lengths:
        outputs.append(
            native(x[None, start : start + length], cache={native.depth_index: cache}),
        )
        start += length
    return torch.cat(outputs, dim=1)[0], cache


def _recorded(
    kernel: Callable[..., tuple[Tensor, Tensor | None]],
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    name: str,
    calls: list[tuple[str, bool, bool]],
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[Tensor, Tensor | None]:
    """Stand in for one of fla's kernels with priml's, recording each call."""
    assert use_qk_l2norm_in_kernel
    calls.append((name, initial_state is not None, output_final_state))
    return kernel(
        query.as_subclass(Tensor),
        key.as_subclass(Tensor),
        value.as_subclass(Tensor),
        g=g.as_subclass(Tensor),
        beta=beta.as_subclass(Tensor),
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )


def _rows_alone(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    calls: list[Tensor],
    g: Tensor,
    beta: Tensor,
    cu_seqlens: Tensor,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[Tensor, None]:
    """Stand in for fla's varlen chunk with priml's kernel on each row alone."""
    assert use_qk_l2norm_in_kernel
    calls.append(cu_seqlens)
    rows = [
        gated_delta_rule.chunk_gated_delta_rule(
            query=query[:, start:end],
            key=key[:, start:end],
            value=value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            use_qk_l2norm_in_kernel=True,
        )[0]
        for start, end in itertools.pairwise(cast(Sequence[int], cu_seqlens.tolist()))
    ]
    return torch.cat(rows, dim=1), None


def _varlen_rows(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    calls: list[tuple[Tensor, Tensor | None]],
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    output_final_state: bool,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[Tensor, Tensor | None]:
    """Stand in for fla's varlen chunk with the host's per-row path."""
    assert output_final_state
    # Fla counts the chunks itself, off the device, unless it is told both.
    assert (cu_seqlens is None) == (chunk_indices is None)
    assert use_qk_l2norm_in_kernel
    calls.append((initial_state, cu_seqlens))
    return gated_delta_net._delta_rows(
        query.as_subclass(Tensor),
        key.as_subclass(Tensor),
        value.as_subclass(Tensor),
        g=g.as_subclass(Tensor),
        beta=beta.as_subclass(Tensor),
        initial=initial_state.as_subclass(Tensor),
        cu_seqlens=torch.tensor([0, query.shape[1]])
        if cu_seqlens is None
        else cu_seqlens,
        decode=False,
    )


def _decode_on_the_host(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Stand in for the in-place decode kernels; return the delta step's mock."""
    stepped = Mock(side_effect=_step_slots)
    monkeypatch.setattr(paged_delta_kernel, "_convolve_slots", _convolve_slots)
    monkeypatch.setattr(paged_delta_kernel, "_step_slots", stepped)
    return stepped


def _convolve_slots(
    x: Tensor,
    conv: Tensor,
    weight: Tensor,
    slots: Tensor,
    bounds: Tensor,
    **sizes: int,
) -> Tensor:
    del sizes
    outputs: list[Tensor] = []
    pieces = x.as_subclass(Tensor).split(cast(Sequence[int], bounds.diff().tolist()))
    for slot, piece in zip(slots, pieces, strict=True):
        inputs = torch.cat((conv[slot], piece.T), dim=-1)
        conv[slot] = inputs[:, len(piece) :]
        windows = inputs.unfold(-1, size=weight.shape[-1], step=1)
        outputs.append(functional.silu((windows * weight).sum(-1)).T)
    # A kernel's output lies where its input does.
    return _CudaInput(torch.cat(outputs))


def _step_slots(
    qkv: Tensor,
    recurrent: Tensor,
    g: Tensor,
    beta: Tensor,
    slots: Tensor,
    **sizes: int,
) -> Tensor:
    del sizes
    heads, width_k, width_v = recurrent.shape[1:]
    keyed = (qkv.shape[1] - heads * width_v) // 2
    q, k, v = qkv.split((keyed, keyed, heads * width_v), dim=1)
    q, k = (
        t.reshape(len(slots), 1, -1, width_k).repeat_interleave(
            heads * width_k // keyed,
            dim=2,
        )
        for t in (q, k)
    )
    output, state = gated_delta_rule.recurrent_gated_delta_rule(
        q,
        k,
        v.reshape(len(slots), 1, heads, width_v),
        g=g.as_subclass(Tensor)[:, None],
        beta=beta.as_subclass(Tensor)[:, None],
        initial_state=recurrent[slots],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert state is not None
    recurrent[slots] = state
    return output[:, 0]


def _unbounded_rows(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    bounds: list[object],
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor,
    output_final_state: bool,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    use_qk_l2norm_in_kernel: bool,
) -> tuple[Tensor, Tensor | None]:
    """Stand in for fla's kernels on one row, recording the bounds it was given."""
    assert output_final_state
    assert chunk_indices is None
    assert use_qk_l2norm_in_kernel
    bounds.append(cu_seqlens)
    return gated_delta_net._delta_rows(
        query.as_subclass(Tensor),
        key.as_subclass(Tensor),
        value.as_subclass(Tensor),
        g=g.as_subclass(Tensor),
        beta=beta.as_subclass(Tensor),
        initial=initial_state.as_subclass(Tensor),
        cu_seqlens=torch.tensor([0, query.shape[1]]),
        decode=query.shape[1] == 1,
    )


def _stateless(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    **kwargs: object,
) -> tuple[Tensor, None]:
    """Return zeros and no final state, as a kernel that drops it would."""
    del query, key, kwargs
    return torch.zeros_like(value), None


def _held(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    initial_state: Tensor,
    **kwargs: object,
) -> tuple[Tensor, Tensor]:
    """Return zeros and the initial state unchanged, on the inputs' device."""
    del query, key, kwargs
    return torch.zeros_like(value), initial_state


class _CudaInput(Tensor):
    """CPU storage with the CUDA flag set, to reach the fla dispatch."""

    is_cuda = True


class _FlaFakes:
    """CPU stand-ins for fla's kernels that record what each receives."""

    def __init__(self) -> None:
        self.scales: list[float] = []
        self.devices: list[int | None] = []
        self.normed: list[Tensor] = []

    def device_ctx(self, index: int | None) -> AbstractContextManager[object]:
        self.devices.append(index)
        return nullcontext()

    def l2norm_fwd(self, x: Tensor) -> tuple[Tensor, Tensor]:
        assert x.is_contiguous()
        return 2 * x, x.new_full(x.shape[:-1], 3.0)

    def l2norm_bwd(self, y: Tensor, rstd: Tensor, dy: Tensor) -> Tensor:
        self.normed.append(y)
        return dy * rstd[..., None]

    def chunk_fwd(
        self,
        *,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        g: Tensor,
        beta: Tensor,
        scale: float,
        initial_state: Tensor | None,
        output_final_state: bool,
    ) -> tuple[Tensor, ...]:
        assert initial_state is None
        assert not output_final_state
        self.scales.append(scale)
        out = (v + q.sum(-1, keepdim=True) * beta[..., None]).double()
        a = k.new_full((*v.shape[:-1], 64), 5.0)
        return (g + 1, out, a, *([k] * 6))

    def chunk_bwd(self, **kwargs: Unpack[_ChunkBwdKwargs]) -> tuple[Tensor, ...]:
        assert kwargs["initial_state"] is None
        assert kwargs["dht"] is None
        a = kwargs["A"]
        assert torch.equal(a, torch.full_like(a, 5.0))
        self.scales.append(kwargs["scale"])
        k = kwargs["k"]
        return (
            kwargs["q"].double() + 1,
            k.double() + 2,
            kwargs["v"].double() + kwargs["do"],
            kwargs["beta"].double() + 3,
            kwargs["g"].double() + 4,
            k,
            k,
            k,
        )


class _GateOnly(nn.Module):
    """Return the gate it is handed, so the layer's output shows every gating."""

    class Config(Fig["_GateOnly"]):
        channels_in: int = -1
        """Per-head value width, filled by the layer."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    def reset_parameters(self) -> None:
        """Hold no parameters."""

    @override
    def forward(self, x: Tensor, *, gate: Tensor, **kwargs: object) -> Tensor:
        del x, kwargs
        return gate


class _ChunkBwdKwargs(TypedDict):
    """The keywords ``chunk_gated_delta_rule_bwd`` receives from the op."""

    q: Tensor
    k: Tensor
    v: Tensor
    g: Tensor
    beta: Tensor
    A: Tensor
    scale: float
    initial_state: Tensor | None
    do: Tensor
    dht: Tensor | None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
