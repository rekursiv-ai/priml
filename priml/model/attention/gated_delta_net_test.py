r"""Tests for gated_delta_net module.

Regenerate the numerical golden after an intentional change with::

    uv --quiet run --frozen pytest priml/model/attention/gated_delta_net_test.py --regenerate-b4b

Run regeneration through pytest so Priml's deterministic math setup applies.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict, Unpack, override

import math
import sys

from configgle import Makes
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.flop_counter import FlopCounterMode

import pytest
import torch

from priml.cost import cost
from priml.math import gated_delta_rule
from priml.math.probability import weyl_randn
from priml.model.attention.gated_delta_net import GatedDeltaNet, _fla_chunk
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.testing.bfb import (
    assert_bfb_against_golden,
    bfb_devices,
    first_tensor,
    move_to_device,
)
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
else:
    from wrapt import lazy_import

    chunk_gated_delta_rule = lazy_import(
        "fla.ops.gated_delta_rule",
        "chunk_gated_delta_rule",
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

    assert model.proj_z is not None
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


def _slotted_delta() -> GatedDeltaNet.Config:
    config = GatedDeltaNet.Config()
    config.channels_in = 7
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 6
    config.channels_v_head = 5
    config.conv_kernel_size = 3
    return config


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
    assert model.proj_z is not None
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
    config = GatedDeltaNet.Config()
    config.channels_in = 7
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 6
    config.channels_v_head = 5
    config.conv_kernel_size = 3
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


class _Ungated(GatedDeltaNet):
    """The base forward under a config that declines the output gate."""

    class Config(Makes["_Ungated"], GatedDeltaNet.Config):
        @override
        def uses_output_gate(self) -> bool:
            return False


def test_gated_delta_net_forward_requires_the_output_gate() -> None:
    model = _Ungated.Config(
        channels_in=8,
        num_heads_k=1,
        num_heads_v=1,
        channels_k_head=2,
        channels_v_head=2,
    ).make()
    assert model.proj_z is None
    with pytest.raises(ValueError, match="requires an output gate projection"):
        model(torch.randn(2, 3, 8))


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


class _CudaInput(Tensor):
    """CPU storage with the CUDA flag set, to reach the fla dispatch."""

    is_cuda = True


def test_gated_delta_net_routes_cuda_input_through_the_fla_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = GatedDeltaNet.Config(
        channels_in=8,
        num_heads_k=1,
        num_heads_v=2,
        channels_k_head=2,
        channels_v_head=2,
    ).make()
    x = torch.randn(2, 3, 8)
    calls: list[dict[str, object]] = []

    def fla_kernel(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        g: Tensor,
        beta: Tensor,
        initial_state: Tensor | None,
        output_final_state: bool,
        use_qk_l2norm_in_kernel: bool,
    ) -> tuple[Tensor, Tensor | None]:
        calls.append(
            {
                "initial_state": initial_state,
                "output_final_state": output_final_state,
                "use_qk_l2norm_in_kernel": use_qk_l2norm_in_kernel,
            },
        )
        return gated_delta_rule.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )

    monkeypatch.setattr(
        sys.modules[GatedDeltaNet.__module__],
        "chunk_gated_delta_rule",
        fla_kernel,
    )

    with torch.no_grad():
        actual = model(_CudaInput(x))
        expected = model(x)

    assert calls == [
        {
            "initial_state": None,
            "output_final_state": False,
            "use_qk_l2norm_in_kernel": True,
        },
    ]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
