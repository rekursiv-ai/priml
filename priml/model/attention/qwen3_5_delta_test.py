"""Qwen3.5 delta-layer parity, cache continuation, and serialization."""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import inspect
import itertools

from torch import nn

import pytest
import torch

from priml.cost import cost
from priml.math.gated_delta_rule import chunk_gated_delta_rule
from priml.model.attention import qwen3_5_delta
from priml.model.attention.qwen3_5_delta import Qwen35GatedDeltaNet, Qwen35RMSNormGated
from priml.model.norm import CenteredRMSNorm
from priml.testing.bfb import portable_half_precision
from priml.testing.qwen3_5 import hf_tensor, torch_reference


if TYPE_CHECKING:
    from transformers.cache_utils import DynamicCache, LinearAttentionCacheLayerMixin
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
else:
    from wrapt import lazy_import

    # Avoids the measured 3.3--3.5s fresh-process Qwen reference import.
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


def _native(
    *,
    key_heads: int = 1,
    value_heads: int = 2,
    kernel: int = 4,
) -> Qwen35GatedDeltaNet:
    config = Qwen35GatedDeltaNet.Config()
    config.channels_in = 8
    config.num_heads_k = key_heads
    config.num_heads_v = value_heads
    config.channels_k_head = 4
    config.channels_v_head = 3
    config.conv_kernel_size = kernel
    return config.make()


_HF_NAMES: Final = {
    "proj_qkv.weight": "in_proj_qkv.weight",
    "proj_z.weight": "in_proj_z.weight",
    "proj_b.weight": "in_proj_b.weight",
    "proj_a.weight": "in_proj_a.weight",
    "proj_out.weight": "out_proj.weight",
}


# Packed rows of distinct lengths; the last is shorter than the convolution kernel.
PACKED_ROWS: Final = (3, 6, 2)


def test_packed_rows_equal_each_row_run_alone_bit_for_bit() -> None:
    # verl#8629: a packed call that ignores the boundaries carries each row's state
    # into the next; here each row must start from zero, conv history included.
    native = _native()
    # Batch 1: Qwen35GatedDeltaNet.forward packs rows into one batch row.
    x = torch.randn(1, sum(PACKED_ROWS), 8, requires_grad=True)
    bounds = torch.tensor([0, 3, 9, 11], dtype=torch.int32)
    packed = native(x, cu_seqlens=bounds)
    alone = torch.cat(
        [native(x[:, start:end]) for start, end in itertools.pairwise([0, 3, 9, 11])],
        dim=1,
    )
    assert torch.equal(packed, alone)
    # The boundaries matter: run as one sequence, the later rows inherit the first
    # row's state, far beyond the rounding a longer matmul alone introduces.
    whole = native(x).detach()
    assert (whole[:, :3] - packed[:, :3]).abs().max() < 1e-6
    assert (whole[:, 3:] - packed[:, 3:]).abs().max() > 1e-3
    (gradient,) = torch.autograd.grad(packed.square().sum(), x)
    (expected,) = torch.autograd.grad(alone.square().sum(), x)
    assert torch.equal(gradient, expected)


def test_packed_rows_refuse_a_cache_or_a_batch() -> None:
    native = _native()
    bounds = torch.tensor([0, 3, 5], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"cu_seqlens packs one row"):
        native(torch.randn(2, 5, 8), cu_seqlens=bounds)
    cache = {native.depth_index: native.alloc_kv_cache(batch=1, max_seq=5)}
    with pytest.raises(ValueError, match=r"cu_seqlens with a cache"):
        # Batch 1: Qwen35GatedDeltaNet.forward packs rows into one batch row and
        # refuses a larger batch before it reaches the cache.
        native(torch.randn(1, 5, 8), cu_seqlens=bounds, cache=cache)
    with pytest.raises(TypeError, match=r"cu_seqlens must be a Tensor"):
        native(torch.randn(2, 5, 8), cu_seqlens=[0, 3, 5])


class _CudaInput(torch.Tensor):
    """CPU storage with the CUDA flag set, to reach the fla dispatch."""

    is_cuda = True


def test_packed_cuda_rows_reach_fla_once_with_their_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _native()
    # Batch 1: Qwen35GatedDeltaNet.forward packs rows into one batch row.
    x = torch.randn(1, sum(PACKED_ROWS), 8)
    bounds = torch.tensor([0, 3, 9, 11], dtype=torch.int32)
    calls: list[torch.Tensor] = []

    def fla_kernel(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor,
        use_qk_l2norm_in_kernel: bool,
    ) -> tuple[torch.Tensor, None]:
        assert use_qk_l2norm_in_kernel
        calls.append(cu_seqlens)
        rows = [
            chunk_gated_delta_rule(
                query=query[:, start:end],
                key=key[:, start:end],
                value=value[:, start:end],
                g=g[:, start:end],
                beta=beta[:, start:end],
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )[0]
            for start, end in itertools.pairwise(
                cast(Sequence[int], cu_seqlens.tolist()),
            )
        ]
        return torch.cat(rows, dim=1), None

    monkeypatch.setattr(qwen3_5_delta, "fla_chunk_gated_delta_rule", fla_kernel)
    with torch.no_grad():
        actual = native(_CudaInput(x), cu_seqlens=bounds)
        expected = native(x, cu_seqlens=bounds)
    assert len(calls) == 1
    assert calls[0].dtype == torch.int64
    assert calls[0].tolist() == [0, 3, 9, 11]
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)


@pytest.mark.gpu_triton
# fla's NSA module warns and falls back to its own kernels when flash_attn is absent.
@pytest.mark.filterwarnings("ignore:Flash Attention is not installed:ImportWarning")
def test_packed_rows_on_cuda_equal_each_row_through_fla_alone() -> None:
    # The same kernel on both sides: what packing changes is the boundaries alone.
    # fla against the torch reference drifts with row length whether packed or not
    # (measured 2e-3 at 512 tokens), so that comparison would test fla, not packing.
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(0)
    native = _native().cuda()
    # Rows longer than one 64-token chunk, so fla's varlen chunking is exercised.
    lengths = (70, 130, 5)
    bounds = [0, *itertools.accumulate(lengths)]
    # Batch 1: Qwen35GatedDeltaNet.forward packs rows into one batch row.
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


def test_qwen_delta_traces() -> None:
    """Placement is not checked: the gated delta rule uses a compiled scan."""
    config = Qwen35GatedDeltaNet.Config()
    config.channels_in = 8
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 4
    config.channels_v_head = 3
    module = config.make()
    assert cost(config, torch.randn(2, 3, 8)).params == sum(
        p.numel() for p in module.parameters()
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_delta_reference_forward_and_gradients(dtype: torch.dtype) -> None:
    reference = _reference().to(dtype=dtype)
    native = _native().to(dtype=dtype)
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
    for name, parameter in native.named_parameters():
        expected_parameter = reference.get_parameter(_HF_NAMES.get(name, name))
        assert parameter.grad is not None
        assert expected_parameter.grad is not None
        assert torch.equal(parameter.grad, expected_parameter.grad), name


def test_delta_cache_continuation_and_serialization(tmp_path: Path) -> None:
    reference = _reference()
    native = _native()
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
        isinstance(name, str) and isinstance(tensor, torch.Tensor)
        for name, tensor in raw_cache.items()
    )
    tensor_cache = cast(dict[str, torch.Tensor], reloaded)
    x = torch.randn(2, 3, 8)
    expected = native(x, cache={native.depth_index: cache})
    actual = native(x, cache={native.depth_index: tensor_cache})
    assert torch.equal(actual, expected)


def test_delta_warm_chunk_matches_the_reference_rounding() -> None:
    """Warm chunks round SiLU as Hugging Face does.

    ``_convolve`` pads a warm chunk of several tokens and takes SiLU over the
    whole cached-plus-new row before keeping the chunk; a decode step takes it
    on the kept column only. CPU kernels round a row by its length and layout,
    so a 2-token and a 33-token warm chunk each pin the order the reference uses.
    """
    reference = _reference()
    native = _native()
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
    native = _native(kernel=40)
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
    native = _native(key_heads=2, value_heads=4)
    native.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(0))
    expected = hf_tensor(cast(object, reference(x)))
    assert torch.equal(native(x), expected)


def test_delta_float64_mask_keeps_the_input_dtype() -> None:
    native = _native()
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(0))
    output = native(x, attention_mask=torch.ones(2, 3, dtype=torch.float64))
    assert output.dtype == torch.float32
    assert torch.equal(output, native(x))


def test_delta_float32_convolution_in_a_bfloat16_layer_keeps_the_layer_dtype() -> None:
    """The depthwise convolution runs at its own dtype; the chunk keeps the input's."""
    native = _native().to(dtype=torch.bfloat16)
    native.conv1d.float()
    cache = native.alloc_kv_cache(batch=2, max_seq=3)
    output = native(
        torch.randn(2, 3, 8, dtype=torch.bfloat16),
        cache={native.depth_index: cache},
    )
    assert output.dtype == torch.bfloat16
    assert cache["conv_state"].dtype == torch.bfloat16


def test_delta_cache_is_keyed_by_the_configured_depth_index() -> None:
    config = Qwen35GatedDeltaNet.Config()
    config.channels_in = 8
    config.num_heads_k = 2
    config.num_heads_v = 4
    config.channels_k_head = 4
    config.channels_v_head = 3
    config.depth_index = ((1, 2),)
    native = config.make()
    cache: dict[str, torch.Tensor] = {}
    native(torch.randn(2, 3, 8), cache={((1, 2),): cache})
    assert set(cache) == {"conv_state", "recurrent_state"}


def test_delta_decay_init_draws_log_rates_from_the_qwen_range() -> None:
    """Each rate ``exp(A_log)`` lies in ``[0.01, 16]`` and the draws span it."""
    weight = torch.empty(6, 7)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        Qwen35GatedDeltaNet.Config().init_decay(weight)
    rates = weight.exp()
    assert rates.min() >= 0.01 * (1 - 1e-6)
    assert rates.max() <= 16 * (1 + 1e-6)
    assert rates.min() < 1
    assert rates.max() > 15


def test_delta_forward_forwards_additional_keyword_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native = _native()
    cache = native.alloc_kv_cache(batch=2, max_seq=3)
    calls: list[tuple[torch.Tensor, dict[str, object]]] = []

    def forward_spy(
        self: Qwen35GatedDeltaNet,
        x: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        del self
        calls.append((x, kwargs))
        return x

    monkeypatch.setattr(Qwen35GatedDeltaNet, "forward", forward_spy)
    x = torch.randn(2, 3, 8)
    attention_mask = torch.ones(2, 3)
    layer_cache = {native.depth_index: cache}
    output = native(x, cache=layer_cache, attention_mask=attention_mask)
    assert output is x
    assert len(calls) == 1
    observed_x, forwarded = calls[0]
    assert observed_x is x
    assert forwarded.keys() == {"cache", "attention_mask"}
    assert forwarded["cache"] is layer_cache
    assert forwarded["attention_mask"] is attention_mask


def test_delta_masking_and_arbitrary_batch_shape() -> None:
    reference = _reference()
    native = _native()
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
    native = _native()
    with pytest.raises(TypeError, match=r"^attention_mask must be a Tensor or None\.$"):
        native(torch.randn(2, 3, 8), attention_mask=attention_mask)


def test_delta_layer_with_no_cached_state_runs_uncached() -> None:
    native = _native()
    x = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(0))
    cache: dict[tuple[tuple[int, int], ...], object] = {native.depth_index: None}
    assert torch.equal(native(x, cache=cache), native(x))


@pytest.mark.parametrize("state_name", ["conv_state", "recurrent_state"])
def test_delta_rejects_partial_cache_without_mutation(state_name: str) -> None:
    native = _native()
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
    native = _native()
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
    native = _native()
    cache = native.alloc_kv_cache(batch=1, max_seq=2)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})
    expected_conv_dtype = torch.bfloat16 if autocast else torch.float32
    assert cache["conv_state"].dtype == expected_conv_dtype
    assert cache["recurrent_state"].dtype == torch.float32


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_delta_norm_rejects_nonpositive_or_nonfinite_eps(eps: float) -> None:
    config = Qwen35RMSNormGated.Config()
    config.channels_in = 3
    config.eps = eps
    with pytest.raises(ValueError, match=r"^eps must be finite and positive\.$"):
        config.make()


def test_delta_norm_slot_defaults_to_gated_transform_and_accepts_ordinary_norm() -> (
    None
):
    """The injected norm replaces the complete post-delta transform."""
    x = torch.ones(2, 3)
    gate = torch.ones_like(x)
    gated_config = Qwen35RMSNormGated.Config()
    gated_config.channels_in = x.shape[-1]
    gated = gated_config.make()
    with pytest.raises(TypeError, match="gate"):
        inspect.signature(gated.forward).bind(x)
    assert not torch.equal(gated(x, gate=torch.zeros_like(gate)), gated(x, gate=gate))

    ordinary_config = Qwen35GatedDeltaNet.Config()
    ordinary_config.channels_in = 8
    ordinary_config.num_heads_k = 2
    ordinary_config.num_heads_v = 4
    ordinary_config.channels_k_head = 4
    ordinary_config.channels_v_head = 3
    ordinary_config.norm = CenteredRMSNorm.Config()
    ordinary = ordinary_config.make()
    assert isinstance(ordinary.norm, CenteredRMSNorm)
    assert torch.equal(ordinary.norm(x), ordinary.norm(x, gate=gate))


def test_delta_cache_requires_the_kernel_to_return_its_final_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def stateless(**kwargs: object) -> tuple[torch.Tensor, None]:
        value = kwargs["value"]
        assert isinstance(value, torch.Tensor)
        return torch.zeros_like(value), None

    monkeypatch.setattr(qwen3_5_delta, "chunk_gated_delta_rule", stateless)
    native = _native()
    cache = native.alloc_kv_cache(batch=2, max_seq=4)
    with pytest.raises(ValueError, match=r"^Delta kernel returned no cache state\.$"):
        native(torch.randn(2, 3, 8), cache={native.depth_index: cache})


def test_delta_ordinary_norm_omits_gate_projection() -> None:
    gated_config = Qwen35GatedDeltaNet.Config()
    gated_config.channels_in = 8
    gated_config.num_heads_k = 2
    gated_config.num_heads_v = 4
    gated_config.channels_k_head = 4
    gated_config.channels_v_head = 3
    ordinary_config = gated_config.copy_tree()
    ordinary_config.norm = CenteredRMSNorm.Config()
    gated = gated_config.make()
    ordinary = ordinary_config.make()

    assert gated.proj_z is not None
    assert ordinary.proj_z is None
    assert "proj_z.weight" in gated.state_dict()
    assert "proj_z.weight" not in ordinary.state_dict()
    assert (
        sum(parameter.numel() for parameter in gated.parameters())
        - sum(parameter.numel() for parameter in ordinary.parameters())
        == 8 * 4 * 3
    )
    assert ordinary(torch.randn(3, 2, 8)).shape == (3, 2, 8)


def test_delta_norm_traces_and_places() -> None:
    config = Qwen35RMSNormGated.Config()
    config.channels_in = 8
    module = config.make()
    x, gate = torch.randn(3, 8), torch.randn(3, 8)
    assert cost(config, x, keywords={"gate": gate}).params == sum(
        p.numel() for p in module.parameters()
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
