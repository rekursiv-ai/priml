"""Tests for NanoChat causal attention and fused QK/RoPE."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from configgle import PartialConfig
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.nanochat import attention
from priml.baselines.nanochat.attention import (
    CausalAttention,
    _qk_backward,
    _qk_backward_fake,
    _qk_backward_reference,
    _qk_fake,
    _qk_reference,
    fused_qk_norm_rope,
)
from priml.baselines.nanochat.ngram import HashedNgramTables, NgramSource
from priml.cost import cost
from priml.model.attention.kernel import SdpaNaive
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.special import Identity
from priml.testing.triton_interpreter import triton_interpreter


if TYPE_CHECKING:
    from collections.abc import Callable


def test_memory_gates_start_at_zero_without_bias() -> None:
    config = CausalAttention.Config()
    config.channels_in = 12
    config.channels_head = 4
    config.num_heads = 3
    config.gate_channels = 4
    config.bigram = True
    config.trigram = True

    attention = config.make()

    for gate in (attention.bigram_gate, attention.trigram_gate):
        assert gate is not None
        assert torch.equal(gate.weight, torch.zeros_like(gate.weight))
        assert gate.bias is None


def test_head_gate_inherits_full_input_width() -> None:
    config = CausalAttention.Config()
    config.channels_out = 18
    config.channels_head = 6
    config.gate_channels = -1
    config.max_seq_len = 4
    config.window = 4
    config.head_gate = Linear.Config()
    attention = config.make()
    assert attention.head_gate is not None
    assert attention.head_gate.weight.shape == (3, 18)
    # CausalAttention broadcasts rotary values across the head axis.
    rotation = (torch.ones(4, 1, 3), torch.zeros(4, 1, 3))
    assert attention(torch.ones(2, 4, 18), cos_sin=rotation).shape == (2, 4, 18)


def test_causal_attention_reset_initializes_affine_output_norm() -> None:
    config = CausalAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.norm_out = RMSNorm.Config(elementwise_affine=True)
    attention = config.make()
    assert isinstance(attention.norm_out, RMSNorm)
    assert attention.norm_out.weight is not None
    with torch.no_grad():
        attention.norm_out.weight.fill_(float("nan"))

    attention.reset_parameters()

    assert torch.equal(attention.norm_out.weight, torch.ones(8))


@pytest.mark.parametrize("normalization", ["affine", "epsilon", "custom", "subclass"])
def test_fused_attention_rejects_unsupported_normalization(normalization: str) -> None:
    config = CausalAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.fused_qk_rope = True
    norm = RMSNorm.Config()
    norm.eps = torch.finfo(torch.float32).eps
    if normalization == "affine":
        norm.elementwise_affine = True
    elif normalization == "epsilon":
        norm.eps = 0.01
    elif normalization == "subclass":

        class SpecializedRMSNormConfig(RMSNorm.Config):
            pass

        norm = SpecializedRMSNormConfig()
    config.norm_qk = Identity.Config() if normalization == "custom" else norm

    with pytest.raises(
        ValueError,
        match=(
            r"^fused_qk_rope requires norm_qk to be parameter-free RMSNorm "
            r"with epsilon None or float32 epsilon\.$"
        ),
    ):
        config.make()


def _message_kernel(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    window: int,
    message: object,
) -> Tensor:
    del k, v, window, message
    return q


def test_causal_attention_forwards_unconsumed_messages() -> None:
    config = CausalAttention.Config()
    config.channels_in = 18
    config.channels_head = 6
    config.gate_channels = 6
    config.kernel = PartialConfig(_message_kernel)
    attention = config.make()
    assert attention.bigram_gate is attention.trigram_gate is None
    x = torch.ones(2, 4, 18)
    output = attention(
        x,
        # CausalAttention broadcasts rotary values across the head axis.
        cos_sin=(torch.ones(4, 1, 3), torch.zeros(4, 1, 3)),
        window=2,
        message=123,
        bigram_value=None,
        trigram_value=None,
        fused_tables=None,
    )
    assert output.shape == x.shape


def test_causal_attention_keeps_the_block_cache_from_its_kernel() -> None:
    """A block hands every attention ``cache``; a bus-naming kernel never sees it."""
    config = CausalAttention.Config()
    config.channels_in = 18
    config.channels_head = 6
    config.gate_channels = 6
    config.kernel = PartialConfig(_message_kernel)
    attention = config.make()
    x = torch.ones(2, 4, 18)
    # CausalAttention broadcasts rotary values across the head axis.
    cos_sin = (torch.ones(4, 1, 3), torch.zeros(4, 1, 3))

    output = attention(x, cos_sin=cos_sin, message=123, cache=None)

    assert output.shape == x.shape
    with pytest.raises(TypeError, match="CausalAttention keeps no decode cache"):
        attention(x, cos_sin=cos_sin, message=123, cache={})


@pytest.mark.parametrize(
    ("gate_channels", "bigram", "trigram", "required_slices"),
    [
        (9, True, False, 2),
        (6, False, True, 3),
        (-1, True, False, 2),
        (-1, False, True, 3),
    ],
)
def test_memory_gate_slices_must_fit_the_residual_stream(
    gate_channels: int,
    bigram: bool,
    trigram: bool,
    required_slices: int,
) -> None:
    config = CausalAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = gate_channels
    config.bigram = bigram
    config.trigram = trigram

    with pytest.raises(ValueError, match=rf"{required_slices} gate slices.*16"):
        config.make()


def test_qk_forward_and_backward_match_fp32_math() -> None:
    torch.manual_seed(19)
    q = torch.randn(3, 4, 2, 8, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    # fused_qk_norm_rope broadcasts phase across batch and head axes.
    phase = torch.randn(1, 4, 1, 4)
    cos, sin = phase.cos(), phase.sin()
    outputs = fused_qk_norm_rope(q, k, cos, sin)
    references: list[torch.Tensor] = []
    for value in (q, k):
        normalized = value * torch.rsqrt(
            value.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps,
        )
        first, second = normalized.chunk(2, dim=-1)
        references.append(
            torch.cat((first * cos + second * sin, second * cos - first * sin), dim=-1),
        )
    gradients = [torch.randn_like(q), torch.randn_like(k)]
    for actual, expected in zip(outputs, references, strict=True):
        torch.testing.assert_close(actual, expected)
    expected_grads = torch.autograd.grad(references, (q, k), gradients)
    actual_grads = torch.autograd.grad(outputs, (q, k), gradients)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)


def test_qk_reference_uses_positive_epsilon_for_zero_inputs() -> None:
    q = torch.zeros(2, 3, 4, 8)
    cos, sin = torch.ones(3, 4), torch.zeros(3, 4)

    q_out, k_out = fused_qk_norm_rope(q, q, cos, sin)

    assert torch.equal(q_out, q)
    assert torch.equal(k_out, q)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_qk_backward_preserves_reference_bits_and_declared_layout(
    dtype: torch.dtype,
    layout: torch.memory_format,
) -> None:
    """Keep channels-last cotangents from violating the compiled stride contract."""
    q = torch.randn(2, 3, 4, 8, dtype=dtype).to(memory_format=layout)
    k = torch.randn_like(q, memory_format=torch.contiguous_format)
    # fused_qk_norm_rope broadcasts phase across the head axis.
    phase = torch.randn(3, 1, 4, dtype=dtype)
    cos, sin = phase.cos(), phase.sin()
    gradient = torch.randn_like(q, memory_format=torch.channels_last)
    actual = _qk_backward(gradient, gradient, q, k, [cos, sin])
    declared = _qk_backward_fake(gradient, gradient, q, k, [cos, sin])
    for result, fake, value in zip(actual, declared, (q, k), strict=True):
        assert torch.equal(result, _qk_backward_reference(gradient, value, cos, sin))
        assert result.dtype == value.dtype
        assert result.is_contiguous()
        assert result.stride() == fake.stride()


def test_qk_backward_reference_adds_epsilon_so_zero_inputs_stay_finite() -> None:
    x = torch.zeros(2, 3, 4, 8)
    cos, sin = torch.ones(3, 4), torch.zeros(3, 4)
    gradient = torch.ones_like(x)
    result = _qk_backward_reference(gradient, x, cos, sin)
    scale = torch.rsqrt(torch.tensor(torch.finfo(torch.float32).eps))
    torch.testing.assert_close(result, gradient * scale)


def test_registering_the_qk_autograd_returns_it_and_wires_the_backward() -> None:
    backward = attention._qk_autograd
    assert attention._register_qk_autograd(backward) is backward
    q = torch.randn(2, 3, 4, 8, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True)
    # fused_qk_norm_rope broadcasts phase across the head axis.
    phase = torch.randn(3, 1, 4)
    cos, sin = phase.cos(), phase.sin()
    upstream = torch.randn_like(q)
    outputs = fused_qk_norm_rope(q, k, cos, sin)
    gradients = torch.autograd.grad(outputs, (q, k), [upstream, upstream])
    for gradient, value in zip(gradients, (q, k), strict=True):
        torch.testing.assert_close(
            gradient,
            _qk_backward_reference(upstream, value.detach(), cos, sin),
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", [torch.contiguous_format, torch.channels_last])
def test_qk_forward_preserves_reference_bits_and_declared_layout(
    dtype: torch.dtype,
    layout: torch.memory_format,
) -> None:
    """Expose the same contiguous output contract as the CUDA kernels."""
    q = torch.randn(2, 3, 4, 8, dtype=dtype).to(memory_format=layout)
    k = torch.randn_like(q, memory_format=torch.contiguous_format)
    # fused_qk_norm_rope broadcasts phase across the head axis.
    phase = torch.randn(3, 1, 4, dtype=dtype)
    cos, sin = phase.cos(), phase.sin()
    actual = fused_qk_norm_rope(q, k, cos, sin)
    declared = _qk_fake(q, k, cos, sin)
    for result, fake, value in zip(actual, declared, (q, k), strict=True):
        assert torch.equal(result, _qk_reference(value, cos, sin))
        assert result.dtype == value.dtype
        assert result.is_contiguous()
        assert result.stride() == fake.stride()


class _CudaLooking(torch.Tensor):
    """A CPU tensor whose ``is_cuda`` is patched on, to reach the CUDA dispatch."""


def _reports_cuda(self: Tensor) -> bool:
    del self
    return True


def test_qk_ops_dispatch_cuda_tensors_to_the_cuda_launchers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = torch.full((2, 3, 4, 8), 7.0), torch.full((2, 3, 4, 8), 9.0)
    calls: list[str] = []

    def forward_cuda(
        q: Tensor,
        k: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        del k, cos, sin
        calls.append(f"forward{q.is_cuda}")
        return first, second

    def backward_cuda(
        dq: Tensor,
        dk: Tensor,
        q: Tensor,
        k: Tensor,
        *,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        del dq, dk, k, cos, sin
        calls.append(f"backward{q.is_cuda}")
        return first, second

    monkeypatch.setattr(_CudaLooking, "is_cuda", property(_reports_cuda))
    monkeypatch.setattr(attention, "_qk_forward_cuda", forward_cuda)
    monkeypatch.setattr(attention, "_qk_backward_cuda", backward_cuda)
    q = torch.randn(2, 3, 4, 8).as_subclass(_CudaLooking)
    k = torch.randn(2, 3, 4, 8)
    cos, sin = torch.ones(3, 4), torch.zeros(3, 4)

    forward = fused_qk_norm_rope(q, k, cos, sin)
    backward = _qk_backward(k, k, q, k, [cos, sin])

    assert calls == ["forwardTrue", "backwardTrue"]
    assert torch.equal(forward[0], first)
    assert torch.equal(forward[1], second)
    assert torch.equal(backward[0], first)
    assert torch.equal(backward[1], second)


@pytest.mark.gpu_torch_cuda
@pytest.mark.gpu_triton
def test_cuda_qk_forward_and_backward_match_fp32_math() -> None:
    if not torch.cuda.is_available():
        pytest.skip("Requires a CUDA device.")
    torch.manual_seed(29)
    q = torch.randn(3, 17, 2, 8, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    # fused_qk_norm_rope broadcasts phase across batch and head axes.
    phase = torch.randn(1, 17, 1, 4, device="cuda")
    cos, sin = phase.cos(), phase.sin()
    gradients = [torch.randn_like(q), torch.randn_like(k)]

    reference_inputs = [value.detach().requires_grad_() for value in (q, k)]
    references: list[torch.Tensor] = []
    for value in reference_inputs:
        fp32 = value.float()
        normalized = fp32 * torch.rsqrt(
            fp32.square().mean(-1, keepdim=True) + torch.finfo(torch.float32).eps,
        )
        first, second = normalized.chunk(2, dim=-1)
        references.append(
            torch.cat(
                (first * cos + second * sin, second * cos - first * sin),
                dim=-1,
            ).to(value.dtype),
        )
    expected_grads = torch.autograd.grad(references, reference_inputs, gradients)

    actual_inputs = [value.detach().requires_grad_() for value in (q, k)]
    outputs = fused_qk_norm_rope(actual_inputs[0], actual_inputs[1], cos, sin)
    actual_grads = torch.autograd.grad(outputs, actual_inputs, gradients)
    for actual, expected in zip(outputs, references, strict=True):
        torch.testing.assert_close(actual, expected)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("channels_in", "channels_out", "gate_channels", "num_heads", "gate_shape"),
    [
        (12, -1, -1, -1, (12, 3)),
        (1, -1, -1, 2, (1, 2)),
        (12, -1, 0, -1, (0, 3)),
        (12, -1, -1, 2, (12, 2)),
        (12, -1, -1, 1, (12, 1)),
    ],
)
def test_finalize_sizes_the_head_gate_from_the_declared_widths(
    channels_in: int,
    channels_out: int,
    gate_channels: int,
    num_heads: int,
    gate_shape: tuple[int, int],
) -> None:
    """The gate reads the whole stream and writes one logit a head, by default.

    A declared input width is the stream's, a gate width of zero is a declared
    width, and a declared head count wins over the one the widths imply.
    """
    config = CausalAttention.Config()
    config.channels_in = channels_in
    config.channels_out = channels_out
    config.channels_head = 4
    config.gate_channels = gate_channels
    config.num_heads = num_heads
    config.head_gate = Linear.Config()
    config.finalize()
    assert (config.head_gate.channels_in, config.head_gate.channels_out) == gate_shape


def test_every_attention_gate_places_its_tensors_and_traces() -> None:
    config = CausalAttention.Config()
    config.kernel = SdpaNaive.Config()
    config.channels_in = 12
    config.channels_head = 4
    config.gate_channels = 4
    config.bigram = config.trigram = True
    config.head_gate = Linear.Config()
    config.norm_out = RMSNorm.Config(elementwise_affine=True)
    config = config.finalize()
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    x = torch.randn(3, 4, 12, requires_grad=True)
    memory = torch.ones(3, 4, 12)
    traced = cost(
        config,
        x,
        keywords={
            # CausalAttention broadcasts rotary values across the head axis.
            "cos_sin": (torch.ones(4, 1, 2), torch.zeros(4, 1, 2)),
            "value_embedding": memory,
            "bigram_value": memory,
            "trigram_value": memory,
        },
    )
    assert traced.params == params


def test_causal_attention_rejects_non_tensor_memories_and_supports_fused_rope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fused = attention.fused_qk_norm_rope
    fused_calls = 0

    def track_fused(
        q: Tensor,
        k: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        nonlocal fused_calls
        fused_calls += 1
        return original_fused(q, k, cos, sin)

    monkeypatch.setattr(attention, "fused_qk_norm_rope", track_fused)
    config = CausalAttention.Config()
    config.channels_in = 8
    config.channels_head = 4
    config.num_heads = 2
    config.gate_channels = 8
    config.kernel = SdpaNaive.Config()
    config.fused_qk_rope = True
    config.norm_qk = RMSNorm.Config(elementwise_affine=False, eps=None)
    causal = config.make()
    x = torch.randn(2, 3, 8)
    # Rotary factors use a singleton head axis for production broadcasting.
    cos_sin = (torch.ones(3, 1, 2), torch.zeros(3, 1, 2))
    with pytest.raises(
        TypeError,
        match=r"^bigram_value must be Tensor or None; got int\.$",
    ):
        causal(x, cos_sin=cos_sin, bigram_value=3)
    with pytest.raises(
        TypeError,
        match=r"^trigram_value must be Tensor or None; got int\.$",
    ):
        causal(x, cos_sin=cos_sin, trigram_value=3)
    with pytest.raises(
        TypeError,
        match=r"^fused_tables must be list or None; got tuple\.$",
    ):
        causal(x, cos_sin=cos_sin, fused_tables=(1,))
    output = causal(x, cos_sin=cos_sin)
    assert output.shape == x.shape
    assert fused_calls == 1
    with pytest.raises(
        TypeError,
        match=r"^fused_tables must hold NgramSource; got int\.$",
    ):
        causal(x, cos_sin=cos_sin, fused_tables=[3])

    gated = CausalAttention.Config()
    gated.channels_in = 16
    gated.channels_head = 4
    gated.num_heads = 4
    gated.gate_channels = 8
    gated.bigram = True
    gated.kernel = SdpaNaive.Config()
    built = gated.make()
    built.bigram_gate = None
    with pytest.raises(ValueError, match=r"^Value message 1 has no gate"):
        built(
            torch.randn(2, 3, 16),
            cos_sin=cos_sin,
            bigram_value=torch.randn(2, 3, 16),
        )


def test_a_fused_source_without_its_gate_is_refused() -> None:
    config = CausalAttention.Config()
    config.channels_in = 16
    config.channels_head = 4
    config.num_heads = 4
    config.gate_channels = 8
    config.bigram = True
    config.kernel = SdpaNaive.Config()
    causal = config.make()
    assert causal.trigram_gate is None
    source = NgramSource(2, cast(HashedNgramTables, object()), [])
    # Rotary factors by position and half-channel, one row broadcast over heads.
    cos_sin = (torch.ones(3, 1, 2), torch.zeros(3, 1, 2))
    with pytest.raises(ValueError, match="fused source 2 has no gate"):
        causal(torch.randn(2, 3, 16), cos_sin=cos_sin, fused_tables=[source])


def test_fused_ngram_source_matches_the_unfused_value_memory() -> None:
    torch.manual_seed(37)
    config = CausalAttention.Config()
    config.channels_in = 16
    config.channels_head = 4
    config.num_heads = 4
    config.gate_channels = 5
    config.bigram = True
    config.kernel = SdpaNaive.Config()
    causal = config.make()
    assert causal.bigram_gate is not None
    nn.init.normal_(causal.bigram_gate.weight)
    nn.init.normal_(causal.proj_out.weight)
    tables = HashedNgramTables.Config(
        channels_out=16,
        num_embeddings=7,
        hash_multipliers=((1, 3), (5, 2)),
    ).make()
    tables.prepare_gradient_sinks()
    tokens = torch.tensor([[1, 4, 2], [6, 0, 3]])
    x = torch.randn(2, 3, 16)
    # Rotary factors by position and half-channel, one row broadcast over heads.
    cos_sin = (torch.ones(3, 1, 2), torch.zeros(3, 1, 2))
    fused = causal(
        x,
        cos_sin=cos_sin,
        fused_tables=[NgramSource(1, tables, tables.indices(tokens))],
    )
    unfused = causal(x, cos_sin=cos_sin, bigram_value=tables(tokens))
    torch.testing.assert_close(fused, unfused)
    assert not torch.allclose(fused, causal(x, cos_sin=cos_sin))


def test_reset_parameters_redraws_every_memory_gate() -> None:
    config = CausalAttention.Config()
    config.channels_in = 12
    config.channels_head = 4
    config.gate_channels = 4
    config.bigram = config.trigram = True
    config.head_gate = Linear.Config()
    causal = config.make()
    gates = (causal.bigram_gate, causal.trigram_gate, causal.head_gate)
    with torch.no_grad():
        for gate in gates:
            assert gate is not None
            gate.weight.fill_(float("nan"))
    causal.reset_parameters()
    for gate in gates:
        assert gate is not None
        assert not bool(gate.weight.isnan().any())


def _unjitted(function: Callable[..., object]) -> Callable[..., object]:
    return function


def test_the_qk_kernels_autotune_over_every_block_and_warp_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tuned: list[tuple[int, list[str]]] = []

    def autotune(
        *,
        configs: list[object],
        key: list[str],
    ) -> Callable[[object], object]:
        tuned.append((len(configs), key))
        return lambda kernel: kernel

    def config(meta: dict[str, int], **options: int) -> object:
        return (meta, options)

    triton = SimpleNamespace(autotune=autotune, Config=config)
    monkeypatch.setattr(attention, "triton", triton)
    monkeypatch.setattr(attention, "jit_kernel", _unjitted)
    attention._compiled_qk_forward.cache_clear()
    attention._compiled_qk_backward.cache_clear()
    try:
        _ = attention._compiled_qk_forward()
        _ = attention._compiled_qk_backward()
    finally:
        attention._compiled_qk_forward.cache_clear()
        attention._compiled_qk_backward.cache_clear()
    assert tuned == [(12, ["n_rows"]), (12, ["n_rows"])]


def test_qk_validation_rejects_bad_shapes_and_widths() -> None:
    with pytest.raises(ValueError, match="must share one"):
        fused_qk_norm_rope(
            torch.zeros(2, 3, 4),
            torch.zeros(2, 3, 4),
            torch.ones(3, 2),
            torch.zeros(3, 2),
        )
    q = torch.zeros(2, 3, 4, 6)
    with pytest.raises(ValueError, match="must share one"):
        fused_qk_norm_rope(q, q[..., :3], torch.ones(3, 2), torch.zeros(3, 2))
    # Zero width is the explicit degenerate input rejected by this validator.
    for width in (0, 5, 6):
        bad = torch.zeros(2, 3, 4, width)
        with pytest.raises(
            ValueError,
            match=rf"^Head width {width} must be twice a power of two\.$",
        ):
            fused_qk_norm_rope(bad, bad, torch.ones(3, 2), torch.zeros(3, 2))


@pytest.mark.parametrize(
    "shape",
    [(2, 4, 8, 16), (2, 3, 5, 4)],
    ids=["whole-blocks", "masked-rows"],
)
def test_the_qk_kernels_match_the_fp32_reference_under_the_triton_interpreter(
    shape: tuple[int, int, int, int],
) -> None:
    """Triton's CPU interpreter runs each launcher and kernel body.

    Sixty-four rows fill every block; thirty rows leave the last one masked.
    """
    batch, tokens, heads, width = shape
    # A strided query reaches the launchers' contiguous copies.
    q = torch.randn(batch, tokens, heads, 2 * width)[..., ::2]
    k = torch.randn(shape)
    dq, dk = torch.randn(shape), torch.randn(shape)
    # The launchers broadcast phase across the head axis.
    phase = torch.randn(tokens, 1, width // 2)
    cos, sin = phase.cos(), phase.sin()
    with triton_interpreter(
        attention._compiled_qk_forward,
        attention._compiled_qk_backward,
    ):
        outputs = attention._qk_forward_cuda(q, k, cos, sin)
        gradients = attention._qk_backward_cuda(dq, dk, q, k, cos=cos, sin=sin)
    for actual, value in zip(outputs, (q, k), strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, _qk_reference(value, cos, sin))
    for actual, gradient, value in zip(gradients, (dq, dk), (q, k), strict=True):
        assert actual.is_contiguous()
        torch.testing.assert_close(
            actual,
            _qk_backward_reference(gradient, value, cos, sin),
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
