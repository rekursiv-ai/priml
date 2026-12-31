"""Tests for attention module."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import re

from configgle import Fig, Makes, PartialConfig
from torch import Tensor, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from torch.utils._python_dispatch import TorchDispatchMode
from treekle import from_plain, to_plain

import pytest
import torch

from priml.cost import cost
from priml.math.linear import cast_parameters_to_input
from priml.math.probability import weyl_randn
from priml.model.attention.attention import Attention, AttentionProjections
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.attention.kvcache import KVCache, alloc_layer_cache
from priml.model.attention.multi_stream import MultiStreamAttention
from priml.model.attention.rope import RoPE
from priml.model.attention.window import causal_chunk_mask, window_mask
from priml.model.custom_types import MultiTensorModule, stream
from priml.model.embedding import Embedding
from priml.model.linear import EnsembleLinear, Linear
from priml.model.norm import RMSNorm
from priml.model.sequential import Sequential
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer
from priml.testing.bfb import (
    assert_bfb_against_golden,
    bfb_devices,
    host_agnostic_numerics,
)
from priml.testing.devices import assert_forward_placed
from priml.testing.fixtures import single_rank_group
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from torch._ops import OpOverload


_CWD: Final[Path] = Path(__file__).resolve().parent


class _LearnedRotary(nn.Module):
    """A custom ``RotaryFactors`` carrying a learned parameter."""

    class Config(Fig["_LearnedRotary"]):
        channels_head: int = 8

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(config.channels_head))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.scale)

    @override
    def forward(self, positions: Tensor, /) -> tuple[Tensor, Tensor]:
        factors = self.scale.expand(*positions.shape, self.scale.shape[-1])
        return factors.cos(), factors.sin()


def test_self_attention_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="self_attention",
        config=Attention.Config(channels_in=16, num_heads=2, channels_head=8),
    )


class _OwnedRotary(RoPE):
    """A factor provider with observably different rotation arithmetic."""

    class Config(Makes["_OwnedRotary"], RoPE.Config):
        """Keep the standard factor geometry."""

    @classmethod
    @override
    def _rotate(cls, x: Tensor, cos: Tensor, sin: Tensor, interleave: bool) -> Tensor:
        del cos, sin, interleave
        return x * 2


@pytest.mark.parametrize("supplied", [False, True])
def test_owned_rotary_controls_outputs_and_gradients(supplied: bool) -> None:
    config = Attention.Config(
        channels_in=7,
        num_heads=4,
        num_heads_kv=2,
        channels_head=6,
        rope=_OwnedRotary.Config(6),
        attn_kernel=SdpaNaive.Config(),
    )
    module = config.make()
    x = torch.randn(2, 3, 7, requires_grad=True)
    assert module.rope is not None
    factors = module.rope(torch.arange(3))
    actual = module(x, cos_sin=factors if supplied else None)
    q, k, v = (
        value.contiguous() for value in module.proj_qkv(x).split([4, 2, 2], dim=-2)
    )
    q, k = _OwnedRotary.rotate(q, k, *factors)
    # Repeat head-major, as ``Attention._forward`` does. Repeating the
    # sequence-major layout gives equal keys with other strides, and NVPL BLAS
    # (aarch64) rounds the score matmul differently for them: ``equal`` fails.
    k, v = (
        value.movedim(-3, -2)
        .repeat_interleave(module.kv_groups, dim=-3)
        .movedim(-3, -2)
        for value in (k, v)
    )
    assert k.shape == q.shape
    expected = module.proj_out(module.attn_kernel(q, k, v).flatten(-2))
    assert torch.equal(actual, expected)
    variables = (x, *module.parameters())
    actual_grads = torch.autograd.grad(actual.sum(), variables, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.sum(), variables)
    assert all(
        torch.equal(actual_grad, expected_grad)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True)
    )


def _fallback_rotation(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    del cos, sin
    return q * 3, k * 4


@pytest.mark.parametrize("custom", [False, True])
def test_rotation_fallback_roundtrips_as_a_visible_config_field(custom: bool) -> None:
    config = Attention.Config()
    config.channels_in = 7
    config.num_heads = 2
    config.channels_head = 6
    if custom:
        config.rotate = _fallback_rotation
    restored = from_plain(to_plain(config), Attention.Config, allow_imports=True)
    assert restored.rotate == config.rotate
    assert restored.make().rotate == (
        RoPE.rotate if config.rotate is None else config.rotate
    )
    assert "rotate=" in restored.pformat(hide_default_values=False)


def _unrotated(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor]:
    del cos, sin
    return q, k


@pytest.mark.parametrize("internal_factors", [False, True])
def test_specialized_rotation_runs_for_internal_and_external_factors(
    internal_factors: bool,
) -> None:
    config = Attention.Config()
    config.channels_in = 7
    config.num_heads = 4
    config.num_heads_kv = 2
    config.channels_head = 6
    config.attn_kernel = SdpaNaive.Config()
    ordinary = config.make().eval()
    specialized = config.copy_tree()
    specialized.rotate = _unrotated
    rope = RoPE.Config()
    rope.channels_head = 6
    if internal_factors:
        specialized.rope = rope
    model = specialized.make().eval()
    model.load_state_dict(ordinary.state_dict())
    media = torch.arange(105).reshape(3, 5, 7).float() / 11
    factors = None if internal_factors else rope.make()(torch.arange(5))
    assert torch.equal(model(media, cos_sin=factors), ordinary(media))


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_factor_only_and_external_rotaries_use_configured_fallback(
    learned: bool,
    custom: bool,
) -> None:
    def kernel(q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        del v, kwargs
        return q + k

    config = Attention.Config(
        channels_in=7,
        num_heads=2,
        channels_head=6,
        attn_kernel=PartialConfig(kernel),
    )
    if learned:
        config.rope = _LearnedRotary.Config(channels_head=3)
    if custom:
        config.rotate = _fallback_rotation
    module = config.make()
    x = torch.randn(2, 5, 7)
    positions = torch.arange(5).unsqueeze(-1)
    factors = (
        module.rope(positions)
        if module.rope is not None
        else RoPE.Config(6).make()(positions)
    )
    actual = module(x, positions=positions, cos_sin=None if learned else factors)
    q, k, _ = (
        value.contiguous() for value in module.proj_qkv(x).split([2, 2, 2], dim=-2)
    )
    rotation = RoPE.rotate if config.rotate is None else config.rotate
    q, k = rotation(q, k, *factors)
    expected = module.proj_out((q + k).flatten(-2))
    assert torch.equal(actual, expected)
    assert module.rotate == rotation


def test_self_attention_registers_a_custom_rope() -> None:
    """A rotary filled into the slot must join the module tree.

    One left off it is absent from ``state_dict`` and unmoved by
    ``.to(device)``, so a learned variant never trains.
    """
    module = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        rope=_LearnedRotary.Config(channels_head=16),
    ).make()

    assert "rope" in dict(module.named_modules())
    assert "rope.scale" in dict(module.named_parameters())


def test_attention_accepts_flat_qkv_projection() -> None:
    module = Attention.Config(
        channels_in=7,
        num_heads=2,
        num_heads_kv=1,
        channels_head=3,
        proj_qkv=Linear.Config(7, 12, bias=True, linear_fn=cast_parameters_to_input),
        proj_out=Linear.Config(6, 7, bias=True, linear_fn=cast_parameters_to_input),
        attn_kernel=SdpaNaive.Config(),
    ).make()
    assert isinstance(module.proj_qkv, Linear)
    inputs = torch.randn(2, 5, 7)

    expected = module.proj_qkv(inputs).reshape(2, 5, 4, 3).split([2, 1, 1], dim=-2)
    queries, keys, values = module.split_qkv(inputs)

    assert torch.equal(queries, expected[0])
    assert torch.equal(keys, expected[1])
    assert torch.equal(values, expected[2])
    assert torch.equal(module.project_queries(inputs), expected[0])
    memory_keys, memory_values = module.project_memory(inputs)
    assert torch.equal(memory_keys, expected[1])
    assert torch.equal(memory_values, expected[2])
    assert module(inputs).shape == inputs.shape
    assert module.proj_out.bias is not None

    unbatched = inputs[0]
    torch.testing.assert_close(module(unbatched), module(inputs)[0])
    unbatched_memory = module.project_memory(unbatched)
    assert torch.equal(unbatched_memory[0], expected[1][0])
    assert torch.equal(unbatched_memory[1], expected[2][0])
    unbatched_expected = (
        module.proj_qkv(unbatched).reshape(5, 4, 3).split([2, 1, 1], dim=-2)
    )
    unbatched_queries, unbatched_keys, unbatched_values = module.split_qkv(unbatched)
    assert torch.equal(unbatched_queries, unbatched_expected[0])
    assert torch.equal(unbatched_keys, unbatched_expected[1])
    assert torch.equal(unbatched_values, unbatched_expected[2])


def test_the_fused_projection_hands_its_heads_on_without_copying_them() -> None:
    """Queries, keys and values are views of one projection: a copy of each costs
    three eager kernels a layer (Qwen3-0.6B, 64-row decode: 135 of 2,447 us).
    """
    attention = Attention.Config(channels_in=12, num_heads=3, num_heads_kv=1).make()
    assert isinstance(attention.proj_qkv, EnsembleLinear)
    with _CountCopies() as copies:
        attention(torch.randn(2, 5, 12))
    assert copies.count == 0


@pytest.mark.parametrize("split", [False, True])
def test_the_compiled_prepare_reads_the_fused_projection_whole(split: bool) -> None:
    """Handed one projection, a compiler writes keys and values in one kernel; handed
    three views, two (Qwen3-0.6B, 8 sequences: 2% of a decode run's GPU time).
    """
    handed: list[object] = []

    def compiler[FunctionT: Callable[..., object]](function: FunctionT, /) -> FunctionT:
        def recorded(*args: object) -> object:
            handed.append(args[1])
            return function(*args)

        return cast(FunctionT, recorded)

    config = Attention.Config(channels_in=12, num_heads=3, num_heads_kv=1)
    config.split_qkv_projection = split
    plain = config.copy_tree().make()
    config.compiler = compiler
    attention = config.make()
    attention.load_state_dict(plain.state_dict())
    x = torch.randn(2, 5, 12)
    assert torch.equal(attention(x), plain(x))
    (heads,) = handed
    if split:
        assert isinstance(heads, tuple)
    else:
        assert isinstance(heads, Tensor)
        assert heads.shape[-2:] == (3 + 2 * 1, attention.channels_head)


def test_attention_infers_head_count_and_injected_projection_widths() -> None:
    config = Attention.Config(
        channels_in=12,
        num_heads=-1,
        num_heads_kv=1,
        channels_head=4,
        proj_qkv=Linear.Config(),
        proj_out=Linear.Config(),
    ).finalize()

    assert config.num_heads == 3
    assert isinstance(config.proj_qkv, Linear.Config)
    assert isinstance(config.proj_out, Linear.Config)
    assert (config.proj_qkv.channels_in, config.proj_qkv.channels_out) == (12, 20)
    assert (config.proj_out.channels_in, config.proj_out.channels_out) == (12, 12)


def test_self_attention():
    m = Attention.Config(channels_in=64, num_heads=4, channels_head=16).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_self_attention_kv_cache():
    m = Attention.Config(channels_in=64, num_heads=4, channels_head=16).make()
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=32, channels_head=16)
    x = torch.randn(2, 8, 64)
    m.forward(x, cache={m.depth_index: cache})
    assert cache.length == 8
    x2 = torch.randn(2, 3, 64)
    out2 = m.forward(x2, cache={m.depth_index: cache})
    assert out2.shape == (2, 3, 64)
    assert cache.length == 11


def test_self_attention_preallocated_cache():
    m = Attention.Config(channels_in=64, num_heads=4, channels_head=16).make()
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=32, channels_head=16)
    assert cache.length == 0
    x = torch.randn(2, 8, 64)
    out = m.forward(x, cache={m.depth_index: cache})
    assert out.shape == (2, 8, 64)
    assert cache.length == 8
    x2 = torch.randn(2, 3, 64)
    out2 = m.forward(x2, cache={m.depth_index: cache})
    assert out2.shape == (2, 3, 64)
    assert cache.length == 11


def test_self_attention_gqa():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        num_heads_kv=2,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_self_attention_causal():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_self_attention_with_rope():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        rope=RoPE.Config(channels_head=16),
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_self_attention_with_rope_and_cache():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        rope=RoPE.Config(channels_head=16),
    ).make()
    x = torch.randn(2, 8, 64)
    cache = m.alloc_kv_cache(batch=2, max_seq=9)
    m.forward(x, cache={m.depth_index: cache})
    x2 = torch.randn(2, 3, 64)
    out2 = m.forward(x2, cache={m.depth_index: cache})
    assert out2.shape == (2, 3, 64)


def test_the_compiler_runs_norms_rotation_and_cache_write_and_changes_no_bit() -> None:
    """Between the projection and the kernel one compiled function runs a forward."""
    calls: list[int] = []

    def compiler[FunctionT: Callable[..., object]](function: FunctionT, /) -> FunctionT:
        def counted(*args: object) -> object:
            calls.append(len(args))
            return function(*args)

        return cast(FunctionT, counted)

    config = Attention.Config(
        channels_in=12,
        num_heads=3,
        channels_head=4,
        causal=True,
        rope=RoPE.Config(channels_head=4),
        norm_qk=RMSNorm.Config(elementwise_affine=True),
    )
    eager = config.make()
    assert isinstance(eager.norm_q, RMSNorm)
    assert eager.norm_q.weight is not None
    nn.init.normal_(eager.norm_q.weight)
    config.compiler = compiler
    compiled = config.make()
    compiled.load_state_dict(eager.state_dict())
    caches = [m.alloc_kv_cache(batch=2, max_seq=9) for m in (eager, compiled)]
    for x in (torch.randn(2, 5, 12), torch.randn(2, 3, 12)):
        want = eager(x, cache={eager.depth_index: caches[0]})
        got = compiled(x, cache={compiled.depth_index: caches[1]})
        assert torch.equal(got, want)
    assert calls == [5, 5]


class _Store:
    """A cache that keeps nothing: it returns what it is handed, noting its shape."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def update(self, k: Tensor, v: Tensor, /) -> tuple[Tensor, Tensor]:
        self.shapes += [tuple(k.shape), tuple(v.shape)]
        return k, v


def test_unbatched_keys_reach_the_cache_head_first_and_the_kernel_head_last() -> None:
    """The cache takes ``[H, S, D]`` and returns that layout; the kernel takes
    ``[S, H, D]``.
    """
    m = Attention.Config(channels_in=12, num_heads=3, channels_head=4).make()
    store = _Store()
    out = m(torch.randn(5, 12), cache={m.depth_index: store})
    assert out.shape == (5, 12)
    assert store.shapes == [(3, 5, 4)] * 2


def test_a_rotary_cache_that_counts_no_positions_needs_them_passed() -> None:
    m = Attention.Config(
        channels_in=12,
        num_heads=3,
        channels_head=4,
        rope=RoPE.Config(channels_head=4),
    ).make()
    with pytest.raises(
        ValueError,
        match=r"^Only a dense KVCache counts positions; pass positions with any "
        r"other cache\.$",
    ):
        m(torch.randn(5, 12), cache={m.depth_index: _Store()})


def test_self_attention_with_norm_qk():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        norm_qk=RMSNorm.Config(16),
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)
    assert m.norm_q is m.norm_k


def test_self_attention_norm_qk_channels_inferred_from_channels_head():
    """An unset norm_qk width resolves to channels_head, not channels_in."""
    config = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        norm_qk=RMSNorm.Config(),
    ).finalize()

    assert isinstance(config.norm_qk, RMSNorm.Config)
    assert config.norm_qk.channels_in == 16
    out = config.make()(torch.randn(2, 8, 64))
    assert out.shape == (2, 8, 64)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("supplied", ["nothing", "positions", "factors"])
def test_a_caller_may_run_the_kernel_itself(supplied: str, *, split: bool) -> None:
    config = Attention.Config(channels_in=12, num_heads=3, num_heads_kv=1)
    config.split_qkv_projection = split
    config.norm_out = RMSNorm.Config()
    config.rope = RoPE.Config(channels_head=4)
    attention = config.make()
    assert attention.rope is not None
    x = torch.randn(2, 5, 12)
    positions = torch.arange(5) * 3 + 2 if supplied == "positions" else None
    factors = attention.rope(torch.arange(5) * 7) if supplied == "factors" else None
    heads = attention.heads(x, positions=positions, cos_sin=factors)
    out = attention.joined(attention.attn_kernel(*heads))
    assert torch.equal(out, attention(x, positions=positions, cos_sin=factors))
    assert torch.equal(out, attention(x)) == (supplied == "nothing")


def test_a_caller_that_runs_the_kernel_can_cache() -> None:
    config = Attention.Config(channels_in=12, num_heads=3)
    config.depth_index = ((1, 2),)
    config.rope = RoPE.Config(channels_head=4)
    attention = config.make()
    x = torch.randn(2, 7, 12)
    caches = [
        {attention.depth_index: attention.alloc_kv_cache(batch=2, max_seq=7)}
        for _ in range(2)
    ]
    for start, end in ((0, 5), (5, 7)):
        positions = torch.arange(start, end)
        q, k, v = attention.heads(x[:, start:end], positions=positions)
        same = attention.stored(k, v, cache=None)
        assert same[0] is k
        assert same[1] is v
        k, v = attention.stored(k, v, cache=caches[0])
        assert k.shape == v.shape == (2, end, 3, 4)
        out = attention.joined(attention.attn_kernel(q, k, v))
        expected = attention(x[:, start:end], positions=positions, cache=caches[1])
        assert torch.equal(out, expected)


def test_self_attention_norm_out_channels_inferred_from_inner_width():
    """An unset norm_out width resolves to num_heads * channels_head.

    An explicit head_dim makes that differ from channels_in (64 vs 128 here),
    so the residual width would be the wrong answer, not merely unresolved.
    """
    config = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=32,
        norm_out=RMSNorm.Config(),
    ).finalize()

    assert isinstance(config.norm_out, RMSNorm.Config)
    assert config.norm_out.channels_in == 128
    out = config.make()(torch.randn(2, 8, 64))
    assert out.shape == (2, 8, 64)


def test_self_attention_norm_qk_explicit_channels_preserved():
    """An explicit width is the caller's decision; inference must not clobber it."""
    config = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        norm_qk=RMSNorm.Config(16),
    ).finalize()

    assert isinstance(config.norm_qk, RMSNorm.Config)
    assert config.norm_qk.channels_in == 16


def test_self_attention_independent_qk_norms():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        norm_qk=RMSNorm.Config(channels_in=16, elementwise_affine=True),
        share_qk_norm=False,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)
    norm_q, norm_k = m.norm_q, m.norm_k
    assert isinstance(norm_q, RMSNorm)
    assert isinstance(norm_k, RMSNorm)
    assert norm_q is not norm_k
    assert norm_q.weight is not None
    assert norm_k.weight is not None
    with torch.no_grad():
        norm_q.weight.fill_(0.1)
        norm_k.weight.fill_(0.9)
    assert not torch.equal(norm_q.weight, norm_k.weight)
    m.reset_parameters()


def test_self_attention_reset():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        norm_out=RMSNorm.Config(),
    ).make()
    m.reset_parameters()


@pytest.mark.parametrize("fused", [True, False])
def test_tensor_parallel_refuses_only_the_fused_kernel_on_a_dtensor_weight(
    tmp_path: Path,
    *,
    fused: bool,
) -> None:
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.channels_head = 4
    config.attn_kernel = Sdpa.Config() if fused else SdpaNaive.Config()
    attention = config.make()
    projection = attention.proj_qkv
    assert isinstance(projection, EnsembleLinear)
    with single_rank_group(tmp_path):
        projection.weight = nn.Parameter(
            distribute_tensor(
                projection.weight.detach(),
                init_device_mesh("cpu", (1,)),
                [Replicate()],
            ),
        )
        assert isinstance(attention.proj_qkv.weight, DTensor)
        if not fused:
            attention.assert_tensor_parallel_compatible()
            return
        with pytest.raises(RuntimeError) as error:
            attention.assert_tensor_parallel_compatible()
    assert str(error.value) == (
        "Tensor parallelism requires a DTensor-compatible attention "
        "kernel; set attn_kernel=SdpaNaive (the fused flash kernel has "
        "no DTensor sharding strategy)."
    )


def test_self_attention_split_qkv_projection() -> None:
    m = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        bias=True,
        split_qkv_projection=True,
    ).make()

    assert m(torch.randn(2, 4, 16)).shape == (2, 4, 16)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_split_qkv_matches_exact_projection_slices(
    bias: bool,
    dtype: torch.dtype,
) -> None:
    module = Attention.Config(
        channels_in=5,
        num_heads=2,
        num_heads_kv=1,
        channels_head=3,
        bias=bias,
        split_qkv_projection=True,
    ).make()
    weight = torch.arange(60, dtype=torch.float32).reshape(4, 3, 5) / 7
    with torch.no_grad():
        module.proj_qkv.weight.copy_(weight)
        if module.proj_qkv.bias is not None:
            module.proj_qkv.bias.copy_(
                torch.arange(12, dtype=torch.float32).reshape(4, 3) / 5,
            )
    x = torch.arange(20, dtype=dtype).reshape(4, 5) / 3
    projection_weight = weight.to(dtype)

    q, k, v = module.split_qkv(x)

    projection_bias = module.proj_qkv.bias
    expected_q, expected_k, expected_v = (
        nn.functional.linear(
            x,
            projection_weight[heads].flatten(0, 1),
            None
            if projection_bias is None
            else projection_bias.to(dtype)[heads].flatten(),
        )
        for heads in (slice(2), slice(2, 3), slice(3, None))
    )
    assert q.dtype is dtype
    assert k.dtype is dtype
    assert v.dtype is dtype
    # num_heads_kv=1 is the GQA case under test.
    assert torch.equal(q, expected_q.reshape(4, 2, 3))
    assert torch.equal(k, expected_k.reshape(4, 1, 3))
    assert torch.equal(v, expected_v.reshape(4, 1, 3))


def test_split_projections_round_as_separate_biased_layers_do() -> None:
    """A second step for the bias would round twice."""
    config = Attention.Config(channels_in=12, num_heads=3, num_heads_kv=3)
    config.bias = True
    module = config.make()
    weight, bias = module.proj_qkv.weight, module.proj_qkv.bias
    assert bias is not None
    with torch.no_grad():
        weight.copy_(weyl_randn(*weight.shape))
        bias.copy_(weyl_randn(*bias.shape, salt=1))
    x = weyl_randn(5, 7, 12, salt=2)
    with host_agnostic_numerics():
        q, k, v = (
            nn.functional.linear(x, w.flatten(0, 1), b.flatten()).unflatten(-1, (3, 4))
            for w, b in zip(weight.split(3), bias.split(3), strict=True)
        )
        for actual, expected in (
            (module.split_qkv(x), (q, k, v)),
            ((module.project_queries(x),), (q,)),
            (module.project_memory(x), (k, v)),
        ):
            assert all(map(torch.equal, actual, expected))


def test_reset_parameters_resets_shared_norm_once_and_separate_norms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = Attention.Config(
        channels_in=8,
        num_heads=2,
        channels_head=4,
        norm_qk=RMSNorm.Config(elementwise_affine=True),
        norm_out=RMSNorm.Config(elementwise_affine=True),
    ).make()
    assert isinstance(shared.norm_q, RMSNorm)
    assert isinstance(shared.norm_k, RMSNorm)
    assert isinstance(shared.norm_out, RMSNorm)
    calls: list[str] = []

    def reset_qk() -> None:
        calls.append("qk")

    def reset_out() -> None:
        calls.append("out")

    monkeypatch.setattr(shared.norm_q, "reset_parameters", reset_qk)
    monkeypatch.setattr(shared.norm_out, "reset_parameters", reset_out)

    shared.reset_parameters()

    assert calls == ["qk", "out"]

    separate = Attention.Config(
        channels_in=8,
        num_heads=2,
        channels_head=4,
        norm_qk=RMSNorm.Config(elementwise_affine=True),
        share_qk_norm=False,
    ).make()
    assert isinstance(separate.norm_q, RMSNorm)
    assert isinstance(separate.norm_k, RMSNorm)
    separate_calls: list[str] = []

    def reset_q() -> None:
        separate_calls.append("q")

    def reset_k() -> None:
        separate_calls.append("k")

    monkeypatch.setattr(separate.norm_q, "reset_parameters", reset_q)
    monkeypatch.setattr(separate.norm_k, "reset_parameters", reset_k)

    separate.reset_parameters()

    assert separate_calls == ["q", "k"]


def test_alloc_kv_cache_preserves_requested_device_dtype_and_gqa_shape() -> None:
    module = Attention.Config(
        channels_in=8,
        num_heads=4,
        num_heads_kv=2,
        channels_head=3,
    ).make()

    cache = module.alloc_kv_cache(
        batch=(2, 3),
        max_seq=7,
        device="meta",
        dtype=torch.bfloat16,
    )

    assert cache.k.shape == (2, 3, 2, 7, 3)
    assert cache.v.shape == (2, 3, 2, 7, 3)
    assert cache.k.device.type == "meta"
    assert cache.v.device.type == "meta"
    assert cache.k.dtype is torch.bfloat16
    assert cache.v.dtype is torch.bfloat16
    assert cache.length == 0
    assert cache.seen == 0


def test_alloc_kv_cache_defaults_to_the_block_device_and_dtype() -> None:
    module = Attention.Config(channels_in=8, num_heads=4, channels_head=3).make()
    module.to(device="meta", dtype=torch.bfloat16)

    cache = module.alloc_kv_cache(batch=2, max_seq=7)

    for state in (cache.k, cache.v):
        assert state.device.type == "meta"
        assert state.dtype is torch.bfloat16


def test_attention_rejects_zero_kv_heads() -> None:
    config = Attention.Config(channels_in=8, num_heads=2, num_heads_kv=0)
    with pytest.raises(ValueError, match="num_heads_kv"):
        config.make()


@pytest.mark.parametrize(
    ("extents", "match"),
    [
        (
            (-1, 8, -1),
            "Need at least two of channels_in=-1, num_heads=8, channels_head=-1.",
        ),
        (
            (-1, -1, 8),
            "Need at least two of channels_in=-1, num_heads=-1, channels_head=8.",
        ),
        (
            (15, 2, -1),
            (
                "channels_in=15 not divisible by num_heads=2; set channels_head "
                "explicitly."
            ),
        ),
        (
            (15, -1, 8),
            (
                "channels_in=15 not divisible by channels_head=8; set num_heads "
                "explicitly."
            ),
        ),
        (
            (1, -1, 8),
            "channels_in=1 not divisible by channels_head=8; set num_heads explicitly.",
        ),
    ],
)
def test_self_attention_invalid_head_geometry_prints_before_make_rejects(
    extents: tuple[int, int, int],
    match: str,
) -> None:
    """``_validate_head_dims`` names what is missing, a width of one included."""
    config = Attention.Config()
    config.channels_in, config.num_heads, config.channels_head = extents
    rendered = config.pformat(hide_default_values=False)

    assert "Attention.Config" in rendered
    with pytest.raises(ValueError, match=f"^{re.escape(match)}$"):
        config.make()


@pytest.mark.parametrize(
    ("given", "inferred"),
    [
        ((-1, 0, 4), (-1, 0, 4)),
        ((-1, 1, 4), (4, 1, 4)),
        ((-1, 4, 0), (-1, 4, 0)),
        ((-1, 4, 1), (4, 4, 1)),
        ((1, 1, -1), (1, 1, 1)),
        ((8, 0, -1), (8, 0, -1)),
        ((8, 1, -1), (8, 1, 8)),
        ((1, -1, 1), (1, 1, 1)),
        ((8, -1, 0), (8, -1, 0)),
        ((8, -1, 1), (8, 8, 1)),
        ((12, -1, 4), (12, 3, 4)),
    ],
)
def test_finalize_infers_the_one_missing_head_extent_from_two_positive_ones(
    given: tuple[int, int, int],
    inferred: tuple[int, int, int],
) -> None:
    """``_infer_head_dims`` guards at zero and one; each boundary is a case."""
    config = AttentionProjections.Config()
    config.channels_in, config.num_heads, config.channels_head = given
    config = config.finalize()
    resolved = (config.channels_in, config.num_heads, config.channels_head)
    assert resolved == inferred
    assert all(type(extent) is int for extent in resolved)


def test_projection_stage_builds_its_default_projections_from_the_config() -> None:
    config = AttentionProjections.Config()
    config.channels_in = 7
    config.num_heads = 2
    config.channels_head = 3
    config.depth_index = ((1, 4),)
    config.init_weight = nn.init.ones_
    config.split_qkv_projection = True
    config.bias = True
    module = config.make()
    assert module.split_qkv_projection is True
    for projection, shard in (
        (module.proj_qkv, "colwise"),
        (module.proj_out, "rowwise"),
    ):
        assert isinstance(projection, (EnsembleLinear, Linear))
        assert projection.bias is not None
        assert projection.shard == shard
        assert projection.depth_index == ((1, 4),)
        assert torch.equal(projection.weight, torch.ones_like(projection.weight))


class _RecordingKernel:
    """A kernel that keeps what it is called with and returns the queries."""

    class Config(Fig["_RecordingKernel"]):
        """No fields: the kernel only records."""

    def __init__(self, config: Config) -> None:
        del config
        self.calls: list[dict[str, object]] = []

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        del v
        self.calls.append({"q": q, "k": k, **kwargs})
        return q


@pytest.fixture
def recorded() -> tuple[Attention, list[dict[str, object]]]:
    """Build a causal attention with dropout; return it and its kernel's calls."""
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.channels_head = 4
    config.causal = True
    config.dropout = 0.25
    config.attn_kernel = _RecordingKernel.Config()
    module = config.make()
    kernel = module.attn_kernel
    assert isinstance(kernel, _RecordingKernel)
    return module, kernel.calls


def test_the_kernel_receives_the_training_dropout_unless_the_caller_names_one(
    recorded: tuple[Attention, list[dict[str, object]]],
) -> None:
    module, calls = recorded
    x = torch.randn(2, 3, 8)
    module.train()
    module(x)
    module.eval()
    module(x)
    module(x, dropout_p=0.5)
    module.train()
    module(x, dropout_p=0.5)
    assert [call["dropout_p"] for call in calls] == [0.25, 0.0, 0.5, 0.5]


def test_cached_chunks_hand_the_kernel_the_causal_policy_and_window_unmasked(
    recorded: tuple[Attention, list[dict[str, object]]],
) -> None:
    """The kernel aligns causality to the cache's end, so Attention builds no mask."""
    module, calls = recorded
    x = torch.randn(2, 6, 8)
    cache = module.alloc_kv_cache(batch=2, max_seq=6)
    module(x[:, :2], cache={module.depth_index: cache})
    module(x[:, 2:4], cache={module.depth_index: cache}, window=1)
    module(x[:, 4:5], cache={module.depth_index: cache})
    mask = torch.zeros(2, 6)
    module(x[:, 5:], cache={module.depth_index: cache}, attn_mask=mask)
    assert [call["is_causal"] for call in calls] == [True] * 4
    assert [call["window"] for call in calls] == [-1, 1, -1, -1]
    assert [call["attn_mask"] for call in calls[:3]] == [None] * 3
    assert calls[3]["attn_mask"] is mask
    keys = [call["k"] for call in calls]
    assert all(isinstance(k, Tensor) for k in keys)
    assert [cast(Tensor, k).shape[-3] for k in keys] == [2, 4, 5, 6]


@pytest.mark.parametrize("num_heads_kv", [2, 1])
def test_the_kernel_reads_the_cached_key_heads_uncopied(num_heads_kv: int) -> None:
    """Grouped key heads reach the kernel as the cache holds them; it groups them."""
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = num_heads_kv
    config.channels_head = 4
    config.causal = True
    config.attn_kernel = _RecordingKernel.Config()
    module = config.make()
    kernel = module.attn_kernel
    assert isinstance(kernel, _RecordingKernel)
    cache = module.alloc_kv_cache(batch=2, max_seq=3)
    module(torch.randn(2, 3, 8), cache={module.depth_index: cache})
    keys = kernel.calls[0]["k"]
    assert isinstance(keys, Tensor)
    assert keys.shape[-2] == num_heads_kv
    assert keys.untyped_storage().data_ptr() == cache.k.untyped_storage().data_ptr()


def test_rotary_positions_are_required_beside_a_store_that_does_not_count_them() -> (
    None
):
    """Only a dense KVCache knows where its rows stand; a page pool holds many."""
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.channels_head = 4
    config.causal = True
    config.rope = RoPE.Config()
    config.rope.channels_head = 4
    module = config.make()
    cache = {module.depth_index: _UncountedStore()}
    x = torch.randn(2, 3, 8)
    with pytest.raises(ValueError, match="pass positions"):
        module(x, cache=cache)
    torch.testing.assert_close(
        module(x, cache=cache, positions=torch.arange(3)),
        module(x),
    )


class _UncountedStore:
    """A key-value store that keeps no count of the positions it has seen."""

    def update(self, k: Tensor, v: Tensor, /) -> tuple[Tensor, Tensor]:
        return k, v


def test_rotary_positions_count_from_the_cache_offset_on_the_inputs_device() -> None:
    class _RecordingRotary(nn.Module):
        """A rotary that keeps the positions it is asked for."""

        class Config(Fig["_RecordingRotary"]):
            channels_head: int = 4

        def __init__(self, config: Config) -> None:
            del config
            super().__init__()
            self.positions: list[Tensor] = []

        @override
        def forward(self, positions: Tensor, /) -> tuple[Tensor, Tensor]:
            self.positions.append(positions)
            return positions, positions

    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.channels_head = 4
    config.rope = _RecordingRotary.Config()
    config.rotate = _unrotated
    module = config.make()
    rotary = module.rope
    assert isinstance(rotary, _RecordingRotary)
    x = torch.randn(2, 5, 8)
    cache = module.alloc_kv_cache(batch=2, max_seq=5)
    with torch.device("meta"):
        module(x[:, :2])
        module(x[:, :2], cache={module.depth_index: cache})
        module(x[:, 2:], cache={module.depth_index: cache})
    fresh, prefill, chunk = rotary.positions
    assert fresh.device == prefill.device == chunk.device == x.device
    assert fresh.tolist() == [0, 1]
    assert prefill.tolist() == [0, 1]
    assert chunk.tolist() == [2, 3, 4]


def test_self_attention_inner_width_differs_from_residual():
    """``channels_in`` (residual) may differ from ``num_heads*channels_head``.

    Regression for MODEL-008: Qwen3 sets an explicit ``head_dim`` where
    ``channels_in != num_heads * head_dim``. Attention must keep the
    residual width (channels_in) separate from the attention inner
    width (num_heads * channels_head), with ``proj_out`` mapping inner ->
    residual.
    """
    m = Attention.Config(
        channels_in=1024,
        num_heads=16,
        channels_head=128,
        causal=True,
    ).make()
    assert m.proj_out.weight.shape == (1024, 16 * 128)
    x = torch.randn(2, 4, 1024)
    out = m(x)
    assert out.shape == (2, 4, 1024)


def test_self_attention_channels_infer():
    cfg = Attention.Config(num_heads=4, channels_head=16).finalize()
    assert cfg.channels_in == 64
    assert cfg.channels_out == 64


def test_self_attention_arbitrary_batch():
    m = Attention.Config(channels_in=64, num_heads=4, channels_head=16).make()
    x = torch.randn(3, 2, 8, 64)
    out = m(x)
    assert out.shape == (3, 2, 8, 64)


def test_self_attention_cos_sin_kwarg():
    """Supports passing pre-computed cos_sin (sic convention)."""
    rope = RoPE.Config(channels_head=16).make()
    m = Attention.Config(channels_in=64, num_heads=4, channels_head=16).make()
    x = torch.randn(2, 8, 64)
    cos, sin = rope(torch.arange(8))
    out = m(x, cos_sin=(cos, sin))
    assert out.shape == (2, 8, 64)


def test_self_attention_cached_chunk_is_causal():
    """A multi-token chunk decoded against a non-empty cache stays causal.

    Regression for MODEL-001: ``is_causal`` was gated on
    ``k.shape[-2] == S``, so a chunk of S>1 tokens decoded against a
    non-empty cache silently dropped the causal mask and let earlier
    chunk tokens attend to later ones.
    """
    torch.manual_seed(0)
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
    ).make()
    x = torch.randn(2, 4, 64)
    full = m(x)
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=8, channels_head=16)
    m.forward(x[:, :2], cache={m.depth_index: cache})
    chunk = m.forward(x[:, 2:], cache={m.depth_index: cache})
    assert torch.allclose(chunk, full[:, 2:], atol=1e-5)


def test_self_attention_cached_chunk_rope_positions():
    """Cached-chunk RoPE positions continue from the cache offset.

    Regression guard accompanying MODEL-001/007: a chunk decoded
    against a cache must use absolute positions starting at the cache
    offset so chunked and full forwards agree under RoPE.
    """
    torch.manual_seed(0)
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
        rope=RoPE.Config(channels_head=16),
    ).make()
    x = torch.randn(2, 4, 64)
    full = m(x)
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=8, channels_head=16)
    m.forward(x[:, :2], cache={m.depth_index: cache})
    chunk = m.forward(x[:, 2:], cache={m.depth_index: cache})
    assert torch.allclose(chunk, full[:, 2:], atol=1e-5)


def test_self_attention_explicit_mask_combines_with_implicit_causal():
    """A caller-supplied ``attn_mask`` must combine with ``causal``, not replace it.

    Asserts an all-zero (no-op) mask under ``causal=True`` matches plain
    ``causal=True`` and differs from ``causal=False``.
    """
    torch.manual_seed(0)
    module = Attention.Config(
        channels_in=30,
        num_heads=3,
        channels_head=10,
        causal=True,
        attn_kernel=SdpaNaive.Config(),
    ).make()
    module.eval()
    x = torch.randn(2, 5, 30)
    # Attention._forward receives one sequence, so query/key lengths are square.
    permissive_mask = torch.zeros(2, 3, 5, 5)

    with torch.inference_mode():
        out_causal_no_mask = module(x)
        out_causal_with_mask = module(x, attn_mask=permissive_mask)
        module.causal = False
        out_non_causal_with_mask = module(x, attn_mask=permissive_mask)

    assert torch.equal(out_causal_with_mask, out_causal_no_mask)
    assert not torch.equal(out_causal_with_mask, out_non_causal_with_mask)


def test_self_attention_decode_matches_explicit_mask_reference() -> None:
    """Cached decode's default masking matches an explicitly-forced mask.

    Asserts greedy-argmax token ids stay identical across several decode
    steps whether the mask is built by default or forced explicitly.
    """
    torch.manual_seed(0)
    config = Transformer.Config(
        proj_in=Embedding.Config(channels_in=32, shard="vocab"),
        channels_in=16,
        channels_out=32,
        num_layers=2,
        block=TransformerBlock.Config(
            attn=Attention.Config(
                num_heads=4,
                num_heads_kv=2,
                channels_head=4,
                causal=True,
                rope=RoPE.Config(channels_head=4),
            ),
        ),
        proj_out=Sequential.Config(
            elements=[RMSNorm.Config(), Linear.Config(shard="vocab")],
        ),
    )
    model = config.make()
    model.eval()
    prompt = torch.randint(0, 32, (2, 3))

    fixed_tokens = _greedy_decode(model, prompt=prompt, num_steps=8, reference=False)
    reference_tokens = _greedy_decode(model, prompt=prompt, num_steps=8, reference=True)

    assert fixed_tokens == reference_tokens


def test_self_attention_decode_respects_configured_window() -> None:
    """Cached single-token decode must honor a configured attention window.

    Asserts a windowed decode step's output differs from an unwindowed one
    and matches a mask built by hand from ``window_mask``.
    """
    torch.manual_seed(0)
    module = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        causal=True,
        attn_kernel=Sdpa.Config(),
    ).make()
    module.eval()
    x = torch.randn(2, 7, 16)
    window = 2

    def decode(*, window: int) -> Tensor:
        cache = KVCache.alloc(batch=2, num_heads=2, max_seq=8, channels_head=8)
        module.forward(x[:, :5], cache={module.depth_index: cache}, window=window)
        return module.forward(
            x[:, 5:],
            cache={module.depth_index: cache},
            window=window,
        )

    with torch.inference_mode():
        windowed = decode(window=window)
        unbounded = decode(window=-1)

    assert not torch.allclose(windowed, unbounded)

    with torch.inference_mode():
        cache = KVCache.alloc(batch=2, num_heads=2, max_seq=8, channels_head=8)
        module.forward(x[:, :5], cache={module.depth_index: cache}, window=window)
        forced_mask = window_mask(
            torch.empty(2, 3, 4, dtype=x.dtype),
            torch.empty(cache.seen + 2, 3, 4, dtype=x.dtype),
            window=window,
        )
        forced = module.forward(
            x[:, 5:],
            cache={module.depth_index: cache},
            is_causal=False,
            attn_mask=forced_mask,
        )

    assert torch.equal(windowed, forced)


def test_self_attention_cached_chunk_respects_configured_window() -> None:
    """A multi-token cached chunk (S > 1) must honor a configured window too.

    Asserts a windowed chunk's output differs from an unwindowed one and
    matches a mask built by hand from ``window_mask``.
    """
    torch.manual_seed(0)
    module = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        causal=True,
        attn_kernel=Sdpa.Config(),
    ).make()
    module.eval()
    x = torch.randn(2, 8, 16)
    window = 2

    def decode(*, window: int) -> Tensor:
        cache = KVCache.alloc(batch=2, num_heads=2, max_seq=8, channels_head=8)
        module.forward(x[:, :5], cache={module.depth_index: cache}, window=window)
        return module.forward(
            x[:, 5:],
            cache={module.depth_index: cache},
            window=window,
        )

    with torch.inference_mode():
        windowed = decode(window=window)
        unbounded = decode(window=-1)

    assert not torch.allclose(windowed, unbounded)

    with torch.inference_mode():
        cache = KVCache.alloc(batch=2, num_heads=2, max_seq=8, channels_head=8)
        module.forward(x[:, :5], cache={module.depth_index: cache}, window=window)
        forced_mask = window_mask(
            torch.empty(3, 2, 4, dtype=x.dtype),
            torch.empty(cache.seen + 3, 2, 4, dtype=x.dtype),
            window=window,
        )
        forced = module.forward(
            x[:, 5:],
            cache={module.depth_index: cache},
            is_causal=False,
            attn_mask=forced_mask,
        )

    assert torch.equal(windowed, forced)


def test_self_attention_kv_heads_validation():
    with pytest.raises(ValueError, match="must be divisible"):
        Attention.Config(num_heads=5, channels_head=12, num_heads_kv=3).make()


def test_self_attention_with_naive_kernel():
    m = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
        attn_kernel=SdpaNaive.Config(),
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


@pytest.mark.parametrize("configured", [False, True])
def test_causal_override_decides_both_flag_and_chunk_mask(configured: bool) -> None:
    """A cached chunk under ``is_causal`` matches a config with that causal policy."""
    config = Attention.Config(
        channels_in=8,
        num_heads=2,
        channels_head=4,
        attn_kernel=SdpaNaive.Config(),
    )
    config.causal = configured
    model = config.make()
    config.causal = not configured
    reference = config.make()
    reference.load_state_dict(model.state_dict())
    x = torch.randn(2, 5, 8)

    def decode(module: Attention, *, is_causal: bool | None = None) -> Tensor:
        cache = module.alloc_kv_cache(batch=2, max_seq=5)
        module.forward(x[:, :2], cache={module.depth_index: cache}, is_causal=is_causal)
        return module.forward(
            x[:, 2:],
            cache={module.depth_index: cache},
            is_causal=is_causal,
        )

    torch.testing.assert_close(
        decode(model, is_causal=not configured),
        decode(reference),
        rtol=0,
        atol=0,
    )


def test_self_attention_forwards_the_open_message_bus() -> None:
    messages: list[object] = []

    def kernel(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        message: object,
        **kwargs: object,
    ) -> Tensor:
        del k, v, kwargs
        messages.append(message)
        return q

    attention = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        attn_kernel=PartialConfig(kernel),
    ).make()
    message = object()

    attention(torch.randn(2, 4, 16), message=message)

    assert messages == [message]


def test_self_attention_kernel_injection():
    """SdpaNaive and Sdpa produce numerically close results."""
    torch.manual_seed(0)
    m_fused = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
    ).make()
    m_naive = Attention.Config(
        channels_in=64,
        num_heads=4,
        channels_head=16,
        causal=True,
        attn_kernel=SdpaNaive.Config(),
    ).make()
    m_naive.load_state_dict(m_fused.state_dict())
    x = torch.randn(2, 8, 64)
    out_fused = m_fused(x)
    out_naive = m_naive(x)
    assert torch.allclose(out_fused, out_naive, atol=1e-5)


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_self_attention_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="self_attention",
        build_module=lambda: (
            Attention.Config(channels_in=4, num_heads=2, channels_head=2, causal=True)
            .make()
            .to(device)
        ),
        build_input=lambda: weyl_randn(3, 2, 4),
        seed=0,
    )


@pytest.mark.parametrize("joint", [False, True])
def test_projection_stage_resets_registered_rotary_parameters(joint: bool) -> None:
    stream = AttentionProjections.Config()
    stream.channels_in = 8
    stream.num_heads = 2
    stream.rope = _LearnedRotary.Config()
    stream.rope.channels_head = 2
    if joint:
        cfg = MultiStreamAttention.Config()
        cfg.channels_in = 8
        cfg.num_heads = 2
        cfg.streams = [stream]
        model = cfg.make()
    else:
        model = stream.make()
    model.eval().double()
    rotary = next(m for m in model.modules() if isinstance(m, _LearnedRotary))
    assert not rotary.training
    assert rotary.scale.dtype == torch.float64
    with torch.no_grad():
        rotary.scale.fill_(9)
    model.reset_parameters()
    assert torch.equal(rotary.scale, torch.ones_like(rotary.scale))


def test_projection_stage_width_error_names_the_owner() -> None:
    cfg = AttentionProjections.Config()
    cfg.channels_in = 8
    cfg.channels_out = 16
    cfg.num_heads = 2
    with pytest.raises(ValueError, match="channels_in=8 must equal channels_out=16"):
        cfg.make()


def test_self_attention_traces_and_places_on_an_accelerator() -> None:
    config = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        attn_kernel=SdpaNaive.Config(),
    )
    x = torch.randn(2, 32, 16, requires_grad=True)
    module = config.make()
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())


def test_finalize_takes_the_input_width_from_the_output_width_before_the_heads() -> (
    None
):
    config = AttentionProjections.Config()
    config.channels_out = 12
    config.num_heads = 3
    config = config.finalize()
    assert (config.channels_in, config.channels_head) == (12, 4)


def test_finalize_sizes_an_unset_output_projection_and_keeps_a_set_one() -> None:
    config = AttentionProjections.Config()
    config.channels_in = 7
    config.num_heads = 3
    config.channels_head = 4
    config.proj_out = Linear.Config()
    unset = config.finalized().proj_out
    assert isinstance(unset, Linear.Config)
    assert (unset.channels_in, unset.channels_out) == (12, 7)
    config.proj_out = Linear.Config()
    config.proj_out.channels_in = 5
    config.proj_out.channels_out = 9
    explicit = config.finalized().proj_out
    assert isinstance(explicit, Linear.Config)
    assert (explicit.channels_in, explicit.channels_out) == (5, 9)


@pytest.mark.parametrize("seq_len", [1, 6])
def test_cached_step_traces_and_places_on_an_accelerator(seq_len: int) -> None:
    """Queries after a filled cache attend to every cached key and their own.

    ``seq_len=1`` is one decode step, which emits one token; 6 is a chunk.
    The heads are grouped, so the kernel reads the keys the forward repeats.
    """
    config = Attention.Config(
        channels_in=7,
        num_heads=4,
        num_heads_kv=2,
        channels_head=5,
        attn_kernel=SdpaNaive.Config(),
    )
    x = torch.randn(3, seq_len, 7, requires_grad=True)
    module = config.make()
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, x, partial(_step_after_cache, context_len=9))


def test_attention_with_norms_and_rotary_traces_and_places() -> None:
    config = Attention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        norm_qk=RMSNorm.Config(elementwise_affine=True),
        share_qk_norm=False,
        rope=RoPE.Config(channels_head=8),
        attn_kernel=SdpaNaive.Config(),
    )
    x = torch.randn(2, 8, 16, requires_grad=True)
    module = config.make()
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())


def test_attention_to_a_memory_of_x_is_self_attention() -> None:
    attention = Attention.Config(channels_in=8, num_heads=2).make()
    x = torch.randn(3, 5, 8)
    torch.testing.assert_close(attention(x, memory=x), attention(x))


def test_attention_to_a_repeated_key_ignores_how_often_it_repeats() -> None:
    attention = Attention.Config(channels_in=8, num_heads=2).make()
    x = torch.randn(3, 5, 8)
    key = torch.randn(8)
    twice = attention(x, memory=key.expand(3, 2, 8))
    seven = attention(x, memory=key.expand(3, 7, 8))
    torch.testing.assert_close(twice, seven)


def test_each_query_reads_only_its_own_rows_memory() -> None:
    attention = Attention.Config(channels_in=8, num_heads=2, num_heads_kv=1).make()
    x = torch.randn(2, 4, 8)
    memory = torch.randn(2, 6, 8)
    out = attention(x, memory=memory)
    changed = memory.clone()
    changed[1] += 1.0
    moved = attention(x, memory=changed)
    torch.testing.assert_close(moved[0], out[0])
    assert not torch.allclose(moved[1], out[1])


@pytest.mark.parametrize("kernel", [Sdpa.Config(), SdpaNaive.Config()])
def test_a_mask_leaves_out_the_memory_it_excludes(
    kernel: Sdpa.Config | SdpaNaive.Config,
) -> None:
    attention = Attention.Config(channels_in=8, num_heads=2, attn_kernel=kernel).make()
    x, memory = torch.randn(2, 4, 8), torch.randn(2, 6, 8)
    mask = torch.zeros(2, 6)
    mask[0, 4:] = float("-inf")
    masked = attention(x, memory=memory, attn_mask=mask[:, None, None, :])
    torch.testing.assert_close(masked[0], attention(x[:1], memory=memory[:1, :4])[0])
    torch.testing.assert_close(masked[1], attention(x[1:], memory=memory[1:])[0])


@pytest.mark.parametrize(
    "config",
    [
        Attention.Config(channels_in=8, num_heads=2, causal=True),
        Attention.Config(channels_in=8, num_heads=2, rope=RoPE.Config(channels_head=4)),
    ],
)
def test_attention_to_a_memory_refuses_causality_and_rotary(
    config: Attention.Config,
) -> None:
    refusal = (
        r"^Attention to a memory takes no causal mask, window, rotary embedding "
        r"or cache\.$"
    )
    with pytest.raises(ValueError, match=refusal):
        config.make()(torch.randn(2, 4, 8), memory=torch.randn(2, 6, 8))


def test_attention_to_a_memory_refuses_rotary_factors_or_a_cache_alone() -> None:
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 2
    attention = config.make()
    state = attention.alloc_kv_cache(batch=2, max_seq=4)
    x, memory = torch.randn(2, 4, 8), torch.randn(2, 6, 8)
    refusal = (
        r"^Attention to a memory takes no causal mask, window, rotary embedding "
        r"or cache\.$"
    )
    with pytest.raises(ValueError, match=refusal):
        attention(x, memory=memory, cos_sin=(torch.ones(4, 2), torch.zeros(4, 2)))
    with pytest.raises(ValueError, match=refusal):
        attention(x, memory=memory, cache={attention.depth_index: state})


# A block forwards its keyword messages to every attention, so a window or a causal
# flag meant for self-attention reaches a cross-attention too. Each would mask the
# memory silently, or crash when the queries outnumber it.
@pytest.mark.parametrize(("window", "is_causal"), [(1, False), (0, False), (-1, True)])
def test_attention_to_a_memory_refuses_a_window_or_a_causal_call(
    *,
    window: int,
    is_causal: bool,
) -> None:
    attention = Attention.Config(channels_in=8, num_heads=2).make()
    refusal = (
        r"^Attention to a memory takes no causal mask, window, rotary embedding "
        r"or cache\.$"
    )
    with pytest.raises(ValueError, match=refusal):
        attention(
            torch.randn(2, 4, 8),
            memory=torch.randn(2, 6, 8),
            window=window,
            is_causal=is_causal,
        )


def test_attention_to_a_memory_accepts_an_unbounded_window() -> None:
    attention = Attention.Config(channels_in=8, num_heads=2).make()
    x, memory = torch.randn(2, 4, 8), torch.randn(2, 6, 8)
    torch.testing.assert_close(
        attention(x, memory=memory, window=-1, is_causal=False),
        attention(x, memory=memory),
    )


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projections_read_the_query_heads_and_the_key_value_heads(
    *,
    bias: bool,
    dtype: torch.dtype,
) -> None:
    attention = Attention.Config(
        channels_in=7,
        num_heads=6,
        num_heads_kv=3,
        channels_head=8,
        bias=bias,
    ).make()
    shift = attention.proj_qkv.bias
    if shift is None:
        shift = torch.zeros(12, 8)
    else:
        nn.init.normal_(shift)
    weight, shift = attention.proj_qkv.weight.to(dtype), shift.to(dtype)
    x, memory = torch.randn(2, 4, 7, dtype=dtype), torch.randn(2, 5, 7, dtype=dtype)
    on_x = torch.einsum("...c,edc->...ed", x, weight) + shift
    on_memory = torch.einsum("...c,edc->...ed", memory, weight) + shift
    q = attention.project_queries(x)
    k, v = attention.project_memory(memory)
    assert q.dtype == k.dtype == v.dtype == dtype
    torch.testing.assert_close(q, on_x[..., :6, :])
    torch.testing.assert_close(k, on_memory[..., 6:9, :])
    torch.testing.assert_close(v, on_memory[..., 9:, :])
    lone_k, lone_v = attention.project_memory(memory[0])
    torch.testing.assert_close(lone_k, k[0])
    torch.testing.assert_close(lone_v, v[0])


def test_biased_projections_of_a_half_precision_input_stay_half_precision() -> None:
    config = Attention.Config()
    config.channels_in = 7
    config.num_heads = 6
    config.num_heads_kv = 3
    config.channels_head = 8
    config.bias = True
    attention = config.make()
    x = torch.randn(2, 4, 7, dtype=torch.float16)
    k, v = attention.project_memory(x)
    assert attention.project_queries(x).dtype == torch.float16
    assert k.dtype == v.dtype == torch.float16


def test_memory_attention_attends_projected_queries_to_projected_memory() -> None:
    config = Attention.Config(
        channels_in=7,
        num_heads=6,
        num_heads_kv=3,
        channels_head=8,
    )
    config.norm_qk = RMSNorm.Config(elementwise_affine=True)
    config.share_qk_norm = False
    attention = config.make()
    assert attention.norm_q is not None
    assert attention.norm_k is not None
    x, memory = torch.randn(2, 4, 7), torch.randn(2, 5, 7)
    k, v = attention.project_memory(memory)
    out = nn.functional.scaled_dot_product_attention(
        attention.norm_q(attention.project_queries(x)).transpose(-3, -2),
        attention.norm_k(k).transpose(-3, -2),
        v.transpose(-3, -2),
        enable_gqa=True,
    )
    torch.testing.assert_close(
        attention(x, memory=memory),
        attention.proj_out(out.transpose(-3, -2).flatten(-2)),
    )


@pytest.mark.parametrize("share_qk_norm", [False, True])
def test_cross_attention_traces_and_places_on_an_accelerator(
    *,
    share_qk_norm: bool,
) -> None:
    config = Attention.Config(channels_in=8, num_heads=2, num_heads_kv=1, bias=True)
    config.norm_qk = RMSNorm.Config(elementwise_affine=True)
    config.share_qk_norm = share_qk_norm
    config.attn_kernel = SdpaNaive.Config()
    x = torch.randn(2, 3, 8, requires_grad=True)
    memory = torch.randn(2, 5, 8, requires_grad=True)
    module = config.make()
    assert cost(config, x, keywords={"memory": memory}).params == sum(
        p.numel() for p in module.parameters()
    )


# ``reference=True`` forces the same mask the module would build on its own, by
# explicitly passing ``is_causal=False`` and a ``causal_chunk_mask`` built from each
# step's shapes on every decode call -- the mask depends only on shape/dtype/device
# (never tensor values), so a correctly-shaped dummy tensor reproduces exactly what
# ``_forward`` computes from the real q/k. The prefill step is square (S == T), where
# ``causal_chunk_mask`` returns None and raw ``is_causal`` already applies correctly,
# so both runs use the module's default (unforced) resolution there.
def _greedy_decode(
    model: Transformer,
    prompt: Tensor,
    *,
    num_steps: int,
    reference: bool,
) -> list[int]:
    """Greedy-decode ``num_steps`` tokens, optionally forcing the explicit mask."""
    blocks = tuple(cast(TransformerBlock, block) for block in model.blocks)
    cache = alloc_layer_cache(model, batch=prompt.shape[0], max_seq=64)

    proj_in = model.proj_in
    assert proj_in is not None
    x = proj_in(prompt)
    for block in blocks:
        x = stream(block.forward(x, cache=cache))
    logits = model.project_to_logits(x[:, -1:, :])

    tokens: list[int] = []
    with torch.inference_mode():
        for _ in range(num_steps):
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tokens.extend(int(token) for token in next_token.flatten())
            x = proj_in(next_token)
            for block in blocks:
                extra: dict[str, object] = {}
                if reference:
                    state = cache[block.depth_index]
                    assert isinstance(state, KVCache)
                    # Transformer.project_to_logits emits one-token decode queries.
                    mask = causal_chunk_mask(
                        torch.empty(1, 2, 3, dtype=x.dtype),
                        torch.empty(state.seen + 1, 2, 3, dtype=x.dtype),
                    )
                    extra = {"is_causal": False, "attn_mask": mask}
                x = stream(cast(MultiTensorModule, block)(x, cache=cache, **extra))
            logits = model.project_to_logits(x)
    return tokens


def _step_after_cache(module: nn.Module, x: Tensor, *, context_len: int) -> Tensor:
    """Attend ``x`` after ``context_len`` tokens of a fresh, zeroed cache."""
    assert isinstance(module, Attention)
    state = module.alloc_kv_cache(batch=x.shape[0], max_seq=context_len + x.shape[-2])
    state.length = state.seen = context_len
    return module(x, cache={module.depth_index: state})


class _CountCopies(TorchDispatchMode):
    """Counts the tensor copies an operation makes."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    @override
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        if func.overloadpacket in {torch.ops.aten.clone, torch.ops.aten.copy_}:
            self.count += 1
        return cast(object, func(*args, **(kwargs or {})))


def test_attentions_projection_carries_the_widths_of_q_k_and_v() -> None:
    config = Attention.Config(num_heads=4, num_heads_kv=2, channels_head=6)
    config.channels_in = 5
    for injected in (
        None,
        Linear.Config(),
        EnsembleLinear.Config(5, 6, num_ensemble=8),
    ):
        config.proj_qkv = injected
        projection = config.make().proj_qkv
        assert isinstance(projection, Linear | EnsembleLinear)
        assert projection.output_sizes == [24, 12, 12]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
