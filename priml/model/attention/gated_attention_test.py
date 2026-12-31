"""Tests for native gated full attention with partial rotary embeddings."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast, override
from unittest.mock import Mock

from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.model.attention.gated_attention import (
    GatedAttention,
    _causal_bias,
    _is_text_positions,
    _validate_cache_geometry,
)
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.attention.kvcache import KVCache
from priml.model.attention.paged_kvcache import (
    PagedDeltaState,
    PagedKVCache,
    PageSlots,
    alloc_paged_layer_cache,
)
from priml.model.attention.rope import RoPE, RoPEMixed
from priml.model.custom_types import Compiler
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.model.norm import CenteredRMSNorm
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.model.custom_types import AttentionKernel, DepthIndex


def test_gated_attention_cache_continuation() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    config.rope = RoPE.Config(2)
    config.attn_kernel = SdpaNaive.Config()
    model = config.make().eval()
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        expected = model(x)
        cache = model.alloc_kv_cache(batch=2, max_seq=5)
        prefix = model.forward(x[:, :3], cache={model.depth_index: cache})
        suffix = model.forward(x[:, 3:], cache={model.depth_index: cache})
    torch.testing.assert_close(torch.cat([prefix, suffix], dim=1), expected)
    assert cache.seen == 5


@pytest.mark.parametrize("window", [-1, 2])
@pytest.mark.parametrize("rope", [False, True])
def test_gated_attention_over_pages_matches_a_dense_cache(
    *,
    rope: bool,
    window: int,
) -> None:
    """Two rows of 3 and 5 tokens prefill over scattered pages, then decode one each."""
    dense, paged = _paged_twin(rope=rope)
    lengths = (3, 5)
    prompts = [torch.randn(length + 1, 8)[None] for length in lengths]
    expected: list[Tensor] = []
    with torch.no_grad():
        for prompt in prompts:
            cache = {dense.depth_index: dense.alloc_kv_cache(batch=1, max_seq=6)}
            prefill = dense(prompt[:, :-1], cache=cache, window=window)
            last = dense(prompt[:, -1:], cache=cache, window=window)
            expected.append(torch.cat([prefill, last], 1))
    slots = PageSlots(mapping=torch.empty(0, dtype=torch.long))
    pool = alloc_paged_layer_cache(
        nn.ModuleList([paged]),
        num_pages=7,
        page_size=2,
        slots=slots,
    )
    with torch.no_grad():
        prefill = _paged_step(
            paged,
            pool=pool,
            slots=slots,
            spans=[range(length) for length in lengths],
            tokens=torch.cat([prompt[0, :-1] for prompt in prompts]),
            window=window,
        )
        decode = _paged_step(
            paged,
            pool=pool,
            slots=slots,
            spans=[range(length, length + 1) for length in lengths],
            tokens=torch.cat([prompt[0, -1:] for prompt in prompts]),
            window=window,
        )
    first, second = prefill.split(lengths)
    torch.testing.assert_close(torch.cat([first, decode[:1]]), expected[0][0])
    torch.testing.assert_close(torch.cat([second, decode[1:]]), expected[1][0])


@pytest.mark.parametrize("bias", [False, True])
def test_proj_qkv_holds_the_three_projections_in_one_and_changes_no_output(
    *,
    bias: bool,
) -> None:
    config = _slotted_attention()
    config.rope = RoPE.Config(2)
    config.bias = bias
    apart = config.make().eval()
    config.proj_qkv = Linear.Config(bias=bias)
    fused = config.make().eval()
    state = apart.state_dict()
    for leaf in ("weight", "bias") if bias else ("weight",):
        state[f"proj_qkv.{leaf}"] = torch.cat(
            [state.pop(f"proj_{name}.{leaf}") for name in ("q", "k", "v")],
        )
    fused.load_state_dict(state)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        torch.testing.assert_close(fused(x), apart(x))
    cache = fused.to(torch.float64).alloc_kv_cache(batch=2, max_seq=8)
    assert cache.k.dtype == torch.float64


def test_resetting_draws_proj_qkv_again() -> None:
    config = _slotted_attention()
    config.proj_qkv = Linear.Config(init_weight=nn.init.ones_)
    attention = config.make()
    assert attention.proj_qkv is not None
    weight = attention.proj_qkv.weight
    with torch.no_grad():
        weight.zero_()
    attention.reset_parameters()
    assert torch.equal(weight, torch.ones_like(weight))


@pytest.mark.parametrize("fused", [False, True])
def test_proj_gate_holds_the_gate_apart_and_changes_no_output(*, fused: bool) -> None:
    config = _slotted_attention()
    config.rope = RoPE.Config(2)
    whole = config.make().eval()
    config.proj_gate = Linear.Config()
    config.proj_qkv = Linear.Config() if fused else None
    apart = config.make().eval()
    state = whole.state_dict()
    # Each head's rows are its queries, then its gate.
    q, gate = state.pop("proj_q.weight").unflatten(0, (4, 2, 3)).unbind(1)
    state["proj_q.weight"] = q.flatten(0, 1)
    state["proj_gate.weight"] = gate.flatten(0, 1)
    if fused:
        state["proj_qkv.weight"] = torch.cat(
            [state.pop(f"proj_{name}.weight") for name in ("q", "k", "v")],
        )
    apart.load_state_dict(state)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        torch.testing.assert_close(apart(x), whole(x))


def test_resetting_draws_proj_gate_again() -> None:
    config = _slotted_attention()
    config.proj_gate = Linear.Config(init_weight=nn.init.ones_)
    attention = config.make()
    assert attention.proj_gate is not None
    weight = attention.proj_gate.weight
    with torch.no_grad():
        weight.zero_()
    attention.reset_parameters()
    assert torch.equal(weight, torch.ones_like(weight))


def test_scale_q_multiplies_every_attention_logit() -> None:
    config = _slotted_attention()
    config.rope = RoPE.Config(2)
    plain = config.make().eval()
    config.scale_q = 2.0
    scaled = config.make().eval()
    scaled.load_state_dict(plain.state_dict())
    plain.attn_kernel = _SpyKernel(plain.attn_kernel)
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        expected = plain(x, scale=2.0 / 3**0.5)
        torch.testing.assert_close(scaled(x), expected)


def test_the_configured_window_applies_unless_a_call_states_one() -> None:
    config = _slotted_attention()
    config.window = 1
    windowed = config.make().eval()
    config.window = -1
    unwindowed = config.make().eval()
    unwindowed.load_state_dict(windowed.state_dict())
    x = torch.randn(2, 5, 8)
    with torch.no_grad():
        assert torch.equal(windowed(x), unwindowed(x, window=1))
        assert torch.equal(windowed(x, window=-1), unwindowed(x))
        assert not torch.equal(windowed(x), unwindowed(x))


def test_a_window_holds_within_each_packed_segment() -> None:
    config = _slotted_attention()
    config.window = 1
    config.attn_kernel = Sdpa.Config()
    model = config.make().eval()
    rows = [torch.randn(2, 5, 8), torch.randn(2, 4, 8)]
    with torch.no_grad():
        packed = model(
            torch.cat(rows, dim=1),
            cu_seqlens=torch.tensor([0, 5, 9, 14, 18], dtype=torch.int32),
        )
        torch.testing.assert_close(packed, torch.cat([model(row) for row in rows], 1))


@pytest.mark.parametrize("slot", ["proj_q", "proj_k", "proj_v"])
def test_proj_qkv_refuses_a_projection_it_takes_the_place_of(slot: str) -> None:
    """Its weight would be left out of the forward."""
    config = _slotted_attention()
    config.proj_qkv = Linear.Config()
    setattr(config, slot, Linear.Config())
    with pytest.raises(
        ValueError,
        match="takes the place of proj_q, proj_k and proj_v",
    ):
        config.make()


def test_the_compiler_runs_all_around_the_kernel_and_changes_no_bit() -> None:
    """One compiled function runs before the kernel, the cache write in it, one after."""
    config = _slotted_attention()
    config.rope = RoPE.Config(2)
    eager = config.make().eval()
    compiler = Mock(side_effect=spied)
    config.compiler = cast(Compiler, compiler)
    compiled = config.make().eval()
    compiled.load_state_dict(eager.state_dict())
    caches = [m.alloc_kv_cache(batch=2, max_seq=8) for m in (eager, compiled)]
    with torch.no_grad():
        for length in (5, 3):
            x = torch.randn(2, length, eager.proj_out.weight.shape[0])
            want = eager(x, cache={eager.depth_index: caches[0]})
            got = compiled(x, cache={compiled.depth_index: caches[1]})
            assert torch.equal(got, want)
    assert compiler.call_count == 2
    for piece, arguments in ((compiled._prepare, 4), (compiled._gate, 2)):
        assert [len(call.args) for call in cast(Mock, piece).call_args_list] == [
            arguments,
        ] * 2


def test_gated_attention_over_pages_refuses_a_mask() -> None:
    """The paged kernel masks causally itself; a mask it cannot apply is refused."""
    _, paged = _paged_twin(rope=False)
    slots = PageSlots(mapping=torch.empty(0, dtype=torch.long))
    pool = alloc_paged_layer_cache(
        nn.ModuleList([paged]),
        num_pages=7,
        page_size=2,
        slots=slots,
    )
    with pytest.raises(ValueError, match="mask"):
        _paged_step(
            paged,
            pool=pool,
            slots=slots,
            spans=[range(3), range(4)],
            tokens=torch.randn(7, 8),
            attn_mask=torch.zeros(7, 6),
        )


def test_gated_attention_over_pages_needs_positions_to_rotate() -> None:
    """A page pool shared by every sequence cannot count positions."""
    _, paged = _paged_twin(rope=True)
    pool = alloc_paged_layer_cache(
        nn.ModuleList([paged]),
        num_pages=3,
        page_size=2,
        slots=PageSlots(mapping=torch.tensor([2, 3])),
    )
    with pytest.raises(ValueError, match="pass positions"):
        paged(torch.randn(2, 8), cache=pool)


def test_gated_attention_parameters_receive_gradients() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make()
    model(torch.randn(2, 3, 8)).square().sum().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("dropout", [-0.01, float("nan"), 1.01])
def test_gated_attention_rejects_invalid_dropout(dropout: float) -> None:
    config = GatedAttention.Config()
    config.channels_in = 4
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    config.dropout = dropout

    with pytest.raises(ValueError, match=r"^dropout must be finite and in \[0, 1\]\.$"):
        config.make()


@pytest.mark.parametrize(
    ("num_heads", "num_heads_kv", "channels_head", "message"),
    [
        (0, 1, 4, "Attention head counts and widths must be positive."),
        (2, 0, 4, "Attention head counts and widths must be positive."),
        (2, 1, 0, "Attention head counts and widths must be positive."),
        (3, 2, 4, "Query heads must be divisible by key/value heads."),
    ],
)
def test_gated_attention_names_the_invalid_head_geometry(
    num_heads: int,
    num_heads_kv: int,
    channels_head: int,
    message: str,
) -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = num_heads
    config.num_heads_kv = num_heads_kv
    config.channels_head = channels_head

    with pytest.raises(ValueError, match="head") as error:
        config.make()
    assert str(error.value) == message


def test_gated_attention_accepts_a_dropout_of_one() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    config.dropout = 1.0
    assert config.make().dropout == 1.0


def test_gated_attention_builds_each_projection_from_its_config() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    config.bias = True
    config.depth_index = ((1, 3),)

    model = config.make()

    assert model.depth_index == ((1, 3),)
    for projection in (model.proj_q, model.proj_k, model.proj_v, model.proj_out):
        assert projection.bias is not None


def test_gated_attention_default_slots_build_todays_projections_bit_for_bit() -> None:
    torch.manual_seed(0)
    default = _slotted_attention().make()
    config = _slotted_attention()
    config.proj_q = Linear.Config()
    config.proj_k = Linear.Config()
    config.proj_v = Linear.Config()
    config.proj_out = Linear.Config()
    torch.manual_seed(0)
    slotted = config.make()
    assert default.state_dict().keys() == slotted.state_dict().keys()
    for name, value in default.state_dict().items():
        assert torch.equal(slotted.state_dict()[name], value), name


def test_gated_attention_slots_reach_every_projection() -> None:
    config = _slotted_attention()
    config.proj_q = Linear.Config()
    config.proj_q.dtype = torch.bfloat16
    config.proj_k = Linear.Config()
    config.proj_k.dtype = torch.bfloat16
    config.proj_v = LoraLinear.Config()
    config.proj_out = LoraLinear.Config()
    model = config.make()
    assert model.proj_q.weight.dtype == model.proj_k.weight.dtype == torch.bfloat16
    assert (model.proj_q.out_features, model.proj_k.out_features) == (2 * 4 * 3, 2 * 3)
    assert isinstance(model.proj_v, LoraLinear)
    assert isinstance(model.proj_out, LoraLinear)
    assert (model.proj_v.in_features, model.proj_v.out_features) == (8, 2 * 3)
    assert (model.proj_out.in_features, model.proj_out.out_features) == (4 * 3, 8)


def test_gated_attention_loads_a_state_dict_with_the_old_projection_names() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    source = config.make()
    renames = {
        "proj_q": "q_proj",
        "proj_k": "k_proj",
        "proj_v": "v_proj",
        "proj_out": "out_proj",
    }
    legacy = {
        ".".join((renames.get(head, head), *rest)): value
        for (head, *rest), value in (
            (name.split("."), value) for name, value in source.state_dict().items()
        )
    }
    assert "q_proj.weight" in legacy

    target = config.make()
    target.load_state_dict(legacy)

    for name, value in source.state_dict().items():
        assert torch.equal(target.state_dict()[name], value), name


def test_gated_attention_rejects_cache_overflow_before_mutation() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make()
    cache = model.alloc_kv_cache(batch=2, max_seq=2)

    with pytest.raises(ValueError, match="cache capacity would be exceeded"):
        model.forward(torch.randn(2, 3, 8), cache={model.depth_index: cache})

    assert cache.seen == 0


def test_gated_attention_reset_resets_injected_rope() -> None:
    config = GatedAttention.Config()
    config.channels_in = 4
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    rope = RoPEMixed.Config([2, 2])
    rope.num_heads = 2
    rope.learnable = True
    config.rope = rope
    model = config.make()
    assert isinstance(model.rope, RoPEMixed)
    frequency = next(model.rope.parameters())
    with torch.no_grad():
        frequency.zero_()

    model.reset_parameters()

    assert torch.count_nonzero(frequency)


@pytest.mark.parametrize(
    ("batch", "num_heads", "channels_head"),
    [(2, 3, 4), (3, 2, 4), (2, 3, 5)],
)
def test_gated_attention_rejects_cache_geometry_before_mutation(
    batch: int,
    num_heads: int,
    channels_head: int,
) -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make()
    cache = KVCache.alloc(
        batch=batch,
        num_heads=num_heads,
        max_seq=2,
        channels_head=channels_head,
    )
    original_k, original_v = cache.k.clone(), cache.v.clone()

    with pytest.raises(ValueError, match="cache batch, head, and feature geometry"):
        model.forward(torch.randn(2, 3, 8), cache={model.depth_index: cache})

    assert cache.length == 0
    assert cache.seen == 0
    assert torch.equal(cache.k, original_k)
    assert torch.equal(cache.v, original_v)


def test_gated_attention_rejects_rotary_width_larger_than_head() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    rope = RoPE.Config()
    rope.channels_head = 6
    config.rope = rope
    model = config.make()

    with pytest.raises(ValueError, match="Rotary width"):
        model(torch.randn(2, 3, 8))


@pytest.mark.parametrize(
    "positions",
    [torch.arange(6).reshape(2, 3), torch.arange(24).reshape(4, 3, 2)],
)
def test_gated_attention_rejects_non_text_position_layout(
    positions: torch.Tensor,
) -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    rope = RoPE.Config()
    rope.channels_head = 2
    config.rope = rope
    model = config.make()

    with pytest.raises(ValueError, match="positions must be a text layout"):
        model(torch.randn(2, 3, 8), positions=positions)


def test_gated_attention_accepts_axis_last_text_positions() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    rope = RoPE.Config()
    rope.channels_head = 2
    config.rope = rope
    model = config.make()
    x = torch.randn(2, 3, 8)

    expected = model(x)
    actual = model(x, positions=torch.tensor([[[0], [1], [2]], [[0], [1], [2]]]))

    assert torch.equal(actual, expected)


def test_gated_attention_window_restricts_attention() -> None:
    """A caller requesting window=k must get windowed, not full, attention.

    Regression for a bug where the kernel's window argument was silently
    discarded by a hand-rolled full-causal mask.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 5, 8)

    with torch.no_grad():
        windowed = model(x, window=2)
        full = model(x)

    assert not torch.equal(windowed, full)


@pytest.mark.parametrize("kernel_config", [SdpaNaive.Config(), Sdpa.Config()])
def test_gated_attention_cached_decode_window_restricts_attention(
    kernel_config: SdpaNaive.Config | Sdpa.Config,
) -> None:
    """window= must still restrict attention once a cache makes q and k non-square.

    Regression for a third silent-drop of the same bug: the no-explicit-mask
    branch always built a rectangular ``causal_chunk_mask``, bypassing the
    kernel's own window construction.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    config.attn_kernel = kernel_config
    model = config.make().eval()
    x = torch.randn(2, 5, 8)

    with torch.no_grad():
        cache_a = model.alloc_kv_cache(batch=2, max_seq=6)
        cache_b = model.alloc_kv_cache(batch=2, max_seq=6)
        model.forward(x[:, :4], cache={model.depth_index: cache_a})
        model.forward(x[:, :4], cache={model.depth_index: cache_b})
        windowed = model.forward(x[:, 4:], cache={model.depth_index: cache_a}, window=0)
        full = model.forward(x[:, 4:], cache={model.depth_index: cache_b}, window=-1)

    assert not torch.equal(windowed, full)


def test_gated_attention_cached_decode_window_zero_pins_to_value_projection() -> None:
    """window=0 at a cached decode step admits only the new token's own key.

    Softmax over one unmasked key is always weight 1, regardless of how many
    tokens precede it in the cache -- the same closed form as the square
    window=0 case, now proven to hold across a cache boundary.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 5, 8)
    decode = x[:, 4:]

    with torch.no_grad():
        cache = model.alloc_kv_cache(batch=2, max_seq=6)
        model.forward(x[:, :4], cache={model.depth_index: cache})
        actual = model.forward(decode, cache={model.depth_index: cache}, window=0)

        shape = (*decode.shape[:-1], -1, model.channels_head)
        gate = (
            model.proj_q(decode)
            .reshape(*decode.shape[:-1], model.num_heads, 2 * model.channels_head)
            .chunk(2, dim=-1)[1]
        )
        v = model.proj_v(decode).reshape(shape)
        expected = model.proj_out((v * gate.sigmoid()).flatten(-2))

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kernel_config", [SdpaNaive.Config(), Sdpa.Config()])
@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (0, torch.tensor([[[3.0], [4.0]], [[3.0], [4.0]]])),
        (3, torch.tensor([[[2.0], [2.5]], [[2.0], [2.5]]])),
        (4, torch.tensor([[[2.0], [2.5]], [[2.0], [2.5]]])),
        (5, torch.tensor([[[2.0], [2.5]], [[2.0], [2.5]]])),
        (-1, torch.tensor([[[2.0], [2.5]], [[2.0], [2.5]]])),
    ],
)
def test_gated_attention_cached_chunk_keeps_causality_when_window_is_unmasked(
    kernel_config: SdpaNaive.Config | Sdpa.Config,
    window: int,
    expected: Tensor,
) -> None:
    """A no-op window must retain causal masking across a cached chunk."""
    config = GatedAttention.Config()
    config.channels_in = 1
    config.num_heads = config.num_heads_kv = config.channels_head = 1
    config.attn_kernel = kernel_config
    model = config.make().eval()
    with torch.no_grad():
        model.proj_q.weight.zero_()
        model.proj_k.weight.zero_()
        model.proj_v.weight.fill_(1)
        model.proj_out.weight.fill_(1)
        cache = model.alloc_kv_cache(batch=2, max_seq=4)
        model.forward(
            torch.tensor([[[2.0], [4.0]], [[2.0], [4.0]]]),
            cache={model.depth_index: cache},
        )
        actual = model.forward(
            torch.tensor([[[6.0], [8.0]], [[6.0], [8.0]]]),
            cache={model.depth_index: cache},
            window=window,
        )

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("is_causal", [False, True])
def test_gated_attention_consumes_caller_causality_message(is_causal: bool) -> None:
    """Caller causality messages cannot override this causal attention module."""
    config = GatedAttention.Config()
    config.channels_in = 4
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 3, 4)

    with torch.no_grad():
        expected = model(x)
        direct = model(x, is_causal=is_causal)
        cache = model.alloc_kv_cache(batch=2, max_seq=4)
        prefix = model.forward(
            x[:, :2],
            cache={model.depth_index: cache},
            is_causal=is_causal,
        )
        suffix = model.forward(
            x[:, 2:],
            cache={model.depth_index: cache},
            is_causal=is_causal,
        )

    torch.testing.assert_close(direct, expected)
    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), expected)


def test_gated_attention_window_applies_alongside_an_explicit_mask() -> None:
    """window= must still apply when the caller also supplies an attn_mask.

    Regression for a narrower survival of the same bug: honouring window in
    the no-mask branch left the explicit-mask branch (e.g. Qwen 3.5's
    padding path) still silently discarding it.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 5, 8)
    # GatedAttention.forward broadcasts the singleton head mask dimension.
    # Attention requires square [sequence, sequence] masks.
    attn_mask = torch.zeros(2, 1, 5, 5)

    with torch.no_grad():
        windowed = model(x, window=2, attn_mask=attn_mask)
        full = model(x, attn_mask=attn_mask)

    assert not torch.equal(windowed, full)


def test_gated_attention_window_zero_with_a_no_op_mask_pins_to_value_projection() -> (
    None
):
    """The window+mask combination is correct, not merely present.

    A no-op (all-zero) explicit mask adds nothing, so window=0 combined
    with one must still collapse to the same closed form as window=0
    alone -- an independent check that the combination is additive, not
    that a caller-supplied mask silently wins again.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 6, 8)
    # GatedAttention.forward broadcasts the singleton head mask dimension.
    # Attention requires square [sequence, sequence] masks.
    attn_mask = torch.zeros(2, 1, 6, 6)

    with torch.no_grad():
        actual = model(x, window=0, attn_mask=attn_mask)
        shape = (*x.shape[:-1], -1, model.channels_head)
        gate = (
            model.proj_q(x)
            .reshape(*x.shape[:-1], model.num_heads, 2 * model.channels_head)
            .chunk(2, dim=-1)[1]
        )
        v = model.proj_v(x).reshape(shape)
        expected = model.proj_out((v * gate.sigmoid()).flatten(-2))

    torch.testing.assert_close(actual, expected)


def test_gated_attention_window_zero_pins_to_value_projection() -> None:
    """window=0 admits only each query's own position.

    Softmax over exactly one unmasked key is always weight 1, so the
    attention output collapses to the (gated) value projection -- an
    oracle derived independently of the windowing/masking machinery under
    test.
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    x = torch.randn(2, 6, 8)

    with torch.no_grad():
        actual = model(x, window=0)
        shape = (*x.shape[:-1], -1, model.channels_head)
        gate = (
            model.proj_q(x)
            .reshape(*x.shape[:-1], model.num_heads, 2 * model.channels_head)
            .chunk(2, dim=-1)[1]
        )
        v = model.proj_v(x).reshape(shape)
        expected = model.proj_out((v * gate.sigmoid()).flatten(-2))

    torch.testing.assert_close(actual, expected)


def test_gated_attention_reaches_causal_fast_path() -> None:
    """The square, unmasked case must dispatch is_causal with no attn_mask.

    A hand-rolled additive mask permanently disables SDPA's causal fast path
    (kernel.py gates it on ``is_causal and attn_mask is None``).
    """
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().eval()
    spy = _SpyKernel(model.attn_kernel)
    model.attn_kernel = spy

    with torch.no_grad():
        model(torch.randn(2, 5, 8))

    assert spy.received["attn_mask"] is None
    assert spy.received["is_causal"] is True


@pytest.mark.parametrize("bias", [False, True])
def test_gated_attention_traces_and_places(bias: bool) -> None:
    config = GatedAttention.Config()
    config.channels_in = 16
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 8
    config.bias = bias
    config.rope = RoPE.Config(4)
    module = config.make()
    x = torch.randn(2, 8, 16)

    assert cost(config, x).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("seq_len", [1, 6])
def test_gated_attention_cached_step_is_placed(seq_len: int) -> None:
    """Queries after a filled cache attend to every cached key and their own.

    ``seq_len=1`` is one decode step, which emits one token; 6 is a chunk.
    """
    config = GatedAttention.Config()
    config.channels_in = 7
    config.num_heads = 4
    config.num_heads_kv = 2
    config.channels_head = 5
    assert_forward_placed(
        config.make(),
        torch.randn(3, seq_len, 7),
        partial(_step_after_cache, context_len=9),
    )


def test_gated_attention_fills_only_an_unset_norm_width() -> None:
    config = GatedAttention.Config()
    config.channels_in = 7
    config.channels_head = 5
    assert isinstance(config.norm_qk, CenteredRMSNorm.Config)
    filled = config.finalized().norm_qk
    assert isinstance(filled, CenteredRMSNorm.Config)
    assert filled.channels_in == 5
    config.norm_qk.channels_in = 3
    kept = config.finalized().norm_qk
    assert isinstance(kept, CenteredRMSNorm.Config)
    assert kept.channels_in == 3


def test_gated_attention_causal_bias_exact_values() -> None:
    # Attention q/k tensors use two coordinate channels for this kernel.
    q = torch.zeros(2, 3, 1, 2)
    k = torch.zeros(2, 5, 1, 2)
    actual = _causal_bias(q, k, dtype=torch.float64, window=1)
    minimum = torch.finfo(torch.float64).min
    expected = torch.tensor(
        [
            [minimum, 0, 0, minimum, minimum],
            [minimum, minimum, 0, 0, minimum],
            [minimum, minimum, minimum, 0, 0],
        ],
        dtype=torch.float64,
    )
    assert actual.shape == (3, 5)
    assert actual.dtype == torch.float64
    assert actual.device == q.device
    assert torch.equal(actual, expected)


def test_gated_attention_causal_bias_window_zero_keeps_only_matching_positions() -> (
    None
):
    # _causal_bias requires a singleton head axis for full-attention q/k.
    q = torch.zeros(2, 3, 1, 2)
    k = torch.zeros(2, 5, 1, 2)
    minimum = torch.finfo(torch.float32).min
    expected = torch.tensor(
        [
            [minimum, minimum, 0, minimum, minimum],
            [minimum, minimum, minimum, 0, minimum],
            [minimum, minimum, minimum, minimum, 0],
        ],
    )

    actual = _causal_bias(q, k, dtype=torch.float32, window=0)

    assert actual.shape == (3, 5)
    assert torch.equal(actual, expected)


def test_gated_attention_causal_bias_stays_on_query_device() -> None:
    # _causal_bias requires a singleton head axis for full-attention q/k.
    q = torch.empty(2, 3, 1, 2, device="meta")
    k = torch.empty(2, 5, 1, 2, device="meta")

    actual = _causal_bias(q, k, dtype=torch.float32, window=1)

    assert actual.shape == (3, 5)
    assert actual.device.type == "meta"


def test_gated_attention_position_layout_predicate() -> None:
    x = torch.zeros(2, 3, 4, 5)
    assert _is_text_positions(torch.arange(4), x=x)
    assert _is_text_positions(torch.arange(3), x=torch.zeros(2, 3, 5))
    # Text positions carry a singleton coordinate axis by contract.
    assert _is_text_positions(torch.zeros(2, 3, 4, 1), x=x)
    assert not _is_text_positions(torch.zeros(2, 4, 1), x=x)
    assert not _is_text_positions(torch.zeros(2, 3, 4, 2), x=x)


def test_gated_attention_cache_uses_projection_device_and_dtype() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.num_heads_kv = 1
    config.channels_head = 4
    model = config.make().to(dtype=torch.float64)

    inferred = model.alloc_kv_cache(batch=2, max_seq=3)
    meta_model = config.make().to(device="meta")
    meta_cache = meta_model.alloc_kv_cache(batch=2, max_seq=3)
    explicit = model.alloc_kv_cache(
        batch=(2, 3),
        max_seq=4,
        device="meta",
        dtype=torch.float32,
    )

    assert inferred.k.shape == (2, 1, 3, 4)
    assert inferred.v.shape == inferred.k.shape
    assert inferred.k.device == model.proj_q.weight.device
    assert inferred.k.dtype == model.proj_q.weight.dtype
    assert meta_cache.k.device.type == "meta"
    assert meta_cache.v.device.type == "meta"
    assert explicit.k.shape == (2, 3, 1, 4, 4)
    assert explicit.v.shape == explicit.k.shape
    assert explicit.k.device.type == "meta"
    assert explicit.k.dtype == torch.float32


def test_gated_attention_forward_forwards_positions_and_mask() -> None:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = config.num_heads_kv = 1
    config.channels_head = 4
    config.rope = RoPE.Config(2)
    model = config.make().eval()
    x = torch.randn(2, 3, 8)
    positions = torch.tensor([[[4], [5], [6]], [[0], [3], [7]]])
    # GatedAttention combines a singleton head axis with square masks.
    mask = torch.zeros(2, 1, 3, 3)
    mask[:, :, :, 0] = torch.finfo(mask.dtype).min
    expected = model(x, positions=positions, attn_mask=mask)
    cache = model.alloc_kv_cache(batch=2, max_seq=3)

    actual = model.forward(
        x,
        cache={model.depth_index: cache},
        positions=positions,
        attn_mask=mask,
    )

    torch.testing.assert_close(actual, expected)
    assert cache.seen == 3


def test_gated_attention_accepts_valid_cache_with_multiple_batch_axes() -> None:
    cache = KVCache(
        k=torch.zeros(3, 4, 2, 6, 5),
        v=torch.zeros(3, 4, 2, 6, 5),
        length=0,
        seen=0,
    )

    _validate_cache_geometry(
        cache,
        x=torch.zeros(3, 4, 2, 10),
        num_heads_kv=2,
        channels_head=5,
    )


def test_gated_attention_rejects_cached_sequence_length_mismatch_with_batch_axes() -> (
    None
):
    # _validate_cache_geometry intentionally rejects mismatched cache sequence lengths.
    caches = [
        KVCache(
            k=torch.zeros(3, 4, 2, 3, 5),
            v=torch.zeros(3, 4, 2, 2, 5),
            length=0,
            seen=0,
        ),
        KVCache(
            k=torch.zeros(3, 4, 2, 2, 5),
            v=torch.zeros(3, 4, 2, 3, 5),
            length=0,
            seen=0,
        ),
    ]
    for cache in caches:
        with pytest.raises(ValueError, match="cache batch, head, and feature geometry"):
            _validate_cache_geometry(
                cache,
                x=torch.zeros(3, 4, 2, 10),
                num_heads_kv=2,
                channels_head=5,
            )


@pytest.mark.parametrize(
    ("key_shape", "value_shape"),
    [
        ((2, 1, 3, 4), (3, 1, 3, 4)),
        ((2, 2, 3, 4), (2, 1, 3, 4)),
        ((2, 1, 2, 4), (2, 1, 3, 4)),
        ((2, 1, 3, 5), (2, 1, 3, 4)),
        ((2, 1, 3, 4), (2, 1, 3, 5)),
        ((2, 1, 3), (2, 1, 3, 4)),
    ],
)
def test_gated_attention_rejects_each_cache_geometry_mismatch(
    key_shape: tuple[int, ...],
    value_shape: tuple[int, ...],
) -> None:
    cache = KVCache(
        k=torch.zeros(key_shape),
        v=torch.zeros(value_shape),
        length=0,
        seen=0,
    )
    with pytest.raises(
        ValueError,
        match=(
            "Full-attention cache batch, head, and feature geometry must match "
            r"the input and attention configuration\."
        ),
    ):
        _validate_cache_geometry(
            cache,
            x=torch.zeros(2, 3, 8),
            num_heads_kv=1,
            channels_head=4,
        )


def _step_after_cache(module: nn.Module, x: Tensor, *, context_len: int) -> Tensor:
    """Attend ``x`` after ``context_len`` tokens of a fresh, zeroed cache."""
    assert isinstance(module, GatedAttention)
    state = module.alloc_kv_cache(batch=x.shape[0], max_seq=context_len + x.shape[-2])
    state.length = state.seen = context_len
    return module(x, cache={module.depth_index: state})


def _paged_twin(*, rope: bool) -> tuple[GatedAttention, GatedAttention]:
    """Return a gated attention with a dense kernel and its twin with a paged one."""
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 4
    config.num_heads_kv = 2
    config.channels_head = 6
    config.depth_index = ((0, 2),)
    if rope:
        config.rope = RoPE.Config(2)
    torch.manual_seed(0)
    dense = config.make().eval()
    config.attn_kernel = Sdpa.Config()
    paged = config.make().eval()
    paged.load_state_dict(dense.state_dict())
    return dense, paged


def _paged_step(
    paged: GatedAttention,
    *,
    pool: dict[DepthIndex, PagedKVCache | PagedDeltaState],
    slots: PageSlots,
    spans: list[range],
    tokens: Tensor,
    window: int = -1,
    attn_mask: Tensor | None = None,
) -> Tensor:
    """Run one packed step of ``spans`` over pages 5, 1, 0 and 2, 6, 4 of size 2."""
    page_table = torch.tensor([[5, 1, 0], [2, 6, 4]], dtype=torch.int32)
    slots.mapping = torch.tensor(
        [
            int(page_table[row, p // 2]) * 2 + p % 2
            for row, span in enumerate(spans)
            for p in span
        ],
    )
    lengths = torch.tensor([len(span) for span in spans])
    return paged(
        tokens,
        cache=pool,
        positions=torch.tensor([p for span in spans for p in span]),
        cu_seqlens=torch.cat([torch.zeros(1), lengths.cumsum(0)]).to(torch.int32),
        seqused_k=torch.tensor([span.stop for span in spans], dtype=torch.int32),
        page_table=page_table,
        max_seqlen_q=max(len(span) for span in spans),
        window=window,
        attn_mask=attn_mask,
    )


def spied(function: Callable[..., object]) -> Mock:
    """Stand in for a compiler: run ``function`` as it is, recording each call."""
    return Mock(side_effect=function)


def _slotted_attention() -> GatedAttention.Config:
    config = GatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 4
    config.num_heads_kv = 2
    config.channels_head = 3
    return config


class _SpyKernel(nn.Module):
    """Wrap a kernel and record the kwargs it last received."""

    def __init__(self, inner: AttentionKernel) -> None:
        super().__init__()
        self.inner = inner
        self.received: dict[str, object] = {}

    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        self.received = kwargs
        return self.inner(q, k, v, **kwargs)


@pytest.mark.parametrize(("gate", "q"), [(False, 48), (True, 24)])
def test_a_fused_gated_projection_carries_the_widths_of_q_k_and_v(
    *,
    gate: bool,
    q: int,
) -> None:
    config = GatedAttention.Config(num_heads=4, num_heads_kv=2, channels_head=6)
    config.channels_in = 5
    config.proj_gate = Linear.Config() if gate else None
    config.proj_qkv = Linear.Config()
    # The queries' rows hold the gate's too, until it has a projection of its own.
    projection = config.make().proj_qkv
    assert isinstance(projection, Linear)
    assert projection.output_sizes == [q, 12, 12]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
