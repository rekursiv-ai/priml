"""Tests for kvcache module."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, override
from unittest.mock import Mock

from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.attention.attention import Attention
from priml.model.attention.kvcache import KVCache, alloc_layer_cache
from priml.model.attention.output_gate import OutputGate
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.model.custom_types import DepthIndex, LayerCache


_CWD: Final[Path] = Path(__file__).resolve().parent


class _Cache(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return _cache_contract(x)


def _cache_contract(x: Tensor) -> Tensor:
    cache = KVCache.alloc(
        batch=x.shape[0],
        num_heads=x.shape[1],
        max_seq=3,
        channels_head=x.shape[-1],
    )
    cache.update(x[..., :2, :], -x[..., :2, :])
    k, v = cache.update(x[..., 2:, :], -x[..., 2:, :])
    frozen = cache.freeze()
    frozen_k, frozen_v = frozen.update(x[..., :1, :], x[..., :1, :])
    metadata = x.new_tensor([cache.length, cache.seen, frozen.length, frozen.seen])
    return torch.cat(
        [k.flatten(), v.flatten(), frozen_k.flatten(), frozen_v.flatten(), metadata],
    )


def test_kv_cache_allocates_requested_shapes_device_and_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zeros = Mock(wraps=torch.zeros)
    monkeypatch.setattr(torch, "zeros", zeros)
    cache = KVCache.alloc(
        batch=(2, 3),
        num_heads=4,
        max_seq=5,
        channels_head=6,
        channels_v_head=7,
        device="cpu",
        dtype=torch.float64,
    )

    assert cache.k.shape == (2, 3, 4, 5, 6)
    assert cache.v.shape == (2, 3, 4, 5, 7)
    assert cache.k.device.type == cache.v.device.type == "cpu"
    assert cache.k.dtype == cache.v.dtype == torch.float64
    assert [call.args for call in zeros.call_args_list] == [
        ((2, 3, 4, 5, 6),),
        ((2, 3, 4, 5, 7),),
    ]
    assert [call.kwargs for call in zeros.call_args_list] == [
        {"device": "cpu", "dtype": torch.float64},
        {"device": "cpu", "dtype": torch.float64},
    ]
    assert torch.count_nonzero(cache.k) == 0
    assert torch.count_nonzero(cache.v) == 0
    assert cache.length == cache.seen == 0


def test_kv_cache_fifo_overflow_by_one_preserves_exact_suffix() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    keys, values = cache.update(_ramp(range(10, 13)), -_ramp(range(10, 13)))
    assert cache.length == 3
    assert cache.seen == 3
    assert keys.shape == values.shape == (2, 4, 3, 6)
    torch.testing.assert_close(keys[0, 0, :, 0], torch.tensor([10.0, 11.0, 12.0]))
    torch.testing.assert_close(values[0, 0, :, 0], torch.tensor([-10.0, -11.0, -12.0]))

    keys, values = cache.update(_ramp(range(13, 18)), -_ramp(range(13, 18)))

    assert cache.length == 7
    assert cache.seen == 8
    assert keys.shape == values.shape == (2, 4, 7, 6)
    expected = torch.arange(11.0, 18.0)
    torch.testing.assert_close(keys[0, 0, :, 0], expected)
    torch.testing.assert_close(values[0, 0, :, 0], -expected)


def test_kv_cache_evicts_behind_a_kept_prefix() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    cache.update(_ramp(range(10, 16)), -_ramp(range(10, 16)))
    storage = cache.k.data_ptr(), cache.v.data_ptr()

    cache.evict(0, start=6)
    assert (cache.length, cache.seen) == (6, 6)
    cache.evict(3, start=2)

    # Positions count on: what stays was written where it was written.
    assert (cache.length, cache.seen) == (3, 6)
    keys, values = cache.update(_ramp(range(16, 19)), -_ramp(range(16, 19)))
    expected = torch.tensor([10.0, 11.0, 15.0, 16.0, 17.0, 18.0])
    torch.testing.assert_close(keys[0, 0, :, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(values[1, 3, :, 5], -expected, rtol=0, atol=0)
    assert (cache.k.data_ptr(), cache.v.data_ptr()) == storage
    assert (cache.length, cache.seen) == (6, 9)


@pytest.mark.parametrize(("count", "start"), [(4, 0), (2, 2), (-1, 2), (1, -1)])
def test_kv_cache_evicts_only_positions_it_holds(count: int, start: int) -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    cache.update(_ramp(range(3)), _ramp(range(3)))
    with pytest.raises(ValueError, match="holds 3"):
        cache.evict(count, start=start)
    assert cache.length == 3


def test_kv_cache_gives_the_rows_it_holds() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    given = _ramp(range(3)), -_ramp(range(3))
    cache.update(*given)
    for rows, expected in zip(cache.rows(), given, strict=True):
        assert torch.equal(rows, expected)


def test_kv_cache_keeps_spans_and_moves_each_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=12, channels_head=6)
    cache.update(_ramp(range(12)), -_ramp(range(12)))
    original_clone = Tensor.clone
    clones: list[int] = []

    def clone(
        tensor: Tensor,
        memory_format: torch.memory_format = torch.preserve_format,
    ) -> Tensor:
        clones.append(tensor.shape[-2])
        return original_clone(tensor, memory_format=memory_format)

    monkeypatch.setattr(Tensor, "clone", clone)
    # The first stays; the second lands on itself, one step down; the last just clear of it.
    cache.keep([(0, 2), (3, 6), (6, 6), (7, 9)])

    # Only what a copy would overwrite before it is read goes by way of another.
    assert clones == [3, 3]
    assert (cache.length, cache.seen) == (7, 12)
    expected = torch.tensor([0.0, 1.0, 3.0, 4.0, 5.0, 7.0, 8.0])
    torch.testing.assert_close(cache.k[0, 0, :7, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(cache.v[1, 3, :7, 5], -expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "spans",
    [[(-1, 2)], [(0, 4)], [(2, 1)], [(0, 2), (1, 3)], [(2, 3), (0, 1)]],
)
def test_kv_cache_keeps_only_spans_it_holds_in_order(
    spans: list[tuple[int, int]],
) -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    cache.update(_ramp(range(3)), _ramp(range(3)))
    refusal = r"^Cannot keep .*; the cache holds 3 positions, and spans go in order\.$"
    with pytest.raises(ValueError, match=refusal):
        cache.keep(spans)
    assert cache.length == 3
    torch.testing.assert_close(cache.k[0, 0, :3, 0], torch.arange(3.0))


def test_a_frozen_kv_cache_does_not_evict_from_the_storage_it_shares() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=7, channels_head=6)
    cache.update(_ramp(range(3)), _ramp(range(3)))
    with pytest.raises(NotImplementedError, match="shares"):
        cache.freeze().evict(1)
    torch.testing.assert_close(cache.k[0, 0, :3, 0], torch.arange(3.0))


def test_kv_cache_exact_fill_does_not_clone_retained_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=8, channels_head=6)
    cache.update(torch.ones(2, 4, 3, 6), torch.ones(2, 4, 3, 6))
    original_clone = Tensor.clone
    clones: list[Tensor] = []

    def clone(
        tensor: Tensor,
        memory_format: torch.memory_format = torch.preserve_format,
    ) -> Tensor:
        clones.append(tensor)
        return original_clone(tensor, memory_format=memory_format)

    monkeypatch.setattr(Tensor, "clone", clone)
    keys = torch.full((2, 4, 5, 6), 2.0)
    values = torch.full((2, 4, 5, 6), -2.0)

    cache.update(keys, values)

    assert clones == []
    assert cache.length == cache.seen == 8
    torch.testing.assert_close(
        cache.k[0, 0, :, 0],
        torch.tensor([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
    )
    torch.testing.assert_close(
        cache.v[0, 0, :, 0],
        torch.tensor([1.0, 1.0, 1.0, -2.0, -2.0, -2.0, -2.0, -2.0]),
    )


@pytest.mark.parametrize("spare", [0, 1])
def test_kv_cache_update_that_evicts_nothing_copies_its_input_once(spare: int) -> None:
    made: list[int] = []

    class Record(TorchDispatchMode):
        """Keep the bytes of every tensor with storage of its own."""

        @override
        def __torch_dispatch__(
            self,
            func: Callable[..., object],
            types: object,
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            del types
            result = func(*args, **(kwargs or {}))
            if (
                isinstance(result, Tensor)
                and result.untyped_storage().data_ptr() not in known
            ):
                made.append(result.nbytes)
            return result

    cache = KVCache.alloc(batch=2, num_heads=3, max_seq=6 + spare, channels_head=5)
    k, v = (weyl_randn(2, 3, 4, 5, salt=salt) for salt in range(2))
    cache.update(k[..., :2, :], v[..., :2, :])
    known = {t.untyped_storage().data_ptr() for t in (cache.k, cache.v, k, v)}
    with Record():
        got = cache.update(k, v)
    assert not made
    for kept, new in zip(got, (k, v), strict=True):
        assert torch.equal(kept, torch.cat([new[..., :2, :], new], dim=-2))


def test_kv_cache_update_that_evicts_one_position_may_read_the_cache() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    cache.update(_ramp(range(4)), -_ramp(range(4)))
    k, v = cache.update(cache.k[..., :2, :], cache.v[..., :2, :])
    expected = torch.tensor([1.0, 2.0, 3.0, 0.0, 1.0])
    assert torch.equal(k[0, 0, :, 0], expected)
    assert torch.equal(v[0, 0, :, 0], -expected)


def test_kv_cache_update_broadcasts_one_batch_to_all() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    one = _ramp(range(3))
    k, v = cache.update(one[:1], -one[:1])
    assert torch.equal(k, one)
    assert torch.equal(v, -one)


def test_kv_cache_update_of_a_view_of_the_cache_matches_an_independent_copy() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    control = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    for each in (cache, control):
        each.update(_ramp(range(5)), -_ramp(range(5)))

    actual = cache.update(cache.k[..., :2, :], cache.v[..., :2, :])
    expected = control.update(
        control.k[..., :2, :].clone(),
        control.v[..., :2, :].clone(),
    )

    for actual_half, expected_half in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_half, expected_half, rtol=0, atol=0)
    torch.testing.assert_close(
        cache.k[0, 0, :, 0],
        torch.tensor([2.0, 3.0, 4.0, 0.0, 1.0]),
    )
    assert (cache.length, cache.seen) == (control.length, control.seen) == (5, 7)


def test_kv_cache_update_that_fails_while_copying_leaves_the_cache_unchanged() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    full = _ramp(range(5))
    cache.update(full, full)
    keys_before = cache.k.clone()
    values_before = cache.v.clone()
    # The shapes fit, so only the copy itself fails; the keys would write first.
    unreadable = torch.empty(2, 4, 3, 6, device="meta")

    with pytest.raises(NotImplementedError, match="meta"):
        cache.update(torch.ones(2, 4, 3, 6), unreadable)

    torch.testing.assert_close(cache.k, keys_before, rtol=0, atol=0)
    torch.testing.assert_close(cache.v, values_before, rtol=0, atol=0)
    assert cache.length == cache.seen == 5


def test_kv_cache_basic():
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=16, channels_head=8)
    assert cache.length == 0
    k = torch.randn(2, 4, 3, 8)
    v = torch.randn(2, 4, 3, 8)
    k_out, _v_out = cache.update(k, v)
    assert k_out.shape == (2, 4, 3, 8)
    assert cache.length == 3


def test_kv_cache_fifo_rolling():
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=4, channels_head=5)
    for i in range(4):
        k = torch.full((2, 4, 3, 5), float(i))
        v = torch.full((2, 4, 3, 5), float(i))
        cache.update(k, v)
    assert cache.length == 4
    k = torch.full((2, 4, 3, 5), 99.0)
    v = torch.full((2, 4, 3, 5), 99.0)
    k_out, _v_out = cache.update(k, v)
    assert cache.length == 4
    assert k_out[0, 0, -1, 0].item() == 99.0
    assert k_out[0, 0, 0, 0].item() == 3.0


def test_kv_cache_update_rejects_values_of_another_length() -> None:
    cache = KVCache.alloc(batch=(2, 7), num_heads=3, max_seq=9, channels_head=4)
    message = "Got 5 keys and 6 values; keys and values pair up one per token."
    with pytest.raises(ValueError, match=f"^{message}$"):
        cache.update(torch.ones(2, 7, 3, 5, 4), torch.ones(2, 7, 3, 6, 4))
    assert cache.length == cache.seen == 0


def test_kv_cache_update_writes_one_row_to_every_row_of_the_batch() -> None:
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=5, channels_head=6)
    shared = _ramp(range(3))[:1]
    keys, values = cache.update(shared, -shared)
    assert torch.equal(keys, shared.expand(2, -1, -1, -1))
    assert torch.equal(values, -shared.expand(2, -1, -1, -1))


def test_kv_cache_failed_update_leaves_the_cache_unchanged() -> None:
    cache = KVCache.alloc(batch=2, num_heads=3, max_seq=7, channels_head=4)
    keys = torch.arange(2 * 3 * 6 * 4, dtype=torch.float32).reshape(2, 3, 6, 4)
    cache.update(keys, keys)
    # Five more tokens overflow, so eviction would shift the cache before the
    # too-wide values fail to write.
    with pytest.raises(ValueError, match="cache"):
        cache.update(torch.ones(2, 3, 5, 4), torch.ones(2, 3, 5, 8))
    assert cache.length == cache.seen == 6
    torch.testing.assert_close(cache.k[..., :6, :], keys)


def test_kv_cache_freeze():
    cache = KVCache.alloc(batch=2, num_heads=3, max_seq=8, channels_head=5)
    k = torch.randn(2, 3, 4, 5)
    v = torch.randn(2, 3, 4, 5)
    cache.update(k, v)
    assert cache.length == 4

    frozen = cache.freeze()
    k2 = torch.randn(2, 3, 6, 5)
    v2 = torch.randn(2, 3, 6, 5)
    k_out, _v_out = frozen.update(k2, v2)
    assert frozen.length == 4
    assert k_out.shape == (2, 3, 4, 5)


def test_kv_cache_seen_tracks_absolute_position():
    """``seen`` counts total tokens ever written, even after FIFO eviction.

    Regression for MODEL-007: RoPE offset read ``length`` (capped at
    ``max_seq``), so absolute positions saturated/repeated once the
    cache filled. ``seen`` must keep counting past capacity.
    """
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=4, channels_head=5)
    seen: list[int] = []
    for i in range(4):
        seen.append(cache.seen)
        k = torch.full((2, 4, 3, 5), float(i))
        cache.update(k, k)
    assert seen == [0, 3, 6, 9]


def test_kv_cache_freeze_preserves_seen():
    """Freezing a past-capacity cache must keep the monotonic ``seen`` count.

    ``freeze()`` builds a snapshot; the constructor sets ``seen = length`` from
    the (FIFO-capped) length, dropping the true total so RoPE would reuse
    absolute positions after the freeze. The snapshot must carry ``seen``.
    """
    cache = KVCache.alloc(batch=2, num_heads=4, max_seq=4, channels_head=5)
    for i in range(4):
        cache.update(
            torch.full((2, 4, 3, 5), float(i)),
            torch.full((2, 4, 3, 5), float(i)),
        )
    assert cache.length == 4
    assert cache.seen == 4 * 3
    frozen = cache.freeze()
    assert frozen.seen == 4 * 3


def test_kv_cache_update_larger_than_capacity_raises():
    """A single update wider than ``max_seq`` is rejected, not silently sliced.

    Regression for MODEL-003: ``length + s - max_seq`` overflowing past
    ``length`` produced a negative ``keep`` and corrupt slices.
    """
    cache = KVCache.alloc(batch=1, num_heads=1, max_seq=2, channels_head=2)
    k = torch.randn(2, 3, 4, 5)
    with pytest.raises(ValueError, match="exceeds cache capacity"):
        cache.update(k, k)


def test_kv_cache_from_tensors_uses_sequence_axis_with_leading_dims() -> None:
    k = torch.randn(2, 3, 4, 5, 6)
    v = torch.randn(2, 3, 4, 5, 7)

    cache = KVCache(k=k, v=v, length=4, seen=6)

    assert cache.k is k
    assert cache.v is v
    assert (cache.max_seq, cache.length, cache.seen) == (5, 4, 6)


def test_kv_cache_update_uses_sequence_axis_with_multiple_leading_dims() -> None:
    cache = KVCache.alloc(batch=(2, 3), num_heads=4, max_seq=7, channels_head=6)
    keys = torch.arange(2 * 3 * 4 * 5 * 6, dtype=torch.float32).reshape(2, 3, 4, 5, 6)
    values = -keys

    result_keys, result_values = cache.update(keys, values)

    assert cache.length == cache.seen == 5
    assert result_keys.shape == result_values.shape == (2, 3, 4, 5, 6)
    torch.testing.assert_close(result_keys, keys, rtol=0, atol=0)
    torch.testing.assert_close(result_values, values, rtol=0, atol=0)


def test_kv_cache_text(regenerate_golden: bool) -> None:
    output = _cache_contract(torch.arange(120, dtype=torch.float32).reshape(2, 3, 5, 4))
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="kv_cache",
        rendered=repr(output.tolist()),
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_kv_cache_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="kv_cache",
        build_module=lambda: _Cache().to(device),
        build_input=lambda: weyl_randn(2, 3, 5, 4),
        seed=0,
    )


def _attention(depth_index: DepthIndex) -> Attention:
    return Attention.Config(
        channels_in=8,
        num_heads=2,
        channels_head=4,
        causal=True,
        depth_index=depth_index,
    ).make()


def test_alloc_layer_cache_keys_each_cached_attention_by_its_depth_index() -> None:
    model = nn.Sequential(_attention(((0, 2),)), _attention(((1, 2),)))

    cache = alloc_layer_cache(
        model,
        batch=2,
        max_seq=5,
        device="meta",
        dtype=torch.float16,
    )

    assert sorted(cache) == [((0, 2),), ((1, 2),)]
    for state in cache.values():
        assert isinstance(state, KVCache)
        assert state.k.is_meta
        assert state.k.dtype == torch.float16


def test_alloc_layer_cache_gives_a_gated_attention_one_slot_for_its_inner() -> None:
    gate = OutputGate.Config(
        channels_in=8,
        inner=Attention.Config(num_heads=2, channels_head=4, causal=True),
        depth_index=((0, 1),),
    ).make()

    cache = alloc_layer_cache(gate, batch=2, max_seq=5)

    assert list(cache) == [((0, 1),)]


def test_alloc_layer_cache_rejects_an_empty_depth_index() -> None:
    with pytest.raises(ValueError, match="empty depth_index"):
        alloc_layer_cache(_attention(()), batch=2, max_seq=5)


class _NoDepthIndex(nn.Module):
    """A cached attention that never states where it sits in the stack."""

    @override
    def forward(self, x: Tensor, *, cache: LayerCache, **kwargs: object) -> Tensor:
        del cache, kwargs
        return x

    def alloc_kv_cache(
        self,
        *,
        batch: int | tuple[int, ...],
        max_seq: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        return KVCache.alloc(
            batch=batch,
            num_heads=2,
            max_seq=max_seq,
            channels_head=4,
            device=device,
            dtype=dtype,
        )


def test_alloc_layer_cache_rejects_a_cached_attention_without_a_depth_index() -> None:
    with pytest.raises(TypeError, match=r"_NoDepthIndex\[0\] has no depth_index"):
        alloc_layer_cache(_NoDepthIndex(), batch=2, max_seq=5)


def test_alloc_layer_cache_rejects_a_duplicate_depth_index() -> None:
    model = nn.Sequential(_attention(((0, 1),)), _attention(((0, 1),)))

    with pytest.raises(
        ValueError,
        match=r"Duplicate depth_index \(\(0, 1\),\): 'Attention\[1\]' and 'Attention\[\d+\]'",
    ):
        alloc_layer_cache(model, batch=2, max_seq=5)


def test_a_plain_dict_is_a_layer_cache() -> None:
    attention = _attention(((0, 1),))
    state = KVCache.alloc(batch=2, num_heads=2, max_seq=5, channels_head=4)
    x = torch.randn(2, 3, 8)

    cache: dict[DepthIndex, KVCache] = {((0, 1),): state}

    out = attention(x, cache=cache)

    assert out.shape == (2, 3, 8)
    assert state.length == 3


def _ramp(tokens: range) -> Tensor:
    """Build [2, 4, len(tokens), 6] keys whose values are their token ids."""
    ids = torch.arange(tokens.start, tokens.stop, dtype=torch.float32)
    return torch.zeros(2, 4, len(tokens), 6) + ids[:, None]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
