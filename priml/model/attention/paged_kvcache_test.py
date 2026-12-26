"""Tests for the paged key-value cache."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, override

from configgle import PartialConfig
from torch import Tensor, nn

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.attention.kernel import Sdpa, SdpaNaive
from priml.model.attention.kvcache import KVCache
from priml.model.attention.paged_kvcache import (
    PagedDeltaState,
    PagedKVCache,
    PageSlots,
    alloc_paged_layer_cache,
)
from priml.model.attention.rope import RoPE


if TYPE_CHECKING:
    from priml.model.custom_types import DepthIndex, LayerCache


PAGES: Final = 7
PAGE_SIZE: Final = 3
HEADS_KV: Final = 2
CHANNELS: Final = 4
SLOTS: Final = (4, 9, 0, 20, 13)
"""Five tokens' slots, scattered over the pool's 21."""


def _rows_kernel(q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
    """Read dense rows and ignore the rest of the bus, as a function kernel."""
    del k, v, kwargs
    return q


def test_update_writes_each_token_at_its_slot_and_returns_the_pools() -> None:
    cache = PagedKVCache.alloc(
        num_pages=PAGES,
        page_size=PAGE_SIZE,
        num_heads_kv=HEADS_KV,
        channels_head=CHANNELS,
        slots=PageSlots(mapping=torch.tensor(SLOTS)),
    )
    # The cache convention, as Attention hands it over: [H_kv, T, D].
    k = torch.randn(HEADS_KV, len(SLOTS), CHANNELS)
    keys, values = cache.update(k, -k)
    tokens = k.movedim(-3, -2)
    assert torch.equal(cache.k.flatten(0, 1)[list(SLOTS)], tokens)
    assert torch.equal(cache.v.flatten(0, 1)[list(SLOTS)], -tokens)
    assert torch.count_nonzero(cache.k) == torch.count_nonzero(k)
    assert keys.shape == values.shape == (PAGES, HEADS_KV, PAGE_SIZE, CHANNELS)
    assert torch.equal(keys.movedim(-3, -2), cache.k)
    assert keys.data_ptr() == cache.k.data_ptr()
    assert values.data_ptr() == cache.v.data_ptr()


def test_every_layer_gets_its_own_pool_and_the_shared_slots() -> None:
    model = nn.ModuleList([_attention(depth=0), _attention(depth=1)])
    slots = PageSlots(mapping=torch.tensor(SLOTS))
    caches = alloc_paged_layer_cache(
        model,
        num_pages=PAGES,
        page_size=PAGE_SIZE,
        slots=slots,
        dtype=torch.float64,
    )
    assert list(caches) == [((0, 2),), ((1, 2),)]
    first, second = caches.values()
    assert isinstance(first, PagedKVCache)
    assert isinstance(second, PagedKVCache)
    assert first.slots is second.slots is slots
    assert first.k.shape == (PAGES, PAGE_SIZE, HEADS_KV, CHANNELS)
    assert first.k.dtype == first.v.dtype == torch.float64
    assert first.k.data_ptr() != second.k.data_ptr()


def test_alloc_follows_each_attention_s_parameters_unless_told() -> None:
    model = nn.ModuleList([_attention(depth=0)]).to("meta", torch.float64)

    def pool(device: str | None = None) -> Tensor:
        [cache] = alloc_paged_layer_cache(
            model,
            num_pages=PAGES,
            page_size=PAGE_SIZE,
            slots=PageSlots(mapping=torch.tensor(SLOTS)),
            device=device,
        ).values()
        assert isinstance(cache, PagedKVCache)
        assert cache.v.device == cache.k.device
        return cache.k

    assert (pool().device.type, pool().dtype) == ("meta", torch.float64)
    assert pool("cpu").device.type == "cpu"


def test_a_state_layer_gets_a_slot_per_sequence_beside_the_pages() -> None:
    """Gated delta layers keep one fixed-size state per sequence, not keys."""
    delta = GatedDeltaNet.Config()
    delta.channels_in = 8
    delta.num_heads_k = 2
    delta.num_heads_v = 4
    delta.channels_k_head = 3
    delta.channels_v_head = 5
    delta.depth_index = ((0, 2),)
    # The state layer first: the pages of the attention after it come too.
    model = nn.ModuleList([delta.make().to(torch.float64), _attention(depth=1)])
    slots = PageSlots(mapping=torch.tensor(SLOTS))
    caches = alloc_paged_layer_cache(
        model,
        num_pages=PAGES,
        page_size=PAGE_SIZE,
        slots=slots,
        num_states=6,
    )
    state, pages = caches.values()
    assert isinstance(pages, PagedKVCache)
    assert isinstance(state, PagedDeltaState)
    assert state.slots is slots
    # Queries, keys and values convolve: 2 * 2 * 3 + 4 * 5 channels, 3 inputs back.
    assert state.conv.shape == (6, 2 * 2 * 3 + 4 * 5, 4 - 1)
    assert state.conv.dtype == torch.float64
    assert state.recurrent.shape == (6, 4, 3, 5)
    assert state.recurrent.dtype == torch.float32
    [told] = alloc_paged_layer_cache(
        model[:1],
        num_pages=PAGES,
        page_size=PAGE_SIZE,
        slots=slots,
        device="meta",
        dtype=torch.float16,
    ).values()
    assert isinstance(told, PagedDeltaState)
    # Only the never-used slot 0 unless told how many sequences run.
    assert told.conv.shape[0] == told.recurrent.shape[0] == 1
    assert (told.conv.device.type, told.conv.dtype) == ("meta", torch.float16)
    assert (told.recurrent.device.type, told.recurrent.dtype) == ("meta", torch.float32)


def test_the_pools_and_their_slots_build_empty_with_no_arguments() -> None:
    slots, pages, state = PageSlots(), PagedKVCache(), PagedDeltaState()
    assert slots.mapping.dtype == slots.states.dtype == torch.long
    for tensor in (slots.mapping, slots.states, pages.k, pages.v):
        assert tensor.numel() == 0
    assert pages.slots.mapping.numel() == state.slots.mapping.numel() == 0
    assert state.conv.shape == (0, 0, 0)
    assert state.recurrent.shape == (0, 0, 0, 0)
    assert state.recurrent.dtype == torch.float32
    assert PagedDeltaState().slots is not state.slots


def test_reset_zeros_only_the_given_slots() -> None:
    state = PagedDeltaState(
        conv=torch.ones(4, 3, 2),
        recurrent=torch.ones(4, 2, 3, 5),
        slots=PageSlots(mapping=torch.tensor(SLOTS)),
    )
    state.reset(torch.tensor([1, 3]))
    assert state.conv.sum(dim=(1, 2)).tolist() == [6, 0, 6, 0]
    assert state.recurrent.sum(dim=(1, 2, 3)).tolist() == [30, 0, 30, 0]


def test_alloc_refuses_a_cached_attention_it_cannot_page() -> None:
    with pytest.raises(TypeError, match="_OtherCachedAttention"):
        alloc_paged_layer_cache(
            nn.ModuleList([_OtherCachedAttention()]),
            num_pages=PAGES,
            page_size=PAGE_SIZE,
            slots=PageSlots(mapping=torch.tensor(SLOTS)),
        )


@pytest.mark.parametrize(
    ("kernel", "name"),
    [(SdpaNaive.Config(), "SdpaNaive"), (PartialConfig(_rows_kernel), "partial")],
)
def test_alloc_refuses_an_attention_whose_kernel_reads_no_page_table(
    kernel: SdpaNaive.Config | PartialConfig[Tensor],
    name: str,
) -> None:
    """A dense kernel handed a pool would attend it as dense rows, silently."""
    model = nn.ModuleList([_attention(depth=0, kernel=kernel)])
    with pytest.raises(TypeError, match=f"{name} reads no page_table"):
        alloc_paged_layer_cache(
            model,
            num_pages=PAGES,
            page_size=PAGE_SIZE,
            slots=PageSlots(mapping=torch.tensor(SLOTS)),
        )


def test_attention_over_pages_matches_attention_over_dense_caches() -> None:
    """Two sequences prefill together over scattered pages, then decode a token each."""
    torch.manual_seed(0)
    dense = _attention(depth=0, rope=True, kernel=Sdpa.Config())
    paged = _attention(depth=0, rope=True)
    paged.load_state_dict(dense.state_dict())
    lengths = (3, 5)
    # One row each: KVCache.update advances every row by one length, so prompts
    # of different lengths run through the dense reference apart.
    prompts = [torch.randn(1, length + 1, 8) for length in lengths]
    expected = [_dense_run(dense, prompt) for prompt in prompts]

    page_size = 2
    page_table = torch.tensor([[5, 1, 0], [2, 6, 4]], dtype=torch.int32)
    slots = PageSlots(mapping=torch.empty(0, dtype=torch.long))
    cache = alloc_paged_layer_cache(
        nn.ModuleList([paged]),
        num_pages=PAGES,
        page_size=page_size,
        slots=slots,
    )

    def step(positions: list[list[int]], tokens: Tensor) -> Tensor:
        slots.mapping = torch.tensor(
            [
                int(page_table[row, position // page_size]) * page_size
                + position % page_size
                for row, row_positions in enumerate(positions)
                for position in row_positions
            ],
        )
        bounds = [0]
        for row_positions in positions:
            bounds.append(bounds[-1] + len(row_positions))
        return paged(
            tokens,
            cache=cache,
            positions=torch.tensor([p for row in positions for p in row]),
            cu_seqlens=torch.tensor(bounds, dtype=torch.int32),
            seqused_k=torch.tensor(
                [row[-1] + 1 for row in positions],
                dtype=torch.int32,
            ),
            page_table=page_table,
            max_seqlen_q=max(len(row) for row in positions),
        )

    prefill = step(
        [list(range(length)) for length in lengths],
        torch.cat([prompt[0, :-1] for prompt in prompts]),
    )
    decode = step(
        [[length] for length in lengths],
        torch.stack([prompt[0, -1] for prompt in prompts]),
    )
    actual = [
        torch.cat([prefill[:3], decode[:1]]),
        torch.cat([prefill[3:], decode[1:]]),
    ]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


def _dense_run(module: Attention, prompt: Tensor) -> Tensor:
    """Prefill all but the last token into a dense cache, then decode the last."""
    cache: LayerCache = {
        module.depth_index: module.alloc_kv_cache(batch=1, max_seq=prompt.shape[1]),
    }
    prefill = module(prompt[:, :-1], cache=cache)
    decode = module(prompt[:, -1:], cache=cache)
    return torch.cat([prefill, decode], dim=1)[0]


def _attention(
    *,
    depth: int,
    rope: bool = False,
    kernel: Sdpa.Config | SdpaNaive.Config | PartialConfig[Tensor] | None = None,
) -> Attention:
    config = Attention.Config()
    config.channels_in = 8
    config.num_heads = 4
    config.num_heads_kv = HEADS_KV
    config.channels_head = CHANNELS
    config.causal = True
    config.depth_index = ((depth, 2),)
    config.attn_kernel = Sdpa.Config() if kernel is None else kernel
    if rope:
        config.rope = RoPE.Config()
        config.rope.channels_head = CHANNELS
    return config.make()


class _OtherCachedAttention(nn.Module):
    """A cached attention whose keys a page pool does not describe."""

    depth_index: DepthIndex = ((0, 1),)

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
            num_heads=1,
            max_seq=max_seq,
            channels_head=CHANNELS,
            device=device,
            dtype=dtype,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
