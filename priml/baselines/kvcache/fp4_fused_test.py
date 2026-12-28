"""Tests for exp003's packed fp4 cache."""

from __future__ import annotations

from typing import Final

import pytest
import torch

from priml.baselines.kvcache import fp4_fused
from priml.baselines.kvcache.decode import _cache_bytes
from priml.baselines.kvcache.decode_test import tiny_benchmark
from priml.baselines.kvcache.experiments import exp003
from priml.baselines.kvcache.fp4 import SCALE_COLUMNS, _packed, fp4_layer_cache
from priml.baselines.kvcache.fp4_fused import FP4PackedKVCache, fp4_fused_layer_cache
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.attention.kvcache import KVCache
from priml.model.attention.mla import MultiHeadLatentAttention
from priml.model.attention.multi_stream import MultiStreamAttention
from priml.model.attention.rope import RoPE
from priml.model.transformer.block import TransformerBlock


_NUM_HEADS: Final = 3
_CHANNELS_HEAD: Final = 4


def test_packed_cache_serves_uint8_rows_in_the_incoming_dtype() -> None:
    cache = FP4PackedKVCache.alloc(
        batch=(2,),
        num_heads=_NUM_HEADS,
        max_seq=5,
        channels_head=_CHANNELS_HEAD,
        channels_v_head=_CHANNELS_HEAD,
        device=torch.device("cpu"),
    )
    k = torch.randn(2, _NUM_HEADS, 5, _CHANNELS_HEAD)
    v = torch.randn(2, _NUM_HEADS, 5, _CHANNELS_HEAD)

    k_all, v_all = cache.update(k, v)

    width = _packed(_CHANNELS_HEAD) + SCALE_COLUMNS
    assert k_all.dtype == torch.uint8
    assert v_all.dtype == torch.uint8
    assert k_all.shape == (2, _NUM_HEADS, 5, width)
    assert k_all.data_ptr() == cache.k[..., :5, :].data_ptr()


def test_fused_allocator_counts_the_same_bytes_as_the_fp4_allocator() -> None:
    model = tiny_benchmark().make().model
    max_seq = 64
    reference = fp4_layer_cache(model, batch=2, max_seq=max_seq, dtype=torch.float32)
    fused = fp4_fused_layer_cache(model, batch=2, max_seq=max_seq, dtype=torch.float32)
    assert set(fused) == set(reference)
    for state in fused.values():
        assert isinstance(state, FP4PackedKVCache)
    assert _cache_bytes(fused) == _cache_bytes(reference)


def test_fused_allocator_places_each_cache_on_the_requested_device() -> None:
    model = tiny_benchmark().make().model
    states = fp4_fused_layer_cache(model, batch=2, max_seq=7, device="meta").values()
    assert states
    for state in states:
        assert isinstance(state, FP4PackedKVCache)
        assert state.k.device.type == state.v.device.type == "meta"
        assert state.k.shape[-2] == 7


def test_fused_allocator_mirrors_each_layer_s_widths_without_a_dense_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A layer whose values are wider than its keys keeps both widths packed.

    The dense allocation only reveals each layer's geometry, so it must hold no
    rows: the fused allocator asks for zero.
    """
    asked: list[int] = []

    def dense(model: object, *, max_seq: int, **kwargs: object) -> dict[object, object]:
        del model, kwargs
        asked.append(max_seq)
        state = KVCache.alloc(
            batch=(2,),
            num_heads=3,
            max_seq=max_seq,
            channels_head=4,
            channels_v_head=6,
        )
        return {((0, 1),): state}

    monkeypatch.setattr(fp4_fused, "alloc_layer_cache", dense)
    [state] = fp4_fused_layer_cache(torch.nn.Linear(2, 3), batch=2, max_seq=5).values()
    assert asked == [0]
    assert isinstance(state, FP4PackedKVCache)
    assert (state.channels_head, state.channels_v_head) == (4, 6)
    assert state.k.shape == (2, 3, 5, _packed(4) + SCALE_COLUMNS)
    assert state.v.shape == (2, 3, 5, _packed(6) + SCALE_COLUMNS)


@pytest.mark.parametrize("family", ["gated", "multistream", "delta", "latent"])
def test_fused_allocator_rejects_unsupported_attention_before_allocation(
    family: str,
) -> None:
    cfg: (
        GatedAttention.Config
        | MultiStreamAttention.Config
        | GatedDeltaNet.Config
        | MultiHeadLatentAttention.Config
    )
    if family == "gated":
        gated = GatedAttention.Config()
        gated.num_heads = 6
        gated.num_heads_kv = 3
        gated.channels_head = 16
        cfg = gated
    elif family == "multistream":
        multistream = MultiStreamAttention.Config()
        multistream.num_heads = 6
        multistream.num_heads_kv = 3
        multistream.channels_head = 16
        cfg = multistream
    elif family == "delta":
        delta = GatedDeltaNet.Config()
        delta.num_heads_k = 2
        delta.num_heads_v = 4
        delta.channels_k_head = 3
        delta.channels_v_head = 5
        cfg = delta
    else:
        latent = MultiHeadLatentAttention.Config()
        latent.num_heads = 3
        latent.kv_lora_rank = 4
        latent.channels_qk_nope_head = 2
        latent.channels_qk_rope_head = 6
        latent.channels_v_head = 5
        cfg = latent
    cfg.channels_in = 8
    cfg.depth_index = ((0, 1),)

    model = cfg.make()
    with pytest.raises(
        TypeError,
        match=rf"^Cached attention {type(model).__name__} is not supported by "
        r"fp4_fused_layer_cache; supported family is Attention \(including GQA\)\.$",
    ):
        fp4_fused_layer_cache(model, batch=2, max_seq=7)


@pytest.mark.gpu_triton
def test_exp003_decodes_with_the_fused_cache() -> None:
    cfg = exp003()
    cfg.device = "cuda"
    cfg.prompts = cfg.prompts[:2]
    cfg.prompt_len = 5
    cfg.num_warmup = 0
    cfg.num_repeats = 1
    cfg.num_decode_steps = 3
    cfg.model.channels_in = 96
    cfg.model.num_layers = 2
    block = cfg.model.block
    assert isinstance(block, TransformerBlock.Config)
    attn = block.attn
    assert isinstance(attn, Attention.Config)
    attn.num_heads = 6
    attn.num_heads_kv = 3
    attn.channels_head = 16
    attn.rope = RoPE.Config(channels_head=attn.channels_head)

    report = cfg.make().measure()

    assert report.tokens.shape == (
        len(cfg.prompts),
        cfg.prompt_len + cfg.num_decode_steps + 1,
    )
    assert report.kv_bytes_per_token == (
        cfg.model.num_layers
        * 2
        * attn.num_heads_kv
        * (_packed(attn.channels_head) + SCALE_COLUMNS)
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
