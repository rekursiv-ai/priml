"""Tests for exp003's fused fp4 attention kernel and its packed cache."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import math

import pytest
import torch

from priml.baselines.kvcache import fp4_fused
from priml.baselines.kvcache.decode import _cache_bytes
from priml.baselines.kvcache.decode_test import tiny_benchmark
from priml.baselines.kvcache.experiments import exp003
from priml.baselines.kvcache.fp4 import (
    _CODE_VALUES,
    SCALE_COLUMNS,
    _dequantized,
    _packed,
    _quantize,
    fp4_layer_cache,
)
from priml.baselines.kvcache.fp4_fused import (
    FP4PackedKVCache,
    Fp4TritonAttention,
    _code_table,
    _compiled_fp4_attention,
    _fp4_attention,
    _fp4_attention_forward_triton,
    _fp4_attention_launch,
    fp4_fused_layer_cache,
)
from priml.cost import cost
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kvcache import KVCache
from priml.model.attention.mla import MultiHeadLatentAttention
from priml.model.attention.multi_stream import MultiStreamAttention
from priml.model.attention.qwen3_5_delta import Qwen35GatedDeltaNet
from priml.model.attention.rope import RoPE
from priml.model.transformer.block import TransformerBlock
from priml.testing.golden import assert_tensor_golden


_CWD: Final[Path] = Path(__file__).resolve().parent
SM80_TILES: Final = _CWD / "testdata" / "fp4_sm80_tiles.txt"
"""Each supported tile's SM80 launch metadata, as ``fp4_fused_parity.py`` compiled it."""

if TYPE_CHECKING:
    from priml.testing.triton_interpreter import triton_interpreter
else:
    from wrapt import lazy_import

    triton_interpreter = lazy_import(
        "priml.testing.triton_interpreter",
        "triton_interpreter",
    )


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


def test_forward_refuses_features_the_decode_ladder_never_asks_for() -> None:
    attention = Fp4TritonAttention.Config().make()
    q = torch.zeros(2, 5, 3, 16, dtype=torch.bfloat16)
    packed = torch.zeros(2, 7, 3, 12, dtype=torch.uint8)
    with pytest.raises(ValueError, match="no dropout, mask, or window"):
        attention(q, packed, packed, dropout_p=0.1)
    with pytest.raises(ValueError, match="bf16"):
        attention(q.float(), packed, packed)


def test_traced_cost_counts_both_products_over_every_packed_key() -> None:
    """5 queries of 3 heads, 16 wide, against 7 keys, in 2 sequences.

    ``QK^T`` and ``PV`` each take ``2 * 16`` FLOPs per query, head and key.
    """
    q = torch.zeros(2, 5, 3, 16, dtype=torch.bfloat16)
    packed = torch.zeros(2, 7, 3, 16 // 2 + SCALE_COLUMNS, dtype=torch.uint8)
    traced = cost(Fp4TritonAttention.Config(), q, packed, packed)
    assert traced["flops", "primal", "matmul"].sum() == 2 * (2 * 5 * 3) * 7 * 2 * 16
    assert traced.params == 0


@pytest.mark.parametrize("shape", [(2, 7, 3, 11), (2, 7, 4, 12), (2, 0, 3, 12)])
def test_forward_rejects_packed_geometry_before_launch(shape: tuple[int, ...]) -> None:
    attention = Fp4TritonAttention.Config().make()
    q = torch.zeros(2, 5, 3, 16, dtype=torch.bfloat16)
    packed = torch.zeros(shape, dtype=torch.uint8)

    with pytest.raises(ValueError, match=r"packed width|line up|empty launch"):
        attention(q, packed, packed)


def test_the_recorded_sm80_tiles_are_the_ones_the_module_launches() -> None:
    """``fp4_fused_parity.py`` compiled each tile for SM80 and recorded its metadata.

    Each recorded ``block_l`` must be one the module accepts, its default among
    them, and the kernel the one it launches; a tile the module may launch but no
    SM80 compile covered would ship untested.
    """
    tiles = [
        dict(field.split("=", 1) for field in line.split())
        for line in SM80_TILES.read_text(encoding="utf-8").splitlines()
    ]
    for tile in tiles:
        Fp4TritonAttention.Config(block_l=int(tile["block_l"])).make()
    assert str(Fp4TritonAttention.Config().block_l) in {
        tile["block_l"] for tile in tiles
    }
    assert {tile["name"] for tile in tiles} == {_fp4_attention_forward_triton.__name__}


def test_interpreted_kernel_reads_query_strides_and_real_packed_rows(
    regenerate_b4b: bool,
) -> None:
    pytest.importorskip("triton")
    q, k, v = _cuda_case(device="cpu", batch=2, seq=2, heads=3, channels=16, length=3)
    storage = torch.empty((*q.shape[:-1], 2 * q.shape[-1]), dtype=q.dtype)
    storage[..., ::2] = q
    storage[..., 1::2] = -7
    attention = Fp4TritonAttention.Config(block_l=16).make()
    with triton_interpreter(_compiled_fp4_attention):
        strided = attention(storage[..., ::2], k, v, scale=0.25)

    assert_tensor_golden(
        _CWD / "testdata" / "interpreted_strides.pt",
        {"q": q, "k": k, "v": v, "out": strided},
        regenerate=regenerate_b4b,
    )
    assert torch.isfinite(strided).all()


def test_interpreted_kernel_reads_grouped_key_heads_as_copied_heads() -> None:
    """Attention hands the cache's key heads over uncopied; the kernel groups them."""
    pytest.importorskip("triton")
    q, _, _ = _cuda_case(device="cpu", batch=2, seq=2, heads=4, channels=16, length=3)
    _, k, v = _cuda_case(device="cpu", batch=2, seq=2, heads=2, channels=16, length=3)
    attention = Fp4TritonAttention.Config(block_l=16).make()
    with triton_interpreter(_compiled_fp4_attention):
        grouped = attention(q, k, v)
        copied = attention(q, *(t.repeat_interleave(2, dim=2) for t in (k, v)))
    assert torch.equal(grouped, copied)


def test_the_custom_op_on_real_tensors_runs_the_direct_launch() -> None:
    """A tracer that falls back to a real run calls the op; it must launch alike."""
    pytest.importorskip("triton")
    q, k, v = _cuda_case(device="cpu", batch=2, seq=3, heads=4, channels=16, length=5)
    with triton_interpreter(_compiled_fp4_attention):
        through_op = _fp4_attention(q, k, v, block_l=16, causal=True, scale=None)
        direct = _fp4_attention_launch(q, k, v, block_l=16, causal=True, scale=None)
    assert torch.equal(through_op, direct)


@pytest.mark.parametrize(
    ("causal", "scale"),
    [(False, None), (True, None), (True, 1.0)],
    ids=["full", "causal", "causal-scaled"],
)
def test_interpreted_launch_matches_sdpa_over_dequantized_rows(
    *,
    causal: bool,
    scale: float | None,
) -> None:
    """17 queries fill a 32-row tile against 19 keys in each of 3 heads.

    Every input is every other column of wider storage, so the launch must
    read ``q`` by its strides and copy ``k`` and ``v`` to unit stride. It runs
    under a ``meta`` default device and a float64 default dtype, so each tensor
    it makes must name its own device and dtype. The code table is cached per
    device, so the cache is cleared for this call to build its own.
    """
    pytest.importorskip("triton")
    q, k, v = _cuda_case(device="cpu", seq=17, length=19)
    expected = _reference(q, k, v, causal=causal, scale=scale)
    q, k, v = (_every_other_column(x) for x in (q, k, v))
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with (
            triton_interpreter(_compiled_fp4_attention, _code_table),
            torch.device("meta"),
        ):
            out = _fp4_attention_launch(q, k, v, block_l=16, causal=causal, scale=scale)
    finally:
        torch.set_default_dtype(default)
    # The kernel rounds its weights to bfloat16 before the second product and
    # SDPA does not; outputs near 4 then differ by a few bfloat16 steps (2**-7).
    torch.testing.assert_close(out, expected, rtol=2**-5, atol=2**-6)


@pytest.mark.parametrize("channels", [3, 6, 8, 24])
def test_forward_rejects_widths_the_dot_kernel_cannot_tile(channels: int) -> None:
    attention = Fp4TritonAttention.Config().make()
    q = torch.zeros(2, 5, 3, channels, dtype=torch.bfloat16)
    packed = torch.zeros(2, 7, 3, _packed(channels) + SCALE_COLUMNS, dtype=torch.uint8)

    with pytest.raises(ValueError, match=r"channels.*power of two.*16"):
        attention(q, packed, packed)


@pytest.mark.parametrize("block_l", [0, 8, 24])
def test_config_rejects_key_tiles_below_the_dot_floor(block_l: int) -> None:
    cfg = Fp4TritonAttention.Config()
    cfg.block_l = block_l

    with pytest.raises(ValueError, match="block_l"):
        cfg.make()


@pytest.mark.parametrize("family", ["gated", "multistream", "delta", "latent"])
def test_fused_allocator_rejects_unsupported_attention_before_allocation(
    family: str,
) -> None:
    cfg: (
        GatedAttention.Config
        | MultiStreamAttention.Config
        | Qwen35GatedDeltaNet.Config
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
        delta = Qwen35GatedDeltaNet.Config()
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
@pytest.mark.parametrize("length", [7, 127, 128, 131])
def test_uniform_attention_matches_known_values_across_tile_boundaries(
    length: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    q = torch.zeros(2, 5, 3, 16, dtype=torch.bfloat16, device="cuda")
    codes = torch.tensor(_CODE_VALUES, dtype=torch.bfloat16, device="cuda")
    exponents = (
        torch.arange(2, device="cuda")[:, None, None]
        + torch.arange(length, device="cuda")[None, :, None] % 3
        + torch.arange(3, device="cuda")[None, None, :]
    )
    values = codes * (2.0**exponents)[..., None]
    k = _quantize(torch.zeros_like(values))
    v = _quantize(values)
    expected = values.float().mean(dim=1, keepdim=True).expand_as(q).to(q.dtype)

    actual = Fp4TritonAttention.Config().make()(q, k, v)

    assert torch.equal(actual, expected), (actual, expected)


@pytest.mark.gpu_triton
@pytest.mark.parametrize("length", [7, 131])
@pytest.mark.parametrize("high_tail", [False, True])
@pytest.mark.parametrize("channels", [16, 32, 64])
def test_known_nonuniform_logits_weight_the_final_rows(
    length: int,
    high_tail: bool,
    channels: int,
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    q = torch.zeros(2, 5, 3, channels, dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1
    keys = torch.zeros(2, length, 3, channels, dtype=torch.bfloat16, device="cuda")
    keys[..., 1] = 6
    keys[:, -3:, :, 0] = 6 if high_tail else 0
    keys[:, :-3, :, 0] = 0 if high_tail else 6
    values = torch.zeros_like(keys)
    values[:, -3:] = 1
    tail = 3 * (math.exp(6 * cast(float, channels**-0.5)) if high_tail else 1)
    prefix = (length - 3) * (
        1 if high_tail else math.exp(6 * cast(float, channels**-0.5))
    )
    expected = torch.full_like(q, tail / (prefix + tail))

    actual = Fp4TritonAttention.Config().make()(q, _quantize(keys), _quantize(values))

    assert (actual - expected).abs().max().item() < 0.02, (actual, expected)


@pytest.mark.gpu_triton
@pytest.mark.parametrize("block_l", [16, 128])
@pytest.mark.parametrize("channels", [16, 64])
@pytest.mark.parametrize(
    ("seq", "causal"),
    [(1, False), (1, True), (4, True)],
    ids=["decode", "decode-causal", "prefill"],
)
def test_kernel_matches_sdpa_over_dequantized_rows(
    seq: int,
    causal: bool,
    block_l: int,
    channels: int,
) -> None:
    # greedy_decode feeds logits[:, -1:] after prefill, so decode has one query.
    q, k, v = _cuda_case(seq=seq, channels=channels)
    config = Fp4TritonAttention.Config()
    config.block_l = block_l
    attention = config.make()

    out = attention(q, k, v, is_causal=causal)
    expected = _reference(q, k, v, causal=causal)
    key = _dequantized(k, end=k.shape[1], channels=q.shape[-1], dtype=torch.bfloat16)
    value = _dequantized(v, end=v.shape[1], channels=q.shape[-1], dtype=torch.bfloat16)
    logits = q.float().movedim(-3, -2) @ key.float().movedim(-3, -2).transpose(-1, -2)
    logits *= cast(float, q.shape[-1] ** -0.5)
    if causal:
        query_rows = torch.arange(k.shape[1] - seq, k.shape[1], device=q.device)
        keys = torch.arange(k.shape[1], device=q.device)
        logits.masked_fill_(keys[None, :] > query_rows[:, None], float("-inf"))
    manual = (
        (logits.softmax(dim=-1) @ value.float().movedim(-3, -2))
        .movedim(-3, -2)
        .to(q.dtype)
    )

    assert (expected - manual).abs().max().item() < 0.02
    assert (out - expected).abs().max().item() < 0.02


@pytest.mark.gpu_triton
def test_kernel_reads_a_strided_query_channel_axis() -> None:
    q, k, v = _cuda_case(seq=5)
    storage = torch.empty(
        (*q.shape[:-1], 2 * q.shape[-1]),
        device=q.device,
        dtype=q.dtype,
    )
    storage[..., ::2] = q
    storage[..., 1::2] = -7
    sliced = storage[..., ::2]
    attention = Fp4TritonAttention.Config().make()

    assert torch.equal(sliced, q)
    assert sliced.stride(-1) == 2
    assert torch.equal(attention(sliced, k, v), attention(q, k, v))


@pytest.mark.gpu_triton
@pytest.mark.parametrize("target", ["key", "value"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_kernel_clamps_finite_reconstructions_before_bf16_cast(
    target: str,
    sign: int,
) -> None:
    # A one-query decode with four keys makes each softmax weight exactly 1/4.
    q, k, v = _cuda_case(length=4)
    q.zero_()
    raw = torch.zeros(2, 4, 3, 16, dtype=torch.float64, device=q.device)
    raw[:, 0] = sign * 3.4e38
    extreme = _quantize(raw)
    product = _dequantized(extreme, end=4, channels=16, dtype=torch.float32)
    assert product[:, 0].abs().min() > torch.finfo(torch.bfloat16).max
    if target == "key":
        k = extreme
    else:
        v = extreme

    actual = Fp4TritonAttention.Config().make()(q, k, v)
    expected = _reference(q, k, v, causal=False)

    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected)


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


def _cuda_case(
    *,
    device: str = "cuda",
    batch: int = 2,
    seq: int = 1,
    heads: int = 3,
    channels: int = 16,
    length: int = 131,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build bf16 queries over randomly packed keys and values on CUDA."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(seed)
    q = torch.randn(batch, seq, heads, channels, device=device) * 0.5
    q = q.to(torch.bfloat16)
    k = _quantize(
        (torch.randn(batch, length, heads, channels, device=device) * 2).to(
            torch.bfloat16,
        ),
    )
    v = _quantize(
        (torch.randn(batch, length, heads, channels, device=device) * 2).to(
            torch.bfloat16,
        ),
    )
    return q, k, v


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    scale: float | None = None,
) -> torch.Tensor:
    """Attend with SDPA over the same rows dequantized out of band."""
    _, length, _, width = k.shape
    channels = 2 * (width - SCALE_COLUMNS)
    key = _dequantized(k, end=length, channels=channels, dtype=torch.bfloat16)
    value = _dequantized(v, end=length, channels=channels, dtype=torch.bfloat16)
    key = key.movedim(-3, -2)
    value = value.movedim(-3, -2)
    attn_mask = None
    if causal:
        # Bottom-right causal: query row i (at position length - seq + i)
        # attends keys up to its own position; SDPA's is_causal is top-left
        # and disagrees whenever seq < length.
        seq = q.shape[1]
        rows = torch.arange(length - seq, length, device=q.device)
        attn_mask = torch.arange(length, device=q.device)[None, :] <= rows[:, None]
    out = torch.nn.functional.scaled_dot_product_attention(
        q.movedim(-3, -2),
        key,
        value,
        attn_mask=attn_mask,
        scale=scale,
    )
    return out.movedim(-3, -2)


def _every_other_column(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` as every other column of storage twice as wide."""
    storage = torch.zeros((*x.shape[:-1], 2 * x.shape[-1]), dtype=x.dtype)
    storage[..., ::2] = x
    return storage[..., ::2]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
