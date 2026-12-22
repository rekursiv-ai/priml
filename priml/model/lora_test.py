"""Tests for the LoRA projection."""

from __future__ import annotations

from typing import Final

from torch.nn import functional

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.lora import LoraLinear
from priml.model.swiglu import SwiGLU
from priml.testing.golden import assert_pprint_golden


CHANNELS_IN: Final = 7
SEGMENTS: Final = (3, 5)
RANK: Final = 2
ALPHA: Final = 3.0


def test_lora_linear_config_pprint(regenerate_golden: bool) -> None:
    config = LoraLinear.Config(CHANNELS_IN, sum(SEGMENTS))
    config.segments = list(SEGMENTS)
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="lora_linear",
        config=config,
    )


def test_lora_linear_adds_each_segment_its_own_scaled_update() -> None:
    layer = _layer()
    x = torch.randn(4, 6, CHANNELS_IN)
    expected = [
        functional.linear(x, weight)
        + functional.linear(functional.linear(x, adapter.lora_A), adapter.lora_B)
        * (ALPHA / RANK)
        for weight, adapter in zip(
            layer.weight.split(list(SEGMENTS)),
            layer.adapters,
            strict=True,
        )
    ]
    assert torch.equal(layer(x), torch.cat(expected, dim=-1))


def test_lora_linear_rounds_as_peft_under_autocast() -> None:
    # PEFT: base result in the autocast dtype; the adapter input cast to the
    # factors' dtype; the scaled update added; the sum cast to the result dtype.
    layer = _layer()
    x = torch.randn(4, 6, CHANNELS_IN, dtype=torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x)
        expected = torch.cat(
            [
                (
                    functional.linear(x, weight)
                    + functional.linear(
                        functional.linear(x.float(), adapter.lora_A),
                        adapter.lora_B,
                    )
                    * (ALPHA / RANK)
                ).to(torch.bfloat16)
                for weight, adapter in zip(
                    layer.weight.split(list(SEGMENTS)),
                    layer.adapters,
                    strict=True,
                )
            ],
            dim=-1,
        )
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, expected)


def test_lora_linear_keeps_float32_factors_over_a_bfloat16_weight() -> None:
    # PEFT's mixed precision: the update runs in the factors' float32, and the
    # sum rounds back to the projection's bfloat16.
    config = _config()
    config.dtype = torch.bfloat16
    layer = config.make()
    _randomize_b(layer)
    assert layer.weight.dtype == torch.bfloat16
    assert {adapter.lora_A.dtype for adapter in layer.adapters} == {torch.float32}
    assert {adapter.lora_B.dtype for adapter in layer.adapters} == {torch.float32}
    x = torch.randn(4, 6, CHANNELS_IN, dtype=torch.bfloat16)
    expected = torch.cat(
        [
            (
                functional.linear(x, weight)
                + functional.linear(
                    functional.linear(x.float(), adapter.lora_A),
                    adapter.lora_B,
                )
                * (ALPHA / RANK)
            ).bfloat16()
            for weight, adapter in zip(
                layer.weight.split(list(SEGMENTS)),
                layer.adapters,
                strict=True,
            )
        ],
        dim=-1,
    )
    assert torch.equal(layer(x), expected)
    delta = torch.cat([adapter.lora_B @ adapter.lora_A for adapter in layer.adapters])
    merged = layer.merged_weight()
    assert merged.dtype == torch.bfloat16
    assert torch.equal(
        merged,
        (layer.weight.float() + delta * (ALPHA / RANK)).bfloat16(),
    )


def test_lora_linear_draws_a_as_kaiming_uniform_and_zeroes_b() -> None:
    torch.manual_seed(0)
    layer = _config().make()
    torch.manual_seed(0)
    weight = torch.empty(sum(SEGMENTS), CHANNELS_IN)
    torch.nn.init.kaiming_uniform_(weight, a=5**0.5)
    assert torch.equal(layer.weight, weight)
    for adapter, width in zip(layer.adapters, SEGMENTS, strict=True):
        a = torch.empty(RANK, CHANNELS_IN)
        torch.nn.init.kaiming_uniform_(a, a=5**0.5)
        assert torch.equal(adapter.lora_A, a)
        assert torch.equal(adapter.lora_B, torch.zeros(width, RANK))
    x = torch.randn(4, 6, CHANNELS_IN)
    # Per segment, as Hugging Face's separate matrices: one fused matmul rounds
    # differently.
    assert torch.equal(
        layer(x),
        torch.cat(
            [functional.linear(x, w) for w in layer.weight.split(list(SEGMENTS))],
            dim=-1,
        ),
    )


def test_lora_linear_reset_parameters_redraws_every_parameter() -> None:
    layer = _layer()
    torch.manual_seed(1)
    layer.reset_parameters()
    torch.manual_seed(1)
    fresh = _config().make()
    for (name, value), (_, expected) in zip(
        layer.named_parameters(),
        fresh.named_parameters(),
        strict=True,
    ):
        assert torch.equal(value, expected), name


def test_lora_linear_merged_weight_folds_every_adapter_in() -> None:
    layer = _layer()
    delta = torch.cat([adapter.lora_B @ adapter.lora_A for adapter in layer.adapters])
    merged = layer.merged_weight()
    assert torch.equal(merged, layer.weight + delta * (ALPHA / RANK))
    x = torch.randn(4, 6, CHANNELS_IN)
    torch.testing.assert_close(
        functional.linear(x, merged),
        layer(x),
        rtol=1e-5,
        atol=1e-5,
    )


def test_lora_linear_drops_out_only_the_adapter_input() -> None:
    config = _config()
    config.dropout = 0.5
    layer = config.make()
    _randomize_b(layer)
    x = torch.randn(4, 6, CHANNELS_IN)
    torch.manual_seed(2)
    out = layer(x)
    torch.manual_seed(2)
    expected = torch.cat(
        [
            functional.linear(x, weight)
            + functional.linear(
                functional.linear(functional.dropout(x, 0.5), adapter.lora_A),
                adapter.lora_B,
            )
            * (ALPHA / RANK)
            for weight, adapter in zip(
                layer.weight.split(list(SEGMENTS)),
                layer.adapters,
                strict=True,
            )
        ],
        dim=-1,
    )
    assert torch.equal(out, expected)
    layer.eval()
    assert torch.equal(layer(x), _config_layer_without_dropout(layer)(x))


def test_lora_linear_defaults_to_one_segment_over_the_whole_output() -> None:
    config = LoraLinear.Config(CHANNELS_IN)
    config.rank = RANK
    layer = config.make()
    assert layer.segments == [CHANNELS_IN]
    assert [adapter.lora_B.shape for adapter in layer.adapters] == [(CHANNELS_IN, RANK)]
    assert layer.bias is None
    assert layer.shard is None
    config = LoraLinear.Config(channels_out=CHANNELS_IN)
    config.rank = 1
    built = config.make()
    assert built.weight.shape == (CHANNELS_IN, CHANNELS_IN)
    assert built.scaling == config.alpha


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("rank", 0, "rank must be positive"),
        ("dropout", 1.0, "dropout must be in"),
        ("dropout", -0.1, "dropout must be in"),
        ("dropout", float("nan"), "dropout must be in"),
        ("segments", [3, 4], "do not sum to channels_out"),
    ],
)
def test_lora_linear_refuses_an_invalid_config(
    field: str,
    value: object,
    message: str,
) -> None:
    config = _config()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=message):
        config.make()


def test_lora_linear_fills_the_fused_projection_slots() -> None:
    attention = Attention.Config(CHANNELS_IN * 2, num_heads=2, num_heads_kv=1)
    attention.proj_qkv = LoraLinear.Config()
    attention.proj_qkv.segments = [CHANNELS_IN * 2, CHANNELS_IN, CHANNELS_IN]
    attention.proj_out = LoraLinear.Config()
    attention.split_qkv_projection = True
    built = attention.make()
    assert isinstance(built.proj_qkv, LoraLinear)
    assert built.proj_qkv.weight.shape == (CHANNELS_IN * 4, CHANNELS_IN * 2)
    x = torch.randn(4, 6, CHANNELS_IN * 2)
    q, k, v = built.split_qkv(x)
    assert (q.shape, k.shape, v.shape) == (
        (4, 6, 2, CHANNELS_IN),
        (4, 6, 1, CHANNELS_IN),
        (4, 6, 1, CHANNELS_IN),
    )
    ffn = SwiGLU.Config(CHANNELS_IN, channels_hidden=5)
    ffn.up_proj = LoraLinear.Config()
    ffn.up_proj.segments = [5, 5]
    ffn.down_proj = LoraLinear.Config()
    assert ffn.make()(x[..., :CHANNELS_IN]).shape == (4, 6, CHANNELS_IN)


def _config() -> LoraLinear.Config:
    config = LoraLinear.Config(CHANNELS_IN, sum(SEGMENTS))
    config.segments = list(SEGMENTS)
    config.rank = RANK
    config.alpha = ALPHA
    return config


def _layer() -> LoraLinear:
    """Return a layer whose B factors are nonzero, so every update reaches the output."""
    layer = _config().make()
    _randomize_b(layer)
    return layer


def _randomize_b(layer: LoraLinear) -> None:
    with torch.no_grad():
        for adapter in layer.adapters:
            adapter.lora_B.normal_()


def _config_layer_without_dropout(layer: LoraLinear) -> LoraLinear:
    """Return a dropout-free layer holding ``layer``'s parameters."""
    plain = _config().make()
    plain.load_state_dict(layer.state_dict())
    return plain


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
