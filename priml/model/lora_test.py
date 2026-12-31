"""Tests for the LoRA projection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import weakref

from torch import nn
from torch.nn import functional

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.linear import EnsembleLinear
from priml.model.lora import FrozenLora, Lora, LoraLinear, cast_base
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from priml.model.custom_types import DepthIndex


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


def test_lora_linear_draws_its_weight_for_its_depth() -> None:
    def by_depth(weight: torch.Tensor, *, depth_index: DepthIndex = ()) -> None:
        weight.fill_(sum(index * count for index, count in depth_index))

    config = _config()
    config.depth_index = ((3, 4), (1, 2))
    config.init_weight = by_depth
    assert torch.equal(config.make().weight, torch.full((8, CHANNELS_IN), 14.0))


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


def test_other_adapters_can_be_folded_in_for_a_layers_own() -> None:
    config = _config()
    config.frozen = [FrozenLora.Config(rank=4, alpha=1.0)]
    layer, other = config.make(), config.make()
    for module in (layer, other):
        _randomize_b(module)
    with torch.no_grad():
        for factor in layer.frozen.parameters():
            factor.normal_()
    adapters = list(other.adapters)
    folded = layer.merged_weight(adapters=adapters)
    assert not torch.equal(folded, layer.merged_weight())
    layer.adapters = other.adapters
    assert torch.equal(folded, layer.merged_weight())


def test_an_update_too_small_for_the_weights_precision_survives_in_a_wider_one() -> (
    None
):
    config = _config()
    layer = config.make()
    layer.weight = torch.nn.Parameter(
        torch.ones_like(layer.weight, dtype=torch.bfloat16),
    )
    with torch.no_grad():
        for adapter in layer.adapters:
            # An eighth of the step between one and the next number in bfloat16.
            adapter.lora_A.fill_(2**-5 / RANK)
            adapter.lora_B.fill_(2**-5 * RANK / ALPHA)
    assert torch.equal(layer.merged_weight(), layer.weight)
    merged = layer.merged_weight(dtype=torch.float32)
    assert merged.dtype == torch.float32
    torch.testing.assert_close(merged - 1, torch.full_like(merged, 2**-10))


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
    assert (built.in_features, built.out_features) == (CHANNELS_IN, CHANNELS_IN)
    # One part is an ensemble too: the output keeps the axis it was asked for.
    config.num_ensemble = 1
    config.rank = 0
    built = config.make()
    assert built.weight.shape == (1, CHANNELS_IN, CHANNELS_IN)
    assert built.scaling == 0


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("rank", -1, "rank must not be negative"),
        ("dropout", 1.0, "dropout must be in"),
        ("dropout", -0.1, "dropout must be in"),
        ("dropout", float("nan"), "dropout must be in"),
        ("segments", [3, 4], "do not sum to channels_out"),
        ("num_ensemble", 3, "num_ensemble=3 does not divide channels_out=8"),
        ("num_ensemble", 0, "num_ensemble=0 does not divide channels_out=8"),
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


@pytest.mark.parametrize("trained", [True, False])
def test_frozen_updates_come_before_the_trained_one_and_round_once(
    *,
    trained: bool,
) -> None:
    config = _config()
    config.dtype = torch.bfloat16
    if not trained:
        config.rank = 0
    config.frozen = [FrozenLora.Config(rank=4, alpha=1.0), FrozenLora.Config(rank=6)]
    layer = config.make()
    _randomize_b(layer)
    with torch.no_grad():
        for update in layer.frozen:
            for factor in update.parameters():
                factor.normal_()
    assert len(layer.adapters) == (len(SEGMENTS) if trained else 0)
    x = torch.randn(5, 6, CHANNELS_IN, dtype=torch.bfloat16)
    expected: list[torch.Tensor] = []
    for index, weight in enumerate(layer.weight.split(list(SEGMENTS))):
        total = functional.linear(x, weight)
        for update, scale in zip(layer.frozen, (1.0 / 4, 8.0 / 6), strict=True):
            factors = update.factors[index]
            low = functional.linear(x.float(), factors.frozen_A)
            total = total + functional.linear(low, factors.frozen_B) * scale
        if trained:
            adapter = layer.adapters[index]
            low = functional.linear(x.float(), adapter.lora_A)
            total = total + functional.linear(low, adapter.lora_B) * (ALPHA / RANK)
        expected.append(total.bfloat16())
    assert torch.equal(layer(x), torch.cat(expected, dim=-1))
    x = torch.eye(CHANNELS_IN)
    torch.testing.assert_close(
        layer.float()(x).mT,
        layer.merged_weight(),
        rtol=1e-5,
        atol=1e-5,
    )


def test_frozen_updates_start_at_nothing_and_are_not_trained() -> None:
    config = _config()
    config.frozen = [FrozenLora.Config(rank=4)]
    layer = config.make()
    plain = _config().make()
    plain.load_state_dict(
        {n: v for n, v in layer.state_dict().items() if "frozen" not in n},
    )
    x = torch.randn(5, 6, CHANNELS_IN)
    assert torch.equal(layer(x), plain(x))
    layer(x).sum().backward()
    for name, parameter in layer.named_parameters():
        assert (parameter.grad is None) == ("frozen" in name), name
    assert not any("lora_" in n for n, _ in layer.frozen.named_parameters())
    cast_base(layer, torch.bfloat16)
    assert {p.dtype for p in layer.frozen.parameters()} == {torch.float32}
    with pytest.raises(ValueError, match="rank must be positive"):
        FrozenLora.Config(rank=0, channels_in=CHANNELS_IN).make()


def test_a_frozen_update_may_have_rank_one() -> None:
    config = FrozenLora.Config(rank=1, channels_in=CHANNELS_IN, segments=[*SEGMENTS])
    assert config.make().delta().shape == (sum(SEGMENTS), CHANNELS_IN)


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


def test_an_ensemble_weight_computes_what_the_matrix_it_stacks_does() -> None:
    layer = _layer()
    config = _config()
    config.num_ensemble = 4
    stacked = config.make()
    assert stacked.weight.shape == (4, 2, CHANNELS_IN)
    state = layer.state_dict()
    state["weight"] = state["weight"].unflatten(0, (4, 2))
    stacked.load_state_dict(state)
    x = torch.randn(5, 6, CHANNELS_IN)
    assert torch.equal(stacked(x), layer(x).unflatten(-1, (4, 2)))
    merged = stacked.merged_weight()
    assert torch.equal(merged, layer.merged_weight().unflatten(0, (4, 2)))


def test_an_ensemble_weight_starts_as_ensemble_linear_does() -> None:
    config = _config()
    config.num_ensemble = 4
    config.init_weight = torch.nn.init.orthogonal_
    plain = EnsembleLinear.Config(CHANNELS_IN, 2, num_ensemble=4)
    plain.init_weight = torch.nn.init.orthogonal_
    weights: list[torch.Tensor] = []
    for layer in (config, plain):
        torch.manual_seed(0)
        weights.append(layer.make().weight)
    assert torch.equal(*weights)


def test_every_projection_of_an_attention_reads_the_adapters() -> None:
    config = Attention.Config(CHANNELS_IN * 2, num_heads=2)
    adapter = config.proj_qkv = LoraLinear.Config(rank=RANK)
    adapter.num_ensemble = 6
    adapter.segments = [CHANNELS_IN * 2] * 3
    attention = config.make()
    projection = attention.proj_qkv
    assert isinstance(projection, LoraLinear)
    _randomize_b(projection)
    x = torch.randn(4, 5, CHANNELS_IN * 2)
    q, k, v = projection(x).split([2, 2, 2], dim=-2)
    for split, whole in zip(attention.split_qkv(x), (q, k, v), strict=True):
        assert torch.equal(split, whole)
    assert torch.equal(attention.project_queries(x), q)
    for half, whole in zip(attention.project_memory(x), (k, v), strict=True):
        assert torch.equal(half, whole)
    out = attention(x)
    attention.split_qkv_projection = True
    assert torch.equal(attention(x), out)


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_a_base_is_cast_around_its_adapters(device: str) -> None:
    with torch.device(device):
        layer = _config().make()
    factors = [adapter.lora_A for adapter in layer.adapters]
    before = [factor.detach().clone() for factor in factors]
    assert cast_base(layer, torch.bfloat16) is layer
    assert layer.weight.dtype == torch.bfloat16
    for adapter, factor, value in zip(layer.adapters, factors, before, strict=True):
        assert adapter.lora_A is factor
        assert factor.dtype == torch.float32
        assert device == "meta" or torch.equal(factor, value)


def test_an_update_can_be_computed_in_bfloat16_over_float32_factors() -> None:
    config = _config()
    config.dtype = config.dtype_autocast = torch.bfloat16
    layer = config.make()
    _randomize_b(layer)
    x = torch.randn(5, 6, CHANNELS_IN, dtype=torch.bfloat16)
    out = layer(x)
    outputs: list[torch.Tensor] = []
    for weight, adapter in zip(
        layer.weight.split(SEGMENTS),
        layer.adapters,
        strict=True,
    ):
        low = x @ adapter.lora_A.to(torch.bfloat16).T
        update = low @ adapter.lora_B.to(torch.bfloat16).T
        outputs.append(x @ weight.T + update * (ALPHA / RANK))
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, torch.cat(outputs, dim=-1))
    out.sum().backward()
    for adapter in layer.adapters:
        for factor in (adapter.lora_A, adapter.lora_B):
            assert factor.dtype == torch.float32
            assert factor.grad is not None
            assert factor.grad.dtype == torch.float32
            assert factor.grad.any()


def test_a_frozen_update_can_be_computed_in_bfloat16_over_float32_factors() -> None:
    config = _config()
    config.rank = 0
    config.dtype = torch.bfloat16
    update = FrozenLora.Config(rank=4, alpha=1.0)
    update.dtype_autocast = torch.bfloat16
    config.frozen = [update]
    layer = config.make()
    with torch.no_grad():
        for factor in layer.frozen.parameters():
            factor.normal_()
            assert factor.dtype == torch.float32
    x = torch.randn(5, 6, CHANNELS_IN, dtype=torch.bfloat16)
    outputs: list[torch.Tensor] = []
    for weight, factors in zip(
        layer.weight.split(SEGMENTS),
        layer.frozen[0].factors,
        strict=True,
    ):
        low = x @ factors.frozen_A.to(torch.bfloat16).T
        outputs.append(x @ weight.T + low @ factors.frozen_B.to(torch.bfloat16).T / 4)
    assert torch.equal(layer(x), torch.cat(outputs, dim=-1))


def _config() -> LoraLinear.Config:
    config = LoraLinear.Config(CHANNELS_IN, sum(SEGMENTS))
    config.segments = list(SEGMENTS)
    config.rank = RANK
    config.alpha = ALPHA
    return config


def test_lora_adapts_the_layers_whose_whole_names_match() -> None:
    model = _two_layers()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    lora = Lora.Config(rank=RANK, alpha=ALPHA)
    lora.match = [r"blocks\.\d\.attn\.proj_\w+", r"blocks\.1\.ffn\.(up|down)_proj"]
    assert lora.make()(model) == [
        "blocks.0.attn.proj_qkv",
        "blocks.0.attn.proj_out",
        "blocks.1.attn.proj_qkv",
        "blocks.1.attn.proj_out",
        "blocks.1.ffn.up_proj",
        "blocks.1.ffn.down_proj",
    ]
    layers = {n: m for n, m in model.named_modules() if isinstance(m, LoraLinear)}
    # `q`, k and v apart, then gate and up: one adapter for each matrix a weight stacks.
    assert layers["blocks.0.attn.proj_qkv"].segments == [24, 12, 12]
    assert layers["blocks.1.ffn.up_proj"].segments == [10, 10]
    assert layers["blocks.1.ffn.down_proj"].segments == [12]
    assert {m.scaling for m in layers.values()} == {ALPHA / RANK}
    # A checkpoint's names and shapes, and the weights, stay as they were.
    after = {n: p for n, p in model.named_parameters() if ".adapters." not in n}
    assert after.keys() == before.keys()
    assert layers["blocks.0.attn.proj_qkv"](torch.ones(2, 12)).shape == (2, 8, 6)
    for name, value in after.items():
        assert torch.equal(value, before[name]), name


def test_an_adapted_model_computes_what_it_did_until_its_adapters_train() -> None:
    model = _two_layers()
    x = torch.randn(2, 3, 12)
    expected = model(x)
    lora = Lora.Config(rank=RANK, match=[r"blocks\.\d\.(attn|ffn)\.\w+"])
    names = lora.make()(model)
    torch.testing.assert_close(model(x), expected)
    model(x).square().sum().backward()
    for name in names:
        layer = model.get_submodule(name)
        assert isinstance(layer, LoraLinear)
        for adapter in layer.adapters:
            # A zero B passes A no gradient yet.
            assert adapter.lora_A.any()
            assert adapter.lora_B.grad is not None
            assert adapter.lora_B.grad.any(), name


def test_lora_casts_an_adapted_weight_and_keeps_its_adapters_precise() -> None:
    model = _two_layers()
    lora = Lora.Config(rank=RANK, dropout=0.25, dtype=torch.bfloat16)
    lora.dtype_autocast = torch.float16
    lora.match = [r"blocks\.0\.ffn\.down_proj"]
    weight = model.get_parameter("blocks.0.ffn.down_proj.weight")
    weight.requires_grad_(False)
    lora.make()(model)
    layer = model.get_submodule("blocks.0.ffn.down_proj")
    assert isinstance(layer, LoraLinear)
    assert torch.equal(layer.weight, weight.bfloat16())
    assert not layer.weight.requires_grad
    (adapter,) = layer.adapters
    assert (adapter.dropout, adapter.dtype_autocast) == (0.25, torch.float16)
    assert all(p.dtype == torch.float32 for p in adapter.parameters())
    assert all(p.requires_grad for p in adapter.parameters())


def test_lora_frees_each_weight_before_it_casts_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _two_layers()
    weights = [
        weakref.ref(module.weight)
        for module in model.modules()
        if isinstance(module, (nn.Linear, EnsembleLinear))
    ]
    alive: list[int] = []
    adapt = Lora._adapted

    def counted(self: Lora, linear: nn.Linear | EnsembleLinear) -> LoraLinear:
        alive.append(sum(weight() is not None for weight in weights))
        return adapt(self, linear)

    monkeypatch.setattr(Lora, "_adapted", counted)
    lora = Lora.Config(rank=RANK, dtype=torch.bfloat16)
    lora.match = [r"blocks\.\d\.(attn|ffn)\.\w+"]
    lora.make()(model)
    assert alive == [8, 7, 6, 5, 4, 3, 2, 1]


def test_lora_adapts_a_layer_of_torchs_own_as_one_matrix() -> None:
    model = nn.Sequential(nn.Linear(3, 4, bias=False))
    assert Lora.Config(match=[r"\d"]).make()(model) == ["0"]
    (layer,) = model
    assert isinstance(layer, LoraLinear)
    assert layer.segments == [4]


def test_lora_refuses_what_it_would_silently_leave_out() -> None:
    lora = Lora.Config(match=[r"blocks\.\d\.attn\.proj_\w+", r"attn\.proj_out"])
    # The second names no whole path: a typo would otherwise train less.
    with pytest.raises(ValueError, match=r"match no linear layer: \['attn"):
        lora.make()(_two_layers())
    biased = nn.Sequential(nn.Linear(3, 4))
    with pytest.raises(ValueError, match=r"^0 has a bias, which LoraLinear lacks\.$"):
        Lora.Config(match=[r"\d"]).make()(biased)
    with pytest.raises(ValueError, match=r"rank must be positive; got 0\."):
        Lora.Config(rank=0).make()
    Lora.Config(rank=1).make()


def _two_layers() -> Transformer:
    """Return a stack of two blocks of attention and a split SwiGLU, 12 wide."""
    config = Transformer.Config()
    config.channels_in, config.num_layers = 12, 2
    block = TransformerBlock.Config()
    block.attn = Attention.Config(num_heads=4, num_heads_kv=2, channels_head=6)
    ffn = block.ffn = SwiGLU.Config(channels_hidden=10, split_gate_projection=True)
    ffn.init_weight_out = nn.init.normal_
    config.block = block
    return config.make()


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
