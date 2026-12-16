"""Tests for value-residual attention."""

from __future__ import annotations

from torch import nn

import pytest
import torch

from priml.cost import cost
from priml.model.attention.value_residual import (
    ValueResidualAttention,
    _rotate_half,
    blend_values,
)
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.testing.devices import assert_forward_placed


def _factors(tokens: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    # ValueResidualAttention.forward broadcasts rotary factors over batch and heads.
    return torch.ones(1, tokens, 1, width // 2), torch.zeros(1, tokens, 1, width // 2)


def _config(channels_in: int, num_heads: int) -> ValueResidualAttention.Config:
    config = ValueResidualAttention.Config()
    config.channels_in = channels_in
    config.num_heads = num_heads
    return config


def test_blend_values_and_rotate_half() -> None:
    values = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    first = torch.zeros_like(values)
    assert torch.equal(blend_values(values, first, torch.tensor(0.25)), values * 0.75)
    assert torch.equal(_rotate_half(values), torch.tensor([[[-2.0, 1.0, -4.0, 3.0]]]))


@pytest.mark.parametrize("reference_rope", [False, True])
def test_value_residual_attention_traces_and_places(reference_rope: bool) -> None:
    config = _config(16, 2)
    config.reference_rope = reference_rope
    module = config.make()
    x, v1 = torch.randn(5, 3, 16), torch.randn(5, 2, 3, 8)
    factors = _factors(3, 8)

    assert cost(config, x, keywords={"rope_factors": factors, "v1": v1}).params == sum(
        p.numel() for p in module.parameters()
    )

    def run(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        assert isinstance(module, ValueResidualAttention)
        return module(inputs[0], (inputs[1], inputs[2]), inputs[3])[0]

    assert_forward_placed(module, (x, *factors, v1), run)


def test_value_residual_attention_forward_variants() -> None:
    attention = _config(8, 2).make()
    x = torch.randn(3, 5, 8)
    rope = _factors(5, 4)
    output, raw = attention(x, rope, None)
    assert output.shape == x.shape
    assert raw.shape == (3, 2, 5, 4)
    reference = torch.randn_like(raw)
    mixed, mixed_raw = attention(x, rope, reference)
    assert torch.equal(mixed_raw, raw)
    assert not torch.equal(mixed, output)
    config = _config(8, 2)
    config.norm_qk = None
    config.value_residual = False
    config.reference_rope = True
    no_norm_output, _ = config.make()(x, rope, None)
    assert no_norm_output.shape == x.shape


def test_reference_and_fused_rotary_paths_agree_on_a_real_rotation() -> None:
    """Identity factors cannot tell the paths apart; angles of 0.3 * position can."""
    angles = 0.3 * torch.arange(5.0)[None, :, None, None] * torch.tensor([1.0, 0.5])
    rope = (angles.cos(), angles.sin())
    x = torch.randn(3, 5, 8, dtype=torch.float64)
    torch.manual_seed(0)
    fused = _config(8, 2).make().double()
    torch.manual_seed(0)
    reference_config = _config(8, 2)
    reference_config.reference_rope = True
    reference = reference_config.make().double()
    plain, _ = fused(x, _factors(5, 4), None)
    rotated, _ = fused(x, rope, None)
    assert not torch.allclose(rotated, plain)
    torch.testing.assert_close(reference(x, rope, None)[0], rotated)


def test_the_layers_draw_and_register_as_reg_does() -> None:
    """Same seed, same bits as REG's raw ``nn.Linear``/``nn.RMSNorm`` stack."""
    torch.manual_seed(3)
    expected = nn.ModuleDict(
        {
            "qkv": nn.Linear(12, 36),
            "q_norm": nn.RMSNorm(4),
            "k_norm": nn.RMSNorm(4),
            "proj": nn.Linear(12, 12),
        },
    )
    after = torch.rand(5)
    torch.manual_seed(3)
    attention = _config(12, 3).make()
    assert torch.equal(torch.rand(5), after)
    assert [name for name, _ in attention.named_children()] == list(expected)
    ours = attention.state_dict()
    assert list(ours) == ["v1_lambda", *expected.state_dict()]
    for key, value in expected.state_dict().items():
        assert torch.equal(ours[key], value), key
    assert isinstance(attention.qkv, Linear)
    assert isinstance(attention.q_norm, RMSNorm)
    assert attention.q_norm.eps is None


def test_value_residual_rejects_nondivisible_heads() -> None:
    with pytest.raises(
        ValueError,
        match=r"^channels_in must be divisible by num_heads$",
    ):
        _config(8, 3).make()


def test_init_builds_a_query_and_a_key_norm_when_enabled() -> None:
    attention = _config(12, 3).make()

    assert isinstance(attention.q_norm, RMSNorm)
    assert isinstance(attention.k_norm, RMSNorm)
    assert attention.q_norm is not attention.k_norm


def test_init_uses_identity_for_both_norms_when_disabled() -> None:
    config = _config(12, 3)
    config.norm_qk = None
    attention = config.make()

    assert isinstance(attention.q_norm, torch.nn.Identity)
    assert isinstance(attention.k_norm, torch.nn.Identity)


def test_init_configures_reference_rope_and_value_residual_parameter() -> None:
    enabled_config = _config(12, 3)
    enabled_config.reference_rope = True
    enabled = enabled_config.make()
    disabled_config = _config(12, 3)
    disabled_config.value_residual = False
    disabled = disabled_config.make()

    assert enabled.reference_rope is True
    assert enabled.v1_lambda is not None
    assert torch.equal(enabled.v1_lambda.detach(), torch.tensor(0.5))
    assert disabled.reference_rope is False
    assert disabled.v1_lambda is None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
