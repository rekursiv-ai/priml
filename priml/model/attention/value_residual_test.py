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
from priml.testing.devices import assert_forward_placed


def _factors(tokens: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    # ValueResidualAttention.forward broadcasts rotary factors over batch and heads.
    return torch.ones(1, tokens, 1, width // 2), torch.zeros(1, tokens, 1, width // 2)


def test_blend_values_and_rotate_half() -> None:
    values = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    first = torch.zeros_like(values)
    assert torch.equal(blend_values(values, first, torch.tensor(0.25)), values * 0.75)
    assert torch.equal(_rotate_half(values), torch.tensor([[[-2.0, 1.0, -4.0, 3.0]]]))


@pytest.mark.parametrize("reference_rope", [False, True])
def test_value_residual_attention_traces_and_places(reference_rope: bool) -> None:
    config = ValueResidualAttention.Config()
    config.channels = 16
    config.heads = 2
    config.reference_rope = reference_rope
    module = config.make()
    x, v1 = torch.randn(5, 3, 16), torch.randn(5, 2, 3, 8)
    factors = _factors(3, 8)

    traced = cost(config, x, keywords={"rope_factors": factors, "v1": v1})
    assert traced.params == sum(p.numel() for p in module.parameters())

    def run(module: nn.Module, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        assert isinstance(module, ValueResidualAttention)
        return module(inputs[0], (inputs[1], inputs[2]), inputs[3])[0]

    assert_forward_placed(module, (x, *factors, v1), run)


def test_value_residual_attention_forward_variants() -> None:
    config = ValueResidualAttention.Config(channels=8, heads=2)
    attention = config.make()
    x = torch.randn(2, 3, 8)
    rope = _factors(3, 4)
    output, raw = attention(x, rope, None)
    assert output.shape == x.shape
    assert raw.shape == (2, 2, 3, 4)
    reference = torch.randn_like(raw)
    mixed, _ = attention(x, rope, reference)
    assert mixed.shape == x.shape
    no_norm = ValueResidualAttention.Config(
        channels=8,
        heads=2,
        qk_norm=False,
        value_residual=False,
        reference_rope=True,
    ).make()
    no_norm_output, _ = no_norm(x, rope, None)
    assert no_norm_output.shape == x.shape


def test_value_residual_rejects_nondivisible_heads() -> None:
    with pytest.raises(ValueError, match=r"^channels must be divisible by heads$"):
        ValueResidualAttention.Config(channels=8, heads=3).make()


def test_init_builds_both_query_and_key_norms_when_enabled() -> None:
    attention = ValueResidualAttention.Config(channels=12, heads=3).make()

    assert isinstance(attention.q_norm, torch.nn.RMSNorm)
    assert isinstance(attention.k_norm, torch.nn.RMSNorm)


def test_init_uses_identity_for_both_norms_when_disabled() -> None:
    attention = ValueResidualAttention.Config(
        channels=12,
        heads=3,
        qk_norm=False,
    ).make()

    assert isinstance(attention.q_norm, torch.nn.Identity)
    assert isinstance(attention.k_norm, torch.nn.Identity)


def test_init_configures_reference_rope_and_value_residual_parameter() -> None:
    enabled = ValueResidualAttention.Config(
        channels=12,
        heads=3,
        reference_rope=True,
    ).make()
    disabled = ValueResidualAttention.Config(
        channels=12,
        heads=3,
        value_residual=False,
    ).make()

    assert enabled.reference_rope is True
    assert enabled.v1_lambda is not None
    assert torch.equal(enabled.v1_lambda.detach(), torch.tensor(0.5))
    assert disabled.reference_rope is False
    assert disabled.v1_lambda is None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
