"""Tests for norm module."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

from configgle import Fig, Makeable
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.custom_types import ChannelsInOutConfig
from priml.model.norm import (
    BatchNorm,
    BatchNorm2d,
    BatchRenorm,
    CenteredRMSNorm,
    CenteredRMSNormGated,
    CompiledCenteredRMSNorm,
    GroupedCenteredRMSNorm,
    GroupNorm,
    GroupNorm2d,
    LayerNorm,
    LayerNorm2d,
    RMSNorm,
    RMSNormGated,
)
from priml.testing.bfb import assert_bfb_against_golden, fill_parameters
from priml.testing.golden import assert_pprint_golden


def _config_id(value: object) -> str | None:
    return type(value).__qualname__ if isinstance(value, Fig) else None


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize("affine", [False, True])
def test_channel_norm_preserves_exact_nchw_permutation_and_complete_gradients(
    affine: bool,
) -> None:
    config = LayerNorm2d.Config(channels_in=3, dtype=torch.float64)
    assert config.eps == 1e-6
    assert config.elementwise_affine
    config.elementwise_affine = affine
    native = config.make()
    expected = torch.nn.LayerNorm(
        3,
        eps=1e-6,
        elementwise_affine=affine,
        dtype=torch.float64,
    )
    assert list(native.state_dict()) == list(expected.state_dict())
    before = torch.get_rng_state()
    native.reset_parameters()
    assert torch.equal(torch.get_rng_state(), before)
    value = torch.arange(2 * 3 * 4 * 5, dtype=torch.float64).reshape(2, 3, 4, 5) / 31
    left, right = value.clone().requires_grad_(), value.clone().requires_grad_()
    got = native(left, ignored=True)
    want = expected(right.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    assert got.dtype == want.dtype
    assert torch.equal(got, want)
    got.square().sum().backward()
    want.square().sum().backward()
    assert left.grad is not None
    assert right.grad is not None
    assert torch.equal(left.grad, right.grad)
    for first, second in zip(native.parameters(), expected.parameters(), strict=True):
        assert first.grad is not None
        assert second.grad is not None
        assert torch.equal(first.grad, second.grad)
    assert config.finalized().output_grid((4, 5)) == (4, 5)
    assert cost(config, value.clone().requires_grad_()).params == (
        3 + 3 if affine else 0
    )


def test_rmsnorm():
    cfg = RMSNorm.Config(64)
    m = cfg.make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)
    assert cfg.channels_in == 64


def test_upcast_rms_norm_traces_and_stays_on_its_input_device() -> None:
    config = RMSNorm.Config()
    config.dtype_autocast = torch.float32
    config.channels_in = 3
    inputs = torch.randn(2, 4, 3, requires_grad=True)
    module = config.make()
    assert cost(config, inputs).params == sum(p.numel() for p in module.parameters())


def test_unweighted_upcast_norm_keeps_dtype_and_dtype_default_epsilon() -> None:
    config = RMSNorm.Config()
    config.dtype_autocast = torch.float32
    config.channels_in = 5
    config.eps = None
    value = torch.ones(2, 3, 5, dtype=torch.float16)
    actual = config.make()(value)
    assert actual.dtype == torch.float16
    expected = torch.rsqrt(torch.tensor(1 + torch.finfo(torch.float16).eps)).half()
    assert torch.equal(actual, expected.expand_as(value))


@pytest.mark.parametrize("affine", argvalues=[False, True])
def test_upcast_norm_rejects_an_incorrect_normalized_width(affine: bool) -> None:
    config = RMSNorm.Config()
    config.dtype_autocast = torch.float32
    config.channels_in = 5
    config.elementwise_affine = affine
    with pytest.raises(RuntimeError, match="normalized_shape"):
        config.make()(torch.ones(2, 3, 7))


def test_upcast_rms_norm_matches_the_formula_in_float32() -> None:
    eps = 0.1
    config = RMSNorm.Config(5, elementwise_affine=True, eps=eps)
    config.dtype_autocast = torch.float32
    norm = config.make()
    fill_parameters(norm)
    assert isinstance(norm.weight, nn.Parameter)
    x = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(4))
    x64 = x.double()
    expected = (
        norm.weight.double() * x64 / (x64.square().mean(-1, keepdim=True) + eps) ** 0.5
    )
    # A float32 module against a float64 identity: float32's default tolerances.
    torch.testing.assert_close(norm(x), expected.float())


def test_upcast_rms_norm_rounds_to_the_input_dtype_before_the_weight() -> None:
    config = RMSNorm.Config(5, elementwise_affine=True)
    config.dtype_autocast = torch.float32
    norm = config.make()
    x = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(5))
    out = norm(x.bfloat16())
    # The weight is one, so the output is the bf16-rounded normalized input.
    assert out.dtype == torch.float32
    assert torch.equal(out, out.bfloat16().float())
    x64 = x.bfloat16().double()
    expected = x64 / (x64.square().mean(-1, keepdim=True) + 1e-6) ** 0.5
    # bf16 output against a float64 identity: bf16's default tolerances.
    torch.testing.assert_close(out.bfloat16(), expected.bfloat16())


@pytest.mark.parametrize("affine", [False, True])
def test_rmsnorm_returns_its_inputs_dtype_from_a_float32_kernel(
    monkeypatch: pytest.MonkeyPatch,
    *,
    affine: bool,
) -> None:
    """CUDA autocast's rms_norm returns float32 for a bfloat16 input (torch 2.15).

    CPU autocast keeps the input's dtype, so the kernel stands in for CUDA's.
    """
    kernel = torch.nn.functional.rms_norm

    def float32_kernel(
        x: torch.Tensor,
        shape: tuple[int, ...],
        weight: torch.Tensor | None,
        eps: float | None,
    ) -> torch.Tensor:
        return kernel(x.float(), shape, weight, eps)

    monkeypatch.setattr(torch.nn.functional, "rms_norm", float32_kernel)
    norm = RMSNorm.Config(3, elementwise_affine=affine).make()
    x = torch.arange(2 * 3, dtype=torch.bfloat16).reshape(2, 3) / 5 - 0.5
    out = norm(x)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out, kernel(x.float(), (3,), norm.weight, 1e-6).bfloat16())


def test_layernorm():
    cfg = LayerNorm.Config(64)
    m = cfg.make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)
    assert cfg.channels_in == 64


def test_batchnorm():
    cfg = BatchNorm.Config(64)
    m = cfg.make()
    m.train()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)
    assert cfg.channels_in == 64


def test_groupnorm():
    cfg = GroupNorm.Config(64, num_groups=4)
    m = cfg.make()
    x = torch.randn(2, 8, 64)
    assert m(x).shape == (2, 8, 64)
    assert cfg.channels_in == 64


def test_batchnorm2d():
    cfg = BatchNorm2d.Config(64)
    m = cfg.make()
    m.train()
    x = torch.randn(2, 64, 8, 9)
    assert m(x).shape == (2, 64, 8, 9)
    assert cfg.channels_in == 64


def test_groupnorm2d():
    cfg = GroupNorm2d.Config(64, num_groups=4)
    m = cfg.make()
    x = torch.randn(2, 64, 8, 9)
    assert m(x).shape == (2, 64, 8, 9)
    assert cfg.channels_in == 64


def test_groupnorm2d_eval_matches_train():
    """Batch-independent: no running stats, train/eval outputs identical."""
    m = GroupNorm2d.Config(8, num_groups=2).make()
    x = torch.randn(3, 8, 4, 5)
    m.train()
    out_train = m(x)
    m.eval()
    out_eval = m(x)
    assert torch.allclose(out_train, out_eval)


def test_norm_forward_accepts_messages_and_rejects_positional_extras():
    m = RMSNorm.Config(64).make()
    x = torch.randn(2, 8, 64)
    assert m(x, key="val").shape == (2, 8, 64)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_centered_rmsnorm():
    m = CenteredRMSNorm.Config(64).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)
    assert torch.allclose(m.weight, torch.zeros(64))


def test_centered_rmsnorm_identity_at_init():
    """At init (weight=0), CenteredRMSNorm ≈ plain RMSNorm."""
    m = CenteredRMSNorm.Config(32).make()
    x = torch.randn(4, 16, 32)
    out = m(x)
    x_f32 = x.float()
    expected = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(out.float(), expected, atol=1e-5)


def test_centered_rmsnorm_preserves_the_spatial_grid() -> None:
    assert CenteredRMSNorm.Config(4).output_grid((2, 3)) == (2, 3)


def test_centered_rmsnorm_reset_parameters_restores_zero_scale() -> None:
    layer = CenteredRMSNorm.Config(4).make()
    nn.init.constant_(layer.weight, 2.0)
    layer.reset_parameters()
    assert torch.equal(layer.weight, torch.zeros(4))


def test_centered_rmsnorm_accepts_messages_and_rejects_positional_extras():
    m = CenteredRMSNorm.Config(32).make()
    x = torch.randn(2, 8, 32)
    assert m(x, key="val").shape == (2, 8, 32)
    with pytest.raises(TypeError):
        cast(Callable[..., object], m)(x, "extra")


def test_gated_centered_norm_is_the_centered_norm_times_the_float32_silu_gate() -> None:
    gated = CenteredRMSNormGated.Config(channels_in=3).make()
    plain = CenteredRMSNorm.Config(channels_in=3).make()
    assert list(gated.state_dict()) == list(plain.state_dict()) == ["weight"]
    nn.init.normal_(gated.weight)
    plain.load_state_dict(gated.state_dict())
    x = torch.randn(2, 3, dtype=torch.bfloat16)
    gate = torch.randn(2, 3, dtype=torch.bfloat16)
    expected = plain(x) * nn.functional.silu(gate.float()).type_as(x)
    assert torch.equal(gated(x, gate=gate), expected)
    with pytest.raises(TypeError, match=r"^gate must be a Tensor\.$"):
        gated(x)


def test_gated_norm_scales_the_normalized_input_by_the_silu_gate() -> None:
    norm = RMSNormGated.Config(channels_in=3).make()
    nn.init.normal_(norm.weight)
    x, gate = torch.randn(2, 3), torch.randn(2, 3)
    expected = norm.weight * x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x, gate=gate), expected * nn.functional.silu(gate))
    with pytest.raises(TypeError, match="gate"):
        cast(Callable[..., object], norm)(x)
    norm.reset_parameters()
    assert torch.equal(norm.weight, torch.ones(3))


def test_gated_qwen_norm_gates_with_its_activation() -> None:
    """Qwen4 gates with a sigmoid where Qwen3.5 gates with SiLU."""
    config = RMSNormGated.Config(channels_in=3)
    config.activation = torch.sigmoid
    norm = config.make()
    x, gate = torch.randn(2, 3), torch.randn(2, 3)
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(norm(x, gate=gate), expected * torch.sigmoid(gate))


@pytest.mark.parametrize("eps", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_gated_norm_rejects_nonpositive_or_nonfinite_eps(eps: float) -> None:
    config = RMSNormGated.Config(channels_in=3)
    config.eps = eps
    with pytest.raises(ValueError, match=r"^eps must be finite and positive\.$"):
        config.make()


def test_gated_norm_traces_and_places() -> None:
    config = RMSNormGated.Config(channels_in=8)
    x, gate = torch.randn(3, 8), torch.randn(3, 8)
    assert cost(config, x, keywords={"gate": gate}).params == 8


def test_groupnorm_arbitrary_leading_dims():
    m = GroupNorm.Config(64, num_groups=4).make()
    x = torch.randn(2, 3, 8, 64)
    out = m(x)
    ref = m(x.reshape(-1, 8, 64)).reshape_as(x)
    assert out.shape == x.shape
    assert torch.allclose(out, ref)


def _norm(**overrides: float) -> BatchRenorm:
    config = BatchRenorm.Config()
    config.channels_in = 4
    config.warmup_steps = 2
    for name, value in overrides.items():
        setattr(config, name, value)
    return config.make()


def test_batch_renorm_reset_parameters_restores_the_identity_transform() -> None:
    """Reset restores the affine AND the running estimates it normalizes by.

    The buffers are part of the layer's learned state, so a reset that left them
    warm would reinitialize into another run's statistics.
    """
    layer = _norm()
    layer.train()
    layer(torch.randn(32, 4) * 3.0 + 5.0)
    nn.init.constant_(layer.weight, 7.0)
    nn.init.constant_(layer.bias, 7.0)

    layer.reset_parameters()

    assert torch.equal(layer.weight, torch.ones(4))
    assert torch.equal(layer.bias, torch.zeros(4))
    assert torch.equal(layer.running_mean, torch.zeros(4))
    assert torch.equal(layer.running_var, torch.ones(4))
    assert int(layer.steps) == 0


@torch.no_grad()
def test_it_standardizes_the_last_axis() -> None:
    layer = _norm(warmup_steps=1_000)
    layer.train()
    torch.manual_seed(0)
    output = layer(torch.randn(256, 4) * 3.0 + 5.0)
    assert float(output.mean().abs()) < 1e-4
    assert float(output.std()) == pytest.approx(1.0, abs=1e-2)


def test_before_warmup_it_is_plain_batch_normalization() -> None:
    """The correction is measured against the running statistics.

    Applying it before those mean anything would correct toward noise, so the
    warmup exists and this pins that it is honored.
    """
    layer = _norm(warmup_steps=1_000)
    layer.train()
    torch.manual_seed(1)
    batch = torch.randn(64, 4)
    output = layer(batch)
    expected = (batch - batch.mean(0)) / (batch.var(0, unbiased=False) + 1e-3).sqrt()
    assert torch.allclose(output, expected, atol=1e-5)


def test_after_warmup_the_correction_engages() -> None:
    warm = _norm(warmup_steps=0)
    cold = _norm(warmup_steps=1_000)
    warm.train()
    cold.train()
    torch.manual_seed(2)
    batch = torch.randn(64, 4) * 4.0 + 2.0
    assert not torch.allclose(warm(batch), cold(batch), atol=1e-3)


def test_warm_correction_clips_both_ratio_bounds_and_signed_drift_exactly() -> None:
    config = BatchRenorm.Config(channels_in=6, warmup_steps=0, eps=0.125)
    config.max_ratio = 3.0
    config.max_drift = 1.75
    layer = config.make().double()
    with torch.no_grad():
        layer.running_mean.copy_(torch.tensor([0.5, 2.0, -1.0, 3.0, 0.125, -3.0]))
        layer.running_var.copy_(torch.tensor([1.0, 4.0, 9.0, 16.0, 25.0, 36.0]))
    mean = torch.tensor(
        [2.0, -3.0, 100.0, -100.0, 0.5, 10.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    variance = torch.tensor(
        [0.01, 0.01, 10_000.0, 10_000.0, 16.0, 49.0],
        dtype=torch.float64,
        requires_grad=True,
    )
    deviation = (variance + 0.125).sqrt()
    running_deviation = (layer.running_var + 0.125).sqrt()
    ratio = (deviation / running_deviation).detach().clamp(1 / 3, 3)
    drift = (
        ((mean - layer.running_mean) / running_deviation).detach().clamp(-1.75, 1.75)
    )
    expected = mean - drift * deviation / ratio, variance / ratio.square()
    actual = layer._corrected(mean, variance)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    actual_grad = torch.autograd.grad(
        actual[0].sum() + actual[1].sum(),
        (mean, variance),
        retain_graph=True,
    )
    expected_grad = torch.autograd.grad(
        expected[0].sum() + expected[1].sum(),
        (mean, variance),
    )
    for got, want in zip(actual_grad, expected_grad, strict=True):
        assert torch.equal(got, want)


def test_the_correction_is_bounded() -> None:
    layer = _norm(warmup_steps=0, max_ratio=1.0, max_drift=0.0)
    layer.train()
    torch.manual_seed(3)
    batch = torch.randn(64, 4) * 50.0
    expected = (batch - batch.mean(0)) / (batch.var(0, unbiased=False) + 1e-3).sqrt()
    assert torch.allclose(layer(batch), expected, atol=1e-5)


def test_evaluation_uses_the_running_statistics() -> None:
    layer = _norm()
    layer.train()
    torch.manual_seed(4)
    for _ in range(5):
        layer(torch.randn(64, 4))

    layer.eval()
    probe = torch.randn(8, 4)
    alone = layer(probe)
    crowded = layer(torch.cat([probe, torch.randn(64, 4) * 10.0]))[:8]
    assert torch.allclose(alone, crowded)


def test_the_running_statistics_track_the_data() -> None:
    layer = _norm()
    layer.train()
    torch.manual_seed(5)
    for _ in range(200):
        layer(torch.randn(64, 4) + 3.0)
    assert float(layer.running_mean.mean()) > 0.1


def test_the_statistics_are_buffers_not_parameters() -> None:
    layer = _norm()
    names = {name for name, _ in layer.named_parameters()}
    assert names == {"weight", "bias"}
    assert "running_mean" in dict(layer.named_buffers())


def test_the_correction_carries_no_gradient() -> None:
    """Detached by design: it is a correction, not a path to learn along.

    Left attached, a stale running estimate would inject gradients into every
    upstream layer.
    """
    layer = _norm(warmup_steps=0)
    layer.train()
    torch.manual_seed(6)
    for _ in range(3):
        layer(torch.randn(32, 4))

    batch = torch.randn(32, 4, requires_grad=True)
    layer(batch).sum().backward()
    assert batch.grad is not None
    assert bool(torch.isfinite(batch.grad).all())


def test_a_checkpoint_round_trips_the_statistics() -> None:
    layer = _norm()
    layer.train()
    torch.manual_seed(7)
    for _ in range(4):
        layer(torch.randn(32, 4))

    restored = _norm()
    restored.load_state_dict(layer.state_dict())
    assert torch.equal(restored.running_mean, layer.running_mean)
    assert int(restored.steps) == int(layer.steps)


def test_a_constant_feature_stays_finite() -> None:
    layer = _norm()
    layer.train()
    assert bool(torch.isfinite(layer(torch.ones(16, 4))).all())


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("channels_in", 0, "^channels_in must be positive$"),
        ("max_ratio", 0.5, "^max_ratio must be at least one$"),
        ("max_drift", -1.0, "^max_drift must be non-negative$"),
        ("momentum", 1.0, r"^momentum must be in \[0, 1\)$"),
    ],
)
def test_an_invalid_setting_is_refused(field: str, value: float, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _norm(**{field: value})


def test_batch_renorm_accepts_the_positive_width_and_zero_momentum_boundaries() -> None:
    layer = BatchRenorm.Config(channels_in=1, momentum=0.0).make()
    assert layer.config.channels_in == 1
    assert layer.config.momentum == 0.0


@pytest.mark.parametrize(
    "config_type",
    [
        RMSNorm.Config,
        LayerNorm.Config,
        BatchNorm.Config,
        BatchNorm2d.Config,
        GroupNorm2d.Config,
        GroupNorm.Config,
    ],
)
def test_norm_builds_its_scale_at_the_configured_eps_device_and_dtype(
    config_type: type[
        RMSNorm.Config
        | LayerNorm.Config
        | BatchNorm.Config
        | BatchNorm2d.Config
        | GroupNorm2d.Config
        | GroupNorm.Config
    ],
) -> None:
    config = config_type()
    config.channels_in = 8
    config.eps = 0.25
    config.elementwise_affine = True
    config.device = "meta"
    config.dtype = torch.float64
    module = config.make()
    assert module.eps == 0.25
    assert module.weight is not None
    assert module.weight.shape == (8,)
    assert module.weight.device == torch.device("meta")
    assert module.weight.dtype == torch.float64


def test_rms_norm_records_whether_it_owns_a_scale() -> None:
    config = RMSNorm.Config()
    config.channels_in = 4
    assert config.make().elementwise_affine is False
    config.elementwise_affine = True
    assert config.make().elementwise_affine is True


@pytest.mark.parametrize("config_type", [BatchNorm.Config, BatchNorm2d.Config])
def test_batch_norm_running_mean_moves_by_the_configured_momentum(
    config_type: type[BatchNorm.Config | BatchNorm2d.Config],
) -> None:
    config = config_type()
    config.channels_in = 4
    config.momentum = 0.75
    module = config.make()
    assert module.running_mean is not None
    batch = torch.arange(3 * 4 * 2 * 5, dtype=torch.float32).reshape(3, 4, 2, 5)
    if isinstance(module, BatchNorm):
        batch = batch.movedim(1, -1)
        mean = batch.mean(dim=(0, 1, 2))
    else:
        mean = batch.mean(dim=(0, 2, 3))
    module(batch)
    torch.testing.assert_close(module.running_mean, 0.75 * mean)


@pytest.mark.parametrize(
    "config",
    [
        RMSNorm.Config(),
        CenteredRMSNorm.Config(),
        LayerNorm.Config(),
        BatchNorm.Config(),
        BatchRenorm.Config(),
        BatchNorm2d.Config(),
        GroupNorm2d.Config(),
        GroupNorm.Config(),
    ],
    ids=_config_id,
)
def test_norm_infers_the_missing_width_and_rejects_unequal_widths(
    config: Fig[nn.Module],
) -> None:
    """One finalize serves every norm: either width fills the other, both must agree."""
    # A copy: the parametrized config is shared by every run in the process.
    config = config.copy_tree()
    assert isinstance(config, ChannelsInOutConfig)
    config.channels_out = 8
    assert config.finalized().channels_in == 8
    config.channels_in = 4
    with pytest.raises(ValueError, match="channels_in=4 must equal channels_out=8"):
        config.make()


def test_rms_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="rms_norm",
        config=RMSNorm.Config(4),
    )


def test_centered_rms_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="centered_rms_norm",
        config=CenteredRMSNorm.Config(4),
    )


def test_grouped_centered_rms_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="grouped_centered_rms_norm",
        config=GroupedCenteredRMSNorm.Config(6, group_size=3),
    )


def test_layer_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="layer_norm",
        config=LayerNorm.Config(4),
    )


def test_batch_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="batch_norm",
        config=BatchNorm.Config(4),
    )


def test_batch_renorm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="batch_renorm",
        config=BatchRenorm.Config(channels_in=4),
    )


def test_batch_norm2d_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="batch_norm2d",
        config=BatchNorm2d.Config(4),
    )


def test_group_norm2d_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="group_norm2d",
        config=GroupNorm2d.Config(4, num_groups=2),
    )


def test_group_norm_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="group_norm",
        config=GroupNorm.Config(4, num_groups=2),
    )


def test_rms_norm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="rms_norm",
        build_module=lambda: RMSNorm.Config(4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_centered_rms_norm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="centered_rms_norm",
        build_module=lambda: CenteredRMSNorm.Config(4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_layer_norm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="layer_norm",
        build_module=lambda: LayerNorm.Config(4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_batch_norm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="batch_norm",
        build_module=lambda: BatchNorm.Config(4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_batch_renorm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="batch_renorm",
        build_module=lambda: BatchRenorm.Config(channels_in=4).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_batch_norm2d_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="batch_norm2d",
        build_module=lambda: BatchNorm2d.Config(4).make(),
        build_input=lambda: weyl_randn(2, 4, 3, 5),
        seed=0,
    )


def test_group_norm2d_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="group_norm2d",
        build_module=lambda: GroupNorm2d.Config(4, num_groups=2).make(),
        build_input=lambda: weyl_randn(2, 4, 3, 5),
        seed=0,
    )


def test_group_norm_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="group_norm",
        build_module=lambda: GroupNorm.Config(4, num_groups=2).make(),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def _rows() -> torch.Tensor:
    return torch.randn(2, 3, 8, requires_grad=True)


def _image() -> torch.Tensor:
    return torch.randn(2, 8, 3, 4, requires_grad=True)


@pytest.mark.parametrize(
    ("config", "build_input"),
    [
        (RMSNorm.Config(8, elementwise_affine=True), _rows),
        (CenteredRMSNorm.Config(8), _rows),
        (LayerNorm.Config(8, elementwise_affine=True), _rows),
        (BatchNorm.Config(8, elementwise_affine=True), _rows),
        (BatchRenorm.Config(channels_in=8), _rows),
        (GroupNorm.Config(8, elementwise_affine=True), _rows),
        (BatchNorm2d.Config(8, elementwise_affine=True), _image),
        (GroupNorm2d.Config(8, elementwise_affine=True), _image),
    ],
    ids=_config_id,
)
def test_norm_traces_and_follows_its_input_device(
    config: Makeable[nn.Module],
    build_input: Callable[[], torch.Tensor],
) -> None:
    module = config.make()
    module.train()
    value = build_input()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())


def test_batch_renorm_runs_in_the_batch_dtype() -> None:
    """``forward`` promotes its float32 statistics to a float64 batch's dtype."""
    config = BatchRenorm.Config()
    config.channels_in = 4
    module = config.make()
    assert module(torch.ones(3, 4, dtype=torch.float64)).dtype == torch.float64


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float64])
def test_centered_rms_norm_returns_the_input_dtype(dtype: torch.dtype) -> None:
    """``forward`` casts the input to float32, normalizes and scales there, casts back."""
    config = CenteredRMSNorm.Config()
    config.channels_in = 8
    assert config.make()(torch.ones(2, 3, 8, dtype=dtype)).dtype == dtype


def test_grouped_centered_rmsnorm_normalizes_each_group_alone() -> None:
    # Three groups of four: each group's RMS is its own, one scale spans all.
    grouped = GroupedCenteredRMSNorm.Config(12, group_size=4).make()
    fill_parameters(grouped, std=0.5)
    x = weyl_randn(2 * 12).reshape(2, 12)
    pieces: list[Tensor] = []
    for start in (0, 4, 8):
        single = CenteredRMSNorm.Config(4).make()
        with torch.no_grad():
            single.weight.copy_(grouped.weight[start : start + 4])
        pieces.append(single(x[:, start : start + 4]))
    assert torch.equal(grouped(x), torch.cat(pieces, dim=-1))
    whole = GroupedCenteredRMSNorm.Config(12).make()
    assert torch.equal(whole(x), CenteredRMSNorm.Config(12).make()(x))


@pytest.mark.parametrize("group_size", [0, 5])
def test_grouped_centered_rmsnorm_refuses_a_group_that_does_not_divide(
    group_size: int,
) -> None:
    with pytest.raises(ValueError, match="must be -1 or divide"):
        GroupedCenteredRMSNorm.Config(12, group_size=group_size).make()


def test_a_compiled_centered_norm_hands_its_whole_forward_to_the_compiler() -> None:
    compiled: list[object] = []

    def record[FunctionT: Callable[..., object]](function: FunctionT, /) -> FunctionT:
        compiled.append(function)
        return function

    x = torch.randn(2, 3, 5)
    plain = CenteredRMSNorm.Config(5, eps=1e-3).make()
    nn.init.normal_(plain.weight)
    for compiler in (None, record):
        config = CompiledCenteredRMSNorm.Config(5, eps=1e-3, compiler=compiler)
        norm = config.make()
        # The same parameter name, so a checkpoint loads either.
        norm.load_state_dict(plain.state_dict())
        assert torch.equal(norm(x, positions=None), plain(x))
    assert compiled == [CenteredRMSNorm.forward]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
