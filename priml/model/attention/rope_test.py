"""Tests for rope module."""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, cast

import math
import re

from configgle import Fig
from torch import Tensor

import pytest
import torch

from priml.cost import cost
from priml.model.attention.rope import (
    GeometricFrequencies,
    HostBuiltFrequencies,
    HuggingFaceFrequencies,
    InterleavedFrequencies,
    RoPE,
    RoPEMixed,
    YarnScaling,
    _split_dim,
    _yarn_apply,
    _yarn_correction_dim,
    _yarn_correction_range,
    _yarn_mscale,
    rotate_activation_dtype,
    rotate_conjugate,
)
from priml.model.init import fill_truncated_normal
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("geometric_frequencies", GeometricFrequencies.Config()),
        ("hugging_face_frequencies", HuggingFaceFrequencies.Config()),
        ("host_built_frequencies", HostBuiltFrequencies.Config()),
        ("interleaved_frequencies", InterleavedFrequencies.Config()),
        ("yarn_scaling", YarnScaling.Config()),
        ("rope", RoPE.Config(8)),
        ("rope_mixed", RoPEMixed.Config(8)),
    ],
)
def test_rope_config_pprint(
    name: str,
    config: Fig[object],
    regenerate_golden: bool,
) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=name,
        config=config,
    )


def test_rope_1d():
    m = RoPE.Config(32).make()
    pos = torch.arange(16)
    cos, sin = m(pos)
    assert cos.shape == (16, 1, 16)
    assert sin.shape == (16, 1, 16)


def test_rope_nd():
    m = RoPE.Config([16, 16]).make()
    pos = torch.stack([torch.arange(8), torch.arange(8)], dim=-1)
    cos, _sin = m(pos)
    assert cos.shape == (8, 1, 16)


def test_rope_rotate():
    q = torch.randn(2, 8, 4, 32)
    k = torch.randn(2, 8, 4, 32)
    cos = torch.randn(8, 4, 16)
    sin = torch.randn(8, 4, 16)
    q_rot, k_rot = RoPE.rotate(q, k, cos, sin)
    assert torch.equal(q_rot, _rotate_reference(q, cos, sin, False))
    assert torch.equal(k_rot, _rotate_reference(k, cos, sin, False))


def test_rope_rotate_interleave():
    q = torch.randn(2, 8, 4, 32)
    k = torch.randn(2, 8, 4, 32)
    cos = torch.randn(8, 4, 16)
    sin = torch.randn(8, 4, 16)
    q_rot, k_rot = RoPE.rotate(q, k, cos, sin, interleave=True)
    assert torch.equal(q_rot, _rotate_reference(q, cos, sin, True))
    assert torch.equal(k_rot, _rotate_reference(k, cos, sin, True))


def _rotate_reference(x: Tensor, cos: Tensor, sin: Tensor, interleave: bool) -> Tensor:
    dtype = x.dtype
    shape = x.shape
    if interleave:
        pairs = x.float().reshape(*shape[:-1], -1, 2)
        x0 = pairs[..., 0]
        x1 = pairs[..., 1]
        return (
            torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-1)
            .reshape(shape)
            .to(dtype)
        )
    pairs = x.float().reshape(*shape[:-1], 2, -1)
    x0 = pairs[..., 0, :]
    x1 = pairs[..., 1, :]
    return (
        torch.stack([x0 * cos - x1 * sin, x1 * cos + x0 * sin], dim=-2)
        .reshape(shape)
        .to(dtype)
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("head_dim", [8, 64, 6])
def test_rotate_matches_stack_reference_forward_and_backward(
    dtype: torch.dtype,
    interleave: bool,
    head_dim: int,
) -> None:
    """The slice-assign ``_rotate`` is bit-for-bit with the old reshape+stack one.

    The implementation was rewritten (reshape+stack -> strided slice-assign) to
    avoid the ``aten.reshape`` that torchao fp8 axiswise scaling cannot trace.
    The rotation math is unchanged, so output AND all input grads must be
    ``torch.equal`` to the original algorithm across dtypes, both pairing
    conventions, and head dims (incl. the real model's 64 and an odd-half 6).
    This is the regression guard: any future RoPE edit that perturbs the
    numerics fails here rather than silently shifting every downstream model.
    """
    torch.manual_seed(0)
    half = head_dim // 2
    x_ref = torch.randn(4, 5, 2, head_dim, dtype=dtype, requires_grad=True)
    x = x_ref.detach().clone().requires_grad_()
    cos_ref = torch.randn(5, 2, half, dtype=dtype, requires_grad=True)
    cos = cos_ref.detach().clone().requires_grad_()
    sin_ref = torch.randn(5, 2, half, dtype=dtype, requires_grad=True)
    sin = sin_ref.detach().clone().requires_grad_()

    out_ref = _rotate_reference(x_ref, cos_ref, sin_ref, interleave)
    out = RoPE._rotate(x, cos, sin, interleave)
    grad = torch.randn_like(out_ref)
    out_ref.backward(grad)
    out.backward(grad)

    assert torch.equal(out, out_ref)
    assert x.grad is not None
    assert x_ref.grad is not None
    assert cos.grad is not None
    assert cos_ref.grad is not None
    assert sin.grad is not None
    assert sin_ref.grad is not None
    assert torch.equal(x.grad, x_ref.grad)
    assert torch.equal(cos.grad, cos_ref.grad)
    assert torch.equal(sin.grad, sin_ref.grad)


@pytest.mark.parametrize("interleave", [False, True])
def test_rotate_avoids_stack_materialization(
    monkeypatch: pytest.MonkeyPatch,
    interleave: bool,
) -> None:
    def fail_stack(*args: object, **kwargs: object) -> Tensor:
        del args, kwargs
        raise AssertionError("RoPE._rotate should not call torch.stack")

    monkeypatch.setattr(torch, "stack", fail_stack)
    x = torch.randn(4, 5, 2, 8, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn(5, 2, 4, dtype=torch.bfloat16, requires_grad=True)
    sin = torch.randn(5, 2, 4, dtype=torch.bfloat16, requires_grad=True)

    RoPE._rotate(x, cos, sin, interleave).float().sum().backward()


@pytest.mark.parametrize("interleave", [False, True])
def test_rotate_does_not_use_empty_like(
    monkeypatch: pytest.MonkeyPatch,
    interleave: bool,
) -> None:
    """``_rotate`` must not allocate output via ``torch.empty_like``.

    Regression guard for a CUDA eval hang: the previous in-place form
    (``out = torch.empty_like(x); out[..., 0::2] = ...``) wrote rotated values
    into UNINITIALIZED memory, which wedged a compiled ``torch.inference_mode``
    eval on GPU (an eval-only resume froze mid-pass; a fresh-process allocator's
    garbage made it non-deterministic, so a warm training-process eval slipped
    through). The output must be built from initialized memory only -- ``cat`` for
    the production half-split path, ``zeros_like`` for the interleave path.
    """

    def fail_empty_like(*args: object, **kwargs: object) -> Tensor:
        del args, kwargs
        raise AssertionError("RoPE._rotate should not call torch.empty_like")

    monkeypatch.setattr(torch, "empty_like", fail_empty_like)
    x = torch.randn(4, 5, 2, 8, dtype=torch.float32)
    cos = torch.randn(5, 2, 4, dtype=torch.float32)
    sin = torch.randn(5, 2, 4, dtype=torch.float32)

    out = RoPE._rotate(x, cos, sin, interleave)
    assert torch.isfinite(out).all()


def test_rope_rotate_padding() -> None:
    """cos/sin shorter than seq_len should be padded with identity."""
    q = torch.randn(2, 16, 3, 32)
    k = torch.randn(2, 16, 3, 32)
    cos = torch.randn(8, 3, 16)
    sin = torch.randn(8, 3, 16)
    q_rot, k_rot = RoPE.rotate(q, k, cos, sin)
    assert torch.equal(q_rot[:, 8:], q[:, 8:])
    assert torch.equal(k_rot[:, 8:], k[:, 8:])


def test_rope_sum_mode():
    m = RoPE.Config([16, 16], reduction_mode="sum").make()
    pos = torch.stack([torch.arange(8), torch.arange(8)], dim=-1)
    cos, _sin = m(pos)
    assert cos.shape == (8, 1, 8)


def test_rope_auto_split_dim():
    """Scalar dim + a per-axis table list auto-splits in cat mode."""
    m = RoPE.Config(
        128,
        frequencies=[HuggingFaceFrequencies.Config() for _ in range(3)],
    ).make()
    assert m.channels_head == (44, 42, 42)


def test_rope_smallest_recommended_base():
    b = RoPE.smallest_recommended_base(64, 1024)
    assert isinstance(b, float)
    assert b > 0


def test_rope_smallest_recommended_base_nd():
    bases = RoPE.smallest_recommended_base([64, 64], [1024, 512])
    assert isinstance(bases, tuple)
    assert len(bases) == 2


def test_rope_validate_odd_dim():
    with pytest.raises(ValueError, match="even"):
        RoPE.Config(33).make()


def test_rope_validate_small_dim():
    with pytest.raises(ValueError, match="at least 2"):
        RoPE.Config(1).make()


def test_rope_split_dim():
    assert _split_dim(128, 3) == [44, 42, 42]
    assert _split_dim(64, 2) == [32, 32]
    assert _split_dim(6, 3) == [2, 2, 2]
    assert _split_dim(14, 3) == [6, 4, 4]
    with pytest.raises(
        ValueError,
        match=r"Cannot split dim=4 across 3 axes \(need at least 6\)\.",
    ) as exc_info:
        _split_dim(4, 3)
    assert str(exc_info.value) == "Cannot split dim=4 across 3 axes (need at least 6)."


def test_rope_zero_dim_axis():
    """dim=0 skips an axis."""
    m = RoPE.Config([16, 0]).make()
    pos = torch.stack([torch.arange(8), torch.arange(8)], dim=-1)
    cos, _sin = m(pos)
    assert cos.shape == (8, 1, 8)


def test_rope_mixed_basic():
    m = RoPEMixed.Config(32, num_heads=4).make()
    pos = torch.arange(8)
    cos, _sin = m(pos)
    assert cos.shape[-2] == 4


def test_rope_mixed_learnable():
    m = RoPEMixed.Config(32, num_heads=4, learnable=True).make()
    assert any(p.requires_grad for p in m.parameters())


def test_rope_mixed_single_head():
    m = RoPEMixed.Config(32, num_heads=1).make()
    pos = torch.arange(8)
    cos, _sin = m(pos)
    assert cos.shape[-2] == 1


def test_rope_mixed_keeps_its_learned_frequencies_across_a_move():
    """A move must carry the per-head frequencies, not rebuild them.

    ``RoPEMixed._apply`` reaches past ``RoPE._apply`` to the grandparent
    because the parent rebuilds ``_inv_freqs`` from the frequency tables --
    discarding the per-head scaling, and in fact failing outright, since the
    rebuild assigns a plain ``list`` where this class holds an
    ``nn.ParameterList``. Nothing covered that skip, so a well-meaning
    ``super()._apply(...)`` would have looked correct.
    """
    torch.manual_seed(0)
    m = RoPEMixed.Config(32, num_heads=4, learnable=True).make()
    before = [f.detach().clone() for f in m._inv_freqs]

    m.to(torch.device("cpu"))

    after = [f.detach().clone() for f in m._inv_freqs]
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))
    assert all(f.shape[0] == 4 for f in after if f.numel())


def test_yarn_kimi_k2_mscale_unity():
    """Kimi-K2 YaRN has mscale = mscale_all_dim = 1.0 → ratio collapses to 1.0."""
    yarn = YarnScaling.Config()
    yarn.factor = 32.0
    yarn.original_max_position_embeddings = 4096
    yarn.beta_fast = 1.0
    yarn.beta_slow = 1.0
    yarn.mscale_all_dim = 1.0
    yarn.inner = HuggingFaceFrequencies.Config(base=50_000.0)
    m = RoPE.Config(channels_head=64, frequencies=yarn).make()
    assert math.isclose(m._mscale, 1.0)


def test_yarn_split_interp_extrap():
    """Low-freq (high-index) channels get inv_freq/factor; high-freq stay original."""
    yarn = YarnScaling.Config()
    yarn.factor = 8.0
    yarn.original_max_position_embeddings = 512
    dim = 64
    yarn.inner = GeometricFrequencies.Config(base=10_000.0)
    m = RoPE.Config(channels_head=dim, frequencies=yarn).make()
    orig, _ = GeometricFrequencies(GeometricFrequencies.Config(base=10_000.0))(
        channels=dim,
        device=torch.device("cpu"),
    )
    got = m._inv_freqs[0].squeeze(0)
    assert torch.isclose(got[0], orig[0], atol=1e-6)
    assert torch.isclose(got[-1], orig[-1] / yarn.factor, atol=1e-6)


def test_yarn_mscale_log_formula():
    """Mscale = 0.1 * log(factor) * mscale + 1 when mscale_all_dim=0."""
    yarn = YarnScaling.Config()
    yarn.factor = 40.0
    m = RoPE.Config(channels_head=32, frequencies=yarn).make()
    assert math.isclose(m._mscale, 0.1 * math.log(40.0) + 1.0)


def test_yarn_softmax_scale_uses_all_dim_correction():
    yarn = YarnScaling.Config(factor=32.0, mscale_all_dim=2.0)
    assert yarn.softmax_scale(4) == pytest.approx(
        4**-0.5 * _yarn_mscale(32.0, 2.0) ** 2,
    )
    assert YarnScaling.Config(factor=32.0).softmax_scale(4) is None


def test_yarn_mscale_applied_to_cos_sin():
    """cos/sin are scaled by mscale, so q·k attention gets mscale² (via cos²+sin²≈1)."""
    yarn = YarnScaling.Config()
    yarn.factor = 32.0
    m_plain = RoPE.Config(channels_head=32).make()
    m_yarn = RoPE.Config(channels_head=32, frequencies=yarn).make()
    pos = torch.arange(16)
    cos_p, _ = m_plain(pos)
    cos_y, _ = m_yarn(pos)
    assert math.isclose(cos_p[0, 0, 0].item(), 1.0, abs_tol=1e-5)
    assert math.isclose(cos_y[0, 0, 0].item(), m_yarn._mscale, abs_tol=1e-5)


def test_hf_inv_freq_matches_hf_formula():
    """The HF table reproduces the HF transformers inv_freq exactly."""
    base = 1_000_000.0
    dim = 16
    m = RoPE.Config(
        channels_head=dim,
        frequencies=HuggingFaceFrequencies.Config(base=base),
    ).make()
    expected = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)
    )
    got = m._inv_freqs[0].squeeze()
    assert torch.equal(got, expected)


def test_the_default_table_is_the_hugging_face_one():
    """Every checkpoint this library loads was trained under HF's formula.

    So it is the default, and a port states only what it changes. The
    higher-precision :class:`GeometricFrequencies` is opt-in: it agrees to
    ~1e-7 but is not bit-identical, which is what checkpoint parity needs.
    """
    base = 10_000.0
    dim = 16
    default = RoPE.Config(channels_head=dim).make()
    explicit = RoPE.Config(
        channels_head=dim,
        frequencies=HuggingFaceFrequencies.Config(base=base),
    ).make()
    geometric = RoPE.Config(
        channels_head=dim,
        frequencies=GeometricFrequencies.Config(base=base),
    ).make()
    default_freq = default._inv_freqs[0].squeeze(-1)
    assert torch.equal(default_freq, explicit._inv_freqs[0].squeeze(-1))
    geometric_freq = geometric._inv_freqs[0].squeeze(-1)
    assert torch.allclose(default_freq, geometric_freq, atol=1e-6)
    assert not torch.equal(default_freq, geometric_freq)


def test_the_default_base_and_width_need_no_restating():
    """``RoPE.Config()`` alone is a usable 64-channel, base-1e4 embedding."""
    config = RoPE.Config()
    assert config.channels_head == 64
    assert isinstance(config.frequencies, HuggingFaceFrequencies.Config)
    assert config.frequencies.base == 10_000.0


def test_hf_inv_freq_cos_sin_exact():
    """cos/sin from hf_inv_freq=True match HF's rotary embedding output."""
    base = 10_000.0
    dim = 32
    m = RoPE.Config(
        channels_head=dim,
        frequencies=HuggingFaceFrequencies.Config(base=base),
    ).make()
    cos, sin = m(torch.arange(8))
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim)
    )
    pos = torch.arange(8).float()
    freqs = torch.outer(pos, inv_freq)
    assert torch.equal(cos, freqs.cos().unsqueeze(-2))
    assert torch.equal(sin, freqs.sin().unsqueeze(-2))


def test_rope_rotate_partial():
    """Partial rotation: cos/sin covers fewer channels than q/k."""
    q = torch.randn(2, 8, 3, 32)
    k = torch.randn(2, 8, 3, 32)
    cos = torch.randn(8, 3, 4)
    sin = torch.randn(8, 3, 4)
    q_rot, k_rot = RoPE.rotate(q, k, cos, sin)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    assert torch.equal(q_rot[..., 8:], q[..., 8:])
    assert torch.equal(k_rot[..., 8:], k[..., 8:])
    assert not torch.equal(q_rot[..., :8], q[..., :8])


def test_rope_rotate_partial_interleave():
    """Partial rotation with interleave=True."""
    q = torch.randn(2, 8, 3, 32)
    k = torch.randn(2, 8, 3, 32)
    cos = torch.randn(8, 3, 4)
    sin = torch.randn(8, 3, 4)
    q_rot, _k_rot = RoPE.rotate(q, k, cos, sin, interleave=True)
    assert q_rot.shape == q.shape
    assert torch.equal(q_rot[..., 8:], q[..., 8:])


def test_rope_rotate_partial_full_coverage():
    """When cos covers all channels, partial path is not taken."""
    q = torch.randn(2, 8, 3, 32)
    k = torch.randn(2, 8, 3, 32)
    cos = torch.randn(8, 3, 16)
    sin = torch.randn(8, 3, 16)
    q_full, _k_full = RoPE.rotate(q, k, cos, sin)
    assert not torch.equal(q_full, q)


def test_rope_rotate_rejects_cos_longer_than_sequence():
    """More rope positions than q/k positions is a caller error, not a broadcast.

    The short-cos branch right-pads with identity, but nothing guards the
    opposite. At ``S == 1`` the sequence axis broadcasts instead of erroring,
    so a five-position table applied to a one-position query returned a
    five-position result -- a wrong shape produced silently.
    """
    q = torch.randn(2, 3, 4, 8)
    k = torch.randn(2, 3, 4, 8)
    cos = torch.randn(2, 5, 3, 4)
    sin = torch.randn(2, 5, 3, 4)
    with pytest.raises(ValueError, match="positions"):
        RoPE.rotate(q, k, cos, sin)


def test_rope_rejects_a_base_that_cannot_build_a_table():
    """A base is a scalar config field, so it is checked where it is free.

    ``nan``/``inf`` produced an all-NaN frequency table with no error, and
    ``base=1`` divides by ``log(1)`` inside the YaRN correction. The check
    lives on the TABLE, which is what owns the base.
    """
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="base"):
            HuggingFaceFrequencies.Config(base=bad).make()
    yarn = YarnScaling.Config()
    yarn.factor = 32.0
    yarn.inner = HuggingFaceFrequencies.Config(base=1.0)
    with pytest.raises(ValueError, match="base"):
        RoPE.Config(32, frequencies=yarn).make()


def test_yarn_needs_a_table_whose_spacing_has_a_base():
    """The YaRN ramp is measured in rotations per token, so it needs one.

    A table built from a learned vector or a lookup has no base, which is why
    ``base`` is not a ``FrequencyTable`` parameter -- and why wrapping such a
    table in YaRN is rejected where the wrapping happens.
    """

    class _NoBase:
        class Config(Fig["_NoBase"]):
            pass

        def __init__(self, config: Config) -> None:
            del config

        def __call__(
            self,
            *,
            channels: int,
            device: torch.device,
        ) -> tuple[Tensor, float]:
            return torch.ones(channels // 2, device=device), 1.0

    yarn = YarnScaling.Config()
    yarn.inner = _NoBase.Config()
    with pytest.raises(TypeError, match="has none"):
        RoPE.Config(32, frequencies=yarn).make()


def test_rope_rejects_an_integer_factor_dtype():
    """``dtype`` rounds the cos/sin factors, so an integer one destroys them.

    Measured: ``dtype=int64`` quantized every factor to ``{0, 1}`` -- the
    rotation stops being a rotation, silently.
    """
    with pytest.raises(ValueError, match="floating point"):
        RoPE.Config(32, dtype=torch.int64).make()


def test_rope_mixed_rejects_a_non_positive_head_count():
    """``num_heads=0`` built a one-head table rather than failing."""
    for bad in (0, -1):
        with pytest.raises(ValueError, match="num_heads"):
            RoPEMixed.Config(32, num_heads=bad).make()


def test_smallest_recommended_base_rejects_unusable_position_counts():
    """``max_positions <= 1`` has no real base: measured complex, or 0.0."""
    for bad in (0, 1, -5):
        with pytest.raises(ValueError, match="max_positions"):
            RoPE.smallest_recommended_base(64, bad)


def test_yarn_scaling_rejects_degenerate_parameters():
    """Every YaRN parameter that divides must be positive.

    ``factor=0`` is the one worth a test: it raised nothing and warned about
    nothing, dividing the interpolated frequencies to infinity and returning a
    table of NaNs -- a run that trains on garbage rather than one that stops.
    """
    for bad in (float("nan"), float("inf"), 0.0):
        config = YarnScaling.Config()
        config.factor = bad
        with pytest.raises(ValueError, match="finite and positive"):
            config.make()
    for field in ("original_max_position_embeddings", "beta_fast", "beta_slow"):
        config = YarnScaling.Config()
        config.factor = 32.0
        setattr(config, field, 0)
        with pytest.raises(ValueError, match="finite and positive"):
            config.make()


def test_frequency_scaling_is_an_injection_point_not_a_named_field():
    """A scaling is supplied as a config, so a variant needs no library edit.

    ``yarn`` was a frozen dataclass in the slot, so changing one parameter
    meant ``dataclasses.replace`` and a new object. As a ``Makeable`` slot it
    is built and mutated like every other config in the tree, and anything
    satisfying ``FrequencyTable`` fits -- linear, dynamic-NTK, LongRoPE.
    """
    config = RoPE.Config(64)
    yarn = config.frequencies = YarnScaling.Config()
    yarn.factor = 32.0
    yarn.original_max_position_embeddings = 4096
    yarn.factor = 16.0
    model = config.make()
    assert math.isclose(model._mscale, 0.1 * math.log(16.0) + 1.0)

    scaled = model(torch.arange(8))[0]
    assert torch.isfinite(scaled).all()


def test_a_custom_frequency_table_needs_no_library_change():
    """Any callable matching the protocol drops into the slot."""

    class _Halve:
        class Config(Fig["_Halve"]):
            pass

        def __init__(self, config: Config) -> None:
            del config

        def __call__(
            self,
            *,
            channels: int,
            device: torch.device,
        ) -> tuple[Tensor, float]:
            inner, _ = HuggingFaceFrequencies(HuggingFaceFrequencies.Config())(
                channels=channels,
                device=device,
            )
            return inner / 2.0, 1.0

    config = RoPE.Config(32)
    config.frequencies = _Halve.Config()
    plain = RoPE.Config(32).make()._inv_freqs[0]
    halved = config.make()._inv_freqs[0]
    torch.testing.assert_close(halved, plain / 2.0)


def test_host_built_frequencies_build_on_the_host_then_move() -> None:
    config = HostBuiltFrequencies.Config()
    config.inner = _RecordedFrequencies.Config()
    table = config.make()
    inv_freq, mscale = table(channels=6, device=torch.device("meta"))
    assert isinstance(table.inner, _RecordedFrequencies)
    assert table.inner.devices == [torch.device("cpu")]
    assert inv_freq.device == torch.device("meta")
    assert inv_freq.shape == (3,)
    assert mscale == _RecordedFrequencies.MSCALE


def test_rope_moved_with_host_built_frequencies_keeps_the_host_table() -> None:
    hf = HuggingFaceFrequencies.Config(base=1e6)
    host = HostBuiltFrequencies.Config()
    host.inner = hf
    # A move rebuilds the table on the target device, through the wrapper.
    rope = RoPE.Config(6, frequencies=host).make().to("meta")
    cos, sin = rope(torch.zeros(1, 3, 1, device="meta"))
    assert cos.device == sin.device == torch.device("meta")
    built, _ = host.make()(channels=6, device=torch.device("cpu"))
    expected, _ = hf.make()(channels=6, device=torch.device("cpu"))
    assert torch.equal(built, expected)


def test_interleaved_axes_share_out_one_axis_frequencies() -> None:
    """Axis 1 takes channels 1 and 4 and axis 2 channels 2 and 5; axis 0 the rest."""
    whole, _ = HuggingFaceFrequencies.Config().make()(
        channels=16,
        device=torch.device("cpu"),
    )
    rope = _interleaved((4, 2, 2)).make()
    owned = [
        table.squeeze(-2).nonzero().flatten().tolist() for table in rope._inv_freqs
    ]
    assert owned == [[0, 3, 6, 7], [1, 4], [2, 5]]
    assert torch.equal(torch.stack(list(rope._inv_freqs)).sum(0).squeeze(0), whole)


def test_interleaved_axes_rotate_a_line_as_one_axis_does() -> None:
    """Text has one position on every axis, and must rotate to the same bits."""
    line = torch.arange(5)
    interleaved = _interleaved((4, 2, 2)).make()(line[:, None].expand(-1, 3))
    for ours, plain in zip(interleaved, RoPE.Config(16).make()(line), strict=True):
        assert torch.equal(ours, plain)


def test_interleaved_axes_rotate_each_channel_by_its_own_axis() -> None:
    cos, _ = _interleaved((4, 2, 2)).make()(torch.tensor([[2, 3, 5]]))
    plain, _ = RoPE.Config(16).make()(torch.tensor([2, 3, 5]))
    owner = torch.tensor([0, 1, 2, 0, 1, 2, 0, 0])
    assert torch.equal(cos[0, 0], plain[owner, 0, torch.arange(8)])


def test_an_interleaved_axis_keeps_its_inner_tables_device_and_mscale() -> None:
    config = InterleavedFrequencies.Config(axis=2, sections=(1, 1, 1))
    config.inner = _RecordedFrequencies.Config()
    table = config.make()
    inv_freq, mscale = table(channels=6, device=torch.device("meta"))
    assert isinstance(table.inner, _RecordedFrequencies)
    assert table.inner.devices == [torch.device("meta")]
    assert inv_freq.device == torch.device("meta")
    assert mscale == _RecordedFrequencies.MSCALE


def test_interleaved_sections_must_share_out_every_channel() -> None:
    with pytest.raises(ValueError, match=r"sections.*sum to 7.*8 channels"):
        _interleaved((3, 2, 2)).make()


def test_the_two_builders_differ_only_in_precision():
    """HuggingFace and geometric are the same frequencies, computed differently.

    The HF spelling rounds the exponent to float32 before the power; the
    geometric one keeps float64 until the end. Agreement to one float32 ULP
    is what makes the default a numerical improvement rather than a different
    embedding.
    """
    device = torch.device("cpu")
    geometric, _ = GeometricFrequencies(GeometricFrequencies.Config(base=10_000.0))(
        channels=64,
        device=device,
    )
    hugging_face, _ = HuggingFaceFrequencies(HuggingFaceFrequencies.Config())(
        channels=64,
        device=device,
    )
    assert float(((geometric - hugging_face).abs() / geometric).max()) < 2e-7


def test_per_axis_tables_must_agree_on_mscale() -> None:
    """One scalar scales every axis, so a per-axis correction cannot be held.

    Assigning it inside the per-axis loop let the LAST axis win: YaRN on axis
    0 beside a plain table on axis 1 silently produced mscale 1.0, so the run
    trained at the wrong attention temperature with nothing raised.
    """
    config = RoPE.Config([32, 32])
    config.frequencies = [
        YarnScaling.Config(factor=32.0),
        HuggingFaceFrequencies.Config(),
    ]
    with pytest.raises(ValueError, match="disagree on mscale"):
        config.make()
    agreeing = RoPE.Config([32, 32])
    agreeing.frequencies = [
        YarnScaling.Config(factor=32.0),
        YarnScaling.Config(factor=32.0),
    ]
    assert agreeing.make()._mscale > 1.0


def test_yarn_scaling_builds_finite_frequencies():
    """The accepted settings still produce a usable table."""
    yarn = YarnScaling.Config()
    yarn.factor = 32.0
    m = RoPE.Config(64, frequencies=yarn).make()
    cos, sin = m(torch.arange(8))
    assert torch.isfinite(cos).all()
    assert torch.isfinite(sin).all()


def test_rope_smallest_recommended_base_rejects_two_channels():
    """``c == 2`` has no finite base, so it must raise rather than divide by zero.

    The exponent is ``c / (c - 2)``, and the class documents every nonzero axis
    as needing ``>= 2`` channels -- so the documented boundary was exactly the
    value that crashed with a bare ZeroDivisionError.
    """
    with pytest.raises(ValueError, match="at least 4"):
        RoPE.smallest_recommended_base(2, 16)


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
@pytest.mark.parametrize(
    ("name", "frequencies"),
    [
        ("geometric_frequencies", GeometricFrequencies.Config()),
        ("hugging_face_frequencies", HuggingFaceFrequencies.Config()),
        ("yarn_scaling", YarnScaling.Config()),
    ],
)
def test_frequency_table_bfb(
    device: str,
    name: str,
    frequencies: GeometricFrequencies.Config
    | HuggingFaceFrequencies.Config
    | YarnScaling.Config,
    regenerate_b4b: bool,
) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name=name,
        build_module=lambda: RoPE.Config(2, frequencies=frequencies).make().to(device),
        build_input=lambda: torch.arange(2),
        seed=0,
        run=lambda module, positions: torch.cat(cast(RoPE, module)(positions), dim=-1),
    )


@pytest.mark.parametrize(
    "config",
    [
        RoPE.Config(8),
        RoPE.Config(8, frequencies=GeometricFrequencies.Config()),
        RoPE.Config(8, frequencies=YarnScaling.Config()),
        RoPE.Config([8, 8], reduction_mode="sum"),
        RoPEMixed.Config(8, num_heads=2),
        RoPEMixed.Config(8, num_heads=2, learnable=True),
    ],
    ids=["rope", "geometric", "yarn", "summed_axes", "mixed", "mixed_learnable"],
)
def test_rope_traces_and_places_its_factors(config: RoPE.Config) -> None:
    positions = (
        torch.arange(4)
        if isinstance(config.channels_head, int)
        else (torch.arange(8).reshape(4, 2))
    )
    module = config.make()
    assert cost(config, positions).params == sum(p.numel() for p in module.parameters())


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_rope_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="rope",
        build_module=lambda: RoPE.Config(2).make().to(device),
        build_input=lambda: torch.arange(2),
        seed=0,
        run=lambda module, positions: torch.cat(cast(RoPE, module)(positions), dim=-1),
    )


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_rope_mixed_bfb(device: str, regenerate_b4b: bool) -> None:
    config = RoPEMixed.Config(2)
    config.num_heads = 2
    config.learnable = True
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="rope_mixed",
        build_module=lambda: config.make().to(device),
        build_input=lambda: torch.arange(2),
        seed=0,
        run=lambda module, positions: torch.cat(
            cast(RoPEMixed, module)(positions),
            dim=-1,
        ),
    )


def test_rope_full_width_rotation_does_not_copy_an_empty_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.ones(5, 3, 2, 8)
    factors = torch.ones(5, 3, 2, 4)
    calls: list[object] = []
    original_cat = torch.cat

    def cat(tensors: list[Tensor], *, dim: int = 0) -> Tensor:
        calls.append(dim)
        return original_cat(tensors, dim=dim)

    monkeypatch.setattr(torch, "cat", cat)
    RoPE.rotate(q, q, factors, factors)
    assert calls == [-1, -1]


def test_rope_rotate_padding_preserves_factor_dtype_and_pairing() -> None:
    q = torch.arange(5 * 3 * 2 * 8, dtype=torch.float16).reshape(5, 3, 2, 8)
    k = q + 1
    # Padding factors are fixed by the [batch, positions, heads, half-width] contract.
    cos = torch.full((5, 2, 2, 2), 0.5, dtype=torch.float16)
    sin = torch.full((5, 2, 2, 2), 0.25, dtype=torch.float16)
    for interleave in (False, True):
        q_rot, k_rot = RoPE.rotate(q, k, cos, sin, interleave=interleave)
        expected_q = torch.cat(
            [
                torch.cat(
                    [
                        _rotate_reference(q[:, :2, :, :4], cos, sin, interleave),
                        q[:, :2, :, 4:],
                    ],
                    dim=-1,
                ),
                q[:, 2:],
            ],
            dim=1,
        )
        expected_k = torch.cat(
            [
                torch.cat(
                    [
                        _rotate_reference(k[:, :2, :, :4], cos, sin, interleave),
                        k[:, :2, :, 4:],
                    ],
                    dim=-1,
                ),
                k[:, 2:],
            ],
            dim=1,
        )
        assert torch.equal(q_rot, expected_q)
        assert torch.equal(k_rot, expected_k)
        assert q_rot.dtype == q.dtype
        assert k_rot.dtype == k.dtype


def test_rope_padding_keeps_the_factor_device_and_dtype() -> None:
    """Padding built off the factors' device or dtype fails or promotes on meta."""
    # Two of three positions and six of ten channels: both paddings run.
    q = torch.ones(5, 3, 4, 10, dtype=torch.float16, device="meta")
    cos = torch.ones(5, 2, 4, 3, dtype=torch.float16, device="meta")
    for rotated in RoPE.rotate(q, q, cos, cos):
        assert rotated.device.type == "meta"
        assert rotated.dtype == torch.float16


def test_rope_padding_keeps_the_factor_precision_under_a_wider_default() -> None:
    """Identity padding made at the default dtype would widen every product."""
    torch.manual_seed(0)
    q = torch.randn(5, 3, 4, 12)
    cos = torch.randn(5, 2, 4, 6)
    sin = torch.randn(5, 2, 4, 6)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        padded = RoPE.rotate(q, q, cos, sin)
    finally:
        torch.set_default_dtype(default)
    unpadded = RoPE.rotate(q[:, :2], q[:, :2], cos, sin)
    for rotated, reference in zip(padded, unpadded, strict=True):
        assert torch.equal(rotated[:, :2], reference)
        assert torch.equal(rotated[:, 2:], q[:, 2:])


def test_rotate_does_not_pad_exact_sequence_or_channel_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.ones(5, 3, 2, 8)
    # The singleton head axis is required for broadcast rotary factors.
    factors = torch.ones(5, 3, 1, 4)

    def fail_factory(*args: object, **kwargs: object) -> Tensor:
        del args, kwargs
        raise AssertionError("identity padding is only needed for shorter tables")

    monkeypatch.setattr(torch, "ones", fail_factory)
    monkeypatch.setattr(torch, "zeros", fail_factory)
    RoPE.rotate(q, q, factors, factors)


def test_geometric_and_yarn_build_on_requested_meta_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("meta")
    geometric, _ = GeometricFrequencies(GeometricFrequencies.Config())(
        channels=8,
        device=device,
    )
    arange_calls: list[tuple[object, object]] = []
    original_arange = torch.arange

    def arange(
        start: int,
        end: int | None = None,
        step: int = 1,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> Tensor:
        arange_calls.append((dtype, device))
        if end is None:
            return original_arange(start, dtype=dtype, device=device)
        return original_arange(start, end, step, dtype=dtype, device=device)

    monkeypatch.setattr(torch, "arange", arange)
    yarn = YarnScaling(YarnScaling.Config(factor=4.0))
    scaled, _ = yarn(channels=8, device=device)
    assert geometric.shape == (4,)
    assert geometric.dtype == torch.float32
    assert geometric.device == device
    assert scaled.shape == (4,)
    assert scaled.device == device
    assert (torch.float32, device) in arange_calls
    collapsed_base = (16 / (2 * math.pi)) ** 2
    collapsed_config = YarnScaling.Config(
        factor=4.0,
        original_max_position_embeddings=16,
        beta_fast=1.0,
        beta_slow=1.0,
        inner=HuggingFaceFrequencies.Config(base=collapsed_base),
    )
    collapsed, _ = _yarn_apply(
        torch.ones(8),
        collapsed_base,
        16,
        YarnScaling(collapsed_config),
    )
    assert torch.equal(collapsed, torch.tensor([1.0] * 5 + [0.25] * 3))


def test_rotate_activation_dtype_rounds_each_product_and_keeps_the_tail() -> None:
    q = torch.linspace(-1, 1, 2 * 3 * 4 * 6, dtype=torch.bfloat16).reshape(2, 3, 4, 6)
    k = q.flip(-1) * 3
    cos = torch.linspace(0.1, 0.9, 3 * 4 * 2, dtype=torch.bfloat16).reshape(3, 4, 2)
    sin = cos.flip(-1) / 3
    q_embed, k_embed = rotate_activation_dtype(q, k, cos, sin)
    for x, got in ((q, q_embed), (k, k_embed)):
        first, second = x[..., :2], x[..., 2:4]
        full_cos, full_sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
        expected = x[..., :4] * full_cos + torch.cat((-second, first), -1) * full_sin
        assert got.dtype == torch.bfloat16
        assert torch.equal(got[..., :4], expected)
        assert torch.equal(got[..., 4:], x[..., 4:])
    float32_rotation = RoPE.rotate(q, k, cos, sin)[0]
    assert not torch.equal(q_embed, float32_rotation)
    with pytest.raises(
        ValueError,
        match=r"^Rotary width 4 exceeds attention head width 2\.$",
    ):
        rotate_activation_dtype(q[..., :2], k[..., :2], cos, sin)


def test_rotate_activation_dtype_rotates_a_whole_head_under_leading_axes() -> None:
    """Factors as wide as the head rotate every channel, whatever leads the sequence."""
    q = torch.linspace(-1, 1, 2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
    k = q.flip(-1) * 3
    # ``RoPE.forward`` emits one shared head: [S, 1, rotated // 2].
    cos = torch.linspace(0.1, 0.9, 4 * 3).reshape(4, 1, 3)
    sin = cos.flip(-1) / 3
    full_cos, full_sin = torch.cat((cos, cos), -1), torch.cat((sin, sin), -1)
    q_embed, k_embed = rotate_activation_dtype(q, k, cos, sin)
    for x, got in ((q, q_embed), (k, k_embed)):
        turned = torch.cat((-x[..., 3:], x[..., :3]), -1)
        assert torch.equal(got, x * full_cos + turned * full_sin)


def test_rope_conjugate_is_exact() -> None:
    x = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]])
    cos = torch.tensor([[[2.0, 3.0]]])
    sin = torch.tensor([[[5.0, 7.0]]])
    assert torch.equal(
        rotate_conjugate(x, cos=cos, sin=sin),
        torch.tensor([[[[17.0, 34.0, 1.0, -2.0]]]]),
    )


def test_yarn_formulas_pin_frequency_ramp_and_scale() -> None:
    expected_dim = 16 * math.log(512 / (2.0 * 2 * math.pi)) / (2 * math.log(100.0))
    assert math.isclose(_yarn_correction_dim(2.0, 16, 100.0, 512), expected_dim)
    assert _yarn_correction_range(32.0, 1.0, 64, 10_000.0, 4096) == (10, 23)
    low, high = _yarn_correction_range(1e30, 1e30, 64, 10_000.0, 4096)
    assert low == 0
    assert high < 0
    low, high = _yarn_correction_range(1e-30, 1e-30, 64, 10_000.0, 4096)
    assert low > 63
    assert high == 63
    assert _yarn_mscale(1.0, 3.0) == 1.0
    assert _yarn_mscale(0.5, 3.0) == 1.0
    assert math.isclose(_yarn_mscale(1.5, 2.0), 0.1 * math.log(1.5) * 2.0 + 1.0)
    assert math.isclose(_yarn_mscale(4.0, 2.0), 0.1 * math.log(4.0) * 2.0 + 1.0)
    config = YarnScaling.Config(factor=4.0, beta_fast=1.0, beta_slow=1.0)
    config.original_max_position_embeddings = 4096
    yarn = YarnScaling(config)
    inv_freq = torch.tensor([1.0, 0.5, 0.25, 0.125])
    scaled, mscale = _yarn_apply(inv_freq, 10_000.0, 8, yarn)
    assert torch.equal(scaled, torch.tensor([1.0, 0.5, 0.25, 0.03125]))
    assert math.isclose(mscale, 0.1 * math.log(4.0) + 1.0)


def test_rope_split_and_recommended_base_values() -> None:
    assert _split_dim(14, 3) == [6, 4, 4]
    assert _split_dim(10, 2) == [6, 4]
    expected = cast(float, ((1024 - 1) / (2 * math.pi)) ** (64 / (64 - 2)))
    base = RoPE.smallest_recommended_base(64, 1024)
    small_base = RoPE.smallest_recommended_base(4, 2)
    assert isinstance(base, float)
    assert isinstance(small_base, float)
    assert math.isclose(base, expected)
    assert math.isclose(small_base, (1 / (2 * math.pi)) ** 2)
    bases = RoPE.smallest_recommended_base([64, 0], [1024, 32])
    assert isinstance(bases, tuple)
    assert isinstance(bases[0], float)
    assert math.isclose(bases[0], expected)
    assert bases[1] == 0.0
    skipped_first = RoPE.smallest_recommended_base([0, 64], [32, 1024])
    assert isinstance(skipped_first, tuple)
    assert skipped_first[0] == 0.0
    assert isinstance(skipped_first[1], float)
    assert math.isclose(skipped_first[1], expected)


def test_yarn_errors_name_invalid_fields_and_base() -> None:
    cases = (
        ("factor", 0.0),
        ("original_max_position_embeddings", 0),
        ("beta_fast", 0.0),
        ("beta_slow", 0.0),
    )
    for name, value in cases:
        config = YarnScaling.Config()
        setattr(config, name, value)
        with pytest.raises(
            ValueError,
            match=f"^{name} must be finite and positive; got {value}\\.$",
        ):
            config.make()
    config = YarnScaling.Config(inner=HuggingFaceFrequencies.Config(base=1.0))
    with pytest.raises(
        ValueError,
        match=r"^base must be finite and greater than 1; got 1\.0\.$",
    ):
        config.make()

    class _NoBase:
        class Config(Fig["_NoBase"]):
            pass

        def __init__(self, config: Config) -> None:
            del config

        def __call__(
            self,
            *,
            channels: int,
            device: torch.device,
        ) -> tuple[Tensor, float]:
            del channels, device
            return torch.ones(2), 1.0

    config = YarnScaling.Config(inner=_NoBase.Config())
    with pytest.raises(
        TypeError,
        match=r"^YarnScaling needs a base to place its ramp, and _NoBase has none\.$",
    ):
        config.make()


def test_rope_list_frequencies_expand_a_single_explicit_axis() -> None:
    config = RoPE.Config(
        [8],
        frequencies=[HuggingFaceFrequencies.Config(), HuggingFaceFrequencies.Config()],
    )
    assert config.make().channels_head == (8, 8)


def test_rope_mixed_requires_equal_active_widths_for_sum() -> None:
    config = RoPEMixed.Config([8, 4], num_heads=2, reduction_mode="sum")
    with pytest.raises(ValueError, match=r"^Sum mode requires uniform dims"):
        config.make()


@pytest.mark.parametrize("num_heads", [4, 8])
def test_rope_mixed_sum_rejects_widths_equal_only_after_head_division(
    num_heads: int,
) -> None:
    config = RoPEMixed.Config([16, 20], num_heads=num_heads, reduction_mode="sum")
    with pytest.raises(ValueError, match=r"^Sum mode requires uniform dims"):
        config.make()


def test_rope_mixed_parameters_keep_empty_axes_and_learning_flags() -> None:
    learned = RoPEMixed.Config([8, 0], num_heads=2, learnable=True).make()
    assert learned._inv_freqs[0].shape == (2, 4)
    assert learned._inv_freqs[0].requires_grad
    assert learned._inv_freqs[1].numel() == 0
    assert learned._inv_freqs[1].shape == (0,)
    assert not learned._inv_freqs[1].requires_grad

    frozen = RoPEMixed.Config(8, num_heads=2, learnable=False).make()
    assert not frozen._inv_freqs[0].requires_grad

    one_channel = RoPEMixed.Config(2, num_heads=2, learnable=True).make()
    assert one_channel._inv_freqs[0].requires_grad

    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        promoted = RoPEMixed.Config([8, 0], num_heads=2).make()
    finally:
        torch.set_default_dtype(default)
    assert promoted._inv_freqs[0].dtype == torch.float64


def test_rope_mixed_reset_parameters_scales_every_active_axis() -> None:
    heads = 2
    mixed = RoPEMixed.Config([8, 0, 4, 6], num_heads=heads, learnable=True).make()
    active = [base for base in mixed._base_inv_freqs if base.numel()]
    torch.manual_seed(194)
    expected_directions = torch.nn.functional.normalize(
        fill_truncated_normal(torch.empty(len(active), heads, 1), std=1.0),
        dim=0,
    )
    torch.manual_seed(194)
    mixed.reset_parameters()

    index = 0
    for parameter, base in zip(mixed._inv_freqs, mixed._base_inv_freqs, strict=True):
        if base.numel():
            assert torch.equal(parameter, base * expected_directions[index])
            index += 1
        else:
            assert parameter.numel() == 0
    assert index == len(active)


def test_rope_mixed_owns_its_base_frequencies_apart_from_its_table() -> None:
    """A table may return the vector it holds; the module keeps its own copy."""

    class _Lookup:
        class Config(Fig["_Lookup"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            self.vector = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)

        def __call__(
            self,
            *,
            channels: int,
            device: torch.device,
        ) -> tuple[Tensor, float]:
            del channels, device
            return self.vector, 1.0

    mixed = RoPEMixed.Config(6, num_heads=2, frequencies=_Lookup.Config()).make()
    table = mixed._frequencies[0]
    assert isinstance(table, _Lookup)
    table.vector.mul_(2)
    expected = torch.tensor([[1.0, 0.5, 0.25]], dtype=torch.float64)
    assert torch.equal(mixed._base_inv_freqs[0], expected)
    assert mixed._inv_freqs[0].shape == (2, 3)
    assert mixed._inv_freqs[0].dtype == torch.float64


def test_rope_mixed_single_head_reset_keeps_base_frequencies() -> None:
    mixed = RoPEMixed.Config([8, 4], num_heads=1, learnable=True).make()
    mixed.reset_parameters()
    for parameter, base in zip(mixed._inv_freqs, mixed._base_inv_freqs, strict=True):
        assert torch.equal(parameter, base)


def test_rope_init_keeps_frequency_tables_on_cpu_under_other_default_device() -> None:
    with torch.device("meta"):
        model = RoPE.Config(8).make()
    assert model.device == torch.device("meta")
    assert model._inv_freqs[0].device == torch.device("cpu")


def test_rope_mixed_builds_its_frequencies_on_the_default_device() -> None:
    with torch.device("meta"):
        model = RoPEMixed.Config([4, 6], num_heads=3, learnable=True).make()
    assert model.device == torch.device("meta")
    frequencies = (*model.parameters(), *model._base_inv_freqs)
    assert all(f.device == torch.device("meta") for f in frequencies)


def test_rope_moves_frequency_tables_on_the_requested_device() -> None:
    model = RoPE.Config([0, 8], dtype=torch.float64).make().to(torch.device("meta"))
    assert model.dtype == torch.float64
    assert model.device == torch.device("meta")
    assert model._dtype.shape == (0,)
    assert "_dtype" not in model.state_dict()
    assert all(f.device == torch.device("meta") for f in model._inv_freqs)
    assert model._mscale == 1.0


def test_rope_rejects_mismatched_frequency_axis_count() -> None:
    config = RoPE.Config([8, 8], frequencies=[HuggingFaceFrequencies.Config()])
    with pytest.raises(
        ValueError,
        match=r"^channels_head names 2 axes but frequencies names 1\.$",
    ):
        config.make()


def test_rope_rejects_zero_base() -> None:
    config = RoPE.Config(8, frequencies=HuggingFaceFrequencies.Config(base=0.0))
    with pytest.raises(
        ValueError,
        match=r"^base must be finite and greater than 1; got 0\.0\.$",
    ):
        config.make()


def test_rope_rejects_disagreeing_axis_mscales() -> None:
    config = RoPE.Config(
        [8, 8],
        frequencies=[HuggingFaceFrequencies.Config(), YarnScaling.Config(factor=32.0)],
    )
    scaled = _yarn_mscale(32.0, 1.0)
    with pytest.raises(
        ValueError,
        match=rf"^frequency tables disagree on mscale \(\[1\.0, {re.escape(str(scaled))}\]\); "
        r"one scalar scales every axis, so they must agree\.$",
    ):
        config.make()


def test_rope_error_messages_are_complete() -> None:
    with pytest.raises(ValueError, match=r"^Total dim=7 must be even\.$") as odd_dim:
        _split_dim(7, 2)
    assert str(odd_dim.value) == "Total dim=7 must be even."

    with pytest.raises(
        ValueError,
        match=r"^cos/sin cover 5 positions but q/k have 3; slice the tables to the sequence before rotating\.$",
    ) as short_rope:
        RoPE.rotate(
            torch.ones(4, 3, 2, 8),
            torch.ones(4, 3, 2, 8),
            torch.ones(5, 2, 4),
            torch.ones(5, 2, 4),
        )
    assert str(short_rope.value) == (
        "cos/sin cover 5 positions but q/k have 3; "
        "slice the tables to the sequence before rotating."
    )

    with pytest.raises(
        ValueError,
        match=r"^Dim 2 has no recommended base:",
    ) as no_recommended_base:
        RoPE.smallest_recommended_base(2, 1024)
    assert str(no_recommended_base.value) == (
        "Dim 2 has no recommended base: the lowest frequency's "
        "period is independent of it. Use at least 4 channels, "
        "or choose the base directly."
    )


def test_rope_rejects_all_zero_axes_with_full_message() -> None:
    with pytest.raises(
        ValueError,
        match=r"^At least one dim must be nonzero, got \(0, 0\)\.$",
    ) as exc_info:
        RoPE.Config([0, 0]).make()
    assert str(exc_info.value) == "At least one dim must be nonzero, got (0, 0)."


@pytest.mark.parametrize(
    "table",
    [HuggingFaceFrequencies.Config, GeometricFrequencies.Config],
)
@pytest.mark.parametrize("base", [0.5, 1.0])
def test_frequency_base_must_exceed_one(table: type[Fig[object]], base: float) -> None:
    config = table()
    config.update(base=base)
    with pytest.raises(ValueError, match="base"):
        config.make()


@pytest.mark.parametrize("field", ["mscale", "mscale_all_dim"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_yarn_rejects_nonfinite_mscale(field: str, value: float) -> None:
    config = YarnScaling.Config()
    if field == "mscale":
        config.mscale = value
    else:
        config.mscale_all_dim = value
    with pytest.raises(ValueError, match=rf"^{field} must be finite; got {value}\.$"):
        config.make()


def test_yarn_rejects_zero_scale_denominator() -> None:
    config = YarnScaling.Config(factor=math.e, mscale_all_dim=-10.0)
    with pytest.raises(
        ValueError,
        match=r"^mscale_all_dim produces a zero attention-scale denominator\.$",
    ):
        config.make()


@pytest.mark.parametrize(
    "table",
    [HuggingFaceFrequencies.Config, GeometricFrequencies.Config],
)
def test_frequency_base_just_above_one_is_accepted(table: type[Fig[object]]) -> None:
    config = table()
    config.update(base=1.5)
    built = config.make()
    assert isinstance(built, (HuggingFaceFrequencies, GeometricFrequencies))
    assert built.base == 1.5


def test_rope_mixed_reset_builds_its_frequencies_on_the_module_device() -> None:
    class _RecordingTable:
        class Config(Fig["_RecordingTable"]):
            pass

        def __init__(self, config: Config) -> None:
            del config
            self.devices: list[torch.device] = []

        def __call__(
            self,
            *,
            channels: int,
            device: torch.device,
        ) -> tuple[Tensor, float]:
            self.devices.append(device)
            return torch.ones(channels // 2, device=device), 1.0

    config = RoPEMixed.Config()
    config.channels_head = [4, 6]
    config.num_heads = 3
    config.learnable = True
    config.frequencies = _RecordingTable.Config()
    model = config.make().to("meta")
    tables = model._frequencies
    for table in tables:
        assert isinstance(table, _RecordingTable)
        table.devices.clear()
    model.reset_parameters()
    for table in tables:
        assert isinstance(table, _RecordingTable)
        assert table.devices == [torch.device("meta")]
    assert all(f.device == torch.device("meta") for f in model._inv_freqs)
    assert [tuple(f.shape) for f in model._inv_freqs] == [(3, 2), (3, 3)]


def test_yarn_from_hf_reads_every_setting_and_defaults_the_absent_ones() -> None:
    read = YarnScaling.Config.from_hf(
        {
            "rope_scaling": {
                "type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 8_192,
                "beta_fast": 3.0,
                "beta_slow": 0.5,
                "mscale": 0.75,
                "mscale_all_dim": 0.25,
            },
        },
    )
    expected = YarnScaling.Config()
    expected.factor = 2.0
    expected.original_max_position_embeddings = 8_192
    expected.beta_fast = 3.0
    expected.beta_slow = 0.5
    expected.mscale = 0.75
    expected.mscale_all_dim = 0.25
    assert read == expected

    defaulted = YarnScaling.Config.from_hf(
        {"rope_scaling": {"type": "yarn", "factor": 2.0}},
    )
    expected = YarnScaling.Config()
    expected.factor = 2.0
    assert defaulted == expected


def test_rope_sum_rejects_broadcastable_unequal_widths() -> None:
    with pytest.raises(ValueError, match="uniform"):
        RoPE.Config([2, 4], reduction_mode="sum").make()


@pytest.mark.parametrize("interleave", [False, True])
def test_rope_rotation_rejects_excess_width(interleave: bool) -> None:
    query = torch.randn(2, 3, 4, 6)
    # RoPE.forward emits one shared head: [S, 1, D_rot / 2].
    factors = torch.ones(3, 1, 5)
    with pytest.raises(ValueError, match=r"^cos/sin cover more channels than q/k\.$"):
        RoPE.rotate(query, query, factors, factors, interleave=interleave)


def test_rope_factor_dtype_follows_module_cast() -> None:
    model = RoPE.Config(4).make().to(torch.bfloat16)
    assert model(torch.arange(3))[0].dtype == torch.bfloat16


@pytest.mark.gpu_torch_cuda
def test_rope_mixed_reset_on_cuda_default_device() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    model = RoPEMixed.Config([4, 6], num_heads=3, learnable=True).make().cuda()
    state_keys = tuple(model.state_dict())
    count = sum(parameter.numel() for parameter in model.parameters())
    with torch.device("cuda"):
        model.reset_parameters()
    assert all(frequency.device.type == "cuda" for frequency in model._base_inv_freqs)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert tuple(model.state_dict()) == state_keys
    assert sum(parameter.numel() for parameter in model.parameters()) == count
    assert all("_base_inv_freq" not in key for key in state_keys)


def test_rope_mixed_double_keeps_parameter_dtype() -> None:
    model = RoPEMixed.Config(4, num_heads=3, learnable=True).make().double()
    assert all(parameter.dtype == torch.float64 for parameter in model.parameters())


def test_rope_rejects_an_unknown_reduction_mode_at_forward() -> None:
    model = RoPE.Config(4).make()
    # The constructor accepts only the Literal; a mode from unchecked data reaches here.
    model.reduction_mode = _unchecked_mode("max")
    with pytest.raises(ValueError, match=r"Unknown self\.reduction_mode='max'"):
        model(torch.arange(3))


def _unchecked_mode(mode: str) -> Literal["cat", "sum"]:
    """Return ``mode`` as a reduction mode without checking it."""
    return cast(Literal["cat", "sum"], mode)


def test_frozen_rope_mixed_materializes_its_fixed_frequencies_from_meta() -> None:
    model = RoPEMixed.Config([4, 0], num_heads=3).make().to("meta")
    model.to_empty(device="cpu")
    assert all(f.device == torch.device("cpu") for f in model._inv_freqs)
    assert model._inv_freqs[0].shape == (3, 2)
    assert not model._inv_freqs[0].requires_grad
    model.reset_parameters()
    assert torch.isfinite(model._inv_freqs[0]).all()


def test_rope_mixed_materialization_resets_valid_frequencies() -> None:
    model = RoPEMixed.Config(4, num_heads=3, learnable=True).make().to("meta")
    model.to_empty(device="cpu")
    model.reset_parameters()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert torch.equal(model._base_inv_freqs[0], RoPE.Config(4).make()._inv_freqs[0])


@pytest.mark.parametrize("key", ["rope_parameters", "rope_scaling"])
@pytest.mark.parametrize("type_key", ["type", "rope_type"])
def test_yarn_from_hf_reads_either_alias(key: str, type_key: str) -> None:
    yarn = YarnScaling.Config.from_hf(
        {key: {type_key: "yarn", "factor": 2.0, "beta_fast": 3.0}},
    )
    assert yarn is not None
    assert (yarn.factor, yarn.beta_fast, yarn.beta_slow) == (2.0, 3.0, 1.0)


def test_yarn_from_hf_accepts_matching_aliases() -> None:
    settings = {"type": "yarn", "factor": 2.0}
    yarn = YarnScaling.Config.from_hf(
        {"rope_parameters": settings, "rope_scaling": settings},
    )
    assert yarn is not None
    assert yarn.factor == 2.0


def test_yarn_from_hf_rejects_conflicting_aliases() -> None:
    with pytest.raises(
        ValueError,
        match=r"^rope_parameters and rope_scaling disagree\.$",
    ):
        YarnScaling.Config.from_hf(
            {
                "rope_parameters": {"type": "yarn", "factor": 2.0},
                "rope_scaling": {"type": "yarn", "factor": 3.0},
            },
        )


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"rope_parameters": None, "rope_scaling": None},
        {"rope_parameters": {"rope_theta": 1e6}},
        {"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}},
    ],
)
def test_yarn_from_hf_is_none_for_an_unscaled_rotary(config: dict[str, object]) -> None:
    assert YarnScaling.Config.from_hf(config) is None


@pytest.mark.parametrize(
    "scaling",
    [False, [], "yarn", {"type": []}, {"factor": 2.0}, {"type": "yarn"}],
)
def test_yarn_from_hf_rejects_malformed_settings(scaling: object) -> None:
    with pytest.raises(TypeError):
        YarnScaling.Config.from_hf({"rope_scaling": scaling})


def test_yarn_from_hf_rejects_other_scalings() -> None:
    with pytest.raises(ValueError, match="only yarn"):
        YarnScaling.Config.from_hf({"rope_scaling": {"type": "linear", "factor": 2.0}})


def _interleaved(sections: tuple[int, ...]) -> RoPE.Config:
    """Return a 16-channel rotary whose axes interleave their channels."""
    return RoPE.Config(
        16,
        reduction_mode="sum",
        frequencies=[
            InterleavedFrequencies.Config(axis=axis, sections=sections)
            for axis in range(len(sections))
        ],
    )


class _RecordedFrequencies:
    """A frequency table recording the device each build is asked for."""

    MSCALE: Final = 1.5

    class Config(Fig["_RecordedFrequencies"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config
        self.devices: list[torch.device] = []

    def __call__(self, *, channels: int, device: torch.device) -> tuple[Tensor, float]:
        self.devices.append(device)
        return torch.arange(channels // 2, dtype=torch.float32, device=device), (
            _RecordedFrequencies.MSCALE
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
