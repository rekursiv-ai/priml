"""Tests for softcap module."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.linear import Linear
from priml.model.softcap import SoftCap
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_softcap_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="soft_cap",
        config=SoftCap.Config(cap=2.0, channels_in=4, channels_out=4),
    )


def test_softcap_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="soft_cap",
        build_module=SoftCap.Config(cap=2.0, channels_in=4, channels_out=4).make,
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
    )


def test_softcap_infers_either_channel_boundary() -> None:
    assert SoftCap.Config(channels_in=4).finalize().channels_out == 4
    assert SoftCap.Config(channels_out=8).finalize().channels_in == 8


def test_softcap_bounds_output() -> None:
    m = SoftCap.Config(cap=5.0, channels_in=4, channels_out=4).make()
    # Saturating tanh reaches exactly 1.0 in float32, so the bound is closed.
    out = m(torch.randn(8, 4) * 100.0)
    assert out.abs().max() <= 5.0


def test_softcap_scales_before_the_cast_and_the_cap() -> None:
    config = SoftCap.Config(3, 5, cap=2.0, scale=0.3)
    config.inner = Linear.Config(dtype=torch.bfloat16)
    head = config.make()
    x = torch.randn(7, 3).bfloat16()
    scaled = head.inner(x) * 0.3
    assert torch.equal(head.projected(x), scaled.float())
    assert torch.equal(head(x), torch.tanh(scaled.float() / 2) * 2)


def test_softcap_rejects_a_non_positive_or_infinite_scale() -> None:
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(
            ValueError,
            match=r"^scale must be finite and positive; got",
        ):
            SoftCap.Config(3, 5, scale=bad).make()


def test_softcap_rejects_non_positive_or_infinite_cap() -> None:
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite and positive"):
            SoftCap.Config(cap=bad, channels_in=4, channels_out=4).make()


def test_softcap_rejects_integer_dtype() -> None:
    """An integer ``dtype`` silently severs the gradient, so it must raise.

    ``Tensor.to(torch.int64)`` is not differentiable: the cast returns a leaf
    with ``requires_grad=False``, so the wrapped projection stops training
    while the forward pass keeps producing plausible values -- measured as
    ``requires_grad`` False on the output of an otherwise ordinary readout.
    """
    with pytest.raises(ValueError, match="floating point"):
        SoftCap.Config(cap=5.0, channels_in=4, channels_out=4, dtype=torch.int64).make()


@pytest.mark.parametrize("cast", [None, torch.float64])
def test_softcap_traces_and_follows_its_input_device(cast: torch.dtype | None) -> None:
    config = SoftCap.Config()
    config.channels_in = 4
    config.channels_out = 5
    config.dtype = cast
    module = config.make()
    tokens = torch.randn(2, 3, 4, requires_grad=True)
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


def test_softcap_casts_to_its_dtype_and_accepts_a_cap_below_one() -> None:
    config = SoftCap.Config()
    config.cap = 0.5
    config.channels_in = 4
    config.channels_out = 6
    config.dtype = torch.float64
    out = config.make()(torch.randn(2, 4) * 100.0)
    assert out.dtype == torch.float64
    assert out.abs().max() <= 0.5


def test_softcap_keeps_gradient_at_default_dtype() -> None:
    m = SoftCap.Config(cap=5.0, channels_in=4, channels_out=4).make()
    out = m(torch.randn(2, 4))
    assert out.requires_grad
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_softcap_reset_reinitializes_the_wrapped_projection() -> None:
    m = SoftCap.Config(cap=5.0, channels_in=4, channels_out=6).make()
    inner = m.inner
    assert isinstance(inner, Linear)
    with torch.no_grad():
        inner.weight.zero_()
    m.reset_parameters()
    assert inner.weight.count_nonzero() > 0


@pytest.mark.parametrize(
    ("cast", "dtype"),
    [
        (torch.float32, torch.bfloat16),
        (None, torch.bfloat16),
        (None, torch.float64),
        (torch.float64, torch.float32),
    ],
)
def test_softcap_output_takes_its_cast_else_the_input_dtype(
    cast: torch.dtype | None,
    dtype: torch.dtype,
) -> None:
    config = SoftCap.Config()
    config.channels_in = 4
    config.channels_out = 5
    config.dtype = cast
    module = config.make().to(dtype)
    output = module(torch.randn(2, 3, 4, dtype=dtype))
    assert output.dtype == (cast or dtype)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
