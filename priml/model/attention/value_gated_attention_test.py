"""Tests for attention module."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

import math

from configgle import PartialConfig
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.rope import RoPE
from priml.model.attention.value_gated_attention import (
    DropoutSdpaCausal,
    SdpaCausal,
    ValueGatedAttention,
    sdpa_attention,
)
from priml.model.norm import RMSNorm
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_value_gated_attention_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="value_gated_attention",
        config=ValueGatedAttention.Config(
            channels_in=16,
            num_heads=2,
            channels_head=8,
            gate_channels=4,
            window=4,
        ),
    )


def test_value_gated_attention_builds_each_projection_at_its_own_width() -> None:
    """The inner width differs from the stream's, so no width can be inferred."""
    config = ValueGatedAttention.Config()
    config.channels_in = 6
    config.num_heads = 2
    config.channels_head = 4
    config.gate_channels = 3
    config.init_weight = torch.nn.init.ones_

    attention = config.make()

    for projection in (attention.proj_q, attention.proj_k, attention.proj_v):
        assert projection.weight.shape == (2 * 4, 6)
        assert projection.bias is None
        assert torch.equal(projection.weight, torch.ones(2 * 4, 6))
    assert attention.proj_out.bias is None
    assert torch.equal(attention.proj_out.weight, torch.zeros(6, 2 * 4))
    assert attention.value_gate is not None
    assert attention.value_gate.bias is None
    assert torch.equal(attention.value_gate.weight, torch.zeros(2, 3))


def test_value_gated_attention_names_a_gate_wider_than_its_input() -> None:
    config = ValueGatedAttention.Config()
    config.channels_in = 8
    config.num_heads = 2
    config.channels_head = 4
    config.gate_channels = 9

    with pytest.raises(ValueError, match="gate_channels") as error:
        config.make()
    assert str(error.value) == (
        "gate_channels=9 must be at most channels_in=8; the gate reads "
        "that many leading channels of the layer input."
    )


def test_value_gated_attention_forwards_the_open_message_bus() -> None:
    messages: list[object] = []

    def kernel(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        message: object,
        **kwargs: object,
    ) -> Tensor:
        del k, v, kwargs
        messages.append(message)
        return q

    attention = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=4,
        window=4,
        kernel=PartialConfig(kernel),
    ).make()
    message = object()
    cos_sin = RoPE.Config(channels_head=8).make()(torch.arange(4))

    attention(torch.randn(2, 4, 16), cos_sin=cos_sin, message=message)

    assert messages == [message]


def test_value_gated_attention_keeps_the_block_cache_from_its_kernel() -> None:
    """A block hands every attention ``cache``; a window-only kernel never sees it."""
    attention = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=4,
        window=4,
        kernel=PartialConfig(sdpa_attention),
    ).make()
    x = torch.randn(2, 4, 16)
    cos_sin = RoPE.Config(channels_head=8).make()(torch.arange(4))

    assert torch.equal(
        attention(x, cos_sin=cos_sin, cache=None),
        attention(x, cos_sin=cos_sin),
    )
    with pytest.raises(TypeError, match="ValueGatedAttention keeps no decode cache"):
        attention(x, cos_sin=cos_sin, cache={})


def test_value_gated_attention_preserves_zero_window() -> None:
    windows: list[int] = []

    def kernel(
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        window: int,
        **kwargs: object,
    ) -> Tensor:
        del k, v, kwargs
        windows.append(window)
        return q

    config = ValueGatedAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.window = 0
    config.kernel = PartialConfig(kernel)
    config.make()(torch.randn(2, 4, 16), cos_sin=RoPE.Config(8).make()(torch.arange(4)))
    assert windows == [0]


def test_value_gated_attention_zero_window_output_is_its_own_value() -> None:
    config = ValueGatedAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.window = 0
    attention = config.make()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        attention.proj_out.weight.copy_(torch.eye(16))
        x = torch.randn(2, 4, 16)
        expected = attention.proj_v(x)
        actual = attention(x, cos_sin=RoPE.Config(8).make()(torch.arange(4)))
    assert torch.equal(actual, expected)


def test_value_gated_attention_adds_the_gated_value_embedding() -> None:
    """A fresh gate is ``2 * sigmoid(0) == 1``, so the embedding adds unchanged."""
    config = ValueGatedAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.window = 0
    attention = config.make()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        attention.proj_out.weight.copy_(torch.eye(16))
        x = torch.randn(2, 3, 16)
        value_embedding = torch.randn(2, 3, 16)
        expected = attention.proj_v(x) + value_embedding
        actual = attention(
            x,
            cos_sin=RoPE.Config(8).make()(torch.arange(3)),
            value_embedding=value_embedding,
        )
    assert torch.equal(actual, expected)


def test_value_gated_attention_ungated_reset() -> None:
    attention = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=-1,
        gated=False,
    ).make()

    attention.reset_parameters()
    assert attention.value_gate is None


def test_value_gated_attention_ungated_rejects_a_value_embedding() -> None:
    attention = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=-1,
        gated=False,
    ).make()
    x = torch.randn(2, 4, 16)
    cos_sin = RoPE.Config(channels_head=8).make()(torch.arange(4))

    with pytest.raises(ValueError, match="gated=False"):
        attention(x, cos_sin=cos_sin, value_embedding=x)


@pytest.mark.parametrize(("depth", "window"), [(0, 4), (3, 8)])
def test_value_gated_attention_window_follows_the_layer_pattern(
    depth: int,
    window: int,
) -> None:
    config = ValueGatedAttention.Config(
        channels_out=16,
        channels_head=8,
        gate_channels=4,
        max_seq_len=8,
        depth_index=((depth, 4),),
    ).finalize()

    assert (config.channels_in, config.num_heads, config.window) == (16, 2, window)


def test_value_gated_attention_derives_a_window_only_when_it_can() -> None:
    """A set window stays; an unset one needs a context and a stack position.

    A one-token context is the shortest ``finalize`` derives from; an L layer
    takes all of it.
    """
    config = ValueGatedAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.depth_index = ((3, 4),)
    config.max_seq_len = 0
    assert config.finalized().window == -1
    config.max_seq_len = 1
    assert config.finalized().window == 1
    config.max_seq_len = 8
    config.window = 3
    assert config.finalized().window == 3
    config.window = -1
    config.depth_index = ()
    assert config.finalized().window == -1


def test_value_gated_attention_derives_heads_from_a_positive_head_width() -> None:
    """One channel is the narrowest head ``finalize`` derives a count from."""
    config = ValueGatedAttention.Config()
    config.channels_in = 6
    config.gate_channels = 4
    config.channels_head = 0
    assert config.finalized().num_heads == -1
    config.channels_head = 1
    assert config.finalized().num_heads == 6


def test_value_gated_attention_reads_only_minus_one_as_the_whole_stream() -> None:
    """A one-channel gate is a width, not the sentinel ``finalize`` replaces."""
    config = ValueGatedAttention.Config()
    config.channels_in = 6
    config.channels_head = 3
    config.gate_channels = -1
    assert config.finalized().gate_channels == 6
    config.gate_channels = 1
    assert config.finalized().gate_channels == 1
    config.gate_channels = -2
    assert config.finalized().gate_channels == -2


def test_value_gated_attention_with_no_width_stays_unset() -> None:
    config = ValueGatedAttention.Config(channels_head=8).finalize()
    assert (config.channels_in, config.channels_out) == (-1, -1)


def test_value_gated_attention_reset_initializes_affine_qk_norms() -> None:
    attention = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=4,
        norm_qk=RMSNorm.Config(elementwise_affine=True),
    ).make()
    assert isinstance(attention.norm_q, RMSNorm)
    assert isinstance(attention.norm_k, RMSNorm)
    assert attention.norm_q.weight is not None
    assert attention.norm_k.weight is not None
    with torch.no_grad():
        attention.norm_q.weight.fill_(float("nan"))
        attention.norm_k.weight.fill_(float("nan"))

    attention.reset_parameters()

    assert torch.equal(attention.norm_q.weight, torch.ones(8))
    assert torch.equal(attention.norm_k.weight, torch.ones(8))


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (ValueGatedAttention.Config(channels_in=16, channels_head=7), "must be even"),
        (ValueGatedAttention.Config(channels_in=15, channels_head=8), "not divisible"),
        (
            ValueGatedAttention.Config(
                channels_in=16,
                num_heads=2,
                channels_head=8,
                gate_channels=17,
            ),
            "at most channels_in",
        ),
    ],
)
def test_value_gated_attention_invalid_config_prints_before_make_rejects(
    config: ValueGatedAttention.Config,
    match: str,
) -> None:
    rendered = config.pformat(hide_default_values=False)

    assert "ValueGatedAttention.Config" in rendered
    with pytest.raises(ValueError, match=match):
        config.make()


@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_value_gated_attention_bfb(device: str, regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="value_gated_attention",
        build_module=lambda: (
            ValueGatedAttention.Config(
                channels_in=4,
                num_heads=2,
                channels_head=2,
                gate_channels=2,
                window=2,
            )
            .make()
            .to(device)
        ),
        build_input=lambda: weyl_randn(2, 3, 4),
        seed=0,
        run=lambda module, x: cast(ValueGatedAttention, module)(
            x,
            cos_sin=RoPE.Config(2).make()(torch.arange(3)),
            value_embedding=x,
        ),
    )


def _run_gated(module: nn.Module, x: Tensor) -> Tensor:
    return cast(ValueGatedAttention, module)(
        x,
        cos_sin=RoPE.Config(8).make().to(x.device)(torch.arange(x.shape[-2])),
        value_embedding=x,
    )


def test_value_gated_attention_traces_and_places() -> None:
    config = ValueGatedAttention.Config(
        channels_in=16,
        num_heads=2,
        channels_head=8,
        gate_channels=4,
        window=4,
        kernel=SdpaNaive.Config(),
    )
    module = config.make()
    x = torch.randn(2, 8, 16)
    keywords = {"cos_sin": RoPE.Config(8).make()(torch.arange(8)), "value_embedding": x}

    assert cost(config, x, keywords=keywords).params == sum(
        p.numel() for p in module.parameters()
    )


@pytest.mark.parametrize("window", [-1, 1])
def test_sdpa_attention_matches_masked_softmax_over_leading_batch_axes(
    window: int,
) -> None:
    """Heads stay on axis -2 however many batch axes lead; unbounded stays causal."""
    q, k, v = (torch.randn(2, 3, 5, 6, 4) for _ in range(3))
    reach = torch.arange(5)[:, None] - torch.arange(5)
    hidden = reach < 0
    if window >= 0:
        hidden |= reach > window
    scores = torch.einsum("...qhc,...khc->...hqk", q, k) * 4**-0.5
    weights = scores.masked_fill(hidden, -math.inf).softmax(-1)
    expected = torch.einsum("...hqk,...khc->...qhc", weights, v)

    torch.testing.assert_close(sdpa_attention(q, k=k, v=v, window=window), expected)


@pytest.mark.parametrize("window", [-1, 2])
def test_dropout_kernel_drops_attention_weights_only_in_training(window: int) -> None:
    q, k, v = torch.randn(3, 2, 5, 6, 4).unbind(0)
    kernel = DropoutSdpaCausal.Config(dropout=0.5).make()
    kernel.eval()
    plain = SdpaCausal.Config().make()(q, k, v, window=window)
    assert torch.equal(kernel(q, k, v, window=window), plain)
    kernel.train()
    torch.manual_seed(0)
    dropped = kernel(q, k, v, window=window)
    torch.manual_seed(0)
    expected = sdpa_attention(q, k, v, window=window, dropout_p=0.5)
    assert torch.equal(dropped, expected)
    assert not torch.allclose(dropped, plain)
    assert_forward_placed(
        kernel,
        (q, k, v),
        lambda module, qkv: cast(DropoutSdpaCausal, module)(*qkv, window=window),
    )


@pytest.mark.parametrize("window", [-1, 0, 1, 4])
def test_sdpa_causal_is_placed_through_its_owner(window: int) -> None:
    config = ValueGatedAttention.Config()
    config.channels_in = 16
    config.channels_head = 8
    config.gate_channels = 4
    config.window = window
    assert_forward_placed(config.make(), torch.randn(2, 4, 16), _run_gated)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
