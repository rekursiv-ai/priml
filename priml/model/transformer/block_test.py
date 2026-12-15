r"""Tests for ``TransformerBlock``, including bit-for-bit golden coverage.

Regenerate after an intentional numeric change::

    uv --quiet run --frozen pytest \ --regenerate-b4b
        priml/model/transformer/block_test.py

Run through ``pytest``: the priml ``conftest.py`` sets ``MKL_CBWR`` and caps
math threads before torch imports. Minting from bare Python skips that setup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, override
from unittest.mock import Mock, patch

import warnings

from configgle import Fig
from torch.utils.checkpoint import checkpoint as real_checkpoint

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.kvcache import KVCache, alloc_layer_cache
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.special import Skip
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import assert_bfb_against_golden, bfb_devices, move_to_device
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def _canonical_config() -> TransformerBlock.Config:
    return TransformerBlock.Config(
        channels_in=16,
        attn=Attention.Config(num_heads=2, channels_head=8),
    )


def test_transformer_block_config_pprint() -> None:
    assert_pprint_golden(
        test_file=__file__,
        name="transformer_block",
        config=_canonical_config(),
    )


def test_transformer_block_prenorm():
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
        prenorm=True,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


def test_transformer_block_postnorm():
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
        prenorm=False,
    ).make()
    x = torch.randn(2, 8, 64)
    out = m(x)
    assert out.shape == (2, 8, 64)


@pytest.mark.parametrize("prenorm", [True, False])
def test_transformer_block_cached(prenorm: bool) -> None:
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16, causal=True),
        prenorm=prenorm,
        depth_index=((0, 1),),
    ).make()
    assert isinstance(m.attn, Attention)
    cache = alloc_layer_cache(m, batch=2, max_seq=8)
    x = torch.randn(2, 8, 64)

    out = m(x, cache=cache, window=3)

    assert out.shape == (2, 8, 64)
    state = cache[m.depth_index]
    assert isinstance(state, KVCache)
    assert state.length == 8
    assert torch.equal(out, m(x, window=3))


def test_a_checkpointed_block_with_a_cache_writes_each_key_once() -> None:
    """Recomputation in backward would append the same keys a second time."""
    block = TransformerBlock.Config(
        channels_in=16,
        attn=Attention.Config(num_heads=2, channels_head=8, causal=True),
        depth_index=((0, 1),),
        checkpoint=True,
    ).make()
    cache = alloc_layer_cache(block, batch=2, max_seq=8)
    x = torch.randn(2, 3, 16, requires_grad=True)

    block(x, cache=cache).sum().backward()

    state = cache[block.depth_index]
    assert isinstance(state, KVCache)
    assert (state.length, state.seen) == (3, 3)


def test_transformer_block_forwards_cache_to_open_attention_kwargs() -> None:
    model = TransformerBlock.Config(channels_in=16, attn=Linear.Config(16, 16)).make()

    output = model(torch.randn(2, 3, 16), cache={})
    assert output.shape == (2, 3, 16)


class _CachedAttention(torch.nn.Module):
    def reset_parameters(self) -> None:
        pass

    @override
    def forward(self, x: torch.Tensor, *, cache: object, marker: str) -> torch.Tensor:
        assert marker == "forwarded"
        assert cache == {}
        return torch.full_like(x, 2)


class _MarkerModule(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.value = value

    def reset_parameters(self) -> None:
        pass

    @override
    def forward(self, x: torch.Tensor, *, marker: str) -> torch.Tensor:
        assert marker == "forwarded"
        return x + self.value


@pytest.mark.parametrize("prenorm", [True, False])
def test_transformer_block_cached_forwards_kwargs_and_residuals(prenorm: bool) -> None:
    model = TransformerBlock.Config(
        channels_in=4,
        attn=Attention.Config(num_heads=2, channels_head=2),
        prenorm=prenorm,
    ).make()
    model.attn = _CachedAttention()
    model.norm1 = _MarkerModule(5)
    model.norm2 = _MarkerModule(7)
    model.ffn = _MarkerModule(3)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    output = model(x, cache={}, marker="forwarded")

    if prenorm:
        expected = 2 * x + 14
    else:
        expected = 2 * x + 24
    assert torch.equal(output, expected)


@pytest.mark.parametrize("prenorm", [True, False])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_an_uncached_call_sends_no_cache_to_a_mixer_without_one(
    prenorm: bool,
    checkpoint: bool,
) -> None:
    """A recurrent or value-gated mixer has no ``cache`` parameter to receive."""
    model = TransformerBlock.Config(
        channels_in=4,
        attn=Attention.Config(num_heads=2, channels_head=2),
        prenorm=prenorm,
        checkpoint=checkpoint,
    ).make()
    model.attn = _MarkerModule(2)
    model.norm1 = _MarkerModule(5)
    model.norm2 = _MarkerModule(7)
    model.ffn = _MarkerModule(3)
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).requires_grad_()

    output = model(x, marker="forwarded")

    # Each marker adds its value; both orders land on the same affine map.
    torch.testing.assert_close(output, 4 * x + 24)


@pytest.mark.parametrize("prenorm", [True, False])
def test_transformer_block_leaves_a_memory_to_the_blocks_that_cross_attend(
    prenorm: bool,
) -> None:
    """A stack hands ``memory`` to every block; this block's attention reads ``x``.

    Handed the memory, its ``Attention`` would attend to it instead, silently.
    """
    block = TransformerBlock.Config(
        channels_in=12,
        attn=Attention.Config(num_heads=2),
        prenorm=prenorm,
    ).make()
    x, memory = torch.randn(3, 4, 12), torch.randn(3, 5, 12)
    torch.testing.assert_close(block(x, memory=memory), block(x))


def test_transformer_block_cached_leaves_a_memory_alone() -> None:
    block = TransformerBlock.Config(
        channels_in=12,
        attn=Attention.Config(num_heads=2, causal=True),
        depth_index=((0, 1),),
    ).make()
    assert isinstance(block.attn, Attention)
    x, memory = torch.randn(3, 4, 12), torch.randn(3, 5, 12)
    with_memory = block(
        x,
        cache=alloc_layer_cache(block, batch=3, max_seq=7),
        memory=memory,
    )
    without = block(x, cache=alloc_layer_cache(block, batch=3, max_seq=7))
    torch.testing.assert_close(with_memory, without)


def test_transformer_block_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
    ).make()
    resetters: list[Mock] = []
    for module in (m.attn, m.ffn, m.norm1, m.norm2):
        reset = Mock()
        monkeypatch.setattr(module, "reset_parameters", reset)
        resetters.append(reset)

    m.reset_parameters()

    for reset in resetters:
        reset.assert_called_once_with()


def test_transformer_block_config_reports_attention_dimensions() -> None:
    config = TransformerBlock.Config(
        channels_in=16,
        attn=Attention.Config(num_heads=2, channels_head=8),
    )
    assert config.num_heads == 2
    assert config.channels_head == 8


def test_transformer_block_config_refuses_to_invent_attention_dimensions() -> None:
    """An attention that declares no heads has none to report.

    A stack sizing shared rotary factors or value tables off one layer would
    otherwise build them to a width the attention never stated.
    """
    unheaded = TransformerBlock.Config(channels_in=16, attn=Linear.Config(16, 16))
    with pytest.raises(AttributeError, match="num_heads"):
        _ = unheaded.num_heads
    with pytest.raises(AttributeError, match="channels_head"):
        _ = unheaded.channels_head


def test_transformer_block_infers_input_width_from_output() -> None:
    model = TransformerBlock.Config(
        channels_out=16,
        attn=Attention.Config(num_heads=2, channels_head=8),
    ).make()

    assert model(torch.randn(2, 4, 16)).shape == (2, 4, 16)


def test_transformer_block_rejects_width_changing_config() -> None:
    config = TransformerBlock.Config(
        channels_in=16,
        channels_out=8,
        attn=Attention.Config(num_heads=2, channels_head=8),
    )
    with pytest.raises(ValueError, match="channels_in=16 must equal channels_out=8"):
        config.make()


@pytest.mark.parametrize("channels_out", [1, 4])
def test_transformer_block_rejects_ffn_output_width(channels_out: int) -> None:
    config = TransformerBlock.Config()
    config.channels_in = 8
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_out = channels_out
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "TransformerBlock.Config" in config.pformat(hide_default_values=False)
    with pytest.raises(ValueError, match=r"ffn\.channels_out"):
        config.make()


def test_transformer_block_rejects_attention_output_width() -> None:
    config = TransformerBlock.Config(
        channels_in=8,
        attn=Attention.Config(
            num_heads=1,
            channels_in=4,
            channels_head=8,
            channels_out=4,
        ),
    )
    with pytest.raises(ValueError, match=r"attn\.channels_out"):
        config.make()


def test_transformer_block_depth_propagation():
    cfg = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
        depth_index=((5, 6),),
    ).finalize()
    assert isinstance(cfg.ffn, SwiGLU.Config)
    assert cfg.ffn.depth_index == ((5, 6),)


def test_block_depth_reaches_a_wrapped_child_and_spares_a_stated_one() -> None:
    """A wrapper's depth lands on what it wraps; a child's own depth survives."""
    config = TransformerBlock.Config()
    config.channels_in = 8
    config.depth_index = ((5, 6),)
    config.attn = Skip.Config()
    config.attn.inner = Attention.Config()
    config.attn.inner.num_heads = 2
    config.ffn = SwiGLU.Config()
    config.ffn.depth_index = ((1, 2),)

    finalized = config.finalize()

    assert isinstance(finalized.attn, Skip.Config)
    assert isinstance(finalized.attn.inner, Attention.Config)
    assert finalized.attn.inner.depth_index == ((5, 6),)
    assert isinstance(finalized.ffn, SwiGLU.Config)
    assert finalized.ffn.depth_index == ((1, 2),)


def test_block_pushes_its_width_into_a_child_stating_one_side_alone() -> None:
    """Neither width is inferred from the other by a child that declares one."""

    class OneSided(torch.nn.Module):
        class InputWidth(Fig["OneSided"]):
            channels_in: int = -1
            """Input width."""

        class OutputWidth(Fig["OneSided"]):
            channels_out: int = -1
            """Output width."""

        def __init__(self, config: InputWidth | OutputWidth) -> None:
            del config
            super().__init__()

        def reset_parameters(self) -> None:
            pass

        @override
        def forward(self, x: torch.Tensor, **kwargs: object) -> torch.Tensor:
            del kwargs
            return x

    config = TransformerBlock.Config()
    config.channels_in = 6
    config.attn = Attention.Config()
    config.attn.num_heads = 2
    config.norm1 = OneSided.InputWidth()
    config.norm2 = OneSided.OutputWidth()

    finalized = config.finalize()

    assert isinstance(finalized.norm1, OneSided.InputWidth)
    assert finalized.norm1.channels_in == 6
    assert isinstance(finalized.norm2, OneSided.OutputWidth)
    assert finalized.norm2.channels_out == 6


def test_transformer_block_preserves_explicit_child_configuration() -> None:
    config = TransformerBlock.Config(
        channels_in=16,
        norm1=RMSNorm.Config(channels_in=7, channels_out=7),
        ffn=SwiGLU.Config(shard="rowwise", depth_index=((1, 2),)),
    )

    finalized = config.copy_tree().finalize()

    assert isinstance(finalized.norm1, RMSNorm.Config)
    assert finalized.norm1.channels_in == 7
    assert isinstance(finalized.ffn, SwiGLU.Config)
    assert finalized.ffn.shard == "rowwise"
    assert finalized.ffn.depth_index == ((1, 2),)
    # The norm owns its width: it raises from torch at the shape it was built
    # for, which the block could not have named.
    with pytest.raises(RuntimeError, match="normalized_shape"):
        config.make()(torch.randn(2, 3, 16))


def test_block_checkpoint_skipped_under_eval():
    """``checkpoint=True`` must NOT wrap the block in ``torch.utils.checkpoint``.

    When grad is off (eval / ``no_grad`` / ``inference_mode``).

        Wrapping a block in ``torch.utils.checkpoint`` under ``inference_mode`` can
        deadlock a multi-rank eval, and checkpointing saves no memory without a
        backward, so the grad-mode gate must skip it. Patches ``torch_checkpoint`` to
        fail if called, then forwards under both eval contexts.
    """
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
        checkpoint=True,
    ).make()
    x = torch.randn(2, 8, 64)

    def _boom(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("torch_checkpoint must not run under eval (grad off)")

    for ctx in (torch.no_grad, torch.inference_mode):
        with patch("priml.model.transformer.block.torch_checkpoint", _boom), ctx():
            out = m(x)
            assert out.shape == (2, 8, 64)


def test_block_checkpoint_wraps_under_grad():
    """With grad enabled, ``checkpoint=True`` does enter ``torch_checkpoint``."""
    m = TransformerBlock.Config(
        channels_in=64,
        attn=Attention.Config(num_heads=4, channels_head=16),
        checkpoint=True,
    ).make()
    x = torch.randn(2, 8, 64, requires_grad=True)
    spy = Mock(wraps=real_checkpoint)

    with patch("priml.model.transformer.block.torch_checkpoint", spy):
        out = m(x)
        out.sum().backward()
    assert spy.call_count > 0, "checkpoint=True did not checkpoint during training"


# The harness stores the randomized state_dict, so the golden's size is the parameter
# count. Narrowing the residual, attention, and FFN widths leaves every numerical
# path intact and keeps the golden small.
@pytest.mark.parametrize("device", bfb_devices(), ids=str)
def test_transformer_block_bfb(device: str) -> None:
    config = _canonical_config()
    config.channels_in = 4
    assert isinstance(config.attn, Attention.Config)
    config.attn.channels_in = 4
    config.attn.channels_head = 2
    assert isinstance(config.ffn, SwiGLU.Config)
    config.ffn.channels_hidden = 2
    config.ffn.round_to = 1
    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="transformer_block",
        build_module=lambda: config.make().to(device),
        build_input=lambda: move_to_device(weyl_randn(2, 3, 4), device),
        seed=0,
    )


def test_block_traces_on_meta_and_places_on_the_accelerator() -> None:
    config = TransformerBlock.Config(
        channels_in=16,
        attn=Attention.Config(
            num_heads=2,
            channels_head=8,
            attn_kernel=SdpaNaive.Config(),
        ),
        ffn=SwiGLU.Config(channels_hidden=32, round_to=1),
        norm1=RMSNorm.Config(elementwise_affine=True),
    )
    module = config.make()
    x = torch.randn(2, 8, 16)
    assert cost(config, x).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, x)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
