"""Tests for the looped nanochat decoder."""

from __future__ import annotations

from typing import Final

from configgle import Makes2
from torch import Tensor, nn

import pytest
import torch

from priml.baselines.nanochat.looped import BlockMix, LoopedNanoChatLM
from priml.baselines.nanochat.model import NanoChatLM
from priml.cost import cost
from priml.math.probability import weyl_randint
from priml.model.attention.kernel import SdpaNaive
from priml.model.attention.value_gated_attention import ValueGatedAttention
from priml.testing.bfb import randomize_parameters
from priml.testing.devices import assert_forward_placed


VOCAB: Final = 5
SEQ: Final = 3
BATCH: Final = 2
LAYERS: Final = 2


class PassRecordingKernel(SdpaNaive):
    """``SdpaNaive`` that records each pass it is told of."""

    class Config(Makes2["PassRecordingKernel"], SdpaNaive.Config):
        """``SdpaNaive``'s fields."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.passes: list[tuple[int, int]] = []

    def begin_pass(self, index: int, count: int) -> None:
        """Record that pass ``index`` of ``count`` starts."""
        self.passes.append((index, count))


def _config[C: NanoChatLM.Config](config: C) -> C:
    config.vocab_size = VOCAB
    config.max_seq_len = SEQ
    config.channels_in = 4
    config.num_layers = LAYERS
    attention = config.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.window_pattern = "L"
    attention.channels_head = 2
    attention.gate_channels = 2
    return config


def _looped(pass_blocks: list[int] | None) -> LoopedNanoChatLM.Config:
    config = _config(LoopedNanoChatLM.Config())
    config.pass_blocks = pass_blocks
    return config


def _tokens() -> Tensor:
    return weyl_randint(0, VOCAB, (BATCH, SEQ))


def test_at_the_default_order_it_is_nanochat_lm_bit_for_bit() -> None:
    """One seed, the same initialization, forward, and three AdamW updates."""
    torch.manual_seed(0)
    plain = _config(NanoChatLM.Config()).make()
    torch.manual_seed(0)
    looped = _looped(None).make()
    for (name, a), b in zip(
        plain.state_dict().items(),
        looped.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(a, b), name
    optimizers = [torch.optim.AdamW(m.parameters(), lr=0.1) for m in (plain, looped)]
    tokens = _tokens()
    for _ in range(3):
        losses: list[Tensor] = []
        for model, optimizer in zip((plain, looped), optimizers, strict=True):
            loss = model(tokens).square().mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(loss.detach())
        assert torch.equal(losses[0], losses[1])
    for (name, a), b in zip(
        plain.state_dict().items(),
        looped.state_dict().values(),
        strict=True,
    ):
        assert torch.equal(a, b), name


def test_a_pass_order_is_an_untied_stack_holding_copies_of_its_blocks() -> None:
    """Pass ``t`` runs block ``order[t]`` after that block's mix pair."""
    order = [0, 1, 1, 0]
    looped = _looped(order).make()
    randomize_parameters(looped, seed=1, std=0.5)
    untied_config = _config(NanoChatLM.Config())
    untied_config.num_layers = len(order)
    untied = untied_config.make()
    weights = {
        f"blocks.{t}.{name.split('.', 2)[2]}": value
        for t, block in enumerate(order)
        for name, value in looped.state_dict().items()
        if name.startswith(f"blocks.{block}.")
    }
    for part in ("running", "original"):
        weights[f"mix.{part}"] = looped.state_dict()[f"mix.{part}"][order]
    for name in ("embed", "lm_head", "norm_embed", "norm_out", "rope"):
        weights |= {
            key: value
            for key, value in looped.state_dict().items()
            if key.startswith(f"{name}.")
        }
    untied.load_state_dict(weights)
    tokens = _tokens()
    assert torch.equal(looped(tokens), untied(tokens))
    once = _looped(None).make()
    once.load_state_dict(looped.state_dict(), strict=False)
    assert not torch.equal(once(tokens), looped(tokens))


def test_a_mix_built_alone_applies_the_weights_of_each_pass_s_block() -> None:
    config = BlockMix.Config()
    config.num_layers = 2
    config.pass_blocks = [1, 0, 1]
    mix = config.make()
    with torch.no_grad():
        mix.running.copy_(torch.tensor([2.0, 3.0]))
        mix.original.copy_(torch.tensor([5.0, 7.0]))
    x, original = torch.ones(BATCH, SEQ), torch.full((BATCH, SEQ), 10.0)
    assert torch.equal(
        mix(x, original=original, layer=0),
        torch.full((BATCH, SEQ), 3.0 + 70.0),
    )
    assert torch.equal(
        mix(x, original=original, layer=1),
        torch.full((BATCH, SEQ), 2.0 + 50.0),
    )
    assert mix.listeners == []


def test_block_mix_places_its_tensors_and_traces() -> None:
    """The mix owns two weights per layer."""
    config = BlockMix.Config()
    config.num_layers = 2
    config.pass_blocks = [1, 0]
    config = config.finalize()

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, BlockMix)
        x, original = inputs
        once = module(x, original=original, layer=0)
        return module(once, original=original, layer=1)

    x = torch.randn(BATCH, SEQ, 4, requires_grad=True)
    original = torch.randn(BATCH, SEQ, 4, requires_grad=True)
    assert_forward_placed(config.make(), (x, original), run)
    traced = cost(config, x, keywords={"original": original, "layer": 0})
    assert traced.params == 2 * 2


def test_each_pass_aware_module_is_told_every_pass_once_in_order() -> None:
    config = _looped([0, 1, 1, 0])
    attention = config.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.kernel = PassRecordingKernel.Config()
    model = config.make()
    mix = model.mix
    assert isinstance(mix, BlockMix)
    kernels = [m for m in model.modules() if isinstance(m, PassRecordingKernel)]
    # Two distinct blocks, each with its own kernel, listed once though run twice.
    assert len(kernels) == LAYERS
    assert mix.listeners == kernels
    model(_tokens())
    for kernel in kernels:
        assert kernel.passes == [(0, 4), (1, 4), (2, 4), (3, 4)]


def test_a_repeated_block_is_one_module_whose_weights_train_once() -> None:
    model = _looped([0, 1, 0]).make()
    assert model.blocks[0] is model.blocks[2]
    assert model.blocks[0] is not model.blocks[1]
    assert sum(p.numel() for p in model.parameters()) == sum(
        p.numel() for p in _looped(None).make().parameters()
    )


@pytest.mark.parametrize("pass_blocks", [[], [0, 0], [0, 1, 2]])
def test_an_order_that_skips_or_invents_a_block_is_refused(
    pass_blocks: list[int],
) -> None:
    with pytest.raises(ValueError, match="run each of the 2 blocks"):
        _looped(pass_blocks).make()


def test_value_embeddings_with_a_pass_order_are_refused() -> None:
    config = _looped([0, 1, 0, 1])
    config.value_embedding_stride = 1
    with pytest.raises(ValueError, match="value embeddings is not supported"):
        config.make()


def test_a_repeat_costs_its_work_but_owns_no_new_weights() -> None:
    """Five passes over two blocks add work to the plain model and own nothing."""
    config = _looped([0, 1, 1, 0, 1])
    attention = config.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.kernel = SdpaNaive.Config()
    config = config.finalize()
    module = config.make()
    params = sum(p.numel() for p in module.parameters())
    tokens = _tokens()
    assert_forward_placed(module, tokens)
    measured = cost(config, tokens)
    assert measured.params == params
    once = _looped(None)
    once.template.attn = attention
    plain = cost(once.finalize(), tokens)
    assert measured.params == plain.params
    assert measured["flops", "matmul"].sum() > plain["flops", "matmul"].sum()


def test_finalize_keeps_a_plain_mix_s_fields_when_it_makes_it_a_block_mix() -> None:
    config = _looped([0, 1, 0])
    config.mix.running = 0.5
    config.mix.original = 0.25
    mix = config.finalized().mix
    assert isinstance(mix, BlockMix.Config)
    assert (mix.running, mix.original) == (0.5, 0.25)
    assert mix.pass_blocks == [0, 1, 0]
    assert mix.num_layers == LAYERS


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
