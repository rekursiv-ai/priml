"""Qwen4 against Hugging Face's own model on CPU, every element of logits and gradients."""

from typing import Final

from torch import Tensor

import pytest
import torch

from priml.model.transformer.qwen4 import Qwen4
from priml.model.transformer.qwen4_weights import remap_hf_state_dict
from priml.testing.qwen3_5 import hf_logits
from priml.testing.qwen4 import hf_config, hf_reference


pytest.importorskip("transformers")


EOS: Final = 3
"""The tiny configuration's end-of-text token: an n-gram restarts after it."""


def test_logits_and_gradients_match_reference() -> None:
    # 21 tokens with a budget of two blocks of four: later queries skip blocks.
    reference = hf_reference()
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    native.load_state_dict(remap_hf_state_dict(reference.state_dict(), config))
    tokens = _tokens(2, 21)
    expected = hf_logits(reference(tokens, use_cache=False))
    actual = native(tokens)
    assert torch.equal(actual, expected)
    expected.square().sum().backward()
    actual.square().sum().backward()
    _assert_gradients_equal(reference, native, config)


def _tokens(batch: int, length: int) -> Tensor:
    """Return random tokens with an end-of-text inside each row."""
    generator = torch.Generator().manual_seed(batch * 100 + length)
    tokens = torch.randint(4, 67, (batch, length), generator=generator)
    tokens[:, length // 3] = EOS
    return tokens


def _assert_gradients_equal(
    reference: object,
    native: torch.nn.Module,
    config: Qwen4.Config,
) -> None:
    """Assert every native gradient equals its Hugging Face counterpart's."""
    assert isinstance(reference, torch.nn.Module)
    # The indexer's top-k has no gradient: nothing reaches its projection or norms.
    assert {
        name
        for name, parameter in reference.named_parameters()
        if parameter.grad is None
    } == {name for name, _ in reference.named_parameters() if ".indexer." in name}
    state = reference.state_dict()
    gradients = {
        name: torch.zeros_like(state[name])
        if parameter.grad is None
        else parameter.grad
        for name, parameter in reference.named_parameters()
    }
    # The n-gram table's tensors that are buffers carry no gradient; they map as they are.
    gradients |= {name: state[name] for name in state if name not in gradients}
    mapped = remap_hf_state_dict(gradients, config)
    for name, parameter in native.named_parameters():
        if ".indexer." in name:
            assert parameter.grad is None, name
            continue
        assert parameter.grad is not None, name
        assert torch.equal(parameter.grad, mapped[name]), name


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
