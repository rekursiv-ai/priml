"""Muse Glimmer against Hugging Face's own model on CPU, every element of logits and gradients."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor

import pytest
import torch

from priml.model.state_dict import remap_hf_state_dict
from priml.model.transformer.muse_glimmer import MuseGlimmer
from priml.testing.muse_glimmer import HF_CONFIG, hf_reference
from priml.testing.qwen3_5 import HfReference, hf_logits


pytest.importorskip("transformers")

if TYPE_CHECKING:
    from transformers.models.muse_glimmer import modeling_muse_glimmer
else:
    from wrapt import lazy_import

    modeling_muse_glimmer = lazy_import(
        "transformers.models.muse_glimmer.modeling_muse_glimmer",
    )


def test_logits_match_the_reference_as_shipped() -> None:
    reference, native = _twins()
    tokens = _tokens()
    expected = hf_logits(reference(tokens, use_cache=False))
    assert torch.equal(native(tokens), expected)


def test_gradients_match_the_reference_normalizing_by_rsqrt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hugging Face spells its norm ``pow(x, -0.5)``, for a compiler's sake: the same
    # forward bits as ``rsqrt``, but a backward about 1e-7 apart. ``rms_norm`` and
    # the reference's own centered norm differentiate ``rsqrt``.
    monkeypatch.setattr(modeling_muse_glimmer.MuseGlimmerRMSNorm, "_norm", _rsqrt_norm)
    reference, native = _twins()
    tokens = _tokens()
    expected = hf_logits(reference(tokens, use_cache=False))
    actual = native(tokens)
    assert torch.equal(actual, expected)
    expected.square().sum().backward()
    actual.square().sum().backward()
    gradients = {
        name: parameter.grad
        for name, parameter in reference.named_parameters()
        if parameter.grad is not None
    }
    mapped = remap_hf_state_dict(gradients, MuseGlimmer.Config.from_hf(HF_CONFIG))
    for name, parameter in native.named_parameters():
        assert parameter.grad is not None, name
        assert torch.equal(parameter.grad, mapped[name]), name


def _twins() -> tuple[HfReference, MuseGlimmer]:
    """Return the reference and the native model holding its weights."""
    reference = hf_reference()
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    state = reference.state_dict()
    return reference, MuseGlimmer.from_checkpoint(config, state, non_text="discard")


def _tokens() -> Tensor:
    """Return two rows of 13: past the window of five, so later queries lose keys."""
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, 35, (2, 13), generator=generator)


def _rsqrt_norm(
    self: modeling_muse_glimmer.MuseGlimmerRMSNorm,
    hidden_states: Tensor,
) -> Tensor:
    mean_square = hidden_states.pow(2).mean(-1, keepdim=True)
    return hidden_states * torch.rsqrt(mean_square + self.variance_epsilon)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
