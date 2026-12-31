"""Tests for the shared Muse Glimmer parity helpers."""

from __future__ import annotations

import pytest
import torch

from priml.testing.muse_glimmer import hf_reference


def test_hf_reference_runs_eager_kernels_over_filled_parameters() -> None:
    pytest.importorskip("transformers")
    reference = hf_reference()
    assert reference.config._attn_implementation == "eager"
    # Hugging Face starts the centered norms at zero; filled, they join the parity.
    norm = "model.language_model.layers.0.post_attention_layernorm.weight"
    assert reference.state_dict()[norm].any()
    head = reference.state_dict()["lm_head.weight"]
    torch.testing.assert_close(head.std(), torch.tensor(0.5), rtol=0.1, atol=0)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
