"""Qwen4's weight map: the checkpoint layout, both directions, and refusals."""

from __future__ import annotations

from typing import Final

from torch import Tensor

import pytest
import torch

from priml.model.hyper_connection import HyperConnectionBlock
from priml.model.moe import SigmoidRouter
from priml.model.transformer.qwen4 import GatedSharedMoE, Qwen4
from priml.model.transformer.qwen4_weights import (
    export_hf_plan,
    export_hf_state_dict,
    remap_hf_state_dict,
)
from priml.testing.bfb import fill_parameters
from priml.testing.qwen4 import hf_config, hf_reference


pytest.importorskip("transformers")

TEXT: Final = "model.language_model."
"""The published checkpoint's text prefix."""

SHARDS: Final = 2
"""The tiny configuration's ``split_ngram_parts``."""


def test_export_writes_the_published_checkpoint_layout() -> None:
    # The in-memory reference holds one n-gram table; the checkpoint, its chunks.
    reference = hf_reference()
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    native.load_state_dict(remap_hf_state_dict(reference.state_dict(), config))
    exported = export_hf_state_dict(native.state_dict(), config)
    expected: dict[str, Tensor] = {}
    for name, tensor in reference.state_dict().items():
        renamed = name.replace("model.", TEXT, 1)
        if name.endswith("ngram_embedding.weight"):
            stem = renamed.removesuffix(".weight")
            for index, chunk in enumerate(tensor.chunk(SHARDS)):
                expected[f"{stem}.shard_{index}.weight"] = chunk
        else:
            expected[renamed] = tensor
    assert list(exported) == [source.name for source in export_hf_plan(config)]
    assert exported.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(exported[name], tensor), name


def test_a_checkpoint_loads_back_every_native_tensor() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    fill_parameters(native, std=0.5)
    state = native.state_dict()
    mapped = remap_hf_state_dict(export_hf_state_dict(state, config), config)
    assert mapped.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_the_maps_take_a_prefix_and_copy_no_whole_tensor() -> None:
    config = Qwen4.Config.from_hf(
        hf_config() | {"num_experts": 2, "num_experts_per_tok": 1},
    )
    state = config.make().state_dict()
    exported = export_hf_state_dict(state, config, prefix="model.")
    assert "model.embed_tokens.weight" in exported
    assert exported["model.layers.0.mlp.experts.down_proj"].shape == (2, 16, 12)
    mapped = remap_hf_state_dict(exported, config)
    assert mapped["proj_out.weight"] is exported["lm_head.weight"]
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_vision_and_mtp_tensors_load_only_when_discarded() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    state = export_hf_state_dict(config.make().state_dict(), config)
    state |= {
        "mtp.fc.weight": torch.zeros(2),
        "model.visual.patch.weight": torch.zeros(3),
    }
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        remap_hf_state_dict(state, config)
    assert remap_hf_state_dict(state, config, non_text="discard").keys() == (
        config.make().state_dict().keys()
    )


def test_malformed_checkpoints_are_refused() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    state = export_hf_state_dict(config.make().state_dict(), config)
    with pytest.raises(ValueError, match="Unsupported non_text policy"):
        remap_hf_state_dict(state, config, non_text="keep")
    with pytest.raises(ValueError, match="exactly one embed_tokens"):
        remap_hf_state_dict({}, config)
    missing = dict(state)
    del missing[f"{TEXT}layers.0.mlp.gate.weight"]
    with pytest.raises(ValueError, match="Missing checkpoint weight"):
        remap_hf_state_dict(missing, config)
    resized = state | {"lm_head.weight": torch.zeros(3, 16)}
    with pytest.raises(ValueError, match=r"lm_head.weight has shape \(3, 16\)"):
        remap_hf_state_dict(resized, config)
    experts = f"{TEXT}layers.0.mlp.experts.down_proj"
    quantized = state | {experts: state[experts].to(torch.int8)}
    with pytest.raises(ValueError, match="must be an unquantized floating-point"):
        remap_hf_state_dict(quantized, config)
    offsets = f"{TEXT}layers.1.ple.ple_embedding.ngram_heads_offsets"
    rounded = state | {offsets: state[offsets].float()}
    with pytest.raises(ValueError, match="offsets must be an integer tensor"):
        remap_hf_state_dict(rounded, config)


def test_export_refuses_a_tensor_it_cannot_name() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make().state_dict()
    with pytest.raises(ValueError, match="Unexpected native weights"):
        export_hf_state_dict(native | {"extra": torch.zeros(2)}, config)
    # A sigmoid router's correction bias has no Hugging Face Qwen4 name.
    assert isinstance(config.block, list)
    block = config.block[0]
    assert isinstance(block, HyperConnectionBlock.Config)
    moe = block.ffn
    assert isinstance(moe, GatedSharedMoE.Config)
    router = SigmoidRouter.Config()
    router.num_experts = moe.router.num_experts
    router.top_k = moe.router.top_k
    moe.router = router
    with pytest.raises(ValueError, match=r"holds no tensor for ffn\.router\.e_score"):
        export_hf_plan(config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
