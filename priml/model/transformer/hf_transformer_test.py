"""A model loads its Hugging Face checkpoint from disk, once, for every subclass."""

from __future__ import annotations

from typing import TYPE_CHECKING

import json

from safetensors.torch import save_file
from torch import nn

import pytest
import torch

from priml.model.state_dict import export_hf_state_dict
from priml.model.transformer.hf_transformer import HfTransformer
from priml.model.transformer.muse_glimmer import MuseGlimmer
from priml.testing.bfb import fill_parameters
from priml.testing.muse_glimmer import HF_CONFIG


if TYPE_CHECKING:
    from pathlib import Path


def test_a_checkpoint_directory_loads_in_its_embeddings_dtype(tmp_path: Path) -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    native = config.make()
    fill_parameters(native, std=0.5)
    assert isinstance(native.proj_in, nn.Module)
    native.proj_in.to(torch.bfloat16)
    state = export_hf_state_dict(native.state_dict(), config)
    save_file(
        {**state, "model.vision_projection.weight": torch.zeros(2)},
        tmp_path / "model.safetensors",
    )
    (tmp_path / "config.json").write_text(json.dumps(HF_CONFIG))
    loaded = MuseGlimmer.load(tmp_path)
    assert type(loaded) is MuseGlimmer
    for name, tensor in native.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor.bfloat16()), name
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        MuseGlimmer.load(tmp_path, non_text="reject")
    moved = MuseGlimmer.load(tmp_path, device="meta", dtype=torch.float32)
    assert {(p.dtype, p.device.type) for p in moved.parameters()} == {
        (torch.float32, "meta"),
    }


def test_a_checkpoints_vision_is_refused_unless_a_caller_discards_it() -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    state = export_hf_state_dict(config.make().state_dict(), config)
    state["model.vision_projection.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        MuseGlimmer.from_checkpoint(config, state)
    MuseGlimmer.from_checkpoint(config, state, non_text="discard")


def test_a_model_that_states_no_parser_reads_no_config() -> None:
    with pytest.raises(NotImplementedError, match="reads no config"):
        HfTransformer.Config.from_hf({})


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
