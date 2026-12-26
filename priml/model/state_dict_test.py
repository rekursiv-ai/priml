"""Reject incomplete or coercing checkpoint loads before any tensor changes."""

from __future__ import annotations

from typing import Literal

import re

from torch import nn

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.attention.rope import RoPE
from priml.model.state_dict import (
    checkpoint_model,
    fuse_heads,
    remap_state_dict,
    validate_state_dict,
)
from priml.testing.golden import tensor_bits_equal


def test_complete_mapped_state_loads_without_dtype_or_storage_conversion() -> None:
    model = nn.Linear(3, 2)
    state = {
        name: value.detach().clone().add_(7)
        for name, value in model.state_dict().items()
    }
    original = dict(state)
    before = torch.get_rng_state()

    validate_state_dict(state, expected=model.state_dict())
    model.load_state_dict(state, strict=True)

    assert torch.equal(torch.get_rng_state(), before)
    assert state.keys() == original.keys()
    for name, value in model.state_dict().items():
        assert state[name] is original[name]
        assert tensor_bits_equal(value, state[name])


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("missing", "Checkpoint tensor names differ: missing=['bias']; unexpected=[]."),
        (
            "unexpected",
            "Checkpoint tensor names differ: missing=[]; unexpected=['extra'].",
        ),
        ("shape", "Checkpoint tensor shape or dtype differs: bias."),
        ("dtype", "Checkpoint tensor shape or dtype differs: bias."),
    ],
)
def test_rejected_state_leaves_every_model_tensor_unchanged(
    defect: Literal["missing", "unexpected", "shape", "dtype"],
    message: str,
) -> None:
    model = nn.Linear(3, 2)
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    state = {name: value.clone().add_(7) for name, value in before.items()}
    # The earlier weight would be copied before torch discovers a bad bias.
    if defect == "missing":
        del state["bias"]
    elif defect == "unexpected":
        state["extra"] = torch.ones(4)
    elif defect == "shape":
        state["bias"] = torch.ones(4)
    else:
        state["bias"] = state["bias"].double()

    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        validate_state_dict(state, expected=model.state_dict())

    for name, value in model.state_dict().items():
        assert tensor_bits_equal(value, before[name])


def test_empty_state_dictionaries_are_valid() -> None:
    validate_state_dict({}, expected={})


@pytest.mark.parametrize("rebuilt", [(RoPE,), ()])
def test_checkpoint_model_takes_the_state_and_rebuilds_only_what_it_names(
    rebuilt: tuple[type[nn.Module], ...],
) -> None:
    config = Attention.Config()
    config.channels_in = 6
    config.num_heads = 3
    config.num_heads_kv = 1
    config.channels_head = 4
    config.rope = RoPE.Config(config.channels_head)
    source = config.make()
    state = {name: value.clone() for name, value in source.state_dict().items()}
    before = torch.get_rng_state()

    model = checkpoint_model(config, state, rebuilt=rebuilt)

    assert torch.equal(torch.get_rng_state(), before)
    assert model.state_dict().keys() == state.keys()
    for name, value in model.state_dict().items():
        assert value.data_ptr() == state[name].data_ptr(), name
    assert isinstance(model.rope, RoPE)
    if not rebuilt:
        assert model.rope.device.type == "meta"
        return
    assert model.rope.device.type == "cpu"
    x = torch.randn(2, 5, 6)
    with torch.no_grad():
        assert torch.equal(model(x), source(x))


def test_remap_renames_each_tensor_and_rejects_a_collision() -> None:
    state = {"a.weight": torch.zeros(2), "b.weight": torch.ones(3)}
    mapped = remap_state_dict(state, lambda name: name.replace("a.", "c."))
    assert list(mapped) == ["c.weight", "b.weight"]
    assert mapped["c.weight"] is state["a.weight"]
    with pytest.raises(ValueError, match=re.escape("collide at x")):
        remap_state_dict(state, lambda _: "x")


def test_fuse_heads_stacks_separate_layers_head_by_head() -> None:
    state = {
        "blocks.0.k.weight": torch.arange(24.0).reshape(6, 4) + 100,
        "blocks.0.q.weight": torch.arange(24.0).reshape(6, 4),
        "blocks.0.q.bias": torch.arange(6.0),
        "blocks.0.k.bias": torch.arange(6.0) + 10,
        "blocks.0.seq.weight": torch.ones(3),
    }
    fused = fuse_heads(state, layers=("q", "k"), fused="qk", heads=2)
    assert list(fused) == [
        "blocks.0.qk.weight",
        "blocks.0.qk.bias",
        "blocks.0.seq.weight",
    ]
    weight = fused["blocks.0.qk.weight"]
    assert weight.shape == (4, 3, 4)
    assert torch.equal(weight[:2].flatten(0, 1), state["blocks.0.q.weight"])
    assert torch.equal(weight[2:].flatten(0, 1), state["blocks.0.k.weight"])
    assert fused["blocks.0.qk.bias"].tolist() == [
        [0, 1, 2],
        [3, 4, 5],
        [10, 11, 12],
        [13, 14, 15],
    ]
    assert fused["blocks.0.seq.weight"] is state["blocks.0.seq.weight"]


def test_fuse_heads_names_a_layer_the_checkpoint_lacks() -> None:
    with pytest.raises(KeyError, match=r"a\.k\.weight"):
        fuse_heads(
            {"a.q.weight": torch.zeros(2, 3)},
            layers=("q", "k"),
            fused="qk",
            heads=2,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
