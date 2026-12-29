"""Reject incomplete or coercing checkpoint loads before any tensor changes."""

from __future__ import annotations

from typing import Literal, cast

import re

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.attention.rope import RoPE
from priml.model.custom_types import DeepModelConfig
from priml.model.state_dict import (
    checkpoint_model,
    fuse_heads,
    native_layout,
    refuse_unread,
    remap_state_dict,
    take_tensor,
    text_prefix,
    validate_state_dict,
)
from priml.model.transformer.transformer import Transformer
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


def test_native_layout_builds_on_meta_and_leaves_the_config_unfinalized() -> None:
    config = Transformer.Config(8)
    config.num_layers = 2
    expected, finalized = native_layout(config)
    assert {value.device.type for value in expected.values()} == {"meta"}
    assert expected.keys() == config.make().state_dict().keys()
    assert finalized.channels_out == 8
    assert config.channels_out == -1


def test_native_layout_refuses_a_config_that_builds_no_module() -> None:
    config = cast(DeepModelConfig, _Nothing.Config())
    with pytest.raises(
        TypeError,
        match=r"^A deep model config must build an nn\.Module\.$",
    ):
        native_layout(config)


def test_take_tensor_reads_each_tensor_once() -> None:
    state = {"a": torch.zeros(2, 3), "ids": torch.zeros(4, dtype=torch.long)}
    remaining = set(state)
    assert take_tensor(state, remaining=remaining, name="a", shape=(2, 3)) is state["a"]
    assert remaining == {"ids"}
    with pytest.raises(ValueError, match=r"^Missing checkpoint weight: a\.$"):
        take_tensor(state, remaining=remaining, name="a", shape=(2, 3))


@pytest.mark.parametrize(
    ("name", "shape", "floating", "message"),
    [
        ("a", (3, 2), True, "a has shape (2, 3); expected (3, 2)."),
        ("a", (2, 3), False, "a must be an integer tensor."),
        ("ids", (4,), True, "ids must be an unquantized floating-point tensor."),
    ],
)
def test_take_tensor_leaves_a_tensor_of_another_shape_or_kind_unread(
    name: str,
    shape: tuple[int, ...],
    floating: bool,
    message: str,
) -> None:
    state = {"a": torch.zeros(2, 3), "ids": torch.zeros(4, dtype=torch.long)}
    remaining = set(state)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        take_tensor(
            state,
            remaining=remaining,
            name=name,
            shape=shape,
            floating=floating,
        )
    assert remaining == set(state)


def test_text_prefix_is_where_the_one_embedding_is() -> None:
    weight = torch.zeros(2)
    state = {"model.embed_tokens.weight": weight}
    assert text_prefix(state, prefixes=("model.text.", "model.")) == "model."
    message = "The checkpoint needs exactly one embed_tokens.weight."
    for ambiguous in (
        dict[str, Tensor](),
        state | {"model.text.embed_tokens.weight": weight},
    ):
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            text_prefix(ambiguous, prefixes=("model.text.", "model."))


def test_refuse_unread_excuses_vision_and_mtp_only_when_discarding() -> None:
    refuse_unread(set(), non_text="reject")
    outside = {"visual.a", "model.visual.a", "mtp.a", "model.mtp.a"}
    refuse_unread(outside, non_text="discard")
    with pytest.raises(ValueError, match=r"\['b', 'visual\.a'\]"):
        refuse_unread({"visual.a", "b"}, non_text="reject")
    with pytest.raises(ValueError, match=r"weights: \['b'\]"):
        refuse_unread({"visual.a", "b"}, non_text="discard")
    with pytest.raises(ValueError, match="Unsupported non_text policy: 'keep'"):
        refuse_unread(set(), non_text="keep")


class _Nothing:
    """Not a module."""

    class Config(Fig["_Nothing"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
