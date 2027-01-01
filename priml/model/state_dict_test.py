"""Reject incomplete or coercing checkpoint loads before any tensor changes."""

from __future__ import annotations

from typing import ClassVar, Literal
from unittest.mock import patch

import re

from configgle import Fig, Makes2
from torch import Tensor, nn

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.attention.rope import RoPE
from priml.model.embedding import Embedding
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.model.special import TiedLinear
from priml.model.state_dict import (
    HfName,
    checkpoint_model,
    export_hf_plan,
    export_hf_state_dict,
    fuse_heads,
    refuse_unread,
    remap_hf_state_dict,
    remap_state_dict,
    take_tensor,
    text_prefix,
    validate_state_dict,
)
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.hf_transformer import HfTransformer
from priml.testing.bfb import fill_parameters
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


class _Tiny(HfTransformer):
    """A layer whose names cover each kind of entry: whole, packed and stacked."""

    class Config(Makes2["_Tiny"], HfTransformer.Config):
        hf_names: ClassVar[tuple[HfName, ...]] = (
            HfName("proj_in", "{}embed_tokens"),
            HfName("proj_out", "lm_head"),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_qkv",
                (r"{}\1.q", r"{}\1.k", r"{}\1.v"),
                Attention,
            ),
            HfName(r"blocks\.(\d+)\.attn\.proj_(\w+)", r"{}\1.\2"),
            HfName(r"blocks\.\d+\.ffn\.(\w+)", r"{}ffn.\1", stacked=True),
        )


def test_a_plan_names_whole_packed_and_stacked_weights() -> None:
    config = _config()
    plan = {tensor.name: tensor for tensor in export_hf_plan(config)}
    assert {name: (tensor.shape, tensor.rows) for name, tensor in plan.items()} == {
        "model.embed_tokens.weight": ((7, 12), slice(None)),
        "lm_head.weight": ((7, 12), slice(None)),
        # Attention's one weight stacks heads of 3: four of q's, two of k's and of v's.
        **{
            f"model.{layer}.{name}.weight": ((width, 12), rows)
            for layer in (0, 1)
            for name, width, rows in (
                ("q", 12, slice(0, 4)),
                ("k", 6, slice(4, 6)),
                ("v", 6, slice(6, 8)),
                ("out", 12, slice(None)),
            )
        },
        "model.ffn.up_proj": ((2, 10, 12), slice(None)),
        "model.ffn.down_proj": ((2, 12, 5), slice(None)),
    }
    assert plan["model.ffn.up_proj"].natives == (
        "blocks.0.ffn.up_proj.weight",
        "blocks.1.ffn.up_proj.weight",
    )
    renamed = [tensor.name for tensor in export_hf_plan(config, prefix="x.")]
    assert renamed == [name.replace("model.", "x.") for name in plan]


def test_an_export_loads_back_and_a_whole_tensor_is_never_copied() -> None:
    config = _config()
    model = config.make()
    fill_parameters(model, std=0.5)
    state = model.state_dict()
    exported = export_hf_state_dict(state, config)
    mapped = remap_hf_state_dict(exported, config)
    assert mapped.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name
    assert mapped["proj_out.weight"] is exported["lm_head.weight"]
    loaded = _Tiny.from_checkpoint(config, exported)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert torch.equal(loaded(tokens), model(tokens))


def test_a_stacked_tensors_pieces_are_views_of_it() -> None:
    (tensor,) = (t for t in export_hf_plan(_config()) if t.name == "model.ffn.up_proj")
    stacked = torch.randn(2, 10, 12)
    pieces = tensor.pieces(stacked)
    assert [name for name, _ in pieces] == list(tensor.natives)
    for index, (_, piece) in enumerate(pieces):
        assert torch.equal(piece, stacked[index])
        assert (
            piece.untyped_storage().data_ptr() == stacked.untyped_storage().data_ptr()
        )


def test_a_stacked_tensor_of_another_count_is_refused() -> None:
    (tensor,) = (t for t in export_hf_plan(_config()) if t.name == "model.ffn.up_proj")
    with pytest.raises(ValueError, match=r"shorter|longer"):
        tensor.pieces(torch.randn(3, 10, 12))


def test_a_packed_bias_splits_as_its_weight_does() -> None:
    config = _config(bias=True)
    model = config.make()
    state = {name: torch.randn_like(x) for name, x in model.state_dict().items()}
    exported = export_hf_state_dict(state, config)
    assert exported["model.0.k.bias"].shape == (6,)
    bias = state["blocks.0.attn.proj_qkv.bias"].flatten()
    assert torch.equal(exported["model.0.k.bias"], bias[12:18])
    mapped = remap_hf_state_dict(exported, config)
    assert torch.equal(mapped["blocks.0.attn.proj_qkv.bias"].flatten(), bias)


def test_a_model_refuses_what_its_names_cannot_say() -> None:
    unnamed = _config()
    unnamed.block = [Linear.Config()]
    with pytest.raises(ValueError, match=r"_Tiny has no blocks\.0\.weight\."):
        export_hf_plan(unnamed)
    unpacked = _config()
    for block in _blocks(unpacked):
        assert isinstance(block.attn, Attention.Config)
        block.attn.proj_qkv = LoraLinear.Config()
    with pytest.raises(TypeError, match="does not say what widths it packs"):
        export_hf_plan(unpacked)


def _config(*, bias: bool = False) -> _Tiny.Config:
    """Return two layers, 12 wide over 7 tokens."""
    config = _Tiny.Config(12, 7)
    config.proj_in = Embedding.Config(7, 12)
    config.proj_out = Linear.Config()
    block = TransformerBlock.Config()
    block.attn = Attention.Config(num_heads=4, num_heads_kv=2, channels_head=3)
    block.attn.bias = bias
    block.ffn = SwiGLU.Config(channels_hidden=5)
    config.block = [block, block.copy_tree()]
    return config


def _blocks(config: _Tiny.Config) -> list[TransformerBlock.Config]:
    """Return the config's layers."""
    assert isinstance(config.block, list)
    blocks: list[TransformerBlock.Config] = []
    for block in config.block:
        assert isinstance(block, TransformerBlock.Config)
        blocks.append(block)
    return blocks


@pytest.mark.parametrize("prefix", ["model.language_model.", "model.", ""])
def test_a_checkpoint_loads_under_any_text_prefix(prefix: str) -> None:
    config = _config()
    state = config.make().state_dict()
    exported = export_hf_state_dict(state, config, prefix=prefix)
    assert f"{prefix}embed_tokens.weight" in exported
    mapped = remap_hf_state_dict(exported, config)
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_a_tied_checkpoints_head_must_be_its_embedding() -> None:
    config = _config()
    config.proj_out = TiedLinear.Config(tied="proj_in")
    model = config.make()
    fill_parameters(model, std=0.5)
    state = export_hf_state_dict(model.state_dict(), config)
    assert "lm_head.weight" not in state
    embedding = state["model.embed_tokens.weight"]
    mapped = remap_hf_state_dict(state | {"lm_head.weight": embedding.clone()}, config)
    assert mapped.keys() == model.state_dict().keys()
    for head, message in (
        (embedding + 1, "differs from the embedding weight"),
        (embedding.double(), "must match the embedding dtype"),
        (embedding.to("meta"), "must match the embedding device"),
    ):
        with pytest.raises(ValueError, match=message):
            remap_hf_state_dict(state | {"lm_head.weight": head}, config)
    # A stack read for its hidden states borrows nothing.
    config.proj_out = None
    config.channels_out = -1
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        remap_hf_state_dict(state | {"lm_head.weight": embedding}, config)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"blocks.0.ffn.up_proj.weight": None}, "Missing checkpoint weight: blocks.0"),
        ({"extra": torch.zeros(2)}, r"Unexpected native weights: \['extra'\]"),
        ({"proj_in.weight": torch.zeros(3, 2)}, r"proj_in.weight has shape \(3, 2\)"),
    ],
)
def test_an_export_refuses_a_state_that_is_not_the_models(
    change: dict[str, Tensor | None],
    message: str,
) -> None:
    config = _config()
    state = config.make().state_dict() | change
    with pytest.raises(ValueError, match=message):
        export_hf_state_dict(
            {name: tensor for name, tensor in state.items() if tensor is not None},
            config,
        )


def test_the_maps_refuse_a_config_that_builds_no_module() -> None:
    config = _config()
    with (
        patch.object(_Tiny.Config, "make", return_value=object()),
        pytest.raises(TypeError, match=r"must build an nn\.Module"),
    ):
        export_hf_plan(config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
