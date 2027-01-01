"""Weights cross between a checkpoint's names and a model's, whatever the model."""

from __future__ import annotations

from dataclasses import field
from typing import override
from unittest.mock import patch

from configgle import Fig, Makes2
from torch import Tensor, nn

import pytest
import torch

from priml.model.attention.attention import Attention
from priml.model.embedding import Embedding
from priml.model.hf_checkpoint import HfCheckpoint
from priml.model.linear import Linear
from priml.model.lora import LoraLinear
from priml.model.special import TiedLinear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.hf_transformer import HfTransformer
from priml.testing.bfb import fill_parameters


class _Tiny(HfTransformer):
    """A layer whose names cover each kind of entry: whole, packed and stacked."""

    class Config(Makes2["_Tiny"], HfTransformer.Config):
        hf: HfCheckpoint.Config = field(
            default_factory=lambda: HfCheckpoint.Config(
                weight_names={
                    "proj_in": "embed_tokens",
                    "proj_out": "lm_head",
                    r"blocks\.(\d+)\.Attention\.proj_qkv": [r"\1.q", r"\1.k", r"\1.v"],
                    r"blocks\.(\d+)\.attn\.proj_(\w+)": r"\1.\2",
                    r"blocks\.(\d+)\._Table\.(\w+)": r"\1.\2",
                    r"blocks\.\d+\.ffn\.(\w+)": r"ffn.\1",
                },
                stacked=[r"^ffn\."],
            ),
        )


def test_a_plan_names_whole_packed_and_stacked_weights() -> None:
    config = _config()
    plan = {tensor.name: tensor for tensor in config.hf.make().plan(config)}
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
    config.hf.prefix = "x."
    renamed = [tensor.name for tensor in config.hf.make().plan(config)]
    assert renamed == [name.replace("model.", "x.") for name in plan]


def test_an_export_loads_back_and_a_whole_tensor_is_never_copied() -> None:
    config = _config()
    model = config.make()
    fill_parameters(model, std=0.5)
    state = model.state_dict()
    exported = config.hf.make().export(state, config)
    mapped = config.hf.make().remap(exported, config)
    assert mapped.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name
    assert mapped["proj_out.weight"] is exported["lm_head.weight"]
    loaded = _Tiny.from_checkpoint(config, exported)
    tokens = torch.tensor([[1, 2, 3], [4, 5, 6]])
    assert torch.equal(loaded(tokens), model(tokens))


def test_a_stacked_tensors_pieces_are_views_of_it() -> None:
    native_config = _config()
    (tensor,) = (
        t
        for t in native_config.hf.make().plan(native_config)
        if t.name == "model.ffn.up_proj"
    )
    stacked = torch.randn(2, 10, 12)
    pieces = tensor.pieces(stacked)
    assert [name for name, _ in pieces] == list(tensor.natives)
    for index, (_, piece) in enumerate(pieces):
        assert torch.equal(piece, stacked[index])
        assert (
            piece.untyped_storage().data_ptr() == stacked.untyped_storage().data_ptr()
        )


def test_a_stacked_tensor_of_another_count_is_refused() -> None:
    native_config = _config()
    (tensor,) = (
        t
        for t in native_config.hf.make().plan(native_config)
        if t.name == "model.ffn.up_proj"
    )
    with pytest.raises(ValueError, match=r"shorter|longer"):
        tensor.pieces(torch.randn(3, 10, 12))


def test_a_packed_bias_splits_as_its_weight_does() -> None:
    config = _config(bias=True)
    model = config.make()
    state = {name: torch.randn_like(x) for name, x in model.state_dict().items()}
    exported = config.hf.make().export(state, config)
    assert exported["model.0.k.bias"].shape == (6,)
    bias = state["blocks.0.attn.proj_qkv.bias"].flatten()
    assert torch.equal(exported["model.0.k.bias"], bias[12:18])
    mapped = config.hf.make().remap(exported, config)
    assert torch.equal(mapped["blocks.0.attn.proj_qkv.bias"].flatten(), bias)


def test_a_packed_weight_needs_a_name_for_each_matrix() -> None:
    config = _config()
    config.hf.weight_names[r"blocks\.(\d+)\.Attention\.proj_qkv"] = [r"\1.q", r"\1.k"]
    with pytest.raises(ValueError, match=r"shorter|longer"):
        config.hf.make().plan(config)


def test_an_integer_buffer_maps_as_integers() -> None:
    config = _config()
    for block in _blocks(config):
        block.ffn = _Table.Config()
    state = config.make().state_dict()
    hf = config.hf.make()
    exported = hf.export(state, config)
    assert exported["model.0.sizes"].dtype == torch.int64
    assert torch.equal(
        hf.remap(exported, config)["blocks.1.ffn.sizes"],
        torch.arange(3),
    )
    with pytest.raises(ValueError, match="sizes must be an integer tensor"):
        hf.remap(exported | {"model.0.sizes": torch.zeros(3)}, config)
    with pytest.raises(ValueError, match="sizes must be an integer tensor"):
        hf.export(state | {"blocks.0.ffn.sizes": torch.zeros(3)}, config)


def test_a_sharded_table_splits_by_rows_and_loads_back() -> None:
    config = _config()
    config.hf.sharded = ["table"]
    for block in _blocks(config):
        block.ffn = _Table.Config()
    model = config.make()
    fill_parameters(model, std=0.5)
    state = model.state_dict()
    hf = config.hf.make()
    exported = hf.export(state, config)
    # Every chunk states its own shape, which its rows have.
    plan = {tensor.name: tensor for tensor in hf.plan(config)}
    for name, tensor in exported.items():
        assert plan[name].shape == tuple(tensor.shape), name
        assert plan[name].shards == 1, name
    assert [plan[f"model.1.table.shard_{i}.weight"].native_shape for i in range(3)] == [
        (2, 3),
        (2, 3),
        (1, 3),
    ]
    table = state["blocks.1.ffn.table.weight"]
    names = [f"model.1.table.shard_{index}.weight" for index in range(3)]
    # Five rows in three chunks: two, two, and the one left.
    for name, rows in zip(names, table.split(2), strict=True):
        assert torch.equal(exported[name], rows), name
    # A checkpoint lists its chunks in any order.
    mapped = hf.remap(dict(reversed(exported.items())), config)
    assert torch.equal(mapped["blocks.1.ffn.table.weight"], table)


def test_only_a_module_that_counts_its_shards_can_be_sharded() -> None:
    config = _config()
    config.hf.sharded = ["embed_tokens"]
    with pytest.raises(TypeError, match="does not say how many shards it has"):
        config.hf.make().plan(config)


def test_a_model_refuses_what_its_names_cannot_say() -> None:
    unnamed = _config()
    unnamed.block = [Linear.Config()]
    with pytest.raises(ValueError, match=r"_Tiny has no blocks\.0\.weight\."):
        unnamed.hf.make().plan(unnamed)
    unpacked = _config()
    for block in _blocks(unpacked):
        assert isinstance(block.attn, Attention.Config)
        block.attn.proj_qkv = LoraLinear.Config()
    with pytest.raises(TypeError, match="does not say what widths it packs"):
        unpacked.hf.make().plan(unpacked)


class _Table(nn.Module):
    """A feed-forward's stand-in, whose table a checkpoint splits in three."""

    class Config(Fig["_Table"]):
        """No options."""

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.table = Embedding.Config(5, 3).make()
        self.table_shards = 3
        self.sizes = nn.Buffer(torch.arange(3))

    def reset_parameters(self) -> None:
        """Draw the table again."""
        self.table.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return x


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
    config.hf.prefix = prefix
    exported = config.hf.make().export(state, config)
    assert f"{prefix}embed_tokens.weight" in exported
    mapped = config.hf.make().remap(exported, config)
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_a_tied_checkpoints_head_must_be_its_embedding() -> None:
    config = _config()
    config.proj_out = TiedLinear.Config(tied="proj_in")
    model = config.make()
    fill_parameters(model, std=0.5)
    state = config.hf.make().export(model.state_dict(), config)
    assert "lm_head.weight" not in state
    embedding = state["model.embed_tokens.weight"]
    mapped = config.hf.make().remap(
        state | {"lm_head.weight": embedding.clone()},
        config,
    )
    assert mapped.keys() == model.state_dict().keys()
    for head, message in (
        (embedding + 1, r"^Tied lm_head\.weight differs from the embedding weight\.$"),
        (
            embedding.double(),
            r"^Tied lm_head\.weight must match the embedding dtype\.$",
        ),
        (
            embedding.to("meta"),
            r"^Tied lm_head\.weight must match the embedding device\.$",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            config.hf.make().remap(state | {"lm_head.weight": head}, config)
    # A stack read for its hidden states borrows nothing.
    config.proj_out = None
    config.channels_out = -1
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        config.hf.make().remap(state | {"lm_head.weight": embedding}, config)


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
        config.hf.make().export(
            {name: tensor for name, tensor in state.items() if tensor is not None},
            config,
        )


def test_the_maps_refuse_a_config_that_builds_no_module() -> None:
    config = _config()
    with (
        patch.object(_Tiny.Config, "make", return_value=object()),
        pytest.raises(
            TypeError,
            match=r"^A deep model config must build an nn\.Module\.$",
        ),
    ):
        config.hf.make().plan(config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
