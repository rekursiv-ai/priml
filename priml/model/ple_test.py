"""Hashed n-gram embeddings and PLE against Hugging Face's Qwen4 modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from torch import Tensor

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.hyper_connection import HyperConnectionBlock
from priml.model.norm import GroupedCenteredRMSNorm
from priml.model.ple import HashedNgramEmbedding, PerLayerEmbedding
from priml.model.transformer.qwen4 import Qwen4
from priml.testing.bfb import fill_parameters
from priml.testing.qwen4 import hf_config


pytest.importorskip("transformers")

if TYPE_CHECKING:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextPLELayer,
    )
else:
    from wrapt import lazy_import

    Qwen4MoeTextConfig = lazy_import(
        "transformers.models.qwen4_moe.configuration_qwen4_moe",
        "Qwen4MoeTextConfig",
    )
    Qwen4MoeTextNGramEmbedding = lazy_import(
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "Qwen4MoeTextNGramEmbedding",
    )
    Qwen4MoeTextPLELayer = lazy_import(
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "Qwen4MoeTextPLELayer",
    )


EOS: Final = 3
"""The tiny configuration's end-of-text token."""


@pytest.mark.parametrize("layer", [0, 1])
def test_ngram_ids_and_embeddings_match_the_reference(layer: int) -> None:
    # Layer 1's heads take the primes after layer 0's.
    reference = Qwen4MoeTextNGramEmbedding(
        Qwen4MoeTextConfig(**hf_config()),
        16,
        1,
        ple_layer_index=layer,
    )
    config = _ngram()
    config.layer = layer
    native = config.make()
    assert torch.equal(native.layer_multipliers, reference.layer_multipliers)
    assert torch.equal(native.head_sizes, reference.ngram_heads_vocab_sizes)
    assert torch.equal(native.head_offsets, reference.ngram_heads_offsets)
    with torch.no_grad():
        native.table.weight.copy_(reference.ngram_embedding.weight)
    tokens = _tokens(2, 21)
    assert torch.equal(native(tokens), reference(tokens, None))


def test_ple_matches_the_reference() -> None:
    reference = Qwen4MoeTextPLELayer(Qwen4MoeTextConfig(**hf_config()), 1, 0)
    fill_parameters(reference, std=0.5)
    native = _ple().make()
    state = reference.state_dict()
    renamed = {
        "proj_key.weight": "key_proj.weight",
        "proj_value.weight": "value_proj.weight",
        "conv_weight": "conv1d.weight",
        "ngram.table.weight": "ple_embedding.ngram_embedding.weight",
        "ngram.layer_multipliers": "ple_embedding.layer_multipliers",
        "ngram.head_sizes": "ple_embedding.ngram_heads_vocab_sizes",
        "ngram.head_offsets": "ple_embedding.ngram_heads_offsets",
    }
    native.load_state_dict(
        {name: state[renamed.get(name, name)] for name in native.state_dict()},
    )
    tokens = _tokens(2, 21)
    x = weyl_randn(2 * 21 * 64).reshape(2, 21, 64)
    assert torch.equal(native(x, input_ids=tokens), reference(x, tokens, None))


def test_packed_rows_restart_their_ngrams_and_convolution() -> None:
    # Float64, the bound qwen4_test measured: projections over packed rows round
    # by how many rows share the operand (at most 8.9e-16 here, on Linux x86).
    native = _ple().make().to(torch.float64)
    fill_parameters(native, std=0.5)
    rows = [_tokens(2, 13), _tokens(2, 11)]
    x = weyl_randn(2 * 24 * 64, dtype=torch.float64).reshape(2, 24, 64)
    packed = native(
        x,
        input_ids=torch.cat(rows, dim=-1),
        cu_seqlens=torch.tensor([0, 13, 24], dtype=torch.int32),
    )
    alone = [native(x[:, :13], input_ids=rows[0]), native(x[:, 13:], input_ids=rows[1])]
    torch.testing.assert_close(packed, torch.cat(alone, dim=1), rtol=0, atol=1e-12)


def test_ngram_embedding_refuses_heads_that_do_not_divide_or_no_eos() -> None:
    config = _ngram()
    config.channels_out = 15
    with pytest.raises(ValueError, match="must divide channels_out=15"):
        config.make()
    config = _ngram()
    config.eos = -1
    with pytest.raises(ValueError, match="eos must name"):
        config.make()


def test_reset_parameters_zeroes_the_convolution() -> None:
    native = _ple().make()
    fill_parameters(native, std=0.5)
    native.reset_parameters()
    assert isinstance(native.norm_key, GroupedCenteredRMSNorm)
    assert not native.conv_weight.any()
    assert not native.norm_key.weight.any()


def test_an_offloaded_table_stays_where_and_as_its_config_built_it() -> None:
    # Qwen4's table is 41 GB in bf16: it stays in host memory as the rest moves.
    config = _ngram()
    config.offload_table = True
    native = config.make().to("meta", dtype=torch.float64)
    assert native.table.weight.device == torch.device("cpu")
    assert native.table.weight.dtype == torch.float32
    assert native.layer_multipliers.device == torch.device("meta")
    config.offload_table = False
    assert config.make().to("meta").table.weight.device == torch.device("meta")


def test_a_bucket_count_below_two_starts_the_heads_at_the_first_prime() -> None:
    config = _ngram()
    config.num_buckets = 1
    assert config.make().head_sizes.tolist() == [2, 3, 5, 7]


def _ple() -> PerLayerEmbedding.Config:
    """Return the tiny model's PLE config, its widths pushed in by the stack."""
    finalized = Qwen4.Config.from_hf(hf_config()).copy_tree().finalize()
    assert isinstance(finalized.block, list)
    block = finalized.block[1]
    assert isinstance(block, HyperConnectionBlock.Config)
    assert isinstance(block.ple, PerLayerEmbedding.Config)
    return block.ple


def _ngram() -> HashedNgramEmbedding.Config:
    """Return the tiny model's n-gram config, as parsed: its table not yet sized."""
    blocks = Qwen4.Config.from_hf(hf_config()).block
    assert isinstance(blocks, list)
    block = blocks[1]
    assert isinstance(block, HyperConnectionBlock.Config)
    assert isinstance(block.ple, PerLayerEmbedding.Config)
    return block.ple.ngram


def _tokens(batch: int, length: int) -> Tensor:
    """Return random tokens with an end-of-text a third of the way in."""
    generator = torch.Generator().manual_seed(batch * 100 + length)
    tokens = torch.randint(4, 67, (batch, length), generator=generator)
    tokens[:, length // 3] = EOS
    return tokens


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
