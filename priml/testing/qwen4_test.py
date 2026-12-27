"""Tests for the shared Qwen4 parity helpers."""

from __future__ import annotations

from treekle import from_plain

import pytest

from priml.testing.qwen4 import hf_config, hf_reference, published_hf_config


pytest.importorskip("transformers")


def test_hf_config_keeps_every_width_distinct() -> None:
    config = hf_config()
    widths = [
        config[name]
        for name in (
            "vocab_size",
            "hidden_size",
            "head_dim",
            "linear_key_head_dim",
            "linear_value_head_dim",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "hc_lowrank",
            "indexer_head_dim",
        )
    ]
    assert len(set(widths)) == len(widths)
    # A budget of two blocks of four: a 21-token row leaves blocks out.
    assert (config["indexer_budget"], config["indexer_compress_ratio"]) == (8, 4)


def test_hf_reference_runs_eager_kernels_over_filled_parameters() -> None:
    reference = hf_reference()
    assert reference.config._attn_implementation == "eager"
    assert reference.config._experts_implementation == "eager"
    # Hugging Face zero-initializes these; filled, they take part in the parity.
    state = reference.state_dict()
    assert state["model.layers.1.ple.conv1d.weight"].any()
    assert state["model.hyper_connection_mixer.hc_norm.weight"].any()


def test_published_hf_config_is_the_text_model_of_the_checkpoint() -> None:
    config = published_hf_config()
    assert config["model_type"] == "qwen4_moe"
    assert "vision_config" not in config
    text = from_plain(config["text_config"], dict[str, object])
    layers = from_plain(text["layer_types"], list[str])
    assert len(layers) == text["num_hidden_layers"] == 40
    assert [i for i, kind in enumerate(layers) if kind == "full_attention"] == list(
        range(3, 40, 4),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
