"""Shared Qwen4 test fixtures: a CPU-tiny configuration and its reference model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn

from priml.testing.bfb import fill_parameters
from priml.testing.qwen3_5 import HfReference, torch_reference


if TYPE_CHECKING:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
else:
    from wrapt import lazy_import

    Qwen4MoeTextConfig = lazy_import(
        "transformers.models.qwen4_moe.configuration_qwen4_moe",
        "Qwen4MoeTextConfig",
    )
    Qwen4MoeForCausalLM = lazy_import(
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "Qwen4MoeForCausalLM",
    )


def hf_config() -> dict[str, object]:
    """Return the CPU-tiny Qwen4 text configuration used by tests.

    Every width differs from the others, so a transposed axis cannot pass: four
    streams of 16, a mixer rank of 7, five experts of 12 and a shared one of 10,
    n-gram embeddings of 20, and an indexer budget of two blocks of four, so a row
    longer than 11 tokens leaves blocks out.

    Returns:
      config: Configuration values, as a ``config.json``'s ``text_config``.

    """
    return {
        "model_type": "qwen4_moe_text",
        "vocab_size": 67,
        "hidden_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 6,
        "linear_value_head_dim": 5,
        "linear_conv_kernel_dim": 4,
        "moe_intermediate_size": 12,
        "shared_expert_intermediate_size": 10,
        "num_experts": 5,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "hc_count": 4,
        "hc_lowrank": 7,
        "ple_layer_ids": [2],
        "ple_embed_dim": 20,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 97,
        "make_ngram_vocab_size_divisible_by": 8,
        "split_ngram_parts": 2,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 9,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "output_gate_type": "sigmoid",
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "eos_token_id": 3,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
        "tie_word_embeddings": False,
    }


def published_hf_config() -> dict[str, object]:
    """Return ``Qwen/Qwen4-35B-A3B``'s config.json at c93e56b88723044caa5fb44d752795e41f7a0cc8.

    Verbatim but for ``layer_types``, written as the pattern it lists, and less
    its ``vision_config``, which the text model never reads.

    Returns:
      config: The ``qwen4_moe`` configuration, its text config nested.

    """
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 248_056,
        "language_model_only": False,
        "model_type": "qwen4_moe",
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 248_044,
            "dtype": "bfloat16",
            "eos_token_id": 248_044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "initializer_range": 0.02,
            "layer_types": [*["linear_attention"] * 3, "full_attention"] * 10,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1_048_576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "mtp": {
                "hybrid": True,
                "layer_types": ["full_attention"],
                "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1,
                "rope_theta": 10_000_000,
            },
            "mtp_num_hidden_layers": 1,
            "mtp_use_dedicated_embeddings": False,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10_000_000,
            "num_attention_heads": 16,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 40,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "output_router_logits": False,
            "pad_token_id": None,
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10_000_000,
                "rope_type": "default",
            },
            "router_aux_loss_coef": 0.001,
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 128,
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": 248_320,
        },
        "tie_word_embeddings": False,
        "transformers_version": "5.26.0.dev0",
        "video_token_id": 248_057,
        "vision_end_token_id": 248_054,
        "vision_start_token_id": 248_053,
    }


def hf_reference() -> HfReference:
    """Return a randomly filled Hugging Face Qwen4 text model on its torch kernels.

    Every parameter is filled: Hugging Face zero-initializes the PLE convolution
    and the norms, which would leave both untested.

    Returns:
      reference: The eager-attention reference, its delta layers bound to Hugging
        Face's PyTorch fallbacks.

    """
    model: object = Qwen4MoeForCausalLM(
        Qwen4MoeTextConfig(
            **hf_config(),
            attn_implementation="eager",
            experts_implementation="eager",
        ),
    )
    assert isinstance(model, nn.Module)
    fill_parameters(model, std=0.5)
    for name, module in model.named_modules():
        if name.endswith("linear_attn"):
            torch_reference(module)
    assert isinstance(model, HfReference)
    return model
