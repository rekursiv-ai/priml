"""Shared Muse Glimmer test fixtures: a CPU-tiny configuration and its reference model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final


if TYPE_CHECKING:
    from torch import nn
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
    )
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerForConditionalGeneration,
    )

    from priml.testing import bfb, qwen3_5
else:
    from wrapt import lazy_import

    # Torch, ~1050 ms; the configurations need none of these.
    nn = lazy_import("torch.nn")
    bfb = lazy_import("priml.testing.bfb")
    qwen3_5 = lazy_import("priml.testing.qwen3_5")
    MuseGlimmerConfig = lazy_import(
        "transformers.models.muse_glimmer.configuration_muse_glimmer",
        "MuseGlimmerConfig",
    )
    MuseGlimmerForConditionalGeneration = lazy_import(
        "transformers.models.muse_glimmer.modeling_muse_glimmer",
        "MuseGlimmerForConditionalGeneration",
    )


HF_CONFIG: Final[dict[str, object]] = {
    "model_type": "muse_glimmer_text",
    "vocab_size": 37,
    "hidden_size": 16,
    "intermediate_size": 10,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 6,
    "hidden_activation": "silu",
    "rms_norm_eps": 1e-4,
    "post_norm_eps": 1e-6,
    "qk_scale_factor": 2.5,
    "output_multiplier": 0.3,
    "final_logit_softcapping": 2.0,
    "sliding_window": 5,
    "layer_types": [*["sliding_attention"] * 3, "full_attention"],
    "layer_rope_theta": [10_000.0, 10_000.0, 10_000.0, 0],
    "rope_parameters": {"rope_type": "default", "rope_theta": 10_000.0},
    "tie_word_embeddings": False,
}
"""The CPU-tiny text configuration, as a ``config.json``'s ``text_config``.

Every width differs from the others, so a transposed axis cannot pass. The window
holds five tokens, so a longer row leaves keys out. No epsilon or scale is the
parser's default, so one it fails to read shows."""

CONDITIONAL_HF_CONFIG: Final[dict[str, object]] = {
    "model_type": "muse_glimmer",
    "text_config": HF_CONFIG,
    "vision_config": {
        "model_type": "muse_glimmer_vision",
        "hidden_size": 8,
        "intermediate_size": 6,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "patch_size": 2,
    },
    "image_token_id": 35,
    "video_token_id": 36,
    "out_hidden_size": 32,
    "projector_hidden_size": 7,
}
""":data:`HF_CONFIG` nested as the published checkpoint's is, beside a one-layer vision."""

PUBLISHED_HF_CONFIG: Final[dict[str, object]] = {
    "model_type": "muse_glimmer",
    "text_config": {
        "model_type": "muse_glimmer_text",
        "vocab_size": 202_048,
        "hidden_size": 6656,
        "intermediate_size": 19_968,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "hidden_activation": "silu",
        "initializer_range": 0.02,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-05,
        "post_norm_eps": 1e-08,
        "qk_scale_factor": 3.87,
        "output_multiplier": 0.19611613513818404,
        "final_logit_softcapping": 20.0,
        "sliding_window": 2048,
        "layer_types": [*["sliding_attention"] * 3, "full_attention"] * 13,
        "layer_rope_theta": [*[500_000.0] * 3, 0] * 13,
        "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"},
    },
}
"""What the text model reads of ``meta-models/Muse-Glimmer-1.5-30B``'s config.json.

At 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa, its per-layer lists written as the
pattern they hold."""


def hf_reference() -> qwen3_5.HfReference:
    """Return a randomly filled Hugging Face Muse Glimmer on its eager kernels.

    Every parameter is filled: Hugging Face starts the centered norms at zero,
    which would leave their scales untested.

    Returns:
      reference: The conditional-generation model of :data:`CONDITIONAL_HF_CONFIG`.

    """
    model: object = MuseGlimmerForConditionalGeneration(
        # ``from_dict`` needs a config: the class alone is the 30B, which no test holds.
        MuseGlimmerConfig.from_dict(
            dict(CONDITIONAL_HF_CONFIG),
            attn_implementation="eager",
        ),
    )
    assert isinstance(model, nn.Module)
    bfb.fill_parameters(model, std=0.5)
    assert isinstance(model, qwen3_5.HfReference)
    return model
