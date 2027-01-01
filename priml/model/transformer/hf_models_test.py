"""Each checkpoint's ``model_type`` finds its one model."""

from __future__ import annotations

import pytest

from priml.model.transformer.hf_models import HF_MODELS, hf_model
from priml.model.transformer.muse_glimmer import MuseGlimmer
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_5 import Qwen35
from priml.model.transformer.qwen4 import Qwen4


@pytest.mark.parametrize(
    ("model_type", "model"),
    [
        ("qwen3", Qwen3),
        ("qwen3_moe", Qwen3),
        ("qwen3_5", Qwen35),
        ("qwen3_5_text", Qwen35),
        ("qwen4_moe", Qwen4),
        ("qwen4_moe_text", Qwen4),
        ("muse_glimmer", MuseGlimmer),
        ("muse_glimmer_text", MuseGlimmer),
        ("llama", None),
    ],
)
def test_a_model_type_finds_the_model_that_reads_it(
    model_type: str,
    model: object,
) -> None:
    assert hf_model({"model_type": model_type}) is model


def test_no_two_models_claim_one_type() -> None:
    kinds = [kind for model in HF_MODELS for kind in model.Config().hf.model_types]
    assert len(kinds) == len(set(kinds))
    assert hf_model({}) is None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
