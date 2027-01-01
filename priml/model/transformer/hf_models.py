"""Which model reads a Hugging Face checkpoint, by its ``config.json``'s ``model_type``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from priml.model.transformer.muse_glimmer import MuseGlimmer
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.qwen3_5 import Qwen35
from priml.model.transformer.qwen4 import Qwen4


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.transformer.hf_transformer import HfTransformer


HF_MODELS: Final[tuple[type[HfTransformer], ...]] = (Qwen3, Qwen35, Qwen4, MuseGlimmer)
"""Every model priml loads from a Hugging Face checkpoint; a new one is one line here."""


def hf_model(hf_config: Mapping[str, object]) -> type[HfTransformer] | None:
    """Return the model that reads a checkpoint, as ``AutoModel`` does.

    Args:
      hf_config: The checkpoint's parsed ``config.json``.

    Returns:
      model: Its class; None when priml has none for its ``model_type``.

    """
    kind = hf_config.get("model_type")
    return next(
        (model for model in HF_MODELS if kind in model.Config().hf.model_types),
        None,
    )
