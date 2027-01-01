"""Hugging Face checkpoints, loaded ready for the paged sampler."""

from __future__ import annotations

from typing import TYPE_CHECKING

from configgle import traverse
from treekle import json_loads

from priml import hub
from priml.model.attention.attention import Attention
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kernel import Sdpa
from priml.model.moe import MoE
from priml.model.transformer.hf_models import hf_model


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import torch

    from priml.model.transformer.transformer import Transformer


__all__ = ["load_sampled_transformer"]


def load_sampled_transformer(
    path_or_repo: Path | str,
    *,
    devices: Sequence[torch.device],
    dtype: torch.dtype | None = None,
) -> Transformer | None:
    """Load a dense checkpoint for the paged sampler, across ``devices``.

    Args:
      path_or_repo: Local checkpoint directory, or a HuggingFace repo id.
      devices: Where the blocks go, in order, split by their weight; the
        embedding goes on the first and the head on the last. One holds all.
      dtype: The weights' type; ``None`` keeps the checkpoint's.

    Returns:
      model: In eval mode, every attention on ``Sdpa``; ``None`` when priml
        ports no dense model of the checkpoint's ``model_type``.

    """
    directory = hub.hf_checkpoint_dir(path_or_repo)
    config = json_loads((directory / "config.json").read_text(), dict[str, object])
    ported = hf_model(config)
    # A mixture's loop over its experts, sized by the tokens each gets, fits no graph.
    if ported is None or any(traverse(ported.Config.from_hf(config), MoE.Config)):
        return None
    # Loaded on the host, then placed: a model split across GPUs fits on none.
    model = ported.load(directory, device="cpu", dtype=dtype)
    model.eval()
    _place(model, devices)
    # Only Sdpa reads keys from the sampler's pages; GatedAttention's default
    # kernel, SdpaNaive, does not.
    for module in model.modules():
        if isinstance(module, (Attention, GatedAttention)):
            module.attn_kernel = Sdpa.Config().make()
    return model


def _place(model: Transformer, devices: Sequence[torch.device]) -> None:
    """Move ``model``'s blocks, in order, across ``devices`` by their weight."""
    sizes = [sum(p.numel() for p in block.parameters()) for block in model.blocks]
    done = 0
    for block, size in zip(model.blocks, sizes, strict=True):
        block.to(devices[done * len(devices) // sum(sizes)])
        done += size
    for name, child in model.named_children():
        if name != "blocks":
            child.to(devices[0] if name == "proj_in" else devices[-1])
