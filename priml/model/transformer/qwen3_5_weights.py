"""Strict Hugging Face tensor mapping for the Qwen3.5 dense text language model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor, nn

import torch

from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.special import TiedLinear
from priml.model.transformer.block import TransformerBlock


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.model.custom_types import ChannelsInOutConfig, DeepModelConfig


def remap_hf_state_dict(
    state: dict[str, Tensor],
    config: DeepModelConfig,
    *,
    non_text: str = "reject",
) -> dict[str, Tensor]:
    """Map all text parameters, rejecting unexpected keys and malformed shapes.

    Args:
      state: HF text or conditional-generation checkpoint tensors.
      config: Native configuration parsed from the checkpoint's metadata.
      non_text: Reject extra weights by default. ``discard`` permits only
        ``model.visual.*``, ``visual.*``, ``mtp.*``, and ``model.mtp.*``.
        Language-model head weights always belong to the text model.

    Returns:
      mapped: Native parameters, preserving source dtype and device.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped weights.
      TypeError: A custom block cannot be mapped from the HF architecture.

    """
    if non_text not in ("reject", "discard"):
        raise ValueError(f"Unsupported non_text policy: {non_text!r}.")
    prefixes = [
        prefix
        for prefix in ("model.language_model.", "model.", "")
        if f"{prefix}embed_tokens.weight" in state
    ]
    if len(prefixes) != 1:
        raise ValueError("The checkpoint needs exactly one embed_tokens.weight.")
    prefix = prefixes[0]
    remaining = set(state)
    expected, finalized = _native_layout(config)
    assert isinstance(finalized.block, list)
    mapped: dict[str, Tensor] = {}
    for target, template in expected.items():
        pieces = [
            _take(
                state,
                remaining=remaining,
                name=name,
                shape=(rows, *template.shape[1:]),
            )
            for name, rows in _sources(
                target,
                rows=template.shape[0],
                prefix=prefix,
                blocks=finalized.block,
            )
        ]
        mapped[target] = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    if (
        isinstance(finalized.proj_out, TiedLinear.Config)
        and "lm_head.weight" in remaining
    ):
        head = _take(
            state,
            remaining=remaining,
            name="lm_head.weight",
            shape=tuple(mapped["proj_in.weight"].shape),
        )
        embedding = mapped["proj_in.weight"]
        if head.dtype != embedding.dtype:
            raise ValueError("Tied lm_head.weight must match the embedding dtype.")
        if head.device != embedding.device:
            raise ValueError("Tied lm_head.weight must match the embedding device.")
        if not torch.equal(head, embedding):
            raise ValueError("Tied lm_head.weight differs from the embedding weight.")
    if non_text == "discard":
        remaining = {
            name
            for name in remaining
            if not name.startswith(("model.visual.", "visual.", "mtp.", "model.mtp."))
        }
    if remaining:
        raise ValueError(f"Unexpected checkpoint weights: {sorted(remaining)}.")
    return mapped


def export_hf_state_dict(
    state: dict[str, Tensor],
    config: DeepModelConfig,
    *,
    prefix: str = "model.",
) -> dict[str, Tensor]:
    """Map all native parameters to Hugging Face names, splitting fused projections.

    The exact inverse of :func:`remap_hf_state_dict`. Both directions derive
    their names from :func:`_sources`, so the two maps cannot drift apart. A
    tied head emits no ``lm_head.weight``: the native module stores the shared
    tensor once under the embedding, safetensors refuses a duplicate, and the
    config's ``tie_word_embeddings`` carries the sharing downstream.

    Args:
      state: Native parameters, keyed as the built module's ``state_dict``.
      config: The native configuration that built the module.
      prefix: Text-namespace prefix for the emitted names. The flat text
        layout (``model.``) is what ``transformers`` and vLLM serve.

    Returns:
      mapped: HF text-checkpoint tensors, preserving source dtype and device.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped weights.
      TypeError: A custom block cannot be mapped to the HF architecture.

    """
    expected, _ = _native_layout(config)
    remaining = set(state)
    for target, template in expected.items():
        _take(state, remaining=remaining, name=target, shape=tuple(template.shape))
    if remaining:
        raise ValueError(f"Unexpected checkpoint weights: {sorted(remaining)}.")
    return {
        name: state[target][rows]
        for name, target, rows in export_hf_plan(config, prefix=prefix)
    }


def export_hf_plan(
    config: DeepModelConfig,
    *,
    prefix: str,
) -> list[tuple[str, str, slice]]:
    """Return where each exported tensor comes from, in :func:`export_hf_state_dict`'s order.

    A caller can then read one native weight at a time, as a weight sync that
    builds each tensor on demand does, without holding the whole state.

    Args:
      config: The native configuration that built the module.
      prefix: Text-namespace prefix for the emitted names.

    Returns:
      plan: ``(hf_name, native_name, rows)``: the Hugging Face tensor is
        ``state[native_name][rows]``; only a fused projection is read as several
        row ranges, in order.

    Raises:
      ValueError: The configuration holds a parameter Hugging Face has no name for.
      TypeError: A custom block cannot be mapped to the HF architecture.

    """
    expected, finalized = _native_layout(config)
    assert isinstance(finalized.block, list)
    plan: list[tuple[str, str, slice]] = []
    for target, template in expected.items():
        sources = _sources(
            target,
            rows=template.shape[0],
            prefix=prefix,
            blocks=finalized.block,
        )
        if len(sources) == 1:
            plan.append((sources[0][0], target, slice(None)))
            continue
        start = 0
        for name, rows in sources:
            plan.append((name, target, slice(start, start + rows)))
            start += rows
    return plan


def _native_layout(
    config: DeepModelConfig,
) -> tuple[dict[str, Tensor], DeepModelConfig]:
    """Return the meta-device native state dict and the finalized config."""
    with torch.device("meta"):
        module = config.make()
    if not isinstance(module, nn.Module):
        raise TypeError("A deep model config must build an nn.Module.")
    return module.state_dict(), config.copy_tree().finalize()


def _take(
    state: dict[str, Tensor],
    *,
    remaining: set[str],
    name: str,
    shape: tuple[int, ...],
) -> Tensor:
    if name not in remaining:
        raise ValueError(f"Missing checkpoint weight: {name}.")
    value = state[name]
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {shape}.")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be an unquantized floating-point tensor.")
    remaining.remove(name)
    return value


def _sources(
    target: str,
    *,
    rows: int,
    prefix: str,
    blocks: Sequence[ChannelsInOutConfig],
) -> list[tuple[str, int]]:
    """Return the HF tensors a native parameter's ``rows`` stack, each with its rows."""
    if target == "proj_in.weight":
        return [(f"{prefix}embed_tokens.weight", rows)]
    if target == "norm.weight":
        return [(f"{prefix}norm.weight", rows)]
    if target == "proj_out.weight":
        return [("lm_head.weight", rows)]
    parts = target.split(".")
    if len(parts) < 4 or parts[0] != "blocks":
        raise ValueError(f"Unsupported native checkpoint parameter: {target}.")
    layer = int(parts[1])
    block = blocks[layer]
    if not isinstance(block, TransformerBlock.Config):
        raise TypeError("HF mapping requires native TransformerBlock configurations.")
    base = f"{prefix}layers.{layer}."
    tail = ".".join(parts[2:])
    norms = {
        "norm1.weight": "input_layernorm.weight",
        "norm2.weight": "post_attention_layernorm.weight",
    }
    if tail in norms:
        return [(base + norms[tail], rows)]
    if tail == "ffn.up_proj.weight":
        return [
            (f"{base}mlp.{name}.weight", rows // 2) for name in ("gate_proj", "up_proj")
        ]
    if tail == "ffn.down_proj.weight":
        return [(base + "mlp.down_proj.weight", rows)]
    if tail.startswith("attn."):
        name = tail.removeprefix("attn.")
        module, _, leaf = name.partition(".")
        if isinstance(block.attn, GatedDeltaNet.Config):
            v_dim = block.attn.num_heads_v * block.attn.channels_v_head
            projections = {
                "proj_qkvz": [("in_proj_qkv", rows - v_dim), ("in_proj_z", v_dim)],
                "proj_ba": [("in_proj_b", rows // 2), ("in_proj_a", rows // 2)],
                "proj_qkv": [("in_proj_qkv", rows)],
                "proj_z": [("in_proj_z", rows)],
                "proj_b": [("in_proj_b", rows)],
                "proj_a": [("in_proj_a", rows)],
                "proj_out": [("out_proj", rows)],
            }
            if module in projections:
                return [
                    (f"{base}linear_attn.{hf}.{leaf}", part)
                    for hf, part in projections[module]
                ]
            return [(base + "linear_attn." + name, rows)]
        if isinstance(block.attn, GatedAttention.Config):
            kv = block.attn.num_heads_kv * block.attn.channels_head
            projections = {
                "proj_qkv": [("q_proj", rows - 2 * kv), ("k_proj", kv), ("v_proj", kv)],
                "proj_q": [("q_proj", rows)],
                "proj_k": [("k_proj", rows)],
                "proj_v": [("v_proj", rows)],
                "proj_out": [("o_proj", rows)],
                "norm_q": [("q_norm", rows)],
                "norm_k": [("k_norm", rows)],
            }
            if module in projections:
                return [
                    (f"{base}self_attn.{hf}.{leaf}", part)
                    for hf, part in projections[module]
                ]
            return [(base + "self_attn." + name, rows)]
    raise ValueError(f"Unsupported native checkpoint parameter: {target}.")
