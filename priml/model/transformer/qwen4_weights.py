"""Strict Hugging Face tensor mapping for the Qwen4 MoE text language model.

One plan names where every Hugging Face tensor comes from; loading inverts it,
so the two directions cannot drift. A checkpoint stores each layer's experts as
two stacked tensors, the n-gram table as ``table_shards`` row chunks, and the
shared expert's gate and up projections apart; the native model holds one
module per expert, one table, and the fused projection.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, NamedTuple

import itertools
import math

from torch import Tensor, nn

import torch

from priml.model.hyper_connection import HyperConnectionBlock
from priml.model.moe import MoE
from priml.model.ple import PerLayerEmbedding


if TYPE_CHECKING:
    from priml.model.custom_types import DeepModelConfig


NON_TEXT: Final = ("model.visual.", "visual.", "mtp.", "model.mtp.")
"""Checkpoint subtrees ``non_text="discard"`` leaves unread: vision and MTP."""


class Source(NamedTuple):
    """Where one Hugging Face tensor comes from.

    It is ``state[natives[0]][rows]``, or, for several natives,
    ``torch.stack([state[n] for n in natives])``.
    """

    name: str
    """The Hugging Face name."""

    natives: tuple[str, ...]
    """Native parameter or buffer names, stacked in order when several."""

    rows: slice
    """Rows of the one native tensor; the whole of each stacked one."""


def remap_hf_state_dict(
    state: dict[str, Tensor],
    config: DeepModelConfig,
    *,
    non_text: str = "reject",
) -> dict[str, Tensor]:
    """Map every text tensor, rejecting unexpected keys and malformed shapes.

    Args:
      state: Hugging Face tensors: a checkpoint's (``model.language_model.``,
        a sharded n-gram table) or an in-memory model's (``model.``, one table).
      config: Native configuration parsed from the checkpoint's metadata.
      non_text: ``reject`` refuses any extra tensor; ``discard`` leaves
        :data:`NON_TEXT` subtrees unread.

    Returns:
      mapped: Native tensors, preserving source dtype and device; stacked
        experts and table chunks are views or concatenations of them.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped tensors.

    """
    if non_text not in ("reject", "discard"):
        raise ValueError(f"Unsupported non_text policy: {non_text!r}.")
    prefixes = [
        prefix
        for prefix in ("model.language_model.", "model.")
        if f"{prefix}embed_tokens.weight" in state
    ]
    if len(prefixes) != 1:
        raise ValueError("The checkpoint needs exactly one embed_tokens.weight.")
    expected, finalized = _native_layout(config)
    plan = _plan(finalized, expected, prefix=prefixes[0])
    state = _sharded_tables(state, plan)
    remaining = set(state)
    # The plan lists a native tensor's row ranges in order.
    parts: dict[str, list[Tensor]] = {name: [] for name in expected}
    for source in plan:
        if len(source.natives) == 1:
            native = source.natives[0]
            shape = _rows_shape(expected[native], source.rows)
            tensor = _take(state, remaining=remaining, name=source.name, shape=shape)
            parts[native].append(tensor)
            continue
        template = expected[source.natives[0]]
        shape = (len(source.natives), *template.shape)
        tensor = _take(state, remaining=remaining, name=source.name, shape=shape)
        for native, piece in zip(source.natives, tensor.unbind(), strict=True):
            parts[native].append(piece)
    mapped = {
        native: pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        for native, pieces in parts.items()
    }
    if non_text == "discard":
        remaining = {name for name in remaining if not name.startswith(NON_TEXT)}
    if remaining:
        raise ValueError(f"Unexpected checkpoint weights: {sorted(remaining)}.")
    return mapped


def export_hf_state_dict(
    state: dict[str, Tensor],
    config: DeepModelConfig,
    *,
    prefix: str = "model.language_model.",
) -> dict[str, Tensor]:
    """Map every native tensor to its checkpoint name: the inverse of the remap.

    Args:
      state: Native tensors, keyed as the built module's ``state_dict``.
      config: The native configuration that built the module.
      prefix: Text-namespace prefix: the published checkpoint's by default.

    Returns:
      mapped: Checkpoint tensors; experts stacked, the n-gram table in chunks.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped tensors.

    """
    expected, _ = _native_layout(config)
    remaining = set(state)
    for name, template in expected.items():
        _take(state, remaining=remaining, name=name, shape=tuple(template.shape))
    if remaining:
        raise ValueError(f"Unexpected native weights: {sorted(remaining)}.")
    return {
        source.name: state[source.natives[0]][source.rows]
        if len(source.natives) == 1
        else torch.stack([state[native] for native in source.natives])
        for source in export_hf_plan(config, prefix=prefix)
    }


def export_hf_plan(
    config: DeepModelConfig,
    *,
    prefix: str = "model.language_model.",
) -> list[Source]:
    """Return where each checkpoint tensor comes from, in the backbone's order.

    A caller can read one native tensor at a time, as a weight sync building
    each on demand does, without holding the whole state.

    Args:
      config: The native configuration that built the module.
      prefix: Text-namespace prefix for the emitted names.

    Returns:
      plan: One :class:`Source` per checkpoint tensor.

    """
    expected, finalized = _native_layout(config)
    return _plan(finalized, expected, prefix=prefix)


def _native_layout(
    config: DeepModelConfig,
) -> tuple[dict[str, Tensor], DeepModelConfig]:
    """Return the meta-device native state dict and the finalized config."""
    with torch.device("meta"):
        module = config.make()
    assert isinstance(module, nn.Module)
    return module.state_dict(), config.copy_tree().finalize()


def _plan(
    config: DeepModelConfig,
    expected: dict[str, Tensor],
    *,
    prefix: str,
) -> list[Source]:
    blocks = config.block
    assert isinstance(blocks, list)
    plan: list[Source] = []
    for target, template in expected.items():
        layer, _, tail = target.removeprefix("blocks.").partition(".")
        if target == "proj_out.weight":
            plan.append(Source("lm_head.weight", (target,), slice(None)))
            continue
        if not target.startswith("blocks."):
            plan.append(
                Source(_renamed(target, _MODEL, base=prefix), (target,), slice(None)),
            )
            continue
        block = blocks[int(layer)]
        assert isinstance(block, HyperConnectionBlock.Config)
        base = f"{prefix}layers.{layer}."
        if tail.startswith("ffn.experts."):
            plan += _expert_sources(target, tail, block=block, base=base)
        elif tail == "ffn.shared_experts.0.up_proj.weight":
            # The fused rows are gate, then up.
            half = template.shape[0] // 2
            plan += [
                Source(
                    f"{base}mlp.shared_expert.gate_proj.weight",
                    (target,),
                    slice(0, half),
                ),
                Source(
                    f"{base}mlp.shared_expert.up_proj.weight",
                    (target,),
                    slice(half, 2 * half),
                ),
            ]
        elif tail == "ple.ngram.table.weight":
            assert isinstance(block.ple, PerLayerEmbedding.Config)
            rows = template.shape[0]
            size = math.ceil(rows / block.ple.ngram.table_shards)
            plan += [
                Source(
                    f"{base}ple.ple_embedding.ngram_embedding.shard_{index}.weight",
                    (target,),
                    slice(start, min(start + size, rows)),
                )
                for index, start in enumerate(range(0, rows, size))
            ]
        else:
            plan.append(
                Source(_renamed(tail, _LAYER, base=base), (target,), slice(None)),
            )
    return plan


def _expert_sources(
    target: str,
    tail: str,
    *,
    block: HyperConnectionBlock.Config,
    base: str,
) -> list[Source]:
    """Return a layer's stacked expert tensor, named at its first expert alone."""
    _, _, expert, projection, _ = tail.split(".")
    if expert != "0":
        return []
    assert isinstance(block.ffn, MoE.Config)
    stem = target.removesuffix(f"0.{projection}.weight")
    natives = tuple(
        f"{stem}{index}.{projection}.weight"
        for index in range(block.ffn.router.num_experts)
    )
    stacked = "gate_up_proj" if projection == "up_proj" else "down_proj"
    return [Source(f"{base}mlp.experts.{stacked}", natives, slice(None))]


def _renamed(name: str, table: tuple[tuple[str, str], ...], *, base: str) -> str:
    """Return ``name`` with the first matching native prefix replaced by its HF one."""
    for native, hf in table:
        if name.startswith(native):
            return base + hf + name.removeprefix(native)
    raise ValueError(f"Hugging Face's Qwen4 holds no tensor for {name}.")


def _sharded_tables(state: dict[str, Tensor], plan: list[Source]) -> dict[str, Tensor]:
    """Return ``state`` with an in-memory model's one n-gram table as the plan's chunks."""
    shards = [source for source in plan if ".ngram_embedding.shard_" in source.name]
    result = dict(state)
    for table, group in itertools.groupby(
        shards,
        key=lambda s: s.name.rpartition(".shard_")[0],
    ):
        whole = f"{table}.weight"
        if whole in result:
            tensor = result.pop(whole)
            for source in group:
                result[source.name] = tensor[source.rows]
    return result


def _rows_shape(template: Tensor, rows: slice) -> tuple[int, ...]:
    count = len(range(*rows.indices(template.shape[0])))
    return (count, *template.shape[1:])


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
    remaining.remove(name)
    return value


_MODEL: Final = (
    ("proj_in.weight", "embed_tokens.weight"),
    ("norm.norm.", "hyper_connection_mixer.hc_norm."),
    ("norm.proj_down.", "hyper_connection_mixer.input_mix_weight_down."),
    ("norm.proj_up.", "hyper_connection_mixer.input_mix_weight_up."),
)
"""Model-level native prefixes and their names below the text prefix."""

_LAYER: Final = (
    *(
        (f"{mixer}.{native}", f"{hf}.{name}")
        for mixer, hf in (
            ("mix_attn", "attn_hyper_connection"),
            ("mix_ffn", "mlp_hyper_connection"),
        )
        for native, name in (
            ("norm.", "hc_norm."),
            ("proj_down.", "input_mix_weight_down."),
            ("proj_up.", "input_mix_weight_up."),
            ("proj_inject.", "block_inject_weight."),
        )
    ),
    ("attn.attn.proj_q.", "self_attn.q_proj."),
    ("attn.attn.proj_k.", "self_attn.k_proj."),
    ("attn.attn.proj_v.", "self_attn.v_proj."),
    ("attn.attn.proj_out.", "self_attn.o_proj."),
    ("attn.attn.norm_q.", "self_attn.q_norm."),
    ("attn.attn.norm_k.", "self_attn.k_norm."),
    ("attn.indexer.proj_qk.", "self_attn.indexer.index_qk_proj."),
    ("attn.indexer.norm_q.", "self_attn.indexer.q_layernorm."),
    ("attn.indexer.norm_k.", "self_attn.indexer.k_layernorm."),
    ("attn.proj_qkv.", "linear_attn.in_proj_qkv."),
    ("attn.proj_z.", "linear_attn.in_proj_z."),
    ("attn.proj_b.", "linear_attn.in_proj_b."),
    ("attn.proj_a.", "linear_attn.in_proj_a."),
    ("attn.proj_out.", "linear_attn.out_proj."),
    ("attn.A_log", "linear_attn.A_log"),
    ("attn.dt_bias", "linear_attn.dt_bias"),
    ("attn.conv1d.", "linear_attn.conv1d."),
    ("attn.norm.", "linear_attn.norm."),
    ("ffn.router.gate.", "mlp.gate."),
    ("ffn.shared_gate.", "mlp.shared_expert_gate."),
    ("ffn.shared_experts.0.down_proj.", "mlp.shared_expert.down_proj."),
    ("ple.ngram.layer_multipliers", "ple.ple_embedding.layer_multipliers"),
    ("ple.ngram.head_sizes", "ple.ple_embedding.ngram_heads_vocab_sizes"),
    ("ple.ngram.head_offsets", "ple.ple_embedding.ngram_heads_offsets"),
    ("ple.conv_weight", "ple.conv1d.weight"),
    ("ple.proj_key.", "ple.key_proj."),
    ("ple.proj_value.", "ple.value_proj."),
    ("ple.norm_key.", "ple.norm_key."),
    ("ple.norm_query.", "ple.norm_query."),
    ("ple.norm_conv.", "ple.norm_conv."),
)
"""A layer's native prefixes and their names below ``layers.N.``."""
