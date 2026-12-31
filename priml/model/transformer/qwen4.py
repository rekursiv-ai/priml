"""Native Qwen4 mixture-of-experts text language model.

Qwen4 keeps ``num_streams`` copies of the residual (hyper-connections), mixes
them into each sublayer's input and weighs each output back into every one.
Three layers in four are Gated DeltaNet; every fourth is gated attention over
the keys a block indexer selects. Each feed-forward is a routed MoE plus a
gated shared expert, and named layers add hashed n-gram embeddings (PLE). A
last mixer, not a norm, turns the streams into the head's input.

References:
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
    ``Qwen4MoeTextModel``.

"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, Self, cast, override

import itertools
import math

from configgle import Makeable, Makes
from torch import Tensor, nn
from treekle import from_plain, json_loads

import torch

from priml import hub
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.indexed_attention import BlockSelector, IndexedAttention
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE
from priml.model.conv import Conv1d, SequenceConv1d
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsInOutConfig,
    ChannelsOut,
    DenseLinearProjection,
    TensorModule,
    chain,
    propagate_attr,
    stream,
)
from priml.model.embedding import Embedding
from priml.model.hyper_connection import (
    HyperConnectionBlock,
    HyperConnectionInjector,
    HyperConnectionMixer,
    inherit_num_streams,
)
from priml.model.linear import Linear
from priml.model.moe import MoE, SoftmaxRouter
from priml.model.norm import CenteredRMSNorm, GroupedCenteredRMSNorm, RMSNormGated
from priml.model.ple import HashedNgramEmbedding, PerLayerEmbedding
from priml.model.special import TiedLinear
from priml.model.state_dict import (
    checkpoint_model,
    native_layout,
    refuse_unread,
    take_tensor,
    text_prefix,
)
from priml.model.swiglu import SwiGLU
from priml.model.transformer.qwen3_5 import (
    gated_attention_config,
    gated_delta_config,
    positive_field,
    positive_float_field,
    qwen35_delta_net,
    qwen35_layer_types,
    qwen35_text_config,
)
from priml.model.transformer.transformer import Transformer


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.attention.gated_delta_net import GatedDeltaNet
    from priml.model.custom_types import DeepModelConfig
    from priml.model.init import InitFn


def _default_blocks() -> list[ChannelsInOutConfig]:
    """Return Qwen4-35B-A3B's layers."""
    blocks: list[ChannelsInOutConfig] = []
    for index in range(40):
        block = HyperConnectionBlock.Config()
        block.mix_attn = _default_injector()
        block.mix_ffn = _default_injector()
        block.attn = _default_indexed() if index % 4 == 3 else _default_delta()
        block.ffn = _default_moe()
        if index == 1:
            block.ple = _default_ple()
        blocks.append(block)
    return blocks


def _default_linear() -> Linear.Config:
    projection = Linear.Config()
    projection.init_weight = partial(nn.init.normal_, std=0.02)
    return projection


def _default_mixer() -> HyperConnectionMixer.Config:
    mixer = HyperConnectionMixer.Config()
    mixer.rank = 256
    mixer.proj_down = _default_linear()
    mixer.proj_up = _default_linear()
    return mixer


def _default_injector() -> HyperConnectionInjector.Config:
    mixer = HyperConnectionInjector.Config()
    mixer.rank = 256
    mixer.proj_down = _default_linear()
    mixer.proj_up = _default_linear()
    mixer.proj_inject = _default_linear()
    return mixer


def _default_delta() -> GatedDeltaNet.Config:
    delta = qwen35_delta_net(eps=1e-6)
    delta.num_heads_k = 16
    delta.num_heads_v = 32
    delta.channels_k_head = 128
    delta.channels_v_head = 128
    delta.conv_kernel_size = 4
    delta.init_weight = partial(nn.init.normal_, std=0.02)
    norm = delta.norm
    assert isinstance(norm, RMSNormGated.Config)
    norm.activation = torch.sigmoid
    return delta


def _default_indexed() -> IndexedAttention.Config:
    indexed = IndexedAttention.Config()
    attention = indexed.attn = GatedAttention.Config()
    attention.num_heads = 16
    attention.num_heads_kv = 2
    attention.channels_head = 256
    attention.init_weight = partial(nn.init.normal_, std=0.02)
    attention.norm_qk = CenteredRMSNorm.Config()
    rope = attention.rope = RoPE.Config()
    rope.channels_head = 64
    rope.frequencies = HuggingFaceFrequencies.Config(base=1e7)
    indexer = indexed.indexer = BlockSelector.Config()
    indexer.num_heads = 4
    indexer.channels_head = 128
    indexer.budget = 2048
    indexer.proj_qk = _default_linear()
    indexer.rope = rope.copy_tree()
    return indexed


def _default_moe() -> GatedSharedMoE.Config:
    moe = GatedSharedMoE.Config()
    router = moe.router = SoftmaxRouter.Config()
    router.num_experts = 256
    router.top_k = 8
    router.norm_topk_prob = True
    router.proj_gate = _default_linear()
    expert = moe.expert = SwiGLU.Config()
    expert.channels_hidden = 512
    expert.init_weight = expert.init_weight_out = partial(nn.init.normal_, std=0.02)
    shared = moe.shared_expert = expert.copy_tree()
    shared.split_gate_projection = True
    moe.shared_gate = _default_linear()
    moe.aux_loss_weight = 0.0
    return moe


def _default_ple() -> PerLayerEmbedding.Config:
    ple = PerLayerEmbedding.Config()
    ngram = ple.ngram = HashedNgramEmbedding.Config()
    ngram.channels_out = 2048
    ngram.order = 3
    ngram.heads_per_order = 8
    ngram.num_buckets = 10_000_000
    ngram.round_rows_to = 512
    ngram.eos = 248_044
    ngram.table_shards = 128
    table = ngram.table = Embedding.Config()
    table.init_weight = partial(nn.init.normal_, std=0.02)
    ple.proj_key = _default_linear()
    ple.proj_value = _default_linear()
    conv = Conv1d.Config()
    conv.kernel_size = 4
    conv.dilation = 3
    conv.padding = 9
    conv.groups = -1
    conv.init_weight = nn.init.zeros_
    ple.conv = SequenceConv1d.Config(conv=conv)
    return ple


class Qwen4(Transformer):
    """A stack of hyper-connection blocks, an embedding, and a mixer before the head."""

    class Config(Makes["Qwen4"], Transformer.Config):
        """Qwen4-35B-A3B's text model; widths come from ``from_hf``.

        ``channels_in`` is ``hidden_size`` and ``channels_out`` the vocabulary, which
        sizes the embedding's rows and bounds the n-gram hashes too.
        """

        proj_in: Makeable[TensorModule] | None = field(
            default_factory=lambda: Embedding.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """Token embedding over the vocabulary."""

        proj_out: Makeable[TensorModule] | None = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """The head, untied from the embedding."""

        block: ChannelsInOutConfig | list[ChannelsInOutConfig] = field(
            default_factory=_default_blocks,
        )
        """Forty layers: three Gated DeltaNet, then indexed attention, four times
        ten; each a gated shared MoE, the second with PLE."""

        num_streams: int = 4
        """Residual streams; every block and the final mixer inherit it."""

        norm: Makeable[TensorModule] = field(default_factory=_default_mixer)
        """Mixes the streams into the head's input, in place of a final norm."""

        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self:
            """Parse the text architecture from a Hugging Face configuration.

            Args:
              config: A ``qwen4_moe_text`` config, or a ``qwen4_moe`` one holding it.

            Returns:
              result: Native configuration, one block config per layer.

            Raises:
              ValueError: An architecture field is unsupported or invalid.

            """
            config = _text_config(config)
            result = cls()
            result.channels_in = positive_field(config, name="hidden_size")
            result.channels_out = positive_field(config, name="vocab_size")
            result.num_streams = positive_field(config, name="hc_count")
            init = _init(config)
            embedding = result.proj_in = Embedding.Config()
            embedding.init_weight = init
            if from_plain(config.get("tie_word_embeddings"), bool, default=False):
                head = result.proj_out = TiedLinear.Config()
                head.tied = "proj_in"
            else:
                projection = result.proj_out = Linear.Config()
                projection.init_weight = init
            result.norm = _mixer(config, HyperConnectionMixer.Config())
            result.block = _blocks(config)
            return result

        @override
        def finalize(self) -> Self:
            blocks = self.block if isinstance(self.block, list) else [self.block]
            for config in (*blocks, self.norm):
                inherit_num_streams(config, self.num_streams)
            # The vocabulary is stated once, as the output width.
            if self.channels_out != -1:
                propagate_attr(
                    self.proj_in,
                    "channels_in",
                    self.channels_out,
                    protocol=ChannelsIn,
                )
                for block in blocks:
                    _bound_ngrams(block, vocabulary=self.channels_out)
            propagate_attr(
                self.norm,
                "channels_in",
                self.channels_in,
                protocol=ChannelsIn,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.num_streams = config.num_streams
        self.norm = config.norm.make()

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> Qwen4:
        """Load a local Hugging Face checkpoint's text model; vision and MTP are dropped.

        Args:
          path: Directory containing config.json and safetensors shards.
          device: Target device for the native model.
          dtype: Target dtype; defaults to the serialized embedding dtype.

        Returns:
          model: Native text language model; every text tensor loaded.

        """
        directory = Path(path)
        config = cls.Config.from_hf(
            json_loads((directory / "config.json").read_text(), dict[str, object]),
        )
        model = cls.from_checkpoint(
            config,
            hub.load_local_state_dict(directory),
            non_text="discard",
        )
        if dtype is None:
            dtype = model.get_parameter("proj_in.weight").dtype
        return model.to(device=device, dtype=dtype)

    @classmethod
    def from_checkpoint(
        cls,
        config: Config,
        hf_state_dict: Mapping[str, Tensor],
        *,
        non_text: Literal["reject", "discard"],
    ) -> Qwen4:
        """Build ``config`` with a Hugging Face checkpoint's tensors as its weights.

        Args:
          config: The architecture, as ``Config.from_hf`` parses it and a caller
            edits it.
          hf_state_dict: The checkpoint's tensors, by Hugging Face name.
          non_text: Refuse vision and MTP tensors, or leave them unread.

        Returns:
          model: The model, its weights the checkpoint's own, on their device.

        """
        weights = remap_hf_state_dict(
            state=dict(hf_state_dict),
            config=config,
            non_text=non_text,
        )
        # RoPE's dtype marker is not in the checkpoint.
        return checkpoint_model(config, weights, rebuilt=(RoPE,))

    @override
    def reset_parameters(self) -> None:
        """Initialize the stack and the final mixer."""
        super().reset_parameters()
        self.norm.reset_parameters()

    @override
    def project_to_logits(self, hidden: Tensor, **kwargs: object) -> Tensor:
        """Mix the streams into one, then apply the head.

        Args:
          hidden: Streams ``[..., sequence, num_streams * channels_in]``.
          **kwargs: Messages forwarded to the head.

        Returns:
          output: Logits, or the mixed hidden states without a head.

        """
        return super().project_to_logits(self.norm(hidden), **kwargs)

    @override
    def forward(self, x: Tensor, /, **kwargs: object) -> Tensor:
        """Compute logits from token ids.

        Args:
          x: Token ids ``[batch, sequence]``.
          **kwargs: Block messages: ``positions`` and ``cu_seqlens``, whose packed
            rows each restart their positions, recurrences and n-grams.

        Returns:
          logits: ``[batch, sequence, channels_out]``.

        Raises:
          ValueError: A cache is passed; Qwen4 decodes only in vLLM here.

        """
        if kwargs.get("cache") is not None:
            raise ValueError("Qwen4 runs whole sequences; it keeps no cache.")
        if self.proj_in is None:
            raise ValueError("Qwen4 reads token ids through its embedding.")
        hidden = self.proj_in(x)
        streams = hidden.repeat(*([1] * (hidden.ndim - 1)), self.num_streams)
        bus = {**kwargs, "input_ids": x}
        return self.project_to_logits(stream(chain(self.blocks, streams, **bus)))


class GatedSharedMoE(MoE):
    """An MoE whose shared experts' sum each token scales by its own sigmoid gate.

    Qwen2-MoE's and Qwen4's arithmetic, in Hugging Face's order: the shared
    experts run before routing and the gate after the routed experts. The order
    in which ``x``'s consumers are built fixes the order its gradient sums them
    in, so it is part of matching the reference bit for bit.
    """

    class Config(Makes["GatedSharedMoE"], MoE.Config, kw_only=False):
        _: KW_ONLY

        num_shared_experts: int = 1
        """Experts every token passes through, under the gate."""

        shared_gate: Makeable[DenseLinearProjection] = field(
            default_factory=Linear.Config,
        )
        """``channels_in -> 1``: each token's gate logit on the shared experts."""

        @override
        def finalize(self) -> Self:
            propagate_attr(
                self.shared_gate,
                "channels_in",
                self.channels_in if self.channels_in != -1 else self.channels_out,
                protocol=ChannelsIn,
            )
            propagate_attr(self.shared_gate, "channels_out", 1, protocol=ChannelsOut)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.shared_gate = config.shared_gate.make()

    @override
    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        super().reset_parameters()
        self.shared_gate.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        shape = x.shape
        x_flat = x.reshape(-1, shape[-1])
        shared = [
            cast(Tensor, expert(x_flat, **kwargs)) for expert in self.shared_experts
        ]
        y = self._route(x_flat, **kwargs)
        if shared:
            total = shared[0]
            for output in shared[1:]:
                total = total + output
            y = y + torch.sigmoid(self.shared_gate(x_flat)) * total
        return y.reshape(*shape[:-1], self.channels_out)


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
        :data:`~priml.model.state_dict.NON_TEXT` subtrees unread.

    Returns:
      mapped: Native tensors, preserving source dtype and device; stacked
        experts and table chunks are views or concatenations of them.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped tensors.

    """
    prefix = text_prefix(state, prefixes=("model.language_model.", "model."))
    expected, finalized = native_layout(config)
    plan = _plan(finalized, expected, prefix=prefix)
    state = _sharded_tables(state, plan)
    remaining = set(state)
    # The plan lists a native tensor's row ranges in order.
    parts: dict[str, list[Tensor]] = {name: [] for name in expected}
    for source in plan:
        template = expected[source.natives[0]]
        stacked = len(source.natives) > 1
        tensor = take_tensor(
            state,
            remaining=remaining,
            name=source.name,
            shape=(len(source.natives), *template.shape)
            if stacked
            else _rows_shape(template, source.rows),
            floating=template.is_floating_point(),
        )
        for index, native in enumerate(source.natives):
            parts[native].append(tensor[index] if stacked else tensor)
    mapped = {
        native: pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        for native, pieces in parts.items()
    }
    refuse_unread(remaining, non_text=non_text)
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
    expected, _ = native_layout(config)
    remaining = set(state)
    for name, template in expected.items():
        take_tensor(
            state,
            remaining=remaining,
            name=name,
            shape=tuple(template.shape),
            floating=template.is_floating_point(),
        )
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
    expected, finalized = native_layout(config)
    return _plan(finalized, expected, prefix=prefix)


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
                    slice(half),
                ),
                Source(
                    f"{base}mlp.shared_expert.up_proj.weight",
                    (target,),
                    slice(half, None),
                ),
            ]
        elif tail == "ple.ngram.table.weight":
            assert isinstance(block.ple, PerLayerEmbedding.Config)
            assert isinstance(block.ple.ngram, HashedNgramEmbedding.Config)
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
    for _, group in itertools.groupby(shards, key=lambda s: s.natives):
        chunks = list(group)
        whole = chunks[0].name.replace(".shard_0.", ".")
        if whole in result:
            tensor = result.pop(whole)
            for source in chunks:
                result[source.name] = tensor[source.rows]
    return result


def _rows_shape(template: Tensor, rows: slice) -> tuple[int, ...]:
    count = len(range(*rows.indices(template.shape[0])))
    return (count, *template.shape[1:])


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
    ("ple.conv.conv.", "ple.conv1d."),
    ("ple.proj_key.", "ple.key_proj."),
    ("ple.proj_value.", "ple.value_proj."),
    ("ple.norm_key.", "ple.norm_key."),
    ("ple.norm_query.", "ple.norm_query."),
    ("ple.norm_conv.", "ple.norm_conv."),
)
"""A layer's native prefixes and their names below ``layers.N.``."""


def _text_config(config: Mapping[str, object]) -> dict[str, object]:
    result = qwen35_text_config(config, model_type="qwen4_moe", family="Qwen4 MoE")
    if from_plain(result.get("indexer_kv_heads"), int, default=1) != 1:
        raise ValueError("The block indexer reads one key head.")
    if from_plain(
        result.get("output_router_logits"),
        bool,
        default=False,  # pragma: no mutate[truthiness] -- Only its truth is read.
    ):
        raise ValueError(
            "output_router_logits trains with a load-balancing loss, which the "
            "loader does not wire.",
        )
    # Hugging Face reads a checkpoint's "full_attention" as "indexed_attention".
    if result.get("layer_types") is not None:
        result["layer_types"] = [
            "full_attention" if layer == "indexed_attention" else layer
            for layer in from_plain(result["layer_types"], list[str])
        ]
    return result


def _ple_layers(config: Mapping[str, object], *, count: int) -> list[int]:
    """Return the layers with PLE, by index and in order, as Hugging Face sorts them."""
    ids = from_plain(config.get("ple_layer_ids"), list[int], default=list[int]())
    outside = [layer for layer in ids if layer < 1 or layer > count]
    if outside:
        raise ValueError(f"ple_layer_ids must lie in [1, {count}]; got {outside}.")
    # Hugging Face numbers them from 1.
    return [layer - 1 for layer in sorted(set(ids))]


def _init(config: Mapping[str, object]) -> InitFn:
    """Return the draw of every weight that has no other."""
    std = positive_float_field(config, name="initializer_range", default=0.02)
    return partial(nn.init.normal_, std=std)


def _eps(config: Mapping[str, object]) -> float:
    return positive_float_field(config, name="rms_norm_eps", default=1e-6)


def _linear(config: Mapping[str, object]) -> Linear.Config:
    projection = Linear.Config()
    projection.init_weight = _init(config)
    return projection


def _stream_norm(config: Mapping[str, object]) -> GroupedCenteredRMSNorm.Config:
    norm = GroupedCenteredRMSNorm.Config()
    norm.eps = _eps(config)
    return norm


def _blocks(config: Mapping[str, object]) -> list[ChannelsInOutConfig]:
    """Return the layers a Qwen4 text config describes."""
    count = positive_field(config, name="num_hidden_layers")
    ple_layers = _ple_layers(config, count=count)
    blocks: list[ChannelsInOutConfig] = []
    for index, layer_type in enumerate(qwen35_layer_types(config, count=count)):
        block = HyperConnectionBlock.Config()
        block.mix_attn = _injector(config)
        block.mix_ffn = _injector(config)
        block.attn = (
            _delta(config) if layer_type == "linear_attention" else _indexed(config)
        )
        block.ffn = _moe(config)
        if index in ple_layers:
            block.ple = _ple(config, layer=ple_layers.index(index))
        blocks.append(block)
    return blocks


def _mixer[MixerT: HyperConnectionMixer.Config](
    config: Mapping[str, object],
    mixer: MixerT,
) -> MixerT:
    """Fill ``mixer``'s rank, norm and mixing projections."""
    mixer.rank = positive_field(config, name="hc_lowrank")
    mixer.norm = _stream_norm(config)
    mixer.proj_down = _linear(config)
    mixer.proj_up = _linear(config)
    return mixer


def _injector(config: Mapping[str, object]) -> HyperConnectionInjector.Config:
    mixer = _mixer(config, HyperConnectionInjector.Config())
    mixer.proj_inject = _linear(config)
    return mixer


def _delta(config: Mapping[str, object]) -> GatedDeltaNet.Config:
    delta = gated_delta_config(config, eps=_eps(config), init=_init(config))
    norm = delta.norm
    assert isinstance(norm, RMSNormGated.Config)
    gate = config.get("output_gate_type") or "silu"
    if gate not in ("sigmoid", "silu"):
        raise ValueError(f"Unsupported output_gate_type {gate!r}.")
    if gate == "sigmoid":
        norm.activation = torch.sigmoid
    return delta


def _indexed(config: Mapping[str, object]) -> IndexedAttention.Config:
    indexed = IndexedAttention.Config()
    attention = indexed.attn = gated_attention_config(config)
    attention.init_weight = _init(config)
    norm = attention.norm_qk = CenteredRMSNorm.Config()
    norm.eps = _eps(config)
    indexer = indexed.indexer = BlockSelector.Config()
    indexer.num_heads = positive_field(config, name="indexer_n_heads")
    indexer.channels_head = positive_field(config, name="indexer_head_dim")
    indexer.budget = positive_field(config, name="indexer_budget")
    indexer.block_size = positive_field(config, name="indexer_compress_ratio")
    indexer.proj_qk = _linear(config)
    indexer.norm_q = norm.copy_tree()
    indexer.norm_k = norm.copy_tree()
    assert isinstance(attention.rope, RoPE.Config)
    indexer.rope = attention.rope.copy_tree()
    return indexed


def _moe(config: Mapping[str, object]) -> GatedSharedMoE.Config:
    moe = GatedSharedMoE.Config()
    router = moe.router = SoftmaxRouter.Config()
    router.num_experts = positive_field(config, name="num_experts")
    router.top_k = positive_field(config, name="num_experts_per_tok")
    router.norm_topk_prob = from_plain(config.get("norm_topk_prob"), bool, default=True)
    router.proj_gate = _linear(config)
    expert = moe.expert = SwiGLU.Config()
    expert.channels_hidden = positive_field(config, name="moe_intermediate_size")
    expert.init_weight = expert.init_weight_out = _init(config)
    shared = moe.shared_expert = expert.copy_tree()
    shared.channels_hidden = positive_field(
        config,
        name="shared_expert_intermediate_size",
    )
    # Hugging Face projects the shared expert's gate and up apart, its routed
    # experts fused; on CPU the fused matmul's columns differ in the last bit.
    shared.split_gate_projection = True
    moe.shared_gate = _linear(config)
    # Hugging Face adds no load-balancing loss unless ``output_router_logits``,
    # which ``_text_config`` refuses.
    moe.aux_loss_weight = 0.0
    return moe


def _ple(config: Mapping[str, object], *, layer: int) -> PerLayerEmbedding.Config:
    ple = PerLayerEmbedding.Config()
    ngram = ple.ngram = HashedNgramEmbedding.Config()
    ngram.channels_out = positive_field(config, name="ple_embed_dim")
    ngram.order = positive_field(config, name="ngram_size")
    ngram.heads_per_order = positive_field(config, name="heads_per_ngram")
    ngram.num_buckets = positive_field(config, name="ngram_vocab_size_base")
    ngram.round_rows_to = positive_field(
        config,
        name="make_ngram_vocab_size_divisible_by",
    )
    ngram.seed = from_plain(config.get("seed"), int, default=1234)
    ngram.layer = layer
    eos = config.get("eos_token_id")
    ngram.eos = eos if isinstance(eos, int) else from_plain(eos, list[int])[0]
    # 512 is Hugging Face's own default; Qwen4-35B-A3B states 128.
    ngram.table_shards = from_plain(config.get("split_ngram_parts"), int, default=512)
    table = ngram.table = Embedding.Config()
    table.init_weight = _init(config)
    ple.proj_key = _linear(config)
    ple.proj_value = _linear(config)
    ple.norm_key = _stream_norm(config)
    ple.norm_query = _stream_norm(config)
    ple.norm_conv = _stream_norm(config)
    conv = Conv1d.Config()
    conv.kernel_size = positive_field(config, name="ple_conv_kernel_size")
    conv.dilation = ngram.order
    # Causal: every tap but the last reads the padding before a row.
    conv.padding = (conv.kernel_size - 1) * conv.dilation
    conv.groups = -1
    conv.init_weight = nn.init.zeros_
    ple.conv = SequenceConv1d.Config(conv=conv)
    return ple


def _bound_ngrams(block: ChannelsInOutConfig, *, vocabulary: int) -> None:
    """Hand a layer's n-gram hash the vocabulary where it states none."""
    ple = block.ple if isinstance(block, HyperConnectionBlock.Config) else None
    ngram = ple.ngram if isinstance(ple, PerLayerEmbedding.Config) else None
    if isinstance(ngram, HashedNgramEmbedding.Config) and ngram.num_tokens == -1:
        ngram.num_tokens = vocabulary
