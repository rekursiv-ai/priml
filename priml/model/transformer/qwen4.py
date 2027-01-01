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
from typing import TYPE_CHECKING, ClassVar, Final, Self, cast, override

import math

from configgle import Makeable, Makes, Makes2, traverse
from torch import Tensor, nn
from treekle import from_plain

import torch

from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet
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
    StreamMixer,
    inherit_num_streams,
)
from priml.model.linear import Linear
from priml.model.moe import MoE, SoftmaxRouter
from priml.model.norm import CenteredRMSNorm, GroupedCenteredRMSNorm, RMSNormGated
from priml.model.ple import HashedNgramEmbedding, PerLayerEmbedding
from priml.model.special import TiedLinear
from priml.model.state_dict import HfName, HfTensor
from priml.model.swiglu import SwiGLU
from priml.model.transformer.hf_transformer import HfTransformer
from priml.model.transformer.qwen3_5 import (
    gated_attention_config,
    gated_delta_config,
    positive_field,
    positive_float_field,
    qwen35_delta_net,
    qwen35_layer_types,
    qwen35_text_config,
)


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.init import InitFn


_LAYER: Final = (
    *(
        (rf"{mixer}\.{native}", f"{hf}.{name}")
        for mixer, hf in (
            ("mix_attn", "attn_hyper_connection"),
            ("mix_ffn", "mlp_hyper_connection"),
        )
        for native, name in (
            ("norm", "hc_norm"),
            ("proj_down", "input_mix_weight_down"),
            ("proj_up", "input_mix_weight_up"),
            ("proj_inject", "block_inject_weight"),
        )
    ),
    (r"attn\.attn\.proj_([qkv])", r"self_attn.\2_proj"),
    (r"attn\.attn\.proj_out", "self_attn.o_proj"),
    (r"attn\.attn\.norm_([qk])", r"self_attn.\2_norm"),
    (r"attn\.indexer\.proj_qk", "self_attn.indexer.index_qk_proj"),
    (r"attn\.indexer\.norm_([qk])", r"self_attn.indexer.\2_layernorm"),
    (r"attn\.proj_(qkv|z|b|a)", r"linear_attn.in_proj_\2"),
    (r"attn\.proj_out", "linear_attn.out_proj"),
    (r"attn\.(A_log|dt_bias|conv1d|norm)", r"linear_attn.\2"),
    (r"ffn\.router\.gate", "mlp.gate"),
    (r"ffn\.shared_gate", "mlp.shared_expert_gate"),
    (r"ffn\.shared_experts\.0\.down_proj", "mlp.shared_expert.down_proj"),
    (r"ffn\.experts\.\d+\.up_proj", "mlp.experts.gate_up_proj"),
    (r"ffn\.experts\.\d+\.down_proj", "mlp.experts.down_proj"),
    (r"ple\.ngram\.table", "ple.ple_embedding.ngram_embedding"),
    (r"ple\.ngram\.layer_multipliers", "ple.ple_embedding.layer_multipliers"),
    (r"ple\.ngram\.head_sizes", "ple.ple_embedding.ngram_heads_vocab_sizes"),
    (r"ple\.ngram\.head_offsets", "ple.ple_embedding.ngram_heads_offsets"),
    (r"ple\.conv\.conv", "ple.conv1d"),
    (r"ple\.proj_(key|value)", r"ple.\2_proj"),
    (r"ple\.norm_(key|query|conv)", r"ple.norm_\2"),
)
"""A layer's native names below ``blocks.N.`` and Hugging Face's below ``layers.N.``."""


class Qwen4Block(HyperConnectionBlock):
    """One Qwen4 layer: linear or indexed attention, then a gated shared MoE."""

    class Config(Makes["Qwen4Block"], HyperConnectionBlock.Config, kw_only=False):
        """Qwen4-35B-A3B's linear-attention layer, its weights' draw the caller's."""

        _: KW_ONLY

        attn: Makeable[TensorModule] = field(
            default_factory=lambda: qwen35_delta_net(eps=1e-6).update(
                norm=RMSNormGated.Config(activation=torch.sigmoid),
            ),
        )
        """Gated DeltaNet, or the indexed attention of every fourth layer."""

        ffn: Makeable[TensorModule] = field(
            default_factory=lambda: GatedSharedMoE.Config(
                router=SoftmaxRouter.Config(
                    num_experts=256,
                    top_k=8,
                    norm_topk_prob=True,
                ),
                expert=SwiGLU.Config(channels_hidden=512),
                # Hugging Face projects the shared expert's gate and up apart, its
                # routed experts fused; on CPU the fused matmul's columns differ in
                # the last bit.
                shared_expert=SwiGLU.Config(
                    channels_hidden=512,
                    split_gate_projection=True,
                ),
                # Hugging Face adds no load-balancing loss unless
                # ``output_router_logits``, which ``Qwen4.Config.from_hf`` refuses.
                aux_loss_weight=0.0,
            ),
        )
        """Routed experts, and a shared one under each token's gate."""

        mix_attn: Makeable[StreamMixer] = field(
            default_factory=lambda: HyperConnectionInjector.Config(rank=256),
        )
        """Mixes the streams for the attention, and weighs its output back."""

        mix_ffn: Makeable[StreamMixer] = field(
            default_factory=lambda: HyperConnectionInjector.Config(rank=256),
        )
        """Mixes the streams for the feed-forward, and weighs its output back."""

        @classmethod
        def from_hf(
            cls,
            config: Mapping[str, object],
            *,
            indexed: bool,
            ple: int | None,
        ) -> Self:
            """Parse a Hugging Face text configuration's layer.

            Args:
              config: A ``qwen4_moe_text`` config.
              indexed: Whether its attention is the indexed kind, not the linear.
              ple: Its place among the layers with a PLE; None adds none.

            Returns:
              result: The layer.

            Raises:
              ValueError: A field is unsupported or invalid.

            """
            init = partial(
                nn.init.normal_,
                std=positive_float_field(
                    config,
                    name="initializer_range",
                    default=0.02,
                ),
            )
            eps = positive_float_field(config, name="rms_norm_eps", default=1e-6)
            result = cls()
            rank = positive_field(config, name="hc_lowrank")
            result.mix_attn = HyperConnectionInjector.Config(rank=rank)
            result.mix_ffn = HyperConnectionInjector.Config(rank=rank)
            if indexed:
                attention = gated_attention_config(config)
                attention.norm_qk = CenteredRMSNorm.Config()
                assert isinstance(attention.rope, RoPE.Config)
                indexer = BlockSelector.Config(rope=attention.rope.copy_tree())
                indexer.num_heads = positive_field(config, name="indexer_n_heads")
                indexer.channels_head = positive_field(config, name="indexer_head_dim")
                indexer.budget = positive_field(config, name="indexer_budget")
                indexer.block_size = positive_field(
                    config,
                    name="indexer_compress_ratio",
                )
                result.attn = IndexedAttention.Config(attn=attention, indexer=indexer)
            else:
                gate = config.get("output_gate_type") or "silu"
                if gate not in ("sigmoid", "silu"):
                    raise ValueError(f"Unsupported output_gate_type {gate!r}.")
                delta = result.attn = gated_delta_config(config, eps=eps, init=init)
                delta.norm = RMSNormGated.Config(eps=eps)
                if gate == "sigmoid":
                    delta.norm.activation = torch.sigmoid
            moe = result.ffn
            assert isinstance(moe, GatedSharedMoE.Config)
            router = moe.router = SoftmaxRouter.Config()
            router.num_experts = positive_field(config, name="num_experts")
            router.top_k = positive_field(config, name="num_experts_per_tok")
            router.norm_topk_prob = from_plain(
                config.get("norm_topk_prob"),
                bool,
                default=True,
            )
            expert, shared = moe.expert, moe.shared_expert
            assert isinstance(expert, SwiGLU.Config)
            assert isinstance(shared, SwiGLU.Config)
            expert.channels_hidden = positive_field(
                config,
                name="moe_intermediate_size",
            )
            shared.channels_hidden = positive_field(
                config,
                name="shared_expert_intermediate_size",
            )
            if ple is not None:
                ngram = HashedNgramEmbedding.Config(layer=ple)
                ngram.channels_out = positive_field(config, name="ple_embed_dim")
                ngram.order = positive_field(config, name="ngram_size")
                ngram.heads_per_order = positive_field(config, name="heads_per_ngram")
                ngram.num_buckets = positive_field(config, name="ngram_vocab_size_base")
                ngram.round_rows_to = positive_field(
                    config,
                    name="make_ngram_vocab_size_divisible_by",
                )
                ngram.seed = from_plain(config.get("seed"), int, default=1234)
                eos = config.get("eos_token_id")
                ngram.eos = (
                    eos if isinstance(eos, int) else from_plain(eos, list[int])[0]
                )
                # 512 is Hugging Face's own default; Qwen4-35B-A3B states 128.
                ngram.table_shards = from_plain(
                    config.get("split_ngram_parts"),
                    int,
                    default=512,
                )
                result.add_ple(
                    ngram,
                    kernel_size=positive_field(config, name="ple_conv_kernel_size"),
                )
            for norm in traverse(
                result,
                (CenteredRMSNorm.Config, GroupedCenteredRMSNorm.Config),
            ):
                norm.config.eps = eps
            return result.drawn_from(init)

        def with_indexed_attention(self) -> Self:
            """Return this layer with Qwen4-35B-A3B's indexed attention.

            Returns:
              self: This layer.

            """
            rope = RoPE.Config(channels_head=64)
            rope.frequencies = HuggingFaceFrequencies.Config(base=1e7)
            attention = GatedAttention.Config(num_heads=16, num_heads_kv=2)
            attention.channels_head = 256
            attention.norm_qk = CenteredRMSNorm.Config()
            attention.rope = rope
            indexer = BlockSelector.Config(num_heads=4, channels_head=128, budget=2048)
            indexer.rope = rope.copy_tree()
            self.attn = IndexedAttention.Config(attn=attention, indexer=indexer)
            return self

        def add_ple(
            self,
            ngram: HashedNgramEmbedding.Config,
            *,
            kernel_size: int = 4,
        ) -> Self:
            """Return this layer with a PLE of ``ngram``.

            Args:
              ngram: The n-gram embeddings it reads.
              kernel_size: Taps of its convolution, each as far apart as the longest
                n-gram.

            Returns:
              self: This layer.

            """
            conv = Conv1d.Config(kernel_size=kernel_size, groups=-1)
            conv.dilation = ngram.order
            # Causal: every tap but the last reads the padding before a row.
            conv.padding = (kernel_size - 1) * ngram.order
            conv.init_weight = nn.init.zeros_
            self.ple = PerLayerEmbedding.Config(ngram=ngram)
            self.ple.conv = SequenceConv1d.Config(conv=conv)
            return self

        def drawn_from(self, init: InitFn) -> Self:
            """Return this layer, ``init`` drawing every weight but the convolutions'.

            Args:
              init: Fills a weight in place.

            Returns:
              self: This layer.

            """
            for part in traverse(
                self,
                (
                    Embedding.Config,
                    GatedAttention.Config,
                    GatedDeltaNet.Config,
                    Linear.Config,
                    SwiGLU.Config,
                ),
            ):
                part.config.init_weight = init
                if isinstance(part.config, SwiGLU.Config):
                    part.config.init_weight_out = init
            return self


class Qwen4(HfTransformer):
    """A stack of hyper-connection blocks, an embedding, and a mixer before the head."""

    class Config(Makes2["Qwen4"], HfTransformer.Config):
        """Qwen4-35B-A3B's text model; widths come from ``from_hf``.

        ``channels_in`` is ``hidden_size`` and ``channels_out`` the vocabulary, which
        sizes the embedding's rows and bounds the n-gram hashes too.
        """

        hf_types: ClassVar[tuple[str, ...]] = ("qwen4_moe", "qwen4_moe_text")
        hf_names: ClassVar[tuple[HfName, ...]] = (
            HfName(r"proj_in", "{}embed_tokens"),
            HfName(r"proj_out", "lm_head"),
            HfName(r"norm\.norm", "{}hyper_connection_mixer.hc_norm"),
            HfName(
                r"norm\.proj_(down|up)",
                r"{}hyper_connection_mixer.input_mix_weight_\1",
            ),
            *(
                HfName(
                    rf"blocks\.(\d+)\.{native}",
                    rf"{{}}layers.\1.{hf}",
                    stacked=".experts." in hf,
                )
                for native, hf in _LAYER
            ),
            HfName(
                r"blocks\.(\d+)\.ffn\.shared_experts\.0\.up_proj",
                (
                    r"{}layers.\1.mlp.shared_expert.gate_proj",
                    r"{}layers.\1.mlp.shared_expert.up_proj",
                ),
            ),
        )
        hf_prefix: ClassVar[str] = "model.language_model."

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
            default_factory=lambda: [
                (
                    Qwen4Block.Config().with_indexed_attention()
                    if index % 4 == 3
                    else Qwen4Block.Config().add_ple(
                        HashedNgramEmbedding.Config(
                            2048,
                            order=3,
                            heads_per_order=8,
                            num_buckets=10_000_000,
                            round_rows_to=512,
                            eos=248_044,
                            table_shards=128,
                        ),
                    )
                    if index == 1
                    else Qwen4Block.Config()
                ).drawn_from(partial(nn.init.normal_, std=0.02))
                for index in range(40)
            ],
        )
        """Forty layers: three Gated DeltaNet, then indexed attention, four times
        ten; each a gated shared MoE, the second with PLE."""

        num_streams: int = 4
        """Residual streams; every block and the final mixer inherit it."""

        norm: Makeable[TensorModule] = field(
            default_factory=lambda: HyperConnectionMixer.Config(
                rank=256,
                proj_down=Linear.Config(init_weight=partial(nn.init.normal_, std=0.02)),
                proj_up=Linear.Config(init_weight=partial(nn.init.normal_, std=0.02)),
            ),
        )
        """Mixes the streams into the head's input, in place of a final norm."""

        @override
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
            config = qwen35_text_config(
                config,
                model_type="qwen4_moe",
                family="Qwen4 MoE",
            )
            if from_plain(config.get("indexer_kv_heads"), int, default=1) != 1:
                raise ValueError("The block indexer reads one key head.")
            if from_plain(
                config.get("output_router_logits"),
                bool,
                default=False,  # pragma: no mutate[truthiness] -- Only its truth is read.
            ):
                raise ValueError(
                    "output_router_logits trains with a load-balancing loss, which the "
                    "loader does not wire.",
                )
            # Hugging Face reads a checkpoint's "full_attention" as "indexed_attention".
            if config.get("layer_types") is not None:
                config["layer_types"] = [
                    "full_attention" if layer == "indexed_attention" else layer
                    for layer in from_plain(config["layer_types"], list[str])
                ]
            count = positive_field(config, name="num_hidden_layers")
            # Hugging Face numbers these from 1, and sorts them.
            numbers = from_plain(
                config.get("ple_layer_ids"),
                list[int],
                default=list[int](),
            )
            outside = [number for number in numbers if number < 1 or number > count]
            if outside:
                raise ValueError(
                    f"ple_layer_ids must lie in [1, {count}]; got {outside}.",
                )
            ples = {number - 1: ple for ple, number in enumerate(sorted(set(numbers)))}
            init = partial(
                nn.init.normal_,
                std=positive_float_field(
                    config,
                    name="initializer_range",
                    default=0.02,
                ),
            )
            result = cls()
            result.channels_in = positive_field(config, name="hidden_size")
            result.channels_out = positive_field(config, name="vocab_size")
            result.num_streams = positive_field(config, name="hc_count")
            result.proj_in = Embedding.Config(init_weight=init)
            if from_plain(config.get("tie_word_embeddings"), bool, default=False):
                result.proj_out = TiedLinear.Config(tied="proj_in")
            else:
                result.proj_out = Linear.Config(init_weight=init)
            mixer = result.norm = HyperConnectionMixer.Config()
            mixer.rank = positive_field(config, name="hc_lowrank")
            mixer.norm = GroupedCenteredRMSNorm.Config(
                eps=positive_float_field(config, name="rms_norm_eps", default=1e-6),
            )
            mixer.proj_down = Linear.Config(init_weight=init)
            mixer.proj_up = Linear.Config(init_weight=init)
            result.block = [
                Qwen4Block.Config.from_hf(
                    config,
                    indexed=kind == "full_attention",
                    ple=ples.get(index),
                )
                for index, kind in enumerate(qwen35_layer_types(config, count=count))
            ]
            return result

        @override
        def joined_hf_state(self, state: Mapping[str, Tensor]) -> dict[str, Tensor]:
            """Return the tensors, each n-gram table joined from its files' chunks."""
            joined = dict[str, Tensor]()
            chunks = dict[str, dict[int, Tensor]]()
            for name, tensor in state.items():
                table, _, index = name.removesuffix(".weight").partition(".shard_")
                if index:
                    chunks.setdefault(f"{table}.weight", {})[int(index)] = tensor
                else:
                    joined[name] = tensor
            for name, parts in chunks.items():
                joined[name] = torch.cat([parts[index] for index in sorted(parts)])
            return joined

        @override
        def split_hf_tensors(self, tensors: list[HfTensor]) -> list[HfTensor]:
            """Return the tensors, each n-gram table in the chunks its files hold."""
            split: list[HfTensor] = []
            for tensor in tensors:
                if not tensor.name.endswith(".ngram_embedding.weight"):
                    split.append(tensor)
                    continue
                assert isinstance(self.block, list)
                block = self.block[int(tensor.natives[0].split(".")[1])]
                assert isinstance(block, HyperConnectionBlock.Config)
                assert isinstance(block.ple, PerLayerEmbedding.Config)
                assert isinstance(block.ple.ngram, HashedNgramEmbedding.Config)
                rows, width = tensor.shape
                size = math.ceil(rows / block.ple.ngram.table_shards)
                for index, start in enumerate(range(0, rows, size)):
                    shape = (min(size, rows - start), width)
                    split.append(
                        tensor._replace(
                            name=tensor.name.replace(
                                ".weight",
                                f".shard_{index}.weight",
                            ),
                            rows=slice(start, start + shape[0]),
                            shape=shape,
                            native_shape=shape,
                        ),
                    )
            return split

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
                for ngram in traverse(blocks, HashedNgramEmbedding.Config):
                    if ngram.config.num_tokens == -1:
                        ngram.config.num_tokens = self.channels_out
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
