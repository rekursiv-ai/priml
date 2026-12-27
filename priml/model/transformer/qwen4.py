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
from typing import TYPE_CHECKING, Self, cast, override

import math

from configgle import Makeable, Makes
from torch import Tensor, nn
from treekle import from_plain, json_loads

import torch

from priml import hub
from priml.model.attention.indexed_attention import BlockSelector, IndexedAttention
from priml.model.attention.rope import RoPE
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
    HyperConnectionMixer,
    NumStreams,
)
from priml.model.linear import Linear
from priml.model.moe import MoE, SoftmaxRouter, TokenRouterConfig
from priml.model.norm import CenteredRMSNorm, GroupedCenteredRMSNorm, RMSNormGated
from priml.model.ple import HashedNgramEmbedding, PerLayerEmbedding
from priml.model.special import TiedLinear
from priml.model.swiglu import SwiGLU
from priml.model.transformer.qwen3_5 import (
    gated_attention_config,
    positive_field,
    qwen35_delta_net,
)
from priml.model.transformer.qwen4_weights import remap_hf_state_dict
from priml.model.transformer.transformer import Transformer


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.attention.gated_delta_net import GatedDeltaNet
    from priml.model.init import InitFn


def _blocks() -> list[ChannelsInOutConfig]:
    """Return Qwen4-35B-A3B's layers."""
    blocks: list[ChannelsInOutConfig] = []
    for index in range(40):
        block = HyperConnectionBlock.Config()
        block.attn = IndexedAttention.Config() if index % 4 == 3 else _delta_net()
        block.ffn = GatedSharedMoE.Config()
        if index == 1:
            block.ple = PerLayerEmbedding.Config()
        blocks.append(block)
    return blocks


def _delta_net() -> GatedDeltaNet.Config:
    """Return Qwen4-35B-A3B's Gated DeltaNet: Qwen3.5's, its output gated by sigmoid."""
    delta = qwen35_delta_net(eps=1e-6)
    delta.init_weight = partial(nn.init.normal_, std=0.02)
    norm = delta.norm
    assert isinstance(norm, RMSNormGated.Config)
    norm.activation = torch.sigmoid
    return delta


def _router() -> SoftmaxRouter.Config:
    """Return Qwen4-35B-A3B's router."""
    router = SoftmaxRouter.Config()
    router.num_experts = 256
    router.top_k = 8
    router.norm_topk_prob = True
    router.proj_gate.init_weight = partial(nn.init.normal_, std=0.02)
    return router


def _expert() -> SwiGLU.Config:
    """Return Qwen4-35B-A3B's routed expert."""
    expert = SwiGLU.Config()
    expert.channels_hidden = 512
    expert.init_weight = expert.init_weight_out = partial(nn.init.normal_, std=0.02)
    return expert


def _shared_expert() -> SwiGLU.Config:
    """Return Qwen4-35B-A3B's shared expert."""
    shared = _expert()
    # Hugging Face projects the shared expert's gate and up apart, its routed
    # experts fused; on CPU the fused matmul's columns differ in the last bit.
    shared.split_gate_projection = True
    return shared


class Qwen4(Transformer):
    """A stack of hyper-connection blocks, an embedding, and a mixer before the head."""

    class Config(Makes["Qwen4"], Transformer.Config):
        """Qwen4-35B-A3B's text model; ``from_hf`` reads another's."""

        channels_in: int = 2048
        """Model width."""

        channels_out: int = 248_320
        """Vocabulary size."""

        proj_in: Makeable[TensorModule] | None = field(
            default_factory=lambda: Embedding.Config(
                channels_in=248_320,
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
            default_factory=_blocks,
        )
        """Forty layers: three Gated DeltaNet, then indexed attention, four times
        ten; each a gated shared MoE, the second with PLE."""

        num_streams: int = 4
        """Residual streams; pushed into every block and the final mixer."""

        norm: HyperConnectionMixer.Config = field(
            default_factory=lambda: HyperConnectionMixer.Config(proj_inject=None),
        )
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
            eps = float(from_plain(config.get("rms_norm_eps"), float, default=1e-6))
            if not math.isfinite(eps) or eps <= 0:
                raise ValueError("rms_norm_eps must be finite and positive.")
            std = float(
                from_plain(config.get("initializer_range"), float, default=0.02),
            )
            if not math.isfinite(std) or std <= 0:
                raise ValueError("initializer_range must be finite and positive.")
            init = partial(nn.init.normal_, std=std)
            embedding = result.proj_in = Embedding.Config()
            embedding.channels_in = result.channels_out
            embedding.init_weight = init
            if from_plain(config.get("tie_word_embeddings"), bool, default=False):
                head = result.proj_out = TiedLinear.Config()
                head.tied = "proj_in"
            else:
                projection = result.proj_out = Linear.Config()
                projection.init_weight = init
            result.norm = _mixer(config, eps=eps, init=init, inject=False)
            ple_layers = from_plain(config.get("ple_layer_ids"), list[int], default=[])
            result.block = []
            for index, layer_type in enumerate(_layer_types(config)):
                block = HyperConnectionBlock.Config()
                block.mix_attn = _mixer(config, eps=eps, init=init, inject=True)
                block.mix_ffn = _mixer(config, eps=eps, init=init, inject=True)
                block.attn = (
                    _delta(config, eps=eps, init=init)
                    if layer_type == "linear_attention"
                    else _indexed(config, eps=eps, init=init)
                )
                block.ffn = _moe(config, init=init)
                # Hugging Face numbers PLE layers from 1.
                if index + 1 in ple_layers:
                    block.ple = _ple(
                        config,
                        layer=ple_layers.index(index + 1),
                        eps=eps,
                        init=init,
                    )
                result.block.append(block)
            return result

        @override
        def finalize(self) -> Self:
            blocks = self.block if isinstance(self.block, list) else [self.block]
            for block in (*blocks, self.norm):
                propagate_attr(
                    block,
                    "num_streams",
                    self.num_streams,
                    protocol=NumStreams,
                )
            propagate_attr(
                self.norm,
                "channels_in",
                self.channels_in,
                protocol=ChannelsIn,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if config.norm.proj_inject is not None:
            raise ValueError("The final mixer writes nothing back: proj_inject=None.")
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
        weights = remap_hf_state_dict(
            state=hub.load_local_state_dict(directory),
            config=config,
            non_text="discard",
        )
        target_dtype = weights["proj_in.weight"].dtype if dtype is None else dtype
        model = config.make().to(device=device, dtype=target_dtype)
        model.load_state_dict(weights)
        return model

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
        """Qwen4-35B-A3B's: 8 of 256 experts per token, and one shared."""

        _: KW_ONLY

        router: TokenRouterConfig = field(default_factory=_router)
        """Softmax over 256 experts, the top 8 renormalized."""

        expert: Makeable[TensorModule] = field(default_factory=_expert)
        """A routed expert: SwiGLU of width 512."""

        num_shared_experts: int = 1
        """Experts every token passes through, under the gate."""

        shared_expert: Makeable[TensorModule] = field(default_factory=_shared_expert)
        """The shared expert: SwiGLU of width 512, gate and up projected apart."""

        aux_loss_weight: float = 0.0
        """Hugging Face adds no load-balancing loss unless ``output_router_logits``."""

        shared_gate: Makeable[DenseLinearProjection] = field(
            default_factory=lambda: Linear.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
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
        weights, indices, logits = self.router(x_flat, **kwargs)
        self._aux_loss = (
            self._load_balance_loss(logits, indices)
            if self.training
            and self.aux_loss_weight > 0
            and self.router.scoring_func == "softmax"
            else logits.new_zeros(())
        )
        y = self._dispatch_routed(x_flat, weights, indices, x_flat.shape[0], **kwargs)
        if shared:
            total = shared[0]
            for output in shared[1:]:
                total = total + output
            y = y + torch.sigmoid(self.shared_gate(x_flat)) * total
        return y.reshape(*shape[:-1], self.channels_out)


def _text_config(config: Mapping[str, object]) -> dict[str, object]:
    model_type = config.get("model_type")
    if model_type == "qwen4_moe":
        result = from_plain(config.get("text_config"), dict[str, object])
        if "tie_word_embeddings" in config:
            result["tie_word_embeddings"] = config["tie_word_embeddings"]
    elif model_type == "qwen4_moe_text":
        result = dict(config)
    else:
        raise ValueError(f"Expected a Qwen4 MoE text config, got {model_type!r}.")
    if result.get("model_type", "qwen4_moe_text") != "qwen4_moe_text":
        raise ValueError(
            "The nested text config must have model_type='qwen4_moe_text'.",
        )
    if result.get("hidden_act", "silu") != "silu":
        raise ValueError("Only the SwiGLU/silu Qwen4 architecture is supported.")
    if from_plain(result.get("indexer_kv_heads"), int, default=1) != 1:
        raise ValueError("The block indexer reads one key head.")
    return result


def _layer_types(config: Mapping[str, object]) -> list[str]:
    """Return each layer's type; the checkpoint calls an indexed layer full attention."""
    count = positive_field(config, name="num_hidden_layers")
    raw = config.get("layer_types")
    if raw is None:
        interval = from_plain(config.get("full_attention_interval"), int, default=4)
        return [
            "linear_attention" if (index + 1) % interval else "indexed_attention"
            for index in range(count)
        ]
    layers = [
        "indexed_attention" if layer == "full_attention" else layer
        for layer in from_plain(raw, list[str])
    ]
    if len(layers) != count or set(layers) - {"linear_attention", "indexed_attention"}:
        raise ValueError(
            "layer_types must name one supported attention type per layer.",
        )
    return layers


def _mixer(
    config: Mapping[str, object],
    *,
    eps: float,
    init: InitFn,
    inject: bool,
) -> HyperConnectionMixer.Config:
    mixer = HyperConnectionMixer.Config()
    mixer.rank = positive_field(config, name="hc_lowrank")
    norm = mixer.norm = GroupedCenteredRMSNorm.Config()
    norm.eps = eps
    if not inject:
        mixer.proj_inject = None
    for projection in (mixer.proj_down, mixer.proj_up, mixer.proj_inject):
        if projection is not None:
            assert isinstance(projection, Linear.Config)
            projection.init_weight = init
    return mixer


def _delta(
    config: Mapping[str, object],
    *,
    eps: float,
    init: InitFn,
) -> GatedDeltaNet.Config:
    delta = qwen35_delta_net(eps=eps)
    delta.num_heads_k = positive_field(config, name="linear_num_key_heads")
    delta.num_heads_v = positive_field(config, name="linear_num_value_heads")
    delta.channels_k_head = positive_field(config, name="linear_key_head_dim")
    delta.channels_v_head = positive_field(config, name="linear_value_head_dim")
    delta.conv_kernel_size = positive_field(config, name="linear_conv_kernel_dim")
    delta.init_weight = init
    norm = delta.norm
    assert isinstance(norm, RMSNormGated.Config)
    gate = config.get("output_gate_type") or "silu"
    if gate not in ("sigmoid", "silu"):
        raise ValueError(f"Unsupported output_gate_type {gate!r}.")
    if gate == "sigmoid":
        norm.activation = torch.sigmoid
    return delta


def _indexed(
    config: Mapping[str, object],
    *,
    eps: float,
    init: InitFn,
) -> IndexedAttention.Config:
    indexed = IndexedAttention.Config()
    attention = indexed.attn = gated_attention_config(config)
    attention.init_weight = init
    norm = attention.norm_qk = CenteredRMSNorm.Config()
    norm.eps = eps
    indexer = indexed.indexer = BlockSelector.Config()
    indexer.num_heads = positive_field(config, name="indexer_n_heads")
    indexer.channels_head = positive_field(config, name="indexer_head_dim")
    indexer.budget = positive_field(config, name="indexer_budget")
    indexer.block_size = positive_field(config, name="indexer_compress_ratio")
    projection = indexer.proj_qk
    assert isinstance(projection, Linear.Config)
    projection.init_weight = init
    indexer.norm_q = norm.copy_tree()
    indexer.norm_k = norm.copy_tree()
    assert isinstance(attention.rope, RoPE.Config)
    indexer.rope = attention.rope.copy_tree()
    return indexed


def _moe(config: Mapping[str, object], *, init: InitFn) -> GatedSharedMoE.Config:
    moe = GatedSharedMoE.Config()
    router = moe.router = SoftmaxRouter.Config()
    router.num_experts = positive_field(config, name="num_experts")
    router.top_k = positive_field(config, name="num_experts_per_tok")
    router.norm_topk_prob = from_plain(config.get("norm_topk_prob"), bool, default=True)
    router.proj_gate.init_weight = init
    expert = moe.expert = SwiGLU.Config()
    expert.channels_hidden = positive_field(config, name="moe_intermediate_size")
    expert.init_weight = expert.init_weight_out = init
    shared = moe.shared_expert = expert.copy_tree()
    shared.channels_hidden = positive_field(
        config,
        name="shared_expert_intermediate_size",
    )
    shared.split_gate_projection = True
    gate = moe.shared_gate = Linear.Config()
    gate.init_weight = init
    moe.num_shared_experts = 1
    # Hugging Face adds no load-balancing loss unless ``output_router_logits``.
    moe.aux_loss_weight = 0.0
    return moe


def _ple(
    config: Mapping[str, object],
    *,
    layer: int,
    eps: float,
    init: InitFn,
) -> PerLayerEmbedding.Config:
    ple = PerLayerEmbedding.Config()
    ngram = ple.ngram = HashedNgramEmbedding.Config()
    ngram.channels_out = positive_field(config, name="ple_embed_dim")
    ngram.num_tokens = positive_field(config, name="vocab_size")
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
    ngram.table_shards = from_plain(config.get("split_ngram_parts"), int, default=512)
    ngram.table.init_weight = init
    for projection in (ple.proj_key, ple.proj_value):
        assert isinstance(projection, Linear.Config)
        projection.init_weight = init
    for norm in (ple.norm_key, ple.norm_query, ple.norm_conv):
        assert isinstance(norm, GroupedCenteredRMSNorm.Config)
        norm.eps = eps
    ple.conv_kernel_size = positive_field(config, name="ple_conv_kernel_size")
    ple.conv_dilation = ngram.order
    return ple
