"""Qwen3 LM, dense or MoE: configgle-native Config + HF weight loader.

Subclasses :class:`Transformer` per the library idiom
(``Makes[X]`` re-parents ``.make()``). ``Qwen3.Config`` carries the
HF-shaped arch fields; ``finalize()`` wires them into the inherited
``block``/``channels_in``/``num_layers``/``proj_out`` slots. The head is
``[RMSNorm, Linear]`` -- HF's ``model.norm`` then ``lm_head`` -- or
``[RMSNorm, TiedLinear]`` when the checkpoint ties word embeddings.

Qwen3 vs. LLaMA:
  - Explicit ``head_dim`` (not ``hidden_size / num_heads``).
  - Per-head QK-norm -- independent ``q_norm`` and ``k_norm`` RMSNorms
    (via ``Attention.Config.share_qk_norm=False``).
  - GQA via ``num_key_value_heads``.
  - No bias on attention or MLP projections.
  - RoPE base ``rope_theta=1_000_000``, HF half-split pairing.

Usage::

    from priml.model.transformer.qwen3 import Qwen3

    model = Qwen3.Config.from_hf(hf_config).make()   # architecture only
    model = Qwen3.load("/path/to/Qwen3-0.6B")        # + weights from disk
    model = Qwen3.load("Qwen/Qwen3-0.6B")            # HF repo id (downloads)

Qwen3-MoE (``model_type: qwen3_moe``) swaps every layer's SwiGLU for a
:class:`MoE` of SwiGLU experts behind a softmax top-k router, with no shared
expert; its checkpoint stores each expert's ``gate_proj``/``up_proj``/
``down_proj`` and the router as ``mlp.gate``.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from typing import TYPE_CHECKING, Self, override

import math

from configgle import Makeable, Makes
from torch import Tensor, nn
from treekle import from_plain

import torch

from priml import hub
from priml.model.attention.attention import Attention
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE, YarnScaling
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsInOutConfig,
    RotaryFactors,
    TensorModule,
    propagate_attr,
)
from priml.model.embedding import Embedding
from priml.model.linear import Linear
from priml.model.moe import MoE, SoftmaxRouter
from priml.model.norm import RMSNorm
from priml.model.sequential import Sequential
from priml.model.special import TiedLinear
from priml.model.state_dict import checkpoint_model
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer, head_is_tied


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


# Read off the BLOCK rather than a parent mirror of it: the geometry lives where the
# layer is built, so a per-layer list and a broadcast template both answer here without
# this function knowing which it was given.
def _layer_block(config: Qwen3.Config, layer: int) -> TransformerBlock.Config:
    """Return one layer's block config."""
    blocks = config.block if isinstance(config.block, list) else [config.block]
    # ``len == 1`` is the pre-finalize broadcast template, which answers for
    # every layer. Any other short list is a genuine index error, and falling
    # back to layer 0 there remapped excess layers against the wrong geometry.
    block = blocks[0] if len(blocks) == 1 else blocks[layer]
    if not isinstance(block, TransformerBlock.Config):
        raise TypeError(f"layer {layer} is {type(block).__name__}, not a transformer.")
    return block


def _layer_attention(config: Qwen3.Config, layer: int) -> Attention.Config:
    """Return one layer's attention config."""
    attn = _layer_block(config, layer).attn
    if not isinstance(attn, Attention.Config):
        raise TypeError(
            f"layer {layer} attention is {type(attn).__name__}, not self-attention.",
        )
    return attn


class Qwen3(Transformer):
    """Qwen3 dense causal LM -- ``Transformer`` pre-wired for the Qwen3 arch."""

    class Config(Makes["Qwen3"], Transformer.Config, kw_only=False):
        """Widths come from ``from_hf``.

        ``channels_in`` is ``hidden_size`` and ``channels_out`` the vocabulary, which
        sizes the embedding's rows too. A stack read for its hidden states has no
        ``proj_out``; its embedding states the vocabulary, as ``channels_in``.
        """

        _: KW_ONLY

        num_layers: int = 28
        """Blocks in the stack. Qwen3-0.6B's."""

        proj_in: Makeable[TensorModule] | None = field(
            default_factory=lambda: Embedding.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
                shard="vocab",
            ),
        )
        """Reference token embedding initialization."""

        proj_out: Makeable[TensorModule] | None = field(
            default_factory=lambda: Sequential.Config(
                elements=[
                    RMSNorm.Config(elementwise_affine=True),
                    Linear.Config(
                        init_weight=partial(nn.init.normal_, std=0.02),
                        shard="vocab",
                    ),
                ],
            ),
        )
        """Learned final RMS scale, then the reference untied head.

        A tied checkpoint replaces the ``Linear`` with
        ``TiedLinear.Config(tied="proj_in")``."""

        block: ChannelsInOutConfig | list[ChannelsInOutConfig] = field(
            default_factory=lambda: TransformerBlock.Config(
                attn=Attention.Config(
                    init_weight=partial(nn.init.normal_, std=0.02),
                    num_heads=16,
                    num_heads_kv=8,
                    channels_head=128,
                    bias=False,
                    causal=True,
                    share_qk_norm=False,
                    rope=RoPE.Config(
                        frequencies=HuggingFaceFrequencies.Config(base=1e6),
                    ),
                    norm_qk=RMSNorm.Config(elementwise_affine=True),
                ),
                ffn=SwiGLU.Config(
                    init_weight=partial(nn.init.normal_, std=0.02),
                    init_weight_out=partial(nn.init.normal_, std=0.02),
                    gate=True,
                    bias=False,
                    channels_hidden=3_072,
                ),
                norm1=RMSNorm.Config(elementwise_affine=True),
                norm2=RMSNorm.Config(elementwise_affine=True),
                prenorm=True,
            ),
        )
        """Block template (broadcast ``num_layers`` times), or a list."""

        rope: Makeable[RotaryFactors] | None = field(
            default_factory=lambda: RoPE.Config(
                frequencies=HuggingFaceFrequencies.Config(base=1e6),
            ),
        )
        """Rotary every layer shares, computed once a forward as HF's
        ``rotary_emb`` is; each attention keeps its own for a call without
        ``positions``."""

        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self:
            """Parse an HF ``config.json`` dict. Validates model_type.

            Args:
              config: HF config.json dict (must have model_type='qwen3').

            Returns:
              result: Loop Qwen3.Config parsed from HF schema.

            Raises:
              ValueError: An architecture field is unsupported or invalid.
              ReadError: A configuration field has the wrong type.

            """
            model_type = config.get("model_type")
            if model_type not in ("qwen3", "qwen3_moe"):
                raise ValueError(
                    f"Expected model_type 'qwen3' or 'qwen3_moe', got {model_type!r}. "
                    "Earlier Qwen versions need their own loader.",
                )
            _reject_unsupported(config)
            # ``transformers`` 4.55+ nests rope params; earlier has rope_theta flat.
            rope_params = from_plain(
                config.get("rope_parameters"),
                dict[str, object],
                default=dict[str, object](),
            )
            rope_theta = config.get("rope_theta")
            if rope_theta is None:
                rope_theta = from_plain(
                    rope_params.get("rope_theta"),
                    float,
                    default=1e6,
                    strict=False,
                )
            channels_in = from_plain(config["hidden_size"], int)
            num_heads = from_plain(config["num_attention_heads"], int)
            # HF's schema is parsed into the CHILD configs; the parent does
            # not mirror foreign names onto itself. Everything below hangs off
            # the ONE block template, which is where each value lives.
            norm = RMSNorm.Config(elementwise_affine=True)
            # ``float`` on each float field: ``from_plain`` keeps a config.json's
            # ``1000000`` an int, which prints unlike the typed default ``1e6``
            # and fails a check comparing a declared config with a parsed one.
            norm.eps = float(
                from_plain(config.get("rms_norm_eps"), float, default=1e-6),
            )

            frequencies = HuggingFaceFrequencies.Config()
            frequencies.base = float(from_plain(rope_theta, float))
            rope = RoPE.Config()
            rope.frequencies = frequencies

            attn = Attention.Config(bias=False, causal=True, share_qk_norm=False)
            attn.dropout = float(
                from_plain(config.get("attention_dropout"), float, default=0.0),
            )
            if not math.isfinite(attn.dropout) or attn.dropout < 0 or attn.dropout >= 1:
                raise ValueError("attention_dropout must be finite and in [0, 1).")
            attn.num_heads = num_heads
            num_heads_kv = from_plain(
                config.get("num_key_value_heads"),
                int,
                default=num_heads,
            )
            if num_heads_kv < 1:
                raise ValueError(
                    f"num_key_value_heads must be > 0, got {num_heads_kv}.",
                )
            attn.num_heads_kv = num_heads_kv
            # Qwen3 states the head width, so it need not divide the model
            # width -- the attention's inner width is decoupled from the
            # residual. Falling back to the quotient matches HF's own default.
            if "head_dim" not in config and num_heads < 1:
                raise ValueError(f"num_attention_heads must be > 0, got {num_heads}.")
            channels_head = from_plain(
                config["head_dim"]
                if "head_dim" in config
                else channels_in // num_heads,
                int,
            )
            if channels_head < 1:
                raise ValueError(f"head_dim must be > 0, got {channels_head}.")
            attn.channels_head = channels_head
            attn.rope = rope
            attn.norm_qk = norm.copy_tree()

            init_weight = partial(
                nn.init.normal_,
                std=float(
                    from_plain(config.get("initializer_range"), float, default=0.02),
                ),
            )
            attn.init_weight = init_weight
            block = TransformerBlock.Config(prenorm=True)
            block.attn = attn
            block.ffn = SwiGLU.Config(
                init_weight=init_weight,
                init_weight_out=init_weight,
                gate=True,
                bias=False,
                channels_hidden=from_plain(
                    config[
                        "moe_intermediate_size"
                        if model_type == "qwen3_moe"
                        else "intermediate_size"
                    ],
                    int,
                ),
            )
            if model_type == "qwen3_moe":
                router = SoftmaxRouter.Config()
                # Published checkpoints say ``num_experts``; transformers 5 saves
                # the same count as ``num_local_experts``.
                router.num_experts = from_plain(
                    config["num_experts"]
                    if "num_experts" in config
                    else config["num_local_experts"],
                    int,
                )
                router.top_k = from_plain(config["num_experts_per_tok"], int)
                router.norm_topk_prob = from_plain(
                    config.get("norm_topk_prob"),
                    bool,
                    default=False,
                )
                router.proj_gate.init_weight = init_weight
                experts = MoE.Config(router=router, expert=block.ffn)
                # Hugging Face adds no load-balancing loss unless output_router_logits
                # is set, which ``_reject_unsupported`` refuses.
                experts.aux_loss_weight = 0.0
                block.ffn = experts
            block.norm1 = norm.copy_tree()
            block.norm2 = norm.copy_tree()

            head: Makeable[TensorModule] = (
                TiedLinear.Config(tied="proj_in")
                if from_plain(config.get("tie_word_embeddings"), bool, default=False)
                else Linear.Config(init_weight=init_weight, shard="vocab")
            )
            return cls(
                channels_in=channels_in,
                channels_out=from_plain(config["vocab_size"], int),
                num_layers=from_plain(config["num_hidden_layers"], int),
                proj_in=Embedding.Config(init_weight=init_weight, shard="vocab"),
                proj_out=Sequential.Config(elements=[norm.copy_tree(), head]),
                block=block,
                rope=rope.copy_tree(),
            )

        @override
        def finalize(self) -> Self:
            if not isinstance(self.block, list):
                # One template, copied per layer: a shared node would have each
                # block's own finalize push its widths into the others.
                self.block = [self.block.copy_tree() for _ in range(self.num_layers)]
            for block in self.block:
                self._size_block(block)
            attentions = [
                block.attn
                for block in self.block
                if isinstance(block, TransformerBlock.Config)
                and isinstance(block.attn, Attention.Config)
            ]
            if isinstance(self.rope, RoPE.Config) and attentions:
                self.rope.channels_head = attentions[0].channels_head
            # The vocabulary is stated once, as the output width; the table's
            # row count follows from it. Without a head the output width is the
            # hidden one, so the table states the vocabulary itself.
            if self.proj_out is not None:
                propagate_attr(
                    self.proj_in,
                    "channels_in",
                    self.channels_out,
                    protocol=ChannelsIn,
                )
            return super().finalize()

        # Only the widths: everything else on the block is the caller's, so an edit to
        # the template survives ``finalize`` rather than being rebuilt over.
        def _size_block(self, block: ChannelsInOutConfig) -> None:
            """Push the widths the PARENT owns into one already-shaped block."""
            propagate_attr(block, "channels_in", self.channels_in, protocol=ChannelsIn)
            if not isinstance(block, TransformerBlock.Config):
                return
            attn = block.attn
            if isinstance(attn, Attention.Config):
                attn.channels_in = self.channels_in
                if isinstance(attn.rope, RoPE.Config):
                    attn.rope.channels_head = attn.channels_head
            if isinstance(block.ffn, SwiGLU.Config | MoE.Config):
                block.ffn.channels_in = self.channels_in

    @classmethod
    def from_checkpoint(
        cls,
        config: Config,
        hf_state_dict: Mapping[str, Tensor],
    ) -> Qwen3:
        """Build ``config`` with an HF checkpoint's tensors as its weights.

        Args:
          config: The architecture, as ``Config.from_hf`` parses it and a caller
            edits it (a kernel, a compiler).
          hf_state_dict: The checkpoint's tensors, by HF name.

        Returns:
          model: The model, its weights the checkpoint's own, on their device.

        """
        config = config.copy_tree().finalize()
        # RoPE's dtype marker is not in the checkpoint.
        return checkpoint_model(
            config,
            remap_hf_state_dict(hf_state_dict, config),
            rebuilt=(RoPE,),
        )

    @classmethod
    def load(
        cls,
        path_or_repo: Path | str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Qwen3:
        """Build a Qwen3 with HF weights loaded.

        Args:
          path_or_repo: Local directory with ``config.json`` + weight
              shards, OR a HuggingFace repo id (downloaded via
              ``priml.hub``).
          device: Target device (default: CPU).
          dtype: Override the dtype recorded in ``config.json``; bfloat16 when
              it records none.

        Returns:
          model: Qwen3 instance with loaded weights on target device.

        """
        hf_config, hf_sd = hub.load_hf_checkpoint(path_or_repo)
        config = cls.Config.from_hf(hf_config)
        # A bare ``Qwen3Model`` (Qwen3-Embedding) has no head, even when
        # ``config.json`` says its embeddings are tied.
        if "embed_tokens.weight" in hf_sd:
            head = config.proj_out
            assert isinstance(head, Sequential.Config)
            assert isinstance(head.elements, list)
            head.elements = head.elements[:1]
            head.channels_out = config.channels_in
        model = cls.from_checkpoint(config, hf_sd)
        model = model.to(dtype=dtype or hub.hf_config_dtype(hf_config))
        if device is not None:
            model = model.to(device=device)
        return model


def _reject_unsupported(config: Mapping[str, object]) -> None:
    """Raise on an HF field this loader would otherwise silently drop."""
    if config.get("quantization_config") is not None:
        raise ValueError("Quantized checkpoint configurations are unsupported.")
    if from_plain(config.get("hidden_act"), str, default="silu") != "silu":
        raise ValueError("Only the SwiGLU/silu Qwen3 architecture is supported.")
    if from_plain(config.get("attention_bias"), bool, default=False):
        raise ValueError("Attention projection biases are unsupported.")
    # HF ignores ``sliding_window`` unless ``use_sliding_window`` is set, and
    # Qwen3 checkpoints ship ``sliding_window: 4096`` with it off.
    layer_types = from_plain(config.get("layer_types"), list[str], default=list[str]())
    if from_plain(config.get("use_sliding_window"), bool, default=False) or any(
        layer != "full_attention" for layer in layer_types
    ):
        raise ValueError("Sliding-window attention is unsupported.")
    if YarnScaling.Config.from_hf(config) is not None:
        raise ValueError("Only default rotary frequencies are supported.")
    if config.get("model_type") != "qwen3_moe":
        return
    # A dense layer among the sparse ones would need a per-layer block list.
    if from_plain(config.get("decoder_sparse_step"), int, default=1) != 1 or from_plain(
        config.get("mlp_only_layers"),
        list[int],
        default=list[int](),
    ):
        raise ValueError(
            "Only Qwen3-MoE with every layer sparse is supported: decoder_sparse_step "
            "must be 1 and mlp_only_layers empty.",
        )
    if from_plain(config.get("output_router_logits"), bool, default=False):
        raise ValueError(
            "output_router_logits trains with a load-balancing loss, which the "
            "loader does not wire.",
        )


def remap_hf_state_dict(
    hf_sd: Mapping[str, Tensor],
    config: Qwen3.Config,
) -> dict[str, Tensor]:
    """Convert an HF Qwen3 ``state_dict`` to loop-native parameter names.

    Pure transform -- no device moves, no dtype changes.

    Args:
      hf_sd: HuggingFace state_dict from HF Qwen3 checkpoint.
      config: Loop Qwen3 config with channel/layer dimensions.

    Returns:
      out: State dict with loop parameter names.

    """
    pieces = dict[str, list[Tensor]]()
    for name, piece in native_hf_pieces(hf_sd, config):
        pieces.setdefault(name, []).append(piece)
    return {
        name: parts[0] if len(parts) == 1 else torch.cat(parts)
        for name, parts in pieces.items()
    }


def native_hf_pieces(
    hf_sd: Mapping[str, Tensor],
    config: Qwen3.Config,
) -> list[tuple[str, Tensor]]:
    """Name an HF Qwen3 ``state_dict``'s tensors as the loop-native model does.

    The checkpoint stores queries, keys and values apart, and the feed-forward's gate
    and up projections, where the model stacks each along its first axis: such a
    parameter comes as its pieces, in order, each a view of the checkpoint's tensor.

    Args:
      hf_sd: HuggingFace state_dict from HF Qwen3 checkpoint.
      config: Loop Qwen3 config with channel/layer dimensions.

    Returns:
      pieces: ``(native_name, tensor)`` pairs, one per checkpoint tensor.

    """
    h = config.channels_in
    # Every layer's geometry is resolved before any weight is read, so a config
    # the remap cannot serve fails as a config error, not as a missing key.
    attns = [_layer_attention(config, i) for i in range(config.num_layers)]
    # A causal LM nests its body under ``model.``; a bare ``Qwen3Model`` does not.
    body = "model." if "model.embed_tokens.weight" in hf_sd else ""
    out: list[tuple[str, Tensor]] = [
        ("proj_in.weight", hf_sd[f"{body}embed_tokens.weight"]),
    ]
    if config.proj_out is not None:
        out.append(("proj_out.0.weight", hf_sd[f"{body}norm.weight"]))
        if body and not head_is_tied(config):
            out.append(("proj_out.1.weight", hf_sd["lm_head.weight"]))
    for i, attn in enumerate(attns):
        n_q = attn.num_heads
        n_kv = attn.num_heads_kv
        d = attn.channels_head
        p, b = f"{body}layers.{i}", f"blocks.{i}"
        out.append((f"{b}.norm1.weight", hf_sd[f"{p}.input_layernorm.weight"]))
        out.append((f"{b}.norm2.weight", hf_sd[f"{p}.post_attention_layernorm.weight"]))
        # QKV: HF [q_heads*d, h], [kv*d, h], [kv*d, h] → loop
        # EnsembleLinear [q+2kv, d, h], its pieces in row order.
        q = hf_sd[f"{p}.self_attn.q_proj.weight"].view(n_q, d, h)
        k = hf_sd[f"{p}.self_attn.k_proj.weight"].view(n_kv, d, h)
        v = hf_sd[f"{p}.self_attn.v_proj.weight"].view(n_kv, d, h)
        out += [(f"{b}.attn.proj_qkv.weight", piece) for piece in (q, k, v)]
        out.append((f"{b}.attn.proj_out.weight", hf_sd[f"{p}.self_attn.o_proj.weight"]))
        out.append((f"{b}.attn.norm_q.weight", hf_sd[f"{p}.self_attn.q_norm.weight"]))
        out.append((f"{b}.attn.norm_k.weight", hf_sd[f"{p}.self_attn.k_norm.weight"]))
        ffn = _layer_block(config, i).ffn
        experts = (
            {
                f"{p}.mlp.experts.{e}": f"{b}.ffn.experts.{e}"
                for e in range(ffn.router.num_experts)
            }
            if isinstance(ffn, MoE.Config)
            else {f"{p}.mlp": f"{b}.ffn"}
        )
        if isinstance(ffn, MoE.Config):
            out.append((f"{b}.ffn.router.gate.weight", hf_sd[f"{p}.mlp.gate.weight"]))
        for theirs, ours in experts.items():
            # SwiGLU: HF split (gate, up) → loop fused up_proj [2*inter, h].
            # ``x.chunk(2, dim=-1)`` inside loop.SwiGLU yields (gate, x).
            gate = hf_sd[f"{theirs}.gate_proj.weight"]
            up = hf_sd[f"{theirs}.up_proj.weight"]
            out += [(f"{ours}.up_proj.weight", piece) for piece in (gate, up)]
            out.append(
                (f"{ours}.down_proj.weight", hf_sd[f"{theirs}.down_proj.weight"]),
            )
    return out
