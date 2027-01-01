"""Native Muse Glimmer text language model.

A dense stack normed on both sides of every sublayer. Three layers in four
attend a sliding window with rotary positions; every fourth attends all earlier
tokens with no positions at all. Queries and keys are normalized without learned
scales, the queries then scaled up, and a sigmoid gate read off the layer's input
scales each attention output. The embedding is normalized as it is read, and the
head's logits are scaled down and capped with a tanh.

References:
  https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B
    The checkpoint; 1.0's text model is the same architecture.
  https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
    ``MuseGlimmerTextModel``.

"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self, override

from configgle import Makeable, Makes, Makes2
from torch import Tensor, nn
from torch.nn import functional
from treekle import from_plain, json_loads

import torch

from priml import hub
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE, YarnScaling
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsInOutConfig,
    TensorModule,
    propagate_attr,
)
from priml.model.embedding import Embedding
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNorm, RMSNorm
from priml.model.sequential import Sequential
from priml.model.softcap import SoftCap
from priml.model.state_dict import (
    checkpoint_model,
    native_layout,
    refuse_unread,
    take_tensor,
    text_prefix,
)
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import DoubleNormBlock
from priml.model.transformer.qwen3_5 import (
    hf_text_config,
    positive_field,
    positive_float_field,
)
from priml.model.transformer.transformer import Transformer


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.custom_types import DeepModelConfig


class NormedEmbedding(Embedding):
    """An embedding whose rows are normalized as they are read; the table keeps its own."""

    class Config(Makes["NormedEmbedding"], Embedding.Config, kw_only=False):
        _: KW_ONLY

        norm: Makeable[TensorModule] = field(default_factory=RMSNorm.Config)
        """Normalizes each gathered row."""

        @override
        def finalize(self) -> Self:
            propagate_attr(
                self.norm,
                "channels_in",
                self.channels_out,
                protocol=ChannelsIn,
            )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.norm = config.norm.make()

    @override
    def forward(self, input: Tensor) -> Tensor:
        """Gather rows and normalize them."""
        return self.norm(super().forward(input))


class MuseGlimmerBlock(DoubleNormBlock):
    """One Muse Glimmer layer: gated attention and a SwiGLU, normed on both sides."""

    class Config(Makes2["MuseGlimmerBlock"], DoubleNormBlock.Config, kw_only=False):
        """Muse Glimmer 1.5 30B's windowed layer; widths come from the stack."""

        _: KW_ONLY

        attn: Makeable[TensorModule] = field(
            default_factory=lambda: GatedAttention.Config(
                num_heads=32,
                num_heads_kv=2,
                channels_head=128,
                norm_qk=RMSNorm.Config(eps=1e-5),
                scale_q=3.87,
                proj_gate=Linear.Config(init_weight=partial(nn.init.normal_, std=0.02)),
                # Hugging Face's window of 2048 counts the query's own token.
                window=2047,
                rope=RoPE.Config(
                    channels_head=128,
                    frequencies=HuggingFaceFrequencies.Config(base=5e5),
                ),
                init_weight=partial(nn.init.normal_, std=0.02),
            ),
        )
        """Attention, its queries scaled and its gate a projection of its own."""

        ffn: Makeable[TensorModule] = field(
            default_factory=lambda: SwiGLU.Config(
                channels_hidden=19_968,
                split_gate_projection=True,
                init_weight=partial(nn.init.normal_, std=0.02),
                init_weight_out=partial(nn.init.normal_, std=0.02),
            ),
        )
        """Feed-forward."""

        norm1: Makeable[TensorModule] = field(
            default_factory=lambda: CenteredRMSNorm.Config(eps=1e-5),
        )
        """Normalizes the attention's input."""

        norm2: Makeable[TensorModule] = field(
            default_factory=lambda: CenteredRMSNorm.Config(eps=1e-5),
        )
        """Normalizes the feed-forward's input."""

        norm_attn: Makeable[TensorModule] = field(
            default_factory=lambda: CenteredRMSNorm.Config(eps=1e-8),
        )
        """Normalizes the attention's output."""

        norm_ffn: Makeable[TensorModule] = field(
            default_factory=lambda: CenteredRMSNorm.Config(eps=1e-8),
        )
        """Normalizes the feed-forward's output."""

        @classmethod
        def from_hf(
            cls,
            config: Mapping[str, object],
            *,
            windowed: bool,
            theta: float,
        ) -> Self:
            """Parse a Hugging Face text configuration's layer.

            Args:
              config: A ``muse_glimmer_text`` config.
              windowed: Whether the layer attends its window alone.
              theta: The layer's rotary base; 0 for no positions.

            Returns:
              result: The layer.

            Raises:
              ValueError: A field is invalid.

            """
            init = partial(
                nn.init.normal_,
                std=positive_float_field(
                    config,
                    name="initializer_range",
                    default=0.02,
                ),
            )
            eps = positive_float_field(config, name="rms_norm_eps", default=1e-5)
            post = positive_float_field(config, name="post_norm_eps", default=1e-8)
            result = cls()
            result.norm1 = CenteredRMSNorm.Config(eps=eps)
            result.norm2 = CenteredRMSNorm.Config(eps=eps)
            result.norm_attn = CenteredRMSNorm.Config(eps=post)
            result.norm_ffn = CenteredRMSNorm.Config(eps=post)
            attn, ffn = result.attn, result.ffn
            assert isinstance(attn, GatedAttention.Config)
            assert isinstance(ffn, SwiGLU.Config)
            ffn.channels_hidden = positive_field(config, name="intermediate_size")
            ffn.init_weight = ffn.init_weight_out = init
            attn.num_heads = positive_field(config, name="num_attention_heads")
            attn.num_heads_kv = positive_field(config, name="num_key_value_heads")
            attn.channels_head = positive_field(config, name="head_dim")
            attn.dropout = float(
                from_plain(config.get("attention_dropout"), float, default=0.0),
            )
            attn.norm_qk = RMSNorm.Config(eps=eps)
            attn.scale_q = positive_float_field(
                config,
                name="qk_scale_factor",
                default=3.87,
            )
            attn.init_weight = init
            attn.proj_gate = Linear.Config(init_weight=init)
            # Hugging Face counts the query's own token in the window.
            window = positive_field(config, name="sliding_window") - 1
            attn.window = window if windowed else -1
            attn.rope = None
            if theta:
                rope = attn.rope = RoPE.Config(channels_head=attn.channels_head)
                rope.frequencies = HuggingFaceFrequencies.Config(base=theta)
            return result

        def without_positions(self) -> Self:
            """Return this layer attending every earlier token, with no positions."""
            assert isinstance(self.attn, GatedAttention.Config)
            self.attn.window = -1
            self.attn.rope = None
            return self


class MuseGlimmer(Transformer):
    """A stack of doubly normed blocks between a normed embedding and a capped head."""

    class Config(Makes["MuseGlimmer"], Transformer.Config):
        """Muse Glimmer 1.5 30B's text model; widths come from ``from_hf``.

        ``channels_in`` is ``hidden_size`` and ``channels_out`` the vocabulary, which
        sizes the embedding's rows too.
        """

        proj_in: Makeable[TensorModule] | None = field(
            default_factory=lambda: NormedEmbedding.Config(
                init_weight=partial(nn.init.normal_, std=0.02),
                norm=RMSNorm.Config(eps=1e-5),
            ),
        )
        """Token embedding over the vocabulary, each row normalized."""

        proj_out: Makeable[TensorModule] | None = field(
            default_factory=lambda: Sequential.Config(
                elements=[
                    RMSNorm.Config(eps=1e-5, elementwise_affine=True),
                    SoftCap.Config(
                        cap=20.0,
                        inner=Linear.Config(
                            init_weight=partial(nn.init.normal_, std=0.02),
                            linear_fn=partial(scaled_linear, scale=0.19611613513818404),
                        ),
                    ),
                ],
            ),
        )
        """The final norm, then the untied head, its logits scaled and capped."""

        block: ChannelsInOutConfig | list[ChannelsInOutConfig] = field(
            default_factory=lambda: [
                MuseGlimmerBlock.Config().without_positions()
                if index % 4 == 3
                else MuseGlimmerBlock.Config()
                for index in range(52)
            ],
        )
        """Fifty-two layers: three windowed and rotary, then a global one without
        positions, thirteen times."""

        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self:
            """Parse the text architecture from a Hugging Face configuration.

            Args:
              config: A ``muse_glimmer_text`` config, or a ``muse_glimmer`` one
                holding it.

            Returns:
              result: Native configuration, one block config per layer.

            Raises:
              ValueError: An architecture field is unsupported or invalid.

            """
            config = hf_text_config(
                config,
                model_type="muse_glimmer",
                family="Muse Glimmer",
            )
            if config.get("hidden_activation", "silu") != "silu":
                raise ValueError("Only the SwiGLU/silu architecture is supported.")
            if config.get("attention_bias"):
                raise ValueError("Attention projection biases are unsupported.")
            if config.get("tie_word_embeddings"):
                raise ValueError("Tied embeddings are unsupported.")
            if YarnScaling.Config.from_hf(config) is not None:
                raise ValueError("Only default rotary frequencies are supported.")
            result = cls()
            result.channels_in = positive_field(config, name="hidden_size")
            result.channels_out = positive_field(config, name="vocab_size")
            eps = positive_float_field(config, name="rms_norm_eps", default=1e-5)
            init = partial(
                nn.init.normal_,
                std=positive_float_field(
                    config,
                    name="initializer_range",
                    default=0.02,
                ),
            )
            embedding = result.proj_in = NormedEmbedding.Config(init_weight=init)
            embedding.norm = RMSNorm.Config(eps=eps)
            projection = Linear.Config(init_weight=init)
            projection.linear_fn = partial(
                scaled_linear,
                scale=positive_float_field(
                    config,
                    name="output_multiplier",
                    default=0.19611613513818404,
                ),
            )
            cap = positive_float_field(
                config,
                name="final_logit_softcapping",
                default=20.0,
            )
            result.proj_out = Sequential.Config(
                elements=[
                    RMSNorm.Config(eps=eps, elementwise_affine=True),
                    SoftCap.Config(cap=cap, inner=projection),
                ],
            )
            # Where the config states neither, every fourth layer back from the last is
            # global and without positions, as Hugging Face fills them.
            count = positive_field(config, name="num_hidden_layers")
            slides = [(count - 1 - index) % 4 != 0 for index in range(count)]
            types = from_plain(
                config.get("layer_types"),
                list[str],
                default=[
                    "sliding_attention" if slide else "full_attention"
                    for slide in slides
                ],
            )
            if len(types) != count or (
                set(types) - {"sliding_attention", "full_attention"}
            ):
                raise ValueError(
                    "layer_types must name one supported attention type per layer.",
                )
            rope = from_plain(
                config.get("rope_parameters"),
                dict[str, object],
                default=dict[str, object](),
            )
            base = positive_float_field(rope, name="rope_theta", default=10_000.0)
            thetas = from_plain(
                config.get("layer_rope_theta"),
                list[float],
                default=[base if slide else 0.0 for slide in slides],
            )
            # Hugging Face reads a layer's theta only as a switch, and rotates by the
            # model's.
            if len(thetas) != count or set(thetas) - {0.0, base}:
                raise ValueError(
                    "layer_rope_theta must be 0 or rope_theta for every layer.",
                )
            result.block = [
                MuseGlimmerBlock.Config.from_hf(
                    config,
                    windowed=kind == "sliding_attention",
                    theta=float(theta),
                )
                for kind, theta in zip(types, thetas, strict=True)
            ]
            return result

        @override
        def finalize(self) -> Self:
            # The vocabulary is stated once, as the output width.
            if self.channels_out != -1:
                propagate_attr(
                    self.proj_in,
                    "channels_in",
                    self.channels_out,
                    protocol=ChannelsIn,
                )
            return super().finalize()

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> MuseGlimmer:
        """Load a local Hugging Face checkpoint's text model; its vision is dropped.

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
    ) -> MuseGlimmer:
        """Build ``config`` with a Hugging Face checkpoint's tensors as its weights.

        Args:
          config: The architecture, as ``Config.from_hf`` parses it and a caller
            edits it.
          hf_state_dict: The checkpoint's tensors, by Hugging Face name.
          non_text: Refuse vision tensors, or leave them unread.

        Returns:
          model: The model, its weights the checkpoint's own, on their device.

        """
        weights = remap_hf_state_dict(dict(hf_state_dict), config, non_text=non_text)
        # RoPE's dtype marker is not in the checkpoint.
        return checkpoint_model(config, weights, rebuilt=(RoPE,))


def remap_hf_state_dict(
    state: dict[str, Tensor],
    config: DeepModelConfig,
    *,
    non_text: str = "reject",
) -> dict[str, Tensor]:
    """Map every text tensor, rejecting unexpected keys and malformed shapes.

    Args:
      state: A checkpoint's tensors, by Hugging Face name.
      config: Native configuration parsed from the checkpoint's metadata.
      non_text: ``reject`` refuses any extra tensor; ``discard`` leaves
        :data:`~priml.model.state_dict.NON_TEXT` subtrees unread.

    Returns:
      mapped: Native tensors, preserving source dtype and device.

    Raises:
      ValueError: Missing, unexpected, or incorrectly shaped tensors.

    """
    prefix = text_prefix(state, prefixes=("model.language_model.", "model."))
    remaining = set(state)
    expected, _ = native_layout(config)
    # The plan lists a native tensor's row ranges in order.
    parts: dict[str, list[Tensor]] = {name: [] for name in expected}
    for name, native, rows in _plan(expected, prefix=prefix):
        shape = expected[native].shape
        count = len(range(*rows.indices(shape[0])))
        parts[native].append(
            take_tensor(
                state,
                remaining=remaining,
                name=name,
                shape=(count, *shape[1:]),
            ),
        )
    refuse_unread(remaining, non_text=non_text)
    return {
        native: pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        for native, pieces in parts.items()
    }


def export_hf_plan(
    config: DeepModelConfig,
    *,
    prefix: str = "model.language_model.",
) -> list[tuple[str, str, slice]]:
    """Return where each checkpoint tensor comes from, in the backbone's order.

    A caller can read one native tensor at a time, as a weight sync building
    each on demand does, without holding the whole state.

    Args:
      config: The native configuration that built the module.
      prefix: Text-namespace prefix: the published checkpoint's by default.

    Returns:
      plan: ``(hf_name, native_name, rows)``: the Hugging Face tensor is
        ``state[native_name][rows]``.

    Raises:
      ValueError: The model holds a parameter Hugging Face has no name for.

    """
    expected, _ = native_layout(config)
    return _plan(expected, prefix=prefix)


def scaled_linear(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    scale: float,
) -> Tensor:
    """Return ``linear(input, weight, bias) * scale``, a ``Linear.linear_fn``."""
    return functional.linear(input, weight, bias) * scale


def _plan(expected: dict[str, Tensor], *, prefix: str) -> list[tuple[str, str, slice]]:
    plan: list[tuple[str, str, slice]] = []
    for target, template in expected.items():
        if target in _MODEL:
            plan.append((_MODEL[target].format(prefix), target, slice(None)))
            continue
        layer, _, tail = target.removeprefix("blocks.").partition(".")
        base = f"{prefix}layers.{layer}."
        if tail == "ffn.up_proj.weight":
            # The fused rows are gate, then up.
            half = template.shape[0] // 2
            plan += [
                (f"{base}mlp.gate_proj.weight", target, slice(half)),
                (f"{base}mlp.up_proj.weight", target, slice(half, None)),
            ]
        elif tail == "attn.proj_qkv.weight":
            # The fused rows are q, whose width the output projection reads, then k, v.
            q = expected[f"blocks.{layer}.attn.proj_out.weight"].shape[1]
            k = q + (template.shape[0] - q) // 2
            plan += [
                (f"{base}self_attn.q_proj.weight", target, slice(q)),
                (f"{base}self_attn.k_proj.weight", target, slice(q, k)),
                (f"{base}self_attn.v_proj.weight", target, slice(k, None)),
            ]
        elif tail in _LAYER:
            plan.append((base + _LAYER[tail], target, slice(None)))
        else:
            raise ValueError(f"Hugging Face's Muse Glimmer has no tensor for {target}.")
    return plan


_MODEL: Final = {
    "proj_in.weight": "{}embed_tokens.weight",
    "proj_out.0.weight": "{}norm.weight",
    "proj_out.1.inner.weight": "lm_head.weight",
}
"""Model-level native names and their checkpoint names, given the text prefix."""

_LAYER: Final = {
    "norm1.weight": "input_layernorm.weight",
    "attn.proj_q.weight": "self_attn.q_proj.weight",
    "attn.proj_k.weight": "self_attn.k_proj.weight",
    "attn.proj_v.weight": "self_attn.v_proj.weight",
    "attn.proj_gate.weight": "self_attn.gate_proj.weight",
    "attn.proj_out.weight": "self_attn.o_proj.weight",
    "norm_attn.weight": "post_attention_layernorm.weight",
    "norm2.weight": "pre_feedforward_layernorm.weight",
    "ffn.down_proj.weight": "mlp.down_proj.weight",
    "norm_ffn.weight": "post_feedforward_layernorm.weight",
}
"""A layer's native names and their checkpoint names below ``layers.N.``."""
