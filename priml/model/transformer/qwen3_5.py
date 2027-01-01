"""Native Qwen3.5 dense hybrid text language model."""

from __future__ import annotations

from dataclasses import field
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Self, override

import math

from configgle import Makeable, Makes2
from torch import Tensor, nn
from treekle import from_plain

import torch

from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.gated_delta_net import GatedDeltaNet, torch_delta_rule
from priml.model.attention.rope import HuggingFaceFrequencies, RoPE, YarnScaling
from priml.model.custom_types import (
    ChannelsIn,
    LayerCache,
    TensorModule,
    chain,
    propagate_attr,
    stream,
)
from priml.model.embedding import Embedding
from priml.model.init import log_uniform
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNorm, RMSNormGated
from priml.model.special import TiedLinear
from priml.model.state_dict import HfName
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.hf_transformer import HfTransformer


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.init import InitFn


class Qwen35(HfTransformer):
    """Compose a text backbone and language-model head from native blocks."""

    class Config(Makes2["Qwen35"], HfTransformer.Config):
        hf_types: ClassVar[tuple[str, ...]] = ("qwen3_5", "qwen3_5_text")
        hf_names: ClassVar[tuple[HfName, ...]] = (
            HfName(r"proj_in", "{}embed_tokens"),
            HfName(r"norm", "{}norm"),
            HfName(r"proj_out", "lm_head"),
            HfName(r"blocks\.(\d+)\.norm1", r"{}layers.\1.input_layernorm"),
            HfName(r"blocks\.(\d+)\.norm2", r"{}layers.\1.post_attention_layernorm"),
            HfName(
                r"blocks\.(\d+)\.ffn\.up_proj",
                (r"{}layers.\1.mlp.gate_proj", r"{}layers.\1.mlp.up_proj"),
            ),
            HfName(r"blocks\.(\d+)\.ffn\.down_proj", r"{}layers.\1.mlp.down_proj"),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_qkvz",
                (
                    r"{}layers.\1.linear_attn.in_proj_qkv",
                    r"{}layers.\1.linear_attn.in_proj_z",
                ),
                GatedDeltaNet,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_ba",
                (
                    r"{}layers.\1.linear_attn.in_proj_b",
                    r"{}layers.\1.linear_attn.in_proj_a",
                ),
                GatedDeltaNet,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_(qkv|z|b|a)",
                r"{}layers.\1.linear_attn.in_proj_\2",
                GatedDeltaNet,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_out",
                r"{}layers.\1.linear_attn.out_proj",
                GatedDeltaNet,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.(A_log|dt_bias|conv1d|norm)",
                r"{}layers.\1.linear_attn.\2",
                GatedDeltaNet,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_qkv",
                (
                    r"{}layers.\1.self_attn.q_proj",
                    r"{}layers.\1.self_attn.k_proj",
                    r"{}layers.\1.self_attn.v_proj",
                ),
                GatedAttention,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_([qkv])",
                r"{}layers.\1.self_attn.\2_proj",
                GatedAttention,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.proj_out",
                r"{}layers.\1.self_attn.o_proj",
                GatedAttention,
            ),
            HfName(
                r"blocks\.(\d+)\.attn\.norm_([qk])",
                r"{}layers.\1.self_attn.\2_norm",
                GatedAttention,
            ),
        )
        hf_prefix: ClassVar[str] = "model.language_model."

        norm: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Final hidden-state normalization, before the language-model head."""

        @override
        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self:
            """Parse the dense text architecture from a Hugging Face configuration.

            Args:
              config: Text config, or a Qwen3.5 config containing text_config.

            Returns:
              result: Native configuration with independently injectable blocks.

            Raises:
              ValueError: An architecture field is unsupported or invalid.
              TypeError: A configuration field has the wrong type.

            """
            config = qwen35_text_config(
                config,
                model_type="qwen3_5",
                family="dense Qwen3.5",
            )
            result = cls()
            result.channels_in = positive_field(config, name="hidden_size")
            result.channels_out = positive_field(config, name="vocab_size")
            count = positive_field(config, name="num_hidden_layers")
            norm = CenteredRMSNorm.Config()
            norm.eps = positive_float_field(config, name="rms_norm_eps", default=1e-6)
            result.norm = norm.copy_tree()
            init = partial(
                nn.init.normal_,
                std=positive_float_field(
                    config,
                    name="initializer_range",
                    default=0.02,
                ),
            )
            embedding = Embedding.Config()
            embedding.channels_in = result.channels_out
            embedding.init_weight = init
            result.proj_in = embedding
            if from_plain(config.get("tie_word_embeddings"), bool, default=False):
                head = TiedLinear.Config()
                head.tied = "proj_in"
                result.proj_out = head
            else:
                projection = Linear.Config()
                projection.init_weight = init
                result.proj_out = projection
            result.block = []
            for layer_type in qwen35_layer_types(config, count=count):
                block = TransformerBlock.Config()
                block.norm1 = norm.copy_tree()
                block.norm2 = norm.copy_tree()
                ffn = SwiGLU.Config()
                ffn.channels_hidden = positive_field(config, name="intermediate_size")
                ffn.init_weight = init
                ffn.init_weight_out = init
                block.ffn = ffn
                if layer_type == "full_attention":
                    attention = gated_attention_config(config)
                    attention.init_weight = init
                    attention.norm_qk = norm.copy_tree()
                    block.attn = attention
                else:
                    block.attn = gated_delta_config(config, eps=norm.eps, init=init)
                result.block.append(block)
            return result

        @override
        def finalize(self) -> Self:
            if isinstance(self.norm, ChannelsIn):
                if self.norm.channels_in == -1:
                    propagate_attr(
                        config=self.norm,
                        name="channels_in",
                        value=self.channels_in,
                        protocol=ChannelsIn,
                    )
                elif self.norm.channels_in != self.channels_in:
                    raise ValueError(
                        f"norm.channels_in={self.norm.channels_in} must equal "
                        f"channels_in={self.channels_in}.",
                    )
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.norm = config.norm.make()

    @override
    def reset_parameters(self) -> None:
        """Initialize the base transformer and final normalization parameters."""
        super().reset_parameters()
        self.norm.reset_parameters()

    @override
    def project_to_logits(self, hidden: Tensor, **kwargs: object) -> Tensor:
        """Normalize the residual stream, then apply the language-model head.

        The final norm lives HERE rather than in :meth:`hidden_states`, so the
        residual from ``hidden_states`` -- and from ``generate``'s own block
        loop -- is projected exactly once through it.

        Args:
          hidden: Pre-norm residual stream [..., sequence, channels_in].
          **kwargs: Messages forwarded to the output head.

        Returns:
          output: Logits, or normalized hidden states without an output head.

        """
        return super().project_to_logits(self.norm(hidden), **kwargs)

    def hidden_states(
        self,
        x: Tensor,
        *,
        cache: LayerCache | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Return the residual stream after the last block, before the final norm.

        Args:
          x: Integer token IDs [batch, sequence], or floating input embeddings.
          cache: Shared layer cache, each attention's slot updated in place.
          **kwargs: Messages forwarded to native blocks, including positions and a
            2-D padding or prepared floating additive causal 4-D text attention
            mask.

        Returns:
          hidden: Pre-norm residual [batch, sequence, channels_in]; pass it to
            :meth:`project_to_logits`, which applies the final norm.

        """
        if not x.is_floating_point():
            if self.proj_in is None:
                raise ValueError("Token IDs require an input embedding.")
            x = self.proj_in(x)
        attention_mask = _pop_tensor(kwargs, name="attention_mask")
        positions = _pop_tensor(kwargs, name="positions")
        position_ids = _pop_tensor(kwargs, name="position_ids")
        if positions is not None and position_ids is not None:
            raise ValueError("Pass either positions or position_ids, not both.")
        if position_ids is not None:
            positions = position_ids
        if positions is not None and positions.ndim == 2:
            positions = positions.unsqueeze(-1)
        full_mask = _full_attention_mask(attention_mask, x=x)
        padding_mask = (
            attention_mask
            if attention_mask is not None and attention_mask.ndim == 2
            else None
        )
        # Built once: nothing below depends on `index` or `block`, and `**block_kwargs`
        # hands each callee a fresh set of keyword arguments without mutating this dict.
        block_kwargs = dict(kwargs)
        if padding_mask is not None:
            block_kwargs["attention_mask"] = padding_mask
        if full_mask is not None:
            block_kwargs.setdefault("attn_mask", full_mask)
        if positions is not None:
            block_kwargs["positions"] = positions
        if position_ids is not None:
            # Forwarded raw, unlike `positions` above (never unsqueezed to
            # 3-D): no priml block declares a `position_ids` parameter today,
            # so it is absorbed by **kwargs, but the first one that does would
            # see a different shape than `positions`.
            block_kwargs["position_ids"] = position_ids
        return stream(chain(self.blocks, x, cache=cache, **block_kwargs))

    @override
    def forward(self, x: Tensor, /, **kwargs: object) -> Tensor:
        """Compute text logits from token IDs or input embeddings.

        Args:
          x: Token IDs or input embeddings.
          **kwargs: Block messages and an optional shared layer cache.

        Returns:
          output: Logits, or normalized hidden states without an output head.

        """
        cache = kwargs.pop("cache", None)
        if cache is not None and not isinstance(cache, LayerCache):
            raise TypeError("cache must satisfy LayerCache or be None.")
        return self.project_to_logits(
            self.hidden_states(x, cache=cache, **kwargs),
            **kwargs,
        )


def qwen35_delta_net(*, eps: float) -> GatedDeltaNet.Config:
    """Return Qwen3.5's gated delta layer; its widths and projections are the caller's.

    Args:
      eps: The gated norm's epsilon, a checkpoint's ``rms_norm_eps``.

    Returns:
      delta: The layer with Qwen3.5's gated norm, decay init and torch kernels.

    """
    delta = GatedDeltaNet.Config()
    norm = delta.norm = RMSNormGated.Config()
    norm.eps = eps
    delta.init_decay = partial(log_uniform, low=0.01, high=16.0)
    delta.delta_rule = torch_delta_rule
    return delta


def positive_field(config: Mapping[str, object], *, name: str) -> int:
    """Return the positive integer ``config[name]``.

    Args:
      config: A Hugging Face text config.
      name: The field.

    Returns:
      value: Its value.

    Raises:
      ValueError: It is not positive.

    """
    value = from_plain(config.get(name), int)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def positive_float_field(
    config: Mapping[str, object],
    *,
    name: str,
    default: float,
) -> float:
    """Return the finite positive ``config[name]``.

    Args:
      config: A Hugging Face text config.
      name: The field.
      default: Its value where the config leaves it out.

    Returns:
      value: Its value, a float even where the config writes an integer.

    Raises:
      ValueError: It is not finite and positive.

    """
    # Treekle passes an integral float through as an int; one would print unlike
    # the float a caller declares.
    value = float(from_plain(config.get(name), float, default=default))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def gated_delta_config(
    config: Mapping[str, object],
    *,
    eps: float,
    init: InitFn,
) -> GatedDeltaNet.Config:
    """Return the gated delta layer a Qwen3.5-family text config describes.

    Args:
      config: Text config with the layer's head counts, widths and kernel.
      eps: The gated norm's epsilon.
      init: Draws every projection.

    Returns:
      delta: The layer.

    Raises:
      ValueError: A field is invalid.

    """
    delta = qwen35_delta_net(eps=eps)
    delta.num_heads_k = positive_field(config, name="linear_num_key_heads")
    delta.num_heads_v = positive_field(config, name="linear_num_value_heads")
    if delta.num_heads_v % delta.num_heads_k:
        raise ValueError(
            "linear_num_value_heads must be a multiple of linear_num_key_heads.",
        )
    delta.channels_k_head = positive_field(config, name="linear_key_head_dim")
    delta.channels_v_head = positive_field(config, name="linear_value_head_dim")
    delta.conv_kernel_size = positive_field(config, name="linear_conv_kernel_dim")
    delta.init_weight = init
    return delta


def gated_attention_config(config: Mapping[str, object]) -> GatedAttention.Config:
    """Return the gated attention a Qwen3.5-family text config describes.

    Args:
      config: Text config with head counts, ``head_dim`` and rotary parameters.

    Returns:
      attention: Its heads, rotary prefix and base; the caller sets init and norms.

    Raises:
      ValueError: A field is unsupported or invalid.

    """
    attention = GatedAttention.Config()
    attention.num_heads = positive_field(config, name="num_attention_heads")
    attention.num_heads_kv = positive_field(config, name="num_key_value_heads")
    if attention.num_heads % attention.num_heads_kv:
        raise ValueError(
            "num_attention_heads must be divisible by num_key_value_heads.",
        )
    attention.channels_head = positive_field(config, name="head_dim")
    attention.bias = from_plain(config.get("attention_bias"), bool, default=False)
    attention.dropout = float(
        from_plain(config.get("attention_dropout"), float, default=0.0),
    )
    if (
        not math.isfinite(attention.dropout)
        or attention.dropout < 0
        or attention.dropout >= 1
    ):
        raise ValueError("attention_dropout must be finite and in [0, 1).")
    if YarnScaling.Config.from_hf(config) is not None:
        raise ValueError("Only default text rotary frequencies are supported.")
    params = from_plain(
        config.get("rope_parameters"),
        dict[str, object],
        default=dict[str, object](),
    )
    fraction = from_plain(
        params.get("partial_rotary_factor"),
        float,
        default=from_plain(config.get("partial_rotary_factor"), float, default=0.25),
    )
    if not math.isfinite(fraction) or fraction <= 0 or fraction > 1:
        raise ValueError("partial_rotary_factor must be finite and in (0, 1].")
    width = int(attention.channels_head * fraction)
    if width < 2 or width % 2:
        raise ValueError("The rotary prefix must have a positive even width.")
    rope_theta = float(
        from_plain(
            params.get("rope_theta"),
            float,
            default=from_plain(config.get("rope_theta"), float, default=10_000_000.0),
        ),
    )
    if not math.isfinite(rope_theta) or rope_theta <= 0:
        raise ValueError("rope_theta must be finite and positive.")
    frequencies = HuggingFaceFrequencies.Config()
    frequencies.base = rope_theta
    rope = RoPE.Config()
    rope.channels_head = width
    rope.frequencies = frequencies
    attention.rope = rope
    return attention


def hf_text_config(
    config: Mapping[str, object],
    *,
    model_type: str,
    family: str,
) -> dict[str, object]:
    """Return a conditional-generation model's text config, unwrapped and unquantized.

    Args:
      config: A ``{model_type}_text`` config, or a ``model_type`` one holding it.
      model_type: The conditional-generation model's type.
      family: The architecture's name, for the error.

    Returns:
      text: The text config; an outer ``tie_word_embeddings`` wins over its own.

    Raises:
      ValueError: It is another model's, or quantized.

    """
    text_type = f"{model_type}_text"
    given = config.get("model_type")
    if given == model_type:
        result = from_plain(config.get("text_config"), dict[str, object])
        if "tie_word_embeddings" in config:
            result["tie_word_embeddings"] = config["tie_word_embeddings"]
    elif given == text_type:
        result = dict(config)
    else:
        raise ValueError(f"Expected a {family} text config, got {given!r}.")
    if result.get("model_type", text_type) != text_type:
        raise ValueError(f"The nested text config must have model_type={text_type!r}.")
    if (
        result.get("quantization_config") is not None
        or config.get("quantization_config") is not None
    ):
        raise ValueError("Quantized checkpoint configurations are unsupported.")
    return result


def qwen35_text_config(
    config: Mapping[str, object],
    *,
    model_type: str,
    family: str,
) -> dict[str, object]:
    """Return a Qwen3.5-family text config, unwrapped, refusing what no parser reads.

    Args:
      config: As :func:`hf_text_config` takes it.
      model_type: The conditional-generation model's type.
      family: The architecture's name, for the error.

    Returns:
      text: The text config.

    Raises:
      ValueError: It is another model's, quantized, windowed or not SwiGLU/silu.

    """
    result = hf_text_config(config, model_type=model_type, family=family)
    if result.get("hidden_act", "silu") != "silu":
        raise ValueError("Only the SwiGLU/silu architecture is supported.")
    if result.get("sliding_window") is not None:
        raise ValueError("Sliding-window attention is unsupported.")
    return result


def qwen35_layer_types(config: Mapping[str, object], *, count: int) -> list[str]:
    """Return each layer's type, listed or by ``full_attention_interval``.

    Args:
      config: A Qwen3.5-family text config.
      count: The number of layers.

    Returns:
      layers: ``linear_attention`` or ``full_attention`` per layer.

    Raises:
      ValueError: The list or the interval is invalid.

    """
    raw = config.get("layer_types")
    if raw is None:
        interval = (
            4
            if "full_attention_interval" not in config
            else from_plain(config["full_attention_interval"], int)
        )
        if interval <= 0:
            raise ValueError("full_attention_interval must be positive.")
        return [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(count)
        ]
    layers = from_plain(raw, list[str])
    if len(layers) != count or any(
        layer not in ("full_attention", "linear_attention") for layer in layers
    ):
        raise ValueError(
            "layer_types must name one supported attention type per layer.",
        )
    return layers


def _pop_tensor(messages: dict[str, object], *, name: str) -> Tensor | None:
    value = messages.pop(name, None)
    if value is None:
        return None
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor or None.")
    return value


def _full_attention_mask(attention_mask: Tensor | None, *, x: Tensor) -> Tensor | None:
    """Build a padding mask or return a floating additive causal 4-D mask."""
    if attention_mask is None:
        return None
    if attention_mask.ndim == 4:
        if not attention_mask.is_floating_point():
            raise TypeError("attention_mask must be floating additive when it is 4-D.")
        return attention_mask
    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must be a 2-D padding mask or 4-D mask.")
    keys = attention_mask.shape[1]
    queries = x.shape[-2]
    causal = torch.arange(keys, device=x.device) <= (
        torch.arange(queries, device=x.device)[:, None] + keys - queries
    )
    padding = ~attention_mask.to(device=x.device, dtype=torch.bool)
    fill = torch.full((1,), torch.finfo(x.dtype).min, device=x.device, dtype=x.dtype)
    return torch.where(padding[:, None, None, :] & causal[None, None, :, :], fill, 0)
