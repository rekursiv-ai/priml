"""Native Qwen3.5 dense hybrid text language model."""

from __future__ import annotations

from dataclasses import field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, override

import math

from configgle import Makeable, Makes
from torch import Tensor, nn
from treekle import from_plain, json_loads

import torch

from priml import hub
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
from priml.model.state_dict import (
    checkpoint_model,
    native_layout,
    refuse_unread,
    take_tensor,
    text_prefix,
)
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.transformer import Transformer


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from priml.model.custom_types import ChannelsInOutConfig, DeepModelConfig
    from priml.model.init import InitFn


class Qwen35(Transformer):
    """Compose a text backbone and language-model head from native blocks."""

    class Config(Makes["Qwen35"], Transformer.Config):
        norm: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Final hidden-state normalization, before the language-model head."""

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

    @classmethod
    def load(
        cls,
        path: Path | str,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
        non_text: Literal["reject", "discard"] = "reject",
    ) -> Qwen35:
        """Load a local Hugging Face text checkpoint, without a vision encoder.

        Args:
          path: Directory containing config.json and safetensors or PyTorch shards.
          device: Target device for the native model.
          dtype: Target dtype; defaults to the serialized embedding dtype.
          non_text: Reject extra weights unless explicitly discarding documented
            non-text subtrees. The pretrained language-model head is always loaded.

        Returns:
          model: Native text language model with strict text-parameter coverage.

        """
        directory = Path(path)
        config = cls.Config.from_hf(
            json_loads((directory / "config.json").read_text(), dict[str, object]),
        )
        model = cls.from_checkpoint(
            config,
            hub.load_local_state_dict(directory),
            non_text=non_text,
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
    ) -> Qwen35:
        """Build ``config`` with a Hugging Face checkpoint's tensors as its weights.

        Args:
          config: The architecture, as ``Config.from_hf`` parses it and a caller
            edits it (a kernel, a compiler).
          hf_state_dict: The checkpoint's tensors, by Hugging Face name.
          non_text: As :meth:`load` takes it.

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
    prefix = text_prefix(state, prefixes=("model.language_model.", "model.", ""))
    remaining = set(state)
    expected, finalized = native_layout(config)
    assert isinstance(finalized.block, list)
    mapped: dict[str, Tensor] = {}
    for target, template in expected.items():
        pieces = [
            take_tensor(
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
        head = take_tensor(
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
    refuse_unread(remaining, non_text=non_text)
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
    expected, _ = native_layout(config)
    remaining = set(state)
    for target, template in expected.items():
        take_tensor(
            state,
            remaining=remaining,
            name=target,
            shape=tuple(template.shape),
        )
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
    expected, finalized = native_layout(config)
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
