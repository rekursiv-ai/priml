"""Causal attention, with fused normalization and rotary embedding.

The attention kernel itself is priml's: ``Sdpa`` in
``priml.model.attention.kernel``. The fused kernels are
``qk_norm_rope_kernel``.
"""

from collections.abc import Callable
from dataclasses import field
from typing import Protocol, Self, cast, override

from configgle import Makeable, Makes
from torch import Tensor, nn

import torch

from priml.baselines.nanochat.ngram import NgramSource, ngram_mix
from priml.baselines.nanochat.qk_norm_rope_kernel import (
    qk_backward_cuda,
    qk_forward_cuda,
)
from priml.model.attention.rope import rotate_conjugate
from priml.model.attention.value_gated_attention import ValueGatedAttention
from priml.model.custom_types import LayerCache, TensorModule, propagate_attr
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.special import Identity


class _FusedContext(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


class CausalAttention(ValueGatedAttention):
    """Normalize Q/K before RoPE, with optional output gates and value memories."""

    class Config(Makes["CausalAttention"], ValueGatedAttention.Config):
        head_gate: Linear.Config | None = None
        """Optional per-head output gate; absent in the ungated variant."""

        fused_qk_rope: bool = False
        """Fuse parameter-free RMSNorm and RoPE, reducing in float32.

        ``norm_qk`` must be RMSNorm with epsilon None or float32 epsilon.
        In this path, None selects the float32 accumulation dtype's epsilon.
        """

        bigram: bool = False
        """Build a gate reading the second gate-width slice of the input."""

        trigram: bool = False
        """Build a gate reading the third gate-width slice of the input."""

        norm_out: Makeable[TensorModule] = field(default_factory=Identity.Config)
        """Per-head output normalization, preceding the head gate."""

        @override
        def finalize(self) -> Self:
            width = self.channels_in if self.channels_in > 0 else self.channels_out
            if self.head_gate is not None:
                self.head_gate.channels_in = (
                    self.gate_channels if self.gate_channels >= 0 else width
                )
                self.head_gate.channels_out = (
                    self.num_heads
                    if self.num_heads > 0
                    else width // self.channels_head
                )
            propagate_attr(self.norm_out, "channels_in", self.channels_head)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        norm = config.norm_qk
        fused_norm_is_valid = (
            isinstance(norm, RMSNorm.Config)
            and type(norm) is RMSNorm.Config
            and not norm.elementwise_affine
            and norm.eps in (None, torch.finfo(torch.float32).eps)
        )
        if config.fused_qk_rope and not fused_norm_is_valid:
            raise ValueError(
                "fused_qk_rope requires norm_qk to be parameter-free RMSNorm "
                "with epsilon None or float32 epsilon.",
            )
        required_slices = 3 if config.trigram else 2 if config.bigram else 1
        if required_slices * config.gate_channels > config.channels_in:
            raise ValueError(
                f"{required_slices} gate slices of width {config.gate_channels} "
                f"do not fit channels_in={config.channels_in}.",
            )
        super().__init__(config)
        gate = Linear.Config(
            channels_in=config.gate_channels,
            channels_out=config.num_heads,
            init_weight=nn.init.zeros_,
        )
        self.bigram_gate = gate.make() if config.bigram else None
        self.trigram_gate = gate.make() if config.trigram else None
        self.head_gate = (
            config.head_gate.make() if config.head_gate is not None else None
        )
        self.norm_out = config.norm_out.make()
        self.fused_qk_rope = config.fused_qk_rope

    @override
    def reset_parameters(self) -> None:
        super().reset_parameters()
        for gate in (self.bigram_gate, self.trigram_gate, self.head_gate):
            if gate is not None:
                gate.reset_parameters()
        self.norm_out.reset_parameters()

    @override
    def forward(
        self,
        x: Tensor,
        *,
        cos_sin: tuple[Tensor, Tensor],
        value_embedding: Tensor | None = None,
        window: int | None = None,
        cache: LayerCache | None = None,
        **kwargs: object,
    ) -> Tensor:
        """Apply causal attention with normalized rotary queries and keys.

        Args:
          x: Residual stream with channels last.
          cos_sin: Rotary factors by position and half-channel.
          value_embedding: Optional token-specific attention values.
          window: History distance; None uses the configured attention window.
          cache: The block's decode cache; must be ``None``.
          **kwargs: Memory values and unconsumed messages for the attention kernel.

        Returns:
          output: Projected attention output with the shape of ``x``.

        Raises:
          TypeError: If ``cache`` is given.

        """
        # Overrides the base forward whole, so it repeats the base's refusal:
        # ``cache`` must not reach a kernel that names only its window.
        if cache is not None:
            raise TypeError(f"{type(self).__name__} keeps no decode cache.")
        bigram_value = _optional_message(kwargs, "bigram_value", Tensor)
        trigram_value = _optional_message(kwargs, "trigram_value", Tensor)
        fused_tables = _fused_sources(kwargs.pop("fused_tables", None))
        cfg = self.config
        shape = (*x.shape[:-1], cfg.num_heads, cfg.channels_head)
        q, k = self.proj_q(x).view(shape), self.proj_k(x).view(shape)
        cos, sin = cos_sin
        if self.fused_qk_rope:
            q, k = fused_qk_norm_rope(q, k, cos, sin)
        else:
            q, k = (
                rotate_conjugate(self.norm_q(q), cos=cos, sin=sin),
                rotate_conjugate(self.norm_k(k), cos=cos, sin=sin),
            )
        v = self.proj_v(x).view(shape)
        for index, (value, gate) in enumerate(
            (
                (value_embedding, self.value_gate),
                (bigram_value, self.bigram_gate),
                (trigram_value, self.trigram_gate),
            ),
        ):
            if value is not None:
                if gate is None:
                    raise ValueError(
                        f"Value message {index} has no gate on this attention.",
                    )
                start = index * cfg.gate_channels
                weight = 2 * torch.sigmoid(
                    gate(x[..., start : start + cfg.gate_channels]),
                )
                v = v + weight.unsqueeze(-1) * value.view(shape)
        if fused_tables is not None:
            logits: list[Tensor] = []
            weights: list[Tensor] = []
            indices: list[Tensor] = []
            sinks: list[Tensor] = []
            bitmaps: list[Tensor] = []
            for gate_index, table, hashed in fused_tables:
                gate = self.bigram_gate if gate_index == 1 else self.trigram_gate
                if gate is None:
                    raise ValueError(
                        f"fused source {gate_index} has no gate on this attention.",
                    )
                start = gate_index * cfg.gate_channels
                logits.append(gate(x[..., start : start + cfg.gate_channels]))
                weights.extend(part.weight for part in table.tables)
                indices.extend(hashed)
                sinks.extend(table.gradient_sinks)
                bitmaps.extend(table.gradient_bitmaps)
            v = ngram_mix(v.contiguous(), logits, weights, indices, sinks, bitmaps)
        out = self.norm_out(
            self.attention(
                q,
                k,
                v,
                window=cfg.window if window is None else window,
                **kwargs,
            ),
        )
        if self.head_gate is not None:
            head_weights = 2 * torch.sigmoid(
                self.head_gate(x[..., : cfg.gate_channels]),
            )
            out = out * head_weights.unsqueeze(-1)
        return self.proj_out(out.contiguous().flatten(-2))


@torch.library.custom_op("priml_nanochat::qk_norm_rope", mutates_args=())
def fused_qk_norm_rope(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> "tuple[Tensor, Tensor]":
    """Normalize Q/K in FP32 and rotate, rounding when storing the result.

    Args:
      q: Queries shaped ``[batch, tokens, heads, channels]``.
      k: Keys with the same shape; half the channel width must be a power of two.
      cos: Rotary cosine factors by position and half-channel.
      sin: Rotary sine factors matching ``cos``.

    Returns:
      queries: Contiguous normalized and rotated queries in the input dtype.
      keys: Contiguous normalized and rotated keys in the input dtype.

    """
    if q.shape != k.shape or q.ndim != 4:
        raise ValueError(
            f"Queries {tuple(q.shape)} and keys {tuple(k.shape)} must share one "
            "[batch, tokens, heads, channels] shape.",
        )
    half = q.shape[-1] // 2
    if q.shape[-1] != 2 * half or half <= 0 or half & half - 1:
        raise ValueError(f"Head width {q.shape[-1]} must be twice a power of two.")
    if q.is_cuda:
        return qk_forward_cuda(q, k, cos, sin)
    return (
        _qk_reference(q, cos, sin).contiguous(),
        _qk_reference(k, cos, sin).contiguous(),
    )


def _qk_reference(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    co = cos.reshape(-1, half)[: x.shape[1]].float()[None, :, None, :]
    si = sin.reshape(-1, half)[: x.shape[1]].float()[None, :, None, :]
    a, b = x[..., :half].float(), x[..., half:].float()
    inv = torch.rsqrt(
        (a * a + b * b).sum(-1, keepdim=True) / x.shape[-1] + 1.1920928955078125e-7,
    )
    a, b = a * inv, b * inv
    return torch.cat((a * co + b * si, b * co - a * si), dim=-1).to(x.dtype)


@torch.library.custom_op("priml_nanochat::qk_backward", mutates_args=())
def _qk_backward(
    dq: Tensor,
    dk: Tensor,
    q: Tensor,
    k: Tensor,
    rotation: list[Tensor],
) -> "tuple[Tensor, Tensor]":
    cos, sin = rotation
    if q.is_cuda:
        return qk_backward_cuda(dq, dk, q, k, cos=cos, sin=sin)
    # CPU cat can preserve channels-last cotangents. Normalize inside the opaque
    # operator so AOT cannot elide the copy using its declared contiguous strides.
    return (
        _qk_backward_reference(dq, q, cos, sin).contiguous(),
        _qk_backward_reference(dk, k, cos, sin).contiguous(),
    )


def _qk_backward_reference(dy: Tensor, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    co = cos.reshape(-1, half)[: x.shape[1]].float()[None, :, None, :]
    si = sin.reshape(-1, half)[: x.shape[1]].float()[None, :, None, :]
    a, b = x[..., :half].float(), x[..., half:].float()
    da, db = dy[..., :half].float(), dy[..., half:].float()
    inv = torch.rsqrt(
        (a * a + b * b).sum(-1, keepdim=True) / x.shape[-1] + 1.1920928955078125e-7,
    )
    a, b = a * inv, b * inv
    ga, gb = da * co - db * si, da * si + db * co
    dot = (a * ga + b * gb).sum(-1, keepdim=True) / x.shape[-1]
    return torch.cat(((ga - a * dot) * inv, (gb - b * dot) * inv), dim=-1).to(x.dtype)


def _qk_setup(
    ctx: _FusedContext,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor],
    output: object,
) -> None:
    del output
    ctx.save_for_backward(*inputs)


@fused_qk_norm_rope.register_fake
def _qk_fake(q: Tensor, k: Tensor, cos: Tensor, sin: Tensor) -> "tuple[Tensor, Tensor]":
    del cos, sin
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )


@_qk_backward.register_fake
def _qk_backward_fake(
    dq: Tensor,
    dk: Tensor,
    q: Tensor,
    k: Tensor,
    rotation: list[Tensor],
) -> "tuple[Tensor, Tensor]":
    del dq, dk, rotation
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )


def _register_qk_autograd[FunctionT: Callable[..., object]](
    function: FunctionT,
) -> FunctionT:
    fused_qk_norm_rope.register_autograd(function, setup_context=_qk_setup)
    return function


@_register_qk_autograd
def _qk_autograd(
    ctx: _FusedContext,
    dq: Tensor,
    dk: Tensor,
) -> "tuple[Tensor, Tensor, None, None]":
    q, k, cos, sin = ctx.saved_tensors
    a, b = _qk_backward(dq, dk, q, k, [cos, sin])
    return a, b, None, None


def _optional_message[T](
    kwargs: dict[str, object],
    name: str,
    kind: type[T],
) -> T | None:
    """Pop an optional message, raising TypeError when it is the wrong type."""
    value = kwargs.pop(name, None)
    if value is not None and not isinstance(value, kind):
        raise TypeError(
            f"{name} must be {kind.__name__} or None; got {type(value).__name__}.",
        )
    return value


def _fused_sources(value: object) -> list[NgramSource] | None:
    """Narrow the ``fused_tables`` message, raising TypeError on any other shape."""
    if value is None:
        return None
    if not isinstance(value, list):
        raise TypeError(
            f"fused_tables must be list or None; got {type(value).__name__}.",
        )
    sources: list[NgramSource] = []
    for source in cast(list[object], value):
        if not isinstance(source, NgramSource):
            raise TypeError(
                f"fused_tables must hold NgramSource; got {type(source).__name__}.",
            )
        sources.append(source)
    return sources
