"""GatedDeltaNet: linear attention via the gated delta rule.

A linear attention mechanism that uses a gated delta rule for
state updates, supporting both CUDA (via ``fla``) and a pure-torch
CPU fallback. Plugs into ``TransformerBlock.Config(attn=...)`` as a
``Makeable[nn.Module]``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, field
from typing import TYPE_CHECKING, Protocol, Self, cast, override

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensor
from torch.nn import functional
from torch.utils.flop_counter import register_flop_formula

import torch

from priml.math import gated_delta_rule
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DenseLinearProjection,
    DepthIndex,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.init import InitFn, call_init, kaiming_uniform
from priml.model.legacy_keys import absorb_legacy_keys
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNorm


if TYPE_CHECKING:
    from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.chunk_bwd import chunk_gated_delta_rule_bwd
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd
    from fla.utils import custom_device_ctx
else:
    from wrapt import lazy_import

    custom_device_ctx = lazy_import("fla.utils", "custom_device_ctx")
    chunk_gated_delta_rule = lazy_import(
        "fla.ops.gated_delta_rule",
        "chunk_gated_delta_rule",
    )
    l2norm_fwd = lazy_import("fla.modules.norm.l2norm", "l2norm_fwd")
    l2norm_bwd = lazy_import("fla.modules.norm.l2norm", "l2norm_bwd")
    chunk_gated_delta_rule_fwd = lazy_import(
        "fla.ops.gated_delta_rule.chunk_fwd",
        "chunk_gated_delta_rule_fwd",
    )
    chunk_gated_delta_rule_bwd = lazy_import(
        "fla.ops.gated_delta_rule.chunk_bwd",
        "chunk_gated_delta_rule_bwd",
    )


def _init_decay(weight: Tensor) -> None:
    # Clamp exact zero draws before log without shifting the sampled range.
    with torch.no_grad():
        draw = torch.empty_like(weight).uniform_(0, 16)
        weight.copy_(draw.clamp_(min=torch.finfo(draw.dtype).tiny).log_())


class GatedDeltaNet(nn.Module):
    """Linear attention via gated delta rule."""

    class Config(Fig["GatedDeltaNet"], kw_only=False):
        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        num_heads_k: int = 16
        """Key/query heads; ``num_heads_v`` must be a multiple of this."""

        num_heads_v: int = 32
        """Value heads. Exceeding ``num_heads_k`` repeats q/k to match."""

        channels_k_head: int = 128
        """Per-head key/query width."""

        channels_v_head: int = 128
        """Per-head value width."""

        conv_kernel_size: int = 4
        """Depthwise causal convolution width over the q/k/v stream."""

        norm: Makeable[TensorModule] = field(default_factory=CenteredRMSNorm.Config)
        """Normalization applied per value head before the output projection."""

        proj_qkv: Makeable[DenseLinearProjection] | None = None
        """Optional query-key-value projection; its config owns initialization."""

        proj_z: Makeable[DenseLinearProjection] | None = None
        """Optional output-gate projection; its config owns initialization."""

        proj_b: Makeable[DenseLinearProjection] | None = None
        """Optional write-strength projection; its config owns initialization."""

        proj_a: Makeable[DenseLinearProjection] | None = None
        """Optional decay projection; its config owns initialization."""

        proj_out: Makeable[DenseLinearProjection] | None = None
        """Optional output projection; its config owns initialization."""

        init_weight: InitFn = kaiming_uniform
        """Initializer for input and output projections."""

        init_conv_weight: InitFn = kaiming_uniform
        """Initializer for the depthwise convolution."""

        init_decay: InitFn = _init_decay
        """Initializer for the log-space decay rates."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init (-1 = no scaling)."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            if isinstance(self.norm, ChannelsIn) and self.norm.channels_in == -1:
                self.norm.channels_in = self.channels_v_head
            # The heads fix every projection's widths; an injected one takes them.
            v_dim = self.num_heads_v * self.channels_v_head
            for projection, channels_in, channels_out in (
                (
                    self.proj_qkv,
                    self.channels_in,
                    2 * self.num_heads_k * self.channels_k_head + v_dim,
                ),
                (self.proj_z, self.channels_in, v_dim),
                (self.proj_b, self.channels_in, self.num_heads_v),
                (self.proj_a, self.channels_in, self.num_heads_v),
                (self.proj_out, v_dim, self.channels_out),
            ):
                propagate_attr(
                    projection,
                    "channels_in",
                    channels_in,
                    protocol=ChannelsIn,
                )
                propagate_attr(
                    projection,
                    "channels_out",
                    channels_out,
                    protocol=ChannelsOut,
                )
            return super().finalize()

        def uses_output_gate(self) -> bool:
            """Return whether this attention projects a post-delta gate."""
            return True

    def __init__(self, config: Config) -> None:
        super().__init__()
        # Every count, not just num_heads_k: a zero elsewhere builds a zero-width
        # Linear or a negative Conv padding and fails inside torch, naming a
        # tensor shape rather than the field that produced it. num_heads_k comes
        # first because the modulus below divides by it.
        for name, value in (
            ("num_heads_k", config.num_heads_k),
            ("num_heads_v", config.num_heads_v),
            ("channels_in", config.channels_in),
            ("channels_k_head", config.channels_k_head),
            ("channels_v_head", config.channels_v_head),
            ("conv_kernel_size", config.conv_kernel_size),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive; got {value}.")
        if config.num_heads_v % config.num_heads_k != 0:
            raise ValueError(
                f"num_heads_v={config.num_heads_v} must be an integer "
                f"multiple of num_heads_k={config.num_heads_k}.",
            )
        self._init_conv_weight = config.init_conv_weight
        self._init_decay = config.init_decay
        h = config.channels_in
        self.num_heads_k = config.num_heads_k
        self.num_heads_v = config.num_heads_v
        self.channels_k_head = config.channels_k_head
        self.channels_v_head = config.channels_v_head
        k_dim = config.num_heads_k * config.channels_k_head
        v_dim = config.num_heads_v * config.channels_v_head
        conv_dim = 2 * k_dim + v_dim

        self.proj_qkv: DenseLinearProjection = (
            config.proj_qkv or _projection(h, conv_dim, config=config)
        ).make()
        self.proj_z: DenseLinearProjection | None = None
        if config.uses_output_gate():
            self.proj_z = (config.proj_z or _projection(h, v_dim, config=config)).make()
        self.proj_b: DenseLinearProjection = (
            config.proj_b or _projection(h, config.num_heads_v, config=config)
        ).make()
        self.proj_a: DenseLinearProjection = (
            config.proj_a or _projection(h, config.num_heads_v, config=config)
        ).make()

        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            config.conv_kernel_size,
            bias=False,
            groups=conv_dim,
            padding=config.conv_kernel_size - 1,
        )
        # Raw params allocated empty; reset_parameters is the sole source of
        # their init values, so eager and meta materialization agree bit-for-bit.
        self.dt_bias = nn.Parameter(torch.empty(config.num_heads_v))
        self.A_log = nn.Parameter(torch.empty(config.num_heads_v))
        self.norm = config.norm.make()
        # ``depth`` scales the projection that writes back into the residual
        # stream, which is the one deep-network init schemes shrink; the input
        # projections are left unscaled, matching SwiGLU's down_proj.
        proj_out = _projection(v_dim, h, config=config)
        proj_out.depth_index = config.depth_index
        self.proj_out: DenseLinearProjection = (config.proj_out or proj_out).make()
        absorb_legacy_keys(
            self,
            {
                "in_proj_qkv": "proj_qkv",
                "in_proj_z": "proj_z",
                "in_proj_b": "proj_b",
                "in_proj_a": "proj_a",
                "out_proj": "proj_out",
            },
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        # This module made every child below, so it owns re-initializing them
        # (and its own raw params). dt_bias and A_log carry deliberate
        # Mamba-style inits that meta materialization must reproduce.
        self.proj_qkv.reset_parameters()
        if self.proj_z is not None:
            self.proj_z.reset_parameters()
        self.proj_b.reset_parameters()
        self.proj_a.reset_parameters()
        call_init(self._init_conv_weight, self.conv1d.weight)
        self.norm.reset_parameters()
        self.proj_out.reset_parameters()
        with torch.no_grad():
            nn.init.ones_(self.dt_bias)
            call_init(self._init_decay, self.A_log)

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        shape = x.shape
        S = shape[-2]
        x = x.reshape(-1, S, shape[-1])
        k_dim = self.num_heads_k * self.channels_k_head
        v_dim = self.num_heads_v * self.channels_v_head

        qkv = self.proj_qkv(x)
        qkv = functional.silu(self.conv1d(qkv.transpose(1, 2))[:, :, :S]).transpose(
            1,
            2,
        )
        q, k, v = qkv.split([k_dim, k_dim, v_dim], dim=-1)

        if self.proj_z is None:
            raise ValueError("GatedDeltaNet requires an output gate projection.")
        z = self.proj_z(x).reshape(-1, S, self.num_heads_v, self.channels_v_head)
        beta = self.proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * functional.softplus(
            self.proj_a(x).float() + self.dt_bias,
        )

        q = q.reshape(-1, S, self.num_heads_k, self.channels_k_head)
        k = k.reshape(-1, S, self.num_heads_k, self.channels_k_head)
        v = v.reshape(-1, S, self.num_heads_v, self.channels_v_head)

        if self.num_heads_v // self.num_heads_k > 1:
            r = self.num_heads_v // self.num_heads_k
            q = q.repeat_interleave(r, dim=-2)
            k = k.repeat_interleave(r, dim=-2)

        out: Tensor
        if x.is_cuda and isinstance(q, FakeTensor):
            out = _fla_chunk(q, k, v, g, beta)[0]
        elif x.is_cuda:
            # The op costs ~40 us of Python dispatch per step; only a trace needs it.
            out, _ = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            out, _ = gated_delta_rule.chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
            )

        out = self.norm(out.reshape(-1, self.channels_v_head)) * functional.silu(
            z.reshape(-1, self.channels_v_head).float(),
        ).type_as(out)
        return self.proj_out(out.reshape(-1, S, v_dim)).reshape(*shape[:-1], -1)


def _projection(
    channels_in: int,
    channels_out: int,
    *,
    config: GatedDeltaNet.Config,
) -> Linear.Config:
    """Return the default projection an empty slot builds."""
    projection = Linear.Config()
    projection.channels_in = channels_in
    projection.channels_out = channels_out
    projection.init_weight = config.init_weight
    return projection


# fla's Triton kernels cannot read fake tensors, so its call is an opaque op:
# a traced cost takes its shapes from the fakes and its products from here.
# Mirrors ``fla``'s ``ChunkGatedDeltaRuleFunction.forward`` for these arguments, and
# returns what that function saves for its backward.
@torch.library.custom_op("priml::fla_gated_delta_chunk", mutates_args=())
def _fla_chunk(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run fla's chunked gated delta rule from a zero state, q/k L2-normalized."""
    q, k, v, g, beta = (t.contiguous() for t in (q, k, v, g, beta))
    with custom_device_ctx(q.device.index):
        q, q_rstd = l2norm_fwd(q)
        k, k_rstd = l2norm_fwd(k)
        g, out, a, *_ = chunk_gated_delta_rule_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=cast(float, k.shape[-1] ** -0.5),
            initial_state=None,
            output_final_state=False,
        )
    return out.to(q.dtype), q, q_rstd, k, k_rstd, g, a


@_fla_chunk.register_fake
def _fla_chunk_fake(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    del beta
    f32 = torch.float32
    return (
        v.new_empty(v.shape, dtype=q.dtype),
        torch.empty_like(q, memory_format=torch.contiguous_format),
        q.new_empty(q.shape[:-1], dtype=f32),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        k.new_empty(k.shape[:-1], dtype=f32),
        g.new_empty(g.shape, dtype=f32),
        k.new_empty((*v.shape[:-1], 64)),
    )


# Per chunk of ``C`` rows and each value head: ``K K^T``, the WY products with keys and
# values, ``Q K^T``, ``Q S``, ``W S``, the intra-chunk ``P V`` and the state update
# ``K^T V``.
@register_flop_formula(torch.ops.priml.fla_gated_delta_chunk)
def _fla_chunk_flops(
    q_shape: torch.Size,
    k_shape: torch.Size,
    v_shape: torch.Size,
    g_shape: torch.Size,
    beta_shape: torch.Size,
    **kwargs: object,
) -> int:
    """Count the eight products of each 64-token chunk, padding included."""
    del k_shape, g_shape, beta_shape, kwargs
    chunk = 64
    batch, length, heads, width_v = v_shape
    width_k = q_shape[-1]
    chunks = -(-length // chunk)
    per_chunk = (
        3 * chunk * chunk * width_k
        + 2 * chunk * chunk * width_v
        + 3 * chunk * width_k * width_v
    )
    return 2 * batch * heads * chunks * per_chunk


# ``saved`` is ``v``, ``beta`` and the forward's internals after ``out``.
@torch.library.custom_op("priml::fla_gated_delta_chunk_backward", mutates_args=())
def _fla_chunk_backward(
    saved: list[Tensor],
    grad_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run fla's chunk backward on what the forward saved, then the q/k norms'."""
    v, beta, q, q_rstd, k, k_rstd, g, a = saved
    grad_out = grad_out.contiguous()
    with custom_device_ctx(q.device.index):
        dq, dk, dv, dbeta, dg, *_ = chunk_gated_delta_rule_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A=a,
            scale=cast(float, k.shape[-1] ** -0.5),
            initial_state=None,
            do=grad_out,
            dht=None,
        )
        dq = l2norm_bwd(q, q_rstd, dq)
        dk = l2norm_bwd(k, k_rstd, dk)
    return dq.to(q), dk.to(k), dv.to(v), dg.to(g), dbeta.to(beta)


@_fla_chunk_backward.register_fake
def _fla_chunk_backward_fake(
    saved: list[Tensor],
    grad_out: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    del grad_out
    v, beta, q, _, k, _, g, _ = saved
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(g),
        torch.empty_like(beta),
    )


@register_flop_formula(torch.ops.priml.fla_gated_delta_chunk_backward)
def _fla_chunk_backward_flops(
    saved_shapes: list[torch.Size],
    grad_out_shape: torch.Size,
    **kwargs: object,
) -> int:
    """Count twice the forward's products: each product has two input gradients."""
    del grad_out_shape, kwargs
    v_shape, beta_shape, q_shape, _, k_shape, _, g_shape, _ = saved_shapes
    return 2 * _fla_chunk_flops(q_shape, k_shape, v_shape, g_shape, beta_shape)


def _fla_chunk_setup(
    ctx: _FlaChunkContext,
    inputs: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    output: tuple[Tensor, ...],
) -> None:
    _, _, v, _, beta = inputs
    internals = output[1:]
    ctx.save_for_backward(v, beta, *internals)
    # Zero gradients for the six internals would cost six fills a step.
    ctx.mark_non_differentiable(*internals)
    ctx.set_materialize_grads(False)


def _register_fla_chunk_autograd[FunctionT: Callable[..., object]](
    function: FunctionT,
) -> FunctionT:
    _fla_chunk.register_autograd(function, setup_context=_fla_chunk_setup)
    return function


@_register_fla_chunk_autograd
def _fla_chunk_grad(
    ctx: _FlaChunkContext,
    grad_out: Tensor,
    *grad_internals: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    # The internals leave only toward this backward, so they carry no gradient.
    del grad_internals
    return _fla_chunk_backward(list(ctx.saved_tensors), grad_out)


class _FlaChunkContext(Protocol):
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...

    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...

    def set_materialize_grads(self, value: bool) -> None: ...
