"""Qwen3.5 gated delta attention with serializable convolution and recurrent state."""

from collections.abc import Sequence
from dataclasses import field
from typing import TYPE_CHECKING, Protocol, TypeGuard, cast, override, runtime_checkable

import itertools
import math

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.math.gated_delta_rule import (
    chunk_gated_delta_rule,
    recurrent_gated_delta_rule,
)
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.custom_types import LayerCache, TensorModule
from priml.model.init import InitFn


if TYPE_CHECKING:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as fla_chunk_gated_delta_rule,
    )
else:
    from wrapt import lazy_import

    # Fla imports Triton, which a CPU host lacks; only packed CUDA rows reach it.
    fla_chunk_gated_delta_rule = lazy_import(
        "fla.ops.gated_delta_rule",
        "chunk_gated_delta_rule",
    )


class Qwen35RMSNormGated(nn.Module):
    """Normalize per value head, then apply the Qwen3.5 fp32 SiLU gate."""

    class Config(Fig["Qwen35RMSNormGated"]):
        channels_in: int = -1
        """Per-head value width, inherited from the attention layer."""

        eps: float = 1e-6
        """Epsilon added to the fp32 mean square."""

        def requires_gate(self) -> bool:
            """Return whether the transform consumes an output gate."""
            return True

    def __init__(self, config: Config) -> None:
        if not math.isfinite(config.eps) or config.eps <= 0:
            raise ValueError("eps must be finite and positive.")
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.channels_in))

    def reset_parameters(self) -> None:
        """Initialize the learned scale to one."""
        nn.init.ones_(self.weight)

    @override
    def forward(self, x: Tensor, *, gate: Tensor, **kwargs: object) -> Tensor:
        """Apply normalization and gating with reference rounding boundaries.

        Args:
          x: Per-head values whose final axis is the configured head width.
          gate: Output gate tensor with x's shape.
          **kwargs: Unused messages from the open bus.

        Returns:
          output: Gated normalized values with x's shape and dtype.

        """
        del kwargs
        dtype = x.dtype
        x = functional.rms_norm(x.float(), self.weight.shape, eps=self.eps)
        x = self.weight * x.to(dtype)
        return (x * functional.silu(gate.float())).to(dtype)


def _init_decay(weight: Tensor) -> None:
    with torch.no_grad():
        weight.copy_(torch.empty_like(weight).uniform_(0.01, 16).log_())


class Qwen35GatedDeltaNet(GatedDeltaNet):
    """Reuse native projections with Qwen3.5 arithmetic and incremental state."""

    class Config(Makes["Qwen35GatedDeltaNet"], GatedDeltaNet.Config):
        norm: Makeable[TensorModule] = field(default_factory=Qwen35RMSNormGated.Config)
        """Complete post-delta transform; the default normalizes then gates."""

        init_decay: InitFn = _init_decay
        """Initialize log decay rates from the public Qwen3.5 reference range."""

        @override
        def uses_output_gate(self) -> bool:
            """Return whether the configured post-transform consumes a gate."""
            return isinstance(self.norm, _GateRequired) and self.norm.requires_gate()

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.depth_index = config.depth_index

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Apply delta attention, updating caller-owned cache tensors when present.

        Args:
          x: Hidden states shaped ``[..., sequence, channels]``.
          **kwargs: Optional ``cache`` dictionary holding ``conv_state`` and
            ``recurrent_state``, and ``attention_mask`` whose trailing positions
            match x. Or ``cu_seqlens``, int32 boundaries of rows packed along
            the sequence of one ``[1, sequence, channels]`` input: each row then
            starts from a zero state and convolution history. Other messages
            from the enclosing block are unused.

        Returns:
          output: Hidden states with the same shape as x.

        Raises:
          TypeError: ``cu_seqlens`` is not a Tensor.
          ValueError: ``cu_seqlens`` comes with a cache or a mask, or x holds
            more than one row of packed rows.

        """
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        if cu_seqlens is None:
            return self._forward(x, cu_seqlens=None, **kwargs)
        if not isinstance(cu_seqlens, Tensor):
            raise TypeError("cu_seqlens must be a Tensor or None.")
        if kwargs.get("cache") is not None or kwargs.get("attention_mask") is not None:
            raise ValueError(
                "cu_seqlens with a cache or an attention_mask is unsupported: "
                "packed rows each start from a zero state.",
            )
        if x.shape[:-2] != (1,):
            raise ValueError(
                f"cu_seqlens packs one row of rows; got x of shape {tuple(x.shape)}.",
            )
        if x.is_cuda:
            return self._forward(x, cu_seqlens=cu_seqlens, **kwargs)
        # Each row through the whole layer alone: the projections too, since a CPU
        # matmul's row result depends on where the row sits in its operand.
        bounds = cast(Sequence[int], cu_seqlens.tolist())
        return torch.cat(
            [
                self._forward(x[:, start:end], cu_seqlens=None, **kwargs)
                for start, end in itertools.pairwise(bounds)
            ],
            dim=1,
        )

    def _forward(
        self,
        x: Tensor,
        *,
        cu_seqlens: Tensor | None,
        **kwargs: object,
    ) -> Tensor:
        """Run the layer over x, as one sequence per row or as ``cu_seqlens``' rows."""
        layer_cache = kwargs.get("cache")
        if layer_cache is not None:
            assert isinstance(layer_cache, LayerCache)
            cache = _validated_cache(layer_cache[self.depth_index])
        else:
            cache = None
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None and not isinstance(attention_mask, Tensor):
            raise TypeError("attention_mask must be a Tensor or None.")
        shape = x.shape
        sequence = shape[-2]
        x = x.reshape(-1, sequence, shape[-1])
        if attention_mask is not None:
            mask = attention_mask[..., -sequence:].reshape(*x.shape[:-1], 1)
            x = (x * mask).to(x.dtype)
        batch = x.shape[0]
        qkv = self.proj_qkv(x).transpose(1, 2)
        z = (
            None
            if self.proj_z is None
            else self.proj_z(x).reshape(batch, sequence, -1, self.channels_v_head)
        )
        beta = self.proj_b(x).sigmoid()
        a = self.proj_a(x)
        warm = cache is not None and "recurrent_state" in cache
        self._validate_cache_state(cache, qkv=qkv)
        if cu_seqlens is None:
            qkv = self._convolve(qkv, cache=cache, warm=warm).transpose(1, 2)
        else:
            bounds = cast(Sequence[int], cu_seqlens.tolist())
            qkv = torch.cat(
                [
                    self._convolve(qkv[..., start:end], cache=None, warm=False)
                    for start, end in itertools.pairwise(bounds)
                ],
                dim=-1,
            ).transpose(1, 2)
        key_width = self.num_heads_k * self.channels_k_head
        value_width = self.num_heads_v * self.channels_v_head
        query, key, value = qkv.split([key_width, key_width, value_width], dim=-1)
        query = query.reshape(batch, sequence, -1, self.channels_k_head)
        key = key.reshape(batch, sequence, -1, self.channels_k_head)
        value = value.reshape(batch, sequence, -1, self.channels_v_head)
        g = -self.A_log.float().exp() * functional.softplus(a.float() + self.dt_bias)
        # The reference splits off the tokens it steps one at a time (none here)
        # before the kernel. The split's backward rebuilds each gradient, which
        # fixes the order ``dt_bias`` and ``A_log`` sum theirs in.
        query, key, value, beta, g = (
            torch.tensor_split(tensor, [sequence], dim=1)[0]
            for tensor in (query, key, value, beta, g)
        )
        repeats = self.num_heads_v // self.num_heads_k
        if repeats > 1:
            query = query.repeat_interleave(repeats, dim=2)
            key = key.repeat_interleave(repeats, dim=2)
        recurrent = warm and sequence == 1
        if not recurrent:
            # Hugging Face splits ``g`` at the tokens whose states it keeps (none here)
            # before its chunked kernel, as of transformers 5.27. Without the same split
            # ``dt_bias``'s float32 gradient lands 2 ULP off the reference's.
            g = torch.tensor_split(g, [sequence], dim=1)[0]
        if cu_seqlens is not None:
            output, _ = fla_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                cu_seqlens=cast(torch.LongTensor, cu_seqlens.long()),
                use_qk_l2norm_in_kernel=True,
            )
        else:
            kernel = recurrent_gated_delta_rule if recurrent else chunk_gated_delta_rule
            output, state = kernel(
                query=query,
                key=key,
                value=value,
                g=g,
                beta=beta,
                initial_state=cache["recurrent_state"]
                if cache is not None and warm
                else None,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
            if cache is not None:
                if state is None:
                    raise ValueError("Delta kernel returned no cache state.")
                cache["recurrent_state"] = state
        output = output.reshape(-1, self.channels_v_head)
        if z is None:
            output = self.norm(output)
        else:
            output = self.norm(output, gate=z.reshape(-1, self.channels_v_head))
        return self.proj_out(output.reshape(batch, sequence, value_width)).reshape(
            shape,
        )

    def alloc_kv_cache(
        self,
        *,
        batch: int | tuple[int, ...],
        max_seq: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Tensor]:
        """Allocate a lazy cache, materialized from the first input's placement.

        Args:
          batch: Ignored until the first input materializes the cache.
          max_seq: Ignored because the delta cache grows from the input shape.
          device: Ignored until the first input materializes the cache.
          dtype: Ignored until the first input materializes the cache.

        Returns:
          cache: Empty mutable delta cache.

        """
        del batch, max_seq, device, dtype
        return {}

    def _validate_cache_state(
        self,
        cache: dict[str, Tensor] | None,
        *,
        qkv: Tensor,
    ) -> None:
        """Reject materialized cache tensors incompatible with the current input."""
        if cache is None or not cache:
            return
        conv_state = cache["conv_state"]
        recurrent_state = cache["recurrent_state"]
        if (
            tuple(conv_state.shape) != (*qkv.shape[:-1], self.conv1d.kernel_size[0])
            or conv_state.dtype != qkv.dtype
            or conv_state.device != qkv.device
            or conv_state.layout != torch.strided
            or tuple(recurrent_state.shape)
            != (
                qkv.shape[0],
                self.num_heads_v,
                self.channels_k_head,
                self.channels_v_head,
            )
            or recurrent_state.dtype != torch.float32
            or recurrent_state.device != qkv.device
            or recurrent_state.layout != torch.strided
        ):
            raise ValueError("cache state is incompatible with input.")

    def _convolve(
        self,
        qkv: Tensor,
        *,
        cache: dict[str, Tensor] | None,
        warm: bool,
    ) -> Tensor:
        sequence = qkv.shape[-1]
        kernel_size = self.conv1d.kernel_size[0]
        padding = kernel_size - 1
        if cache is not None:
            if warm:
                qkv = torch.cat([cache["conv_state"], qkv], dim=-1)
                if sequence == 1:
                    padding = 0
            elif sequence < kernel_size:
                qkv = functional.pad(qkv, (kernel_size - sequence, 0))
            cache["conv_state"] = qkv[..., -kernel_size:].clone()
        output = functional.conv1d(
            qkv.to(self.conv1d.weight.dtype),
            weight=self.conv1d.weight,
            bias=self.conv1d.bias,
            padding=padding,
            groups=qkv.shape[-2],
        )
        if padding:
            output = output[..., : qkv.shape[-1]]
        decode = warm and sequence == 1
        if decode:
            # SiLU selects different CPU vector kernels for the extra context.
            # Decode must slice first to reproduce the reference rounding.
            output = output[..., -sequence:]
        output = functional.silu(output)
        # Only where the reference drops its cached context: a slice's backward
        # hands SiLU a contiguous gradient, which it rounds differently.
        if cache is not None and not decode:
            output = output[..., -sequence:]
        return output.to(qkv.dtype)


def _validated_cache(value: object) -> dict[str, Tensor] | None:
    """Return a mutable delta cache after validating its complete state boundary."""
    if value is None:
        return None
    if _is_empty_cache(value) or _is_complete_cache(value):
        return value
    raise TypeError(
        "cache must be empty or contain only Tensor conv_state and recurrent_state.",
    )


def _is_empty_cache(value: object) -> TypeGuard[dict[str, Tensor]]:
    """Return whether value is a mutable cache without materialized state."""
    return isinstance(value, dict) and not value


def _is_complete_cache(value: object) -> TypeGuard[dict[str, Tensor]]:
    """Return whether value contains exactly the native delta cache state pair."""
    return (
        isinstance(value, dict)
        and value.keys() == {"conv_state", "recurrent_state"}
        and isinstance(value["conv_state"], Tensor)
        and isinstance(value["recurrent_state"], Tensor)
    )


@runtime_checkable
class _GateRequired(Protocol):
    def requires_gate(self) -> bool:
        """Return whether the transform consumes an output gate."""
        ...
