"""GatedDeltaNet: linear attention via the gated delta rule.

A linear attention mechanism that uses a gated delta rule for state updates,
running ``fla``'s kernels on CUDA and priml's torch kernels on the host. Plugs
into ``TransformerBlock.Config(attn=...)`` as a ``Makeable[nn.Module]``. Its
state continues through a dense cache, through rows packed along one sequence,
or through a ``PagedDeltaState`` slot per sequence of the paged sampler.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, field
from functools import partial
from typing import TYPE_CHECKING, Final, Protocol, Self, TypeGuard, cast, override

import itertools

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensor
from torch.nn import functional
from torch.utils.flop_counter import register_flop_formula

import torch

from priml.math import gated_delta_rule
from priml.model.attention.paged_delta_kernel import PagedDelta
from priml.model.attention.paged_kvcache import PagedDeltaState, PageSlots
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    Compiler,
    DenseLinearProjection,
    DepthIndex,
    LayerCache,
    TensorModule,
    infer_same_width,
    propagate_attr,
)
from priml.model.init import InitFn, call_init, kaiming_uniform, log_uniform
from priml.model.legacy_keys import absorb_legacy_keys
from priml.model.linear import Linear
from priml.model.norm import CenteredRMSNormGated


if TYPE_CHECKING:
    from fla.modules.norm.l2norm import l2norm_bwd, l2norm_fwd
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule,
    )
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
    fused_recurrent_gated_delta_rule = lazy_import(
        "fla.ops.gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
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


FLA_CHUNK: Final = 64
"""Tokens fla's chunked delta rule solves at once."""


class DeltaRule(Protocol):
    """The gated delta rule over unpacked rows, from an optional state."""

    def __call__(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        *,
        g: Tensor,
        beta: Tensor,
        initial_state: Tensor | None,
        output_final_state: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Return the output ``[B, S, H_v, D_v]`` and, when asked, the final state.

        ``query`` and ``key`` hold ``H_k`` heads, each serving ``H_v / H_k`` value
        heads. One token continuing a state is a decode step.
        """
        ...


def fla_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
) -> tuple[Tensor, Tensor | None]:
    """Run fla's kernels on CUDA and priml's torch kernels on the host.

    Args:
      query: ``[B, S, H_k, D_k]``.
      key: Shaped like query.
      value: ``[B, S, H_v, D_v]``, each key head serving ``H_v / H_k`` of these.
      g: Log-decays ``[B, S, H_v]``.
      beta: Write strengths, shaped like g.
      initial_state: The float32 state ``[B, H_v, D_k, D_v]`` to continue, or None.
      output_final_state: Return the final state.

    Returns:
      output: ``[B, S, H_v, D_v]``.
      state: The final state, or None.

    """
    repeats = value.shape[-2] // query.shape[-2]
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=-2)
        key = key.repeat_interleave(repeats, dim=-2)
    # Only a trace takes the op: its Python dispatch would slow every eager step.
    if query.is_cuda and isinstance(query, FakeTensor):
        return _fla_chunk(query, key, value, g, beta)[0], None
    decode = initial_state is not None and query.shape[1] == 1
    if not query.is_cuda:
        kernel = (
            gated_delta_rule.recurrent_gated_delta_rule
            if decode
            else gated_delta_rule.chunk_gated_delta_rule
        )
    elif decode:
        kernel = fused_recurrent_gated_delta_rule
    else:
        kernel = chunk_gated_delta_rule
    return kernel(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )


def torch_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
) -> tuple[Tensor, Tensor | None]:
    """Run priml's torch kernels on every device, as Transformers' Qwen3.5 does.

    The empty-remainder ``tensor_split`` calls mirror the reference's: each
    split's backward fixes the order ``dt_bias`` and ``A_log`` sum their
    float32 gradients in, so removing them breaks bit-for-bit parity.

    Args:
      query: ``[B, S, H_k, D_k]``.
      key: Shaped like query.
      value: ``[B, S, H_v, D_v]``, each key head serving ``H_v / H_k`` of these.
      g: Log-decays ``[B, S, H_v]``.
      beta: Write strengths, shaped like g.
      initial_state: The float32 state ``[B, H_v, D_k, D_v]`` to continue, or None.
      output_final_state: Return the final state.

    Returns:
      output: ``[B, S, H_v, D_v]``.
      state: The final state, or None.

    """
    sequence = query.shape[1]
    query, key, value, beta, g = (
        torch.tensor_split(tensor, [sequence], dim=1)[0]
        for tensor in (query, key, value, beta, g)
    )
    repeats = value.shape[-2] // query.shape[-2]
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=-2)
        key = key.repeat_interleave(repeats, dim=-2)
    decode = initial_state is not None and sequence == 1
    if not decode:
        g = torch.tensor_split(g, [sequence], dim=1)[0]
    kernel = (
        gated_delta_rule.recurrent_gated_delta_rule
        if decode
        else gated_delta_rule.chunk_gated_delta_rule
    )
    return kernel(
        query=query,
        key=key,
        value=value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )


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

        norm: Makeable[TensorModule] = field(
            default_factory=CenteredRMSNormGated.Config,
        )
        """Per value head norm; called ``norm(output, gate=z)``, it applies the gate."""

        proj_qkv: Makeable[DenseLinearProjection] | None = None
        """Optional query-key-value projection; its config owns initialization."""

        proj_z: Makeable[DenseLinearProjection] | None = None
        """Optional output-gate projection; its config owns initialization."""

        proj_b: Makeable[DenseLinearProjection] | None = None
        """Optional write-strength projection; its config owns initialization."""

        proj_a: Makeable[DenseLinearProjection] | None = None
        """Optional decay projection; its config owns initialization."""

        proj_qkvz: Makeable[DenseLinearProjection] | None = None
        """Optional projection to both of ``proj_qkv`` and ``proj_z``, in their place, so
        a forward multiplies once for them; its config owns initialization."""

        proj_ba: Makeable[DenseLinearProjection] | None = None
        """``proj_qkvz``'s like, in the place of ``proj_b`` and ``proj_a``."""

        proj_out: Makeable[DenseLinearProjection] | None = None
        """Optional output projection; its config owns initialization."""

        init_weight: InitFn = kaiming_uniform
        """Initializer for input and output projections."""

        init_conv_weight: InitFn = kaiming_uniform
        """Initializer for the depthwise convolution."""

        init_decay: InitFn = partial(log_uniform, low=0.0, high=16.0)
        """Initializer for the log-space decay rates."""

        delta_rule: DeltaRule = fla_delta_rule
        """Kernel over unpacked rows; packed rows take fla on CUDA, priml's on CPU."""

        paged_delta: PagedDelta.Config = field(default_factory=PagedDelta.Config)
        """How a state pool's rows launch on CUDA: the convolution of every step and
        the rule of its one-token rows."""

        compiler: Compiler | None = None
        """Compiles what runs around the kernels of a state pool's rows, the rates
        before them and the gated norm after, each into one; None runs it eagerly."""

        depth_index: DepthIndex = ()
        """Block depth index for depth-scaled init and this layer's cache entry."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            if isinstance(self.norm, ChannelsIn) and self.norm.channels_in == -1:
                self.norm.channels_in = self.channels_v_head
            # The heads fix every projection's widths; an injected one takes them.
            v_dim = self.num_heads_v * self.channels_v_head
            conv_dim = 2 * self.num_heads_k * self.channels_k_head + v_dim
            for projection, channels_in, channels_out in (
                (self.proj_qkv, self.channels_in, conv_dim),
                (self.proj_qkvz, self.channels_in, conv_dim + v_dim),
                (self.proj_ba, self.channels_in, 2 * self.num_heads_v),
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
        self.delta_rule = config.delta_rule
        self.paged_delta = config.paged_delta.make()
        self._rates: Callable[
            [GatedDeltaNet, Tensor, Tensor],
            tuple[Tensor, Tensor],
        ] = _rates if config.compiler is None else config.compiler(_rates)
        self._gated: Callable[[GatedDeltaNet, Tensor, Tensor], Tensor] = (
            _gated if config.compiler is None else config.compiler(_gated)
        )
        self.depth_index = config.depth_index
        h = config.channels_in
        self.num_heads_k = config.num_heads_k
        self.num_heads_v = config.num_heads_v
        self.channels_k_head = config.channels_k_head
        self.channels_v_head = config.channels_v_head
        k_dim = config.num_heads_k * config.channels_k_head
        v_dim = config.num_heads_v * config.channels_v_head
        conv_dim = 2 * k_dim + v_dim

        if config.proj_qkvz and (config.proj_qkv or config.proj_z):
            raise ValueError("proj_qkvz takes the place of proj_qkv and proj_z.")
        if config.proj_ba and (config.proj_b or config.proj_a):
            raise ValueError("proj_ba takes the place of proj_b and proj_a.")
        self.proj_qkvz: DenseLinearProjection | None = (
            config.proj_qkvz.make() if config.proj_qkvz else None
        )
        self.proj_ba: DenseLinearProjection | None = (
            config.proj_ba.make() if config.proj_ba else None
        )
        if isinstance(self.proj_qkvz, Linear):
            self.proj_qkvz.output_sizes = [conv_dim, v_dim]
        if isinstance(self.proj_ba, Linear):
            self.proj_ba.output_sizes = [config.num_heads_v, config.num_heads_v]
        if self.proj_qkvz is None:
            self.proj_qkv: DenseLinearProjection = (
                config.proj_qkv or _projection(h, conv_dim, config=config)
            ).make()
            self.proj_z: DenseLinearProjection = (
                config.proj_z or _projection(h, v_dim, config=config)
            ).make()
        if self.proj_ba is None:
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
        for projection in (
            *(
                (self.proj_qkv, self.proj_z)
                if self.proj_qkvz is None
                else (self.proj_qkvz,)
            ),
            *((self.proj_b, self.proj_a) if self.proj_ba is None else (self.proj_ba,)),
        ):
            projection.reset_parameters()
        call_init(self._init_conv_weight, self.conv1d.weight)
        self.norm.reset_parameters()
        self.proj_out.reset_parameters()
        with torch.no_grad():
            nn.init.ones_(self.dt_bias)
            call_init(self._init_decay, self.A_log)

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

    def alloc_paged_state(
        self,
        *,
        num_states: int,
        slots: PageSlots,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PagedDeltaState:
        """Allocate a zeroed pool of ``num_states`` per-sequence state slots.

        Args:
          num_states: Slots, the never-used slot 0 included.
          slots: Which slot each sequence of a forward owns; shared by every layer.
          device: Pool device; None follows the weights.
          dtype: Convolution history dtype; None follows the weights. The
            recurrent state is always float32, as the kernels keep it.

        Returns:
          state: The empty pool.

        """
        weight = self.conv1d.weight
        device = weight.device if device is None else device
        return PagedDeltaState(
            conv=torch.zeros(
                num_states,
                weight.shape[0],
                self.conv1d.kernel_size[0] - 1,
                device=device,
                dtype=weight.dtype if dtype is None else dtype,
            ),
            recurrent=torch.zeros(
                num_states,
                self.num_heads_v,
                self.channels_k_head,
                self.channels_v_head,
                device=device,
                dtype=torch.float32,
            ),
            slots=slots,
        )

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Apply delta attention, continuing and updating this layer's cached state.

        Args:
          x: Hidden states ``[..., sequence, channels]``; packed rows of a state
            pool are ``[tokens, channels]``.
          **kwargs: Optional ``cache``, a layer cache whose entry for this layer
            is a dense dictionary of ``conv_state`` and ``recurrent_state``,
            empty until the first input, or a ``PagedDeltaState`` holding a slot
            per sequence. Optional ``attention_mask`` whose trailing positions
            match x. Optional ``cu_seqlens``, int32 boundaries of rows packed
            along the sequence: of one ``[1, sequence, channels]`` input, each
            row from a zero state and convolution history, or of a state pool's
            rows, whose longest ``max_seqlen_q`` is 1 when every row decodes and
            whose first ``decode_rows`` hold one token each. The rows after those
            need ``prompts`` on CUDA: their own int32 boundaries, from 0, and the
            ``[N, 2]`` row and index in it of each of their ``FLA_CHUNK``-token chunks.
            Other messages from the enclosing block are unused.

        Returns:
          output: Hidden states with the same shape as x.

        Raises:
          TypeError: ``attention_mask`` or ``cu_seqlens`` is not a Tensor, or a
            state pool comes without ``cu_seqlens``.
          ValueError: ``cu_seqlens`` comes with a dense cache or a mask, or x
            holds more than one row of packed rows.

        """
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None and not isinstance(attention_mask, Tensor):
            raise TypeError("attention_mask must be a Tensor or None.")
        cu_seqlens = kwargs.get("cu_seqlens")
        if cu_seqlens is not None and not isinstance(cu_seqlens, Tensor):
            raise TypeError("cu_seqlens must be a Tensor or None.")
        cache = kwargs.get("cache")
        state = None
        if cache is not None:
            assert isinstance(cache, LayerCache)
            state = cache[self.depth_index]
        if isinstance(state, PagedDeltaState):
            if cu_seqlens is None:
                raise TypeError("A state pool needs cu_seqlens.")
            return self._forward_paged(
                x,
                state=state,
                cu_seqlens=cu_seqlens,
                max_seqlen_q=cast(int, kwargs.get("max_seqlen_q", -1)),
                decode_rows=cast(int, kwargs.get("decode_rows", 0)),
                prompts=cast("tuple[Tensor, Tensor] | None", kwargs.get("prompts")),
            )
        dense = _validated_cache(state)
        if cu_seqlens is None:
            return self._forward(
                x,
                cache=dense,
                attention_mask=attention_mask,
                cu_seqlens=None,
            )
        if dense is not None or attention_mask is not None:
            raise ValueError(
                "cu_seqlens with a cache or an attention_mask is unsupported: "
                "packed rows each start from a zero state.",
            )
        if x.shape[:-2] != (1,):
            raise ValueError(
                f"cu_seqlens packs one row of rows; got x of shape {tuple(x.shape)}.",
            )
        if x.is_cuda:
            return self._forward(
                x,
                cache=None,
                attention_mask=None,
                cu_seqlens=cu_seqlens,
            )
        # Each row through the whole layer alone: the projections too, since a CPU
        # matmul's row result depends on where the row sits in its operand.
        bounds = cast(Sequence[int], cu_seqlens.tolist())
        return torch.cat(
            [
                self._forward(
                    x[:, start:end],
                    cache=None,
                    attention_mask=None,
                    cu_seqlens=None,
                )
                for start, end in itertools.pairwise(bounds)
            ],
            dim=1,
        )

    def _inputs(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Project x to its q, k and v, its output gate z, and its rates b and a."""
        if self.proj_qkvz is None:
            qkv, z = self.proj_qkv(x), self.proj_z(x)
        else:
            qkvz = self.proj_qkvz(x)
            v_dim = self.num_heads_v * self.channels_v_head
            qkv, z = qkvz.tensor_split([qkvz.shape[-1] - v_dim], dim=-1)
        if self.proj_ba is None:
            return qkv, z, self.proj_b(x), self.proj_a(x)
        b, a = self.proj_ba(x).chunk(2, dim=-1)
        return qkv, z, b, a

    def _forward_paged(
        self,
        x: Tensor,
        *,
        state: PagedDeltaState,
        cu_seqlens: Tensor,
        max_seqlen_q: int,
        decode_rows: int,
        prompts: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        """Run packed rows on from their state slots; write the slots' new state."""
        tokens = x.shape[0]
        qkv, z, b, a = self._inputs(x)
        beta, g = self._rates(self, b, a)
        rows = state.slots.states
        if not x.is_cuda:
            decode = max_seqlen_q == 1
            mixed = self._convolve_rows(
                qkv,
                state=state,
                rows=rows,
                cu_seqlens=cu_seqlens,
                decode=decode,
            )
            output = self._chunk_rows(
                mixed,
                g=g,
                beta=beta,
                state=state,
                rows=rows,
                cu_seqlens=cu_seqlens,
                chunks=None,
            )
            return self.proj_out(self._gated(self, output, z).reshape(tokens, -1))
        mixed = self.paged_delta.convolve(
            qkv,
            conv=state.conv,
            weight=self.conv1d.weight,
            slots=rows,
            bounds=cu_seqlens,
        )
        # A decoding row has one token, so the rest start at token ``decoded``.
        decoded = tokens if max_seqlen_q == 1 else decode_rows
        outputs: list[Tensor] = []
        if decoded:
            outputs.append(
                self.paged_delta.step(
                    mixed[:decoded],
                    recurrent=state.recurrent,
                    g=g[:decoded],
                    beta=beta[:decoded],
                    slots=rows[:decoded],
                ),
            )
        if decoded < tokens:
            if prompts is None:
                raise TypeError("A state pool needs its prompts' chunks.")
            bounds, chunks = prompts
            outputs.append(
                self._chunk_rows(
                    mixed[decoded:],
                    g=g[decoded:],
                    beta=beta[decoded:],
                    state=state,
                    rows=rows[decoded:],
                    cu_seqlens=bounds,
                    chunks=chunks,
                ),
            )
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return self.proj_out(self._gated(self, output, z).reshape(tokens, -1))

    def _chunk_rows(
        self,
        mixed: Tensor,
        *,
        g: Tensor,
        beta: Tensor,
        state: PagedDeltaState,
        rows: Tensor,
        cu_seqlens: Tensor,
        chunks: Tensor | None,
    ) -> Tensor:
        """Run convolved rows on from their slots ``rows``; return ``[T, H_v, D_v]``."""
        tokens = mixed.shape[0]
        key_width = self.num_heads_k * self.channels_k_head
        value_width = self.num_heads_v * self.channels_v_head
        query, key, value = mixed.split([key_width, key_width, value_width], dim=1)
        # Not repeated for the value heads each serves: fla shares them itself, which
        # on an H200 took 1,642 us a layer at 4 prompts of 4,096, against 2,019.
        query, key = (
            t.reshape(1, tokens, self.num_heads_k, self.channels_k_head)
            for t in (query, key)
        )
        value = value.reshape(1, tokens, self.num_heads_v, self.channels_v_head)
        initial = state.recurrent[rows]
        if mixed.is_cuda:
            # Fla runs one sequence faster as a batch of one than between bounds.
            alone = rows.shape[0] == 1
            output, final = chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g[None],
                beta=beta[None],
                initial_state=initial,
                output_final_state=True,
                cu_seqlens=None if alone else cast(torch.LongTensor, cu_seqlens),
                chunk_indices=None if alone else cast(torch.LongTensor, chunks),
                use_qk_l2norm_in_kernel=True,
            )
        else:
            output, final = _delta_rows(
                query,
                key,
                value,
                g=g[None],
                beta=beta[None],
                initial=initial,
                cu_seqlens=cu_seqlens,
                decode=tokens == rows.shape[0],
            )
        if final is None:
            raise ValueError("Delta kernel returned no cache state.")
        state.recurrent.index_copy_(0, rows, final)
        return output.reshape(tokens, self.num_heads_v, self.channels_v_head)

    def _convolve_rows(
        self,
        qkv: Tensor,
        *,
        state: PagedDeltaState,
        rows: Tensor,
        cu_seqlens: Tensor,
        decode: bool,
    ) -> Tensor:
        """Convolve host rows ``[T, C]`` after their slots' histories, then SiLU."""
        history = state.conv.shape[-1]
        # Rows of one token step as one batch: a captured graph may not read bounds.
        batches = (
            [(rows, qkv[:, :, None])]
            if decode
            else [
                (rows[row : row + 1], qkv[start:end].T[None])
                for row, (start, end) in enumerate(
                    itertools.pairwise(cast(Sequence[int], cu_seqlens.tolist())),
                )
            ]
        )
        outputs: list[Tensor] = []
        for slots, tokens in batches:
            inputs = torch.cat((state.conv[slots].to(qkv.dtype), tokens), dim=-1)
            mixed = functional.conv1d(
                inputs.to(self.conv1d.weight.dtype),
                weight=self.conv1d.weight,
                groups=inputs.shape[1],
            )
            outputs.append(functional.silu(mixed).movedim(1, -1).flatten(0, 1))
            state.conv[slots] = inputs[..., inputs.shape[-1] - history :].to(
                state.conv.dtype,
            )
        return torch.cat(outputs).to(qkv.dtype)

    def _forward(
        self,
        x: Tensor,
        *,
        cache: dict[str, Tensor] | None,
        attention_mask: Tensor | None,
        cu_seqlens: Tensor | None,
    ) -> Tensor:
        """Run the layer over x, as one sequence per row or as ``cu_seqlens``' rows."""
        shape = x.shape
        sequence = shape[-2]
        x = x.reshape(-1, sequence, shape[-1])
        if attention_mask is not None:
            mask = attention_mask[..., -sequence:].reshape(*x.shape[:-1], 1)
            x = (x * mask).to(x.dtype)
        batch = x.shape[0]
        qkv, z, b, a = self._inputs(x)
        qkv = qkv.transpose(1, 2)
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
        beta, g = _rates(self, b, a)
        if cu_seqlens is None:
            output, state = self.delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=cache["recurrent_state"]
                if cache is not None and warm
                else None,
                output_final_state=cache is not None,
            )
            if cache is not None:
                if state is None:
                    raise ValueError("Delta kernel returned no cache state.")
                cache["recurrent_state"] = state
        else:
            repeats = self.num_heads_v // self.num_heads_k
            output, _ = chunk_gated_delta_rule(
                query.repeat_interleave(repeats, dim=-2),
                key.repeat_interleave(repeats, dim=-2),
                value,
                g=g,
                beta=beta,
                cu_seqlens=cast(torch.LongTensor, cu_seqlens.long()),
                use_qk_l2norm_in_kernel=True,
            )
        output = _gated(self, output, z)
        return self.proj_out(output.reshape(batch, sequence, value_width)).reshape(
            shape,
        )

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
            padding=padding,
            groups=qkv.shape[-2],
        )
        if padding:
            output = output[..., : qkv.shape[-1]]
        decode = warm and sequence == 1
        if decode:
            # Slice before SiLU: its CPU kernel rounds the extra context differently.
            output = output[..., -sequence:]
        output = functional.silu(output)
        # Only where the reference drops its cached context: a slice's backward
        # hands SiLU a contiguous gradient, which it rounds differently.
        if cache is not None and not decode:
            output = output[..., -sequence:]
        return output.to(qkv.dtype)


def _rates(net: GatedDeltaNet, b: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
    """Return each token's write strengths and float32 log-decays."""
    return b.sigmoid(), -net.A_log.float().exp() * functional.softplus(
        a.float() + net.dt_bias,
    )


def _gated(net: GatedDeltaNet, output: Tensor, z: Tensor) -> Tensor:
    """Normalize each value head and apply the output gate ``z``."""
    output = output.reshape(-1, net.channels_v_head)
    z = z.reshape(-1, net.channels_v_head)
    return net.norm(output, gate=z)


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


# Priml's kernels take one sequence per row; a decode's one-token rows step as one
# batch.
def _delta_rows(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    g: Tensor,
    beta: Tensor,
    initial: Tensor,
    cu_seqlens: Tensor,
    decode: bool,
) -> tuple[Tensor, Tensor | None]:
    """Run each packed row of ``[1, T, ...]`` from its own initial state."""
    repeats = value.shape[2] // query.shape[2]
    query, key = (t.repeat_interleave(repeats, dim=2) for t in (query, key))
    if decode:
        return gated_delta_rule.recurrent_gated_delta_rule(
            query=query.movedim(1, 0),
            key=key.movedim(1, 0),
            value=value.movedim(1, 0),
            g=g.movedim(1, 0),
            beta=beta.movedim(1, 0),
            initial_state=initial,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    outputs: list[Tensor] = []
    finals: list[Tensor] = []
    bounds = cast(Sequence[int], cu_seqlens.tolist())
    for row, (start, end) in enumerate(itertools.pairwise(bounds)):
        output, final = gated_delta_rule.chunk_gated_delta_rule(
            query=query[:, start:end],
            key=key[:, start:end],
            value=value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=initial[row : row + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        outputs.append(output)
        if final is not None:
            finals.append(final)
    return torch.cat(outputs, dim=1), (
        torch.cat(finals) if len(finals) == len(outputs) else None
    )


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
        k.new_empty((*v.shape[:-1], FLA_CHUNK)),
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
    """Count the eight products of each chunk, padding included."""
    del k_shape, g_shape, beta_shape, kwargs
    batch, length, heads, width_v = v_shape
    width_k = q_shape[-1]
    chunks = -(-length // FLA_CHUNK)
    per_chunk = (
        3 * FLA_CHUNK * FLA_CHUNK * width_k
        + 2 * FLA_CHUNK * FLA_CHUNK * width_v
        + 3 * FLA_CHUNK * width_k * width_v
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
