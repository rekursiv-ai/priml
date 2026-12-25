"""Decode over a pool of delta states: one token a sequence, its slot updated in place.

``GatedDeltaNet`` runs every decode step of the paged sampler here. A program reads
its share of one sequence's slot, steps it by one token and writes it back, so no
state is copied out of the pool or into it: on an H200 those copies took 720 us of a
1,630 us layer at 223 sequences of Qwen3.8-27B, twice the delta rule itself.

The rule, ``_delta_step``, sees one head's state and no slot; the kernels around it
find the state. ``PagedDelta`` holds the launches' sizes. A head's programs repeat its
q and k work, so a wide block repeats less: on an H200, 64 values at 2 warps took 352
us at 223 rows of 48 heads, 16 at 1 warp 484, fla's own launch over gathered states
380. Triton is imported at first launch, so importing this module needs nothing.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, cast

from configgle import Fig
from torch import Tensor

import torch

from priml.triton_jit import jit_kernel, require_power_of_two


if TYPE_CHECKING:
    from triton import language

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")


class PagedDelta:
    """Convolve and step sequences in their slots, launched at a config's sizes."""

    class Config(Fig["PagedDelta"]):
        """Launch sizes, each a power of two; none changes what is computed."""

        block: int = 64
        """Most values of a head one program steps; a narrower head takes one program."""

        num_warps: int = 2
        """Warps of a program that steps a head."""

        conv_block: int = 256
        """Channels one program convolves."""

        conv_block_tokens: int = 16
        """Tokens one program convolves in a step that holds a prompt; a decode's
        programs each take one row's one token."""

        conv_num_warps: int = 1
        """Warps of a program that convolves one token, or moves a slot's history."""

        conv_num_warps_prompt: int = 4
        """Warps of a program that convolves ``conv_block_tokens`` tokens."""

    def __init__(self, config: Config) -> None:
        require_power_of_two(
            block=config.block,
            num_warps=config.num_warps,
            conv_block=config.conv_block,
            conv_block_tokens=config.conv_block_tokens,
            conv_num_warps=config.conv_num_warps,
            conv_num_warps_prompt=config.conv_num_warps_prompt,
        )
        self.config = config

    def convolve(
        self,
        x: Tensor,
        *,
        conv: Tensor,
        weight: Tensor,
        slots: Tensor,
        bounds: Tensor,
    ) -> Tensor:
        """Convolve each sequence's tokens after its slot's history, then SiLU.

        Args:
          x: ``[T, C]``, every sequence's tokens end to end; its rows may lie apart.
          conv: Pool ``[S, C, K - 1]`` of each slot's last inputs, updated in place.
          weight: Depthwise taps ``[C, 1, K]``, the token's own last.
          slots: Int64 ``[B]`` slot of each sequence, no two the same but where the
            output is unused.
          bounds: Int32 ``[B + 1]``; sequence ``b`` has tokens
            ``bounds[b]:bounds[b + 1]``, at least one.

        Returns:
          out: ``[T, C]`` in x's dtype.

        """
        return _convolve_slots(
            x,
            conv,
            weight,
            slots,
            bounds,
            block=self.config.conv_block,
            block_tokens=self.config.conv_block_tokens,
            num_warps=self.config.conv_num_warps,
            num_warps_prompt=self.config.conv_num_warps_prompt,
        )

    def step(
        self,
        qkv: Tensor,
        *,
        recurrent: Tensor,
        g: Tensor,
        beta: Tensor,
        slots: Tensor,
    ) -> Tensor:
        """Step each sequence's slot by its one token under the gated delta rule.

        Args:
          qkv: ``[B, 2 H_k D_k + H_v D_v]``: queries, keys and values, unnormalized.
          recurrent: Pool ``[S, H_v, D_k, D_v]`` of float32 states, updated in place.
          g: Float32 log-decays ``[B, H_v]``.
          beta: Write strengths ``[B, H_v]``.
          slots: Int64 ``[B]`` slot of each sequence, no two the same but where the
            output is unused.

        Returns:
          out: ``[B, H_v, D_v]`` in qkv's dtype.

        """
        return _step_slots(
            qkv,
            recurrent,
            g,
            beta,
            slots,
            block=self.config.block,
            num_warps=self.config.num_warps,
        )


@torch.library.custom_op("priml::convolve_slots", mutates_args=("conv",))
def _convolve_slots(
    x: Tensor,
    conv: Tensor,
    weight: Tensor,
    slots: Tensor,
    bounds: Tensor,
    *,
    block: int,
    block_tokens: int,
    num_warps: int,
    num_warps_prompt: int,
) -> Tensor:
    """Convolve as ``PagedDelta.convolve`` does, at the sizes its ``Config`` names."""
    tokens, channels = x.shape
    rows, history = slots.shape[0], conv.shape[-1]
    out = x.new_empty((tokens, channels))
    grid_c = triton.cdiv(channels, block)
    # A decode's rows have one token each, so one program sees all of a row and
    # can move its history too.
    alone = tokens == rows
    row = (
        bounds
        if alone
        else torch.searchsorted(
            bounds[1:],
            torch.arange(tokens, dtype=bounds.dtype, device=x.device),
            right=True,
            out_int32=True,
        )
    )
    block_t = 1 if alone else block_tokens
    convolve, shift, _ = _kernels()
    convolve[(triton.cdiv(tokens, block_t), grid_c)](
        x,
        conv,
        weight,
        slots,
        bounds,
        row,
        out,
        tokens=tokens,
        stride=x.stride(0),
        channels=channels,
        history=history,
        block_t=block_t,
        block_c=block,
        alone=alone,
        num_warps=num_warps if alone else num_warps_prompt,
    )
    if history and not alone:
        # After every token has read the old history.
        shift[(rows, grid_c)](
            x,
            conv,
            slots,
            bounds,
            stride=x.stride(0),
            channels=channels,
            history=history,
            block_c=block,
            num_warps=num_warps,
        )
    return out


@_convolve_slots.register_fake
def _convolve_slots_fake(
    x: Tensor,
    conv: Tensor,
    weight: Tensor,
    slots: Tensor,
    bounds: Tensor,
    *,
    block: int,
    block_tokens: int,
    num_warps: int,
    num_warps_prompt: int,
) -> Tensor:
    del conv, weight, slots, bounds
    del block, block_tokens, num_warps, num_warps_prompt
    return x.new_empty(x.shape)


@torch.library.custom_op("priml::step_slots", mutates_args=("recurrent",))
def _step_slots(
    qkv: Tensor,
    recurrent: Tensor,
    g: Tensor,
    beta: Tensor,
    slots: Tensor,
    *,
    block: int,
    num_warps: int,
) -> Tensor:
    """Step as ``PagedDelta.step`` does, at the sizes its ``Config`` names."""
    rows = qkv.shape[0]
    _, heads_v, dim_k, dim_v = recurrent.shape
    out = qkv.new_empty((rows, heads_v, dim_v))
    block_v = min(block, triton.next_power_of_2(dim_v))
    _kernels()[2][(rows * heads_v * triton.cdiv(dim_v, block_v),)](
        qkv,
        recurrent,
        g,
        beta,
        slots,
        out,
        logit_scale=cast(float, dim_k**-0.5),
        heads_k=(qkv.shape[1] - heads_v * dim_v) // (2 * dim_k),
        heads_v=heads_v,
        dim_k=dim_k,
        dim_v=dim_v,
        block_k=triton.next_power_of_2(dim_k),
        block_v=block_v,
        num_warps=num_warps,
    )
    return out


@_step_slots.register_fake
def _step_slots_fake(
    qkv: Tensor,
    recurrent: Tensor,
    g: Tensor,
    beta: Tensor,
    slots: Tensor,
    *,
    block: int,
    num_warps: int,
) -> Tensor:
    del g, beta, slots, block, num_warps
    _, heads_v, _, dim_v = recurrent.shape
    return qkv.new_empty((qkv.shape[0], heads_v, dim_v))


@cache
def _kernels() -> tuple[
    triton.JITFunction[..., object],
    triton.JITFunction[..., object],
    triton.JITFunction[..., object],
]:
    """Jit the kernels once, on first use; importing needs no Triton."""
    return (
        jit_kernel(_convolve_triton),
        jit_kernel(_shift_triton),
        jit_kernel(_step_triton, _delta_step=jit_kernel(_delta_step)),
    )


# ``alone`` promises one token a row and a program: its row is its own index, and its
# history moves up by one here.
def _convolve_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    x_ptr: language.tensor,
    conv_ptr: language.tensor,
    weight_ptr: language.tensor,
    slot_ptr: language.tensor,
    bound_ptr: language.tensor,
    row_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    tokens: int,
    stride: int,
    channels: language.constexpr,
    history: language.constexpr,
    block_t: language.constexpr,
    block_c: language.constexpr,
    alone: language.constexpr,
) -> None:
    """Convolve one block of tokens and channels, each token's row found in ``row``."""
    t = language.program_id(0) * block_t + language.arange(0, block_t)
    c = language.program_id(1) * block_c + language.arange(0, block_c)
    held_t = t < tokens
    held_c = c < channels
    row = t if alone else language.load(row_ptr + t, mask=held_t, other=0)
    first = language.load(bound_ptr + row, mask=held_t, other=0)
    slot = language.load(slot_ptr + row, mask=held_t, other=0)
    past = conv_ptr + (slot[:, None] * channels + c[None, :]) * history
    total = language.zeros((block_t, block_c), dtype=language.float32)
    for tap in language.static_range(history + 1):
        source = t - history + tap
        inside = source >= first
        value = language.load(
            x_ptr + source.to(language.int64)[:, None] * stride + c[None, :],
            mask=(held_t & inside)[:, None] & held_c[None, :],
            other=0.0,
        ).to(language.float32)
        if tap < history:
            value += language.load(
                past + (history + source - first)[:, None],
                mask=(held_t & (source < first))[:, None] & held_c[None, :],
                other=0.0,
            ).to(language.float32)
        if alone and tap > 0:
            language.store(past + tap - 1, value, mask=held_c[None, :])
        weight = language.load(
            weight_ptr + c * (history + 1) + tap,
            mask=held_c,
            other=0.0,
        )
        total += weight.to(language.float32)[None, :] * value
    language.store(
        out_ptr + t.to(language.int64)[:, None] * channels + c[None, :],
        total * language.sigmoid(total),
        mask=held_t[:, None] & held_c[None, :],
    )


def _shift_triton(
    x_ptr: language.tensor,
    conv_ptr: language.tensor,
    slot_ptr: language.tensor,
    bound_ptr: language.tensor,
    *,
    stride: int,
    channels: language.constexpr,
    history: language.constexpr,
    block_c: language.constexpr,
) -> None:
    """Keep one sequence's last ``history`` inputs, old ones where it has fewer tokens."""
    row = language.program_id(0)
    c = language.program_id(1) * block_c + language.arange(0, block_c)
    held = c < channels
    first = language.load(bound_ptr + row)
    end = language.load(bound_ptr + row + 1)
    past = conv_ptr + (language.load(slot_ptr + row) * channels + c) * history
    # Upward, so an old input is read before a newer one takes its place.
    for kept in language.static_range(history):
        source = end - history + kept
        new = language.load(
            x_ptr + source.to(language.int64) * stride + c,
            mask=held & (source >= first),
            other=0.0,
        )
        old = language.load(
            past + history + source - first,
            mask=held & (source < first),
            other=0.0,
        )
        language.store(
            past + kept,
            language.where(source >= first, new.to(old.dtype), old),
            mask=held,
        )


def _step_triton(  # noqa: PLR0917 -- A Triton launch passes its tensors positionally.
    qkv_ptr: language.tensor,
    state_ptr: language.tensor,
    g_ptr: language.tensor,
    beta_ptr: language.tensor,
    slot_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    logit_scale: float,
    heads_k: language.constexpr,
    heads_v: language.constexpr,
    dim_k: language.constexpr,
    dim_v: language.constexpr,
    block_k: language.constexpr,
    block_v: language.constexpr,
) -> None:
    """Step one block of values of one sequence's value head in its slot."""
    blocks = (dim_v + block_v - 1) // block_v
    head = language.program_id(0) // blocks
    row = head // heads_v
    head_v = head % heads_v
    i = language.arange(0, block_k)
    j = language.program_id(0) % blocks * block_v + language.arange(0, block_v)
    live_k = i < dim_k
    live_v = j < dim_v
    q_ptr = (
        qkv_ptr
        + row * (2 * heads_k * dim_k + heads_v * dim_v)
        + head_v // (heads_v // heads_k) * dim_k
    )
    v_ptr = (
        qkv_ptr
        + row * (2 * heads_k * dim_k + heads_v * dim_v)
        + 2 * heads_k * dim_k
        + head_v * dim_v
    )
    held = (
        state_ptr
        + (language.load(slot_ptr + row) * heads_v + head_v) * dim_k * dim_v
        + i[:, None] * dim_v
        + j[None, :]
    )
    state, out = _delta_step(
        language.load(held, mask=live_k[:, None] & live_v[None, :], other=0.0),
        language.load(q_ptr + i, mask=live_k, other=0.0).to(language.float32),
        language.load(q_ptr + heads_k * dim_k + i, mask=live_k, other=0.0).to(
            language.float32,
        ),
        language.load(v_ptr + j, mask=live_v, other=0.0).to(language.float32),
        g=language.load(g_ptr + head),
        beta=language.load(beta_ptr + head).to(language.float32),
        logit_scale=logit_scale,
    )
    language.store(held, state, mask=live_k[:, None] & live_v[None, :])
    language.store(out_ptr + head * dim_v + j, out, mask=live_v)


# The arithmetic, and its order, of fla's ``fused_recurrent_gated_delta_rule``, so a
# decode draws the same tokens through either.
def _delta_step(
    state: language.tensor,
    q: language.tensor,
    k: language.tensor,
    v: language.tensor,
    *,
    g: language.tensor,
    beta: language.tensor,
    logit_scale: float,
) -> tuple[language.tensor, language.tensor]:
    """Decay one head's ``[D_k, D_v]`` state, write its token's value, read its query."""
    q = q / language.sqrt(language.sum(q * q, 0) + 1e-6)
    k = k / language.sqrt(language.sum(k * k, 0) + 1e-6)
    q = q * logit_scale
    state = state * language.exp(g)
    v = beta * (v - language.sum(state * k[:, None], 0))
    state = state + k[:, None] * v[None, :]
    return state, language.sum(state * q[:, None], 0)
