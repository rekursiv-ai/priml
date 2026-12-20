"""FlashAttention backends for ``Sdpa``: FA4, and FA2 over pages.

``Sdpa`` (``kernel.py``) is the one attention kernel; it calls ``attention`` and
``paged_attention`` here where ``capability`` says FA4 runs and the call is one
they express: causal, without a mask or dropout. Both take the
``AttentionKernel`` layout, ``[..., S, num_heads, channels_head]``, and keys
and values may carry fewer heads than the queries, a divisor of theirs.

FA4's ``flash_attn_func`` and ``flash_attn_varlen_func`` are
``autograd.Function``s over its CuTe DSL, which Dynamo cannot trace: under
``torch.compile(fullgraph=True)`` they raise at the first step. Each direction
therefore runs as a torch custom op, which compile keeps as one opaque node,
and FA4's own backward entry point computes the gradients. That entry point,
``_flash_attn_bwd``, is private: the keywords this module passes it are those
of flash-attn-4 4.0.0b32, and a later release may rename one, which fails at
the first backward.

``flash-attn-4`` installs only on Linux, so it is imported at first use, and
importing this module needs nothing. A paged decode runs flash-attn 2's own
extension where it is installed, else torch's FA2 or FA4.

FA4 trains on SM90 and SM100. On SM120 and SM121 its forward is right and its
key and value gradients are not; ``trains`` says which, and a forward that
would record gradients there is refused.
"""
# No ``from __future__ import annotations``: ``torch.library.custom_op`` infers
# each op's schema from its annotations, which that import would make strings.

from collections.abc import Callable
from typing import Final, Protocol, cast, runtime_checkable

import functools
import importlib
import math

from torch import Tensor
from torch.utils.flop_counter import register_flop_formula

import torch


_TRAINING_CAPABILITIES: Final = frozenset({(9, 0), (10, 0)})
"""Devices where FA4's forward and every gradient match masked SDPA."""

_FORWARD_CAPABILITIES: Final = frozenset({(12, 0), (12, 1)})
"""Devices where FA4's forward and query gradients match masked SDPA while its key
and value gradients do not."""


class Flash4UnavailableError(RuntimeError):
    """Raised when FlashAttention 4 cannot run on this device."""


# ``Sdpa`` asks every call, inside compiled forwards; traced, the import below breaks
# the graph, and a CUDA-graphed step then fails to capture.
@torch.compiler.assume_constant_result
def capability(device: torch.device) -> tuple[int, int] | None:
    """Return the device's compute capability when FlashAttention 4 runs there.

    Args:
      device: Where the tensors live.

    Returns:
      capability: ``(major, minor)`` on a CUDA device FA4 supports, with FA4
        installed; None anywhere else.

    """
    # A traced placement check runs fake CUDA tensors without a CUDA context.
    if device.type != "cuda" or not torch.cuda.is_initialized():
        return None
    found = torch.cuda.get_device_capability(device)
    if found not in _TRAINING_CAPABILITIES | _FORWARD_CAPABILITIES:
        return None
    try:
        _interface()
    except Flash4UnavailableError:
        return None
    return found


def trains(found: tuple[int, int]) -> bool:
    """Return whether FA4's gradients are right on a device of capability ``found``."""
    return found in _TRAINING_CAPABILITIES


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens: Tensor | None,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor]:
    """Attend causally with FA4, over rows or within packed segments.

    Args:
      q: Queries ``[..., S, H, D]``.
      k: Keys ``[..., S, H_kv, D]``; ``H_kv`` divides ``H``.
      v: Values, shaped like ``k``.
      cu_seqlens: Int32 segment boundaries of the flattened leading and ``S``
        axes, none crossing a row; None attends each row whole.
      window: Previous keys each query reaches, plus itself; -1 for all.
      scale: Logit scale; None is ``D**-0.5``.

    Returns:
      out: ``[..., S, H, D]``.
      lse: Each query's log-normalizer, float32.

    """
    length = q.shape[-3]
    if cu_seqlens is None:
        rows = (-1, *q.shape[-3:])
        out, lse = _flash4_forward(
            q.reshape(rows),
            k.reshape(-1, *k.shape[-3:]),
            v.reshape(-1, *v.shape[-3:]),
            None,
            0,
            -1 if window >= length else window,
            scale,
        )
        return out.view(q.shape), lse
    # No segment crosses a row, so ``length`` bounds them all and no device sync
    # measures the longest.
    out, lse = _flash4_forward(
        q.reshape(-1, *q.shape[-2:]),
        k.reshape(-1, *k.shape[-2:]),
        v.reshape(-1, *v.shape[-2:]),
        cu_seqlens,
        length,
        -1 if window >= length else window,
        scale,
    )
    return out.view(q.shape), lse


def paged_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    max_seqlen_q: int,
    window: int,
    scale: float | None,
) -> Tensor:
    """Attend each sequence's pages causally, through FA4 or torch's FA2.

    Args:
      q: Queries ``[..., S, H, D]``, flattened to tokens.
      k: Key pool ``[N, page_size, H_kv, D]``.
      v: Value pool, shaped like ``k``.
      cu_seqlens: Int32 boundaries of each sequence's queries.
      seqused_k: Int32 ``[B]`` keys each sequence holds.
      page_table: Int32 ``[B, P]`` pages of each sequence, in order.
      max_seqlen_q: Most queries one sequence has; -1 bounds it by every query.
        FA4 sizes its grid by it, so a decode step passes 1.
      window: Previous keys each query reaches, plus itself; -1 for all.
      scale: Logit scale; None is ``D**-0.5``.

    Returns:
      out: ``[..., S, H, D]``.

    """
    flat = q.reshape(-1, *q.shape[-2:])
    bound = flat.shape[0] if max_seqlen_q == -1 else max_seqlen_q
    # flash-attn 2's own decode, nano-vllm's, needs no copy of the queries or the
    # output: 1-3% faster than torch's FA2 at 256-1,024 sequences (RTX 5090).
    if bound == 1 and k.shape[1] % 256 == 0 and _flash2_extension() is not None:
        return _flash2_decode(flat, k, v, seqused_k, page_table, window, scale).view(
            q.shape,
        )
    args = (flat, k, v, cu_seqlens, seqused_k, page_table, bound, window, scale)
    splits = _flash2_splits(flat, k, page_table, bound)
    out = (
        _flash4_paged_forward(*args)
        if splits is None
        else _flash2_paged_forward(*args, num_splits=splits)
    )
    return out.view(q.shape)


@torch.library.custom_op("priml::flash4_forward", mutates_args=())
def _flash4_forward(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor | None,
    max_seqlen: int,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor]:
    """Run FA4's causal forward on ``[B, S, H, D]``, or ``[N, H, D]`` with segments."""
    interface = _interface()
    window_size = (None, None) if window < 0 else (window, 0)
    if cu_seqlens is None:
        out, lse = interface.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            return_lse=True,
        )
    else:
        out, lse = interface.flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=scale,
            causal=True,
            window_size=window_size,
            return_lse=True,
        )
    if lse is None:
        raise ValueError("FA4 returns lse when return_lse is set.")
    return out, lse


@_flash4_forward.register_fake
def _flash4_forward_fake(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor | None,
    max_seqlen: int,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor]:
    del k, v, max_seqlen, window, scale
    if cu_seqlens is not None and cu_seqlens.device != q.device:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least "
            f"two devices, {q.device} and {cu_seqlens.device}!",
        )
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    # FA4's lse is ``[B, H, S]`` over rows and ``[H, N]`` over segments.
    shape = (
        (q.shape[0], q.shape[2], q.shape[1]) if cu_seqlens is None else q.shape[1::-1]
    )
    return out, q.new_empty(shape, dtype=torch.float32)


# FA4 is opaque to fake tensors, so a traced cost reads its products from here.
# Segments are bounded as if each were ``max_seqlen`` long.
@register_flop_formula(torch.ops.priml.flash4_forward)
def _flash4_forward_flops(
    q_shape: torch.Size,
    k_shape: torch.Size,
    v_shape: torch.Size,
    cu_seqlens_shape: torch.Size | None,
    max_seqlen: int,
    *args: object,
    **kwargs: object,
) -> int:
    """Count ``QK^T`` and ``PV`` over the keys each query reaches, causal or not."""
    del k_shape, kwargs
    window = args[0]
    assert isinstance(window, int)
    length = q_shape[-3] if cu_seqlens_shape is None else max_seqlen
    keys = length if window < 0 else min(window + 1, length)
    return 2 * math.prod(q_shape[:-1]) * keys * (q_shape[-1] + v_shape[-1])


@torch.library.custom_op("priml::flash4_backward", mutates_args=())
def _flash4_backward(
    saved: list[Tensor],
    grad_out: Tensor,
    max_seqlen: int,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run FA4's causal backward; ``saved`` is q, k, v, out, lse, then any segments."""
    q, k, v, out, lse, *segments = saved
    cu_seqlens = segments[0] if segments else None
    dq, dk, dv = _interface()._flash_attn_bwd(  # noqa: SLF001 -- FA4 exposes its backward only through this entry point.
        q,
        k,
        v,
        out,
        grad_out,
        lse,
        softmax_scale=scale,
        causal=True,
        window_size_left=None if window < 0 else window,
        window_size_right=0,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=None if cu_seqlens is None else max_seqlen,
        max_seqlen_k=None if cu_seqlens is None else max_seqlen,
    )
    # FA4 normalizes some input layouts before allocating the gradients, so
    # their strides can differ from the inputs'; the fake declares contiguous
    # ones, and a compiled graph trusts the declaration.
    return dq.contiguous(), dk.contiguous(), dv.contiguous()


@_flash4_backward.register_fake
def _flash4_backward_fake(
    saved: list[Tensor],
    grad_out: Tensor,
    max_seqlen: int,
    window: int,
    scale: float | None,
) -> tuple[Tensor, Tensor, Tensor]:
    del grad_out, max_seqlen, window, scale
    q, k, v = saved[:3]
    return (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
        torch.empty_like(v, memory_format=torch.contiguous_format),
    )


@register_flop_formula(torch.ops.priml.flash4_backward)
def _flash4_backward_flops(
    saved_shapes: list[torch.Size],
    grad_out_shape: torch.Size,
    max_seqlen: int,
    window: int,
    *args: object,
    **kwargs: object,
) -> int:
    """Count torch's five backward products: ``QK^T`` again, ``dP``, ``dV``, ``dQ``, ``dK``."""
    del grad_out_shape, args, kwargs
    q_shape, k_shape, v_shape, _, _, *segments = saved_shapes
    del k_shape
    length = max_seqlen if segments else q_shape[-3]
    keys = length if window < 0 else min(window + 1, length)
    return 2 * math.prod(q_shape[:-1]) * keys * (3 * q_shape[-1] + 2 * v_shape[-1])


def _flash4_setup(
    ctx: "_Flash4Context",
    inputs: tuple[Tensor, Tensor, Tensor, Tensor | None, int, int, float | None],
    output: tuple[Tensor, Tensor],
) -> None:
    # Autograd calls this only for a forward that records gradients, so an
    # inference forward on SM120 runs and a training one stops before its step.
    found = torch.cuda.get_device_capability()
    if found not in _TRAINING_CAPABILITIES:
        raise Flash4UnavailableError(
            "FlashAttention 4's key and value gradients are wrong on "
            f"SM{found[0]}{found[1]}; it runs there without gradients "
            "only, and Sdpa sends a forward that records them to SDPA.",
        )
    q, k, v, cu_seqlens, ctx.max_seqlen, ctx.window, ctx.scale = inputs
    segments = () if cu_seqlens is None else (cu_seqlens,)
    ctx.save_for_backward(q, k, v, *output, *segments)


def _register_flash4_autograd[FunctionT: Callable[..., object]](
    function: FunctionT,
) -> FunctionT:
    _flash4_forward.register_autograd(function, setup_context=_flash4_setup)
    return function


@_register_flash4_autograd
def _flash4_grad(
    ctx: "_Flash4Context",
    grad_out: Tensor,
    grad_lse: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, None, None, None, None]:
    # The lse leaves only as the detached max-logit bound, so it has no gradient.
    del grad_lse
    dq, dk, dv = _flash4_backward(
        list(ctx.saved_tensors),
        grad_out,
        ctx.max_seqlen,
        ctx.window,
        ctx.scale,
    )
    return dq, dk, dv, None, None, None, None


# Forward-only: no autograd is registered, so gradients through a page pool fail.
@torch.library.custom_op("priml::flash4_paged_forward", mutates_args=())
def _flash4_paged_forward(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    max_seqlen_q: int,
    window: int,
    scale: float | None,
) -> Tensor:
    """Run FA4's causal forward of ``[T, H, D]`` queries over a page pool."""
    out, _ = _interface().flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=scale,
        causal=True,
        window_size=(None, None) if window < 0 else (window, 0),
        return_lse=False,
    )
    return out


@_flash4_paged_forward.register_fake
def _flash4_paged_forward_fake(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    max_seqlen_q: int,
    window: int,
    scale: float | None,
) -> Tensor:
    del k, v, cu_seqlens_q, seqused_k, page_table, max_seqlen_q, window, scale
    return torch.empty_like(q, memory_format=torch.contiguous_format)


# FA4 on SM120 refuses ``num_splits > 1``: it runs one block per sequence and key head,
# each streaming every key alone. Below half the SMs busy, FA2 splitting a page per
# block wins at any key count (RTX 5090, 8 key heads, 8 sequences: 25 us against FA4's
# 34 at 200-1,100 keys, 40 against 66 at 1,000-2,048). FA2's own split count sizes
# splits by the table's width rather than the keys held, and loses there. From 16 blocks
# per SM FA2 wins again: 384 sequences of 600 keys take 559 us against FA4's 582, 512
# take 694 against 771; at 256 the winner turns on key count, so FA4 keeps it. FA2
# pages hold a multiple of 256 tokens.
def _flash2_splits(
    q: Tensor,
    k: Tensor,
    page_table: Tensor,
    max_seqlen_q: int,
) -> int | None:
    """Return FA2's key splits for a paged decode it runs faster than FA4; else None."""
    if max_seqlen_q != 1 or k.shape[1] % 256:
        return None
    if torch.cuda.get_device_capability(q.device) not in _FORWARD_CAPABILITIES:
        return None
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    blocks = q.shape[0] * k.shape[2]
    if 2 * blocks <= sms:
        return page_table.shape[1]
    return 0 if blocks >= 16 * sms else None


def _flash2_paged_forward(  # noqa: PLR0917 -- ``_flash4_paged_forward``'s arguments.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens_q: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    max_seqlen_q: int,
    window: int,
    scale: float | None,
    *,
    num_splits: int,
) -> Tensor:
    """Run torch's own FlashAttention 2 forward of ``[T, H, D]`` queries over pages."""
    out = cast(
        tuple[Tensor, ...],
        torch.ops.aten._flash_attention_forward(  # noqa: SLF001 -- torch's paged FA2 entry point.
            q,
            k,
            v,
            cu_seqlens_q,
            # Paged keys take their counts from seqused_k and their places from the
            # table, so any offsets serve; summing seqused_k here cost 3.5 us a call.
            cu_seqlens_q,
            max_seqlen_q,
            page_table.shape[1] * k.shape[1],
            0.0,
            True,
            False,
            scale=scale,
            window_size_left=None if window < 0 else window,
            window_size_right=None if window < 0 else 0,
            seqused_k=seqused_k,
            block_table=page_table,
            num_splits=num_splits,
        ),
    )
    return out[0]


# Forward-only, as ``_flash4_paged_forward`` is.
@torch.library.custom_op("priml::flash2_decode", mutates_args=())
def _flash2_decode(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    window: int,
    scale: float | None,
) -> Tensor:
    """Run flash-attn 2's paged decode of ``[B, H, D]`` queries, one per sequence."""
    extension = _flash2_extension()
    assert isinstance(extension, _Flash2Extension)
    out = extension.fwd_kvcache(
        q.unsqueeze(1),
        k,
        v,
        None,
        None,
        seqused_k,
        None,
        None,
        None,
        None,
        page_table,
        None,
        None,
        cast(float, q.shape[-1] ** -0.5) if scale is None else scale,
        True,
        window if window >= 0 else -1,
        0 if window >= 0 else -1,
        0.0,
        False,
        0,
    )[0]
    return out.squeeze(1)


@_flash2_decode.register_fake
def _flash2_decode_fake(  # noqa: PLR0917 -- A custom op's schema is positional.
    q: Tensor,
    k: Tensor,
    v: Tensor,
    seqused_k: Tensor,
    page_table: Tensor,
    window: int,
    scale: float | None,
) -> Tensor:
    del k, v, seqused_k, page_table, window, scale
    return torch.empty_like(q, memory_format=torch.contiguous_format)


# ``Sdpa`` asks every paged call, inside compiled forwards too.
@torch.compiler.assume_constant_result
@functools.cache
def _flash2_extension() -> "_Flash2Extension | None":
    """Import flash-attn 2's CUDA extension, nano-vllm's decode kernel; None without it."""
    try:
        module = importlib.import_module("flash_attn_2_cuda")
    except ImportError:
        return None
    if not isinstance(module, _Flash2Extension):  # pyrefly: ignore[unsafe-overlap] -- pyrefly reads a module's attributes as read-only and a protocol's members as read-write.
        raise TypeError("flash-attn 2's extension must provide fwd_kvcache.")
    return module


@functools.cache
def _interface() -> "_Flash4Interface":
    """Import FA4's CuTe interface and check its entry points."""
    try:
        module = importlib.import_module("flash_attn.cute.interface")
    except ImportError as error:
        raise Flash4UnavailableError(
            "FlashAttention 4 is not installed; install priml[cuda].",
        ) from error
    if not isinstance(module, _Flash4Interface):  # pyrefly: ignore[unsafe-overlap] -- pyrefly reads a module's attributes as read-only and a protocol's members as read-write.
        raise TypeError(
            "FA4 must provide flash_attn_func, flash_attn_varlen_func and "
            "_flash_attn_bwd.",
        )
    return module


@runtime_checkable
class _Flash2Extension(Protocol):
    def fwd_kvcache(self, *args: object) -> list[Tensor]: ...


class _Flash4Context(Protocol):
    max_seqlen: int
    window: int
    scale: float | None
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


@runtime_checkable
class _Flash4Interface(Protocol):
    def flash_attn_func(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        softmax_scale: float | None,
        causal: bool,
        window_size: tuple[int | None, int | None],
        return_lse: bool,
    ) -> tuple[Tensor, Tensor | None]: ...

    def flash_attn_varlen_func(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor | None = None,
        max_seqlen_q: int,
        max_seqlen_k: int | None = None,
        seqused_k: Tensor | None = None,
        page_table: Tensor | None = None,
        softmax_scale: float | None,
        causal: bool,
        window_size: tuple[int | None, int | None],
        return_lse: bool,
    ) -> tuple[Tensor, Tensor | None]: ...

    def _flash_attn_bwd(  # noqa: PLR0917 -- FA4's backward takes six positional tensors.
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        out: Tensor,
        grad_out: Tensor,
        lse: Tensor,
        /,
        *,
        softmax_scale: float | None,
        causal: bool,
        window_size_left: int | None,
        window_size_right: int,
        cu_seqlens_q: Tensor | None,
        cu_seqlens_k: Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
    ) -> tuple[Tensor, Tensor, Tensor]: ...
