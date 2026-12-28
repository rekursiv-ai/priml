"""FlashAttention backends for ``Sdpa``: FA4, and a Triton decode over pages.

``Sdpa`` (``kernel.py``) is the one attention kernel; it calls ``attention`` and
``paged_attention`` here where ``capability`` says FA4 runs and the call is one
they express: causal, without a mask or dropout. ``unmasked_attention`` attends every
key. Each takes the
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
importing this module needs nothing. A paged decode on SM90 and SM120 runs
``paged_decode_kernel``'s Triton kernel, faster there than FA4, torch's FA2 and
flash-attn 2's own paged decode at every batch measured; flash-attn 2 would also
have to be built against each torch.

FA4 trains on SM90 and SM100. On SM120 and SM121 its forward is right and its
key and value gradients are not; ``trains`` says which, and a forward that
would record gradients there is refused.
"""
# No ``from __future__ import annotations``: ``torch.library.custom_op`` infers
# each op's schema from its annotations, which that import would make strings.

from collections.abc import Callable
from typing import Final, Protocol, runtime_checkable

import functools
import importlib
import math

from torch import Tensor
from torch.utils.flop_counter import register_flop_formula

import torch

from priml.model.attention.paged_decode_kernel import PagedDecode


_TRAINING_CAPABILITIES: Final = frozenset({(9, 0), (10, 0)})
"""Devices where FA4's forward and every gradient match masked SDPA."""

_FORWARD_CAPABILITIES: Final = frozenset({(12, 0), (12, 1)})
"""Devices where FA4's forward and query gradients match masked SDPA while its key
and value gradients do not."""

_TRITON_DECODE_CAPABILITIES: Final = frozenset({(9, 0), (12, 0), (12, 1)})
"""Devices where ``PagedDecode`` beat FA4 at every decode batch measured (H200,
RTX 5090); SM100 is unmeasured."""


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
            True,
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
        True,
    )
    return out.view(q.shape), lse


def unmasked_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Attend every key with FA4.

    Args:
      q: Queries ``[B, S, H, D]``.
      k: Keys ``[B, S_kv, H, D]``.
      v: Values, shaped like ``k``.

    Returns:
      out: ``[B, S, H, D]``.

    """
    out, _ = _flash4_forward(q, k, v, None, 0, -1, None, False)
    return out


def segment_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    seqused_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> Tensor:
    """Attend packed queries to the leading keys of their own segment, with FA4.

    Args:
      q: Queries ``[N, H, D]``, one segment's after another's.
      k: Keys ``[N_kv, H, D]``, in as many segments.
      v: Values, shaped like ``k``.
      cu_seqlens_q: Int32 boundaries ``[B + 1]`` of the queries' segments.
      cu_seqlens_k: Those of the keys'.
      seqused_k: Int32 ``[B]`` leading keys of each segment to attend to.
      max_seqlen_q: Most queries one segment has.
      max_seqlen_k: Most keys.

    Returns:
      out: ``[N, H, D]``, without gradients.

    """
    with torch.no_grad():
        out, _ = _interface().flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=None,
            causal=False,
            window_size=(None, None),
            return_lse=False,
        )
    return out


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
    decode: PagedDecode,
    decode_rows: int = 0,
) -> Tensor:
    """Attend each sequence's pages causally, through FA4 or the Triton decode.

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
      decode: The Triton decode.
      decode_rows: Leading sequences with one query each. Beside sequences with
        more, they decode in Triton too, and FA4 attends only the rest: FA4
        splits no sequence's keys, so a step's long decodes held it up.

    Returns:
      out: ``[..., S, H, D]``.

    """
    flat = q.reshape(-1, *q.shape[-2:])
    bound = flat.shape[0] if max_seqlen_q == -1 else max_seqlen_q
    decoded = bound == 1 or decode_rows > 0
    if (
        decoded
        and torch.cuda.get_device_capability(q.device) in _TRITON_DECODE_CAPABILITIES
    ):
        if bound == 1:
            out = decode(
                flat,
                k,
                v,
                seqused_k=seqused_k,
                page_table=page_table,
                window=window,
                scale=scale,
            )
        else:
            # Each decode is one query, so the prefill rows start at query
            # ``decode_rows``.
            out = torch.cat(
                (
                    decode(
                        flat[:decode_rows],
                        k,
                        v,
                        seqused_k=seqused_k[:decode_rows],
                        page_table=page_table[:decode_rows],
                        window=window,
                        scale=scale,
                    ),
                    _flash4_paged_forward(
                        flat[decode_rows:],
                        k,
                        v,
                        cu_seqlens[decode_rows:] - decode_rows,
                        seqused_k[decode_rows:],
                        page_table[decode_rows:],
                        bound,
                        window,
                        scale,
                    ),
                ),
            )
    else:
        out = _flash4_paged_forward(
            flat,
            k,
            v,
            cu_seqlens,
            seqused_k,
            page_table,
            bound,
            window,
            scale,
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
    causal: bool,
) -> tuple[Tensor, Tensor]:
    """Run FA4's forward on ``[B, S, H, D]``, or ``[N, H, D]`` with segments."""
    interface = _interface()
    window_size = (None, None) if window < 0 else (window, 0)
    if cu_seqlens is None:
        out, lse = interface.flash_attn_func(
            q,
            k,
            v,
            softmax_scale=scale,
            causal=causal,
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
            causal=causal,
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
    causal: bool,
) -> tuple[Tensor, Tensor]:
    del k, v, max_seqlen, window, scale, causal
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
    del kwargs
    window = args[0]
    assert isinstance(window, int)
    length = k_shape[-3] if cu_seqlens_shape is None else max_seqlen
    keys = length if window < 0 else min(window + 1, length)
    return 2 * math.prod(q_shape[:-1]) * keys * (q_shape[-1] + v_shape[-1])


@torch.library.custom_op("priml::flash4_backward", mutates_args=())
def _flash4_backward(  # noqa: PLR0917 -- A custom op's schema is positional.
    saved: list[Tensor],
    grad_out: Tensor,
    max_seqlen: int,
    window: int,
    scale: float | None,
    causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run FA4's backward; ``saved`` is q, k, v, out, lse, then any segments."""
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
        causal=causal,
        window_size_left=None if window < 0 else window,
        window_size_right=0 if causal else None,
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
def _flash4_backward_fake(  # noqa: PLR0917 -- A custom op's schema is positional.
    saved: list[Tensor],
    grad_out: Tensor,
    max_seqlen: int,
    window: int,
    scale: float | None,
    causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    del grad_out, max_seqlen, window, scale, causal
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
    length = max_seqlen if segments else k_shape[-3]
    keys = length if window < 0 else min(window + 1, length)
    return 2 * math.prod(q_shape[:-1]) * keys * (3 * q_shape[-1] + 2 * v_shape[-1])


def _flash4_setup(
    ctx: "_Flash4Context",
    inputs: tuple[Tensor, Tensor, Tensor, Tensor | None, int, int, float | None, bool],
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
    q, k, v, cu_seqlens, ctx.max_seqlen, ctx.window, ctx.scale, ctx.causal = inputs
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
) -> tuple[Tensor, Tensor, Tensor, None, None, None, None, None]:
    # The lse leaves only as the detached max-logit bound, so it has no gradient.
    del grad_lse
    dq, dk, dv = _flash4_backward(
        list(ctx.saved_tensors),
        grad_out,
        ctx.max_seqlen,
        ctx.window,
        ctx.scale,
        ctx.causal,
    )
    return dq, dk, dv, None, None, None, None, None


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


class _Flash4Context(Protocol):
    max_seqlen: int
    window: int
    scale: float | None
    causal: bool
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
        window_size_right: int | None,
        cu_seqlens_q: Tensor | None,
        cu_seqlens_k: Tensor | None,
        max_seqlen_q: int | None,
        max_seqlen_k: int | None,
    ) -> tuple[Tensor, Tensor, Tensor]: ...
