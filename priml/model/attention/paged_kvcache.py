"""Paged key-value storage: one pool of fixed-size pages, shared by every sequence.

``KVCache`` keeps ``[B, H, max_seq, D]`` with one length for all rows, so every
row is padded to the longest and a finished row cannot give its memory back.
A ``PagedKVCache`` keeps a layer's keys and values in ``[num_pages, page_size,
H_kv, D]`` pages instead. Which pages a sequence owns, and how many of its keys
are live, is the caller's to say: the slots this forward writes arrive through
the ``PageSlots`` every layer shares, and the page table and key counts reach
the attention kernel on the keyword bus (``Sdpa``).

Like ``KVCache`` it is storage only: ``update`` writes and returns what the
kernel reads, here the whole pool.

A linear-attention layer keeps no keys: its state is one fixed-size tensor per
sequence, whatever its length. A ``PagedDeltaState`` keeps a pool of such slots,
and ``PageSlots.states`` says which slot each sequence of a forward owns.

References:
  https://arxiv.org/abs/2309.06180
    Kwon et al., Efficient Memory Management for Large Language Model Serving
    with PagedAttention, SOSP 2023.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

import inspect

from torch import Tensor, nn

import torch

from priml.model.attention.kvcache import cached_attentions


if TYPE_CHECKING:
    from priml.model.attention.kvcache import HasModules
    from priml.model.custom_types import DepthIndex


@dataclass(slots=True, kw_only=True)
class PageSlots:
    """Where the next forward writes each token's keys and each sequence's state."""

    mapping: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    """``[T]`` int64 flat slot of each token, ``page * page_size + offset``."""

    states: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.long))
    """``[B]`` int64 state slot of each sequence, for layers that keep one."""


@dataclass(slots=True, kw_only=True, frozen=True)
class PagedKVCache:
    """One layer's keys and values in pages of a pool every sequence shares."""

    k: Tensor = field(default_factory=lambda: torch.zeros(0, 0, 0, 0))
    """Keys ``[num_pages, page_size, H_kv, D]``."""

    v: Tensor = field(default_factory=lambda: torch.zeros(0, 0, 0, 0))
    """Values, shaped like ``k``."""

    slots: PageSlots = field(default_factory=PageSlots)
    """Where the current forward's tokens go; shared by every layer."""

    @classmethod
    def alloc(
        cls,
        *,
        num_pages: int,
        page_size: int,
        num_heads_kv: int,
        channels_head: int,
        slots: PageSlots,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PagedKVCache:
        """Allocate a zeroed pool of ``num_pages`` pages of ``page_size`` tokens.

        Args:
          num_pages: Pages in the pool.
          page_size: Tokens per page.
          num_heads_kv: Key and value heads.
          channels_head: Channels per head.
          slots: Where each forward writes; shared with the other layers.
          device: Pool device.
          dtype: Pool dtype; the keys written must match it.

        Returns:
          cache: The empty pool.

        """
        shape = (num_pages, page_size, num_heads_kv, channels_head)
        return cls(
            k=torch.zeros(shape, device=device, dtype=dtype),
            v=torch.zeros(shape, device=device, dtype=dtype),
            slots=slots,
        )

    def update(self, k: Tensor, v: Tensor, /) -> tuple[Tensor, Tensor]:
        """Write each token at its slot; return the pools.

        Args:
          k: Keys ``[H_kv, T, D]``, in the cache convention.
          v: Values, shaped like ``k``.

        Returns:
          k: The key pool ``[num_pages, H_kv, page_size, D]``, a view.
          v: The value pool, likewise.

        """
        mapping = self.slots.mapping
        for pool, new in ((self.k, k), (self.v, v)):
            pool.view(-1, *pool.shape[-2:]).index_copy_(0, mapping, new.movedim(-3, -2))
        return self.k.movedim(-3, -2), self.v.movedim(-3, -2)


@dataclass(slots=True, kw_only=True, frozen=True)
class PagedDeltaState:
    """One linear-attention layer's state, a slot per sequence of a pool."""

    conv: Tensor = field(default_factory=lambda: torch.zeros(0, 0, 0))
    """Each slot's last ``kernel_size - 1`` convolution inputs ``[S, C, K - 1]``."""

    recurrent: Tensor = field(
        default_factory=lambda: torch.zeros(0, 0, 0, 0, dtype=torch.float32),
    )
    """Each slot's float32 recurrent state ``[S, H_v, D_k, D_v]``."""

    slots: PageSlots = field(default_factory=PageSlots)
    """Which slot each sequence of the current forward owns; shared by every layer."""

    def reset(self, rows: Tensor) -> None:
        """Zero the slots ``rows``, for sequences that start from their first token."""
        self.conv.index_fill_(0, rows, 0)
        self.recurrent.index_fill_(0, rows, 0)


@runtime_checkable
class PagedStateful(Protocol):
    """A cached layer whose state is one slot per sequence."""

    def alloc_paged_state(
        self,
        *,
        num_states: int,
        slots: PageSlots,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> PagedDeltaState:
        """Allocate a zeroed pool of ``num_states`` slots."""
        ...


# No ``attn_kernel``: a runtime protocol cannot see an ``nn.Module`` submodule.
@runtime_checkable
class PagedAttention(Protocol):
    """A cached attention whose keys and values fit a page pool."""

    num_heads_kv: int
    channels_head: int


def alloc_paged_layer_cache(
    model: HasModules,
    *,
    num_pages: int,
    page_size: int,
    slots: PageSlots,
    num_states: int = 1,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[DepthIndex, PagedKVCache | PagedDeltaState]:
    """Allocate a page pool for every cached attention in ``model``.

    Args:
      model: Module tree of paged attentions and per-sequence state layers.
      num_pages: Pages per attention.
      page_size: Tokens per page.
      slots: Where each forward writes; the caller sets it before each one.
      num_states: State slots per state layer, the never-used slot 0 included.
      device: Pool device; None follows each layer's parameters.
      dtype: Pool dtype; None follows each layer's parameters.

    Returns:
      cache: One pool per layer, keyed by its full depth index.

    Raises:
      TypeError: A cached attention keeps neither pages nor state slots, or its
        kernel reads no ``page_table``.

    """
    caches: dict[DepthIndex, PagedKVCache | PagedDeltaState] = {}
    for key, module in cached_attentions(model):
        if isinstance(module, PagedStateful):
            caches[key] = module.alloc_paged_state(
                num_states=num_states,
                slots=slots,
                device=device,
                dtype=dtype,
            )
            continue
        if not isinstance(module, PagedAttention) or not isinstance(module, nn.Module):
            raise TypeError(
                f"Only attentions with key-value heads fit a page pool; "
                f"{type(module).__name__} at {key} keeps another cache.",
            )
        kernel = cast(Callable[..., object], module.attn_kernel)
        # Every kernel takes the keyword bus, so one that never names the page
        # table would attend the pool as dense rows without complaint. A
        # module's own call signature is ``*args, **kwargs``; its forward's is not.
        call = kernel.forward if isinstance(kernel, nn.Module) else kernel
        if "page_table" not in inspect.signature(call).parameters:
            raise TypeError(
                f"{type(kernel).__name__} reads no page_table; give the Attention "
                f"at {key} a paged kernel such as Sdpa.",
            )
        weight = next(module.parameters())
        caches[key] = PagedKVCache.alloc(
            num_pages=num_pages,
            page_size=page_size,
            num_heads_kv=module.num_heads_kv,
            channels_head=module.channels_head,
            slots=slots,
            device=weight.device if device is None else device,
            dtype=weight.dtype if dtype is None else dtype,
        )
    return caches
