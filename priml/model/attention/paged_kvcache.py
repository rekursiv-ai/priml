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

References:
  https://arxiv.org/abs/2309.06180
    Kwon et al., Efficient Memory Management for Large Language Model Serving
    with PagedAttention, SOSP 2023.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import inspect

from torch import Tensor, nn

import torch

from priml.model.attention.attention import Attention
from priml.model.attention.kvcache import cached_attentions


if TYPE_CHECKING:
    from priml.model.attention.kvcache import HasModules
    from priml.model.custom_types import DepthIndex


@dataclass(slots=True, kw_only=True)
class PageSlots:
    """Where the next forward writes each token's key and value, in every layer."""

    mapping: Tensor
    """``[T]`` int64 flat slot of each token, ``page * page_size + offset``."""


@dataclass(slots=True, kw_only=True)
class PagedKVCache:
    """One layer's keys and values in pages of a pool every sequence shares."""

    k: Tensor
    """Keys ``[num_pages, page_size, H_kv, D]``."""

    v: Tensor
    """Values, shaped like ``k``."""

    slots: PageSlots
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


def alloc_paged_layer_cache(
    model: HasModules,
    *,
    num_pages: int,
    page_size: int,
    slots: PageSlots,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[DepthIndex, PagedKVCache]:
    """Allocate a page pool for every cached attention in ``model``.

    Args:
      model: Module tree whose cached attentions are all ``Attention``.
      num_pages: Pages per layer.
      page_size: Tokens per page.
      slots: Where each forward writes; the caller sets it before each one.
      device: Pool device; None follows each attention's parameters.
      dtype: Pool dtype; None follows each attention's parameters.

    Returns:
      cache: One pool per attention, keyed by its full depth index.

    Raises:
      TypeError: A cached attention is not an ``Attention``, or its kernel
        reads no ``page_table``.

    """
    caches: dict[DepthIndex, PagedKVCache] = {}
    for key, module in cached_attentions(model):
        if not isinstance(module, Attention):
            raise TypeError(
                f"Only Attention keys fit a page pool; {type(module).__name__} "
                f"at {key} keeps another cache.",
            )
        kernel = module.attn_kernel
        # Every kernel takes the keyword bus, so one that never names the page
        # table would attend the pool as dense rows without complaint. A
        # module's own call signature is ``*args, **kwargs``; its forward's is not.
        call = kernel.forward if isinstance(kernel, nn.Module) else kernel
        if "page_table" not in inspect.signature(call).parameters:
            raise TypeError(
                f"{type(kernel).__name__} reads no page_table; give the Attention "
                f"at {key} a paged kernel such as Sdpa.",
            )
        weight = module.proj_qkv.weight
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
