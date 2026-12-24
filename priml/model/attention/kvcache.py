"""Static pre-allocated key-value cache for autoregressive generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, override

import itertools

from torch import Tensor, nn

import torch

from priml.model.custom_types import DepthIndex, HasDepthIndex, is_cached_attention


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from priml.model.custom_types import CachedAttention


class HasModules(Protocol):
    """A module tree, walked to find every cached attention."""

    def modules(self) -> Iterator[nn.Module]:
        """Yield every submodule, the root included."""
        ...


@dataclass(slots=True, kw_only=True)
class KVCache:
    """Static pre-allocated key-value cache for autoregressive generation.

    Pre-allocates tensors of shape [..., H, max_seq, D] and writes new
    KV pairs at an offset. Appends cost the number of incoming tokens; FIFO
    eviction copies the retained prefix when capacity is exceeded. A caller that
    must keep a prefix, or evict whole segments, calls ``evict`` before it writes.

    Eviction uses sliced copy (not torch.roll) for torch.compile compat.
    For maximum throughput, HuggingFace and vLLM use custom CUDA
    kernels (PagedAttention, etc.).
    """

    k: Tensor
    """Keys ``[..., H, max_seq, channels_head]``."""

    v: Tensor
    """Values ``[..., H, max_seq, channels_v_head]``."""

    length: int
    """Positions holding tokens, capped at ``max_seq`` by eviction."""

    seen: int
    """Tokens ever written; unlike ``length`` it grows past capacity, so RoPE
    keeps assigning absolute positions."""

    @classmethod
    def alloc(
        cls,
        *,
        batch: int | tuple[int, ...],
        num_heads: int,
        max_seq: int,
        channels_head: int,
        channels_v_head: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> KVCache:
        """Pre-allocate an empty cache.

        ``channels_v_head`` defaults to ``channels_head`` (symmetric K/V,
        standard MHA/GQA). MLA needs independent dims: it caches the
        compressed latent as K (``kv_lora_rank`` channels) and the rotary key
        as V (``qk_rope`` channels), both with one head.

        Args:
          batch: Batch size (int) or shape tuple for multi-batch dims.
          num_heads: Number of attention heads.
          max_seq: Maximum sequence length to allocate.
          channels_head: K/Q channels per head (key dimension).
          channels_v_head: V channels per head; defaults to channels_head.
          device: torch device or device string (CPU/CUDA).
          dtype: torch dtype (float32, bfloat16, etc).

        Returns:
          result: Empty KVCache with allocated tensors and length=0.

        """
        if isinstance(batch, int):
            batch = (batch,)
        v_dim = channels_head if channels_v_head is None else channels_v_head
        k_shape = (*batch, num_heads, max_seq, channels_head)
        v_shape = (*batch, num_heads, max_seq, v_dim)
        return cls(
            k=torch.zeros(k_shape, device=device, dtype=dtype),
            v=torch.zeros(v_shape, device=device, dtype=dtype),
            length=0,
            seen=0,
        )

    @property
    def max_seq(self) -> int:
        """Return the maximum number of cached positions."""
        return self.k.shape[-2]

    def freeze(self) -> KVCache:
        """Return a frozen shared-storage view (update becomes a no-op).

        The view shares the cache tensors and captures ``length`` and ``seen``
        at freeze time. Its tensors remain writable through either cache.

        Returns:
          frozen: Shared-storage KVCache view with captured progress metadata.

        """
        return _FrozenKVCache(k=self.k, v=self.v, length=self.length, seen=self.seen)

    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Write new KV pairs into the cache and return the valid slice.

        If the cache is full, shifts old entries out (FIFO) to make room.
        Uses sliced copy instead of torch.roll for torch.compile compat. A
        rejected update leaves the cache as it was.

        Args:
          k: New key tensor of shape [..., seq_len, channels_head].
          v: New value tensor of shape [..., seq_len, channels_v_head].

        Returns:
          k: Valid key-cache slice after the update.
          v: Valid value-cache slice after the update.

        Raises:
          ValueError: ``k`` and ``v`` differ in length, or either cannot be
            written into the cache.

        """
        s = k.shape[-2]
        if v.shape[-2] != s:
            raise ValueError(
                f"Got {s} keys and {v.shape[-2]} values; keys and values pair "
                "up one per token.",
            )
        if s > self.max_seq:
            raise ValueError(
                f"Update length {s} exceeds cache capacity {self.max_seq}.",
            )
        # Every fallible step runs before eviction moves anything, so a failed
        # write leaves the cache as it was.
        overflow = self.length + s - self.max_seq
        staged: list[Tensor] = []
        for new, store in ((k, self.k), (v, self.v)):
            slot = store[..., :s, :].shape
            try:
                fits = torch.broadcast_shapes(new.shape, slot) == slot
            except RuntimeError:
                fits = False  # pragma: no mutate[truthiness] -- Read only by truth.
            if not fits:
                raise ValueError(
                    f"Cannot write {tuple(new.shape)} into the cache's "
                    f"{tuple(slot)} slot.",
                )
            # Eviction would overwrite ``new`` where it is a view of the cache. Without
            # one, a copy would only cost: the slot holds no valid position.
            staged.append(store.new_empty(slot).copy_(new) if overflow > 0 else new)
        if overflow > 0:
            self.evict(overflow)
        end = self.length + s
        self.k[..., self.length : end, :] = staged[0]
        self.v[..., self.length : end, :] = staged[1]
        self.length = end
        self.seen += s
        return self.k[..., :end, :], self.v[..., :end, :]

    def rows(self) -> tuple[Tensor, Tensor]:
        """Return the keys and values held, ``[..., H, length, channels]``."""
        return self.k[..., : self.length, :], self.v[..., : self.length, :]

    def evict(self, count: int, *, start: int = 0) -> None:
        """Drop ``count`` positions from ``start`` on, moving later ones down.

        A nonzero ``start`` keeps the positions before it, such as a prompt, through
        any number of evictions. The keys that stay keep the rotation they were
        written with, so ``seen`` does not change.

        Args:
          count: Positions to drop.
          start: First position to drop.

        Raises:
          ValueError: The cache does not hold every position to drop.

        References:
          https://arxiv.org/abs/2309.17453
            Xiao et al. 2023, "Efficient Streaming Language Models with Attention
            Sinks": a kept prefix before a sliding window.

        """
        self.keep([(0, start), (start + count, self.length)])

    def keep(self, spans: Sequence[tuple[int, int]]) -> None:
        """Drop every position outside of ``spans``, moving each down to the one before.

        One call for several gaps moves each span once, where as many calls of ``evict``
        would move the last span as often.

        Args:
          spans: First position and the one past the last of each, in order.

        Raises:
          ValueError: They are out of order, or the cache does not hold them all.

        """
        ends = [0, *itertools.chain.from_iterable(spans), self.length]
        if any(a > b for a, b in itertools.pairwise(ends)):
            raise ValueError(
                f"Cannot keep {list(spans)}; the cache holds {self.length} positions, "
                "and spans go in order.",
            )
        for store in (self.k, self.v):
            place = 0
            for start, stop in spans:
                begin, place = place, place + stop - start
                if begin == start:
                    continue
                moved = store[..., start:stop, :]
                # A copy between parts of a tensor that overlap may read what it wrote.
                store[..., begin:place, :] = moved.clone() if place > start else moved
        self.length = sum(stop - start for start, stop in spans)


def alloc_layer_cache(
    model: HasModules,
    *,
    batch: int | tuple[int, ...],
    max_seq: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[DepthIndex, object]:
    """Allocate one cache slot for every cached attention in ``model``.

    Args:
      model: Module tree containing cached attentions.
      batch: Batch size or batch shape.
      max_seq: Maximum sequence length.
      device: Device for allocated tensors.
      dtype: Dtype for allocated tensors.

    Returns:
      cache: Mutable state keyed by each attention's full depth index.

    """
    return {
        key: module.alloc_kv_cache(
            batch=batch,
            max_seq=max_seq,
            device=device,
            dtype=dtype,
        )
        for key, module in cached_attentions(model)
    }


def cached_attentions(
    model: HasModules,
) -> Iterator[tuple[DepthIndex, CachedAttention[object]]]:
    """Yield every cached attention in ``model`` with its full depth index.

    Args:
      model: Module tree containing cached attentions.

    Yields:
      key: The attention's full depth index.
      module: The attention.

    Raises:
      TypeError: A cached attention has no ``depth_index``.
      ValueError: A ``depth_index`` is empty, or two attentions share one.

    """
    owners: dict[DepthIndex, str] = {}
    for module_index, module in enumerate(model.modules()):
        name = f"{type(module).__name__}[{module_index}]"
        if not is_cached_attention(module):
            continue
        if not isinstance(module, HasDepthIndex):
            raise TypeError(f"Cached attention {name} has no depth_index.")
        key = module.depth_index
        if not key:
            raise ValueError(f"Cached attention {name} has an empty depth_index.")
        if key in owners:
            raise ValueError(
                f"Duplicate depth_index {key}: {owners[key]!r} and {name!r}.",
            )
        owners[key] = name
        yield key, module


class _FrozenKVCache(KVCache):
    """KV cache where update is a no-op (for CFG / multiple forward passes)."""

    @override
    def update(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        del k, v
        return self.k[..., : self.length, :], self.v[..., : self.length, :]

    @override
    def keep(self, spans: Sequence[tuple[int, int]]) -> None:
        del spans
        raise NotImplementedError(
            "A frozen cache cannot evict: it shares its storage with the original.",
        )
