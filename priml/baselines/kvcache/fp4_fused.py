"""exp003: an fp4 cache whose packed rows the attention kernel reads directly.

:class:`~priml.baselines.kvcache.fp4.FP4KVCache` stores e2m1 codes cheaply but
hands attention a dequantized copy every step, so decode moves more bytes than
bf16's. :class:`FP4PackedKVCache` closes that pass: it stores the same rows and
serves the packed slices themselves, which
:class:`~priml.baselines.kvcache.fp4_attention_kernel.Fp4TritonAttention` attends
over.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from priml.baselines.kvcache.fp4 import FP4KVCache
from priml.model.attention.attention import Attention
from priml.model.attention.kvcache import KVCache, alloc_layer_cache
from priml.model.custom_types import is_cached_attention


if TYPE_CHECKING:
    from torch import Tensor

    import torch

    from priml.model.attention.kvcache import HasModules
    from priml.model.custom_types import DepthIndex


__all__ = ["FP4PackedKVCache", "fp4_fused_layer_cache"]


class FP4PackedKVCache(FP4KVCache):
    """fp4 cache that serves packed rows instead of a dequantized copy."""

    @override
    def _served(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        del k, v
        return self.k[..., : self.length, :], self.v[..., : self.length, :]


def fp4_fused_layer_cache(
    model: HasModules,
    *,
    batch: int | tuple[int, ...],
    max_seq: int,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[DepthIndex, object]:
    """Allocate one :class:`FP4PackedKVCache` per cached attention.

    Supports ordinary :class:`Attention`, including GQA. Other cached
    families inspect storage geometry, use recurrent state, or consume the
    latent with float tensor operations, so they cannot use these packed rows.

    Args:
      model: Module tree containing cached attentions.
      batch: Batch size or batch shape.
      max_seq: Maximum sequence length.
      device: Device for allocated tensors.
      dtype: Accepted for the ``allocate_cache`` slot and ignored; storage
        is uint8 by definition.

    Returns:
      cache: Mutable state keyed by each attention's full depth index.

    Raises:
      TypeError: The model contains an unsupported cached attention family.

    """
    del dtype
    for module in model.modules():
        if is_cached_attention(module) and not isinstance(module, Attention):
            raise TypeError(
                f"Cached attention {type(module).__name__} is not supported by "
                "fp4_fused_layer_cache; supported family is Attention (including GQA).",
            )
    result: dict[DepthIndex, object] = {}
    allocated = alloc_layer_cache(model, batch=batch, max_seq=0, device=device)
    for key, state in allocated.items():
        assert isinstance(state, KVCache)
        result[key] = FP4PackedKVCache.alloc(
            batch=tuple(state.k.shape[:-3]),
            num_heads=state.k.shape[-3],
            max_seq=max_seq,
            channels_head=state.k.shape[-1],
            channels_v_head=state.v.shape[-1],
            device=state.k.device,
        )
    return result
