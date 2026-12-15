"""SPRINT token selection and sparse-to-dense residual fusion."""

from __future__ import annotations

from typing import override

from configgle import Fig
from torch import Tensor, nn

import torch


def kept_token_count(num_tokens: int, drop_ratio: float) -> int:
    """Return how many of ``num_tokens`` :func:`select_tokens` keeps.

    Args:
      num_tokens: Tokens per example.
      drop_ratio: Fraction of tokens to drop, in ``[0, 1)``.

    Returns:
      kept: The kept share floored in float64, so a ratio below ``2**-53``
        drops nothing; at least one token is always kept.

    """
    return max(1, int(num_tokens * (1 - drop_ratio)))


def select_tokens(x: Tensor, drop_ratio: float) -> tuple[Tensor, Tensor | None]:
    """Keep a random subset of tokens and return their original indices.

    Args:
      x: ``[B, N, C]`` tokens.
      drop_ratio: Fraction of tokens to drop, in ``[0, 1)``.

    Returns:
      kept: ``[B, K, C]`` kept tokens, or ``x`` when nothing is dropped.
      ids: ``[B, K]`` original indices of the kept tokens, or None.

    """
    if drop_ratio < 0 or drop_ratio >= 1:
        raise ValueError("drop_ratio must be in [0, 1)")
    keep = kept_token_count(x.shape[1], drop_ratio)
    if keep >= x.shape[1]:
        return x, None
    ids = torch.rand(x.shape[:2], device=x.device).argsort(dim=1)[:, :keep]
    return x.gather(1, ids[..., None].expand(-1, -1, x.shape[-1])), ids


class SparseDenseFusion(nn.Module):
    """Pad routed tokens with a trainable mask, then fuse with the dense path."""

    class Config(Fig["SparseDenseFusion"]):
        channels: int = -1
        """Token width shared by dense and sparse streams."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.channels))
        self.proj = nn.Linear(2 * config.channels, config.channels)

    @override
    def forward(
        self,
        dense: Tensor,
        sparse: Tensor,
        ids_keep: Tensor | None,
        *,
        drop_path: bool = False,
    ) -> Tensor:
        """Scatter sparse tokens and fuse them with the dense encoder path."""
        if ids_keep is None:
            padded = sparse
        else:
            padded = self.mask_token.expand_as(dense).clone()
            padded.scatter_(1, ids_keep[..., None].expand_as(sparse), sparse)
        if drop_path:
            padded = padded * 0 + self.mask_token.expand_as(dense)
        return self.proj(torch.cat((dense, padded), dim=-1))
