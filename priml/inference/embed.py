"""Embed token rows with a transformer: one unit vector a row."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.nn import functional

import torch

from priml.inference.paged_transformer_sampler import pack_rows


if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from priml.model.transformer.transformer import Transformer


__all__ = ["embed_packed"]


def embed_packed(
    model: Transformer,
    rows: Sequence[Sequence[int]],
    *,
    tokens_per_forward: int,
    dim: int,
) -> Tensor:
    """Return each token row's last output, cut to ``dim`` features, unit length.

    Rows pack shortest first into forwards of at most ``tokens_per_forward``
    tokens, each row attending only within itself; a longer row rides alone.

    Args:
      model: A causal transformer whose output is the embedding space: its head
        is the final norm, as ``Qwen3.load`` builds from a headless checkpoint.
      rows: Token ids, one non-empty row per text.
      tokens_per_forward: Most tokens one forward packs.
      dim: Leading features kept before normalizing (Matryoshka truncation).

    Returns:
      vectors: Float32 ``[len(rows), dim]`` on the CPU, in ``rows`` order.

    Raises:
      ValueError: A row holds no tokens, so it has no last output.

    """
    for index, row in enumerate(rows):
        if len(row) == 0:
            raise ValueError(f"Row {index} holds no tokens.")
    packs: list[list[int]] = []
    held = 0  # pragma: no mutate -- Never read: opening the first pack sets it.
    for row in sorted(range(len(rows)), key=lambda row: len(rows[row])):
        if not packs or held + len(rows[row]) > tokens_per_forward:
            packs.append([])
            held = 0
        packs[-1].append(row)
        held += len(rows[row])
    vectors = torch.empty(len(rows), dim, dtype=torch.float32, device="cpu")
    for pack in packs:
        vectors[pack] = _last_outputs(model, [rows[row] for row in pack], dim=dim)
    return vectors


def _last_outputs(
    model: Transformer,
    rows: Sequence[Sequence[int]],
    *,
    dim: int,
) -> Tensor:
    """Run ``rows`` end to end as one forward; return each last output, unit."""
    device = next(model.parameters()).device
    packed = pack_rows(rows)
    with torch.no_grad():
        out = model(
            torch.tensor(packed.tokens, device=device),
            positions=torch.tensor(packed.positions, device=device),
            cu_seqlens=torch.tensor(packed.bounds, dtype=torch.int32, device=device),
        )
    last = out[torch.tensor(packed.last, device=device), :dim].float()
    return functional.normalize(last).cpu()
