"""CLRS losses: each output's and each hint's, by type.

A port of google-deepmind/clrs ``clrs/_src/losses.py`` (``output_loss``,
``hint_loss``; the unchunked ones) at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). Only the types CLRS-30 uses: no
scalar output, no permutation hint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch import Tensor, nn

import torch

from priml.baselines.clrs.model import Probe, one_hot
from priml.baselines.clrs.specs import MASKED, POSITIVE, Type


if TYPE_CHECKING:
    from collections.abc import Sequence


def output_loss(truth: Probe, pred: Tensor, nb_nodes: int) -> Tensor:
    """Return one output's loss (``output_loss``).

    Args:
      truth: The output, ``[B, ...]``.
      pred: The model's logits for it.
      nb_nodes: Nodes per graph, the pointer one-hot's width.

    Returns:
      loss: A scalar.

    """
    data, t = truth.data, truth.type_
    if t == Type.MASK:
        loss = _mask_loss(pred, data)
        mask = data != MASKED
        return (loss * mask).sum() / mask.sum()
    if t in (Type.MASK_ONE, Type.CATEGORICAL):
        masked_truth = data * (data != MASKED)
        log_probs = torch.log_softmax(pred, dim=-1)
        return -(masked_truth * log_probs).sum() / (data == POSITIVE).sum()
    if t == Type.POINTER:
        log_probs = torch.log_softmax(pred, dim=-1)
        return (-(one_hot(data, nb_nodes) * log_probs).sum(-1)).mean()
    return (-(data * pred).sum(-1)).mean()


def hint_loss(
    truth: Probe,
    preds: Sequence[Tensor],
    lengths: Tensor,
    nb_nodes: int,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """Return one hint's loss over every step a trajectory has not ended (``hint_loss``).

    Args:
      truth: The hint, ``[T, B, ...]``.
      preds: The model's logits at steps ``1..T-1``.
      lengths: Each trajectory's hint count, ``[B]``.
      nb_nodes: Nodes per graph.
      eps: Floor of the mask total (the reference's ``EPS``).

    Returns:
      loss: A scalar.

    """
    steps = truth.data.shape[0] - 1
    pred = torch.stack(list(preds))
    data = truth.data[1:]
    t = truth.type_
    mask: Tensor | None = None
    if t == Type.SCALAR:
        loss = (pred - data) ** 2
    elif t == Type.MASK:
        loss = _mask_loss(pred, data)
        mask = data != MASKED
    elif t == Type.MASK_ONE:
        loss = -(data * torch.log_softmax(pred, dim=-1)).sum(-1)
    elif t == Type.CATEGORICAL:
        loss = -(data * torch.log_softmax(pred, dim=-1)).sum(-1)
        mask = (data == POSITIVE).any(-1)
    else:
        loss = -(one_hot(data, nb_nodes) * torch.log_softmax(pred, dim=-1)).sum(-1)
    if mask is None:
        mask = torch.ones_like(loss)
    is_not_done = lengths > torch.arange(steps)[:, None] + 1
    mask = mask * is_not_done.reshape(is_not_done.shape + (1,) * (loss.dim() - 2))
    return (loss * mask).sum() / torch.clamp_min(mask.sum(), eps)


# Masked entries are weighted out later.
#
# A mask's labels may be stored as integers (``segments_intersect``).
def _mask_loss(pred: Tensor, data: Tensor) -> Tensor:
    """Binary cross-entropy from logits, each entry."""
    return nn.functional.binary_cross_entropy_with_logits(
        pred,
        data.to(pred.dtype),
        reduction="none",
    )
