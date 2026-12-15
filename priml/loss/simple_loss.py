"""Simple wrapper for PyTorch functional losses."""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Literal

import functools

from configgle import Fig
from torch.nn import functional

from priml.loss.custom_types import SimpleLossFn


if TYPE_CHECKING:
    from torch import Tensor

    from priml.loss.custom_types import LossOutput


def bce_with_logits(
    input: Tensor,
    target: Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "mean",
    weight: Tensor | None = None,
    pos_weight: Tensor | None = None,
) -> Tensor:
    """Apply ``binary_cross_entropy_with_logits``.

    Args:
      input: Logits.
      target: Targets of the same shape.
      reduction: Torch's reduction over every element.
      weight: Per-element rescaling, broadcast to ``input``.
      pos_weight: Per-class weight on the positive examples.

    Returns:
      loss: As torch returns it.

    """
    return functional.binary_cross_entropy_with_logits(
        input,
        target,
        weight=weight,
        reduction=reduction,
        pos_weight=pos_weight,
    )


def cross_entropy(
    input: Tensor,
    target: Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "mean",
    weight: Tensor | None = None,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Apply ``cross_entropy``.

    Args:
      input: Logits, classes on the channel axis.
      target: Class indices.
      reduction: Torch's reduction over every row.
      weight: Per-class rescaling.
      ignore_index: Target value that contributes nothing.
      label_smoothing: Mass moved from the label to the other classes.

    Returns:
      loss: As torch returns it.

    """
    return functional.cross_entropy(
        input,
        target,
        weight=weight,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )


def mse(
    input: Tensor,
    target: Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> Tensor:
    """Apply ``mse_loss``.

    Args:
      input: Predictions.
      target: Targets of the same shape.
      reduction: Torch's reduction over every element.

    Returns:
      loss: As torch returns it.

    """
    return functional.mse_loss(input, target, reduction=reduction)


def l1(
    input: Tensor,
    target: Tensor,
    *,
    reduction: Literal["none", "mean", "sum"] = "mean",
) -> Tensor:
    """Apply ``l1_loss``.

    Args:
      input: Predictions.
      target: Targets of the same shape.
      reduction: Torch's reduction over every element.

    Returns:
      loss: As torch returns it.

    """
    return functional.l1_loss(input, target, reduction=reduction)


class SimpleLoss:
    """Simple loss wrapper for PyTorch functional losses.

    Extracts target from batch kwargs and calls PyTorch loss function.
    Returns dict format for composability with other losses.

    Example:
      # Binary classification (default)
      cfg = SimpleLoss.Config()
      loss = cfg.make()

      # Multi-class classification
      cfg = SimpleLoss.Config(
          loss_fn=functional.cross_entropy,
          kwargs={"label_smoothing": 0.1},
      )
      loss = cfg.make()

      # In training
      prediction = model(**batch)
      result = loss(prediction, **batch)  # Returns {"loss": tensor}

    """

    class Config(Fig["SimpleLoss"]):
        """SimpleLoss configuration."""

        loss_fn: SimpleLossFn = bce_with_logits
        """Loss function; the four in this module wrap torch's."""

        target_key: str = "label"
        """Batch key containing the target tensor."""

        kwargs: dict[str, object] = field(default_factory=lambda: {"reduction": "none"})
        """Extra keyword arguments passed to loss_fn."""

    def __init__(self, config: Config) -> None:
        self.target_key = config.target_key
        self._loss_fn = functools.partial(config.loss_fn, **config.kwargs)

    def __call__(self, prediction: Tensor, **batch: object) -> LossOutput:
        """Compute loss from model prediction and batch.

        Args:
          prediction: Model output (logits, predictions, etc).
          **batch: Batch data containing target.

        Returns:
          result: Dict with 'loss' key.

        """
        if self.target_key not in batch:
            raise KeyError(
                f"Target key '{self.target_key}' not found in batch. "
                f"Available keys: {list(batch.keys())}",
            )

        target = batch[self.target_key]
        loss = self._loss_fn(prediction, target)
        return {"loss": loss}
