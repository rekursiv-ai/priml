"""Long Range Arena's ListOps update: summed cross-entropy over its count, Adam with decay, rsqrt warmup.

A port of google-research/long-range-arena ``train_step``, ``compute_metrics``
and ``create_optimizer`` (``lra_benchmarks/listops/train.py``) and
``create_learning_rate_scheduler``, ``compute_weighted_cross_entropy`` and
``compute_weighted_accuracy`` (``lra_benchmarks/utils/train_utils.py``) at
commit cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8 (Apache-2.0,
https://github.com/google-research/long-range-arena).

Their loss is ``-sum(onehot * log_softmax(logits))`` over the batch divided by
the one-hot count; there is no clipping. Their optimizer, Flax 0.3.6's
``optim.Adam`` with ``weight_decay``, is ``torch.optim.AdamW``'s formula: the
step ``lr * m_hat / (sqrt(v_hat) + eps)`` and the decay ``lr * weight_decay *
param`` of the weights before the update.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import TYPE_CHECKING, TypedDict, cast, override

from configgle import Fig, Makeable, Makes
from torch import Tensor
from torch.nn import functional

import torch

from priml.baselines.long_range_arena.model import LraTransformer
from priml.loss.custom_types import LossOutput
from priml.math.schedules import Schedule
from priml.optimizers.lr_schedule import AbsoluteRateSchedule
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.train.custom_types import TrainStepOutput


class RsqrtWarmup:
    """Their ``constant * linear_warmup * rsqrt_decay``."""

    class Config(Fig["RsqrtWarmup"]):
        """The warmup length."""

        warmup_steps: int = 1000
        """Updates to rise linearly over; then the rate falls as 1/sqrt(step) (``warmup``)."""

    def __init__(self, config: Config) -> None:
        if config.warmup_steps < 1:
            raise ValueError(f"warmup_steps {config.warmup_steps} must be positive.")
        self.warmup_steps = config.warmup_steps

    def learning_rate(self, initial_lr: float, *, step: int) -> float:
        """Return ``initial_lr * min(1, step / warmup) / sqrt(max(step, warmup))``.

        Args:
          initial_lr: The constant (``base_learning_rate``).
          step: Updates already applied (their optimizer's ``step``).

        Returns:
          rate: The update's rate.

        """
        ramp = min(1.0, step / self.warmup_steps)
        return initial_lr * ramp / cast(float, max(step, self.warmup_steps) ** 0.5)


class WeightedCrossEntropy:
    """Their ``compute_weighted_cross_entropy``, one value per example."""

    class Config(Fig["WeightedCrossEntropy"]):
        """No options: the one-hot width is the logits'."""

    def __init__(self, config: Config) -> None:
        del config

    def __call__(self, logits: Tensor, **batch: object) -> LossOutput:
        """Return each example's ``-sum(onehot * log_softmax(logits))``.

        Args:
          logits: ``[B, num_classes]``.
          **batch: ``label`` ``[B]``.

        Returns:
          result: ``loss`` ``[B]``, unreduced; the step averages it.

        """
        label = batch["label"]
        assert isinstance(label, Tensor)
        onehot = functional.one_hot(label, logits.shape[-1]).to(logits.dtype)
        return {"loss": -(onehot * functional.log_softmax(logits, dim=-1)).sum(-1)}


def mean_over_examples(per_example: Tensor) -> Tensor:
    """Return their mean: the summed loss over the one-hot count, as they divide."""
    return per_example.sum() / per_example.new_tensor(float(per_example.numel()))


class ListOpsTrainStep(TrainStep):
    """One update of their ``train_step``: forward with dropout, mean cross-entropy, AdamW."""

    class Config(Makes["ListOpsTrainStep"], TrainStep.Config[LraTransformer.Config]):
        """The model and the rsqrt warmup; eager, full precision."""

        model: LraTransformer.Config = field(default_factory=LraTransformer.Config)
        """Network to train."""

        lr_schedule: Makeable[Schedule[float] | AbsoluteRateSchedule] = field(
            default_factory=RsqrtWarmup.Config,
        )
        """The rate at each update (``create_learning_rate_scheduler``)."""

        compile: (
            Makeable[Callable[[Callable[..., object]], Callable[..., object]]] | None
        ) = None
        """Eager, as their parity is measured."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=WeightedCrossEntropy.Config,
        )
        """Per-example loss both passes average. Not ``SimpleLoss``'s
        ``cross_entropy``: its float32 value differs from theirs by an ULP in
        about half of batches (their gradient is the same)."""

    @override
    def train_step(self, **batch: object) -> TrainStepOutput:
        """Forward, their mean loss, backward, one update.

        Args:
          **batch: ``media`` ``[B, T]`` and ``label`` ``[B]``.

        Returns:
          result: The mean ``loss`` ``[1]``, the ``model`` logits, and their
            summed ``metrics`` (``loss``, ``accuracy``, ``denominator``), each
            as float, since the loop averages every metric it logs.

        """
        media, label = batch["media"], batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self(media))
        mean = mean_over_examples(self.loss(logits, label=label)["loss"])
        mean.backward()
        self.step()
        logits = logits.detach()
        summed = metrics(logits, label, logits.shape[-1])
        return {
            "loss": mean.detach().reshape(1),
            "model": logits,
            "metrics": {
                "loss": summed["loss"],
                "accuracy": summed["accuracy"].to(logits.dtype),
                "denominator": summed["denominator"],
            },
        }

    @override
    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return the batch's mean loss and logits, with :meth:`eval_metrics`' sums.

        Args:
          **preprocessed_batch: ``media`` and ``label``.

        Returns:
          result: The batch's mean ``loss`` ``[1]``, ``model`` logits, and
            ``metrics`` summed over the batch.

        """
        logits, summed = self.eval_metrics(**preprocessed_batch)
        with torch.inference_mode():
            mean = mean_over_examples(
                self.loss(logits, label=preprocessed_batch["label"])["loss"],
            )
        return {
            "loss": mean.reshape(1),
            "model": logits,
            "metrics": {
                "loss": summed["loss"],
                "accuracy": summed["accuracy"],
                "denominator": summed["denominator"],
            },
        }

    def eval_metrics(self, **preprocessed_batch: object) -> tuple[Tensor, Metrics]:
        """Return their ``eval_step``: the eval-mode logits and the batch's summed metrics.

        Args:
          **preprocessed_batch: ``media`` and ``label``.

        Returns:
          logits: ``[B, num_classes]``.
          summed: :func:`metrics` of the batch.

        """
        label = preprocessed_batch["label"]
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self.call_eval(preprocessed_batch["media"]))
        with torch.inference_mode():
            return logits, metrics(logits, label, logits.shape[-1])


class Metrics(TypedDict):
    """Their ``compute_metrics``: sums over a batch."""

    loss: Tensor
    accuracy: Tensor
    denominator: Tensor


def metrics(logits: Tensor, label: Tensor, num_classes: int = 10) -> Metrics:
    """Return their summed cross-entropy, correct count, and one-hot count.

    Args:
      logits: ``[B, num_classes]``.
      label: ``[B]`` classes.
      num_classes: Their one-hot width (10).

    Returns:
      sums: ``loss`` (float), ``accuracy`` (``int32`` count of argmax hits),
        ``denominator`` (float one-hot count).

    """
    onehot = functional.one_hot(label, num_classes).to(logits.dtype)
    loss = -(onehot * functional.log_softmax(logits, dim=-1)).sum(-1)
    correct = (logits.argmax(-1) == label).sum().to(torch.int32)
    return {"loss": loss.sum(), "accuracy": correct, "denominator": onehot.sum()}
