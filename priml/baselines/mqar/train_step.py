"""Zoology's training step: mean cross-entropy, AdamW, a cosine over epochs.

A port of HazyResearch/zoology ``Trainer.train_epoch`` and ``Trainer.fit`` in
``zoology/train.py`` at commit 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb
(Apache-2.0, https://github.com/HazyResearch/zoology), for the discrete,
cross-entropy recipe their paper runs. The loss is ``nn.CrossEntropyLoss``'s
mean over labels other than ``-100``, backpropagated as is; there is no
clipping. Their ``CosineAnnealingLR`` steps once per epoch, so the rate of an
update is :class:`~priml.optimizers.lr_schedule.RecursiveCosine` at the
number of completed passes, the recurrence torch's scheduler computes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import TYPE_CHECKING, cast, override

from configgle import Makeable, Makes, PartialConfig
from torch import Tensor
from torch.nn import functional

import torch

from priml.baselines.mqar.model import ZoologyLm
from priml.math.schedules import Schedule
from priml.optimizers.lr_schedule import AbsoluteRateSchedule, RecursiveCosine
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.train.custom_types import TrainStepOutput


class MqarTrainStep(TrainStep):
    """One update of their ``train_epoch``: forward, mean cross-entropy, backward, AdamW."""

    class Config(Makes["MqarTrainStep"], TrainStep.Config[ZoologyLm.Config]):
        """The model, AdamW, and the per-epoch cosine; eager, full precision."""

        model: ZoologyLm.Config = field(default_factory=ZoologyLm.Config)
        """Network to train."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=lambda: PartialConfig(
                torch.optim.AdamW,
                lr=1e-3,
                weight_decay=0.1,
            ),
        )
        """Their ``optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)``."""

        lr_schedule: Makeable[Schedule[float] | AbsoluteRateSchedule] = field(
            default_factory=RecursiveCosine.Config,
        )
        """The rate at each completed epoch (``CosineAnnealingLR``, ``eta_min`` 0)."""

        compile: (
            Makeable[Callable[[Callable[..., object]], Callable[..., object]]] | None
        ) = None
        """Theirs runs eager."""

    @override
    def train_step(self, **batch: object) -> TrainStepOutput:
        """Forward, mean cross-entropy, backward, and one update.

        Args:
          **batch: ``media`` and ``label``, ``[B, T]``.

        Returns:
          result: The mean ``loss``, ``[1]``, and the ``model`` logits.

        """
        media, label = batch["media"], batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self(media))
        loss = _cross_entropy(logits, label)
        loss.backward()
        self.step()
        return {"loss": loss.detach().reshape(1), "model": logits.detach()}

    @override
    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return their ``compute_loss`` in eval mode: the mean loss and the logits.

        Args:
          **preprocessed_batch: ``media`` and ``label``, ``[B, T]``.

        Returns:
          result: The mean ``loss``, ``[1]``, and the ``model`` logits.

        """
        label = preprocessed_batch["label"]
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self.call_eval(preprocessed_batch["media"]))
        with torch.inference_mode():
            loss = _cross_entropy(logits, label)
        return {"loss": loss.reshape(1), "model": logits}

    @override
    def apply_learning_rate(self, *, schedule_step: int | None = None) -> None:
        """Set the rate for the current epoch; their scheduler steps once per epoch.

        Args:
          schedule_step: Clock of an absolute-rate schedule; ``None`` reads the
            completed passes over the data.

        """
        super().apply_learning_rate(
            schedule_step=(
                self.timer_epoch.global_count
                if schedule_step is None
                else schedule_step
            ),
        )


def _cross_entropy(logits: Tensor, label: Tensor) -> Tensor:
    """``nn.CrossEntropyLoss()`` on the flattened logits and labels: the scored mean."""
    return functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        label.flatten(),
    )
