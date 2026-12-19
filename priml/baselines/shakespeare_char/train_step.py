"""nanoGPT's training step: mean cross-entropy, clipped AdamW, warmup then cosine.

Reproduces the body of karpathy/nanoGPT ``train.py``'s loop (commit
3adf61e154c3fe3fca428ad6bc3818b27a3b8291) at ``gradient_accumulation_steps``
1: the loss is the MEAN cross-entropy the model's forward returns, and its
gradient is backpropagated as is. priml's base step sums per-token losses and
divides the gradients by their count afterwards, which is the same gradient in
exact arithmetic and a different one in floating point. Evaluation returns
that same mean, as ``estimate_loss`` reads it from the forward. The rate
follows ``get_lr``, computed in its own operation order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import TYPE_CHECKING, Protocol, cast, override

import math

from configgle import Fig, Makeable, Makes, PartialConfig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.baselines.nanochat.train_step import TokenCrossEntropy
from priml.baselines.shakespeare_char.model import NanoGpt
from priml.loss.custom_types import LossOutput
from priml.math.schedules import Schedule
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.lr_schedule import AbsoluteRateSchedule
from priml.optimizers.parameter_filter import complement, trainable, with_ndim
from priml.train.custom_types import GradientClipProtocol
from priml.train.grad_clip import GlobalNormClip
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.train.custom_types import TrainStepOutput


class NanoGptRate:
    """nanoGPT's ``get_lr``: linear warmup, cosine to a floor, the floor after."""

    class Config(Fig["NanoGptRate"]):
        """Warmup, horizon, and floor (``warmup_iters``, ``lr_decay_iters``, ``min_lr``)."""

        warmup_steps: int = 100
        """Updates spent ramping up (``warmup_iters``)."""

        decay_steps: int = 5000
        """Update at which the cosine reaches the floor (``lr_decay_iters``)."""

        min_lr: float = 1e-4
        """The floor (``min_lr``)."""

    def __init__(self, config: Config) -> None:
        if config.decay_steps <= config.warmup_steps:
            raise ValueError(
                f"decay_steps {config.decay_steps} must exceed warmup_steps "
                f"{config.warmup_steps}.",
            )
        self.config = config

    def learning_rate(self, initial_lr: float, *, step: int) -> float:
        """Return update ``step``'s rate, in the reference's operation order.

        Args:
          initial_lr: The peak rate (``learning_rate``).
          step: Updates already applied (``iter_num``).

        Returns:
          rate: The rate this update runs at.

        """
        warmup, decay, min_lr = (
            self.config.warmup_steps,
            self.config.decay_steps,
            self.config.min_lr,
        )
        if step < warmup:
            return initial_lr * (step + 1) / (warmup + 1)
        if step > decay:
            return min_lr
        decay_ratio = (step - warmup) / (decay - warmup)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (initial_lr - min_lr)


class Cycles:
    """Schedules run one after another, each over an equal share of the run.

    A restart: each cycle reads its own progress from 0 to 1, so a second
    cycle can warm up again from where the first annealed to.
    """

    class Config(Fig["Cycles"]):
        """The schedule of each cycle, in order."""

        schedules: list[Makeable[Schedule[float]]] = field(
            default_factory=list[Makeable[Schedule[float]]],
        )
        """One schedule per cycle; their count is the number of cycles."""

    def __init__(self, config: Config) -> None:
        if not config.schedules:
            raise ValueError("Cycles needs at least one schedule.")
        self.schedules = [schedule.make() for schedule in config.schedules]

    def __call__(self, progress: float) -> float:
        """Return the multiplier of the cycle ``progress`` falls in.

        Args:
          progress: Fraction of the whole run spent.

        Returns:
          multiplier: That cycle's schedule at its own progress.

        """
        count = len(self.schedules)
        index = min(int(progress * count), count - 1)
        return self.schedules[index](progress * count - index)


def nanogpt_optimizer() -> CompositeOptimizer.Config:
    """Return ``configure_optimizers``: AdamW, decay 0.1 on matrices, none elsewhere.

    The reference puts every parameter of rank >= 2 in a decayed group and the
    rest in an undecayed one; every rank here is 1 or 2, so rank 2 is that
    partition. Two members of one rate, betas, and fusion are two groups of one
    AdamW: the update of a parameter reads only its own group.

    Returns:
      config: The composite optimizer.

    """
    composite = CompositeOptimizer.Config()
    decayed, plain = (
        PartialConfig(torch.optim.AdamW, lr=1e-3, betas=(0.9, 0.99), fused=True)
        for _ in range(2)
    )
    decayed.weight_decay = 0.1
    plain.weight_decay = 0.0
    composite.optimizers.extend((decayed, plain))
    matrices = with_ndim(trainable, 2)
    composite.select = [matrices, complement(matrices)]
    return composite


class LanguageModelConfig(Makeable[nn.Module], Protocol):
    """A model of next-character logits, ``[B, T]`` ids to ``[B, T, V]``.

    The vocabulary and the window are the data's too, so the loop hands them on.
    """

    vocab_size: int
    max_seq_len: int


class NanoGptTrainStep(TrainStep):
    """One nanoGPT update: mean cross-entropy, backward, clip, rate, AdamW."""

    class Config(Makes["NanoGptTrainStep"], TrainStep.Config[LanguageModelConfig]):
        """The model, its optimizer, the clip, and ``get_lr``."""

        model: LanguageModelConfig = field(default_factory=NanoGpt.Config)
        """Network to train."""

        reset_optimizer_at: list[int] = field(default_factory=list[int])
        """Updates before which the optimizer forgets its state (AdamW's moments
        and step count), as a freshly built one starts: a restart."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=nanogpt_optimizer,
        )
        """Builds the optimizer from the model."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=TokenCrossEntropy.Config,
        )
        """Per-token cross-entropy for priml's unreduced-loss paths; the update
        and the evaluation reduce in-kernel, as the reference's forward does."""

        lr_schedule: Makeable[Schedule[float] | AbsoluteRateSchedule] = field(
            default_factory=NanoGptRate.Config,
        )
        """The rate at each update (``get_lr``)."""

        clip: Makeable[GradientClipProtocol] | None = field(
            default_factory=lambda: GlobalNormClip.Config(max_norm=1.0),
        )
        """Clips the gradient norm to 1 (``grad_clip``)."""

        dtype_autocast: torch.dtype | None = torch.bfloat16
        """Autocast dtype (``dtype``); ``None`` trains in full precision."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.reset_optimizer_at = frozenset(config.reset_optimizer_at)

    @override
    def train_step(self, **batch: object) -> TrainStepOutput:
        """Forward, mean cross-entropy, backward, and one update.

        Args:
          **batch: ``media`` and ``label``, ``[B, T]``.

        Returns:
          result: The mean ``loss`` and the ``model`` logits.

        """
        media, label = batch["media"], batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self(media))
        loss = self._forward_loss(logits, label)
        loss.backward()
        if self.global_step in self.reset_optimizer_at:
            optimizer = self.optimizer
            if isinstance(optimizer, CompositeOptimizer):
                members = list(optimizer.optimizers)
            else:
                assert isinstance(optimizer, torch.optim.Optimizer)
                members = [optimizer]
            for member in members:
                member.state.clear()
        self.step()
        return {"loss": loss.detach().reshape(1), "model": logits.detach()}

    @override
    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return the loss ``model(X, Y)`` returns in ``estimate_loss``, and the logits.

        Args:
          **preprocessed_batch: ``media`` and ``label``, ``[B, T]``.

        Returns:
          result: The mean ``loss``, ``[1]``, and the ``model`` logits.

        """
        label = preprocessed_batch["label"]
        assert isinstance(label, Tensor)
        logits = cast(Tensor, self.call_eval(**preprocessed_batch))
        with torch.inference_mode():
            loss = self._forward_loss(logits, label)
        return {"loss": loss.reshape(1), "model": logits}

    def _forward_loss(self, logits: Tensor, label: Tensor) -> Tensor:
        """Return the mean cross-entropy nanoGPT's forward computes from ``logits``."""
        # Under the forward's autocast, as the reference computes it inside the
        # model: cross-entropy runs in float32 there, and its mean reduction is
        # the gradient's scale.
        with self._autocast_scope():
            return functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                label.reshape(-1),
                ignore_index=-1,
            )

    @override
    def call_eval(self, *args: object, **batch: object) -> object:
        """Return evaluation logits through the compiled model, as ``estimate_loss`` does.

        train.py compiles ``model`` and scores through it, in eval mode with
        no gradient. ``call_frozen`` is that forward: eval mode, the compiled
        model when one is configured, the forward's autocast. nanoGPT keeps no
        average of its weights, so the live ones are scored.

        Args:
          *args: Unused; the batch arrives by name.
          **batch: ``media`` and ``label``, ``[B, T]``.

        Returns:
          logits: ``[B, T, V]``.

        """
        del args
        with torch.inference_mode():
            return self.call_frozen(batch["media"])
