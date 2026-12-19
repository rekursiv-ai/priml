"""Their training step: sampled depth, mean cross-entropy, clip, trapezoid rate, ELLISAdam.

Reproduces ``train_step`` and ``get_lr`` of seal-rg/recurrent-pretraining
``train.py`` at commit 1ea7220ec7eb42d13e89db0663df254d0bcdc28e (Apache-2.0)
at one gradient-accumulation step per update, as their run takes it. In order:

1. The step number is the updates taken so far plus one (``microbatch_step``);
   the model draws that step's iteration counts.
2. The loss is the mean cross-entropy of the float32 logits over every
   position (no label is ignored in training), divided by the accumulation
   count, and backpropagated.
3. Every group's rate is set to ``get_lr`` at this step, as a float32 tensor.
4. The gradient norm is clipped by the ``clip`` slot. A non-finite norm
   skips the update. So does the first step (``optimizer_step == 0``: theirs
   skips it "if compiling or autotuning"), which still counts as a step.
5. Gradients are set to None.

Evaluation is their ``validate``'s forward: the given number of iterations, none
with gradient, and the cross-entropy ignoring their pad token.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import TYPE_CHECKING, cast, override

from configgle import Fig, Makeable, Makes
from torch import Tensor

import torch

from priml.baselines.recurrent_depth.model import RecurrentGpt
from priml.baselines.recurrent_depth.optimizer import EllisAdam
from priml.loss.custom_types import LossOutput
from priml.loss.simple_loss import SimpleLoss, cross_entropy
from priml.math.schedules import Schedule
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.lr_schedule import AbsoluteRateSchedule
from priml.optimizers.parameter_filter import complement, matching
from priml.train.custom_types import GradientClipProtocol
from priml.train.grad_clip import GlobalNormClip
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.train.custom_types import TrainStepOutput


def scored_mean(per_position: Tensor, scored: Tensor) -> Tensor:
    """Average a per-position loss over the scored positions, as torch's mean does.

    Summed in float64 and divided once, so the gradient and every update keep
    the fused ``reduction="mean"``'s bits; the reported value may differ from it
    in the last place.

    Args:
      per_position: ``[N]`` losses, zero where unscored.
      scored: ``[N]`` booleans.

    Returns:
      mean: A 0-d tensor in ``per_position``'s dtype.

    """
    total = per_position.double().sum() / scored.sum()
    return total.to(per_position.dtype)


class Trapezoid:
    """Their ``get_lr`` at ``lr_schedule: trapezoid``: linear up, flat, linear down."""

    class Config(Fig["Trapezoid"]):
        """Warmup, cooldown, floor, and the horizon the cooldown ends at."""

        warmup_steps: int = 4_096
        """Steps rising from zero (``warmup_steps``)."""

        cooldown_steps: int = 4_096
        """Steps falling to the floor before the horizon (``cooldown_steps``)."""

        min_lr: float = 0.0
        """The floor (``min_lr``)."""

        max_steps: int = 238_418
        """The horizon (``max_steps``): their ``max_tokens`` 4e12 over 4,096
        ranks of one 4,096-token row."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def learning_rate(self, initial_lr: float, *, step: int) -> float:
        """Return step ``step``'s rate, in their operation order.

        Args:
          initial_lr: The peak rate (``optim_config.lr``).
          step: This step's number, counting from 1.

        Returns:
          rate: The rate this step runs at.

        """
        c = self.config
        if step < c.warmup_steps:
            return initial_lr * step / c.warmup_steps
        if step > (c.max_steps - c.cooldown_steps):
            return max(initial_lr * (c.max_steps - step) / c.cooldown_steps, c.min_lr)
        # Their ``step > max_steps`` branch is unreachable: the cooldown test
        # above already takes every such step.
        return initial_lr


def recpre_optimizer() -> CompositeOptimizer.Config:
    """Return their ``get_param_groups``: ELLISAdam on three groups, the norms undecayed.

    Their groups are the weights, the token table (named ``wte``), and the
    norms and biases (names holding ``norm`` or ``bias``), the last without
    weight decay. Every group runs at the same rate (``base_lr`` 1 at a muP
    factor of 1), and each parameter's update reads only its own state, so the
    three members of one rate are their three groups.

    Returns:
      config: The composite optimizer.

    """
    composite = CompositeOptimizer.Config()
    weights, table, norms = (EllisAdam.Config() for _ in range(3))
    norms.weight_decay = 0.0
    composite.optimizers = [weights, table, norms]
    composite.select = [
        complement(matching("embed", "norm", "bias")),
        matching("embed"),
        matching("norm", "bias"),
    ]
    return composite


class RecurrentDepthTrainStep(TrainStep):
    """One step of their ``train_step``; see the module doc for its order."""

    class Config(
        Makes["RecurrentDepthTrainStep"],
        TrainStep.Config[RecurrentGpt.Config],
    ):
        """The model, ELLISAdam's groups, the clip, and the trapezoid."""

        model: RecurrentGpt.Config = field(default_factory=RecurrentGpt.Config)
        """Network to train."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=recpre_optimizer,
        )
        """Builds the optimizer from the model."""

        lr_schedule: Makeable[Schedule[float] | AbsoluteRateSchedule] = field(
            default_factory=Trapezoid.Config,
        )
        """The rate at each step (``get_lr``); read as an absolute-rate schedule."""

        clip: Makeable[GradientClipProtocol] | None = field(
            default_factory=lambda: GlobalNormClip.Config(max_norm=1.0, foreach=None),
        )
        """Clips the gradient norm (``grad_clip``); never ``None``, since a
        non-finite norm skips the update."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=lambda: SimpleLoss.Config(
                loss_fn=cross_entropy,
                kwargs={"reduction": "none"},
            ),
        )
        """Training loss per position; the step averages it over every position."""

        loss_eval: Makeable[Callable[..., LossOutput]] = field(
            default_factory=lambda: SimpleLoss.Config(
                loss_fn=cross_entropy,
                kwargs={"reduction": "none"},
            ),
        )
        """Validation loss per position; ``pad_label`` positions reach it as
        ``-100``, which it scores zero, and the step averages over the rest."""

        pad_label: int = -1
        """Label validation does not score; -1 inherits the dataset's pad id."""

    def __init__(self, config: Config) -> None:
        if config.clip is None:
            raise ValueError(
                "clip must be set: a non-finite gradient norm skips the update, "
                "and clip=None measures no norm.",
            )
        super().__init__(config)
        self.loss_eval: Callable[..., LossOutput] = config.loss_eval.make()
        self.pad_label = config.pad_label

    @property
    @override
    def model(self) -> RecurrentGpt:
        """The placed recurrent model."""
        return cast(RecurrentGpt, self._model)

    @override
    def train_step(self, **batch: object) -> TrainStepOutput:
        """One step of their ``train_step``.

        Args:
          **batch: ``media`` and ``label``, ``[B, S]``.

        Returns:
          result: The mean ``loss``, ``[1]``, and the ``model`` logits.

        """
        media, label = batch["media"], batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        step = self.model.step = self.global_step + 1
        logits = self(media)
        assert isinstance(logits, Tensor)
        labels = label.view(-1)
        per_position = self.loss(logits.view(-1, logits.shape[-1]), label=labels)[
            "loss"
        ]
        loss = scored_mean(per_position, labels != -100)
        (loss / self.accumulate_grad_batches).backward()
        with self.timer_step:
            schedule = cast(AbsoluteRateSchedule, self.lr_schedule)
            rate = schedule.learning_rate(self._initial_lr, step=step)
            for group in self.optimizer.param_groups:
                group["lr"] = torch.tensor(rate, dtype=torch.float32)
            assert isinstance(self.clip, GradientClipProtocol)
            self.last_grad_norm = self.clip(self.model.parameters())
            # Their first update is skipped ("if compiling or autotuning").
            if torch.isfinite(self.last_grad_norm) and step > 1:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        return {"loss": loss.detach().reshape(1), "model": logits.detach()}

    def validation_loss(self, media: Tensor, label: Tensor, *, depth: int) -> Tensor:
        """Their ``validate``'s loss on one batch at ``depth`` iterations.

        Args:
          media: Token ids, ``[B, S]``.
          label: Next tokens, ``[B, S]``; their pad token is ignored.
          depth: Iterations, none with gradient.

        Returns:
          loss: The mean cross-entropy, float32, 0-d.

        """
        num_steps = torch.as_tensor([depth, 0])
        logits = self.call_eval(media, num_steps=num_steps)
        assert isinstance(logits, Tensor)
        labels = label.view(-1).masked_fill(label.view(-1) == self.pad_label, -100)
        per_position = self.loss_eval(
            logits.reshape(-1, logits.shape[-1]),
            label=labels,
        )["loss"]
        return scored_mean(per_position, labels != -100)

    @override
    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return the loss at the model's mean depth, as their final validation key."""
        media, label = preprocessed_batch["media"], preprocessed_batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(label, Tensor)
        loss = self.validation_loss(media, label, depth=self.model.mean_recurrence)
        return {"loss": loss.reshape(1), "model": loss.reshape(1)}

    @property
    def _initial_lr(self) -> float:
        """The rate ELLISAdam was built with (``init_lr``), every group's."""
        return cast(float, self.optimizer.param_groups[0]["init_lr"])
