"""TrainStep: the model, its optimizer, and one training step.

What every recipe shares -- the model, the optimizer, device placement, the
timers a budget and a schedule read -- plus a supervised implementation of the
step itself: forward, loss, backward, accumulate, update.

A recipe whose step is that sequence inherits the whole thing and configures
the ``loss`` slot. A recipe that computes its loss inline, runs several
optimizer updates per batch, or must act between the backward and the update
overrides :meth:`train_step` and :meth:`eval_loss`; everything else -- the
optimizer build, the counters, the checkpoint, the learning-rate scaling --
still comes from here.

Features:
- Gradient clipping and gradient accumulation
- Model and data parallelism (TP, FSDP, DDP)
- Activation checkpointing
- torch.compile support
- EMA
- Budgets in steps, seconds, or passes over the data
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, field
from typing import TYPE_CHECKING, Any, Generic, Literal, NotRequired, TypedDict, cast
from typing_extensions import TypeVar

import contextlib
import logging
import math

from configgle import Fig, Makeable, PartialConfig
from torch import Tensor, amp, nn

import torch
import torch.distributed as dist

from priml.custom_types import TakesClosure
from priml.loss.custom_types import LossOutput
from priml.loss.simple_loss import SimpleLoss
from priml.math.distributed import collective_device, rank_zero_value
from priml.math.schedules import Schedule, constant
from priml.model.special import Identity
from priml.optimizers.composite import CompositeOptimizer, build_optimizer
from priml.optimizers.lr import apply_lr_scale, apply_lr_schedule, remember_initial_lrs
from priml.optimizers.lr_schedule import AbsoluteRateSchedule
from priml.runtime import global_device_mesh
from priml.timer import CheckpointableStepTimer
from priml.train.activation import DefaultActivationStorage
from priml.train.custom_types import (
    ActivationMemoizationProtocol,
    EMAProtocol,
    GradientClipProtocol,
    ModelOutput,
    ModelQuantizationProtocol,
    OptimizerProtocol,
    ParallelStrategyProtocol,
    PhaseTimerProtocol,
    TrainStepOutput,
)
from priml.train.ema import NoEMA
from priml.train.grad_clip import GlobalNormClip
from priml.train.parallelism import NoParallel
from priml.train.quantization import NoModelQuantization


if TYPE_CHECKING:
    from collections.abc import Mapping


logger = logging.getLogger(__name__)

_ModelConfigT = TypeVar(
    "_ModelConfigT",
    bound=Makeable[nn.Module],
    default=Makeable[nn.Module],
)


class TrainStep:
    """Model plus optimization, and one step of training.

    Example:
      cfg = TrainStep.Config(
          model=Mamba2DClassifier.Config(),
          loss=CrossEntropyLoss.Config(),
          parallelism=FullySharded.Config(mesh_dim="dp"),
          clip=GlobalNormClip.Config(max_norm=1.0),
          accumulate_grad_batches=4,
      )
      step = cfg.make()
      result = step.train_step(media=images, label=targets)
      grad_norm = step.last_grad_norm  # Track gradient norm

    A subclass overrides :meth:`train_step` and :meth:`eval_loss` -- the two
    genuinely per-recipe members -- and drives the update through :meth:`step`,
    or through :meth:`apply_learning_rate` plus its own optimizer call.

    """

    class Config(Fig["TrainStep"], Generic[_ModelConfigT], kw_only=False):
        """Configuration for TrainStep."""

        model: _ModelConfigT = field(
            default_factory=lambda: cast(_ModelConfigT, Identity.Config()),
        )
        """The network being trained; every other slot serves it.

        Generic so a recipe can narrow the slot to its own model's ``Config``
        and reach that model's fields. A mutable attribute is invariant, so a
        subclass redeclaring it against a fixed ``Makeable[nn.Module]`` would be
        an illegal override; parameterizing the base makes the narrowing legal.
        """

        _: KW_ONLY

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=lambda: PartialConfig(
                torch.optim.AdamW,
                lr=1e-3,
                betas=(0.9, 0.999),
                weight_decay=1e-2,
            ),
        )
        """Builds the optimizer from the model.

        Called with the MODEL, not a parameter list, because a split recipe
        routes by parameter NAME -- ``CompositeOptimizer`` reads
        ``named_parameters()`` -- and a list of tensors has no names. A torch
        optimizer, which wants parameters, is adapted by
        :meth:`TrainStep.build_optimizer`; anything wanting the module gets it
        untouched. That is what lets one slot hold both conventions.

        Typed on torch's concrete class rather than ``OptimizerProtocol``:
        ``Makeable`` is covariant in what it builds, so a
        ``PartialConfig(torch.optim.Adam)`` -- the ordinary spelling -- fits
        the protocol slot only if ``Adam`` is declared to implement it, which
        torch's own class is not."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=SimpleLoss.Config,
        )
        """Maps the model's output and the batch to an unreduced loss.

        Read by :meth:`train_step`, :meth:`train_loss` and :meth:`eval_loss`. A
        subclass computing its loss inline -- because the terms depend on state
        the batch does not carry -- leaves this at its default and never calls
        it."""

        accumulate_grad_batches: int = 1
        """Micro-batches accumulated before one optimizer update."""

        drop_partial_accumulation_on_epoch_end: bool = True
        """Discard a partial gradient accumulation at each epoch boundary.

        Default ``True``: when an epoch ends mid-accumulation the pending
        micro-batch gradients are zeroed and the counters reset, so gradients
        never mix across epochs. This matches recursion-style training (e.g.
        TRM) where epoch boundaries are semantically real. Set ``False`` for
        pure IID-shuffled data, where carrying the partial accumulation across
        the boundary is harmless and avoids wasting micro-batches.
        """

        train_budget_steps: float = math.inf
        """Optimizer steps the schedule anneals over; infinite leaves it out.

        A HORIZON, not a stop condition: the loop's ``max_steps`` ends the run,
        and this is what the learning rate is annealed against. They are
        normally equal, and ``TrainLoop`` derives the stop from this when the
        experiment states only one -- a schedule whose horizon differs from the
        run's length anneals past the end or short of it."""

        train_budget_sec: float = math.inf
        """Training seconds the schedule anneals over; infinite leaves it out.

        A run budgeted in TIME cannot know its step count in advance, so a
        step-indexed schedule could not be written for it -- and a change that
        makes a step cheaper is then rewarded with more steps at the same
        schedule shape, which is the comparison a time budget exists to
        make."""

        train_budget_epochs: float = math.inf
        """Passes over the data the run covers; infinite leaves it out.

        A third axis rather than a step count in disguise: how many times the
        data has been seen is a statement about COVERAGE, and converting it
        needs a loader length that the config cannot know and a stream does not
        have. Counted by the dataset, which owns the only boundary that can
        say a pass ended."""

        lr_schedule: Makeable[Schedule[float] | AbsoluteRateSchedule] = field(
            default_factory=lambda: PartialConfig(constant),
        )
        """Maps progress to a multiplier, or an integer clock to absolute rates.

        A plain function, not a ``torch.optim.lr_scheduler``: those hold the
        optimizer and mutate its groups from a counter they own, so their state
        must be checkpointed and can desync from the run they schedule. A
        function of progress is recomputed from the budget every step and
        cannot. :mod:`priml.math.schedules` carries the usual curves.

        The multiplier scales each group's ``initial_lr``, so a recipe running
        several rates at once keeps their ratios. An ``AbsoluteRateSchedule``
        instead computes each full rate from that initial value and the
        caller's integer clock, preserving recurrence rounding without owning
        an optimizer or a second clock."""

        parallelism: Makeable[ParallelStrategyProtocol] = field(
            default_factory=NoParallel.Config,
        )
        """Owns device placement, sharding, and meta materialization."""

        model_quantization: Makeable[ModelQuantizationProtocol] = field(
            default_factory=NoModelQuantization.Config,
        )
        """Rewrites modules before sharding, so the strategy sees the final graph."""

        activation_memoization: Makeable[ActivationMemoizationProtocol] = field(
            default_factory=DefaultActivationStorage.Config,
        )
        """How activations are kept for backward: stored, recomputed, or quantized."""

        compile: (
            Makeable[Callable[[Callable[..., object]], Callable[..., object]]] | None
        ) = field(default_factory=lambda: PartialConfig(torch.compile, fullgraph=True))
        """Wraps the model before its first forward; ``None`` runs eager."""

        ema: Makeable[EMAProtocol] = field(
            default_factory=lambda: cast(Makeable[EMAProtocol], NoEMA.Config()),
        )
        """Weight-averaging shadow, applied after each optimizer update."""

        clip: Makeable[GradientClipProtocol] | None = field(
            default_factory=GlobalNormClip.Config,
        )
        """Clips the gradients before each update and reports their norm.

        The default's infinite ceiling only measures, so ``last_grad_norm`` and
        the non-finite skip still have a norm to read. ``None`` neither clips
        nor measures -- no reduction at all -- and leaves ``last_grad_norm``
        ``None``."""

        skip_step_on_nonfinite_grad: bool = False
        """Skip the optimizer update when the gradient norm is NaN or inf.

        Off by default because the check reads the norm on the host: one
        device sync per update, on a path otherwise free of them. When on, a
        non-finite norm skips the whole update -- schedule, ``optimizer.step``,
        EMA -- but the gradients are still zeroed and ``global_step`` still
        advances, so the schedule and the stop conditions are unaffected. Each
        skip increments ``skipped_steps``, which the step's train metrics then
        carry under that name."""

        device_init: Literal["meta", "eager"] = "eager"
        """HOW the model's storage is allocated -- never WHERE, which is
        ``parallelism``'s alone.

        ``"eager"`` allocates during construction, then the parallel strategy
        moves the result. ``"meta"`` constructs without storage and lets that
        strategy materialize it instead: allocation happens once, already on
        the target device and already sharded, so init draws from THAT device's
        generator and no parameter crosses the bus.

        ``"meta"`` is the better default and is NOT yet the default, because it
        requires every container module to implement a ``reset_parameters``
        that recurses into what it built (see ``materialize_meta``'s ownership
        contract). Most models here inherit torch's leaf implementations
        without declaring the root one, so materializing leaves them NaN and
        the audit refuses the run. Fixing those models is what makes the flip
        safe.

        A device here would be a second answer to a question ``parallelism``
        already answers, and the two would agree only by coincidence."""

        dtype_autocast: torch.dtype | None = None
        """Autocast dtype for forward and loss (e.g. ``torch.bfloat16``);
        ``None`` disables autocast entirely."""

        autocast_cache_enabled: bool = False
        """Enable autocast's weight cache. Default False preserves exact
        numerics across forward calls; True trades a small numeric difference
        for reusing cast weights within a forward (perf)."""

    def __init__[ModelConfigT: Makeable[nn.Module]](
        self,
        config: Config[ModelConfigT],
        *,
        model: nn.Module | None = None,
    ) -> None:
        """Build the configured model, or prepare an already constructed model.

        Args:
          config: Declarative training recipe, including the model architecture.
          model: Optional runtime model. It follows the same quantization,
            placement, and activation-storage lifecycle as a configured model;
            eager parameters are preserved and meta parameters are materialized
            by the parallel strategy.

        """
        self.config = config  # pyrefly: ignore[invalid-type-var] -- Each subclass redeclares ``config`` with its own model config type.

        if config.skip_step_on_nonfinite_grad and config.clip is None:
            raise ValueError(
                "skip_step_on_nonfinite_grad reads the gradient norm, which "
                "clip=None never measures; set a clip.",
            )
        if config.accumulate_grad_batches <= 0:
            raise ValueError(
                "accumulate_grad_batches must be positive, got "
                f"{config.accumulate_grad_batches}",
            )
        for name, budget in (
            ("train_budget_steps", config.train_budget_steps),
            ("train_budget_sec", config.train_budget_sec),
            ("train_budget_epochs", config.train_budget_epochs),
        ):
            # NaN is excluded explicitly rather than covered by ``<= 0``: every
            # comparison against it is False, so a NaN here would not fail --
            # it would divide into a NaN progress and leave the rate undefined.
            if math.isnan(budget) or budget <= 0:
                raise ValueError(f"{name} must be positive; got {budget}.")

        self.clip: GradientClipProtocol | None = (
            None if config.clip is None else config.clip.make()
        )
        self.timer: PhaseTimerProtocol | None = None
        """The loop's phase timer, injected after construction.

        Unused here; a subclass wraps its own phases with it so they land in
        the loop's summary."""

        self.skip_step_on_nonfinite_grad = config.skip_step_on_nonfinite_grad
        self.skipped_steps = 0
        """Updates skipped for a non-finite gradient norm; checkpointed."""

        self.timer_forward = CheckpointableStepTimer()
        """Training forward passes: how many, and how long they took."""

        self.timer_eval = CheckpointableStepTimer()
        """Evaluation forward passes: how many, and how long they took."""

        self.timer_step = CheckpointableStepTimer()
        """Optimizer updates: how many, and how long they took.

        What both progress properties read, so what this timer wraps IS what
        the budget bounds -- compilation before the first update and
        evaluation between them fall outside it and are never charged."""

        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the training data: how many, and how long each took.

        Replaced by the loader's own via :meth:`bind_epoch_timer`, since only
        the loader knows when the data ran out. The dataset checkpoints it;
        this class does not, because it does not own it. Left at this
        standalone default it simply never ticks, which is the right reading
        for a step trained on a stream that has no pass -- and what makes
        ``train_budget_epochs`` unreachable rather than wrong there."""

        # Checked rather than trusted to the annotation: a ``--override`` or a
        # deserialized config carries unchecked text, and a device name here
        # would silently build somewhere ``parallelism`` never chose.
        if config.device_init not in ("meta", "eager"):
            raise ValueError(
                f"device_init must be 'meta' or 'eager'; got "
                f"{config.device_init!r}. It names how storage is allocated, "
                "not where -- set the device on ``parallelism``.",
            )
        if model is None:
            if config.device_init == "eager":
                model = self.config.model.make()
            else:
                with torch.device("meta"):
                    model = self.config.model.make()

        # Quantization rewrites modules BEFORE the parallel strategy so the
        # strategy shards/materializes the final module graph.
        model_quantization = self.config.model_quantization.make()
        model = model_quantization(model)

        # Single strategy owns device assignment, sharding, meta->real
        # materialization, and post-shard reset_parameters.
        self.parallelism: ParallelStrategyProtocol = self.config.parallelism.make()
        model = self.parallelism(model)

        activation_strategy = self.config.activation_memoization.make()
        activation_strategy(model)

        self._model = model

        self.optimizer: OptimizerProtocol = self.build_optimizer(self.model)

        # Recorded before any schedule runs, so the multiplier scales the rate
        # the recipe was tuned at rather than compounding on the last step's.
        remember_initial_lrs([self.optimizer])

        self.lr_schedule: Schedule[float] | AbsoluteRateSchedule = (
            self.config.lr_schedule.make()
        )

        self.ema: EMAProtocol = self.config.ema.make()

        self._compile_fn: (
            Callable[[Callable[..., object]], Callable[..., object]] | None
        ) = self.config.compile.make() if self.config.compile else None
        self._compiled_model: Callable[..., object] | None = None

        self.last_grad_norm: Tensor | None = None

        self.accumulate_grad_batches = config.accumulate_grad_batches
        self.drop_partial_accumulation_on_epoch_end = (
            config.drop_partial_accumulation_on_epoch_end
        )
        self.accumulation_steps: int = 0
        self.accumulated_samples: int = 0
        self.last_microbatch_grads: list[Tensor] = []
        """Per-parameter gradients at the last optimizer step, after the
        grand-total division and before the optimizer zeroes them. Snapshotted
        for accumulation-correctness assertions; empty until the first step."""

        self.loss: Callable[..., LossOutput] = config.loss.make()

    @property
    def model(self) -> nn.Module:
        """The placed, sharded, materialized module this step trains.

        A read-only property rather than a plain attribute so a subclass whose
        config pins a concrete model class can override it with that narrower
        return type. A mutable attribute is invariant and cannot be narrowed,
        which forced every such subclass to cast its own model at each use.
        """
        return self._model

    @property
    def device(self) -> torch.device:
        """Device for model and data."""
        return self.parallelism.device

    @property
    def global_step(self) -> int:
        """Optimizer updates across the whole run, resumes included.

        The step timer's count under the name the loop, the cadences, and
        every logged metric already use for it.
        """
        return self.timer_step.global_count

    @property
    def local_step(self) -> int:
        """Optimizer updates since this process started.

        The step timer's session count. What a warmup exclusion or a
        first-step branch reads, since after a resume those are questions
        about THIS job and the lifetime count cannot answer them.
        """
        return self.timer_step.local_count

    def build_optimizer(self, model: nn.Module) -> OptimizerProtocol:
        """Build the optimizer slot over ``model``; see :func:`build_optimizer`.

        Args:
          model: The placed, sharded module whose parameters are optimized.

        Returns:
          optimizer: The built optimizer.

        """
        return cast(
            OptimizerProtocol,
            build_optimizer(self.config.optimizer.make(), model),
        )

    def bind_epoch_timer(self, timer: CheckpointableStepTimer) -> None:
        """Anneal against the loader's pass count rather than a private one.

        Called once by whatever holds both, before the first batch. Taking the
        loader's OBJECT rather than its number is what keeps the count a
        schedule reads and the count a checkpoint restored from being one --
        and the dataset owns the checkpointing, since only it can say when a
        pass ended.

        Args:
          timer: The dataset's own epoch timer.

        """
        self.timer_epoch = timer

    @property
    def progress_complete(self) -> float:
        """Fraction of the train budget spent, in ``[0, 1]``; how DONE the job is.

        The LARGEST of the budgets' fractions, so a run declaring several ends
        as the first of them binds. An unset budget is infinite and contributes
        nothing, which is what lets one formula serve a run bounded by steps,
        by seconds, by passes over the data, or by any mix.

        Monotone and always a bare fraction -- what a checkpoint cadence, an
        ETA, or a progress bar needs.
        """
        step = self.timer_step
        return min(
            1.0,
            max(
                step.global_count / self.config.train_budget_steps,
                step.global_sec / self.config.train_budget_sec,
                self.timer_epoch.global_count / self.config.train_budget_epochs,
            ),
        )

    @property
    def progress_learning_schedule(self) -> float:
        """What the learning-rate schedule reads.

        How done the job is, by default. Overridden where the recipe anneals
        against something else -- a clock excluding warmup steps, or passes
        over the data alone -- which is why the schedule reads this rather
        than :attr:`progress_complete` directly.
        """
        return self.progress_complete

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Training forward pass (sets train mode, applies autocast, optionally compiles)."""
        self.model.train()
        return self._train_forward(*args, **kwargs)

    def call_frozen(self, *args: object, **kwargs: object) -> object:
        """Forward as a fixed function that gradients flow THROUGH, not into.

        For scoring another model's output with this one -- a GAN's generator
        phase runs the discriminator here. Eval mode keeps BatchNorm statistics
        and dropout out of a batch this model is not training on; parameters
        stop requiring grad so the caller's backward leaves none on them. Unlike
        :meth:`call_eval` the autograd graph is kept, and the weights are the
        live ones, not the EMA shadow. Autocast, compilation, and
        ``timer_forward`` are those of :meth:`__call__`.

        Every module's mode and every parameter's ``requires_grad`` are restored
        to what they were, so a parameter the user froze stays frozen.

        Args:
          *args: Positional model inputs.
          **kwargs: Keyword model inputs.

        Returns:
          output: The model's forward result, differentiable in its inputs.

        """
        modes = [(module, module.training) for module in self.model.modules()]
        requires_grad = [(p, p.requires_grad) for p in self.model.parameters()]
        self.model.eval()
        self.model.requires_grad_(False)
        try:
            return self._train_forward(*args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training
            for param, required in requires_grad:
                param.requires_grad_(required)

    def call_eval(self, *args: object, **kwargs: object) -> object:
        """Run the evaluation forward pass under inference_mode and autocast.

        Runs the live model with EMA-averaged weights swapped in via
        ``ema.apply_to``. This is the single eval path for every shadow kind:
        the ``"param_dict"`` shadow keeps ``shadow_model is None`` (FSDP-safe),
        so a ``shadow_model`` truthiness fallback would silently evaluate LIVE
        un-averaged weights. NoEMA's ``apply_to`` is a no-op.

        Args:
          *args: Positional model inputs.
          **kwargs: Keyword model inputs (the preprocessed batch).

        Returns:
          output: The model's forward result under the EMA weights.

        """
        modes = [(module, module.training) for module in self.model.modules()]
        self.model.eval()
        try:
            with (
                self.timer_eval,
                torch.inference_mode(),
                self.ema.apply_to(self.model),
                self._autocast_scope(),
            ):
                return cast(object, self.model(*args, **kwargs))
        finally:
            for module, training in modes:
                module.training = training

    def step(self, closure: Callable[[], Tensor | float] | None = None) -> None:
        """Optimization step (clip grads, scale the rate, optimizer.step, EMA).

        Args:
          closure: Loss-recomputing closure for closure-based optimizers (e.g.
            exact-Hessian Newton). It is forwarded to ``optimizer.step`` ONLY
            when the optimizer sets ``requires_closure``: a torch first-order
            optimizer executes any closure it is handed, running a wasteful
            second forward that would also double-count BatchNorm stats.

        """
        # The tally is what advances ``global_step`` and the budget clock, so
        # the whole update -- clip, schedule, step, EMA -- is inside it. A
        # counter incremented at the end instead would leave the schedule
        # reading a progress one step stale.
        with self.timer_step:
            self.last_grad_norm = (
                None if self.clip is None else self.clip(self.model.parameters())
            )
            # Still inside the tally: the skipped update counts toward
            # ``global_step`` so the schedule and stop conditions see it.
            if self.skip_step_on_nonfinite_grad:
                assert isinstance(self.last_grad_norm, Tensor)
                grad_norm = self.last_grad_norm.item()
                if not math.isfinite(grad_norm):
                    self.skipped_steps += 1
                    # pragma: no mutate[diagnostic-text] start -- Only an operator reads this warning; no code matches its wording.
                    logger.warning(
                        "Skipping optimizer update at step %d: gradient norm is "
                        "%s (%d skipped so far).",
                        self.global_step + 1,
                        grad_norm,
                        self.skipped_steps,
                    )
                    # pragma: no mutate end
                    self.optimizer.zero_grad(set_to_none=True)
                    return
            # Scaled BEFORE the optimizer, so the rate this update uses is the
            # one the schedule names for this progress; scaled afterwards it
            # would take effect a step late and the first update would land at
            # the unscheduled rate.
            self.apply_learning_rate()
            updated = self.optimizer_step(closure)
            self.optimizer.zero_grad(set_to_none=True)
            if updated:
                self.ema(self.model)  # pragma: no mutate -- EMA tests own this call.

    def optimizer_step(
        self,
        closure: Callable[[], Tensor | float] | None = None,
    ) -> bool:
        """Apply the optimizer and report whether it changed the model.

        A mixed-precision subclass unscales before :meth:`step` and overrides
        this operation to drive its scaler. Returning false still clears
        gradients and counts the attempt, while leaving the EMA unchanged.

        Args:
          closure: Loss recomputation for an optimizer requiring a closure.

        Returns:
          updated: Whether the optimizer performed an update.

        """
        if (
            closure is not None
            and isinstance(self.optimizer, TakesClosure)
            and self.optimizer.requires_closure
        ):
            self.optimizer.step(closure)
        else:
            self.optimizer.step()
        return True

    def apply_learning_rate(self, *, schedule_step: int | None = None) -> None:
        """Scale every group's rate by the schedule at the current progress.

        Each group is scaled from its own ``initial_lr``, never from its
        current one: a recipe running several rates at once (a token table at
        0.6 beside an unembedding at 0.004) keeps their ratios, and repeated
        application cannot compound. Absolute-rate schedules use the optimizer
        attempt count by default; a recipe may supply its completed epoch or
        successful-update count instead.

        Args:
          schedule_step: Integer clock for an absolute-rate schedule. Multiplier
            schedules continue to use ``progress_learning_schedule``.

        """
        schedule = self.lr_schedule
        if isinstance(schedule, AbsoluteRateSchedule):
            index = self.global_step if schedule_step is None else schedule_step
            apply_lr_schedule(
                [self.optimizer],
                lambda initial_lr: schedule.learning_rate(initial_lr, step=index),
            )
            return
        # Each rank's clock runs a little differently, and replicas that anneal by
        # their own would take different steps from one gradient and drift apart.
        if math.isfinite(self.config.train_budget_sec):
            self.timer_step.global_sec = rank_zero_value(self.timer_step.global_sec)
        multiplier = schedule(self.progress_learning_schedule)
        assert isinstance(multiplier, (int, float))
        apply_lr_scale([self.optimizer], multiplier)

    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        """Move every tensor in the batch to this step's device.

        Args:
          batch: Input batch with tensor and non-tensor fields.

        Returns:
          batch: Same dict with every tensor moved to self.device
            (non-blocking on CUDA).

        """
        non_blocking = self.device.type == "cuda"
        return {
            key: value.to(self.device, non_blocking=non_blocking)
            if isinstance(value, Tensor)
            else value
            for key, value in batch.items()
        }

    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Forward + loss + backprop with gradient accumulation.

        The supervised shape. A recipe that augments before the forward, runs
        several optimizer updates per batch, or must act between the backward
        and the update overrides this and drives :meth:`step` itself.

        Args:
          **preprocessed_batch: Batch tensors (e.g. input, target) moved to
            device.

        Returns:
          output: Dict with "loss" (per-element unreduced tensor), "model"
            (forward output), and any extra loss dict entries.

        """
        return self.train_on_output(
            self(**preprocessed_batch),
            closure=lambda: self._recompute_loss(preprocessed_batch),
            **preprocessed_batch,
        )

    def train_on_output(
        self,
        output: object,
        /,
        *,
        closure: Callable[[], Tensor] | None = None,
        **preprocessed_batch: object,
    ) -> TrainStepOutput:
        """Loss, backprop, and accumulation on a forward output the caller ran.

        :meth:`train_step` minus its forward. For a recipe whose forward
        output feeds something else before the loss -- a GAN scores the
        generator's output with the discriminator -- so the model runs once
        and keys only the loss reads never reach ``forward``.

        A ``CompositeOptimizer`` holding weight programmers is bound to the
        model for the update, and its programmers read this batch as their
        calibration input. When every member is a programmer, nothing is
        differentiated: the loss only reports the weights the batch met.

        Args:
          output: The model's forward output, from :meth:`__call__` so it
            carries autocast, compilation, and ``timer_forward``.
          closure: Recomputes the scalar loss for an optimizer that sets
            ``requires_closure``; ``None`` when no recomputation exists.
          **preprocessed_batch: Everything the loss reads.

        Returns:
          output: Dict with "loss" (per-element unreduced tensor), "model"
            (``output``), and any extra loss dict entries.

        Raises:
          ValueError: The loss is reduced to a scalar.

        """
        result = self._loss_on_output(output, **preprocessed_batch)
        loss = result["loss"]

        # Validate loss is unreduced (per-element)
        if loss.ndim == 0:
            raise ValueError(
                "Loss must be unreduced (per-element), got scalar. "
                "Use reduction='none' in your loss function.",
            )

        # Accumulate the SUM of per-element losses. Backward is linear, so
        # summing per micro-batch and dividing once by the grand-total element
        # count reproduces a single big-batch gradient exactly across this
        # rank's micro-batches -- including UNEQUAL micro-batch sizes within
        # the rank (a mean-of-means would not). Across DATA-PARALLEL ranks the
        # exactness holds only when every rank accumulates the SAME total
        # element count: DDP/FSDP reduce the gradient as a MEAN over ranks, so
        # dividing each rank by its LOCAL count yields
        # ``mean_ranks(local_sum / local_N)`` rather than the true big batch
        # ``sum_ranks(local_sum) / sum_ranks(local_N)``; the two coincide iff
        # ``local_N`` is equal across ranks. ``_assert_uniform_microbatch_count``
        # enforces that precondition at the optimizer-step boundary.
        optimizer = self.optimizer
        composite = (
            optimizer
            if isinstance(optimizer, CompositeOptimizer) and optimizer.has_programming
            else None
        )
        if composite is None or composite.requires_gradients:
            loss.sum().backward()
        self.accumulated_samples += loss.numel()
        self.accumulation_steps += 1

        # Update weights if accumulation complete.
        if self.accumulation_steps >= self.accumulate_grad_batches:
            # Cross-rank exactness precondition (see the backward comment):
            # every data-parallel rank must accumulate the same element count.
            _assert_uniform_microbatch_count(self.accumulated_samples)

            grad_snapshot: list[Tensor] = []
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.div_(self.accumulated_samples)
                    grad_snapshot.append(param.grad.detach().clone())
            self.last_microbatch_grads = grad_snapshot

            with (
                contextlib.nullcontext()
                if composite is None
                else composite.programming(
                    self.model,
                    next_batch=lambda: preprocessed_batch,
                )
            ):
                self.step(closure)
            if composite is not None:
                result.setdefault("metrics", {}).update(
                    composite.programming_output.metrics,
                )
            self.accumulation_steps = 0
            self.accumulated_samples = 0

        if self.skip_step_on_nonfinite_grad:
            result.setdefault("metrics", {})["skipped_steps"] = self.skipped_steps
        return result

    def train_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Compute loss in train mode (no backprop).

        Args:
          **preprocessed_batch: Batch tensors (e.g. input, target) moved to
            device.

        Returns:
          output: Dict with "loss" (per-element unreduced tensor), "model"
            (forward output), and any extra loss dict entries.

        """
        return self._loss_on_output(self(**preprocessed_batch), **preprocessed_batch)

    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Compute loss in eval mode (uses EMA if available).

        Args:
          **preprocessed_batch: Batch tensors (e.g. input, target) moved to
            device.

        Returns:
          output: Dict with "loss" (per-element unreduced tensor), "model"
            (forward output), and any extra loss dict entries.

        """
        return self._loss_on_output(
            self.call_eval(**preprocessed_batch),
            **preprocessed_batch,
        )

    def on_epoch_end(self) -> None:
        """Flush a partial gradient accumulation at an epoch boundary.

        When ``drop_partial_accumulation_on_epoch_end`` is True (default) and
        an accumulation is pending, zero the accumulated micro-batch gradients
        and reset the counters so no gradient mixes across the boundary. When
        False, the partial accumulation is left intact to carry into the next
        epoch. A no-op when nothing is pending -- which is every step whose
        accumulation completes inside one ``train_step``.
        """
        if (
            not self.drop_partial_accumulation_on_epoch_end
            or self.accumulation_steps == 0
        ):
            return
        self.optimizer.zero_grad(set_to_none=True)
        self.accumulation_steps = 0
        self.accumulated_samples = 0

    class StateDict(TypedDict):
        """Checkpointed step state; see :meth:`TrainStep.state_dict`."""

        model: dict[str, Tensor]
        optimizer: Mapping[str, object]
        timer_forward: NotRequired[CheckpointableStepTimer.StateDict]
        timer_eval: NotRequired[CheckpointableStepTimer.StateDict]
        timer_step: NotRequired[CheckpointableStepTimer.StateDict]
        ema: NotRequired[Mapping[str, Any]]  # pyright: ignore[reportExplicitAny] -- EMAProtocol implementations each own their schema.
        accumulation_steps: int
        accumulated_samples: int
        skipped_steps: NotRequired[int]

    def state_dict(self) -> StateDict:
        """Return checkpoint state dict.

        Only what this class OWNS. ``timer_epoch`` is absent because the
        dataset owns and saves it -- a second copy here would be restored in
        whatever order the two loads happen to run, and the two would agree
        only by luck.

        A pending accumulation cannot be checkpointed: its parameter gradients
        are necessary for the next optimizer update but are not serialized.

        A subclass adding a timer of its own saves it by extending this, which
        is one line and visible where a reader looks for what a checkpoint
        holds.

        Returns:
          state: Dict with "model", "optimizer", "timer_forward",
            "timer_eval", "timer_step", "ema", "accumulation_steps",
            "accumulated_samples", "skipped_steps".

        """
        if self.accumulation_steps:
            raise RuntimeError(
                "cannot checkpoint with incomplete gradient accumulation; "
                "per-microbatch gradients are not serializable",
            )
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "timer_forward": self.timer_forward.state_dict(),
            "timer_eval": self.timer_eval.state_dict(),
            "timer_step": self.timer_step.state_dict(),
            "ema": self.ema.state_dict(),
            "accumulation_steps": self.accumulation_steps,
            "accumulated_samples": self.accumulated_samples,
            "skipped_steps": self.skipped_steps,
        }

    def load_state_dict(
        self,
        state_dict: Mapping[str, object],
        *,
        strict: bool = True,
        load_optimizer: bool = True,
        remap: Callable[[Mapping[str, Tensor]], Mapping[str, Tensor]] | None = None,
    ) -> None:
        """Load checkpoint state dict.

        ``remap`` (if set) transforms the saved model dict first; ``strict``
        controls whether the resulting keys must match the model exactly;
        ``load_optimizer`` gates optimizer / EMA restore -- skipped when
        finetuning a changed architecture, whose saved optimizer state would
        mismatch. Defaults are a strict, full load (ordinary resume).

        Gradient accumulation resets, and pending gradients are dropped: they
        belong to the replaced weights, and the checkpoint holds none.

        Args:
          state_dict: Checkpoint dict (output of state_dict).
          strict: If True, require exact key match with model and abort if
            keys differ; if False, load subset (for finetuning).
          load_optimizer: If True, restore optimizer and EMA; if False, skip
            (for changed architecture).
          remap: Optional function to transform model dict before load
            (e.g., remove a prefix).

        """
        state = cast(TrainStep.StateDict, state_dict)
        model_state: Mapping[str, Tensor] = state["model"]
        if remap is not None:
            model_state = remap(model_state)
        self.model.load_state_dict(model_state, strict=strict)
        # Both halves of progress ride in the step timer -- the update count
        # and the seconds they took -- so a resume anneals from where the run
        # left off. A restarted clock would replay decay the run had already
        # applied, training its tail at a rate the recipe places in its
        # opening.
        #
        # A timer the checkpoint does not name keeps its fresh zero, so a
        # checkpoint written before a timer existed still loads.
        if "timer_forward" in state:
            self.timer_forward.load_state_dict(state["timer_forward"])
        if "timer_eval" in state:
            self.timer_eval.load_state_dict(state["timer_eval"])
        if "timer_step" in state:
            self.timer_step.load_state_dict(state["timer_step"])
        # Absent from a checkpoint written before the counter existed.
        self.skipped_steps = state.get("skipped_steps", 0)

        self.optimizer.zero_grad(set_to_none=True)
        self.accumulation_steps = 0
        self.accumulated_samples = 0

        if not load_optimizer:
            return  # Finetuning: keep the fresh optimizer/EMA.

        self.optimizer.load_state_dict(state["optimizer"])
        if "ema" in state:
            self.ema.load_state_dict(state["ema"])

    # The optimizer closure for closure-based optimizers (e.g. exact-Hessian Newton,
    # which differentiates this via ``autograd.grad``). First-order optimizers never
    # call it. Returns a graph-bearing scalar so the caller can take further
    # derivatives.
    def _train_forward(self, *args: object, **kwargs: object) -> object:
        """Run the (compiled, on first use) model under autocast and timer_forward."""
        if self._compile_fn is not None and self._compiled_model is None:
            self._compiled_model = self._compile_fn(self.model)
        forward_model = (
            self._compiled_model if self._compiled_model is not None else self.model
        )
        with self.timer_forward, self._autocast_scope():
            return forward_model(*args, **kwargs)

    def _autocast_scope(self) -> contextlib.AbstractContextManager[object]:
        """Autocast at the configured dtype, or a no-op when it is ``None``."""
        if self.config.dtype_autocast is None:
            return contextlib.nullcontext()
        return amp.autocast(
            device_type=self.device.type,
            dtype=self.config.dtype_autocast,
            cache_enabled=self.config.autocast_cache_enabled,
        )

    def _recompute_loss(self, preprocessed_batch: dict[str, object]) -> Tensor:
        """Recompute the scalar training loss on ``preprocessed_batch``."""
        output = self(**preprocessed_batch)
        return self._loss_on_output(output, **preprocessed_batch)["loss"].sum()

    def _loss_on_output(
        self,
        output: object,
        **preprocessed_batch: object,
    ) -> TrainStepOutput:
        """Apply the loss to a forward output and attach that output as "model"."""
        # A single Tensor or a multi-output container; the loss consumes it via
        # the ModelOutput contract rather than a blind ``cast(Tensor, ...)``.
        if not isinstance(output, ModelOutput):
            raise TypeError(
                "Model forward output does not satisfy ModelOutput "
                f"(got {type(output).__name__}); it must be a Tensor or "
                "an indexable multi-output container the loss can consume.",
            )
        result = {**self.loss(output, **preprocessed_batch)}
        result["model"] = cast(Tensor, output)
        return cast(TrainStepOutput, result)


# The precondition for the ``train_step`` division (derived in its backward comment).
# Uses the ``"dp"`` mesh group when one exposes it, else WORLD -- correct when the world
# is a pure data-parallel group.
def _assert_uniform_microbatch_count(accumulated_samples: int) -> None:
    """Verify every data-parallel rank accumulated the same element count."""
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        return

    mesh = global_device_mesh()
    group = (
        mesh.get_group("dp")
        if mesh is not None
        and mesh.mesh_dim_names is not None
        and "dp" in mesh.mesh_dim_names
        else None
    )
    if group is not None and dist.get_world_size(group) <= 1:
        return

    # all_reduce MIN and MAX of the local count; they differ iff some rank
    # accumulated a different number of elements.
    #
    # Built on the BACKEND's device, not the default CPU one: NCCL -- the
    # backend of every multi-GPU run -- reduces only CUDA tensors and rejects
    # a CPU one outright ("No backend type associated with device type cpu").
    # Since this fires on every optimizer step that closes an accumulation
    # window, a CPU tensor here failed the first step of any NCCL run.
    extremes = torch.tensor(
        [accumulated_samples, -accumulated_samples],
        dtype=torch.long,
        device=collective_device(group),
    )
    dist.all_reduce(extremes, op=dist.ReduceOp.MAX, group=group)
    count_max = int(extremes[0].item())
    count_min = -int(extremes[1].item())
    if count_max != count_min:
        raise ValueError(
            "Gradient accumulation requires an equal per-element count across "
            "data-parallel ranks (DDP/FSDP reduce gradients as a MEAN over "
            "ranks, so dividing each rank by its local count only reproduces "
            "the single big-batch gradient when the counts match). Ranks "
            f"accumulated between {count_min} and {count_max} elements; "
            "equalize the per-rank micro-batch element counts.",
        )
