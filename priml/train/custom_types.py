"""Custom types for train module."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    NotRequired,
    Protocol,
    Self,
    TypedDict,
    overload,
    runtime_checkable,
)

from priml.custom_types import CheckpointableProtocol


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from torch import Tensor, nn

    import torch


__all__ = [
    "ActivationMemoizationProtocol",
    "CheckpointerProtocol",
    "Closeable",
    "CudaEventProtocol",
    "EMAProtocol",
    "ExportsHFState",
    "GradientClipProtocol",
    "LossFn",
    "ModelOutput",
    "ModelQuantizationProtocol",
    "OptimizerProtocol",
    "ParallelStrategyProtocol",
    "PhaseTimerProtocol",
    "ProfilerProtocol",
    "TrackerProtocol",
    "TrainStepOutput",
    "TrainStepProtocol",
]


@runtime_checkable
class ModelOutput(Protocol):
    """A model forward result that a loss function can consume.

    The structural contract is intentionally narrow: the output must support
    indexing (``__getitem__``), which a single-output ``Tensor`` satisfies
    trivially and a multi-output container (dict of named tensors, tuple of
    tensors, or a structured output object) satisfies by construction. Values
    that carry no model prediction -- ``None``, scalars, bare callables -- do
    not conform, letting ``train_step`` raise a clear contract error instead of
    silently mis-casting the output to ``Tensor``.
    """

    def __getitem__(self, key: object) -> Any:  # noqa: ANN401 -- The output's schema belongs to the model, not this protocol.  # pyright: ignore[reportExplicitAny,reportAny] -- The output's schema belongs to the model, not this protocol.
        """Index into the model output (per-key tensor or per-position tensor)."""
        ...


class TrainStepOutput(TypedDict):
    """Return type for TrainStep methods.

    Contains loss for backpropagation, model output for metrics, and optional
    scalar metrics for logging.

    ``eval_extra_votes`` (eval only): additional ``(model_output, batch)`` pairs
    the eval harness feeds to each metric via extra ``update`` calls, on top of
    the primary ``model`` + the harness batch. Metrics that accumulate
    candidates (e.g. pass@K voting) thereby see extra votes -- used by WTA eval
    to add each of the K heads' predictions as extra pass@K candidates while the
    primary metrics stay on head 0. Each ``model_output`` and its paired
    ``batch`` rows must align (same row count) like the primary path.
    """

    loss: Tensor

    model: Tensor

    metrics: NotRequired[dict[str, float | Tensor]]

    eval_extra_votes: NotRequired[list[tuple[Tensor, dict[str, object]]]]


if TYPE_CHECKING:
    LossFn = Callable[..., Tensor | TrainStepOutput]


@runtime_checkable
class OptimizerProtocol(CheckpointableProtocol, Protocol):
    """Protocol for optimizers."""

    param_groups: list[dict[str, Any]]  # pyright: ignore[reportExplicitAny] -- torch's own `Optimizer.param_groups` type; `list` is invariant, so anything narrower rejects every torch optimizer.
    """Parameter groups, each carrying its own ``lr``.

    Part of the protocol because the learning rate is set by WRITING here: a
    schedule returns a multiplier and the caller scales each group's
    ``initial_lr`` by it. Every torch optimizer exposes this, which is what
    lets one schedule drive all of them with no adapter."""

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], Tensor | float]) -> Tensor | float: ...

    def step(
        self,
        closure: Callable[[], Tensor | float] | None = None,
    ) -> Tensor | float | None:
        """Perform single optimization step.

        Overloaded to mirror ``torch.optim.Optimizer.step`` exactly. A single
        signature here reads as incompatible with torch's overloaded one, so
        every torch optimizer failed this protocol structurally while
        satisfying it at runtime -- and each site that hit that wrote the same
        suppression rather than the protocol being widened once.

        Args:
          closure: Loss-recomputing closure. The training loop forwards it
            ONLY to optimizers exposing a truthy ``requires_closure`` attribute
            (closure-based ones such as exact-Hessian Newton); a torch
            first-order optimizer *executes* any closure it receives, running a
            wasteful second forward, so the closure is withheld from it.

        Returns:
          loss: Loss value from the closure, or None.

        """
        ...

    def zero_grad(self, set_to_none: bool = False) -> None:
        """Clear gradients.

        Args:
          set_to_none: Set gradients to None instead of zero.

        """
        ...


@runtime_checkable
class EMAProtocol(CheckpointableProtocol, Protocol):
    """Protocol for exponential moving average.

    Attributes:
        shadow_model: Shadow model with EMA'd parameters for evaluation (None if not initialized).
        global_step: Total number of EMA updates applied.
        local_step: Number of EMA updates since last checkpoint.

    """

    shadow_model: nn.Module | None

    global_step: int

    local_step: int

    def __call__(self, model: nn.Module) -> None:
        """Update EMA with current model state."""
        ...

    def apply_to(self, model: nn.Module) -> AbstractContextManager[None]:
        """Swap shadow weights into ``model`` for the context; restore on exit.

        The canonical eval path for every shadow kind: ``"module"`` and
        ``"param_dict"`` both swap in place, so callers never branch on the
        representation (the ``"param_dict"`` kind keeps ``shadow_model`` None).
        NoEMA yields with the live model untouched.

        Args:
          model: Live model whose parameters receive the shadow values.

        Returns:
          context: Context manager whose body sees shadow weights in ``model``.

        """
        ...


@runtime_checkable
class GradientClipProtocol(Protocol):
    """Rescales gradients in place before an update and reports their norm."""

    def __call__(self, parameters: Iterable[Tensor]) -> Tensor:
        """Clip each parameter's ``.grad`` in place.

        Args:
          parameters: Tensors whose ``.grad`` is clipped; one without a
            gradient is skipped.

        Returns:
          norm: The gradients' norm BEFORE clipping, as a tensor, so a caller
            can log it or test it for finiteness without a host sync.

        """
        ...


class CheckpointerProtocol(Protocol):
    """The stepped checkpoint engine: save cadence, resume, overwrite-guard, retention.

    The training loop drives this per step against a *target* (the ``TrainLoop``,
    a ``CheckpointableProtocol``) passed to each call. The engine never parses
    the blob -- the target owns its state-dict structure. The default
    ``Checkpointer`` implements this.
    """

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        """Save ``target`` at ``step`` iff on the save cadence; return whether saved.

        Args:
          target: Target.
          step: Step.

        Returns:
          result: The bool.

        """
        ...

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        """Refresh this process's checkpoint or reject a foreign occupied path.

        Args:
          target: Target.
          step: Step.

        """
        ...

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        """Offer an eval result; return whether it triggered a save.

        Args:
          target: Target.
          step: Step.
          metrics: The eval's metrics by name.

        Returns:
          saved: Whether a checkpoint was written.

        """
        ...

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        """Resume ``target`` per config, then guard overwrites; return whether loaded.

        Resume selection and the overwrite guard are atomic over one inventory
        read. ``guard=False`` skips the guard (e.g. an eval-only run that writes
        nothing). ``max_steps`` bounds the guard's collision prediction.

        Args:
          target: Stateful object to load checkpoint into.
          max_steps: Step limit for collision prediction; used for validation.
          guard: Enable collision detection; False for eval-only runs.

        Returns:
          loaded: True if a checkpoint was found and restored.

        """
        ...

    def available_steps(self) -> list[int]:
        """Ascending steps of all complete checkpoints on disk (for diagnostics).

        Returns:
          result: The list[int].

        """
        ...

    def close(self) -> None:
        """Finish any pending async write and its retention. Call once at run end."""
        ...


class TrackerProtocol(Protocol):
    """Protocol for experiment tracking (TensorBoard, W&B, file, etc.).

    Handles logging metrics and images at a global step. A tracker may defer
    delivery, but ``close`` must drain accepted calls. Code publishing an
    artifact that depends on successful delivery calls
    ``priml.train.tracker.flush_tracker(tracker)`` first; synchronous
    trackers need no special implementation.
    """

    def log_metrics(
        self,
        metrics: Mapping[str, object],
        step: int,
        *,
        prefix: str = "",
    ) -> None:
        """Log metrics at a given step.

        Args:
            metrics: Mapping of metric name -> value. ``prefix`` is prepended to
                each key. The mapping MAY contain non-scalar values (e.g. an
                ``extras`` key carrying a payload); each tracker consumes only
                what it understands and ignores the rest.
            step: Global step number.
            prefix: String prepended to every metric key before logging.

        """
        ...

    def log_images(self, key: str, images: list[object], step: int) -> None:
        """Log images at given step.

        Args:
            key: Media key.
            images: Image-like objects accepted by the tracker backend.
            step: Global step number.

        """
        ...

    def log_notes(self, notes: str) -> None:
        """Set free-text run notes (e.g. the W&B run overview).

        Called once after tracker creation with the experiment's description.
        Trackers that have no notes concept (file, TensorBoard) ignore it; a
        composite forwards it to each child. An explicitly-set note is not
        overwritten.

        Args:
            notes: Free-text description of the run.

        """
        ...

    def close(self) -> None:
        """Drain accepted delivery and cleanup tracker resources."""
        ...


class ProfilerProtocol(Protocol):
    """Protocol for profiling training performance.

    Handles torch profiler (CPU/CUDA) and memory profiling.
    """

    def on_step_start(self, step: int) -> None:
        """Run at the start of each training step.

        Args:
            step: Current global step number.

        """
        ...

    def on_step_end(self, step: int) -> None:
        """Run at the end of each training step.

        Args:
            step: Current global step number.

        """
        ...

    def cleanup(self) -> None:
        """Run at the end of training to clean up profiler resources."""
        ...


class CudaEventProtocol(Protocol):
    """Minimal ``torch.cuda.Event`` surface used for deferred GPU timing."""

    def record(self) -> None:
        """Record one timing sample."""
        ...

    def synchronize(self) -> None:
        """Synchronize."""
        ...

    def elapsed_time(self, end_event: Self) -> float:
        """Elapsed time."""
        ...


class PhaseTimerProtocol(Protocol):
    """The phase-timer surface the train loop and steps consume.

    Satisfied by :class:`~priml.train.profiler.PhaseTimer`. Lets
    ``TrainLoop.Config.phase_timer`` be a ``Makeable[PhaseTimerProtocol]`` --
    uniform with the other component fields (step/dataset/tracker/...) -- instead
    of pinning the concrete config type, so an alternative timer (or a test fake)
    can be substituted.
    """

    @property
    def cuda_events_enabled(self) -> bool:
        """Cuda events enabled."""
        ...

    @property
    def heartbeat_interval_sec(self) -> float:
        """Seconds between phase liveness reports."""
        ...

    @property
    def fault_dump_interval_sec(self) -> float:
        """Seconds without a liveness report before dumping stacks."""
        ...

    def phase(self, name: str) -> AbstractContextManager[None]:
        """Phase."""
        ...

    def measure(self, name: str) -> AbstractContextManager[None]:
        """Measure."""
        ...

    def measure_cuda(self, name: str) -> AbstractContextManager[None]:
        """Measure cuda."""
        ...

    def record(self, name: str, elapsed: float) -> None:
        """Record one timing sample."""
        ...

    def record_cuda_events(
        self,
        name: str,
        start: CudaEventProtocol,
        end: CudaEventProtocol,
    ) -> None:
        """Record cuda events."""
        ...

    def summary(self) -> dict[str, float]:
        """Summarize recorded timings."""
        ...

    def reset_interval(self) -> None:
        """Reset interval."""
        ...

    def publish_interval(
        self,
        tracker: TrackerProtocol | None,
        *,
        step: int,
    ) -> dict[str, float]:
        """Publish interval."""
        ...

    def publish_summary(
        self,
        tracker: TrackerProtocol | None,
        *,
        step: int,
    ) -> dict[str, float]:
        """Publish summary."""
        ...

    def log_summary(self) -> None:
        """Log the timing summary."""
        ...


class ActivationMemoizationProtocol(Protocol):
    """Protocol for activation memory management strategies.

    Strategies control how activations are stored during forward pass
    to reduce memory usage during training. Includes:
    - Full precision storage (no optimization)
    - Recomputation-based checkpointing (delete and recompute)
    - Quantized storage (compress to FP8, upcast for gradients)
    """

    def __call__(self, model: nn.Module) -> None:
        """Apply activation memory strategy to module.

        Args:
            model: Module to apply strategy to.

        """
        ...


@runtime_checkable
class ParallelStrategyProtocol(Protocol):
    """Protocol for parallelism strategies (single-device, FSDP, DDP, HSDP).

    A strategy owns the full placement lifecycle for a module in ``__call__``:
    device assignment, shard application, meta -> real materialization, and
    post-shard ``reset_parameters``. ``device`` is the concrete device this
    rank places parameters on.
    """

    device: torch.device

    def __call__(self, model: nn.Module) -> nn.Module:
        """Place + shard + materialize the model; return the prepared module."""
        ...


class GradientReduction(Protocol):
    """Reduce dense gradients after backward and before the optimizer."""

    def __call__(self, model: nn.Module) -> None:
        """Apply the configured replica reduction to ``model`` gradients."""
        ...


class ModelQuantizationProtocol(Protocol):
    """Protocol for model quantization."""

    def __call__(self, model: nn.Module) -> nn.Module:
        """Apply quantization to model."""
        ...


@runtime_checkable
class Closeable(Protocol):
    """Holds resources -- threads, processes, handles -- its owner must release."""

    def close(self) -> None:
        """Release them; a second call is a no-op."""
        ...


@runtime_checkable
class ExportsHFState(Protocol):
    """A train step whose policy can be written as a Hugging Face checkpoint."""

    @property
    def hf_source(self) -> Path | str | None:
        """The checkpoint the policy came from, local or a Hub repo; None if none.

        Its tokenizer and generation files ship beside each export.
        """
        ...

    def hf_config(self) -> dict[str, object]:
        """Return the ``config.json`` an export of the policy carries."""
        ...

    def hf_state_dict(self) -> Mapping[str, Tensor]:
        """Return the policy's full tensors keyed by Hugging Face name.

        Collective under sharding: every rank calls it and each holds the
        whole policy after.

        Returns:
          state: Every tensor in Hugging Face names, in Hugging Face order. A
            tensor may be built when read, so a reader takes one at a time.

        """
        ...


@runtime_checkable
class TrainStepProtocol(CheckpointableProtocol, Protocol):
    """Protocol for trainable models.

    Defines interface for models with training logic.

    ``**preprocessed_batch`` is ``object`` so an implementation can narrow it to
    the batch it actually takes (``**batch: Tensor``). ``call_eval`` returns
    ``Any`` because the output's schema is the model's, decided by the
    implementation: a step returning a ``Tensor`` or a typed output container
    both satisfy it, and a caller narrows to the model it configured.
    """

    @property
    def global_step(self) -> int:
        """Optimizer updates across the whole run, resumes included.

        Read-only: an implementation derives it from whatever it counts, and a
        caller that could assign it would be able to move the run's position
        out from under the schedule and the stop condition alike.
        """
        ...

    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        """Preprocess batch (move tensors to device, etc.).

        Args:
          batch: Batch.

        Returns:
          result: The dict[str, object].

        """
        ...

    def train_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Compute loss in train mode (no backprop).

        Args:
          **preprocessed_batch: Batch data as kwargs.

        Returns:
          result: Dict with 'loss' and 'model' keys.

        """
        ...

    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Compute loss in eval mode (no backprop).

        Args:
          **preprocessed_batch: Batch data as kwargs.

        Returns:
          result: Dict with 'loss' and 'model' keys.

        """
        ...

    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Train mode + loss + backprop + optimizer step.

        Args:
          **preprocessed_batch: Batch data as kwargs.

        Returns:
          result: Dict with 'loss' and 'model' keys.

        """
        ...

    def call_eval(self, **preprocessed_batch: object) -> Any:  # noqa: ANN401 -- The output's schema is the configured model's, unknown to the protocol.  # pyright: ignore[reportExplicitAny,reportAny] -- The output's schema is the configured model's, unknown to the protocol.
        """Run the evaluation forward pass.

        EMA if available, under inference_mode and autocast.

        Args:
          **preprocessed_batch: Batch data after dataset preprocessing.

        Returns:
          output: Model predictions; schema depends on task.

        """
        ...

    def on_epoch_end(self) -> None:
        """Run at each epoch boundary.

        Steps with gradient accumulation use this to flush or discard a partial
        accumulation so gradients do not mix across epochs. Steps without
        accumulation lifecycle treat it as a no-op.
        """
        ...
