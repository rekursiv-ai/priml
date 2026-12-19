"""The reference TRM train step: pooled ACT, halt training, sparse task table.

Each call seats incoming puzzles in the pool, runs ONE forward over it, and
takes one optimizer step. Everything a recipe varies is an injected piece:
the pool -- its seating, halt training, and feedback carry
(:mod:`~priml.baselines.sudoku.act`) -- the token loss and its reduction
(:mod:`~priml.loss.token`), the body optimizer, and the EMA.
The task table, when the model has one, trains through its own sparse SignSGD.

Training and evaluation honor the configured pool transition boundary: the
default advances carry after the optimizer update, while source recipes can
advance it before backward. Evaluation runs every row to the step cap under
the EMA weights once past warmup; :class:`EvalSignals` additionally packs the
label-free selection signals an offline reranker reads.
:class:`ArcDataParallel` replicates the step across ranks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import field
from functools import partial
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    NotRequired,
    Protocol,
    Self,
    cast,
    override,
)

from configgle import Fig, Makeable, Makes, PartialConfig
from torch import Tensor, nn

import torch
import torch.distributed as dist

from priml.baselines.sudoku.act import (
    ActPool,
    AtomicPool,
    PoolConfig,
    rollout as act_rollout,
)
from priml.loss.act import ACTLoss
from priml.loss.custom_types import Reduction, TokenLoss
from priml.loss.token import CrossEntropyTokens, MeanOverActive, MeanOverBatch
from priml.math.schedules import constant
from priml.model.grid_solver import GridSolver, SingleLatentGridSolver
from priml.model.prefix import SparsePuzzleEmbedding
from priml.optimizers import (
    AdamATan2,
    SignSGD,
    apply_lr_scale,
    apply_lr_schedule,
    cosine_warmup_lr,
    lr_scale,
    remember_initial_lrs,
)
from priml.optimizers.composite import CompositeOptimizer
from priml.optimizers.lr import HasParamGroups
from priml.optimizers.muon import Muon
from priml.train.custom_types import GradientClipProtocol
from priml.train.ema import EMA
from priml.train.grad_clip import total_grad_norm
from priml.train.parallelism import DataParallel, place
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch._inductor import config as inductor_config

    from priml.baselines.arcagi.data import ArcInstanceMetadata
    from priml.model.custom_types import ForwardOutput
    from priml.train.custom_types import OptimizerProtocol, TrainStepOutput
else:
    from wrapt import lazy_import

    # Importing the config imports torch._dynamo: ~750ms a Config reader never needs.
    inductor_config = lazy_import("torch._inductor.config")


class ArcDataParallel(DataParallel):
    """Broadcast initial latents before ACT takes its first carried-state copy."""

    class Config(Makes["ArcDataParallel"], DataParallel.Config):
        """Source-compatible data parallelism with eager state synchronization."""

    @override
    def __call__(self, model: nn.Module) -> nn.Module:
        """Place and broadcast every parameter and buffer before replication."""
        model = place(model, self.device)
        source = dist.get_global_rank(self.process_group, 0)
        with torch.no_grad():
            for tensor in [*model.parameters(), *model.buffers()]:
                dist.broadcast(tensor, src=source, group=self.process_group)
        return super().__call__(model)


class EvalSignals:
    """Pack label-free selection signals ahead of the predicted grid.

    Columns ``[halt, logprob, stability, *preds]``; with ``per_step`` also
    ``converge_step, n_changes, *halt_step[K], *correct_step[K]`` before the
    grid, K the step cap. Column 0 stays the halt vote, so pass@K is unchanged.
    """

    class Config(Fig["EvalSignals"]):
        """Which signals to pack."""

        per_step: bool = False
        """Also pack the per-step halt and exact-match trajectory."""

        color_offset: int = 2
        """First token counted by the mean log-prob (the candidate's cells)."""

    def __init__(self, config: Config) -> None:
        self.per_step = config.per_step
        self.color_offset = config.color_offset

    def header_width(self, max_steps: int) -> int:
        """Return the columns packed ahead of the grid, halt vote included."""
        return 3 + (2 + 2 * max_steps if self.per_step else 0)

    def mean_token_logprob(self, logits: Tensor, tokens: Tensor) -> Tensor:
        """Return the ``[B]`` mean log-prob of ``tokens`` over their colored cells."""
        logp = logits.float().log_softmax(dim=-1)
        token_logp = logp.gather(-1, tokens.unsqueeze(-1).long()).squeeze(-1)
        colored = tokens >= self.color_offset
        counts = colored.sum(dim=-1).clamp(min=1)
        return (token_logp * colored).sum(dim=-1) / counts


# The pool slot is typed by what it must do, so a streaming pool fits too; ty infers a
# bare ``AtomicPool.Config`` factory through its ``Makes`` base and rejects it.
def _atomic_pool() -> PoolConfig:
    """Return the reference seating."""
    return AtomicPool.Config()


class PoolTransition(Protocol):
    """Choose when the pooled carry and halt decision advance."""

    def before_backward(self, advance: Callable[[], None]) -> None:
        """Run a pool transition before backward, when the policy requires it."""
        ...

    def after_optimizer(self, advance: Callable[[], None]) -> None:
        """Run a pool transition after the update, when the policy requires it."""
        ...


def scale_body_optimizer_lr(
    body: HasParamGroups,
    sparse: HasParamGroups | None,
    scale: float,
    schedule: Callable[[float], float],
) -> None:
    """Scale the body optimizer, preserving the reference-step default.

    Args:
      body: Dense optimizer groups to scale.
      sparse: Sparse optimizer, unused by the legacy policy.
      scale: Multiplier computed by the legacy step schedule.
      schedule: Direct rate function, unused by the legacy policy.

    """
    del sparse, schedule
    apply_lr_scale([body], scale)


def apply_direct_schedule_to_body_and_sparse_optimizer_lrs(
    body: HasParamGroups,
    sparse: HasParamGroups | None,
    scale: float,
    schedule: Callable[[float], float],
) -> None:
    """Apply direct scheduled rates to body and sparse optimizer groups.

    Args:
      body: Dense optimizer groups to update.
      sparse: Optional sparse optimizer groups to update.
      scale: Legacy schedule multiplier, unused by direct application.
      schedule: Direct function applied to each group's initial rate.

    """
    del scale
    apply_lr_schedule([body], schedule)
    if sparse is not None:
        remember_initial_lrs([sparse])
        apply_lr_schedule([sparse], schedule)


class GradientReduction(Protocol):
    """Reduce dense gradients after backward and before the optimizer."""

    def __call__(self, model: nn.Module) -> None:
        """Apply the configured replica reduction to ``model`` gradients."""
        ...


class MetricReporter(Protocol):
    """Turn raw step metrics into values the generic loop can log directly."""

    def __call__(self, metrics: Mapping[str, Tensor | float]) -> dict[str, float]:
        """Return already reduced, normalized scalar metrics."""
        ...


class AfterOptimizerPoolTransition:
    """Preserve the reference pooled step's post-update pool transition."""

    class Config(
        Makes["AfterOptimizerPoolTransition"],
        Fig["AfterOptimizerPoolTransition"],
    ):
        """No parameters."""

    def __init__(self, config: Config) -> None:
        del config

    def before_backward(self, advance: Callable[[], None]) -> None:
        """Leave carried state untouched until the optimizer has stepped."""
        del advance

    def after_optimizer(self, advance: Callable[[], None]) -> None:
        """Advance carry after the update."""
        advance()


class BeforeBackwardPoolTransition:
    """Advance source ACT carry and halting before the backward pass."""

    class Config(
        Makes["BeforeBackwardPoolTransition"],
        Fig["BeforeBackwardPoolTransition"],
    ):
        """No parameters."""

    def __init__(self, config: Config) -> None:
        del config

    def before_backward(self, advance: Callable[[], None]) -> None:
        """Advance source pool state before backward begins."""
        advance()

    def after_optimizer(self, advance: Callable[[], None]) -> None:
        """Leave the already advanced state unchanged after the update."""
        del advance


class PooledActTrainStep(TrainStep):
    """One pooled ACT step of the reference TRM recipe; see the module docstring."""

    class Config(
        Makes["PooledActTrainStep"],
        TrainStep.Config[GridSolver.Config],
        kw_only=True,
    ):
        """Pool, halting, loss, schedule, and the sparse table's optimizer."""

        model: GridSolver.Config = field(default_factory=GridSolver.Config)
        """Network to train."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=lambda: AdamATan2.Config(
                lr=1e-4,
                betas=(0.9, 0.95),
                weight_decay=0.1,
            ),
        )
        """Body optimizer; the task table is buffers, so it is never in it."""

        sparse_optimizer: SignSGD.Config = field(
            default_factory=lambda: SignSGD.Config(lr=1e-2, weight_decay=0.1),
        )
        """Updates the rows of a sparse task table; unused without one."""

        optimizer_lr_policy: Callable[
            [HasParamGroups, HasParamGroups | None, float, Callable[[float], float]],
            None,
        ] = scale_body_optimizer_lr
        """Selects optimizer groups and schedule arithmetic for each update."""

        compile: (
            Makeable[Callable[[Callable[..., object]], Callable[..., object]]] | None
        ) = None
        """Must stay ``None``: the step calls ``net`` directly, never ``__call__``,
        so a whole-model compile would be ignored. ``model.compile_core``
        compiles the recurrent core instead."""

        dtype_autocast: torch.dtype | None = torch.bfloat16
        """Autocast dtype for forwards; ``None`` runs full precision."""

        pool: PoolConfig = field(default_factory=_atomic_pool)
        """Slot seating, halt training, and the optional feedback carry."""

        pool_transition: Makeable[PoolTransition] = field(
            default_factory=AfterOptimizerPoolTransition.Config,
        )
        """Side-effect boundary for carrying latents and deciding halting."""

        ema_initialization: Callable[[EMA, nn.Module], None] | None = None
        """Optionally initialize an EMA shadow when this step is constructed."""

        gradient_reduction: Makeable[GradientReduction] | None = None
        """Optional post-backward reducer for manually synchronized replicas."""

        metric_reporter: Makeable[MetricReporter] | None = None
        """Optional conversion for raw metrics needing non-mean aggregation."""

        token_loss: Makeable[TokenLoss] = field(
            default_factory=CrossEntropyTokens.Config,
        )
        """Per-token loss."""

        objective: Makeable[ACTLoss] | None = None
        """Optional sequence-normalized token plus summed ACT halt objective."""

        reduction: Makeable[Reduction] = field(default_factory=MeanOverActive.Config)
        """How per-sample training losses become one number."""

        signals: EvalSignals.Config | None = None
        """Extra evaluation columns for offline reranking."""

        ignore_label_id: int = -100
        """Label excluded from the loss and from correctness."""

        total_train_steps: int = 36_000
        """Schedule horizon."""

        backward_loss_scale: float = 1.0
        """Scale the objective before backward; metrics keep their raw values."""

        lr_step_offset: int = 0
        """Offset the optimizer schedule step when a recipe counts updates from one."""

        warmup_steps: int = 0
        """Linear warmup before the cosine decay."""

        lr_min_ratio: float = 0.0
        """Cosine floor as a fraction of each base rate; 1 holds it constant."""

        clip: Makeable[GradientClipProtocol] | None = None
        """Clips the body's gradients before each update; ``None`` measures
        them only at the logging interval."""

        grad_clip_foreach: bool | None = True
        """Fused kernels of the logged norm when ``clip`` is empty; a clip
        carries its own. ``None`` or ``False`` on MPS, which has none."""

        emulate_precision_casts: bool = False
        """Keep the compiled core at evaluation, with Inductor emulating casts.

        Off, evaluation runs the model eagerly: a compiled bfloat16 autocast
        graph elides autocast's rounding casts and a long carried rollout
        compounds it. The flag is process-global in Inductor and must be set
        before the model is built, so the first trace captures it."""

        log_body_norms: bool = True
        """Report gradient and parameter norms."""

        norm_log_interval: int = 10
        """Steps between parameter-norm reports (and step 1)."""

        @override
        def finalize(self) -> Self:
            pool = self.pool
            pool.grid_len = self.model.grid_len
            pool.seq_len = self.model.total_seq_len
            pool.channels_hidden = self.model.channels_in
            if pool.dtype is None:
                pool.dtype = (
                    self.model.forward_dtype
                    if isinstance(self.model, SingleLatentGridSolver.Config)
                    else self.model.dtype
                )
            if (
                isinstance(self.reduction, MeanOverBatch.Config)
                and self.reduction.batch_size == -1
            ):
                self.reduction.batch_size = pool.batch_size
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if config.compile is not None:
            raise ValueError(
                "PooledActTrainStep never calls the compiled model; set "
                "model.compile_core to compile the recurrent core instead.",
            )
        if config.accumulate_grad_batches != 1:
            raise ValueError("PooledActTrainStep requires accumulate_grad_batches=1.")
        if config.skip_step_on_nonfinite_grad:
            raise ValueError(
                "PooledActTrainStep does not support skip_step_on_nonfinite_grad.",
            )
        if config.lr_schedule != PartialConfig(constant):
            raise ValueError(
                "PooledActTrainStep uses its own schedule fields; "
                "lr_schedule must keep the generic constant default.",
            )
        objective = None if config.objective is None else config.objective.make()
        if objective is not None and objective.ignore_index != config.ignore_label_id:
            raise ValueError(
                "PooledActTrainStep.ignore_label_id must match ACTLoss.ignore_index.",
            )
        inductor_config.emulate_precision_casts = config.emulate_precision_casts
        super().__init__(config)
        self.config: PooledActTrainStep.Config = config  # pyrefly: ignore[bad-override-mutable-attribute] -- Narrowed to this class's own config; nothing assigns the base's.
        self.pool: ActPool = config.pool.make()
        self.pool.to(self.device)
        self.pool_transition: PoolTransition = config.pool_transition.make()
        self.gradient_reduction = (
            None
            if config.gradient_reduction is None
            else config.gradient_reduction.make()
        )
        self.metric_reporter = (
            None if config.metric_reporter is None else config.metric_reporter.make()
        )
        self.token_loss: TokenLoss = config.token_loss.make()
        self.objective = objective
        self.reduction: Reduction = config.reduction.make()
        self.signals = None if config.signals is None else config.signals.make()
        self._prefix_metadata: dict[str, Tensor] | None = None
        table = self.puzzle_table
        self.sparse_optimizer = (
            None
            if table is None
            else config.sparse_optimizer.make()(
                [{"params": list(table.buffers()), "sparse_embedding": True}],
            )
        )
        if config.ema_initialization is not None:
            assert isinstance(self.ema, EMA)
            config.ema_initialization(self.ema, self.model)

    @override
    def build_optimizer(self, model: nn.Module) -> OptimizerProtocol:
        """Freeze an untrained halt head first, so no optimizer claims it."""
        if self.config.pool.halting is None:
            for parameter in cast(GridSolver, model).halt_head.parameters():
                parameter.requires_grad_(False)
        return super().build_optimizer(model)

    @property
    def net(self) -> GridSolver:
        """The model under its concrete type."""
        return cast(GridSolver, self.model)

    @property
    def puzzle_table(self) -> SparsePuzzleEmbedding | None:
        """The sparse per-task table in the model's prefix, if any."""
        prefix = self.net.prefix
        if prefix is None:
            return None
        for part in prefix.modules():
            if isinstance(part, SparsePuzzleEmbedding):
                return part
        return None

    def bind_instance_metadata(
        self,
        metadata: Sequence[ArcInstanceMetadata | None],
    ) -> None:
        """Bind source semantics for each stable instance id.

        Args:
          metadata: Row zero is padding; other rows map instance ids to their
            semantic task, augmentation, and nine color-slot indices.

        """
        self._prefix_metadata = {
            "category_indices": torch.tensor(
                [0 if row is None else row.task_id for row in metadata],
                dtype=torch.int64,
                device=self.device,
            ),
            "augmentation_indices": torch.tensor(
                [0 if row is None else row.dih_idx for row in metadata],
                dtype=torch.int64,
                device=self.device,
            ),
            "slot_permutation": torch.tensor(
                [(0,) * 9 if row is None else row.colorperm_slots for row in metadata],
                dtype=torch.int64,
                device=self.device,
            ),
        }

    @property
    def ema_shadow(self) -> dict[str, Tensor] | None:
        """Name-keyed EMA weights, or None when no EMA is configured."""
        return self.ema.shadow_params if isinstance(self.ema, EMA) else None

    @override
    def train_step(self, **batch: object) -> TrainStepOutput:
        """Seat and update one pooled batch at the configured transition boundary.

        Args:
          **batch: ``media``, ``label``, and optionally ``valid_count`` and
            ``puzzle_identifiers``.

        Returns:
          result: ``loss``, a ``model`` probe slice, and scalar metrics.

        """
        media, labels = batch["media"], batch["label"]
        assert isinstance(media, Tensor)
        assert isinstance(labels, Tensor)
        valid = batch.get("valid_count", media.shape[0])
        assert isinstance(valid, int)
        ids = batch.get("puzzle_identifiers")
        if ids is not None and not isinstance(ids, Tensor):
            raise TypeError(f"puzzle_identifiers must be a Tensor; got {type(ids)}.")
        pool = self.pool
        active = pool.refill(
            self.net.init_latents,
            media=media,
            labels=labels,
            valid_count=valid,
            puzzle_ids=ids,
            ignore_label_id=self.config.ignore_label_id,
        )
        # These values become saved autograd inputs. A before-backward pool
        # transition may mutate the backing buffers while releasing slots.
        active_slots = active.clone()
        labels = pool.labels.clone()
        inputs = pool.inputs.clone()
        z_slow = pool.z_slow.clone()
        z_fast = pool.z_fast.clone()
        self._before_forward(active_slots)
        self.model.train()
        if pool.carry is not None:
            self.net.set_feedback(pool.feedback.clone())
        with self._autocast():
            out = self.net(
                inputs,
                z_slow,
                z_fast,
                collect_intermediates=False,
                **self._prefix_kwargs(pool.puzzle_ids),
            )
        loss, metrics, correctness = self._train_loss(
            out.logits,
            halt=out.halt,
            labels=labels,
            active=active_slots,
        )
        objective_loss = loss
        loss = loss * self.config.backward_loss_scale
        if pool.carry is not None:
            with torch.no_grad():
                metrics["feedback_corrupt_frac"] = pool.advance_feedback(out.logits)
        advance_pool = partial(self._advance_pool, out=out, active=active_slots)
        self.pool_transition.before_backward(advance_pool)
        loss.backward()
        self._update(metrics)
        self.pool_transition.after_optimizer(advance_pool)
        halted = pool.halted_this_step()
        if correctness is not None and halted is not None:
            # The reference definition: score only slots halting this step.
            scored = halted & active_slots & (correctness.loss_counts > 0)
            metrics.update(
                _accuracy_metrics(
                    correctness,
                    halt=out.halt,
                    scored=scored,
                    steps=pool.steps,
                ),
            )
            metrics["halted_frac"] = scored.float().mean()
            if self.metric_reporter is not None and self.objective is not None:
                metrics.update(
                    self._raw_act_metrics(
                        correctness,
                        halt=out.halt,
                        active=active_slots,
                        halted=halted,
                        lm_loss=cast(Tensor, metrics["lm_loss"]),
                        halt_loss=cast(Tensor, metrics["q_halt_loss"]),
                    ),
                )
        reported_metrics = (
            metrics if self.metric_reporter is None else self.metric_reporter(metrics)
        )
        result: TrainStepOutput = {
            "loss": (
                objective_loss / pool.config.batch_size
                if self.objective is not None
                else loss
            )
            .detach()
            .unsqueeze(0),
            "model": out.logits[:1, :1].detach(),
            "metrics": cast(dict[str, float | Tensor], reported_metrics),
        }
        return result

    @override
    def eval_loss(self, **batch: object) -> TrainStepOutput:
        """Roll every row to the step cap and score the final prediction.

        Args:
          **batch: ``media`` and optionally ``label``, ``valid_count``, and
            ``puzzle_identifiers``.

        Returns:
          result: ``loss`` (token plus weighted halt term), the packed
            ``[halt, (signals), *preds]`` model output, and metrics.

        """
        media = batch["media"]
        assert isinstance(media, Tensor)
        valid = batch.get("valid_count", media.shape[0])
        assert isinstance(valid, int)
        rows = media.shape[0]
        if valid == 0:
            header = (
                1
                if self.signals is None
                else self.signals.header_width(self.pool.config.max_steps)
            )
            return _empty_eval(
                rows,
                header + self.net.config.grid_len,
                self.device,
                signals=self.signals is not None,
            )
        if "label" not in batch:
            if self.signals is not None:
                raise ValueError("Label-free evaluation cannot produce label signals.")
            with self._eval_weights(), self._eval_compile():
                self.model.eval()
                with torch.inference_mode(), self._autocast():
                    logits, halt = act_rollout(
                        self.net,
                        media=media,
                        max_steps=self.pool.config.max_steps,
                        carry=self.pool.carry,
                        prefix_kwargs=self._prefix_kwargs(
                            batch.get("puzzle_identifiers"),
                        ),
                    )
                    predictions = logits.argmax(dim=-1)
                    return {
                        "loss": torch.zeros(1, device=self.device),
                        "model": torch.cat(
                            [halt.reshape(rows, 1).float(), predictions.float()],
                            dim=-1,
                        ),
                        "metrics": {"q_continue_loss": 0.0},
                    }
        labels = batch["label"]
        assert isinstance(labels, Tensor)
        with self._eval_weights(), self._eval_compile():
            self.model.eval()
            with torch.inference_mode(), self._autocast():
                rollout = self._rollout(media, labels, batch.get("puzzle_identifiers"))
                logits, halt = rollout.logits, rollout.halt
                preds = logits.argmax(dim=-1)
                target = labels[:valid]
                counted = target != self.config.ignore_label_id
                cell_correct = (preds[:valid] == target) & counted
                loss_counts = counted.sum(dim=-1)
                solved = (cell_correct.sum(dim=-1) == loss_counts) & (loss_counts > 0)
                per_token = self.token_loss(
                    logits[:valid],
                    target,
                    ignore_index=self.config.ignore_label_id,
                )
                per_sample = per_token.sum(dim=-1) / loss_counts.clamp(min=1)
                every = torch.ones(valid, dtype=torch.bool, device=self.device)
                lm_loss = MeanOverActive(MeanOverActive.Config())(
                    per_sample,
                    active=every,
                )
                halt_v = halt[:valid]
                halt_loss = nn.functional.binary_cross_entropy_with_logits(
                    halt_v,
                    solved.to(halt_v.dtype),
                )
                per_sample_cell = cell_correct.float().sum(dim=-1) / loss_counts.clamp(
                    min=1,
                )
                metrics: dict[str, float | Tensor] = {
                    "lm_loss": lm_loss.detach(),
                    "q_halt_loss": halt_loss.detach(),
                    "cell_accuracy": per_sample_cell.mean().item(),
                    "cell_weighted_accuracy": cell_correct.sum().item()
                    / max(1, int(loss_counts.sum().item())),
                    "exact_accuracy": solved.float().mean().item(),
                    "q_halt_accuracy": ((halt_v >= 0) == solved).float().mean().item(),
                    "act_steps": float(self.pool.config.max_steps),
                    "q_continue_loss": 0.0,
                }
        total = lm_loss + self._halt_weight() * halt_loss
        columns = [halt.reshape(rows, 1).float()]
        if self.signals is not None:
            stability = (rollout.stable_run + 1.0) / self.pool.config.max_steps
            columns += [
                self.signals.mean_token_logprob(logits, preds).reshape(rows, 1).float(),
                stability.reshape(rows, 1).float(),
            ]
            if self.signals.per_step:
                columns += [
                    rollout.converge_step.reshape(rows, 1).float(),
                    rollout.n_changes.reshape(rows, 1).float(),
                    torch.stack(rollout.halt_steps, dim=1).float(),
                    torch.stack(rollout.correct_steps, dim=1).float(),
                ]
            metrics["grid_stable_frac"] = stability[:valid].mean().item()
        return {
            "loss": total.detach().reshape(1).float(),
            "model": torch.cat([*columns, preds.float()], dim=-1),
            "metrics": metrics,
        }

    @override
    def train_loss(self, **batch: object) -> TrainStepOutput:
        """Score a batch exactly as evaluation does."""
        return self.eval_loss(**batch)

    @override
    def call_eval(self, *args: object, **batch: object) -> Tensor:
        """Return the rollout's final logits under the live weights."""
        if args:
            raise ValueError("Expected no positional arguments.")
        media = batch["media"]
        assert isinstance(media, Tensor)
        self.model.eval()
        with self._eval_compile(), torch.inference_mode(), self._autocast():
            return act_rollout(
                self.net,
                media=media,
                max_steps=self.pool.config.max_steps,
                carry=self.pool.carry,
                prefix_kwargs=self._prefix_kwargs(batch.get("puzzle_identifiers")),
            )[0]

    @override
    def on_epoch_end(self) -> None:
        """Do nothing: this step accumulates nothing across a boundary."""

    class StateDict(TrainStep.StateDict):
        """Base state plus the dedicated generators and the sparse optimizer."""

        halt_rng: NotRequired[Tensor]
        corruption_rng: NotRequired[Tensor]
        sparse_optimizer: NotRequired[Mapping[str, object]]

    @override
    def state_dict(self) -> StateDict:
        """Extend the base state; in-flight pool slots are deliberately excluded."""
        state: PooledActTrainStep.StateDict = {**super().state_dict()}  # pyrefly: ignore[open-unpacking] -- The spread TypedDict is open; none of its extra keys collide here.
        if self.pool.halting is not None:
            state["halt_rng"] = self.pool.halting.generator.get_state()
        if self.pool.carry is not None:
            state["corruption_rng"] = self.pool.carry.generator.get_state()
        if self.sparse_optimizer is not None:
            state["sparse_optimizer"] = self.sparse_optimizer.state_dict()
        return state

    @override
    def load_state_dict(
        self,
        state_dict: Mapping[str, object],
        *,
        strict: bool = True,
        load_optimizer: bool = True,
        remap: Callable[[Mapping[str, Tensor]], Mapping[str, Tensor]] | None = None,
    ) -> None:
        """Restore state produced by :meth:`state_dict`."""
        super().load_state_dict(
            state_dict,
            strict=strict,
            load_optimizer=load_optimizer,
            remap=remap,
        )
        self.pool.reset()
        state = cast(PooledActTrainStep.StateDict, state_dict)
        # ``set_state`` accepts only a CPU byte tensor.
        if self.pool.halting is not None and "halt_rng" in state:
            self.pool.halting.generator.set_state(state["halt_rng"].cpu())
        if self.pool.carry is not None and "corruption_rng" in state:
            self.pool.carry.generator.set_state(state["corruption_rng"].cpu())
        if (
            load_optimizer
            and self.sparse_optimizer is not None
            and "sparse_optimizer" in state
        ):
            self.sparse_optimizer.load_state_dict(dict(state["sparse_optimizer"]))

    def _prefix_kwargs(self, identifiers: object) -> dict[str, Tensor]:
        """Return ``identifiers`` as prefix arguments when the model has a table."""
        if self._prefix_metadata is not None:
            if not isinstance(identifiers, Tensor):
                raise TypeError("Source prefix metadata needs puzzle_identifiers.")
            rows = identifiers.to(device=self.device, dtype=torch.int64)
            return {
                "category_indices": self._prefix_metadata["category_indices"][rows],
                "augmentation_indices": self._prefix_metadata["augmentation_indices"][
                    rows
                ],
                "slot_permutation": self._prefix_metadata["slot_permutation"][rows],
                "puzzle_identifiers": rows,
            }
        if self.puzzle_table is None:
            return {}
        if not isinstance(identifiers, Tensor):
            raise TypeError("A model with a task table needs puzzle_identifiers.")
        return {"puzzle_identifiers": identifiers.clone()}

    # Anything built here enters autograd before the forward's graph, so its gradients
    # accumulate first -- part of the numerics, not just the order of side effects.
    def _before_forward(self, active: Tensor) -> None:
        """Run work between seating and the forward; a no-op here."""
        del active

    def _advance_pool(self, *, out: ForwardOutput, active: Tensor) -> None:
        """Store carried latents and release slots using this forward's halt."""
        pool = self.pool
        pool.update_carry(z_slow=out.z_slow, z_fast=out.z_fast, active=active)
        pool.release(
            self.net.init_latents,
            halt=pool.halt_mask(out.halt),
            active=active,
        )

    def _halt_weight(self) -> float:
        halting = self.pool.halting
        return 0.0 if halting is None else halting.weight

    def _train_loss(
        self,
        logits: Tensor,
        *,
        halt: Tensor,
        labels: Tensor,
        active: Tensor,
    ) -> tuple[Tensor, dict[str, float | Tensor], _Correctness | None]:
        """Token loss plus the halt term; returns the correctness it scored."""
        if self.objective is not None:
            output = self.objective(
                logits=logits,
                labels=labels,
                halt_logits=halt,
                active=active,
            )
            counted = (labels != self.objective.ignore_index) & active.unsqueeze(-1)
            is_correct = (logits.argmax(dim=-1) == labels) & counted
            correctness = _Correctness(
                is_correct,
                output.loss_counts,
                output.correct.to(torch.float32),
            )
            return (
                output.loss,
                {
                    "lm_loss": output.lm_loss.detach(),
                    "q_halt_loss": output.halt_loss.detach(),
                },
                correctness,
            )
        ignore = self.config.ignore_label_id
        per_token = self.token_loss(logits, labels, ignore_index=ignore)
        counted = (labels != ignore).sum(dim=-1).clamp(min=1)
        lm_loss = self.reduction(per_token.sum(dim=-1) / counted, active=active)
        metrics: dict[str, float | Tensor] = {
            "lm_loss": lm_loss.detach(),
            "q_continue_loss": 0.0,
        }
        halting = self.pool.halting
        if halting is None:
            return lm_loss, metrics, None
        with torch.no_grad():
            valid_mask = labels != ignore
            is_correct = (logits.argmax(dim=-1) == labels) & valid_mask
            loss_counts = valid_mask.sum(dim=-1)
            correct = (
                (is_correct.sum(dim=-1) == loss_counts) & (loss_counts > 0)
            ).float()
        per_sample = nn.functional.binary_cross_entropy_with_logits(
            halt,
            correct,
            reduction="none",
        )
        per_sample = torch.where(active, per_sample, torch.zeros_like(per_sample))
        halt_loss = per_sample.sum() / active.sum().clamp(min=1)
        metrics["q_halt_loss"] = halt_loss.detach()
        correctness = _Correctness(is_correct, loss_counts, correct)
        # Every active slot, counting this step before the carry advances.
        scored = _accuracy_metrics(
            correctness,
            halt=halt,
            scored=active & (loss_counts > 0),
            steps=self.pool.steps + 1,
        )
        metrics.update(scored)
        metrics.update({f"active_{k}": v for k, v in scored.items()})
        loss = lm_loss + halting.weight * halt_loss
        return loss, metrics, correctness

    def _raw_act_metrics(
        self,
        correctness: _Correctness,
        *,
        halt: Tensor,
        active: Tensor,
        halted: Tensor,
        lm_loss: Tensor,
        halt_loss: Tensor,
    ) -> dict[str, Tensor]:
        """Return source ACT metric numerators before distributed normalization."""
        counts = correctness.loss_counts
        scored = halted & active & (counts > 0)
        per_sample_accuracy = (
            correctness.is_correct.float() / counts.clamp_min(1).unsqueeze(-1)
        ).sum(dim=-1)
        return {
            "count": scored.sum().detach(),
            "accuracy": torch.where(
                scored,
                per_sample_accuracy,
                torch.zeros_like(per_sample_accuracy),
            )
            .sum()
            .detach(),
            "exact_accuracy": (scored & correctness.correct.bool()).sum().detach(),
            "q_halt_accuracy": (scored & ((halt >= 0) == correctness.correct.bool()))
            .sum()
            .detach(),
            "steps": torch.where(scored, self.pool.steps, 0).sum().detach(),
            "lm_loss": lm_loss.detach(),
            "q_halt_loss": halt_loss.detach(),
        }

    def _update(self, metrics: dict[str, float | Tensor]) -> None:
        """Clip, schedule, step both optimizers, zero, and advance the EMA."""
        config = self.config
        if self.gradient_reduction is not None:
            self.gradient_reduction(self.model)
        # The task table is buffers, so every trainable parameter is body.
        body = [p for p in self.model.parameters() if p.requires_grad]
        step = self.global_step + 1
        log_norms = config.log_body_norms and (
            step == 1 or step % config.norm_log_interval == 0
        )
        grad_norm: Tensor | None = None
        if self.clip is not None:
            grad_norm = self.clip(body)
        elif log_norms:
            grad_norm = total_grad_norm(body, foreach=config.grad_clip_foreach)
        if config.log_body_norms and grad_norm is not None:
            metrics["grad_norm"] = grad_norm.detach()
        if log_norms:
            metrics["param_norm"] = (
                torch.stack([p.detach().norm(2.0) for p in body]).norm(2.0).detach()
            )
        with self.timer_step:
            step = self.global_step + config.lr_step_offset
            scale = lr_scale(
                step,
                config.total_train_steps,
                config.warmup_steps,
                config.lr_min_ratio,
            )
            schedule = partial(
                cosine_warmup_lr,
                step=step,
                total_steps=config.total_train_steps,
                warmup_steps=config.warmup_steps,
                min_ratio=config.lr_min_ratio,
            )
            config.optimizer_lr_policy(
                self.optimizer,
                self.sparse_optimizer,
                scale,
                schedule,
            )
            metrics["lr"] = self.optimizer.param_groups[0]["lr"]
            muon = _first_muon(self.optimizer)
            if muon is not None:
                metrics["muon_lr"] = muon.param_groups[0]["lr"]
            table = self.puzzle_table
            if (
                self.sparse_optimizer is not None
                and table is not None
                and table.local_weights.grad is not None
            ):
                self.sparse_optimizer.step_sparse_embedding(
                    table.local_weights.grad.detach(),
                    table.local_ids.detach(),
                )
                table.local_weights.grad = None
            self.optimizer.step()
            self.model.zero_grad(set_to_none=True)
            self.ema(self.model)

    def _rollout(
        self,
        media: Tensor,
        labels: Tensor | None,
        identifiers: object,
    ) -> _Rollout:
        """Run ``max_steps`` full forwards, carrying latents and feedback."""
        kwargs = self._prefix_kwargs(identifiers)
        rows = media.shape[0]
        z_slow, z_fast = self.net.init_latents(rows)
        carry = self.pool.carry
        feedback = media if carry is not None else None
        rollout = _Rollout(rows=rows, device=self.device)
        # Per-step correctness needs labels; ``call_eval`` has none to give.
        trajectory = (
            labels if self.signals is not None and self.signals.per_step else None
        )
        for index in range(self.pool.config.max_steps):
            if feedback is not None:
                self.net.set_feedback(feedback)
            out = self.net(media, z_slow, z_fast, collect_intermediates=False, **kwargs)
            z_slow, z_fast = out.z_slow, out.z_fast
            rollout.record(
                out.logits,
                out.halt,
                index=index,
                trajectory_labels=trajectory,
                ignore_label_id=self.config.ignore_label_id,
            )
            if carry is not None:
                feedback = carry.decode(out.logits, media=media)
        return rollout

    # Strictly past: the shadow is seeded by the train step AT the boundary,
    # which runs after that step's evaluation.
    def _eval_weights(self) -> AbstractContextManager[None]:
        ema = self.ema
        if isinstance(ema, EMA) and self.global_step > ema.update_after_step:
            return ema.apply_to(self.model)
        return nullcontext()

    def _eval_compile(self) -> AbstractContextManager[None]:
        return self.net.eager(enabled=not self.config.emulate_precision_casts)

    def _autocast(self) -> torch.amp.autocast:
        return torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.config.dtype_autocast,
            enabled=self.config.dtype_autocast is not None,
            cache_enabled=False,
        )


class _Rollout:
    """Final outputs and per-step signals of one evaluation rollout."""

    def __init__(self, *, rows: int, device: torch.device) -> None:
        self.logits = torch.empty(0, device=device)
        self.halt = torch.empty(0, device=device)
        self.previous: Tensor | None = None
        self.stable_run = torch.zeros(rows, device=device)
        self.n_changes = torch.zeros(rows, device=device)
        self.converge_step = torch.ones(rows, device=device)
        self.halt_steps: list[Tensor] = []
        self.correct_steps: list[Tensor] = []

    def record(
        self,
        logits: Tensor,
        halt: Tensor,
        *,
        index: int,
        trajectory_labels: Tensor | None,
        ignore_label_id: int,
    ) -> None:
        """Keep this step's outputs and update the stability counters.

        Args:
          logits: ``[B, grid_len, V]`` this step's predictions.
          halt: ``[B]`` halt logits.
          index: Zero-based step.
          trajectory_labels: Labels scoring the per-step trajectory; ``None``
            records stability only.
          ignore_label_id: Label that counts as correct anywhere.

        """
        self.logits, self.halt = logits, halt
        pred = logits.argmax(dim=-1)
        if self.previous is not None:
            same = (pred == self.previous).all(dim=-1)
            self.stable_run = torch.where(
                same,
                self.stable_run + 1.0,
                torch.zeros_like(self.stable_run),
            )
            if trajectory_labels is not None:
                self.n_changes = self.n_changes + (~same).float()
                self.converge_step = torch.where(
                    ~same,
                    float(index + 1),
                    self.converge_step,
                )
        self.previous = pred
        if trajectory_labels is not None:
            self.halt_steps.append(halt)
            self.correct_steps.append(
                (
                    (pred == trajectory_labels) | (trajectory_labels == ignore_label_id)
                ).all(dim=-1),
            )


class _Correctness(NamedTuple):
    """Per-cell and per-slot correctness the halt target was built from."""

    is_correct: Tensor
    """``[B, S]`` correct counted cells."""

    loss_counts: Tensor
    """``[B]`` counted cells per slot."""

    correct: Tensor
    """``[B]`` float 1 where every counted cell is correct."""


def _accuracy_metrics(
    correctness: _Correctness,
    *,
    halt: Tensor,
    scored: Tensor,
    steps: Tensor,
) -> dict[str, float | Tensor]:
    """Cell, exact, and halt accuracy plus depth over the ``scored`` slots."""
    is_correct, loss_counts, correct = correctness
    n = scored.sum().clamp(min=1)
    per_cell = (is_correct.float() / loss_counts.clamp_min(1).unsqueeze(-1)).sum(dim=-1)
    return {
        "cell_accuracy": torch.where(scored, per_cell, torch.zeros_like(correct)).sum()
        / n,
        "exact_accuracy": (scored & correct.bool()).float().sum() / n,
        "q_halt_accuracy": (scored & ((halt >= 0) == correct.bool())).float().sum() / n,
        "act_steps": torch.where(scored, steps, torch.zeros_like(steps)).float().sum()
        / n,
    }


def _first_muon(optimizer: object) -> Muon | None:
    """Return a composite's first Muon member, whose rate the metrics report."""
    members = optimizer.optimizers if isinstance(optimizer, CompositeOptimizer) else []
    return next((m for m in members if isinstance(m, Muon)), None)


# Same packed width and metric keys as a scored batch: the metric infers the header
# from the column count and rejects any other, and every rank must report the same
# keys, so an all-padding tail is only distinguishable by its zero values.
def _empty_eval(
    rows: int,
    width: int,
    device: torch.device,
    *,
    signals: bool,
) -> TrainStepOutput:
    """Return the zero-filled contract for a batch with no valid rows."""
    metrics: dict[str, float | Tensor] = dict.fromkeys(
        (
            "lm_loss",
            "q_halt_loss",
            "cell_accuracy",
            "cell_weighted_accuracy",
            "exact_accuracy",
            "q_halt_accuracy",
            "act_steps",
            "q_continue_loss",
        ),
        0.0,
    )
    if signals:
        metrics["grid_stable_frac"] = 0.0
    return {
        "loss": torch.zeros(1, device=device),
        "model": torch.zeros(rows, width, device=device),
        "metrics": metrics,
    }
