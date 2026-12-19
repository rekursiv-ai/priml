"""Exact ARC2 optimizer trajectories against source-minted records.

The implementation this recipe was ported from was recorded once through
:func:`record_trajectory`, in every width, autocast, and clipping arm; the port
must reproduce every recorded tensor. Recording is under ``host_agnostic_numerics``
only: a native-numerics record would pin one host's last bits.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final, Protocol

import math

from torch import Tensor, nn
from torch.optim import Optimizer

import pytest
import torch

from priml.baselines.arcagi.model import RotaryBlock
from priml.baselines.arcagi.parity.record_test import assert_matches, load, reduce
from priml.baselines.arcagi.parity.train_step import ArcTrainStep
from priml.baselines.sudoku.act import FeedbackCarry
from priml.model.attention.attention import Attention
from priml.model.grid_embedding import GridEmbedding, PredictionFeedback
from priml.model.prefix import SparsePuzzleEmbedding
from priml.model.recurrence import DeepRecurrence
from priml.model.swiglu import SwiGLU
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import joined, mismatches, put_steps
from priml.train.grad_clip import GlobalNormClip
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.train.custom_types import TrainStepOutput


def training_config(
    width: int,
    dtype: torch.dtype | None,
    *,
    slow_cycles: int = 3,
    fast_cycles: int = 4,
) -> ArcTrainStep.Config:
    """Shape-compact the reference recipe without replacing its components."""
    candidate = ArcTrainStep.Config()
    model = candidate.model
    model.channels_in = width
    model.vocab_size = 4
    model.num_layers = 1
    assert isinstance(model.recurrence, DeepRecurrence.Config)
    model.recurrence.slow_cycles = slow_cycles
    model.recurrence.fast_cycles = fast_cycles
    assert isinstance(model.embedding, GridEmbedding.Config)
    model.embedding.grid_shape = (3,)
    assert isinstance(model.block, RotaryBlock.Config)
    model.block.channels_in = width
    assert isinstance(model.block.attn, Attention.Config)
    model.block.attn.channels_in = width
    model.block.attn.num_heads = 2
    model.block.attn.channels_head = width // 2
    assert model.block.rope is not None
    model.block.rope.channels_head = width // 2
    assert isinstance(model.block.ffn, SwiGLU.Config)
    model.block.ffn.channels_in = width
    model.block.ffn.round_to = 1
    assert isinstance(model.prefix, SparsePuzzleEmbedding.Config)
    model.prefix.num_puzzles = 4
    model.prefix.batch_size = 2
    assert candidate.pool is not None
    candidate.pool.batch_size = 2
    candidate.pool.max_steps = 2
    candidate.dtype_autocast = dtype
    candidate.total_train_steps = 3
    candidate.warmup_steps = 0
    candidate.use_ema = False
    candidate.compile = None
    candidate.parallelism = NoParallel.Config()
    candidate.parallelism.device = "cpu"
    return candidate


def capture_gradients(
    optimizer: Optimizer,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    *,
    model: nn.Module,
    sparse: Tensor,
    target: dict[str, Tensor],
) -> None:
    """Capture reduced, clipped dense gradients and unreduced sparse rows."""
    del optimizer, args, kwargs
    target.clear()
    for index, parameter in enumerate(model.parameters()):
        gradient = parameter.grad
        if gradient is not None:
            target[str(index)] = gradient.detach().clone()
    assert sparse.grad is not None
    target["sparse"] = sparse.grad.detach().clone()


def training_batch(index: int, rank: int) -> dict[str, object]:
    """Distinct rank inputs, one rank-exclusive ID, and one shared ID."""
    return {
        "media": (torch.arange(6).reshape(2, 3) + rank + index) % 2 + 2,
        "label": ((torch.arange(6).reshape(2, 3) + rank + 3) % 2) + 2,
        "puzzle_identifiers": torch.tensor([2 * rank + 1, 2]),
        "valid_count": 2,
    }


class Subject(Protocol):
    """One implementation of the ARC2 step, seen through the compared surface."""

    @property
    def model(self) -> nn.Module:
        """The dense body whose gradients and parameters are compared."""
        ...

    @property
    def dense_optimizer(self) -> Optimizer:
        """The optimizer whose step pre-hook captures gradients."""
        ...

    @property
    def sparse_local(self) -> Tensor:
        """The per-batch sparse rows receiving gradients."""
        ...

    @property
    def sparse_table(self) -> Tensor:
        """The master sparse table the optimizer updates."""
        ...

    def train_step(self, **batch: object) -> TrainStepOutput:
        """Run one training call."""
        ...

    def eval_loss(self, **batch: object) -> TrainStepOutput:
        """Run one evaluation call."""
        ...

    def resumed(self) -> Subject:
        """Return a fresh subject loaded from this one's state dict."""
        ...


class PortSubject:
    """The exported ARC2 step."""

    def __init__(self, config: ArcTrainStep.Config) -> None:
        self.config = config
        self.step: ArcTrainStep = config.make()

    @property
    def model(self) -> nn.Module:
        """The dense body."""
        return self.step.model

    @property
    def dense_optimizer(self) -> Optimizer:
        """The dense optimizer."""
        assert isinstance(self.step.optimizer, Optimizer)
        return self.step.optimizer

    @property
    def sparse_local(self) -> Tensor:
        """The per-batch sparse rows."""
        return self.step.puzzle_embedding.local_weights

    @property
    def sparse_table(self) -> Tensor:
        """The master sparse table."""
        return self.step.puzzle_embedding.weights

    def train_step(self, **batch: object) -> TrainStepOutput:
        """Run one training call."""
        return self.step.train_step(**batch)

    def eval_loss(self, **batch: object) -> TrainStepOutput:
        """Run one evaluation call."""
        return self.step.eval_loss(**batch)

    def resumed(self) -> PortSubject:
        """Return a fresh step loaded from this one's state dict."""
        other = PortSubject(self.config)
        other.step.load_state_dict(self.step.state_dict())
        return other


def record_trajectory(
    build: Callable[[], Subject],
    *,
    clip: float,
) -> dict[str, Tensor]:
    """Record three updates, an evaluation, and a resumed update from seed 0.

    Recorded per update, stacked on a step axis: output probe, loss, the
    every reduced and clipped dense gradient and the unreduced sparse rows,
    the finite clipping norm, and every dense parameter and the sparse table,
    all whole. Then a one-valid-row
    evaluation, and one update of a step restored from the state dict.

    Args:
      build: Constructs the subject; called seeded, under portable numerics.
      clip: Gradient clipping norm; ``inf`` disables it.

    Returns:
      record: Name-to-tensor record.

    """
    out: dict[str, Tensor] = {}
    steps: list[dict[str, Tensor]] = []
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.default_generator.manual_seed(0)
        subject = build()
        gradients: dict[str, Tensor] = {}
        handle = subject.dense_optimizer.register_step_pre_hook(
            partial(
                capture_gradients,
                model=subject.model,
                sparse=subject.sparse_local,
                target=gradients,
            ),
        )
        batch: dict[str, object] = {}
        try:
            for index in range(3):
                batch = {
                    "media": (torch.arange(6).reshape(2, 3) + index) % 2 + 2,
                    "label": (torch.arange(6).reshape(2, 3) + 3) % 2 + 2,
                    "puzzle_identifiers": torch.tensor([index % 2, 1]),
                    "valid_count": 2,
                }
                result = subject.train_step(**batch)
                step = {"model": result["model"], "loss": result["loss"]}
                sparse_grad = gradients.pop("sparse")
                step["grad"] = joined(gradients.values())
                step["grad/sparse"] = rows(sparse_grad)
                if math.isfinite(clip):
                    norm = result.get("metrics", {})["grad_norm"]
                    assert isinstance(norm, Tensor)
                    step["grad_norm"] = norm
                step["param"] = joined(subject.model.parameters())
                step["sparse"] = rows(subject.sparse_table)
                steps.append(step)
        finally:
            handle.remove()
        batch["valid_count"] = 1
        evaluation = subject.eval_loss(**batch)
        out["eval/model"] = evaluation["model"]
        out["eval/loss"] = evaluation["loss"]
        resumed = subject.resumed()
        after = resumed.train_step(**batch)
        out["resumed/loss"] = after["loss"]
        out["resumed/model"] = after["model"]
        out["resumed/param"] = joined(resumed.model.parameters())
    record = reduce(out)
    put_steps(record, "step", [reduce(step) for step in steps])
    return record


def rows(table: Tensor) -> Tensor:
    """Return the first 2 elements of every row: each puzzle's own update."""
    return table.detach().flatten(1)[:, :2].clone()


CASES: Final = (
    *(
        (4, dtype, clip)
        for dtype in (None, torch.bfloat16)
        for clip in (math.inf, 0.01)
    ),
)
"""Every autocast and clipping arm at the minimum non-singleton width four."""


def case_name(width: int, dtype: torch.dtype | None, clip: float) -> str:
    """Key of one case in the frozen source table."""
    return f"w{width}-{dtype}-clip{clip}"


def run_port(
    width: int,
    dtype: torch.dtype | None,
    clip: float,
    *,
    slow_cycles: int = 3,
    fast_cycles: int = 4,
) -> dict[str, Tensor]:
    """Record the exported step for one case."""
    config = training_config(
        width,
        dtype,
        slow_cycles=slow_cycles,
        fast_cycles=fast_cycles,
    )
    config.clip = GlobalNormClip.Config(max_norm=clip) if math.isfinite(clip) else None
    return record_trajectory(lambda: PortSubject(config), clip=clip)


# Source fbef08ed1c5ae07db4578347947f26ba36e54fa6 was captured at slow_cycles=2
# and fast_cycles=2 in all four dtype/clipping arms; replay the whole records.
@pytest.mark.compute_training
@pytest.mark.parametrize(("width", "dtype", "clip"), CASES)
def test_reference_training_trajectory(
    width: int,
    dtype: torch.dtype | None,
    clip: float,
) -> None:
    """Losses, gradients, clipping, dense/sparse updates, and resume match."""
    assert_matches(
        "train_step",
        case_name(width, dtype, clip),
        run_port(width, dtype, clip, slow_cycles=2, fast_cycles=2),
    )


@pytest.mark.compute_training
def test_reference_trajectory_bites() -> None:
    """A doubled sparse rate is reported, not absorbed."""
    config = training_config(4, None, slow_cycles=2, fast_cycles=2)
    config.sparse_optimizer.lr *= 2
    record = record_trajectory(lambda: PortSubject(config), clip=math.inf)
    expected = load("train_step")[case_name(4, None, math.inf)]
    assert mismatches(expected, record)


def test_training_feeds_the_decoded_grid_back() -> None:
    config = training_config(4, None)
    assert isinstance(config.model.embedding, GridEmbedding.Config)
    config.model.embedding.channels = [PredictionFeedback.Config()]
    assert config.pool is not None
    config.pool.feedback = FeedbackCarry.Config()
    torch.manual_seed(0)
    step = config.make()
    batch = training_batch(0, 0)
    metrics = step.train_step(**batch).get("metrics", {})
    assert "feedback_corrupt_frac" in metrics
    pool = step.pool
    assert pool is not None
    # The fed-back grid is now the decoded answer, not the seated puzzle.
    assert not torch.equal(pool.feedback, pool.inputs)


def test_an_empty_eval_batch_scores_zero_and_keeps_padded_rows() -> None:
    torch.manual_seed(0)
    step = training_config(4, None).make()
    batch = {**training_batch(0, 0), "valid_count": 0}
    result = step.eval_loss(**batch)
    assert torch.equal(result["loss"], torch.zeros(1))
    assert torch.equal(result["model"], torch.zeros(2, 4))
    assert "metrics" not in result


def test_a_finite_clip_norm_bounds_the_dense_update() -> None:
    config = training_config(4, None)
    clip = config.clip = GlobalNormClip.Config()
    clip.max_norm = 0.01
    torch.manual_seed(0)
    step = config.make()
    seen: dict[str, Tensor] = {}
    assert isinstance(step.optimizer, Optimizer)
    step.optimizer.register_step_pre_hook(
        partial(
            capture_gradients,
            model=step.model,
            sparse=step.puzzle_embedding.local_weights,
            target=seen,
        ),
    )
    metrics = step.train_step(**training_batch(0, 0)).get("metrics", {})
    norm = metrics["grad_norm"]
    assert isinstance(norm, Tensor)
    assert float(norm) > 0.01
    del seen["sparse"]
    clipped = torch.linalg.vector_norm(torch.stack([g.norm() for g in seen.values()]))
    torch.testing.assert_close(clipped, torch.tensor(0.01), rtol=1e-4, atol=0.0)


def test_eval_scores_only_the_valid_rows() -> None:
    torch.manual_seed(0)
    step = training_config(4, None).make()
    batch = training_batch(0, 0)
    full = step.eval_loss(**batch)
    first = step.eval_loss(**{**batch, "valid_count": 1})
    assert full["model"].shape == first["model"].shape == (2, 4)
    assert torch.equal(full["model"], first["model"])
    full_metrics = full.get("metrics", {})
    metrics = first.get("metrics", {})
    assert not torch.equal(
        torch.as_tensor(full_metrics["lm_loss"]),
        torch.as_tensor(metrics["lm_loss"]),
    )
    pool = step.pool
    assert pool is not None
    assert pool.halting is not None
    expected = torch.as_tensor(metrics["lm_loss"]) + pool.halting.weight * (
        torch.as_tensor(metrics["halt_loss"])
    )
    torch.testing.assert_close(first["loss"], expected.reshape(1).float())


@pytest.mark.parametrize("load_optimizer", [True, False])
def test_the_sparse_optimizer_round_trips_through_the_state_dict(
    *,
    load_optimizer: bool,
) -> None:
    torch.manual_seed(0)
    source = training_config(4, None).make()
    source.sparse_optimizer.param_groups[0]["lr"] = 0.25
    state = source.state_dict()
    assert state["sparse_optimizer"] == source.sparse_optimizer.state_dict()
    restored = training_config(4, None).make()
    restored.load_state_dict(state, load_optimizer=load_optimizer)
    assert restored.sparse_optimizer.param_groups[0]["lr"] == (
        0.25 if load_optimizer else 1e-2
    )


def test_arc_step_requires_atomic_act() -> None:
    config = training_config(4, None)
    config.pool = None
    with pytest.raises(TypeError, match="requires an atomic ACT"):
        config.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
