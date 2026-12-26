"""Drive the train loop and its routed step at a size-only shrink of each recipe.

Every rung builds, trains, and evaluates on the 9x9 grid; the units below pin
the step's mechanisms one at a time. The pipeline goldens (``exp008``,
``exp012``) replay this step bit for bit inside their training segments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast, override

import json
import math

from configgle import PartialConfig
from torch import Tensor, nn
from torch._inductor import config as inductor_config
from treekle import from_plain, json_loads

import numpy as np
import pytest
import torch

from priml.baselines.sudoku import experiments
from priml.baselines.sudoku.act import CellCorruption, FeedbackCarry, SampledMinimum
from priml.baselines.sudoku.hypotheses import HypothesisRecursion
from priml.baselines.sudoku.latent_recursion import recipe_block
from priml.baselines.sudoku.puzzle_spec import SudokuSpec
from priml.baselines.sudoku.routed_act_step import HaltRelease, RoutedActTrainStep
from priml.baselines.sudoku.routing import Routed, Routing
from priml.model.prefix import SparsePuzzleEmbedding
from priml.model.swiglu import SwiGLU
from priml.optimizers import learning_rate
from priml.runtime import SingleProcess
from priml.timer import CheckpointableStepTimer
from priml.train.checkpointer import Checkpointer
from priml.train.ema import EMA, NoEMA
from priml.train.grad_clip import GlobalNormClip
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from priml.baselines.sudoku.act import AtomicPool
    from priml.baselines.sudoku.latent_recursion import LatentRecursion
    from priml.baselines.sudoku.train_loop import SudokuTrainLoop
    from priml.train.train_loop import TrainLoop


RECIPES: Final = (
    "exp000",
    "exp001",
    "exp002",
    "exp003",
    "exp004",
    "exp005",
    "exp006",
    "exp009",
    "exp010",
)
"""Every training rung."""

TRAIN_STEPS: Final = 3


def write_dataset(root: Path, *, grid_len: int = 16, vocab_size: int = 6) -> Path:
    """Write a square-grid fixture: 4 train rows (2 groups x 2), 2 test rows.

    Args:
      root: Dataset root; ``train/`` and ``test/`` splits are written below.
      grid_len: Number of cells per row.
      vocab_size: Number of token IDs, including pad and blank.

    Returns:
      root: The dataset root.

    """
    rng = np.random.default_rng(7)
    for split, rows, groups in (("train", 4, [0, 2, 4]), ("test", 2, [0, 1, 2])):
        directory = root / split
        directory.mkdir(parents=True, exist_ok=True)
        np.save(
            directory / "all__inputs.npy",
            rng.integers(1, vocab_size, (rows, grid_len)),
        )
        np.save(
            directory / "all__labels.npy",
            rng.integers(2, vocab_size, (rows, grid_len)),
        )
        np.save(directory / "all__group_indices.npy", np.asarray(groups, np.int32))
        (directory / "dataset.json").write_text(
            json.dumps({"vocab_size": vocab_size, "seq_len": grid_len}),
        )
    return root


def port_config(recipe: str, scratch: Path) -> SudokuTrainLoop:
    """Return ``recipe`` shrunk by size only, on a 4x4 grid of six tokens.

    Latent-hypothesis recipes run at width 12, FFN hidden 4 and batch 1, the
    sizes their source parity ran at: hypothesis alignment projects on the
    FFN's top-10 subspace, which is the whole space at width 10 or less and
    divides by a zero perpendicular norm there.
    """
    factory = cast("Callable[[], SudokuTrainLoop]", getattr(experiments, recipe))
    config = factory()
    config.experiment_name = "golden"
    config.base_dir = scratch
    config.checkpointer = None
    runtime = config.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    config.max_steps = TRAIN_STEPS
    config.num_steps_eval = float("inf")
    config.eval_warmup_batches = 0
    step = config.step
    step.total_train_steps = TRAIN_STEPS
    # Two ACT steps, two slow cycles, one fast: every branch the recipe's sizes
    # reach (coverage.py lines and arcs, measured), and the fewest ops.
    step.pool.max_steps = 2
    ema = step.ema
    assert isinstance(ema, EMA.Config)
    ema.update_after_step = min(ema.update_after_step, 2)
    model = step.model
    model.channels_in = 4
    model.num_heads = 2
    model.num_layers = 1
    assert model.puzzle_emb is not None
    model.puzzle_emb.num_tokens = 2
    model.slow_cycles = 2
    model.fast_cycles = 1
    model.compile = False
    if model.block is None:
        model.block = recipe_block()
    assert isinstance(model.block.ffn, SwiGLU.Config)
    model.block.ffn.expansion = 1
    model.block.ffn.round_to = 1
    config.dataset.working_dir = scratch / "data"
    config.dataset.device = "cpu"
    config.dataset.batch_size = 2
    config.dataset.eval_batch_size = 2
    config.dataset.eval_num_instances = 2
    config.dataset.spec = SudokuSpec(grid_shape=(4, 4), box_shape=(2, 2), vocab_size=6)
    if isinstance(model, HypothesisRecursion.Config):
        model.channels_in = 12
        model.block.ffn.channels_hidden = 4
        config.dataset.batch_size = 1
        config.dataset.eval_batch_size = 1
        config.dataset.eval_num_instances = 1
    return config


@pytest.mark.parametrize("recipe", RECIPES)
def test_full_geometry_still_runs(recipe: str, tmp_path: Path) -> None:
    """Every rung builds, trains a step, and evaluates on the 9x9 grid."""
    config = port_config(recipe, tmp_path)
    config.dataset.spec = SudokuSpec()
    write_dataset(tmp_path / "data", grid_len=81, vocab_size=11)
    with torch.random.fork_rng(devices=[]):
        loop = config.make()
        try:
            batch = loop._get_next_batch()
            media = batch["media"]
            assert isinstance(media, Tensor)
            assert media.shape[-1] == 81
            loop.step.train_step(**batch)
            evaluation = loop.step.eval_loss(**batch)
        finally:
            loop.close()
    assert evaluation["model"].shape == (media.shape[0], 1 + 81)


def test_a_short_run_checkpoints_evaluates_and_resumes(tmp_path: Path) -> None:
    """Two steps with cadence evals, releases, and saves; a resume adds one."""
    write_dataset(tmp_path / "data")
    for steps in (2, 3):
        config = port_config("exp000", tmp_path)
        config.checkpointer = Checkpointer.Config(save_every=1)
        config.num_steps_eval = 1
        release = config.step.release = HaltRelease.Config()
        release.threshold = -1e9
        config.max_steps = steps
        loop = config.make()
        loop.train()
        assert loop.step.global_step == steps
    saved = sorted(path.name for path in (tmp_path / "runs").rglob("step_*.pt"))
    assert saved[-1] == "step_00000003.pt"
    metrics = from_plain(
        json_loads(next((tmp_path / "runs").rglob("metrics.json")).read_text()),
        dict[str, float],
    )
    assert metrics["eval/act_cap_frac"] == 0.0
    assert metrics["eval/act_steps"] == 1.0
    assert 0.0 <= metrics["eval/grid_exact"] <= 1.0


def test_dedicated_generators_survive_a_checkpoint_round_trip(tmp_path: Path) -> None:
    """Resume continues the halt and corruption streams instead of restarting them."""
    config = port_config("exp006", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    step.train_step(**loop._get_next_batch())
    state = step.state_dict()
    halting, carry = step.pool.halting, step.pool.carry
    assert halting is not None
    assert carry is not None
    assert "halt_rng" in state
    assert "corruption_rng" in state
    assert torch.equal(state["halt_rng"], halting.generator.get_state())
    assert torch.equal(state["corruption_rng"], carry.generator.get_state())
    assert "sparse_optimizer" in state
    expected = (
        torch.rand(4, generator=halting.generator),
        torch.rand(4, generator=carry.generator),
    )
    loop.close()
    restored = _routed(config.make())
    restored.load_state_dict(state)
    restored_halting, restored_carry = restored.pool.halting, restored.pool.carry
    assert restored_halting is not None
    assert restored_carry is not None
    assert torch.equal(torch.rand(4, generator=restored_halting.generator), expected[0])
    assert torch.equal(torch.rand(4, generator=restored_carry.generator), expected[1])
    assert restored.global_step == 1


def test_without_halt_training_the_head_is_frozen_and_unscored(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.pool.halting = None
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    assert all(not p.requires_grad for p in step.net.q_head.parameters())
    metrics = step.train_step(**loop._get_next_batch()).get("metrics", {})
    assert "q_halt_loss" not in metrics
    assert "halted_frac" not in metrics
    loop.close()


def test_without_an_ema_there_is_no_shadow(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.ema = NoEMA.Config()
    write_dataset(tmp_path / "data")
    loop = config.make()
    assert _routed(loop).ema_shadow is None
    loop.close()


def test_evaluation_reads_the_shadow_only_past_the_warmup_boundary() -> None:
    """On the boundary the shadow is not seeded yet, so the live weights score."""
    # The swap reads only the EMA, the step count and the model; a built step
    # would also build its optimizer, whose first construction imports
    # torch._dynamo (~360ms).
    step = RoutedActTrainStep.__new__(RoutedActTrainStep)
    ema = EMA.Config(update_after_step=1, warmup_seed=True).make()
    step.ema = ema
    step._model = model = nn.Linear(2, 2)
    step.timer_step = CheckpointableStepTimer()
    swapped: list[bool] = []
    for _ in range(2):
        with step.timer_step:
            ema(model)
        with torch.no_grad():
            model.weight.add_(1.0)
        live = model.weight.clone()
        with step._eval_weights():
            swapped.append(not torch.equal(model.weight, live))
    assert swapped == [False, True]


def test_an_unclipped_step_still_reports_the_gradient_norm(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.clip = None
    write_dataset(tmp_path / "data")
    loop = config.make()
    metrics = loop.step.train_step(**loop._get_next_batch()).get("metrics", {})
    assert {"grad_norm", "param_norm", "lr", "muon_lr"} <= metrics.keys()
    loop.close()


def test_evaluation_runs_eager_without_precision_cast_emulation(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.emulate_precision_casts = False
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    # The guard reads only the flag, so it is raised after an eager build: a
    # compiled build would charge this test torch.compile's first import.
    step.net.config.compile = True
    with step._eval_compile_disabled():
        assert step.net.config.compile is False  # pyrefly: ignore[unnecessary-comparison] -- pyrefly keeps the pre-call narrowing; the call mutates this state.
    assert step.net.config.compile is True
    loop.close()


def test_an_all_padding_batch_scores_zero(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    empty = loop.step.eval_loss(
        media=torch.zeros(2, 16, dtype=torch.int32),
        label=torch.zeros(2, 16, dtype=torch.int32),
        valid_count=0,
    )
    assert empty["model"].shape == (2, 1 + 16)
    assert not empty["loss"].any()
    loop.close()


def test_release_keeps_each_rows_first_confident_step(tmp_path: Path) -> None:
    """A released row keeps the outputs of the step it cleared the threshold."""
    config = port_config("exp004", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    batch = loop._get_next_batch()
    capped = step.eval_loss(**batch).get("metrics", {})
    step.release = HaltRelease(HaltRelease.Config(threshold=-1e9))
    released = step.eval_loss(**batch)
    step.release = None
    step.pool.config.max_steps = 1
    one_step = step.eval_loss(**batch)
    loop.close()
    assert torch.equal(released["model"], one_step["model"])
    released_metrics = released.get("metrics", {})
    assert released_metrics["act_steps"] == 1.0
    assert released_metrics["act_cap_frac"] == 0.0
    assert "act_cap_frac" not in capped
    assert capped["act_steps"] == float(config.step.pool.max_steps)
    assert torch.equal(
        HaltRelease(HaltRelease.Config(threshold=0.5))(torch.tensor([0.4, 0.5, 0.6])),
        torch.tensor([False, True, True]),
    )


def test_a_release_no_row_clears_keeps_every_row_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = port_config("exp004", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    batch = loop._get_next_batch()
    capped = step.eval_loss(**batch)
    step.release = HaltRelease(HaltRelease.Config(threshold=1e9))
    seen: list[Tensor] = []
    act_step = step.net.act_step

    def record(input_ids: Tensor, *args: Tensor, **kwargs: Tensor) -> dict[str, Tensor]:
        seen.append(input_ids)
        return act_step(input_ids, *args, **kwargs)

    monkeypatch.setattr(step.net, "act_step", record)
    unreleased = step.eval_loss(**batch)
    loop.close()
    assert torch.equal(unreleased["model"], capped["model"])
    assert len(seen) == config.step.pool.max_steps
    assert all(boards is seen[0] for boards in seen)


class _ReleaseFirstRow(HaltRelease):
    """Release only the first surviving row at every step."""

    @override
    def __call__(self, q_halt: Tensor) -> Tensor:
        return torch.arange(q_halt.shape[0]) == 0


def test_release_drops_rows_one_at_a_time(tmp_path: Path) -> None:
    """Row 0 leaves at step 1 and row 1 at step 2, each with that step's grid."""
    config = port_config("exp004", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    batch = loop._get_next_batch()
    step.release = _ReleaseFirstRow(HaltRelease.Config())
    staggered = step.eval_loss(**batch)
    step.release = None
    fixed: list[Tensor] = []
    for depth in (1, 2):
        step.pool.config.max_steps = depth
        fixed.append(step.eval_loss(**batch)["model"])
    loop.close()
    assert torch.equal(staggered["model"][0], fixed[0][0])
    assert torch.equal(staggered["model"][1], fixed[1][1])
    assert staggered.get("metrics", {})["act_steps"] == 1.5


def test_a_zero_depth_rollout_is_refused(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    step.pool.config.max_steps = 0
    with pytest.raises(ValueError, match="pool max_steps must be at least 1, got 0"):
        step.eval_loss(**loop._get_next_batch())
    loop.close()


def test_cardinality_waits_out_its_warmup(tmp_path: Path) -> None:
    config = port_config("exp006", tmp_path)
    cardinality = config.step.cardinality
    assert cardinality is not None
    cardinality.warmup_steps = 2
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    outs = [step.train_step(**loop._get_next_batch()) for _ in range(3)]
    loop.close()
    metrics = [out.get("metrics", {}) for out in outs]
    assert [m["csp_loss"] for m in metrics[:2]] == [0.0, 0.0]
    assert isinstance(metrics[2]["csp_loss"], Tensor)
    halting = step.pool.halting
    assert halting is not None
    assert float(outs[2]["loss"]) == pytest.approx(
        float(metrics[2]["lm_loss"])
        + halting.weight * float(metrics[2]["q_halt_loss"])
        + cardinality.weight * float(metrics[2]["csp_loss"]),
    )


def test_without_a_puzzle_table_there_is_no_sparse_step(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.model.puzzle_emb = None
    write_dataset(tmp_path / "data")
    loop = config.make()
    step = _routed(loop)
    assert step.net.puzzle_emb is None
    assert step.sparse_optimizer is None
    before = [p.detach().clone() for p in step._body_params]
    step.train_step(**loop._get_next_batch())
    loop.close()
    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, step._body_params, strict=True)
    )


def test_a_whole_model_compile_is_refused(tmp_path: Path) -> None:
    config = port_config("exp000", tmp_path)
    config.step.compile = PartialConfig(torch.compile)
    with pytest.raises(ValueError, match="never calls the compiled model"):
        config.make()


def test_a_configured_corruption_drives_the_carry(tmp_path: Path) -> None:
    config = port_config("exp006", tmp_path)
    feedback = config.step.pool.feedback
    assert isinstance(feedback, FeedbackCarry.Config)
    corruption = feedback.corruption = CellCorruption.Config()
    corruption.rate = 0.25
    write_dataset(tmp_path / "data")
    loop = config.make()
    carry = _routed(loop).pool.carry
    assert carry is not None
    assert isinstance(carry.corruption, CellCorruption)
    assert carry.corruption.config.rate == 0.25
    loop.close()


def test_train_metrics_score_halted_slots_and_every_active_slot() -> None:
    """Halting slots 0, 1 and 4 are reseated, so slots 2 and 3 run a step deeper."""
    step, batch = _scripted_step(), _scripted_batch()
    step.train_step(**batch)
    metrics = step.train_step(**batch).get("metrics", {})
    expected = {
        "q_continue_loss": 0.0,
        "cell_accuracy": (1 + 2 / 3) / 2,
        "exact_accuracy": 1 / 2,
        "q_halt_accuracy": 1 / 2,
        "act_steps": 1.0,
        "halted_frac": 2 / 5,
        "active_cell_accuracy": (1 + 2 / 3 + 1 + 0) / 4,
        "active_exact_accuracy": 2 / 4,
        "active_q_halt_accuracy": 1 / 4,
        "active_act_steps": (1 + 1 + 2 + 2) / 4,
    }
    assert {name: float(metrics[name]) for name in expected} == pytest.approx(expected)


def test_train_loss_averages_counted_cells_then_slots() -> None:
    step, batch = _scripted_step(), _scripted_batch()
    routing = step.routing
    assert isinstance(routing, _ScriptedRouting)
    halting = step.pool.halting
    assert halting is not None
    solved = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
    halt_loss = nn.functional.softplus(routing.q_halt) - solved * routing.q_halt
    lm_loss = torch.stack(
        [_counted_loss(routing.logits[i], batch["label"][i]) for i in range(4)],
    )
    out = step.train_step(**batch)
    metrics = out.get("metrics", {})
    torch.testing.assert_close(metrics["lm_loss"], lm_loss.sum() / 5)
    torch.testing.assert_close(metrics["q_halt_loss"], halt_loss.mean())
    torch.testing.assert_close(
        out["loss"],
        (lm_loss.sum() / 5 + halting.weight * halt_loss.mean()).unsqueeze(0),
    )


def _counted_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Return one slot's mean cross-entropy over its counted cells."""
    counted = labels != -100
    rows = logits[counted].log_softmax(dim=-1)
    return -rows[torch.arange(len(rows)), labels[counted]].mean()


def test_a_lone_slot_is_averaged_alone() -> None:
    step = _step_config(slots=1).make()
    # The step's own ``slots=1`` is under test: a batch of one.
    logits = torch.randn(1, 3, 4, generator=torch.Generator().manual_seed(0))
    step.routing = _ScriptedRouting(logits, torch.tensor([0.5]))
    labels = logits.argmax(dim=-1)
    metrics = step.train_step(media=labels, label=labels).get("metrics", {})
    torch.testing.assert_close(metrics["lm_loss"], _counted_loss(logits[0], labels[0]))
    assert float(metrics["q_halt_loss"]) == pytest.approx(math.log1p(math.exp(-0.5)))
    assert float(metrics["active_cell_accuracy"]) == pytest.approx(1.0)


@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_training_forwards_under_the_configured_autocast(
    dtype: torch.dtype | None,
) -> None:
    step, batch = _scripted_step(), _scripted_batch()
    step.config.dtype_autocast = dtype
    routing = step.routing
    assert isinstance(routing, _ScriptedRouting)
    step.train_step(**batch)
    ((enabled, autocast_dtype, cached),) = routing.autocast
    assert enabled is (dtype is not None)
    assert dtype is None or autocast_dtype is dtype
    assert not cached


def _scripted_step() -> RoutedActTrainStep:
    """Return a five-slot step whose outputs answer :func:`_scripted_batch`."""
    config = _step_config(slots=5)
    halting = config.pool.halting
    assert halting is not None
    halting.exploration = SampledMinimum.Config(prob=0.0)
    step = config.make()
    assert isinstance(step, RoutedActTrainStep)
    predictions = [[0, 1, 2], [1, 2, 3], [3, 0, 1], [2, 3, 0], [0, 2, 3]]
    logits = torch.randn(5, 3, 4, generator=torch.Generator().manual_seed(0))
    logits.scatter_(-1, torch.tensor(predictions).unsqueeze(-1), 5.0)
    step.routing = _ScriptedRouting(logits, torch.tensor([2.0, 0.5, -1.0, 0.0, 3.0]))
    return step


def _scripted_batch() -> dict[str, Tensor]:
    """Return labels solved, one cell off, solved, all wrong, and uncounted."""
    ignored = -100
    labels = torch.tensor(
        [
            [0, 1, 2],
            [1, 2, 0],
            [3, ignored, ignored],
            [ignored, 1, 2],
            [ignored, ignored, ignored],
        ],
    )
    return {"media": torch.zeros_like(labels), "label": labels}


class _ScriptedRouting(Routing):
    """Return fixed outputs, on a zero-valued path from every parameter."""

    def __init__(self, logits: Tensor, q_halt: Tensor) -> None:
        self.logits = logits
        self.q_halt = q_halt
        self.autocast: list[tuple[bool, torch.dtype, bool]] = []

    @override
    def seat(
        self,
        model: LatentRecursion,
        pool: AtomicPool,
        *,
        global_step: int,
    ) -> None:
        del model, pool, global_step

    @override
    def __call__(
        self,
        model: LatentRecursion,
        pool: AtomicPool,
        *,
        token_loss: Callable[[Tensor, Tensor], Tensor],
        ignore_index: int,
    ) -> Routed:
        del token_loss, ignore_index
        self.autocast.append(
            (
                torch.is_autocast_enabled("cpu"),
                torch.get_autocast_dtype("cpu"),
                torch.is_autocast_cache_enabled(),
            ),
        )
        path = torch.stack([p.sum() for p in model.parameters()]).sum() * 0.0
        return Routed(
            self.logits + path,
            self.q_halt + path,
            pool.z_slow,
            pool.z_fast,
            {},
        )


def test_training_reads_the_carried_grid_through_the_feedback_table() -> None:
    config = _step_config(slots=2)
    config.pool.feedback = FeedbackCarry.Config()
    config.model.feedback_init_std = 1.0
    step = config.make()
    step.train_step(**_batch(2))
    pool = step.pool
    assert not torch.equal(pool.feedback, pool.inputs)
    expected = step.net(
        pool.inputs,
        pool.z_slow,
        pool.z_fast,
        feedback_ids=pool.feedback,
    )
    actual = step.train_step(**_batch(2))
    assert torch.equal(actual["model"], expected["logits"][:1, :1])


@pytest.mark.parametrize("feedback", [True, False])
def test_each_evaluated_row_matches_its_own_unbatched_rollout(feedback: bool) -> None:
    config = _step_config(slots=3)
    config.pool.max_steps = 4
    if feedback:
        config.pool.feedback = FeedbackCarry.Config(givens=(2, 3))
    config.model.feedback_init_std = 1.0
    step = config.make()
    torch.nn.init.normal_(step.net.q_head.weight)
    batch = _batch(3)
    step.release = _ReleaseScript(
        [[False, False, False], [False, True, False], [False, False]],
    )
    out = step.eval_loss(**batch)
    assert out.get("metrics", {})["act_steps"] == pytest.approx((4 + 2 + 4) / 3)
    alone = torch.cat(
        [
            _unbatched_rollout(step, batch["media"][[row]], steps=steps)
            for row, steps in enumerate((4, 2, 4))
        ],
    )
    torch.testing.assert_close(out["model"], alone)


def test_without_a_release_every_row_runs_to_the_step_cap() -> None:
    step = _step_config(slots=2).make()
    torch.nn.init.normal_(step.net.q_head.weight)
    batch = _batch(2)
    alone = [
        _unbatched_rollout(step, batch["media"][[row]], steps=3) for row in range(2)
    ]
    torch.testing.assert_close(step.eval_loss(**batch)["model"], torch.cat(alone))


def _unbatched_rollout(
    step: RoutedActTrainStep,
    board: Tensor,
    *,
    steps: int,
) -> Tensor:
    """Return one board's halt logit and decoded grid after ``steps`` ACT steps."""
    given = (board >= 2) & (board <= 3)
    z_slow, z_fast = step.net.init_z(1)
    decoded, predictions, q_halt = board, board, torch.zeros(1)
    for _ in range(steps):
        feedback = None if step.pool.carry is None else decoded
        out = step.net.act_step(board, z_slow, z_fast, feedback_ids=feedback)
        z_slow, z_fast, q_halt = out["z_slow"], out["z_fast"], out["q_halt"]
        predictions = out["logits"].argmax(dim=-1)
        decoded = torch.where(given, board, predictions)
    return torch.cat([q_halt.unsqueeze(-1), predictions], dim=-1).detach()


class _ReleaseScript(HaltRelease):
    """Release the scripted surviving rows, one entry per rollout step."""

    def __init__(self, script: list[list[bool]]) -> None:
        super().__init__(HaltRelease.Config())
        self.script = iter(script)

    @override
    def __call__(self, q_halt: Tensor) -> Tensor:
        released = torch.tensor(next(self.script))
        assert released.shape == q_halt.shape
        return released


@pytest.mark.parametrize("trained", [True, False])
def test_evaluation_weighs_the_halt_loss_as_training_does(trained: bool) -> None:
    config = _step_config(slots=2)
    if not trained:
        config.pool.halting = None
    step = config.make()
    out = step.eval_loss(**_batch(2))
    metrics = out.get("metrics", {})
    halting = step.pool.halting
    weight = 0.0 if halting is None else halting.weight
    assert (weight > 0) is trained
    assert float(out["loss"]) == pytest.approx(
        float(metrics["lm_loss"]) + weight * float(metrics["q_halt_loss"]),
    )


def test_a_train_step_moves_only_the_batchs_puzzle_rows() -> None:
    config = _step_config(slots=2)
    table_config = config.model.puzzle_emb = SparsePuzzleEmbedding.Config()
    table_config.num_puzzles = 4
    table_config.num_tokens = 1
    table_config.batch_size = 2
    config.sparse_optimizer.lr = 0.25
    step = config.make()
    table = step.net.puzzle_emb
    assert table is not None
    batch = {**_batch(2), "puzzle_identifiers": torch.tensor([3, 1])}
    step.train_step(**batch)
    moved = table.weights.clone()
    assert torch.equal(
        moved.abs(),
        torch.tensor([0.0, 0.25, 0.0, 0.25]).unsqueeze(-1).expand(-1, 4),
    )
    assert table.local_weights.grad is None

    routing_that_never_reads_the_table = _ScriptedRouting(
        torch.zeros(2, 3, 4),
        torch.zeros(2),
    )
    step.routing = routing_that_never_reads_the_table
    step.train_step(**batch)
    assert torch.equal(table.weights, moved)


def test_norms_are_reported_at_step_one_and_at_the_interval() -> None:
    config = _step_config(slots=2)
    config.norm_log_interval = 3
    step = config.make()
    parameters = list(step.model.parameters())
    for number in range(1, 7):
        squares = sum(float(p.detach().square().sum()) for p in parameters)
        metrics = step.train_step(**_batch(2)).get("metrics", {})
        reported = number in {1, 3, 6}
        assert ("param_norm" in metrics) is ("grad_norm" in metrics) is reported
        if reported:
            assert float(metrics["param_norm"]) ** 2 == pytest.approx(squares)
            assert float(metrics["grad_norm"]) > 0


def test_a_train_step_leaves_no_gradient_behind() -> None:
    step = _step_config(slots=2).make()
    step.train_step(**_batch(2))
    assert all(p.grad is None for p in step.model.parameters())


@pytest.mark.parametrize("logged", [True, False])
def test_a_clip_reports_the_unclipped_norm_every_step_unless_norms_are_off(
    logged: bool,
) -> None:
    config = _step_config(slots=2)
    clip = config.clip = GlobalNormClip.Config()
    clip.max_norm = 1e-3
    config.log_body_norms = logged
    step = config.make()
    for number in (1, 2):
        metrics = step.train_step(**_batch(2)).get("metrics", {})
        assert ("grad_norm" in metrics) is logged
        assert ("param_norm" in metrics) is (logged and number == 1)
        assert not logged or float(metrics["grad_norm"]) > clip.max_norm


def test_the_rate_warms_up_then_decays_to_its_floor_over_the_horizon() -> None:
    config = _step_config(slots=2)
    config.total_train_steps = 4
    config.warmup_steps = 2
    config.lr_min_ratio = 0.5
    step = config.make()
    base = learning_rate(step.optimizer)
    metrics = [step.train_step(**_batch(2)).get("metrics", {}) for _ in range(5)]
    assert [float(m["lr"]) / base for m in metrics] == pytest.approx(
        [0.0, 0.5, 1.0, 0.75, 0.5],
    )


def test_a_step_without_muon_reports_no_muon_rate() -> None:
    step = _step_config(slots=2).make()
    assert "muon_lr" not in step.train_step(**_batch(2)).get("metrics", {})


@pytest.mark.parametrize("emulate", [True, False])
def test_building_a_step_sets_inductors_cast_flag(emulate: bool) -> None:
    config = _step_config(slots=2)
    config.emulate_precision_casts = emulate
    with inductor_config.patch(emulate_precision_casts=not emulate):
        config.make()
        assert inductor_config.emulate_precision_casts is emulate


def _step_config(*, slots: int) -> RoutedActTrainStep.Config:
    """Return the smallest step, and seed the stream its weights are drawn from."""
    torch.manual_seed(0)
    config = RoutedActTrainStep.Config()
    config.parallelism = NoParallel.Config(device="cpu")
    config.dtype_autocast = None
    config.pool.batch_size = slots
    config.pool.max_steps = 3
    model = config.model
    model.vocab_size = 4
    model.puzzle_grid_shape = (3,)
    model.pos2d_grid_shape = None
    model.puzzle_emb = None
    model.channels_in = 4
    model.num_heads = 2
    model.num_layers = 1
    model.slow_cycles = 1
    model.fast_cycles = 1
    model.compile = False
    model.dtype = None
    model.block = recipe_block()
    assert isinstance(model.block.ffn, SwiGLU.Config)
    model.block.ffn.expansion = 1
    model.block.ffn.round_to = 1
    return config


def _batch(rows: int) -> dict[str, Tensor]:
    """Return seeded puzzles and solutions for :func:`_step_config`'s grid."""
    generator = torch.Generator().manual_seed(1)
    return {
        name: torch.randint(0, 4, (rows, 3), generator=generator)
        for name in ("media", "label")
    }


def _routed(loop: TrainLoop) -> RoutedActTrainStep:
    """Return the loop's step, which every recipe here builds as the routed one."""
    step = loop.step
    assert isinstance(step, RoutedActTrainStep)
    return step


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
