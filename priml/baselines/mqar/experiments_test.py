from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import math

from configgle import PartialConfig

import numpy as np
import pytest
import torch

from priml.baselines.mqar.data import Mqar
from priml.baselines.mqar.experiments import (
    MqarLoop,
    example_accuracies,
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp005,
    exp_smoke,
    mean_accuracy,
)
from priml.baselines.mqar.model import Mha
from priml.baselines.mqar.model_test import LAYERS
from priml.baselines.mqar.train_step import MqarTrainStep
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.runtime import SingleProcess
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import (
    assert_pprint_golden,
    assert_tensor_golden,
    expect_golden_mismatch,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor


_GOLDEN: Final[Path] = _CWD / "testdata" / "exp000.pt"


def test_exp000_matches_its_golden_config(regenerate_golden: bool) -> None:
    """Pin the whole finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


def test_exp000_is_the_paper_s_attention_run() -> None:
    cfg = exp000().copy_tree().finalize()
    model = cfg.step.model
    assert (model.vocab_size, model.channels_in, model.num_layers) == (8192, 512, 2)
    assert (model.max_seq_len, model.dropout_embed, model.dropout_resid) == (
        256,
        0.1,
        0.0,
    )
    mixer = model.block.mixer
    assert isinstance(mixer, Mha.Config)
    assert (mixer.num_heads, mixer.dropout, mixer.bias) == (1, 0.1, True)
    assert cfg.step.optimizer == PartialConfig(
        torch.optim.AdamW,
        lr=1e-4,
        weight_decay=0.1,
    )
    assert cfg.step.lr_schedule == RecursiveCosine.Config(T_max=64)
    assert cfg.step.compile is None
    assert (cfg.max_epochs, cfg.early_stopping_threshold, cfg.seed) == (64, 0.99, 123)
    assert cfg.model_torch_seed is torch.manual_seed
    data = cfg.dataset
    assert (data.batch_size, data.eval_batch_size, data.seed) == (256, 256, 123)
    (train,), (test,) = data.train, data.test
    assert (train.num_examples, test.num_examples) == (100_000, 3_000)
    for segment in (train, test):
        assert (segment.vocab_size, segment.seq_len, segment.num_kv_pairs) == (
            8192,
            256,
            16,
        )
        assert (segment.power_a, segment.random_non_queries) == (0.01, False)


def _changed(after: MqarLoop.Config) -> set[str]:
    """Return the fields a fork sets differently from exp000's, before finalize."""
    _, *rows = exp000().udiff(after, mode="fields", finalize=False).splitlines()
    return {row.split()[0] for row in rows if row.strip()}


@pytest.mark.parametrize(("fork", "index"), [(exp001, 1), (exp002, 2), (exp003, 3)])
def test_the_rate_forks_change_only_the_rate(
    fork: Callable[[], MqarLoop.Config],
    index: int,
) -> None:
    after = fork()
    optimizer = after.step.optimizer
    assert isinstance(optimizer, PartialConfig)
    lr = cast(float, optimizer.lr)
    assert lr == np.logspace(-4, -2, 4).tolist()[index]
    assert after.experiment_name == f"exp00{index}"
    assert _changed(after) == {"experiment_name", "step.optimizer.lr"}


@pytest.mark.parametrize(
    ("fork", "name", "length", "pairs"),
    [(exp004, "exp004", 128, 8), (exp005, "exp005", 64, 4)],
)
def test_the_length_forks_change_the_data_positions_and_batch(
    fork: Callable[[], MqarLoop.Config],
    name: str,
    length: int,
    pairs: int,
) -> None:
    after = fork()
    assert after.step.model.max_seq_len == length
    for segment in (*after.dataset.train, *after.dataset.test):
        assert (segment.seq_len, segment.num_kv_pairs) == (length, pairs)
    assert after.dataset.batch_size == after.dataset.eval_batch_size == 512
    assert after.experiment_name == name
    assert {p.split("[")[0] for p in _changed(after)} == {
        "experiment_name",
        "step.model.max_seq_len",
        "dataset.train",
        "dataset.test",
        "dataset.batch_size",
        "dataset.eval_batch_size",
    }


def test_the_loop_hands_its_epoch_budget_to_the_cosine() -> None:
    cfg = exp000()
    cfg.max_epochs = 9
    schedule = cfg.copy_tree().finalize().step.lr_schedule
    assert schedule == RecursiveCosine.Config(T_max=9)
    cfg.step.lr_schedule = PartialConfig(math.cos)
    assert cfg.copy_tree().finalize().step.lr_schedule == PartialConfig(math.cos)


def test_accuracy_is_the_mean_over_scored_positions_per_example() -> None:
    label = torch.tensor([[-100, 4, -100, 5], [6, -100, 7, 8]])
    preds = torch.tensor([[0, 4, 0, 0], [6, 0, 7, 8]])
    assert example_accuracies(preds, label) == [0.5, 1.0]


def test_the_mean_accuracy_sums_pairwise_as_numpy_does() -> None:
    """Pandas' mean is NumPy's pairwise sum over the count, not a running sum."""
    values = [0.1 * (i % 7) for i in range(200)]
    running = 0.0
    for value in values:
        running += value
    pairwise = float(np.sum(np.asarray(values)) / len(values))
    assert mean_accuracy(values) == pairwise
    assert mean_accuracy(values) != running / len(values)


def _tiny(tmp_path: Path, *, threshold: float = math.inf) -> MqarLoop.Config:
    """exp_smoke, writing under ``tmp_path``, stopping past ``threshold``."""
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    cfg.early_stopping_threshold = threshold
    return cfg


def _run(cfg: MqarLoop.Config) -> tuple[MqarLoop, list[float], list[dict[str, object]]]:
    """Train ``cfg``, keeping each update's loss and each test."""
    loop = cfg.make()
    assert isinstance(loop, MqarLoop)
    step = loop.step
    assert isinstance(step, MqarTrainStep)
    losses: list[float] = []
    tests: list[dict[str, object]] = []
    train_step, evaluate = step.train_step, loop.eval

    def recorded_step(**batch: object) -> object:
        result = train_step(**batch)
        losses.append(result["loss"].item())
        return result

    def recorded_eval() -> dict[str, object]:
        tests.append(evaluate())
        return tests[-1]

    step.__dict__["train_step"] = recorded_step
    loop.__dict__["eval"] = recorded_eval
    loop.train()
    return loop, losses, tests


def test_every_epoch_ends_in_one_test_and_the_rate_anneals(tmp_path: Path) -> None:
    loop, losses, tests = _run(_tiny(tmp_path))
    assert len(losses) == 4
    assert [sorted(t) for t in tests] == [["accuracy", "loss", "total_loss"]] * 2
    assert all(t["total_loss"] == t["loss"] for t in tests)
    step = loop.step
    assert isinstance(step, MqarTrainStep)
    rate = RecursiveCosine.Config(T_max=2).make().learning_rate(1e-4, step=1)
    assert {g["lr"] for g in step.optimizer.param_groups} == {rate}


def test_a_test_past_the_threshold_ends_the_run_before_the_next_update(
    tmp_path: Path,
) -> None:
    """Their ``fit`` breaks after the test; no update of the next epoch runs."""
    loop, losses, tests = _run(_tiny(tmp_path, threshold=-1.0))
    assert (len(losses), len(tests)) == (2, 1)
    assert loop.stop
    assert loop.current_epoch == 1


def test_the_test_is_their_batch_mean_loss_and_example_mean_accuracy(
    tmp_path: Path,
) -> None:
    loop = _tiny(tmp_path).make()
    try:
        step = loop.step
        data = loop.dataset
        assert isinstance(data, Mqar)
        metrics = loop.eval()
        loss = torch.zeros((), dtype=torch.float32)
        accuracies: list[float] = []
        batches = list(data.eval_dataloader())
        for batch in batches:
            result = step.eval_loss(**batch)
            loss = loss + result["loss"].reshape(()) / len(batches)
            accuracies += example_accuracies(result["model"].argmax(-1), batch["label"])
        assert metrics == {
            "loss": loss.item(),
            "accuracy": mean_accuracy(accuracies),
            "total_loss": loss.item(),
        }
        assert len(batches) == 2
    finally:
        loop.close()


def _record(cfg: MqarLoop.Config) -> dict[str, Tensor]:
    """Run a whole loop from its seeded init; return losses, tests, final weights."""
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        loop, losses, tests = _run(cfg)
        step = loop.step
        assert isinstance(step, MqarTrainStep)
        record = {name: p.detach().clone() for name, p in step.model.named_parameters()}
    record["losses"] = torch.tensor(losses, dtype=torch.float32)
    record["tests"] = torch.tensor(
        [[cast(float, t["loss"]), cast(float, t["accuracy"])] for t in tests],
        dtype=torch.float64,
    )
    return record


@pytest.fixture
def exp000_small(tmp_path: Path) -> MqarLoop.Config:
    """Return exp000 shrunk by size alone: its recipe, seed, and cosine kept.

    Sizes are exp_smoke's. Five examples in batches of 2 make three updates
    an epoch, the last short, so five updates cross one epoch boundary and
    its test. ``max_steps`` bounds the run in place of the epochs, whose
    count is also the cosine's horizon. Placement and output are the test's:
    the CPU, no checkpoints, ``tmp_path``.

    Args:
      tmp_path: The test's own directory, the run's ``base_dir``.

    Returns:
      cfg: The shrunk exp000.

    """
    cfg = exp000()
    cfg.base_dir = tmp_path
    cfg.checkpointer = None
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    model = cfg.step.model
    model.vocab_size = 20
    model.channels_in = 6
    model.max_seq_len = 8
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.vocab_size = model.vocab_size
        segment.seq_len = model.max_seq_len
        segment.num_kv_pairs = 2
    cfg.dataset.train[0].num_examples = 5
    cfg.dataset.test[0].num_examples = 3
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = 2
    cfg.max_steps = 5
    return cfg


def test_exp000_at_a_small_size_matches_the_golden(
    exp000_small: MqarLoop.Config,
    regenerate_b4b: bool,
) -> None:
    """Pin OUR exp000 bit for bit: data, init, five updates, a test, weights.

    Minted from this code after ``scripts/zoology_parity.py`` proved a whole
    tiny run of theirs and ours equal in lockstep; compares with that snapshot.
    One test runs, after the first epoch: ``num_steps_eval`` is 0, so a stop
    by steps adds none, and updates 4-5 run at the second epoch's rate.
    """
    record = _record(exp000_small)
    assert record["losses"].shape == (exp000_small.max_steps,)
    assert record["tests"].shape == (1, 2)
    assert_tensor_golden(_GOLDEN, record, regenerate=regenerate_b4b)


def test_the_loop_golden_detects_another_rate(exp000_small: MqarLoop.Config) -> None:
    cfg = exp000_small
    optimizer = cfg.step.optimizer
    assert isinstance(optimizer, PartialConfig)
    optimizer.lr = 2e-4
    with expect_golden_mismatch("backbone.blocks.0.mixer.proj_qkv.weight"):
        assert_tensor_golden(_GOLDEN, _record(cfg), regenerate=False)


def test_exp_smoke_shrinks_only_sizes_and_runs_on_the_cpu() -> None:
    cfg = exp_smoke()
    assert cfg.experiment_name == "exp_smoke"
    runtime = cfg.runtime
    assert isinstance(runtime, SingleProcess.Config)
    assert (runtime.device, cfg.max_epochs, cfg.checkpointer) == ("cpu", 2, None)
    assert cfg.early_stopping_threshold == math.inf
    model = cfg.step.model
    assert (model.vocab_size, model.channels_in, model.max_seq_len) == (20, 6, 8)
    assert model.num_layers == LAYERS
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        assert (segment.vocab_size, segment.seq_len, segment.num_kv_pairs) == (20, 8, 2)
    (train,), (test,) = cfg.dataset.train, cfg.dataset.test
    assert (train.num_examples, test.num_examples) == (7, 5)
    assert (cfg.dataset.batch_size, cfg.dataset.eval_batch_size) == (4, 3)


def test_a_stop_found_outside_the_exhausted_loader_does_not_raise(
    tmp_path: Path,
) -> None:
    """A boundary reached with a live iterator (a resume) records, never raises."""
    loop = _tiny(tmp_path, threshold=-1.0).make()
    try:
        loop._training = True
        loop.train_iter = iter([])
        loop.local_step = 1
        loop._on_epoch_boundary()
        assert loop.stop
        assert loop._terminal_epoch_evaluated
    finally:
        loop._training = False
        loop.close()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
