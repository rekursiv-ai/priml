from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

from configgle import PartialConfig
from torch.utils.checkpoint import checkpoint

import torch
import torch.distributed as dist

from priml.baselines.recurrent_depth.data import Batch
from priml.baselines.recurrent_depth.data_test import write_shard
from priml.baselines.recurrent_depth.experiments import (
    RecurrentDepthLoop,
    exp000,
    exp001,
    exp_smoke,
)
from priml.baselines.recurrent_depth.model_test import BATCH, LENGTH, VOCAB, tiny_model
from priml.baselines.recurrent_depth.optimizer import EllisAdam
from priml.baselines.recurrent_depth.train_step import (
    RecurrentDepthTrainStep,
    Trapezoid,
)
from priml.math.probability import weyl_randint
from priml.optimizers.composite import CompositeOptimizer
from priml.runtime import SingleProcess
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import (
    assert_pprint_golden,
    assert_tensor_golden,
    expect_golden_mismatch,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    import pytest

    from priml.train.custom_types import TrainStepOutput


_CWD: Final[Path] = Path(__file__).resolve().parent
_GOLDEN: Final[Path] = _CWD / "testdata" / "exp_smoke.pt"
PAD: Final = 5
"""A token of the tiny vocabulary standing in for their pad."""


def test_exp000_matches_its_golden_config() -> None:
    """Pin the whole finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(test_file=__file__, name="exp000", config=exp000())


def test_exp000_is_the_paper_s_run() -> None:
    cfg = exp000().copy_tree().finalize()
    model = cfg.step.model
    assert (model.vocab_size, model.channels_in) == (65_536, 5_280)
    assert (model.num_layers_prelude, model.num_layers_core, model.num_layers_coda) == (
        2,
        4,
        2,
    )
    attn, ffn = model.block.attn, model.block.ffn
    assert (attn.num_heads, attn.num_heads_kv, ffn.channels_hidden) == (55, 55, 17_920)
    assert (model.sampler.mean_recurrence, model.sampler.mean_backprop_depth) == (32, 8)
    assert model.block.std == (2 / (5 * 5_280)) ** 0.5
    assert model.checkpoint == PartialConfig(
        checkpoint,
        use_reentrant=False,
        preserve_rng_state=False,
        determinism_check="none",
    )
    step = cfg.step
    assert (step.gradient_clip_norm, step.dtype_autocast, step.pad_id) == (
        1.0,
        torch.bfloat16,
        65_509,
    )
    assert step.lr_schedule == Trapezoid.Config()
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer.Config)
    assert [cast(EllisAdam.Config, m).weight_decay for m in optimizer.optimizers] == [
        4e-5,
        4e-5,
        0.0,
    ]
    assert (cfg.max_steps, cfg.num_steps_eval, cfg.seed) == (47_683, 128, 233)
    assert cfg.model_torch_seed is torch.manual_seed
    assert (cfg.partial_depth_eval, cfg.eval_iters) == ([1, 4, 8, 16, 64], 1)
    assert cfg.dataset.batch_size == 1


def _changed(after: RecurrentDepthLoop.Config) -> set[str]:
    """Return the fields a fork sets differently from exp000's, before finalize."""
    _, *rows = exp000().udiff(after, mode="fields", finalize=False).splitlines()
    return {row.split()[0] for row in rows if row.strip()}


def test_exp001_changes_only_the_model_s_size() -> None:
    after = exp001()
    assert after.experiment_name == "exp001"
    model = after.step.model
    assert (model.channels_in, model.block.ffn.channels_hidden) == (256, 256)
    assert (model.block.attn.num_heads, model.block.attn.num_heads_kv) == (16, 8)
    assert _changed(after) == {
        "experiment_name",
        "step.model.channels_in",
        "step.model.num_layers_prelude",
        "step.model.num_layers_core",
        "step.model.num_layers_coda",
        "step.model.block.attn.num_heads",
        "step.model.block.attn.num_heads_kv",
        "step.model.block.ffn.channels_hidden",
    }
    with torch.device("meta"):
        built = after.step.model.make()
    c, kv = 256, 8 * 16
    block = 4 * c + (c + 2 * kv) * c + 2 * 16 * 16 + c * c + 2 * 256 * c + 256 * c
    total = 65_536 * c + 4 * block + 2 * c * c + c
    assert sum(p.numel() for p in built.parameters()) == total == 18_487_552


def test_exp_smoke_shrinks_sizes_and_the_run() -> None:
    after = exp_smoke()
    sizes = {
        "experiment_name",
        "step.model.channels_in",
        "step.model.block.attn.num_heads",
        "step.model.block.attn.num_heads_kv",
        "step.model.block.ffn.channels_hidden",
        "step.model.sampler.mean_recurrence",
        "step.model.sampler.mean_backprop_depth",
        "max_steps",
    }
    # Compilation and checkpoints are switched off whole; the list loses entries.
    whole = ("step.compile", "checkpointer", "partial_depth_eval")
    changed = _changed(after)
    assert {p for p in changed if not p.startswith(whole)} == sizes
    assert all(any(p.startswith(prefix) for p in changed) for prefix in whole)
    assert after.step.compile is None
    assert after.checkpointer is None
    assert after.partial_depth_eval == [1, 2]
    model = after.step.model
    assert (after.experiment_name, after.max_steps) == ("exp_smoke", 3)
    assert (model.channels_in, model.block.ffn.channels_hidden) == (12, 20)
    assert (model.block.attn.num_heads, model.block.attn.num_heads_kv) == (2, 2)
    assert (model.sampler.mean_recurrence, model.sampler.mean_backprop_depth) == (3, 2)


def _shards(root: Path) -> None:
    """Two train and two validation files of rows from the tiny vocabulary."""
    for split in ("train", "validation"):
        for index in range(2):
            # Thirteen rows: three full training batches and a short one.
            ids = weyl_randint(
                0,
                VOCAB,
                (13, LENGTH + 1),
                salt=index + 3 * (split == "train"),
            )
            rows = [[int(token) for token in row] for row in ids]
            write_shard(root / split / f"shard_{index}.parquet", rows, group=3)


def tiny_loop(tmp_path: Path) -> RecurrentDepthLoop.Config:
    """exp_smoke at the tiny model's sizes, on the CPU, reading shards in ``tmp_path``."""
    _shards(tmp_path / "data")
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    # A skipped first update, one taken, and the final validation.
    cfg.max_steps = 2
    model = tiny_model()
    model.checkpoint = cfg.step.model.checkpoint
    cfg.step.model = model
    cfg.step.dtype_autocast = None
    cfg.step.pad_id = PAD
    cfg.dataset.working_dir = "/data"
    cfg.dataset.batch_size = BATCH
    cfg.dataset.pad_id = PAD
    cfg.dataset.eos_id = PAD + 1
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    return cfg


def _run(
    cfg: RecurrentDepthLoop.Config,
) -> tuple[RecurrentDepthLoop, list[float], list[dict[str, object]]]:
    """Train ``cfg``, keeping each step's loss and each validation."""
    loop = cfg.make()
    assert isinstance(loop, RecurrentDepthLoop)
    step = loop.step
    assert isinstance(step, RecurrentDepthTrainStep)
    losses: list[float] = []
    tests: list[dict[str, object]] = []
    train_step, evaluate = step.train_step, loop.eval
    step.__dict__["train_step"] = _recording(train_step, losses)
    loop.__dict__["eval"] = _recording_eval(evaluate, tests)
    loop.train()
    return loop, losses, tests


def _recording(
    train_step: Callable[..., TrainStepOutput],
    losses: list[float],
) -> Callable[..., TrainStepOutput]:
    def recorded(**batch: object) -> TrainStepOutput:
        result = train_step(**batch)
        losses.append(result["loss"].item())
        return result

    return recorded


def _recording_eval(
    evaluate: Callable[[], dict[str, object]],
    tests: list[dict[str, object]],
) -> Callable[[], dict[str, object]]:
    def recorded() -> dict[str, object]:
        tests.append(evaluate())
        return tests[-1]

    return recorded


def test_validation_is_each_depth_s_mean_over_its_batches(tmp_path: Path) -> None:
    cfg = tiny_loop(tmp_path)
    cfg.eval_iters = 2
    loop = cfg.make()
    try:
        step = loop.step
        assert isinstance(step, RecurrentDepthTrainStep)
        torch.manual_seed(0)
        metrics = loop.eval()
        torch.manual_seed(0)
        depths = [1, 2, step.model.mean_recurrence]
        table = torch.zeros(2, 3)
        for column, depth in enumerate(depths):
            loader = iter(loop.dataset.eval_dataloader())
            for row in range(2):
                batch = cast(Batch, next(loader))
                table[row, column] = step.validation_loss(
                    batch["media"],
                    batch["label"],
                    depth=depth,
                )
        means = table.mean(dim=0)
        expected: dict[str, object] = {}
        for column, depth in enumerate(depths):
            expected[f"val_loss_{depth}"] = means[column].item()
            expected[f"val_ppl_{depth}"] = means[column].exp().item()
        expected["val_loss"] = expected["total_loss"] = means[-1].item()
        expected["val_ppl"] = means[-1].exp().item()
        assert metrics == expected
    finally:
        loop.close()


def test_validation_averages_its_means_over_ranks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = tiny_loop(tmp_path).make()
    reduced: list[Tensor] = []

    def all_reduce(tensor: Tensor, op: object) -> None:
        assert op is dist.ReduceOp.AVG
        reduced.append(tensor.clone())
        tensor.mul_(2.0)

    def size(*group: object) -> int:
        del group
        return 1

    def rank(*group: object) -> int:
        del group
        return 0

    try:
        torch.manual_seed(0)
        plain = loop.eval()
        # One rank of a group of one: the loaders ask for the rank and size.
        with monkeypatch.context() as patch:
            patch.setattr(dist, "is_initialized", lambda: True)
            patch.setattr(dist, "get_world_size", size)
            patch.setattr(dist, "get_rank", rank)
            patch.setattr(dist, "all_reduce", all_reduce)
            torch.manual_seed(0)
            doubled = loop.eval()
    finally:
        loop.close()
    assert len(reduced) == 1
    assert doubled["val_loss"] == 2 * cast(float, plain["val_loss"])


def _record(cfg: RecurrentDepthLoop.Config) -> dict[str, Tensor]:
    """Two steps and the final validation from the seeded init: losses, metrics, weights."""
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        loop, losses, tests = _run(cfg)
        step = loop.step
        assert isinstance(step, RecurrentDepthTrainStep)
        record = {name: p.detach().clone() for name, p in step.model.named_parameters()}
    record["losses"] = torch.tensor(losses, dtype=torch.float32)
    (final,) = tests
    record["validation"] = torch.tensor(
        [cast(float, final[key]) for key in sorted(final)],
        dtype=torch.float64,
    )
    return record


def test_exp_smoke_matches_the_golden(tmp_path: Path) -> None:
    """Pin OUR whole loop at the tiny size: seeded init, two steps, their validation.

    Minted from this code after ``scripts/recpre_parity.py`` proved init,
    loader, seven steps, and validation equal to theirs; compares with that
    snapshot, not with theirs.
    """
    assert_tensor_golden(_GOLDEN, _record(tiny_loop(tmp_path)))


def test_the_loop_golden_detects_another_seed(tmp_path: Path) -> None:
    cfg = tiny_loop(tmp_path)
    cfg.seed = 234
    with expect_golden_mismatch("adapter.weight"):
        assert_tensor_golden(_GOLDEN, _record(cfg))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
