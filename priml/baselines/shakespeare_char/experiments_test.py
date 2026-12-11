from __future__ import annotations

from typing import TYPE_CHECKING

from configgle import PartialConfig

import torch

from priml.baselines.nanochat.model import NanoChatLM
from priml.baselines.shakespeare_char.data import ShakespeareChar
from priml.baselines.shakespeare_char.experiments import (
    NanoGptLoop,
    exp000,
    exp001,
    exp002,
)
from priml.baselines.shakespeare_char.model import NanoGpt
from priml.baselines.shakespeare_char.train_step import Cycles, NanoGptRate
from priml.baselines.shakespeare_char.train_step_test import tiny_step
from priml.math.schedules import cosine, one_cycle
from priml.paths import resolve_working_dir
from priml.runtime import SingleProcess
from priml.testing.golden import assert_pprint_golden
from priml.train.checkpointer import Checkpointer


if TYPE_CHECKING:
    from pathlib import Path


def test_exp000_matches_its_golden_config() -> None:
    """Pin the whole finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(test_file=__file__, name="exp000", config=exp000())


def test_exp000_is_train_shakespeare_char() -> None:
    cfg = exp000().copy_tree().finalize()
    model = cfg.step.model
    assert isinstance(model, NanoGpt.Config)
    assert (model.num_layers, model.block.attn.num_heads, model.channels_in) == (
        6,
        6,
        384,
    )
    assert (model.max_seq_len, model.dropout, model.vocab_size) == (256, 0.2, 65)
    assert (cfg.dataset.batch_size, cfg.dataset.num_eval_batches) == (64, 200)
    assert (cfg.max_steps, cfg.num_steps_eval) == (5000, 250)
    rate = cfg.step.lr_schedule
    assert isinstance(rate, NanoGptRate.Config)
    assert (rate.warmup_steps, rate.decay_steps, rate.min_lr) == (100, 5000, 1e-4)
    assert cfg.step.gradient_clip_norm == 1.0
    assert cfg.step.dtype_autocast == torch.bfloat16
    runtime = cfg.runtime
    assert isinstance(runtime, SingleProcess.Config)
    assert runtime.float32_matmul_precision == "high"
    checkpointer = cfg.checkpointer
    assert isinstance(checkpointer, Checkpointer.Config)
    assert (checkpointer.best_metric, checkpointer.best_mode) == ("total_loss", "min")


def test_the_loop_hands_the_data_the_model_s_geometry_and_the_seed() -> None:
    cfg = exp000()
    cfg.step.model.vocab_size = 11
    cfg.step.model.max_seq_len = 13
    final = cfg.copy_tree().finalize()
    assert (final.dataset.vocab_size, final.dataset.max_seq_len) == (11, 13)
    assert final.dataset.seed == 0
    cfg.seed = 3
    assert cfg.copy_tree().finalize().dataset.seed == 3


def test_a_seed_override_with_its_own_name_trains_in_its_own_run_directory() -> None:
    """Seeds run as ``--override seed=N --override experiment_name=...``."""
    cfg = exp001()
    cfg.seed = 2
    cfg.experiment_name = "exp001_seed2"
    final = cfg.copy_tree().finalize()
    assert final.dataset.seed == 2
    assert str(final.working_dir).endswith("/runs/shakespeare_char/exp001_seed2")


def test_evaluation_is_estimate_loss(tmp_path: Path) -> None:
    """train.py's ``estimate_loss``: per split, a float32 mean of ``loss.item()``s.

    The training split first, then validation, from the generator training
    draws from; the validation mean is the ``total_loss`` the run ranks by.
    """
    cfg = exp000()
    cfg.base_dir = tmp_path
    text = resolve_working_dir(tmp_path, cfg.dataset.working_dir)
    text.mkdir(parents=True)
    (text / "input.txt").write_text("abcdefg" * 6 + "gfedcba")
    cfg.step = tiny_step()
    cfg.runtime = SingleProcess.Config(device="cpu")
    cfg.checkpointer = None
    cfg.dataset.batch_size = 2
    cfg.dataset.eval_batch_size = 5
    cfg.dataset.num_eval_batches = 3
    loop = cfg.make()
    try:
        data = loop.dataset
        assert isinstance(data, ShakespeareChar)
        start = data.generator.get_state()
        result = loop.eval()
        after = data.generator.get_state()
        data.generator.set_state(start)
        expected: dict[str, float] = {}
        for split in ("train", "val"):
            losses = torch.zeros(3)
            for k, batch in enumerate(data.eval_dataloader(split)):
                losses[k] = loop.step.eval_loss(**batch)["loss"].item()
            expected[split] = losses.mean().item()
        assert result == {
            "total_loss": expected["val"],
            "train_loss": expected["train"],
        }
        assert expected["val"] != expected["train"]
        assert torch.equal(data.generator.get_state(), after)
    finally:
        loop.close()


def _changed(before: NanoGptLoop.Config, after: NanoGptLoop.Config) -> set[str]:
    _, *rows = before.udiff(after, mode="fields").splitlines()
    return {row.split()[0] for row in rows if row.strip()}


def test_exp001_is_sic2_exp730_on_nanogpt_s_data_update_and_evaluation() -> None:
    before = exp000().copy_tree().finalize()
    after = exp001().copy_tree().finalize()
    model = after.step.model
    assert isinstance(model, NanoChatLM.Config)
    assert (model.num_layers, model.channels_in, model.vocab_size) == (6, 104, 65)
    with torch.device("meta"):
        weights = sum(p.numel() for p in model.make().parameters())
    # Embedding and head, then per layer q, k, v, out and the 416-wide MLP,
    # then each layer's two residual-mix scalars.
    assert weights == 2 * 65 * 104 + 6 * (4 * 104 * 104 + 2 * 104 * 416) + 6 * 2
    assert weights == 792_284
    assert after.step.optimizer == PartialConfig(
        torch.optim.AdamW,
        lr=2e-3,
        betas=(0.9, 0.999),
        weight_decay=1.0,
    )
    assert after.step.lr_schedule == PartialConfig(cosine)
    assert after.step.reset_optimizer_at == []
    assert (after.max_steps, after.step.train_budget_steps) == (8000, 8000)
    changed = {p for p in _changed(before, after) if not p.endswith("dir")}
    # Only the model, the optimizer, the rate, and the budget move: data,
    # evaluation, checkpointing, and execution are exp000's.
    assert {p.split(".")[0] for p in changed} == {
        "experiment_name",
        "max_steps",
        "step",
    }
    assert {
        p.split(".")[1].split("[")[0] for p in changed if p.startswith("step.")
    } == {"model", "optimizer", "lr_schedule", "train_budget_steps"}


def test_exp002_adds_exp889_s_restart_and_nothing_else() -> None:
    before = exp001().copy_tree().finalize()
    after = exp002().copy_tree().finalize()
    assert (before.experiment_name, after.experiment_name) == ("exp001", "exp002")
    changed = {p for p in _changed(before, after) if not p.endswith("dir")}
    assert {p.split("[")[0].split(".schedules")[0] for p in changed} == {
        "experiment_name",
        "max_steps",
        "step.train_budget_steps",
        "step.reset_optimizer_at",
        "step.lr_schedule",
        "step.lr_schedule.func",
    }
    cycles = after.step.lr_schedule
    assert isinstance(cycles, Cycles.Config)
    assert cycles.schedules == [
        PartialConfig(cosine),
        PartialConfig(one_cycle, warmup_fraction=500 / before.max_steps, initial=0.0),
    ]
    assert after.step.reset_optimizer_at == [before.max_steps]
    assert (after.max_steps, after.step.train_budget_steps) == (16_000, 16_000)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
