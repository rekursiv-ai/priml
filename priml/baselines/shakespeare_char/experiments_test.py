from __future__ import annotations

from typing import TYPE_CHECKING, Final

from configgle import PartialConfig

import torch

from priml.baselines.nanochat.looped import LoopedNanoChatLM
from priml.baselines.nanochat.model import NanoChatLM
from priml.baselines.shakespeare_char.data import (
    RandomWindows,
    ShakespeareChar,
    StridedWindows,
)
from priml.baselines.shakespeare_char.experiments import (
    NanoGptLoop,
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    score,
)
from priml.baselines.shakespeare_char.model import NanoGpt
from priml.baselines.shakespeare_char.train_step import Cycles, NanoGptRate
from priml.baselines.shakespeare_char.train_step_test import tiny_step
from priml.math.schedules import cosine, one_cycle
from priml.model.attention.value_gated_attention import (
    DropoutSdpaCausal,
    ValueGatedAttention,
)
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.update_noise import NoisyUpdateBlock, UpdateDropout
from priml.paths import resolve_working_dir
from priml.runtime import SingleProcess
from priml.testing.golden import assert_pprint_golden
from priml.train.checkpointer import Checkpointer
from priml.train.grad_clip import GlobalNormClip


if TYPE_CHECKING:
    from pathlib import Path

    from priml.train.custom_types import TrainStepOutput


def test_exp000_matches_its_golden_config(regenerate_golden: bool) -> None:
    """Pin the whole finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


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
    assert cfg.dataset.batch_size == 64
    assert cfg.dataset.splits == [("train", 0.9), ("val", 0.1)]
    assert cfg.dataset.scorers == {
        split: RandomWindows.Config(num_batches=200, batch_size=64, context=256)
        for split in ("train", "val")
    }
    assert (cfg.max_steps, cfg.num_steps_eval) == (5000, 250)
    rate = cfg.step.lr_schedule
    assert isinstance(rate, NanoGptRate.Config)
    assert (rate.warmup_steps, rate.decay_steps, rate.min_lr) == (100, 5000, 1e-4)
    assert cfg.step.clip == GlobalNormClip.Config(max_norm=1.0)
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


def _tiny_loop(tmp_path: Path) -> NanoGptLoop.Config:
    """``exp000`` on the tiny step and 49 characters, 44 of them the training share."""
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
    for scorer in cfg.dataset.scorers.values():
        assert isinstance(scorer, RandomWindows.Config)
        scorer.num_batches = 3
    return cfg


def test_evaluation_is_estimate_loss(tmp_path: Path) -> None:
    """train.py's ``estimate_loss``: per split, a float32 mean of ``loss.item()``s.

    The training split first, then validation, from the generator training
    draws from; the validation mean is the ``total_loss`` the run ranks by.
    """
    loop = _tiny_loop(tmp_path).make()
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
            "train_loss": expected["train"],
            "val_loss": expected["val"],
            "total_loss": expected["val"],
        }
        assert expected["val"] != expected["train"]
        assert torch.equal(data.generator.get_state(), after)
    finally:
        loop.close()


class _ScriptedStep:
    """Returns scripted losses, float64 CPU scalars, one per batch in order."""

    def __init__(self, losses: list[float]) -> None:
        self.losses = iter(torch.tensor(losses, dtype=torch.float64))

    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        return batch

    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        del preprocessed_batch
        loss = next(self.losses).reshape(1)
        return {"loss": loss, "model": loss}


def test_score_reads_each_batch_s_mean_loss_and_window_count() -> None:
    """The scorer averages; ``score`` hands it each batch's loss and size in order."""
    step = _ScriptedStep([0.25, 0.5])
    batches = [{"media": torch.zeros(3, 4)}, {"media": torch.zeros(2, 4)}]
    scorer = StridedWindows.Config(context=4, batch_size=3).make()
    assert score(step, batches, scorer) == (0.25 * 3 + 0.5 * 2) / 5


def _held_out_loop(tmp_path: Path, *, eval_only: bool) -> NanoGptLoop.Config:
    """Cut the tiny loop's 49 characters 29/10/10; tile and hold out the last share."""
    cfg = _tiny_loop(tmp_path)
    cfg.dataset.splits = [("train", 0.6), ("val", 0.2), ("test", 0.2)]
    tiled = cfg.dataset.scorers["test"] = StridedWindows.Config()
    tiled.batch_size = 2
    cfg.dataset.held_out = ["test"]
    cfg.eval_only = eval_only
    return cfg


def test_a_training_run_never_scores_a_held_out_split(tmp_path: Path) -> None:
    loop = _held_out_loop(tmp_path, eval_only=False).make()
    try:
        assert set(loop.eval()) == {"train_loss", "val_loss", "total_loss"}
    finally:
        loop.close()


def test_an_evaluation_only_run_also_scores_a_held_out_split(tmp_path: Path) -> None:
    """Every tiled window counts once: batch losses weighted by their windows.

    The 10-character test share gives (10 - 1) // 4 = 2 windows of the tiny
    model's 4 characters, in one batch of 2; the random splits' draws are
    unchanged.
    """
    loop = _held_out_loop(tmp_path, eval_only=True).make()
    try:
        data = loop.dataset
        assert isinstance(data, ShakespeareChar)
        start = data.generator.get_state()
        result = loop.eval()
        after = data.generator.get_state()
        data.generator.set_state(start)
        for split in ("train", "val"):
            list(data.eval_dataloader(split))
        assert torch.equal(data.generator.get_state(), after)
        (batch,) = data.eval_dataloader("test")
        assert len(batch["media"]) == 2
        assert result["test_loss"] == loop.step.eval_loss(**batch)["loss"].item()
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
    # Before finalize, which broadcasts the one template to a per-layer list.
    unfinalized = exp001().step.model
    assert isinstance(unfinalized, NanoChatLM.Config)
    attention = unfinalized.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    assert (attention.channels_head, attention.window_pattern) == (26, "L")
    kernel = attention.kernel
    assert isinstance(kernel, DropoutSdpaCausal.Config)
    assert kernel.dropout == 0.4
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


def test_exp002_adds_the_long_warmup_restart_and_nothing_else() -> None:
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
        PartialConfig(one_cycle, warmup_fraction=2000 / before.max_steps, initial=0.0),
    ]
    assert after.step.reset_optimizer_at == [before.max_steps]
    assert (after.max_steps, after.step.train_budget_steps) == (16_000, 16_000)


RESTART: Final = {
    "max_steps",
    "step.train_budget_steps",
    "step.reset_optimizer_at",
    "step.lr_schedule",
    "step.lr_schedule.func",
}
"""Fields the restart changes from exp001, as :func:`_raw_changes` names them."""


def _raw_changes(after: NanoGptLoop.Config) -> set[str]:
    """Return the fields a fork's factory sets differently from exp001's, before finalize."""
    _, *rows = exp001().udiff(after, mode="fields", finalize=False).splitlines()
    return {
        row.split()[0].split("[")[0].split(".schedules")[0]
        for row in rows
        if row.strip()
    }


def test_exp003_adds_update_dropout_and_exp002_s_restart_to_exp001() -> None:
    after = exp003()
    assert after.experiment_name == "exp003"
    model = after.step.model
    assert isinstance(model, NanoChatLM.Config)
    block = model.template
    assert isinstance(block, NoisyUpdateBlock.Config)
    assert block.noise == UpdateDropout.Config(dropout=0.1)
    plain = TransformerBlock.Config()
    plain.update(block, skip_missing=True)
    old = exp001().step.model
    assert isinstance(old, NanoChatLM.Config)
    assert plain == old.template
    with torch.device("meta"):
        weights = sum(p.numel() for p in model.make().parameters())
    assert weights == 792_284
    restart = exp002()
    assert after.step.lr_schedule == restart.step.lr_schedule
    assert after.step.reset_optimizer_at == restart.step.reset_optimizer_at
    assert (after.max_steps, after.step.train_budget_steps) == (16_000, 16_000)
    assert _raw_changes(after) == {
        "experiment_name",
        "step.model.block",
        "step.model.block.noise",
        "step.model.block.noise.dropout",
        *RESTART,
    }


def test_exp004_loops_exp001_with_update_dropout_0_2_and_the_restart() -> None:
    after = exp004()
    assert after.experiment_name == "exp004"
    model = after.step.model
    assert isinstance(model, LoopedNanoChatLM.Config)
    assert model.pass_blocks == [0, 1, 2, 3, 4, 5] * 4
    block = model.template
    assert isinstance(block, NoisyUpdateBlock.Config)
    assert block.noise == UpdateDropout.Config(dropout=0.2)
    restart = exp002()
    assert after.step.lr_schedule == restart.step.lr_schedule
    assert after.step.reset_optimizer_at == restart.step.reset_optimizer_at
    assert (after.max_steps, after.step.train_budget_steps) == (16_000, 16_000)
    # The model's class and pass order, the block's noise, and the restart.
    assert _raw_changes(after) == {
        "experiment_name",
        "step.model",
        "step.model.pass_blocks",
        "step.model.block",
        "step.model.block.noise",
        "step.model.block.noise.dropout",
        *RESTART,
    }
    with torch.device("meta"):
        weights = sum(p.numel() for p in after.step.model.make().parameters())
    assert weights == 792_284


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
