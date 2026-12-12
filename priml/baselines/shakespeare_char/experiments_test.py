from __future__ import annotations

from typing import TYPE_CHECKING

from configgle import PartialConfig

import pytest
import torch

from priml.baselines.nanochat.model import NanoChatLM
from priml.baselines.shakespeare_char.data import ShakespeareChar
from priml.baselines.shakespeare_char.experiments import (
    NanoGptLoop,
    estimate_loss,
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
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


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from priml.train.custom_types import TrainStepOutput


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
    cfg.dataset.num_eval_batches = 3
    return cfg


def test_evaluation_is_estimate_loss(tmp_path: Path) -> None:
    """train.py's ``estimate_loss``: per split, a float32 mean of ``loss.item()``s.

    The training split first, then validation, from the generator training
    draws from; the validation mean is the ``total_loss`` the run ranks by.
    A training run never scores the test slice, so nothing is picked on it.
    """
    cfg = _tiny_loop(tmp_path)
    cfg.dataset.num_test_chars = 19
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


class _TwoBatchesPerSplit:
    """Two batches per split; the scripted step never reads them."""

    def eval_dataloader(self, split: str = "val") -> Iterator[Mapping[str, object]]:
        yield from ({"media": split}, {"media": split})


def test_estimate_loss_averages_in_a_cpu_float32_vector_under_any_default() -> None:
    """train.py's ``losses = torch.zeros(eval_iters)``: float32, on the CPU.

    The validation losses' float32 mean differs from their float64 mean, and
    a vector built on the default device would be meta here, with no value.
    """
    losses = [0.2, 0.3, 0.1, 0.7]
    step = _ScriptedStep(losses)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.device("meta"):
            result = estimate_loss(step, _TwoBatchesPerSplit())
    finally:
        torch.set_default_dtype(previous)
    as32 = torch.tensor(losses, dtype=torch.float32)
    assert result == {
        "train_loss": as32[:2].mean().item(),
        "total_loss": as32[2:].mean().item(),
    }
    assert result["total_loss"] != (0.1 + 0.7) / 2


def test_an_evaluation_only_run_also_scores_the_test_slice(tmp_path: Path) -> None:
    """Every test window counts once: batch losses weighted by their windows.

    (19 - 1) // 4 = 4 windows of the tiny model's 4 characters, in batches of
    3 and 1, so an unweighted mean of the two batch losses would differ.
    """
    cfg = _tiny_loop(tmp_path)
    cfg.dataset.num_test_chars = 19
    cfg.dataset.eval_batch_size = 3
    cfg.eval_only = True
    loop = cfg.make()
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
        batches = list(data.eval_dataloader("test"))
        assert [len(b["media"]) for b in batches] == [3, 1]
        first, last = (loop.step.eval_loss(**b)["loss"].item() for b in batches)
        assert result["test_loss"] == (first * 3 + last * 1) / 4
        assert first != last
    finally:
        loop.close()


def test_scoring_an_absent_test_slice_is_refused(tmp_path: Path) -> None:
    cfg = _tiny_loop(tmp_path)
    cfg.eval_only = True
    loop = cfg.make()
    try:
        with pytest.raises(ValueError, match="num_test_chars"):
            loop.eval()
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
    assert after.dataset.num_test_chars == 50_000
    changed = {p for p in _changed(before, after) if not p.endswith("dir")}
    # Only the model, the optimizer, the rate, the budget, and the test slice
    # move: batches, evaluation, checkpointing, and execution are exp000's.
    assert {p.split(".")[0] for p in changed} == {
        "experiment_name",
        "max_steps",
        "step",
        "dataset",
    }
    assert {p for p in changed if p.startswith("dataset.")} == {
        "dataset.num_test_chars",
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


def test_exp003_adds_dropout_on_each_block_s_update_and_nothing_else() -> None:
    before, after = exp001(), exp003()
    assert after.experiment_name == "exp003"
    model = after.step.model
    assert isinstance(model, NanoChatLM.Config)
    block = model.template
    assert isinstance(block, NoisyUpdateBlock.Config)
    assert block.noise == UpdateDropout.Config(dropout=0.1)
    plain = TransformerBlock.Config()
    plain.update(block, skip_missing=True)
    old = before.step.model
    assert isinstance(old, NanoChatLM.Config)
    assert plain == old.template
    _, *rows = before.udiff(after, mode="fields", finalize=False).splitlines()
    changed = {row.split()[0].split("[")[0] for row in rows if row.strip()}
    # The block's class, and its noise slot, set to dropout 0.1.
    assert changed == {
        "experiment_name",
        "step.model.block",
        "step.model.block.noise",
        "step.model.block.noise.dropout",
    }
    with torch.device("meta"):
        weights = sum(p.numel() for p in after.step.model.make().parameters())
    assert weights == 792_284


def test_exp004_adds_exp003_s_update_dropout_to_the_restart() -> None:
    before, after = exp002(), exp004()
    assert after.experiment_name == "exp004"
    model = after.step.model
    assert isinstance(model, NanoChatLM.Config)
    block = model.template
    assert isinstance(block, NoisyUpdateBlock.Config)
    noisy = exp003().step.model
    assert isinstance(noisy, NanoChatLM.Config)
    assert block == noisy.template
    _, *rows = before.udiff(after, mode="fields", finalize=False).splitlines()
    changed = {row.split()[0].split("[")[0] for row in rows if row.strip()}
    assert changed == {
        "experiment_name",
        "step.model.block",
        "step.model.block.noise",
        "step.model.block.noise.dropout",
    }


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
