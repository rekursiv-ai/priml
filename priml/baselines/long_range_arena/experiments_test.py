from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Final, cast

from configgle import PartialConfig

import torch

from priml.baselines.long_range_arena.data import VOCAB, BufferShuffle
from priml.baselines.long_range_arena.data_test import write_listops
from priml.baselines.long_range_arena.experiments import (
    ListOpsLoop,
    eval000,
    exp000,
    exp_smoke,
    summarize,
)
from priml.baselines.long_range_arena.train_step import ListOpsTrainStep, RsqrtWarmup
from priml.runtime import SingleProcess
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import (
    assert_pprint_golden,
    assert_tensor_golden,
    expect_golden_mismatch,
    rng_fingerprint,
)


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_exp000_matches_its_golden_config(regenerate_golden: bool) -> None:
    """Pin the whole finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


def test_exp000_is_their_listops_transformer() -> None:
    cfg = exp000().copy_tree().finalize()
    model = cfg.step.model
    assert (model.vocab_size, model.max_seq_len, model.channels_in) == (
        len(VOCAB) + 2,
        2000,
        512,
    )
    assert (model.heads, model.channels_head, model.channels_hidden) == (8, 64, 1024)
    assert (
        model.num_layers,
        model.num_classes,
        model.dropout,
        model.dropout_attention,
    ) == (4, 10, 0.1, 0.1)
    adam = cfg.step.optimizer
    assert isinstance(adam, PartialConfig)
    made = cast(partial[object], adam.make())
    assert made.func is torch.optim.AdamW
    assert made.keywords == {
        "lr": 0.05,
        "betas": (0.9, 0.98),
        "eps": 1e-9,
        "weight_decay": 0.1,
    }
    assert cfg.step.lr_schedule == RsqrtWarmup.Config(warmup_steps=1000)
    assert cfg.step.compile is None
    assert (cfg.max_steps, cfg.step.train_budget_steps, cfg.num_steps_eval) == (
        5000,
        5000,
        50,
    )
    assert cfg.eval_every_epoch is False
    data = cfg.dataset
    assert (data.max_length, data.batch_size, data.task_name) == (2000, 32, "basic")
    assert [
        s.buffer_size
        for s in data.train_shuffles
        if isinstance(s, BufferShuffle.Config)
    ] == [10_000, 1024]
    assert [
        s.buffer_size for s in data.eval_shuffles if isinstance(s, BufferShuffle.Config)
    ] == [10_000]


def test_eval000_scores_exp000s_checkpoint_and_changes_nothing_else() -> None:
    base, fork = exp000().copy_tree().finalize(), eval000().copy_tree().finalize()
    assert fork.eval_only
    fork.eval_only = False
    assert fork == base


def test_the_summary_divides_the_sums_by_the_count() -> None:
    summary = summarize(
        [
            {
                "loss": torch.tensor(3.0),
                "accuracy": torch.tensor(1, dtype=torch.int32),
                "denominator": torch.tensor(2.0),
            },
            {
                "loss": torch.tensor(1.5),
                "accuracy": torch.tensor(2, dtype=torch.int32),
                "denominator": torch.tensor(1.0),
            },
        ],
    )
    assert summary == {
        "loss": 1.5,
        "accuracy": 1.0,
        "perplexity": float(torch.exp(torch.tensor(1.5))),
    }


def test_perplexity_is_clipped_at_ten_thousand() -> None:
    summary = summarize(
        [
            {
                "loss": torch.tensor(20.0),
                "accuracy": torch.tensor(0, dtype=torch.int32),
                "denominator": torch.tensor(1.0),
            },
        ],
    )
    assert summary["perplexity"] == 1.0e4


def _tiny(tmp_path: Path) -> ListOpsLoop.Config:
    """exp_smoke with ``tmp_path`` as its resource root, ListOps generated beneath."""
    cfg = exp_smoke()
    cfg.base_dir = tmp_path
    directory = tmp_path / str(cfg.dataset.working_dir).lstrip("/")
    directory.mkdir(parents=True)
    write_listops(directory)
    return cfg


def test_evaluation_scores_validation_and_test_only_in_an_eval_only_run(
    tmp_path: Path,
) -> None:
    loop = _tiny(tmp_path).make()
    try:
        metrics = loop.eval()
        assert sorted(metrics) == [
            "total_loss",
            "val_accuracy",
            "val_loss",
            "val_perplexity",
        ]
        assert metrics["total_loss"] == metrics["val_loss"]
        loop.eval_only = True
        assert sorted(loop.eval()) == [
            "test_accuracy",
            "test_loss",
            "test_perplexity",
            "total_loss",
            "val_accuracy",
            "val_loss",
            "val_perplexity",
        ]
    finally:
        loop.close()


def test_exp_smoke_trains_its_updates(tmp_path: Path) -> None:
    loop = _tiny(tmp_path).make()
    loop.train()
    assert loop.step.global_step == 6


def test_exp_smoke_shrinks_only_sizes_and_runs_on_the_cpu() -> None:
    cfg = exp_smoke()
    runtime = cfg.runtime
    assert isinstance(runtime, SingleProcess.Config)
    assert (cfg.experiment_name, runtime.device, cfg.checkpointer) == (
        "exp_smoke",
        "cpu",
        None,
    )
    model = cfg.step.model
    assert (model.max_seq_len, model.channels_in, model.heads, model.channels_head) == (
        8,
        4,
        2,
        5,
    )
    assert (model.channels_hidden, model.num_layers) == (7, 2)
    assert (cfg.dataset.batch_size, cfg.max_steps, cfg.num_steps_eval) == (3, 6, 3)
    assert cfg.step.optimizer == exp000().step.optimizer


def _exp000_tiny(tmp_path: Path) -> ListOpsLoop.Config:
    """exp000 shrunk by size only, its data generated small beneath ``tmp_path``."""
    cfg = exp000()
    cfg.base_dir = tmp_path
    model = cfg.step.model
    model.max_seq_len = 8
    model.channels_in = 4
    model.heads = 2
    model.channels_head = 5
    model.channels_hidden = 7
    model.num_layers = 1
    cfg.dataset.batch_size = 3
    cfg.max_steps = 5
    cfg.seed = 0
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    directory = tmp_path / str(cfg.dataset.working_dir).lstrip("/")
    directory.mkdir(parents=True)
    write_listops(directory, num_train=3, num_valid=2, num_test=2)
    return cfg


def _exp000_record(cfg: ListOpsLoop.Config) -> dict[str, torch.Tensor]:
    """Train through the real loop, then score validation: the final state and metrics."""
    with host_agnostic_numerics(), torch.random.fork_rng(devices=[]):
        loop = cfg.make()
        try:
            loop.train()
            metrics = loop.eval()
            step = loop.step
            assert isinstance(step, ListOpsTrainStep)
            optimizer = step.optimizer
            assert isinstance(optimizer, torch.optim.AdamW)
            record = {"global_step": torch.tensor(step.global_step)}
            for name, parameter in step.model.named_parameters():
                state = cast(dict[str, torch.Tensor], optimizer.state[parameter])
                record[f"param/{name}"] = parameter.detach().clone()
                record[f"exp_avg/{name}"] = state["exp_avg"]
                record[f"exp_avg_sq/{name}"] = state["exp_avg_sq"]
            for key in ("val_loss", "val_accuracy"):
                value = metrics[key]
                assert isinstance(value, float)
                record[f"eval/{key}"] = torch.tensor(value)
            record["rng"] = rng_fingerprint()
        finally:
            loop.close()
    return record


def test_exp000_trains_five_updates_and_validates_as_its_golden(
    tmp_path: Path,
    regenerate_b4b: bool,
) -> None:
    """Pin exp000 at smoke size, bit for bit: data, init, five AdamW updates, validation.

    Changed from exp000 are sizes only: positions, width, heads, head width, MLP
    width, depth, batch, the update count, and the data: 3 training examples
    (one batch, so the 5 updates are 5 shuffled passes) and 2 validation
    examples (one batch). The recipe -- AdamW and its settings, the rsqrt
    warmup, the loss, init, dropout, shuffles -- is exp000's. The seed is
    pinned and the run is on the CPU, so the golden replays.
    """
    assert_tensor_golden(
        _CWD / "testdata" / "exp000.pt",
        _exp000_record(_exp000_tiny(tmp_path)),
        regenerate=regenerate_b4b,
    )


def test_the_exp000_golden_detects_a_changed_layer_norm_epsilon(tmp_path: Path) -> None:
    cfg = _exp000_tiny(tmp_path)
    cfg.step.model.eps = 1e-5
    with expect_golden_mismatch("param/"):
        assert_tensor_golden(
            _CWD / "testdata" / "exp000.pt",
            _exp000_record(cfg),
            regenerate=False,
        )


def test_the_exp000_golden_detects_a_changed_adam_beta(tmp_path: Path) -> None:
    cfg = _exp000_tiny(tmp_path)
    adam = cfg.step.optimizer
    assert isinstance(adam, PartialConfig)
    adam.betas = (0.9, 0.981)
    with expect_golden_mismatch("exp_avg/"):
        assert_tensor_golden(
            _CWD / "testdata" / "exp000.pt",
            _exp000_record(cfg),
            regenerate=False,
        )


def test_the_exp000_golden_detects_reordered_token_ids(tmp_path: Path) -> None:
    cfg = _exp000_tiny(tmp_path)
    cfg.dataset.vocab = [*cfg.dataset.vocab[1:], cfg.dataset.vocab[0]]
    with expect_golden_mismatch("param/embed"):
        assert_tensor_golden(
            _CWD / "testdata" / "exp000.pt",
            _exp000_record(cfg),
            regenerate=False,
        )


def test_the_loop_derives_the_model_s_vocabulary_from_the_data() -> None:
    cfg = exp000()
    cfg.dataset.vocab = ["a", "b", "c"]
    cfg.step.model.max_seq_len = 9
    final = cfg.copy_tree().finalize()
    assert (final.step.model.vocab_size, final.dataset.max_length) == (5, 9)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
