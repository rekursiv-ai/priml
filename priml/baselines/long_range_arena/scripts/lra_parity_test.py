"""Unit tests of the parity proofs' comparison logic, not of Long Range Arena.

The proofs read what ``lra_reference.py`` saved from their stack. Here those
records are written by the test: by hand where the expected value is small
enough to state (ids, rates, counts), and from this port, with its own dropout
masks, where it is not (a model's parameters after an update). A record written from
the port must prove identical; each tampered one must be reported, in the
proof and with the kind (exact or measured) the docstring promises.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast
from unittest import mock

import json
import subprocess
import sys

from torch import Tensor

import numpy as np
import pytest
import torch

from priml.baselines.long_range_arena import generator
from priml.baselines.long_range_arena.data import VOCAB
from priml.baselines.long_range_arena.experiments import exp000, summarize
from priml.baselines.long_range_arena.scripts import lra_parity, lra_reference
from priml.baselines.long_range_arena.train_step import (
    ListOpsTrainStep,
    Metrics,
    RsqrtWarmup,
    metrics,
)


if TYPE_CHECKING:
    from collections.abc import Iterator


STEPS: Final = 1
"""Updates each model proof replays here (``lra_reference.STEPS`` patched):
the per-update comparison is a loop body, so one update covers it."""


def test_compare_reports_shape_dtype_and_each_difference() -> None:
    a = torch.tensor([1.0, 2.0, float("nan")])
    assert lra_parity.compare("x", a, a.clone()) is None
    assert lra_parity.compare("x", a, a[:2]) == "x: SHAPE (3,) vs (2,)"
    assert lra_parity.compare("x", a, a.double()) == (
        "x: DTYPE torch.float32 vs torch.float64"
    )
    nudged = a.clone()
    nudged[1] = torch.nextafter(nudged[1], torch.tensor(3.0))
    assert lra_parity.compare("x", a, nudged) == (
        "x: DIFFERS in 1 of 3, first at flat 1: theirs 2.0 ours "
        f"{nudged[1].item()!r}, max_ulp=1"
    )
    found = lra_parity.compare("n", torch.tensor([3, 4]), torch.tensor([3, 5]))
    assert (
        found == "n: DIFFERS in 1 of 2, first at flat 1: theirs 4 ours 5, max_ulp=n/a"
    )


def test_ulps_counts_steps_across_zero_and_in_float64() -> None:
    tiny = torch.tensor([1e-45], dtype=torch.float32)
    assert lra_parity.ulps(-tiny, tiny) == 2
    one = torch.tensor([1.0], dtype=torch.float64)
    assert lra_parity.ulps(one, torch.nextafter(one, one + 1)) == 1


def test_relative_scales_by_the_largest_magnitude() -> None:
    theirs = torch.tensor([4.0, 1e-30])
    assert lra_parity.relative(theirs, torch.tensor([4.0, 1.0])) == 1 / 4
    assert lra_parity.relative(torch.zeros(2), torch.tensor([0.0, 0.5])) == 0.5


def test_counted_draws_match_the_generator_they_wrap() -> None:
    draws = lra_parity.CountedDraws(generator.seeded(3))
    plain = generator.seeded(3)
    assert [draws.random(), draws.choice([1, 2, 3]), draws.randint(1, 4)] == [
        plain.random(),
        plain.choice([1, 2, 3]),
        plain.randint(1, 4),
    ]
    assert draws.counts == Counter({"random": 1, "choice3": 1, "randint": 1})


def test_the_name_map_covers_every_parameter() -> None:
    config = lra_parity.step_config("train_smoke")
    model = config.model.copy_tree().make()
    mapping = lra_parity.name_map(config.model.num_layers)
    assert sorted(mapping) == sorted(n for n, _ in model.named_parameters())
    assert mapping["blocks.1.attn.out.weight"] == (
        "encoderblock_1/MultiHeadDotProductAttention_1/out/kernel",
        True,
    )
    assert mapping["embed.weight"] == ("Embed_0/embedding", False)


def test_their_kernel_is_our_transposed_weight() -> None:
    theirs = torch.arange(2 * 3 * 4).reshape(2, 3, 4)
    ours = lra_parity.ours_from_theirs(theirs, torch.Size([12, 2]), kernel=True)
    assert torch.equal(ours, theirs.reshape(2, 12).T)
    plain = lra_parity.ours_from_theirs(theirs, torch.Size([4, 6]), kernel=False)
    assert torch.equal(plain, theirs.reshape(4, 6))


def test_their_masks_drop_in_their_arithmetic_and_are_counted() -> None:
    weights = torch.arange(1.0, 121.0).reshape(2, 3, 4, 5)
    x = torch.arange(1.0, 61.0).reshape(3, 4, 5)
    keep4, keep3 = weights > 60, x > 30
    with lra_parity.their_masks([keep4, keep3, keep3]) as left:
        dropped4 = torch.nn.functional.dropout(weights, 0.1, training=True)
        dropped3 = torch.nn.functional.dropout(x, 0.1, training=True)
        assert torch.nn.functional.dropout(x, 0.1, training=False) is x
        assert torch.nn.functional.dropout(x, 0.0, training=True) is x
    assert len(left) == 1
    assert torch.equal(dropped4, weights * (keep4.float() / 0.9))
    assert torch.equal(dropped3, torch.where(keep3, x / 0.9, torch.zeros_like(x)))
    with (
        pytest.raises(ValueError, match=r"Their mask \(3, 4, 5\) for \(4, 5\)"),
        lra_parity.their_masks([keep3]),
    ):
        torch.nn.functional.dropout(x[0], 0.1, training=True)


def test_the_smoke_step_is_their_smoke_model() -> None:
    model = lra_parity.step_config("train_smoke").model
    smoke = lra_reference.SMOKE
    assert (model.channels_in, model.heads, model.channels_head) == (
        smoke["emb_dim"],
        smoke["num_heads"],
        smoke["qkv_dim"] // smoke["num_heads"],
    )
    wide = lra_parity.step_config("train_wide").model
    model = exp000().step.model
    assert (wide.max_seq_len, wide.num_layers) == (8, 1)
    assert (wide.channels_in, wide.heads, wide.channels_head, wide.channels_hidden) == (
        model.channels_in,
        model.heads,
        model.channels_head,
        model.channels_hidden,
    )


def _save(path: Path, record: dict[str, np.ndarray]) -> None:
    lra_reference.save_arrays(path, record)


def test_the_generator_proof_compares_files_and_draw_counts(tmp_path: Path) -> None:
    flags = lra_parity.SIZES["small"]
    draws = lra_parity.CountedDraws(generator.seeded(lra_reference.GENERATOR_SEED))
    splits = generator.generate(
        draws,
        num_train=flags["num_train_samples"],
        num_valid=flags["num_valid_samples"],
        num_test=flags["num_test_samples"],
        max_depth=flags["max_depth"],
        max_args=flags["max_args"],
        min_length=flags["min_length"],
        max_length=flags["max_length"],
    )
    theirs = tmp_path / "generated_small"
    theirs.mkdir()
    for split, rows in splits.items():
        generator.write_tsv(theirs / f"basic_{split}.tsv", rows)
    sites = {f"data/listops.py:{i}": n for i, n in enumerate(draws.counts.values())}
    (theirs / "sites.json").write_text(json.dumps({"sites": sites}))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    assert lra_parity.prove_generator(tmp_path, "small", scratch) == []
    with (theirs / "basic_val.tsv").open("a") as f:
        f.write("x")
    sites["data/listops.py:0"] += 1
    (theirs / "sites.json").write_text(json.dumps({"sites": sites}))
    problems = lra_parity.prove_generator(tmp_path, "small", scratch)
    assert problems[0] == "small val: files differ"
    assert problems[1].startswith("small draws: theirs ")


TOKENS: Final = ["[MAX", "2", "3", "X"]
"""Ids 1-4 of the hand-written data."""

TRAIN_ROWS: Final = [
    ("[MAX 2 3 ]", "3", [1, 2, 3, 4]),
    ("( [MAX 3 2 ] )", "3", [1, 3, 2, 4]),
    ("[MAX 2 ]", "2", [1, 2, 4]),
    ("[MAX 3 3 3 ]", "3", [1, 3, 3, 3, 4]),
    ("[MAX 2 2 ]", "2", [1, 2, 2, 4]),
]
"""Source, target, and the ids their pipeline gives (``]`` as ``X``, no parentheses)."""


def _pipeline_record(tmp_path: Path) -> dict[str, np.ndarray]:
    """Their pipeline's record of the hand-written data, ids stated by hand."""
    data = tmp_path / "generated_small"
    data.mkdir()
    for split, rows in (
        ("train", TRAIN_ROWS),
        ("val", TRAIN_ROWS[:2]),
        ("test", TRAIN_ROWS[2:3]),
    ):
        lines = ["Source\tTarget", *(f"{s}\t{t}" for s, t, _ in rows)]
        (data / f"basic_{split}.tsv").write_text("\n".join(lines) + "\n")
    max_length, batch_size = lra_reference.PIPELINES["small"]

    def ids(rows: list[tuple[str, str, list[int]]]) -> np.ndarray:
        out = np.zeros((len(rows), max_length), dtype=np.uint8)
        for row, (_, _, row_ids) in enumerate(rows):
            out[row, : len(row_ids)] = row_ids
        return out

    # Five rows in batches of four, two passes.
    train = TRAIN_ROWS + TRAIN_ROWS
    assert batch_size == 4
    return {
        "tokens": np.array(TOKENS),
        "vocab_size": np.array(len(TOKENS) + 2),
        "train_inputs": ids(train),
        "train_targets": np.array([int(t) for _, t, _ in train], dtype=np.int32),
        "train_sizes": np.array([4, 1, 4, 1]),
        "val_inputs": ids(TRAIN_ROWS[:2]),
        "val_targets": np.array([3, 3], dtype=np.int32),
        "val_sizes": np.array([2]),
        "test_inputs": ids(TRAIN_ROWS[2:3]),
        "test_targets": np.array([2], dtype=np.int32),
        "test_sizes": np.array([1]),
    }


def test_the_data_proof_matches_hand_stated_ids(tmp_path: Path) -> None:
    record = _pipeline_record(tmp_path)
    _save(tmp_path / "pipeline_small.npz", record)
    assert lra_parity.prove_data(tmp_path, "small") == []
    record["test_inputs"][0, 1] = 3
    record["vocab_size"] = np.array(7)
    _save(tmp_path / "pipeline_small.npz", record)
    problems = lra_parity.prove_data(tmp_path, "small")
    assert problems[0] == "vocab_size: theirs 7"
    assert problems[1].startswith("small test inputs: DIFFERS in 1 of 9")


def test_the_full_data_proof_checks_the_frozen_vocabulary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _pipeline_record(tmp_path)
    (tmp_path / "generated_small").rename(tmp_path / "generated_full")
    monkeypatch.setitem(
        lra_reference.PIPELINES,
        "full",
        lra_reference.PIPELINES["small"],
    )
    _save(tmp_path / "pipeline_full.npz", record)
    assert lra_parity.prove_data(tmp_path, "full") == [
        f"vocab: theirs {TOKENS} ours {list(VOCAB)}",
    ]


def test_the_schedule_comparison_reports_their_float32_rounding(tmp_path: Path) -> None:
    """Their rates at updates 0-3, from their jitted float32 schedule: ours, in
    plain Python float rounded once, lands off at updates 1-3.
    """
    bits = np.array([0x0, 0x35D43785, 0x36543785, 0x369F29A4], dtype=np.uint32)
    np.save(tmp_path / "schedule.npy", bits.view(np.float32))
    (found,) = lra_parity.prove_schedule(tmp_path)
    assert found.startswith("rate: DIFFERS in 3 of 4, first at flat 1")
    rate = RsqrtWarmup(RsqrtWarmup.Config())
    ours = [rate.learning_rate(0.05, step=s) for s in range(4)]
    np.save(tmp_path / "schedule.npy", np.array(ours, dtype=np.float32))
    assert lra_parity.prove_schedule(tmp_path) == []


def _metric_record() -> dict[str, np.ndarray]:
    """Two batches of fixed logits with sums from :func:`metrics`."""
    record: dict[str, np.ndarray] = {}
    sums: list[Metrics] = []
    for index, labels in enumerate(([0, 3, 9], [2, 2])):
        logits = torch.arange(len(labels) * 10, dtype=torch.float32).reshape(-1, 10)
        logits = (logits * 7 % 10).contiguous()
        label = torch.tensor(labels)
        record[f"logits{index}"] = logits.numpy()
        record[f"targets{index}"] = label.to(torch.int32).numpy()
        found = metrics(logits, label)
        sums.append(found)
        for key in ("loss", "accuracy", "denominator"):
            record[f"metrics{index}/{key}"] = found[key][None].numpy()
    for key, value in summarize(sums).items():
        record[f"summary/{key}"] = np.array(value, dtype=np.float32)
    return record


def test_the_metric_proof_splits_exact_counts_from_measured_loss(
    tmp_path: Path,
) -> None:
    record = _metric_record()
    _save(tmp_path / "metric_small.npz", record)
    assert lra_parity.prove_metric(tmp_path, "small") == ([], [])
    record["metrics1/accuracy"] += 1
    record["metrics0/loss"] = np.nextafter(record["metrics0/loss"], np.float32(99))
    record["summary/perplexity"] = record["summary/perplexity"] * 2
    _save(tmp_path / "metric_small.npz", record)
    exact, measured = lra_parity.prove_metric(tmp_path, "small")
    assert [line.split(":")[0] for line in exact] == [
        "batch 1 accuracy",
        "summary loss",
        "summary accuracy",
    ]
    assert [line.split(":")[0] for line in measured] == [
        "batch 0 loss",
        "summary perplexity",
    ]


def _media(config: ListOpsTrainStep.Config, offset: int) -> dict[str, Tensor]:
    """Return ids ``[B, T]`` with every id but 0, padded from different places."""
    model = config.model
    batch, length = lra_reference.SMOKE["batch_size"], model.max_seq_len
    ids = torch.arange(batch * length).reshape(batch, length) * 5 + offset
    ids = ids % (model.vocab_size - 1) + 1
    keep = torch.arange(length) < torch.tensor([[length], [5], [3]])
    return {
        "media": torch.where(keep, ids, 0),
        "label": (torch.arange(batch) * 3 + offset) % 10,
    }


def _axis(value: Tensor) -> np.ndarray:
    """Their record of a pmapped value: one leading device axis, copied from the live tensor."""
    return value.detach().clone()[None].numpy()


def _theirs(value: Tensor, kernel: bool) -> np.ndarray:
    """Our parameter (or moment) in their layout, with the device axis."""
    return _axis(value.T if kernel else value)


# Theirs records parameters, moments, metrics and batches with a device axis, and
# the masks of one train-mode call without one; so does this.
def _model_record(stage: str) -> dict[str, np.ndarray]:
    """Their ``train`` stage's record, written from the port with masks it drew itself."""
    config = lra_parity.step_config(stage)
    mapping = lra_parity.name_map(config.model.num_layers)
    torch.manual_seed(0)
    step = config.copy_tree().make()
    model = step.model
    params = dict(model.named_parameters())
    record = {
        f"init/params/{theirs}": _theirs(params[ours], kernel)
        for ours, (theirs, kernel) in mapping.items()
    }
    batch = _media(config, 0)
    masks: list[Tensor] = []

    def drawing(
        x: Tensor,
        p: float = 0.5,
        training: bool = True,
        inplace: bool = False,
    ) -> Tensor:
        del inplace
        if training and p:
            masks.append(torch.rand(x.shape) >= p)
        return x

    with torch.no_grad(), mock.patch.object(torch.nn.functional, "dropout", drawing):
        model.train()
        model(batch["media"])
    for index, mask in enumerate(masks):
        record[f"mask{index}"] = mask.numpy()
    with torch.no_grad():
        model.eval()
        record["forward/eval"] = _axis(cast(Tensor, model(batch["media"])))
        model.train()
        with lra_parity.their_masks(masks):
            record["forward/train"] = _axis(cast(Tensor, model(batch["media"])))
    optimizer = step.optimizer
    assert isinstance(optimizer, torch.optim.AdamW)
    for index in range(STEPS):
        batch = _media(config, index)
        prefix = f"update{index}/"
        record[f"{prefix}batch/inputs"] = _axis(batch["media"].to(torch.int32))
        record[f"{prefix}batch/targets"] = _axis(batch["label"].to(torch.int32))
        with lra_parity.their_masks(masks):
            result = step.train_step(**batch)
        group = optimizer.param_groups[0]
        rate = torch.tensor(cast(float, group["lr"]), dtype=torch.float32)
        record[f"{prefix}metrics/learning_rate"] = _axis(rate)
        record[f"{prefix}step"] = _axis(
            torch.tensor(step.global_step, dtype=torch.int32),
        )
        summed = cast(Mapping[str, Tensor], result.get("metrics"))
        for key in ("loss", "accuracy", "denominator"):
            record[f"{prefix}metrics/{key}"] = _axis(summed[key])
        for ours, (theirs, kernel) in mapping.items():
            parameter = params[ours]
            record[f"{prefix}params/params/{theirs}"] = _theirs(parameter, kernel)
            state = cast(dict[str, Tensor], optimizer.state[parameter])
            for their_moment, our_moment in (
                ("grad_ema", "exp_avg"),
                ("grad_sq_ema", "exp_avg_sq"),
            ):
                record[f"{prefix}moments/params/{theirs}/{their_moment}"] = _theirs(
                    state[our_moment],
                    kernel,
                )
    batch = _media(config, 7)
    record["eval0/batch/inputs"] = _axis(batch["media"].to(torch.int32))
    record["eval0/batch/targets"] = _axis(batch["label"].to(torch.int32))
    _, summed = step.eval_metrics(**batch)
    for key in ("loss", "accuracy", "denominator"):
        record[f"eval0/metrics/{key}"] = _axis(summed[key])
    return record


@pytest.fixture
def one_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay one update, not five."""
    monkeypatch.setattr(lra_reference, "STEPS", STEPS)


def _proofs(
    tmp_path: Path,
    stage: str,
    record: dict[str, np.ndarray],
) -> lra_parity.ModelProofs:
    _save(tmp_path / f"{stage}.npz", record)
    return lra_parity.ModelProofs(tmp_path, stage)


@pytest.mark.usefixtures("one_step")
def test_a_record_of_the_port_proves_identical(tmp_path: Path) -> None:
    proofs = _proofs(tmp_path, "train_smoke", _model_record("train_smoke"))
    exact, measured, table = proofs.run()
    assert (exact, measured) == ([], [])
    assert len(table) == STEPS
    assert table[0].startswith("  update 0: summed loss theirs ")
    assert table[0].endswith(
        "(0 ULP); 0 of 100 tensors differ, max 0 ULP, max relative 0",
    )


@pytest.mark.usefixtures("one_step")
def test_each_tampered_model_record_is_reported_where_it_lands(tmp_path: Path) -> None:
    record = _model_record("train_smoke")
    record["update0/params/params/logits/bias"] = (
        record["update0/params/params/logits/bias"] + 0.5
    )
    record["update0/step"] = record["update0/step"] + 1
    record["eval0/metrics/accuracy"] = record["eval0/metrics/accuracy"] + 1
    record["forward/eval"] = record["forward/eval"] + 1
    count = sum(1 for k in record if k.startswith("mask"))
    record[f"mask{count}"] = record["mask0"]
    exact, measured, table = _proofs(tmp_path, "train_smoke", record).run()
    assert [e.split(":")[0] for e in exact] == ["forward", "update 0", "update 0 step"]
    labels = [m.split(":")[0] for m in measured]
    assert labels[0] == "forward eval logits"
    assert "update0/proj_out.bias[param]" in labels
    assert labels[-1] == "eval0 accuracy"
    assert "max relative" in table[0]


def test_proofs_run_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []

    def generator_proof(out: Path, name: str, scratch: Path) -> list[str]:
        assert (out, scratch) == (tmp_path, tmp_path / "scratch")
        calls.append(f"g{name}")
        return []

    def data_proof(out: Path, name: str) -> list[str]:
        assert out == tmp_path
        calls.append(f"d{name}")
        return []

    def metric_proof(out: Path, name: str) -> tuple[list[str], list[str]]:
        assert out == tmp_path
        calls.append(f"m{name}")
        return [], []

    def schedule_proof(out: Path) -> list[str]:
        assert out == tmp_path
        calls.append("s")
        return []

    class _Proofs:
        def __init__(self, out: Path, stage: str) -> None:
            assert out == tmp_path
            self.stage = stage

        def run(self) -> tuple[list[str], list[str], list[str]]:
            exact = ["e"] if self.stage == "train_wide" else []
            return exact, [], [f"table {self.stage}"]

    monkeypatch.setattr(lra_parity, "prove_generator", generator_proof)
    monkeypatch.setattr(lra_parity, "prove_data", data_proof)
    monkeypatch.setattr(lra_parity, "prove_metric", metric_proof)
    monkeypatch.setattr(lra_parity, "prove_schedule", schedule_proof)
    monkeypatch.setattr(lra_parity, "ModelProofs", _Proofs)
    flags = cast(lra_parity.Flags, type("F", (), {"out": tmp_path})())
    results = list(lra_parity._proofs(flags, tmp_path / "scratch"))
    assert calls == ["gsmall", "dsmall", "msmall", "gfull", "dfull", "mfull", "s"]
    assert [title for title, _, _ in results][-3:] == [
        "SCHEDULE",
        "MODEL train_smoke",
        "MODEL train_wide",
    ]
    assert results[-1][1] == ["e"]
    assert results[-2][1] == []
    assert "table train_wide" in capsys.readouterr().out


def _fake_proofs(failing: bool) -> Iterator[tuple[str, list[str], list[str]]]:
    yield "A", [], ["a measured"]
    yield "B", ["b exact"] if failing else [], []


@pytest.mark.parametrize("reuse", [True, False])
def test_main_runs_the_stages_then_reports_each_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reuse: bool,
) -> None:
    stages: list[str] = []
    root = tmp_path / "clone"

    def clone_upstream(clone: Path, *, url: str, commit: str) -> Path:
        assert clone == Path("/opt/scratch/caches/reference/long-range-arena")
        assert (url, commit) == (lra_parity.UPSTREAM_URL, lra_parity.UPSTREAM_COMMIT)
        return root

    def run_reference(python: Path, clone: Path, out: Path, stage: str) -> None:
        assert (python.name, clone, out) == ("python", root, tmp_path)
        stages.append(stage)

    def proofs(
        flags: lra_parity.Flags,
        scratch: Path,
    ) -> Iterator[tuple[str, list[str], list[str]]]:
        assert (flags.out, flags.reuse) == (tmp_path, reuse)
        assert scratch.is_dir()
        return _fake_proofs(reuse)

    monkeypatch.setattr(lra_parity, "clone_upstream", clone_upstream)
    monkeypatch.setattr(lra_parity, "run_reference", run_reference)
    monkeypatch.setattr(lra_parity, "_proofs", proofs)
    argv = ["lra_parity", "--out", str(tmp_path), *(["--reuse"] if reuse else [])]
    monkeypatch.setattr(sys, "argv", argv)
    assert lra_parity.main() == (1 if reuse else 0)
    assert stages == ([] if reuse else list(lra_reference.STAGES))
    out = capsys.readouterr().out.splitlines()
    commit = lra_parity.UPSTREAM_COMMIT
    assert out[0] == f"reference {root} @ {commit}; saved {tmp_path}"
    assert out[1:4] == [
        "[A] BIT-IDENTICAL",
        "[A] MEASURED, NOT BIT-IDENTICAL: 1 tensor(s)",
        "    a measured",
    ]
    assert out[4:] == (
        ["[B] 1 DIFFERENCE(S)", "    b exact"] if reuse else ["[B] BIT-IDENTICAL"]
    )


def test_a_stage_runs_under_their_interpreter_on_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def run(argv: list[str], *, env: dict[str, str], cwd: Path, check: bool) -> None:
        seen.update(argv=argv, env=env, cwd=cwd, check=check)

    monkeypatch.setattr(subprocess, "run", run)
    out = tmp_path / "out"
    lra_parity.run_reference(Path("/py"), tmp_path, out, "schedule")
    assert out.is_dir()
    assert seen["argv"] == [
        "/py",
        lra_reference.__file__,
        str(tmp_path),
        str(out),
        "schedule",
    ]
    env = cast(dict[str, str], seen["env"])
    assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"]) == (str(tmp_path), "")
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert (seen["cwd"], seen["check"]) == (tmp_path, True)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
