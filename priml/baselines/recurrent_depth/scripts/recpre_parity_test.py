"""Unit tests of the parity HARNESS, not of parity.

The proofs themselves run against the real recurrent-pretraining clone at the
pinned commit (``recpre_parity.py``; measurements under
``/opt/scratch/artifacts/priml_baselines/recurrent_depth/reference``), which CI
does not have. Here our own tiny model, loader, and loop play the reference,
saved under its parameter names, so these tests show only that each proof
compares what it says (an identical record passes; a changed draw, rate,
group, weight, or batch is reported) and that ``main`` runs the eight proofs.
They prove nothing about agreement with their code.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import argparse
import itertools
import subprocess
import sys

from torch import Tensor

import pytest
import torch

from priml.baselines.recurrent_depth.data import (
    Batch,
    BatchStream,
    Huginn,
    RowStream,
    shard_files,
)
from priml.baselines.recurrent_depth.experiments import RecurrentDepthLoop, exp000
from priml.baselines.recurrent_depth.experiments_test import tiny_loop
from priml.baselines.recurrent_depth.model_test import VOCAB, tiny_model
from priml.baselines.recurrent_depth.scripts import recpre_parity, recpre_reference
from priml.baselines.recurrent_depth.scripts.recpre_reference import DrawLog
from priml.baselines.recurrent_depth.train_step import (
    RecurrentDepthTrainStep,
    Trapezoid,
)
from priml.baselines.recurrent_depth.train_step_test import tiny_batch, tiny_step
from priml.optimizers.composite import CompositeOptimizer


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.recurrent_depth.model import RecurrentGpt


STEPS: Final = 1
"""Steps the fake reference records, then validates; ``_compare_step`` has its own test."""


class _Saved(dict[str, object]):
    """Measurements held in memory, as ``Reference`` reads them from files."""

    def load(self, name: str) -> object:
        return self[name]


def _model() -> RecurrentGpt.Config:
    return tiny_model().copy_tree().finalize()


def _theirs(model: RecurrentGpt.Config) -> _Saved:
    """Our tiny model's init, forward, and sampler, saved under their names."""
    mapping = recpre_parity.name_map(model)
    log = DrawLog()
    with log:
        torch.manual_seed(233)
        built = model.make()
    rng = torch.get_rng_state()
    groups = [
        [mapping[n] for n, _ in built.named_parameters() if "norm" in n],
        [mapping[n] for n, _ in built.named_parameters() if "norm" not in n],
    ]
    media = (torch.arange(3 * 4) % VOCAB).reshape(3, 4)
    built.train()
    torch.manual_seed(1)
    built.step = 1
    logits = built(media)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, VOCAB), media.view(-1))
    built.eval()
    torch.manual_seed(2)
    with torch.no_grad():
        evaluated = built(media, torch.as_tensor([built.mean_recurrence, 0]))
    sampler = model.sampler.make()
    pairs = [sampler(step, training=True) for step in range(1, 4)]
    n, k = sampler(0, training=False)
    return _Saved(
        init={
            "state": {mapping[n]: p.detach() for n, p in built.named_parameters()},
            "draws": list(log.draws),
            "sites": dict(log.sites),
            "rng": rng,
            "groups": groups,
        },
        forward={
            "input_ids": media,
            "labels": media,
            "loss": loss.detach(),
            "logits": evaluated,
        },
        sampler={
            "n": torch.stack([n.reshape(()) for n, _ in pairs]),
            "k": torch.stack([k.reshape(()) for _, k in pairs]),
            "eval": torch.stack([n.reshape(()), k.reshape(())]),
        },
    )


def test_compare_reports_shape_dtype_bits_and_ulps() -> None:
    a = torch.tensor([1.0, -1.0, 0.0])
    assert recpre_parity.compare("x", a, a.clone()) is None
    assert recpre_parity.compare("x", a, a[:2]) == "x: SHAPE (3,) vs (2,)"
    assert recpre_parity.compare("x", a, a.double()) == (
        "x: DTYPE torch.float32 vs torch.float64"
    )
    b = torch.tensor([1.0, -1.0, -0.0])
    assert recpre_parity.compare("x", a, b) == (
        "x: DIFFERS in 1 of 3, first at flat 2: theirs 0.0 ours -0.0, max_ulp=0"
    )
    c = torch.nextafter(a, torch.tensor(-2.0))
    assert recpre_parity.compare("x", a, c) == (
        "x: DIFFERS in 3 of 3, first at flat 0: theirs 1.0 ours 0.9999999403953552, "
        "max_ulp=1"
    )
    wide = torch.tensor([2.0], dtype=torch.float64)
    assert recpre_parity.ulps(wide, torch.nextafter(wide, wide + 1)) == 1
    ids = torch.tensor([3, 4])
    assert recpre_parity.compare("x", ids, torch.tensor([3, 5])) == (
        "x: DIFFERS in 1 of 2, first at flat 1: theirs 4 ours 5, max_ulp=n/a"
    )
    nan = torch.tensor([float("nan")])
    assert recpre_parity.compare("x", nan, nan.clone()) is None


def test_the_name_map_covers_every_parameter_in_their_order() -> None:
    model = _model()
    ours = model.make()
    mapping = recpre_parity.name_map(model)
    assert set(mapping) == {n for n, _ in ours.named_parameters()}
    assert list(mapping.values())[:2] == [
        "transformer.wte.weight",
        "transformer.prelude.0.norm_1.weight",
    ]
    theirs = {mapping[n]: p.detach().clone() for n, p in ours.named_parameters()}
    assert recpre_parity.compare_parameters("t", theirs, ours, mapping) == []
    theirs["transformer.ln_f.weight"] += 1
    reordered = dict(reversed(theirs.items()))
    problems = recpre_parity.compare_parameters("t", reordered, ours, mapping)
    assert problems[0].startswith("t: parameter order or names differ")
    assert problems[1].startswith("t norm_out.weight: DIFFERS in")
    assert len(problems) == 2


def test_init_forward_and_sampler_compared_with_themselves_are_identical() -> None:
    model = _model()
    theirs = _theirs(model)
    assert recpre_parity.prove_init(theirs, model) == []
    assert recpre_parity.prove_forward(theirs, model) == []
    assert recpre_parity.prove_sampler(theirs, model) == []


def test_another_draw_generator_or_depth_is_reported() -> None:
    model = _model()
    theirs = _theirs(model)
    init = cast(dict[str, object], theirs["init"])
    draws = cast(list[tuple[str, tuple[int, ...]]], init["draws"])
    init["draws"] = draws[1:]
    init["rng"] = torch.zeros_like(cast(Tensor, init["rng"]))
    problems = recpre_parity.prove_init(theirs, model)
    assert [p.split(":")[0] for p in problems] == ["init draws", "init rng after"]
    sampler = cast(dict[str, Tensor], theirs["sampler"])
    sampler["eval"] = sampler["eval"] + 1
    assert [p.split(":")[0] for p in recpre_parity.prove_sampler(theirs, model)] == [
        "sampler eval",
    ]
    forward = cast(dict[str, Tensor], theirs["forward"])
    forward["loss"] = forward["loss"] + 1
    problems = recpre_parity.prove_forward(theirs, model)
    assert [p.split(":")[0] for p in problems] == ["train loss"]


def test_the_schedule_is_compared_at_their_horizon() -> None:
    schedule = exp000().step.lr_schedule
    assert isinstance(schedule, Trapezoid.Config)
    rate = schedule.make()
    lr = torch.tensor(
        [rate.learning_rate(4e-5, step=s) for s in range(3)],
        dtype=torch.float64,
    )
    theirs = _Saved(schedule={"max_steps": torch.tensor(schedule.max_steps), "lr": lr})
    assert recpre_parity.prove_schedule(theirs) == []
    theirs["schedule"] = {"max_steps": torch.tensor(5), "lr": lr * 2}
    problems = recpre_parity.prove_schedule(theirs)
    assert problems[0] == f"max_steps: theirs 5 ours {schedule.max_steps}"
    assert problems[1].startswith("lr: DIFFERS in 2 of 3")


def _built(cfg: RecurrentDepthLoop.Config) -> RecurrentDepthLoop:
    loop = cfg.make()
    assert isinstance(loop, RecurrentDepthLoop)
    return loop


def _step(loop: RecurrentDepthLoop) -> RecurrentDepthTrainStep:
    step = loop.step
    assert isinstance(step, RecurrentDepthTrainStep)
    return step


def _names(step: RecurrentDepthTrainStep, mapping: dict[str, str]) -> list[list[str]]:
    """Our three optimizer members' parameters, under their names."""
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    names = {id(p): mapping[n] for n, p in step.model.named_parameters()}
    return [
        [
            names[id(p)]
            for g in member.param_groups
            for p in cast(list[Tensor], g["params"])
        ]
        for member in optimizer.optimizers
    ]


def test_the_groups_are_compared_member_by_member() -> None:
    step = tiny_step().make()
    mapping = recpre_parity.name_map(_model())
    groups = _names(step, mapping)
    theirs = _Saved(init={"groups": groups})
    assert recpre_parity.prove_groups(theirs, step, mapping) == []
    theirs["init"] = {"groups": groups[::-1]}
    (problem,) = recpre_parity.prove_groups(theirs, step, mapping)
    assert problem.startswith("groups: theirs [")


def _moments(
    step: RecurrentDepthTrainStep,
    mapping: dict[str, str],
) -> dict[str, Tensor]:
    """Every optimizer moment and count, under their parameter names."""
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    state = cast(dict[Tensor, dict[str, Tensor]], optimizer.state)
    return {
        f"{mapping[n]}[{key}]": value.clone()
        for n, p in step.model.named_parameters()
        for key, value in state.get(p, {}).items()
    }


def test_a_step_compares_each_moment_after_an_update() -> None:
    step = tiny_step().make()
    mapping = recpre_parity.name_map(_model())
    batch = tiny_batch()
    step.train_step(**batch)
    result = step.train_step(**batch)
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    depth = (torch.tensor([3]), torch.tensor([2]))
    moments = _moments(step, mapping)
    theirs: dict[str, object] = {
        "loss": result["loss"].detach().reshape(()),
        "n": depth[0],
        "k": depth[1],
        "grad_norm": cast(Tensor, step.last_grad_norm),
        "group_lr": torch.stack(
            [cast(Tensor, g["lr"]) for g in optimizer.param_groups],
        ),
        "state": {mapping[n]: p.detach() for n, p in step.model.named_parameters()},
        "moments": moments,
    }
    found = recpre_parity._compare_step(
        1,
        theirs,
        step,
        loss=result["loss"],
        depth=depth,
        mapping=mapping,
    )
    assert found == []
    key = "transformer.wte.weight[exp_avg_sq]"
    moments[key] = moments[key] * 2
    found = recpre_parity._compare_step(
        1,
        theirs,
        step,
        loss=result["loss"],
        depth=depth,
        mapping=mapping,
    )
    assert [p.split(":")[0] for p in found] == [f"step 2 {key}"]


def _updates(cfg: RecurrentDepthLoop.Config, mapping: dict[str, str]) -> _Saved:
    """Our loop's steps and validation, recorded as their runner records theirs."""
    loop = _built(cfg)
    try:
        step = _step(loop)
        rng = torch.get_rng_state()
        with torch.random.fork_rng(devices=[]):
            depths = [step.model.sampler(i + 1, training=True) for i in range(STEPS)]
        steps: list[dict[str, object]] = []
        evaluation: dict[str, object] = {}
        log = DrawLog()
        with log:
            batches = iter(loop.dataset.train_dataloader())
            for index in range(STEPS):
                result = step.train_step(**cast(Batch, next(batches)))
                steps.append(
                    {
                        "loss": result["loss"].detach().reshape(()),
                        "n": depths[index][0],
                        "k": depths[index][1],
                        "grad_norm": cast(Tensor, step.last_grad_norm).clone(),
                        "group_lr": torch.stack(
                            [
                                cast(Tensor, g["lr"])
                                for g in step.optimizer.param_groups
                            ],
                        ),
                        "state": {
                            mapping[n]: p.detach().clone()
                            for n, p in step.model.named_parameters()
                        },
                        "moments": _moments(step, mapping),
                    },
                )
                if index == 0:
                    metrics = loop.eval()
                    evaluation["metrics"] = {
                        key: torch.tensor(cast(float, value))
                        for key, value in metrics.items()
                        if key != "total_loss"
                    }
                    evaluation["rng"] = torch.get_rng_state()
    finally:
        loop.close()
    return _Saved(
        init={"rng": rng},
        updates={"steps": steps, "draws": list(log.draws), "sites": dict(log.sites)},
        eval=evaluation,
    )


def test_steps_and_validation_report_exactly_the_changed_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every unchanged field of our own record compares equal; each changed one is named."""
    monkeypatch.setattr(recpre_reference, "UPDATES", 1)
    cfg = tiny_loop(tmp_path)
    # Harness only: no recomputation, and validation at the mean depth alone.
    cfg.step.model.checkpoint = None
    cfg.partial_depth_eval = []
    mapping = recpre_parity.name_map(_model())
    theirs = _updates(cfg, mapping)
    updates = cast(dict[str, object], theirs["updates"])
    draws = cast(list[object], updates["draws"])
    updates["draws"] = draws[:-1]
    (first,) = cast(list[dict[str, object]], updates["steps"])
    first["grad_norm"] = cast(Tensor, first["grad_norm"]) + 1
    # Their first step skips its update, so a moment there is one too many.
    first["moments"] = {"transformer.wte.weight[step]": torch.tensor(1.0)}
    evaluation = cast(dict[str, object], theirs["eval"])
    metrics = cast(dict[str, Tensor], evaluation["metrics"])
    metrics["val_loss"] = metrics["val_loss"] + 1
    evaluation["rng"] = torch.zeros_like(cast(Tensor, evaluation["rng"]))
    loop = _built(cfg)
    try:
        problems, evaluated = recpre_parity.prove_updates_and_eval(
            theirs,
            loop,
            mapping,
        )
    finally:
        loop.close()
    assert [p.split(":")[0] for p in problems] == [
        "step 1 grad_norm",
        "step 1 moments",
        "draws",
    ]
    shorter = len(draws) - 1
    assert problems[2].startswith(
        f"draws: {shorter} theirs, {len(draws)} ours, first difference at {shorter}:",
    )
    assert [p.split(":")[0] for p in evaluated] == ["val_loss", "rng after eval"]


def _loader(data: Path, *, served: int) -> _Saved:
    """Our loader's batches at exp000's parity batch, saved as their runner saves theirs."""
    config = recpre_parity.experiment(data).dataset.copy_tree().finalize()
    dataset = Huginn(config)

    def batches(loader: object, limit: int | None) -> dict[str, Tensor]:
        chosen = list(itertools.islice(cast(list[dict[str, Tensor]], loader), limit))
        return {
            "input_ids": torch.cat([b["media"] for b in chosen]),
            "labels": torch.cat([b["label"] for b in chosen]),
            "sizes": torch.tensor([len(b["media"]) for b in chosen]),
        }

    torch.manual_seed(0)
    record: dict[str, object] = {
        "tokens": torch.tensor([65_504, config.eos_id, config.pad_id]),
        "train/1/0": batches(dataset.train_dataloader(), 2),
        "val/1/0": batches(dataset.eval_dataloader(), served),
        "val/1/0/again": batches(dataset.eval_dataloader(), 1),
    }
    record["rng_iter"] = torch.get_rng_state()
    for world in (2, 9):
        for rank in (0, 1):
            for split in ("train", "val"):
                # Each rank of these worlds reads the same one file's stream.
                record[f"{split}/{world}/{rank}"] = _shard(data, split, rank, world)
    return _Saved(loader=record)


def _shard(data: Path, split: str, rank: int, world: int) -> dict[str, Tensor]:
    """Rank ``rank`` of ``world``'s first batch of ``split``."""
    config = recpre_parity.experiment(data).dataset
    config.seed += rank
    stream = RowStream(
        shard_files(
            data / ("train" if split == "train" else "validation"),
            prefix="",
            seed=config.seed,
            rank=rank,
            world=world,
            stride_floor=config.stride_floor,
        ),
        seed=config.seed,
        shuffle=True,
        stateful=split == "train",
    )
    (batch,) = itertools.islice(
        BatchStream(
            stream,
            batch_size=config.batch_size,
            pad_id=config.pad_id,
            eos_id=config.eos_id,
        ),
        1,
    )
    return {
        "input_ids": batch["media"],
        "labels": batch["label"],
        "sizes": torch.tensor([len(batch["media"])]),
    }


def test_the_loader_is_compared_batch_by_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(recpre_reference, "TRAIN_BATCHES", 2)
    monkeypatch.setattr(recpre_reference, "SHARD_BATCHES", 1)
    tiny_loop(tmp_path)
    data = tmp_path / "data"
    # Rank 0 of one reads one 13-row file: six pairs, then their IndexError.
    theirs = _loader(data, served=6)
    assert recpre_parity.prove_loader(theirs, data) == []
    assert "theirs 6 batches then IndexError; ours 6 + 1" in capsys.readouterr().out
    record = cast(dict[str, object], theirs["loader"])
    record["rng_iter"] = torch.zeros_like(cast(Tensor, record["rng_iter"]))
    record["tokens"] = torch.tensor([65_504, 0, 0])
    train = cast(dict[str, Tensor], record["train/9/1"])
    train["labels"] = train["labels"] + 1
    problems = recpre_parity.prove_loader(theirs, data)
    assert [p.split(":")[0] for p in problems] == [
        "rng after three loader iters",
        "eos and pad ids",
        "train/9/1 labels",
    ]


def test_run_reference_runs_their_interpreter_on_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, str], Path]] = []

    def run(argv: list[str], *, env: dict[str, str], cwd: Path, check: bool) -> None:
        assert check
        calls.append((argv, env, cwd))

    monkeypatch.setattr(subprocess, "run", run)
    flags = _flags(["--data", str(tmp_path / "d"), "--tokenizer", "tok"])
    out = tmp_path / "out" / "nested"
    recpre_parity.run_reference(Path("py"), tmp_path, flags, out)
    assert out.is_dir()
    ((argv, env, cwd),) = calls
    assert argv == [
        "py",
        "-P",
        recpre_reference.__file__,
        str(tmp_path),
        str(tmp_path / "d"),
        "tok",
        str(out),
    ]
    assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"], cwd) == (
        str(tmp_path),
        "",
        tmp_path,
    )
    assert (env["OMP_NUM_THREADS"], env["MKL_NUM_THREADS"]) == ("1", "1")


def _flags(argv: list[str]) -> recpre_parity.Flags:
    parser = argparse.ArgumentParser()
    recpre_parity._add_arguments(parser)
    return cast(recpre_parity.Flags, parser.parse_args(argv))


def test_the_flags_default_to_the_provisioned_paths() -> None:
    flags = _flags([])
    assert flags.out == Path(
        "/opt/scratch/artifacts/priml_baselines/recurrent_depth/reference",
    )
    assert flags.tokenizer == Path("/opt/scratch/datasets/recurrent_depth/tokenizer")
    assert not flags.reuse


def test_the_saved_reference_reads_each_measurement(tmp_path: Path) -> None:
    torch.save({"x": torch.ones(2)}, tmp_path / "init.pt")
    loaded = cast(dict[str, Tensor], recpre_parity.Reference(tmp_path).load("init"))
    assert torch.equal(loaded["x"], torch.ones(2))


@pytest.mark.parametrize(("reuse", "failures"), [(True, 0), (False, 2)])
def test_main_runs_the_eight_proofs_and_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    reuse: bool,
    failures: int,
) -> None:
    seen: list[str] = []
    ran: list[Path] = []

    def proof(name: str, count: int = 1) -> Callable[..., object]:
        def run(*args: object) -> object:
            del args
            seen.append(name)
            found = [f"{name} differs"] * failures
            return (found, found) if count == 2 else found

        return run

    def clone(root: Path, *, url: str, commit: str) -> Path:
        assert (url, commit) == (
            recpre_parity.UPSTREAM_URL,
            recpre_parity.UPSTREAM_COMMIT,
        )
        return root

    def run_reference(python: Path, root: Path, flags: object, out: Path) -> None:
        del python, root, flags
        ran.append(out)

    def experiment(data: Path) -> RecurrentDepthLoop.Config:
        del data
        cfg = tiny_loop(tmp_path)
        # Main roots the loop in a scratch directory; the shards stay here.
        cfg.dataset.base_dir = tmp_path
        return cfg

    monkeypatch.setattr(recpre_parity, "clone_upstream", clone)
    monkeypatch.setattr(recpre_parity, "run_reference", run_reference)
    monkeypatch.setattr(recpre_parity, "experiment", experiment)
    for name in ("prove_loader", "prove_init", "prove_forward", "prove_groups"):
        monkeypatch.setattr(recpre_parity, name, proof(name))
    monkeypatch.setattr(
        recpre_parity,
        "prove_updates_and_eval",
        proof("prove_updates_and_eval", 2),
    )
    for name in ("prove_schedule", "prove_sampler"):
        monkeypatch.setattr(recpre_parity, name, proof(name))
    argv = ["recpre_parity", "--out", str(tmp_path / "out")]
    monkeypatch.setattr(sys, "argv", [*argv, "--reuse"] if reuse else argv)
    assert recpre_parity.main() == (1 if failures else 0)
    assert ran == ([] if reuse else [tmp_path / "out"])
    assert seen == [
        "prove_updates_and_eval",
        "prove_loader",
        "prove_init",
        "prove_forward",
        "prove_groups",
        "prove_schedule",
        "prove_sampler",
    ]
    out = capsys.readouterr().out
    for label in ("LOADER", "INIT", "UPDATES", "EVAL", "SAMPLER"):
        verdict = f"{failures} DIFFERENCE(S)" if failures else "BIT-IDENTICAL"
        assert f"[{label}] {verdict}" in out
    assert ("prove_loader differs" in out) == bool(failures)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
