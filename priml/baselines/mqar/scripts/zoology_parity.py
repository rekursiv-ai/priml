#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove ``exp000`` bit-identical to HazyResearch/zoology at the pinned commit.

Runs their code unmodified, in their own environment, through
``zoology_reference.py`` (``--python`` is that environment's interpreter,
``--clone`` the pinned checkout), which saves what it measured under
``--out``; then runs ours and compares every tensor with exact equality.
Nine proofs:

1. DATA: every training and test example and label, and every batch size,
   in order; and the ``random_non_queries`` path of the generator, which
   exp000 leaves off, at a small size.
2. INIT-PINNED: both models built with every random fill pinned to one
   formula; the draw sequences (op, shape, parameters) and the parameters
   are compared, and each side's draw sites are listed.
3. INIT-SEEDED: both built after ``torch.manual_seed(123)`` on the CPU.
4. FORWARD: the first four rows of the first training batch, logits in eval
   mode, then in train mode after one reseed.
5. UPDATES: from the same weights, five updates on the first five training
   batches, update ``i`` after ``torch.manual_seed(100 + i)``: each loss,
   every parameter, AdamW's moments and step count, and the rate; and the
   sequence of random draws during the updates.
6. EVAL: their ``test`` and our ``MqarLoop.eval`` on the whole test set after
   those updates: the loss and the accuracy.
7. METRIC: the accuracy of fixed predictions over the test set, their
   ``compute_metrics`` and pandas mean against ours.
8. SCHEDULE: their ``CosineAnnealingLR`` rate at epochs 0-64 against ours.
9. INTEGRATION: their whole ``train`` (seed, model, data, ``fit``) and our
   ``TrainLoop.train`` at a tiny size, three epochs, and again stopped early
   after one: every update's loss, every test, the final weights, and the
   random draws.

Their model hard-codes ``device='cuda'`` for its embedding tables; both sides
run on the CPU, theirs with those factories moved there (see
``zoology_reference``). Each mismatch is printed with its count, first
differing element, and largest distance in ULPs.

A saved reference is valid only on the host that measured it. Both sides run
native float32 kernels, whose reduction order depends on the CPU, so
``--reuse`` against a dump from another machine compares two hosts' rounding,
not two codes, and is no proof. After a hardware change, measure again
without ``--reuse``: a dump made on the previous CPU differed from ours here
from the first update's gradients onward, while a fresh dump matched on all
nine proofs.

Examples:
  zoology_parity.py
  zoology_parity.py --reuse

'''
# fmt: on

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import argparse
import contextlib
import os
import subprocess
import tempfile

from configgle import PartialConfig
from torch import Tensor, nn
from treekle import from_plain

import torch

from priml.baselines.mqar.data import Batch, Mqar, MqarSegment
from priml.baselines.mqar.experiments import (
    MqarLoop,
    example_accuracies,
    exp000,
    mean_accuracy,
)
from priml.baselines.mqar.scripts import zoology_reference
from priml.baselines.mqar.scripts.zoology_reference import TINY, DrawLog, PinnedDraws
from priml.baselines.mqar.train_step import MqarTrainStep
from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.runtime import SingleProcess


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from priml.baselines.mqar.model import ZoologyLm


UPSTREAM_URL: Final = "https://github.com/HazyResearch/zoology.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb"
"""Revision every comparison is against."""


def compare(label: str, theirs: Tensor, ours: Tensor) -> str | None:
    """Describe how two tensors differ, or None when their bits are identical.

    Args:
      label: Component and field, reported with a difference.
      theirs: The reference's tensor.
      ours: Ours.

    Returns:
      problem: The count of differing elements, the first one, and the largest
        distance in ULPs; or a shape or dtype mismatch; or None.

    """
    if theirs.shape != ours.shape:
        return f"{label}: SHAPE {tuple(theirs.shape)} vs {tuple(ours.shape)}"
    if theirs.dtype != ours.dtype:
        return f"{label}: DTYPE {theirs.dtype} vs {ours.dtype}"
    a, b = theirs.detach().cpu().contiguous(), ours.detach().cpu().contiguous()
    if torch.equal(a.view(-1).view(torch.uint8), b.view(-1).view(torch.uint8)):
        return None
    differs = (a != b) if a.dtype == torch.bool else ~(a == b) | (a.isnan() ^ b.isnan())
    first = int(differs.reshape(-1).nonzero()[0])
    return (
        f"{label}: DIFFERS in {int(differs.sum())} of {a.numel()}, first at flat "
        f"{first}: theirs {a.reshape(-1)[first].item()!r} ours "
        f"{b.reshape(-1)[first].item()!r}, max_ulp={ulps(a, b)}"
    )


def ulps(theirs: Tensor, ours: Tensor) -> int | str:
    """Largest distance between two float tensors in representable steps.

    Args:
      theirs: The reference's tensor.
      ours: Ours, same shape and dtype.

    Returns:
      steps: The largest gap, or ``"n/a"`` for integer tensors.

    """
    kind = {torch.float64: torch.int64, torch.float32: torch.int32}.get(theirs.dtype)
    if kind is None:
        return "n/a"
    left, right = (
        from_plain(_ordered(t.contiguous().view(kind)).reshape(-1).tolist(), list[int])
        for t in (theirs, ours)
    )
    return max(abs(x - y) for x, y in zip(left, right, strict=True))


def name_map(layers: int) -> dict[str, str]:
    """Map our parameter names to theirs.

    Args:
      layers: Blocks in the stack.

    Returns:
      mapping: Our name to theirs, every parameter, in registration order.

    """
    mapping = {
        "backbone.embed.word.weight": "backbone.embeddings.word_embeddings.weight",
        "backbone.embed.positions.weight": (
            "backbone.embeddings.position_embeddings.weight"
        ),
    }
    for i in range(layers):
        ours, theirs = f"backbone.blocks.{i}", f"backbone.layers.{i}"
        for mine, other in (
            ("mixer.proj_qkv", "sequence_mixer.Wqkv"),
            ("mixer.proj_out", "sequence_mixer.out_proj"),
            ("norm1", "norm1"),
            ("norm2", "norm2"),
        ):
            for kind in ("weight", "bias"):
                mapping[f"{ours}.{mine}.{kind}"] = f"{theirs}.{other}.{kind}"
    mapping["backbone.norm_out.weight"] = "backbone.ln_f.weight"
    mapping["backbone.norm_out.bias"] = "backbone.ln_f.bias"
    return mapping


def compare_parameters(
    tag: str,
    theirs: dict[str, Tensor],
    ours: nn.Module,
    mapping: dict[str, str],
) -> list[str]:
    """Compare every parameter, and require the map to cover both sides in order.

    Args:
      tag: Prefix of each reported difference.
      theirs: Their parameters by name, in registration order.
      ours: Our model.
      mapping: Our names to theirs.

    Returns:
      problems: One line per difference.

    """
    names = [name for name, _ in ours.named_parameters()]
    problems: list[str] = []
    if [mapping.get(name, name) for name in names] != list(theirs):
        problems.append(
            f"{tag}: parameter order or names differ: ours "
            f"{[mapping.get(n, n) for n in names]} theirs {list(theirs)}",
        )
    for name, parameter in ours.named_parameters():
        if mapping.get(name) in theirs:
            found = compare(f"{tag} {name}", theirs[mapping[name]], parameter)
            if found is not None:
                problems.append(found)
    return problems


def prove_data(reference: Measurements, data: Mqar) -> list[str]:
    """Prove every example, label, and batch size equal, and the filler path.

    Args:
      reference: What their code saved.
      data: Our exp000 data.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, Tensor], reference.load("data"))
    problems: list[str] = []
    for split, loader in (
        ("train", data.train_dataloader()),
        ("test", data.eval_dataloader()),
    ):
        batches = list(loader)
        ours = {
            "inputs": torch.cat([b["media"] for b in batches]),
            "labels": torch.cat([b["label"] for b in batches]),
            "sizes": torch.tensor([len(b["media"]) for b in batches]),
        }
        for field_name, value in ours.items():
            found = compare(
                f"{split} {field_name}",
                theirs[f"{split}_{field_name}"],
                value,
            )
            if found is not None:
                problems.append(found)
    variant = cast(dict[str, Tensor], reference.load("variant"))
    segment = MqarSegment.Config()
    segment.vocab_size = 64
    segment.num_examples = 7
    segment.seq_len = 16
    segment.num_kv_pairs = 3
    torch.manual_seed(5)
    generated = MqarSegment(segment).generate(11)
    for key in ("inputs", "labels"):
        found = compare(f"filler {key}", variant[key], generated[key])
        if found is not None:
            problems.append(found)
    return problems


def prove_init_pinned(reference: Measurements, model: ZoologyLm.Config) -> list[str]:
    """Prove the initialization algorithm equal: each pinned draw, then the weights.

    Args:
      reference: What their code saved.
      model: Our exp000 model.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, object], reference.load("init"))
    with PinnedDraws() as pins:
        ours = model.copy_tree().make()
    their_draws = cast(
        list[tuple[str, tuple[int, ...], tuple[float, float]]],
        theirs["draws"],
    )
    problems: list[str] = []
    if pins.draws != their_draws:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(pins.draws, their_draws, strict=False))
                if a != b
            ),
            min(len(pins.draws), len(their_draws)),
        )
        problems.append(
            f"draws: {len(their_draws)} theirs, {len(pins.draws)} ours, first "
            f"difference at {first}",
        )
    print(f"  {len(pins.draws)} pinned draws; their sites {theirs['sites']}")
    print(
        f"  our sites {dict(pins.sites)}; their cuda factories moved {theirs['moved']}",
    )
    return problems + compare_parameters(
        "pinned",
        cast(dict[str, Tensor], theirs["state"]),
        ours,
        name_map(model.num_layers),
    )


def prove_init_seeded(reference: Measurements, model: ZoologyLm.Config) -> list[str]:
    """Prove the CPU-seeded initializations equal.

    Args:
      reference: What their code saved.
      model: Our exp000 model.

    Returns:
      problems: Every difference found.

    """
    torch.manual_seed(123)
    ours = model.copy_tree().make()
    return compare_parameters(
        "seeded",
        cast(dict[str, Tensor], reference.load("seeded")),
        ours,
        name_map(model.num_layers),
    )


def prove_forward(reference: Measurements, model: ZoologyLm.Config) -> list[str]:
    """Prove the logits equal in eval mode and, after one reseed, in train mode.

    Args:
      reference: What their code saved.
      model: Our exp000 model.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, Tensor], reference.load("forward"))
    ours = model.copy_tree().make()
    copy_weights(reference, ours, name_map(model.num_layers))
    problems: list[str] = []
    with torch.no_grad():
        ours.eval()
        logits = {"eval": ours(theirs["inputs"])}
        ours.train()
        torch.manual_seed(zoology_reference.FORWARD_SEED)
        logits["train"] = ours(theirs["inputs"])
    for mode, value in logits.items():
        found = compare(f"{mode} logits", theirs[mode], value)
        if found is not None:
            problems.append(found)
    return problems


def prove_updates_and_eval(
    reference: Measurements,
    loop: MqarLoop,
) -> tuple[list[str], list[str]]:
    """Prove five updates equal from the same weights, then the test after them.

    Args:
      reference: What their code saved.
      loop: Our exp000 loop on the CPU, its data already proven equal.

    Returns:
      updates: Every difference in the updates and their draws.
      evaluation: Every difference in the test.

    """
    theirs = cast(dict[str, object], reference.load("updates"))
    step = loop.step
    assert isinstance(step, MqarTrainStep)
    mapping = name_map(len(cast("ZoologyLm", step.model).backbone.blocks))
    copy_weights(reference, step.model, mapping)
    states = cast(list[dict[str, Tensor]], theirs["states"])
    logged = cast(list[dict[str, float]], theirs["logged"])
    losses = [entry["train/loss"] for entry in logged if "train/loss" in entry]
    batches = list(cast("Iterable[Batch]", loop.dataset.train_dataloader()))
    problems: list[str] = []
    log = DrawLog()
    for index, state in enumerate(states):
        torch.manual_seed(zoology_reference.STEP_SEED + index)
        with log:
            result = step.train_step(**batches[index])
        loss = result["loss"].reshape(()).item()
        if loss != losses[index]:
            problems.append(
                f"update {index} loss: theirs {losses[index]!r} ours {loss!r}",
            )
        problems += _compare_state(f"update {index}", state, step, mapping)
        print(f"  update {index}: loss {loss:.6f}")
    if log.draws != theirs["draws"]:
        problems.append(f"draws: theirs {theirs['draws']} ours {log.draws}")
    print(f"  draws per site: theirs {theirs['sites']} ours {dict(log.sites)}")
    (tested,) = [entry for entry in logged if "valid/loss" in entry]
    metrics = loop.eval()
    evaluation = [
        f"{key}: theirs {tested[f'valid/{key}']!r} ours {metrics[key]!r}"
        for key in ("loss", "accuracy")
        if metrics[key] != tested[f"valid/{key}"]
    ]
    print(f"  test: theirs {tested} ours {metrics}")
    return problems, evaluation


def prove_metric(reference: Measurements, data: Mqar) -> list[str]:
    """Prove the accuracy of fixed predictions equal to their pandas mean.

    Args:
      reference: What their code saved.
      data: Our exp000 data.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, object], reference.load("metric"))
    label = torch.cat([b["label"] for b in data.eval_dataloader()])
    accuracy = mean_accuracy(example_accuracies(cast(Tensor, theirs["preds"]), label))
    print(f"  accuracy: theirs {theirs['accuracy']!r} ours {accuracy!r}")
    if accuracy != theirs["accuracy"]:
        return [f"accuracy: theirs {theirs['accuracy']!r} ours {accuracy!r}"]
    return []


def prove_schedule(reference: Measurements, experiment: MqarLoop.Config) -> list[str]:
    """Prove the rate at every epoch equal to their scheduler's.

    Args:
      reference: What their code saved.
      experiment: Our exp000.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(Tensor, reference.load("schedule"))
    final = experiment.copy_tree().finalize()
    schedule = final.step.lr_schedule
    optimizer = final.step.optimizer
    assert isinstance(schedule, RecursiveCosine.Config)
    assert isinstance(optimizer, PartialConfig)
    rate = schedule.make()
    initial = cast(float, optimizer.lr)
    ours = torch.tensor(
        [rate.learning_rate(initial, step=e) for e in range(len(theirs))],
        dtype=torch.float64,
    )
    found = compare("rate", theirs, ours)
    return [] if found is None else [found]


def prove_integration(reference: Measurements, base_dir: Path) -> list[str]:
    """Prove their whole ``train`` and our ``TrainLoop.train`` equal at a tiny size.

    Args:
      reference: What their code saved.
      base_dir: Scratch root for our runs.

    Returns:
      problems: Every difference found.

    """
    runs = cast(dict[str, dict[str, object]], reference.load("integration"))
    problems: list[str] = []
    for name, theirs in runs.items():
        config = tiny_experiment(zoology_reference.INTEGRATION_RUNS[name])
        config.base_dir = base_dir / name
        losses: list[float] = []
        tests: list[dict[str, object]] = []
        log = DrawLog()
        with log:
            loop = config.make()
            _record(loop, losses, tests)
            loop.train()
        logged = cast(list[dict[str, float]], theirs["logged"])
        their_losses = [
            entry["train/loss"] for entry in logged if "train/loss" in entry
        ]
        their_tests = [
            {"loss": e["valid/loss"], "accuracy": e["valid/accuracy"]}
            for e in logged
            if "valid/loss" in e
        ]
        if losses != their_losses:
            problems.append(f"{name} losses: theirs {their_losses} ours {losses}")
        ours_tests = [{"loss": t["loss"], "accuracy": t["accuracy"]} for t in tests]
        if ours_tests != their_tests:
            problems.append(f"{name} tests: theirs {their_tests} ours {ours_tests}")
        if log.draws != theirs["draws"]:
            problems.append(f"{name} draws: theirs {theirs['draws']} ours {log.draws}")
        step = loop.step
        assert isinstance(step, MqarTrainStep)
        problems += compare_parameters(
            f"{name} final",
            cast(dict[str, Tensor], theirs["state"]),
            step.model,
            name_map(len(cast("ZoologyLm", step.model).backbone.blocks)),
        )
        print(
            f"  {name}: {len(losses)} updates, {len(tests)} tests; draw sites "
            f"theirs {theirs['sites']} ours {dict(log.sites)}",
        )
    return problems


def tiny_experiment(threshold: float) -> MqarLoop.Config:
    """exp000 at the reference's :data:`~zoology_reference.TINY` size, on the CPU.

    Args:
      threshold: Accuracy past which the run stops.

    Returns:
      config: The loop.

    """
    cfg = exp000()
    model = cfg.step.model
    model.vocab_size = TINY["vocab_size"]
    model.channels_in = TINY["d_model"]
    model.max_seq_len = TINY["input_seq_len"]
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.vocab_size = model.vocab_size
        segment.seq_len = model.max_seq_len
        segment.num_kv_pairs = TINY["num_kv_pairs"]
    cfg.dataset.train[0].num_examples = TINY["train_examples"]
    cfg.dataset.test[0].num_examples = TINY["test_examples"]
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = TINY["batch_size"]
    optimizer = cfg.step.optimizer
    assert isinstance(optimizer, PartialConfig)
    optimizer.lr = TINY["learning_rate"]
    cfg.max_epochs = TINY["max_epochs"]
    cfg.early_stopping_threshold = threshold
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    cfg.checkpointer = None
    return cfg


class Measurements(Protocol):
    """What a proof reads of the reference: one measurement by name."""

    def load(self, name: str) -> object:
        """Return the measurement ``name``."""
        ...


class Reference:
    """What ``zoology_reference.dump`` saved, one file per measurement."""

    def __init__(self, out: Path) -> None:
        self.out = out

    def load(self, name: str) -> object:
        """Read one measurement."""
        return torch.load(self.out / f"{name}.pt", weights_only=False)


def copy_weights(
    reference: Measurements,
    ours: nn.Module,
    mapping: dict[str, str],
) -> None:
    """Write their CPU-seeded initial weights into ours."""
    theirs = cast(dict[str, Tensor], reference.load("seeded"))
    with torch.no_grad():
        for name, parameter in ours.named_parameters():
            parameter.copy_(theirs[mapping[name]])


def main() -> int:
    """Run the dump, then the nine proofs.

    Returns:
      result: Exit code, 0 when every comparison is identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    root = clone_upstream(flags.clone, url=UPSTREAM_URL, commit=UPSTREAM_COMMIT)
    if not flags.reuse:
        run_reference(flags.python, root, flags.out)
    reference = Reference(flags.out)
    print(f"reference {root} @ {UPSTREAM_COMMIT}; saved {flags.out}")
    experiment = exp000()
    failures = 0
    with (
        tempfile.TemporaryDirectory(prefix="zoology-parity-") as scratch,
        _cpu_loop(experiment, Path(scratch)) as loop,
    ):
        data = loop.dataset
        assert isinstance(data, Mqar)
        model = experiment.copy_tree().finalize().step.model
        updates, evaluation = prove_updates_and_eval(reference, loop)
        proofs: list[tuple[str, Callable[[], list[str]]]] = [
            ("DATA", lambda: prove_data(reference, data)),
            ("INIT-PINNED", lambda: prove_init_pinned(reference, model)),
            ("INIT-SEEDED", lambda: prove_init_seeded(reference, model)),
            ("FORWARD", lambda: prove_forward(reference, model)),
            ("UPDATES", lambda: updates),
            ("EVAL", lambda: evaluation),
            ("METRIC", lambda: prove_metric(reference, data)),
            ("SCHEDULE", lambda: prove_schedule(reference, experiment)),
            ("INTEGRATION", lambda: prove_integration(reference, Path(scratch))),
        ]
        for name, proof in proofs:
            problems = proof()
            verdict = f"{len(problems)} DIFFERENCE(S)" if problems else "BIT-IDENTICAL"
            print(f"[{name}] {verdict}")
            for line in problems:
                print(f"    {line}")
            failures += len(problems)
    return 1 if failures else 0


def run_reference(python: Path, clone: Path, out: Path) -> None:
    """Run ``zoology_reference.dump`` under their interpreter, on the CPU.

    Args:
      python: The reference environment's interpreter.
      clone: The pinned checkout, put on its ``PYTHONPATH``.
      out: Where the measurements are saved; made if absent.

    """
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [str(python), "-P", zoology_reference.__file__, str(clone), str(out)],
        env={**os.environ, "PYTHONPATH": str(clone), "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )


class Flags(Protocol):
    """Parsed command-line flags."""

    clone: Path
    python: Path
    out: Path
    reuse: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/caches/reference/zoology"),
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/opt/scratch/caches/reference/zoology-venv/bin/python"),
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/priml_baselines/mqar/reference"),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against measurements already under --out.",
    )


@contextlib.contextmanager
def _cpu_loop(experiment: MqarLoop.Config, base_dir: Path) -> Generator[MqarLoop]:
    """Our exp000 loop on the CPU, writing nothing; closed after the proofs."""
    config = experiment.copy_tree()
    config.base_dir = base_dir
    runtime = config.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    config.checkpointer = None
    loop = config.make()
    assert isinstance(loop, MqarLoop)
    try:
        yield loop
    finally:
        loop.close()


def _record(loop: object, losses: list[float], tests: list[dict[str, object]]) -> None:
    """Wrap a loop's step and evaluation to keep each update's loss and each test."""
    assert isinstance(loop, MqarLoop)
    step = loop.step
    assert isinstance(step, MqarTrainStep)
    train_step = step.train_step
    evaluate = loop.eval

    def recorded_step(**batch: object) -> object:
        result = train_step(**batch)
        losses.append(result["loss"].reshape(()).item())
        return result

    def recorded_eval() -> dict[str, object]:
        metrics = evaluate()
        tests.append(metrics)
        return metrics

    step.__dict__["train_step"] = recorded_step
    loop.__dict__["eval"] = recorded_eval


def _compare_state(
    tag: str,
    theirs: dict[str, Tensor],
    step: MqarTrainStep,
    mapping: dict[str, str],
) -> list[str]:
    """Compare parameters, AdamW moments and step counts, and the rate."""
    problems = compare_parameters(
        f"{tag} weight",
        {k: v for k, v in theirs.items() if "[" not in k and k != "lr"},
        step.model,
        mapping,
    )
    optimizer = step.optimizer
    assert isinstance(optimizer, torch.optim.Optimizer)
    state = cast(dict[Tensor, dict[str, Tensor]], optimizer.state)
    for name, parameter in step.model.named_parameters():
        for key in ("exp_avg", "exp_avg_sq", "step"):
            found = compare(
                f"{tag} {name}[{key}]",
                theirs[f"{mapping[name]}[{key}]"],
                state[parameter][key],
            )
            if found is not None:
                problems.append(found)
    rates = torch.tensor(
        [float(cast(float, g["lr"])) for g in optimizer.param_groups],
        dtype=torch.float64,
    )
    found = compare(f"{tag} lr", theirs["lr"], rates)
    return problems if found is None else [*problems, found]


def _ordered(bits: Tensor) -> Tensor:
    """Map float bit patterns to int64s that increase with the float's value."""
    wide = bits.to(torch.int64)
    return torch.where(wide < 0, torch.iinfo(bits.dtype).min - wide, wide)


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
