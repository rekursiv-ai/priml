#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove ``exp000`` bit-identical to seal-rg/recurrent-pretraining at the pinned commit.

Runs their code unmodified, in their own environment, through
``recpre_reference.py`` (``--python`` is that environment's interpreter,
``--clone`` the pinned checkout), which saves what it measured under ``--out``;
then runs ours on the same shards and compares every tensor with exact
equality. Both sides run exp000's recipe at ``recpre_reference.PARITY``'s
widths, eager, float32, on the CPU. Eight proofs:

1. LOADER: every training batch of rank 0 of one, past the first row group
   (2,051 batches of 2 rows); the whole validation pass, and its restart;
   three batches of ranks 0 and 1 of worlds 2 and 9, train and validation;
   and torch's generator after three loader ``iter`` calls.
2. INIT: both models after ``torch.manual_seed(233)``: every parameter, the
   sequence of random draws, and the generator after.
3. FORWARD: their first training batch: the training loss at step 1 after one
   reseed, and the logits at depth 32 in eval mode after another.
4. GROUPS: the parameters of each of their three optimizer groups.
5. UPDATES: seven steps of their ``train_step`` from the initialization above
   (the first skips its update, so six update): per step the loss, the drawn
   depths, the rate, the gradient norm, every parameter, and every
   optimizer moment and count; and the random draws of all seven.
6. EVAL: their ``validate`` after the sixth step against our
   ``RecurrentDepthLoop.eval``: every depth's loss and perplexity, and the
   generator after it (the seventh step then draws from it).
7. SCHEDULE: their ``get_lr`` at every step of their 4,096-rank run.
8. SAMPLER: their depth counts at steps 1-4,000.

Each mismatch is printed with its count, first differing element, and largest
distance in ULPs. Their stream raises ``IndexError`` at the end of its last
file where ours ends; the validation pass compares the batches theirs served
and reports how many more ours serves.

A saved reference is valid only on the host that made it: float32 CPU kernels
differ between chips, so ``--reuse`` of a dump from another host can differ in
the training steps while both codes are unchanged. Re-dump (omit ``--reuse``)
after a hardware change.

Examples:
  recpre_parity.py
  recpre_parity.py --reuse

'''
# fmt: on

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import argparse
import contextlib
import itertools
import os
import subprocess
import tempfile

from torch import Tensor, nn
from torch.nn import functional
from treekle import from_plain

import torch

from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream
from priml.baselines.recurrent_depth.data import (
    Batch,
    BatchStream,
    Huginn,
    RowStream,
    shard_files,
)
from priml.baselines.recurrent_depth.experiments import RecurrentDepthLoop, exp000
from priml.baselines.recurrent_depth.scripts import recpre_reference
from priml.baselines.recurrent_depth.scripts.recpre_reference import PARITY, DrawLog
from priml.baselines.recurrent_depth.train_step import (
    RecurrentDepthTrainStep,
    Trapezoid,
)
from priml.optimizers.composite import CompositeOptimizer
from priml.runtime import SingleProcess


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from priml.baselines.recurrent_depth.model import RecurrentGpt


UPSTREAM_URL: Final = "https://github.com/seal-rg/recurrent-pretraining.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "1ea7220ec7eb42d13e89db0663df254d0bcdc28e"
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
    # Bits, not values: -0.0 against 0.0, or two NaN payloads, differ too.
    left, right = a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    if torch.equal(left, right):
        return None
    width = a.element_size()
    differs = (left.view(-1, width) != right.view(-1, width)).any(dim=1)
    first = int(differs.nonzero()[0])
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
      steps: The largest gap, or ``"n/a"`` for other dtypes.

    """
    kind = {torch.float64: torch.int64, torch.float32: torch.int32}.get(theirs.dtype)
    if kind is None:
        return "n/a"
    left, right = (
        _ordered(t.contiguous().view(kind)).reshape(-1) for t in (theirs, ours)
    )
    return int((left - right).abs().max())


def name_map(model: RecurrentGpt.Config) -> dict[str, str]:
    """Map our parameter names to theirs, in our registration order.

    Args:
      model: Our model's config, for its stack depths.

    Returns:
      mapping: Our name to theirs, every parameter.

    """
    block = {
        "norm1.weight": "norm_1.weight",
        "attn.proj_qkv.weight": "attn.Wqkv.weight",
        "attn.bias_qk": "attn.qk_bias",
        "attn.proj_out.weight": "attn.proj.weight",
        "norm2.weight": "norm_2.weight",
        "ffn.proj_in.weight": "mlp.fc.weight",
        "ffn.proj_out.weight": "mlp.proj.weight",
        "norm3.weight": "norm_3.weight",
        "norm4.weight": "norm_4.weight",
    }
    mapping = {"embed.weight": "transformer.wte.weight"}
    stacks = (
        ("prelude", "prelude", model.num_layers_prelude),
        ("adapter", "adapter", 0),
        ("core", "core_block", model.num_layers_core),
        ("coda", "coda", model.num_layers_coda),
    )
    for ours, theirs, count in stacks:
        if ours == "adapter":
            mapping["adapter.weight"] = "transformer.adapter.weight"
        for i in range(count):
            for mine, other in block.items():
                mapping[f"{ours}.{i}.{mine}"] = f"transformer.{theirs}.{i}.{other}"
    mapping["norm_out.weight"] = "transformer.ln_f.weight"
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
    names = [mapping.get(name, name) for name, _ in ours.named_parameters()]
    problems: list[str] = []
    if names != list(theirs):
        problems.append(
            f"{tag}: parameter order or names differ: ours {names} theirs {list(theirs)}",
        )
    for name, parameter in ours.named_parameters():
        if mapping.get(name) in theirs:
            found = compare(f"{tag} {name}", theirs[mapping[name]], parameter)
            if found is not None:
                problems.append(found)
    return problems


class Measurements(Protocol):
    """What a proof reads of the reference: one measurement by name."""

    def load(self, name: str) -> object:
        """Return the measurement ``name``."""
        ...


class Reference:
    """What ``recpre_reference.dump`` saved, one file per measurement."""

    def __init__(self, out: Path) -> None:
        self.out = out

    def load(self, name: str) -> object:
        """Read one measurement."""
        return torch.load(self.out / f"{name}.pt", weights_only=False)


def experiment(data: Path) -> RecurrentDepthLoop.Config:
    """exp000 at ``PARITY``'s widths and batch, eager, float32, on the CPU, saving nothing.

    Args:
      data: Directory holding the ``train/`` and ``validation/`` shards.

    Returns:
      config: The loop.

    """
    cfg = exp000()
    model = cfg.step.model
    model.channels_in = PARITY["n_embd"]
    model.block.attn.num_heads = PARITY["num_attention_heads"]
    model.block.attn.num_heads_kv = PARITY["num_attention_heads"]
    model.block.ffn.channels_hidden = PARITY["intermediate_size"]
    cfg.dataset.batch_size = PARITY["micro_batch_size"]
    # Rooted at "/", so the loop's base directory does not move the shards.
    cfg.dataset.base_dir = "/"
    cfg.dataset.working_dir = data
    cfg.step.compile = None
    # Their autocast is on CUDA, which does nothing on the CPU.
    cfg.step.dtype_autocast = None
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    cfg.checkpointer = None
    return cfg


def prove_loader(reference: Measurements, data: Path) -> list[str]:
    """Prove the batches, their order, the shards of other worlds, and the loader's draws.

    Args:
      reference: What their code saved.
      data: The shard directory.

    Returns:
      problems: Every difference found.

    """
    record = cast(dict[str, object], reference.load("loader"))
    theirs = {
        key: cast(dict[str, Tensor], value)
        for key, value in record.items()
        if isinstance(value, dict)
    }
    config = experiment(data).dataset.copy_tree().finalize()
    dataset = Huginn(config)
    torch.manual_seed(0)
    ours = {
        "train/1/0": _batches(
            dataset.train_dataloader(),
            recpre_reference.TRAIN_BATCHES,
        ),
        "val/1/0": _batches(dataset.eval_dataloader(), None),
        "val/1/0/again": _batches(
            dataset.eval_dataloader(),
            recpre_reference.SHARD_BATCHES,
        ),
    }
    problems: list[str] = []
    found = compare(
        "rng after three loader iters",
        cast(Tensor, record["rng_iter"]),
        torch.get_rng_state(),
    )
    if found is not None:
        problems.append(found)
    found = compare(
        "eos and pad ids",
        cast(Tensor, record["tokens"])[1:],
        torch.tensor([config.eos_id, config.pad_id]),
    )
    if found is not None:
        problems.append(found)
    served = len(theirs["val/1/0"]["sizes"])
    extra = len(ours["val/1/0"]["sizes"]) - served
    print(
        f"  validation pass: theirs {served} batches then IndexError; ours {served} + {extra}",
    )
    rows = int(theirs["val/1/0"]["sizes"].sum())
    ours["val/1/0"] = {
        "input_ids": ours["val/1/0"]["input_ids"][:rows],
        "labels": ours["val/1/0"]["labels"][:rows],
        "sizes": ours["val/1/0"]["sizes"][:served],
    }
    for world, ranks in recpre_reference.WORLDS:
        for rank in ranks:
            for split, directory in (("train", "train"), ("val", "validation")):
                files = shard_files(
                    Path(config.working_dir) / directory,
                    prefix=config.prefix,
                    seed=config.seed + rank,
                    rank=rank,
                    world=world,
                    stride_floor=config.stride_floor,
                )
                stream = BatchStream(
                    RowStream(
                        files,
                        seed=config.seed + rank,
                        shuffle=config.shuffle,
                        stateful=split == "train",
                    ),
                    batch_size=config.batch_size,
                    pad_id=config.pad_id,
                    eos_id=config.eos_id,
                )
                ours[f"{split}/{world}/{rank}"] = _batches(
                    stream,
                    recpre_reference.SHARD_BATCHES,
                )
    for key, record in ours.items():
        for field_name, value in record.items():
            found = compare(f"{key} {field_name}", theirs[key][field_name], value)
            if found is not None:
                problems.append(found)
    return problems


def prove_init(reference: Measurements, model: RecurrentGpt.Config) -> list[str]:
    """Prove the seeded initializations, their draws, and the generator after equal.

    Args:
      reference: What their code saved.
      model: Our model's finalized config.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, object], reference.load("init"))
    log = DrawLog()
    with log:
        torch.manual_seed(233)
        ours = model.make()
    problems = compare_parameters(
        "init",
        cast(dict[str, Tensor], theirs["state"]),
        ours,
        name_map(model),
    )
    if log.draws != theirs["draws"]:
        problems.append(f"init draws: theirs {theirs['draws']} ours {log.draws}")
    found = compare(
        "init rng after",
        cast(Tensor, theirs["rng"]),
        torch.get_rng_state(),
    )
    if found is not None:
        problems.append(found)
    print(
        f"  {len(log.draws)} draws; sites theirs {theirs['sites']} ours {dict(log.sites)}",
    )
    return problems


def prove_forward(reference: Measurements, model: RecurrentGpt.Config) -> list[str]:
    """Prove the step-1 training loss and the depth-32 eval logits equal.

    Args:
      reference: What their code saved.
      model: Our model's finalized config.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, Tensor], reference.load("forward"))
    torch.manual_seed(233)
    ours = model.make()
    ours.train()
    torch.manual_seed(1)
    ours.step = 1
    logits = ours(theirs["input_ids"])
    loss = functional.cross_entropy(
        logits.view(-1, logits.shape[-1]),
        theirs["labels"].view(-1),
    )
    ours.eval()
    torch.manual_seed(2)
    with torch.no_grad():
        evaluated = ours(
            theirs["input_ids"],
            torch.as_tensor([ours.mean_recurrence, 0]),
        )
    return [
        found
        for found in (
            compare("train loss", theirs["loss"], loss.detach()),
            compare("eval logits", theirs["logits"], evaluated),
        )
        if found is not None
    ]


def prove_groups(
    reference: Measurements,
    step: RecurrentDepthTrainStep,
    mapping: dict[str, str],
) -> list[str]:
    """Prove each of their three parameter groups holds what our member holds.

    Args:
      reference: What their code saved.
      step: Our step.
      mapping: Our names to theirs.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(
        list[list[str]],
        cast(dict[str, object], reference.load("init"))["groups"],
    )
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    names = {id(p): mapping[n] for n, p in step.model.named_parameters()}
    ours = [
        [
            names[id(p)]
            for group in member.param_groups
            for p in cast(list[Tensor], group["params"])
        ]
        for member in optimizer.optimizers
    ]
    return [] if ours == theirs else [f"groups: theirs {theirs} ours {ours}"]


def prove_updates_and_eval(
    reference: Measurements,
    loop: RecurrentDepthLoop,
    mapping: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Prove seven steps, their draws, and the validation after the sixth equal.

    Args:
      reference: What their code saved.
      loop: Our loop, its model as initialized from seed 233.
      mapping: Our names to theirs.

    Returns:
      updates: Every difference in the steps and their draws.
      evaluation: Every difference in the validation.

    """
    theirs = cast(dict[str, object], reference.load("updates"))
    their_eval = cast(dict[str, object], reference.load("eval"))
    step = loop.step
    assert isinstance(step, RecurrentDepthTrainStep)
    torch.set_rng_state(
        cast(Tensor, cast(dict[str, object], reference.load("init"))["rng"]),
    )
    steps = cast(list[dict[str, object]], theirs["steps"])
    problems: list[str] = []
    evaluation: list[str] = []
    # Each step's counts, drawn again on a forked generator before the logged
    # run: the sampler's probe draws from torch's, which the steps must find
    # untouched.
    with torch.random.fork_rng(devices=[]):
        depths = [
            step.model.sampler(index + 1, training=True) for index in range(len(steps))
        ]
    log = DrawLog()
    with log:
        batches = iter(loop.dataset.train_dataloader())
        for index, record in enumerate(steps):
            batch = cast(Batch, next(batches))
            n, k = depths[index]
            result = step.train_step(**batch)
            problems += _compare_step(
                index,
                record,
                step,
                loss=result["loss"],
                depth=(n, k),
                mapping=mapping,
            )
            print(
                f"  step {index + 1}: loss {result['loss'].item():.6f}, depth {int(n)}+{int(k)}",
            )
            if index == recpre_reference.UPDATES - 1:
                metrics = loop.eval()
                evaluation = _compare_eval(
                    cast(dict[str, Tensor], their_eval["metrics"]),
                    metrics,
                )
                found = compare(
                    "rng after eval",
                    cast(Tensor, their_eval["rng"]),
                    torch.get_rng_state(),
                )
                if found is not None:
                    evaluation.append(found)
    their_draws = cast(list[tuple[str, tuple[int, ...]]], theirs["draws"])
    if log.draws != their_draws:
        first = next(
            (
                i
                for i, (a, b) in enumerate(zip(their_draws, log.draws, strict=False))
                if a != b
            ),
            min(len(their_draws), len(log.draws)),
        )
        problems.append(
            f"draws: {len(their_draws)} theirs, {len(log.draws)} ours, first "
            f"difference at {first}: theirs {their_draws[first : first + 3]} ours "
            f"{log.draws[first : first + 3]}",
        )
    print(f"  draws per site: theirs {theirs['sites']} ours {dict(log.sites)}")
    return problems, evaluation


def prove_schedule(reference: Measurements) -> list[str]:
    """Prove the rate at every step of their run equal to ours.

    Args:
      reference: What their code saved.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, Tensor], reference.load("schedule"))
    schedule = exp000().step.lr_schedule
    assert isinstance(schedule, Trapezoid.Config)
    problems: list[str] = []
    if int(theirs["max_steps"]) != schedule.max_steps:
        problems.append(
            f"max_steps: theirs {int(theirs['max_steps'])} ours {schedule.max_steps}",
        )
    rate = schedule.make()
    initial = 4e-5
    ours = torch.tensor(
        [rate.learning_rate(initial, step=s) for s in range(len(theirs["lr"]))],
        dtype=torch.float64,
    )
    found = compare("lr", theirs["lr"], ours)
    return problems if found is None else [*problems, found]


def prove_sampler(reference: Measurements, model: RecurrentGpt.Config) -> list[str]:
    """Prove the depth counts at every recorded step equal.

    Args:
      reference: What their code saved.
      model: Our model's finalized config.

    Returns:
      problems: Every difference found.

    """
    theirs = cast(dict[str, Tensor], reference.load("sampler"))
    sampler = model.sampler.make()
    pairs = [sampler(step, training=True) for step in range(1, len(theirs["n"]) + 1)]
    n, k = sampler(0, training=False)
    ours = {
        "n": torch.stack([n.reshape(()) for n, _ in pairs]),
        "k": torch.stack([k.reshape(()) for _, k in pairs]),
        "eval": torch.stack([n.reshape(()), k.reshape(())]),
    }
    return [
        found
        for key, value in ours.items()
        if (found := compare(f"sampler {key}", theirs[key], value)) is not None
    ]


def main() -> int:
    """Run the dump, then the eight proofs.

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
        run_reference(flags.python, root, flags, flags.out)
    reference = Reference(flags.out)
    print(f"reference {root} @ {UPSTREAM_COMMIT}; saved {flags.out}")
    torch.set_num_threads(1)
    config = experiment(flags.data)
    model = config.copy_tree().finalize().step.model
    mapping = name_map(model)
    failures = 0
    with (
        tempfile.TemporaryDirectory(prefix="recpre-parity-") as scratch,
        _loop(config, Path(scratch)) as loop,
    ):
        step = loop.step
        assert isinstance(step, RecurrentDepthTrainStep)
        proofs: list[tuple[str, Callable[[], list[str]]]] = [
            ("LOADER", lambda: prove_loader(reference, flags.data)),
            ("INIT", lambda: prove_init(reference, model)),
            ("FORWARD", lambda: prove_forward(reference, model)),
            ("GROUPS", lambda: prove_groups(reference, step, mapping)),
        ]
        updates, evaluation = prove_updates_and_eval(reference, loop, mapping)
        proofs += [
            ("UPDATES", lambda: updates),
            ("EVAL", lambda: evaluation),
            ("SCHEDULE", lambda: prove_schedule(reference)),
            ("SAMPLER", lambda: prove_sampler(reference, model)),
        ]
        for name, proof in proofs:
            problems = proof()
            verdict = f"{len(problems)} DIFFERENCE(S)" if problems else "BIT-IDENTICAL"
            print(f"[{name}] {verdict}")
            for line in problems:
                print(f"    {line}")
            failures += len(problems)
    return 1 if failures else 0


def run_reference(python: Path, clone: Path, flags: Flags, out: Path) -> None:
    """Run ``recpre_reference.dump`` under their interpreter, on the CPU.

    Args:
      python: The reference environment's interpreter.
      clone: The pinned checkout, put on its ``PYTHONPATH``.
      flags: The shard and tokenizer directories.
      out: Where the measurements are saved; made if absent.

    """
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [
            str(python),
            "-P",
            recpre_reference.__file__,
            str(clone),
            str(flags.data),
            str(flags.tokenizer),
            str(out),
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(clone),
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        cwd=clone,
        check=True,
    )


class Flags(Protocol):
    """Parsed command-line flags."""

    clone: Path
    python: Path
    data: Path
    tokenizer: Path
    out: Path
    reuse: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/caches/reference/recurrent-pretraining"),
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(
            "/opt/scratch/caches/reference/recurrent-pretraining-venv/bin/python",
        ),
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/opt/scratch/datasets/recurrent_depth"),
        help="The staged shards (scripts/prepare_data.py).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/opt/scratch/datasets/recurrent_depth/tokenizer"),
        help="The huginn-0125 tokenizer files (scripts/prepare_data.py).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/opt/scratch/artifacts/priml_baselines/recurrent_depth/reference",
        ),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against measurements already under --out.",
    )


@contextlib.contextmanager
def _loop(
    config: RecurrentDepthLoop.Config,
    base_dir: Path,
) -> Generator[RecurrentDepthLoop]:
    """Our loop, built as their ``startup`` builds theirs; closed after the proofs."""
    config = config.copy_tree()
    config.base_dir = base_dir
    loop = config.make()
    assert isinstance(loop, RecurrentDepthLoop)
    try:
        yield loop
    finally:
        loop.close()


def _batches(loader: Iterable[Batch], limit: int | None) -> dict[str, Tensor]:
    """Concatenate up to ``limit`` batches' ids and labels, and record each size."""
    inputs: list[Tensor] = []
    labels: list[Tensor] = []
    for batch in itertools.islice(loader, limit):
        inputs.append(batch["media"])
        labels.append(batch["label"])
    return {
        "input_ids": torch.cat(inputs),
        "labels": torch.cat(labels),
        "sizes": torch.tensor([len(x) for x in inputs]),
    }


def _compare_step(
    index: int,
    theirs: dict[str, object],
    step: RecurrentDepthTrainStep,
    *,
    loss: Tensor,
    depth: tuple[Tensor, Tensor],
    mapping: dict[str, str],
) -> list[str]:
    """Compare one step's loss, depths, rate, norm, weights, and optimizer state."""
    tag = f"step {index + 1}"
    optimizer = step.optimizer
    assert isinstance(optimizer, CompositeOptimizer)
    norm = step.last_grad_norm
    if norm is None:
        raise ValueError("Expected norm is not None.")
    pairs = [
        ("loss", cast(Tensor, theirs["loss"]), loss.reshape(())),
        ("n", cast(Tensor, theirs["n"]), depth[0]),
        ("k", cast(Tensor, theirs["k"]), depth[1]),
        ("grad_norm", cast(Tensor, theirs["grad_norm"]), norm),
        (
            "group lr",
            cast(Tensor, theirs["group_lr"]),
            torch.stack([cast(Tensor, g["lr"]) for g in optimizer.param_groups]),
        ),
    ]
    problems = [
        found
        for label, a, b in pairs
        if (found := compare(f"{tag} {label}", a, b)) is not None
    ]
    problems += compare_parameters(
        f"{tag} weight",
        cast(dict[str, Tensor], theirs["state"]),
        step.model,
        mapping,
    )
    moments = cast(dict[str, Tensor], theirs["moments"])
    state = cast(dict[Tensor, dict[str, Tensor]], optimizer.state)
    ours: dict[str, Tensor] = {}
    for name, parameter in step.model.named_parameters():
        for key, value in state.get(parameter, {}).items():
            ours[f"{mapping[name]}[{key}]"] = value
    if set(ours) != set(moments):
        problems.append(f"{tag} moments: theirs {sorted(moments)} ours {sorted(ours)}")
    for key in sorted(set(ours) & set(moments)):
        found = compare(f"{tag} {key}", moments[key], ours[key])
        if found is not None:
            problems.append(found)
    return problems


def _compare_eval(theirs: dict[str, Tensor], ours: dict[str, object]) -> list[str]:
    """Compare every validation metric: theirs float32 tensors, ours their values."""
    problems: list[str] = []
    for key, value in theirs.items():
        mine = torch.tensor(from_plain(ours.get(key), float), dtype=torch.float32)
        print(f"  {key}: theirs {value.item()!r} ours {mine.item()!r}")
        found = compare(key, value.reshape(()), mine)
        if found is not None:
            problems.append(found)
    return problems


def _ordered(bits: Tensor) -> Tensor:
    """Map float bit patterns to int64s that increase with the float's value."""
    wide = bits.to(torch.int64)
    return torch.where(wide < 0, torch.iinfo(bits.dtype).min - wide, wide)


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
