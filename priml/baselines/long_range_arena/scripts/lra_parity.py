#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Compare ``exp000`` to google-research/long-range-arena's ListOps at the pinned commit.

Runs their code unmodified, in their own environment, through
``lra_reference.py`` (``--python`` is that environment's interpreter, ``--clone``
the pinned checkout), which saves what it measured under ``--out``; then runs
ours and compares every array. Exact proofs (each mismatch printed with its
count, first differing element, and largest distance in ULPs):

1. GENERATOR: their three files, byte for byte, at a small size and at
   exp000's; and the draws per call site.
2. DATA: every example's ids, label, padding and batch, every split, through
   two passes of the training split, at a small size and at exp000's; and the
   vocabulary against :data:`~priml.baselines.long_range_arena.data.VOCAB`.
3. METRIC: their ``compute_metrics`` and ``run_eval`` on fixed logits over the
   validation split: each batch's correct and one-hot counts, and the summary
   of their per-batch sums.

Measured: SCHEDULE, their float32 rate at updates 0-5,099 against ours.
MODEL, at two sizes (``lra_reference.TRAIN_SIZES``: a tiny model, and exp000's
widths in one layer): their code runs eagerly; ours starts from their initial
weights, copied by :func:`name_map`, and every dropout takes
their mask (:func:`their_masks`, patched here, not in the baseline). Compared:
the eval and train forward on the first batch, then after each of five updates
the loss, every parameter and both Adam moments; each reported as identical, or
with its count, largest ULP distance and largest relative difference.
Initialization is not compared by bits: ``model_test`` checks its recipe.

Their shuffles are the identity and their ``set`` keeps insertion order; see
``lra_reference``.

A saved reference is valid only on the host that wrote it: their float32
kernels round by CPU. Re-dump on a new host (no ``--reuse``) before comparing.

Examples:
  lra_parity.py
  lra_parity.py --reuse

'''
# fmt: on

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast
from unittest import mock

import argparse
import os
import subprocess
import tempfile

from configgle import PartialConfig
from torch import Tensor, nn
from torch.nn import functional
from treekle import json_loads

import numpy as np
import torch

from priml.baselines.long_range_arena import generator
from priml.baselines.long_range_arena.data import VOCAB, ListOps
from priml.baselines.long_range_arena.experiments import exp000, summarize
from priml.baselines.long_range_arena.scripts import lra_reference
from priml.baselines.long_range_arena.train_step import (
    ListOpsTrainStep,
    Metrics,
    RsqrtWarmup,
    metrics,
)
from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream
from priml.train.parallelism import NoParallel


if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Sequence
    from random import Random


UPSTREAM_URL: Final = "https://github.com/google-research/long-range-arena.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8"
"""Revision every comparison is against."""

SIZES: Final = {"small": lra_reference.SMALL, "full": lra_reference.FULL}
"""Their generator flags of each generation."""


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
    differs = (a != b) & ~(a.isnan() & b.isnan()) if a.is_floating_point() else a != b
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
    left, right = (_ordered(t.contiguous().view(kind)) for t in (theirs, ours))
    return int((left - right).abs().max())


def relative(theirs: Tensor, ours: Tensor) -> float:
    """Largest absolute difference over the largest magnitude of ``theirs``; 0 for two zeros.

    Scaled by the tensor's largest value, not elementwise, so an element
    near zero (a moment, a bias) does not report rounding as a large ratio.

    Args:
      theirs: The reference's tensor.
      ours: Ours, same shape.

    Returns:
      ratio: ``max|theirs - ours| / max|theirs|``, in float64.

    """
    a, b = theirs.double(), ours.double()
    scale = float(a.abs().max())
    gap = float((a - b).abs().max())
    return gap / scale if scale else gap


def name_map(layers: int) -> dict[str, tuple[str, bool]]:
    """Map our parameter names to their paths, and whether theirs is a kernel.

    Args:
      layers: Blocks in the stack.

    Returns:
      mapping: Our name to their ``/``-joined path under ``params``, and True
        where theirs is a kernel ``[in, ...out]`` whose transpose is our
        ``nn.Linear`` weight ``[out, in]``.

    """
    mapping = {
        "embed.weight": ("Embed_0/embedding", False),
        "cls": ("cls", False),
        "norm_out.weight": ("encoder_norm/scale", False),
        "norm_out.bias": ("encoder_norm/bias", False),
        "proj_hidden.weight": ("mlp/kernel", True),
        "proj_hidden.bias": ("mlp/bias", False),
        "proj_out.weight": ("logits/kernel", True),
        "proj_out.bias": ("logits/bias", False),
    }
    for i in range(layers):
        ours, theirs = f"blocks.{i}", f"encoderblock_{i}"
        for mine, other in (("norm1", "LayerNorm_0"), ("norm2", "LayerNorm_2")):
            mapping[f"{ours}.{mine}.weight"] = (f"{theirs}/{other}/scale", False)
            mapping[f"{ours}.{mine}.bias"] = (f"{theirs}/{other}/bias", False)
        for kind in ("query", "key", "value", "out"):
            path = f"{theirs}/MultiHeadDotProductAttention_1/{kind}/kernel"
            mapping[f"{ours}.attn.{kind}.weight"] = (path, True)
        for mine, other in (("proj_in", "Dense_0"), ("proj_out", "Dense_1")):
            mapping[f"{ours}.mlp.{mine}.weight"] = (
                f"{theirs}/MlpBlock_3/{other}/kernel",
                True,
            )
            mapping[f"{ours}.mlp.{mine}.bias"] = (
                f"{theirs}/MlpBlock_3/{other}/bias",
                False,
            )
    return mapping


def ours_from_theirs(theirs: Tensor, shape: torch.Size, kernel: bool) -> Tensor:
    """Their array in our layout: a kernel ``[in, ...out]`` flattened and transposed.

    Args:
      theirs: Their array.
      shape: Ours.
      kernel: Whether theirs is a kernel.

    Returns:
      ours: ``theirs`` with ``shape``.

    """
    if kernel:
        return theirs.reshape(shape[1], shape[0]).T.contiguous()
    return theirs.reshape(shape)


@contextmanager
def their_masks(masks: Sequence[Tensor]) -> Generator[list[Tensor]]:
    """Make every ``functional.dropout`` take their next mask, in their arithmetic.

    Flax's ``dropout`` is ``where(keep, x / keep_prob, 0)``; its attention
    dropout multiplies the weights by ``keep / keep_prob``. The weights are the
    one four-axis tensor dropped.

    Args:
      masks: Their keep masks, in the order their update draws them.

    Yields:
      left: The masks not yet taken.

    Raises:
      ValueError: When a dropout's shape is not its mask's.

    """
    left = list(masks)

    def dropout(
        x: Tensor,
        p: float = 0.5,
        training: bool = True,
        inplace: bool = False,
    ) -> Tensor:
        del inplace
        if not training or p == 0.0:
            return x
        keep = left.pop(0)
        if keep.shape != x.shape:
            raise ValueError(f"Their mask {tuple(keep.shape)} for {tuple(x.shape)}.")
        if x.dim() == 4:
            return x * (keep.to(x.dtype) / (1.0 - p))
        return torch.where(keep, x / (1.0 - p), torch.zeros_like(x))

    with mock.patch.object(functional, "dropout", dropout):
        yield left


class Record:
    """One saved measurement: a ``.npz`` of arrays, device axes kept."""

    def __init__(self, path: Path) -> None:
        self.arrays = cast(Mapping[str, np.ndarray], np.load(path))

    def tensor(self, key: str, *, replicated: bool = True) -> Tensor:
        """Return an array as a tensor, its leading device axis dropped when ``replicated``."""
        value = np.asarray(self.arrays[key])
        return torch.from_numpy(np.asarray(value[0] if replicated else value))


def prove_generator(out: Path, name: str, scratch: Path) -> list[str]:
    """Prove our generator writes their files byte for byte.

    Args:
      out: Where the reference saved its files.
      name: ``small`` or ``full``.
      scratch: Where ours are written.

    Returns:
      problems: Every difference found.

    """
    flags = SIZES[name]
    draws = CountedDraws(generator.seeded(lra_reference.GENERATOR_SEED))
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
    problems: list[str] = []
    for split, rows in splits.items():
        path = scratch / f"{name}_{split}.tsv"
        generator.write_tsv(path, rows)
        theirs = (out / f"generated_{name}" / f"basic_{split}.tsv").read_bytes()
        if path.read_bytes() != theirs:
            problems.append(f"{name} {split}: files differ")
    text = (out / f"generated_{name}" / "sites.json").read_text()
    sites = json_loads(text, dict[str, dict[str, int]])["sites"]
    their_counts = sorted(sites.values())
    our_counts = sorted(draws.counts.values())
    print(f"  {name}: draws per site theirs {sites} ours {dict(draws.counts)}")
    if their_counts != our_counts:
        problems.append(f"{name} draws: theirs {their_counts} ours {our_counts}")
    return problems


class CountedDraws:
    """A ``random.Random`` counting each draw by kind."""

    def __init__(self, rng: Random) -> None:
        self.rng = rng
        self.counts: Counter[str] = Counter()

    def random(self) -> float:
        """Draw as ``random``."""
        self.counts["random"] += 1
        return self.rng.random()

    def choice[T](self, seq: Sequence[T]) -> T:
        """Draw as ``choice``, counted by the sequence's length."""
        self.counts[f"choice{len(seq)}"] += 1
        return self.rng.choice(seq)

    def randint(self, a: int, b: int) -> int:
        """Draw as ``randint``."""
        self.counts["randint"] += 1
        return self.rng.randint(a, b)


def prove_data(out: Path, name: str) -> list[str]:
    """Prove every batch equal to their pipeline's, under identity shuffles.

    Args:
      out: Where the reference saved its records and files.
      name: ``small`` or ``full``.

    Returns:
      problems: Every difference found.

    """
    record = Record(out / f"pipeline_{name}.npz")
    tokens = cast(list[str], record.arrays["tokens"].tolist())
    max_length, batch_size = lra_reference.PIPELINES[name]
    config = ListOps.Config()
    config.working_dir = out / f"generated_{name}"
    config.vocab = tokens
    config.max_length = max_length
    config.batch_size = batch_size
    config.train_shuffles = []
    config.eval_shuffles = []
    data = ListOps(config.finalize())
    problems: list[str] = []
    if name == "full" and tuple(tokens) != VOCAB:
        problems.append(f"vocab: theirs {tokens} ours {list(VOCAB)}")
    if data.encoder.vocab_size != int(record.arrays["vocab_size"]):
        problems.append(f"vocab_size: theirs {record.arrays['vocab_size']}")
    for split in ("train", "val", "test"):
        sizes = record.tensor(f"{split}_sizes", replicated=False)
        if split == "train":
            loader = data.train_dataloader()
            batches = [b for _ in range(2) for b in loader][: len(sizes)]
        else:
            batches = list(data.eval_dataloader(split))
        ours = {
            "inputs": torch.cat([b["media"] for b in batches]).to(torch.uint8),
            "targets": torch.cat([b["label"] for b in batches]).to(torch.int32),
            "sizes": torch.tensor([len(b["media"]) for b in batches]),
        }
        for field_name, value in ours.items():
            found = compare(
                f"{name} {split} {field_name}",
                record.tensor(f"{split}_{field_name}", replicated=False),
                value,
            )
            if found is not None:
                problems.append(found)
    return problems


def prove_schedule(out: Path) -> list[str]:
    """Compare our rate with theirs at every recorded update.

    Args:
      out: Where the reference saved ``schedule.npy``.

    Returns:
      problems: Every difference found.

    """
    theirs = torch.from_numpy(np.load(out / "schedule.npy"))
    step = exp000().step
    schedule = step.lr_schedule
    assert isinstance(schedule, RsqrtWarmup.Config)
    adam = step.optimizer
    assert isinstance(adam, PartialConfig)
    initial = cast(float, adam.lr)
    rate = schedule.make()
    ours = torch.tensor(
        [rate.learning_rate(initial, step=s) for s in range(len(theirs))],
        dtype=torch.float32,
    )
    found = compare("rate", theirs, ours)
    return [] if found is None else [found]


def step_config(stage: str) -> ListOpsTrainStep.Config:
    """exp000's step at the size of a reference ``train`` stage, eager, on the CPU.

    Args:
      stage: ``train_smoke`` (``lra_reference.SMOKE``) or ``train_wide``
        (``lra_reference.WIDE``: exp000's widths, so only length and depth move).

    Returns:
      config: The step.

    """
    config = exp000().step.copy_tree()
    config.parallelism = NoParallel.Config(device="cpu")
    sizes = lra_reference.TRAIN_SIZES[stage]
    model = config.model
    model.max_seq_len = sizes["max_length"]
    model.num_layers = sizes["num_layers"]
    if stage == "train_smoke":
        model.channels_in = sizes["emb_dim"]
        model.heads = sizes["num_heads"]
        model.channels_head = sizes["qkv_dim"] // sizes["num_heads"]
        model.channels_hidden = sizes["mlp_dim"]
    return config


class ModelProofs:
    """The forward and update comparisons of one reference ``train`` stage."""

    def __init__(self, out: Path, stage: str) -> None:
        self.record = Record(out / f"{stage}.npz")
        self.config = step_config(stage)
        self.mapping = name_map(self.config.model.num_layers)
        keys = sorted(
            (k for k in self.record.arrays if k.startswith("mask")),
            key=lambda k: int(k[4:]),
        )
        self.masks = [self.record.tensor(k, replicated=False).bool() for k in keys]
        """Their keep masks of one train-mode call; every call draws the same."""

    def their_params(
        self,
        prefix: str,
        shapes: Mapping[str, torch.Size],
    ) -> dict[str, Tensor]:
        """Their parameters (or moments) by our names, in our layout.

        Args:
          prefix: Record key prefix of one parameter tree, e.g. ``init/params/``.
          shapes: Our shape of each parameter.

        Returns:
          params: Each of their tensors, as our parameter of the same name.

        """
        return {
            ours: ours_from_theirs(
                self.record.tensor(f"{prefix}{theirs}"),
                shapes[ours],
                kernel,
            )
            for ours, (theirs, kernel) in self.mapping.items()
        }

    def run(self) -> tuple[list[str], list[str], list[str]]:
        """Forward, five updates, and the evaluation after them, from their initial weights.

        Returns:
          exact: Differences in the step count, and masks left untaken or missing.
          measured: Differences in logits, rates, losses, parameters and moments.
          table: One line per update: theirs and our summed loss, and over
            every parameter and moment the count differing, the largest ULP
            distance, and the largest relative difference.

        """
        step = self.config.copy_tree().make()
        model = step.model
        shapes = {n: p.shape for n, p in model.named_parameters()}
        _copy(self.their_params("init/params/", shapes), model)
        exact: list[str] = []
        measured = self._forward(model, exact)
        table: list[str] = []
        for index in range(lra_reference.STEPS):
            batch = self._batch(f"update{index}/batch/")
            with their_masks(self.masks) as left:
                result = step.train_step(**batch)
            if left:
                exact.append(f"update {index}: {len(left)} of their masks untaken")
            exact += self._count(step, index)
            found, pairs = self._state(step, model, index, result)
            measured += found
            spans = [s for _, t, o in pairs if isinstance(s := ulps(t, o), int)]
            largest = max(relative(t, o) for _, t, o in pairs)
            theirs_loss, ours_loss = pairs[0][1], pairs[0][2]
            table.append(
                f"  update {index}: summed loss theirs {theirs_loss.item():.9g} "
                f"ours {ours_loss.item():.9g} ({ulps(theirs_loss, ours_loss)} ULP); "
                f"{len(found)} of {len(pairs)} tensors differ, "
                f"max {max(spans)} ULP, max relative {largest:.3g}",
            )
        measured += self._eval(step)
        return exact, measured, table

    def _forward(self, model: nn.Module, exact: list[str]) -> list[str]:
        """Logits on the first batch, in eval mode and in train mode with their masks."""
        media = self._batch("update0/batch/")["media"]
        problems: list[str] = []
        with torch.no_grad():
            model.eval()
            eval_logits = cast(Tensor, model(media))
            model.train()
            with their_masks(self.masks) as left:
                train_logits = cast(Tensor, model(media))
        if left:
            exact.append(f"forward: {len(left)} of their masks untaken")
        for mode, ours in (("eval", eval_logits), ("train", train_logits)):
            found = compare(
                f"forward {mode} logits",
                self.record.tensor(f"forward/{mode}"),
                ours,
            )
            if found is not None:
                problems.append(found)
        return problems

    def _batch(self, prefix: str) -> dict[str, Tensor]:
        return {
            "media": self.record.tensor(f"{prefix}inputs").long(),
            "label": self.record.tensor(f"{prefix}targets").long(),
        }

    def _count(self, step: ListOpsTrainStep, index: int) -> list[str]:
        """Compare the step count after update ``index``."""
        count = self.record.tensor(f"update{index}/step")
        found = compare(
            f"update {index} step",
            count,
            torch.tensor(step.global_step, dtype=count.dtype),
        )
        return [] if found is None else [found]

    def _state(
        self,
        step: ListOpsTrainStep,
        model: nn.Module,
        index: int,
        result: Mapping[str, object],
    ) -> tuple[list[str], list[tuple[str, Tensor, Tensor]]]:
        """Rate, metrics, parameters and Adam moments after update ``index``."""
        prefix = f"update{index}/"
        params = dict(model.named_parameters())
        shapes = {n: p.shape for n, p in params.items()}
        summed = cast(Mapping[str, Tensor], result["metrics"])
        pairs = [
            (
                f"{prefix}{key}",
                self.record.tensor(f"{prefix}metrics/{key}").to(summed[key].dtype),
                summed[key],
            )
            for key in ("loss", "accuracy", "denominator")
        ]
        rate = self.record.tensor(f"{prefix}metrics/learning_rate")
        group = step.optimizer.param_groups[0]
        pairs.append(
            (
                f"{prefix}rate",
                rate,
                torch.tensor(cast(float, group["lr"]), dtype=rate.dtype),
            ),
        )
        theirs_params = self.their_params(f"{prefix}params/params/", shapes)
        optimizer = step.optimizer
        assert isinstance(optimizer, torch.optim.AdamW)
        state = optimizer.state
        for name, parameter in params.items():
            pairs.append(
                (f"{prefix}{name}[param]", theirs_params[name], parameter.detach()),
            )
            theirs_path, kernel = self.mapping[name]
            moments = cast(dict[str, Tensor], state[parameter])
            for theirs_moment, ours_moment in (
                ("grad_ema", "exp_avg"),
                ("grad_sq_ema", "exp_avg_sq"),
            ):
                theirs_value = self.record.tensor(
                    f"{prefix}moments/params/{theirs_path}/{theirs_moment}",
                )
                pairs.append(
                    (
                        f"{prefix}{name}[{ours_moment}]",
                        ours_from_theirs(theirs_value, parameter.shape, kernel),
                        moments[ours_moment],
                    ),
                )
        problems = [
            found
            for label, value, ours in pairs
            if (found := compare(label, value, ours)) is not None
        ]
        return problems, pairs

    def _eval(self, step: ListOpsTrainStep) -> list[str]:
        """Their evaluation batches after the updates: each batch's summed metrics."""
        problems: list[str] = []
        index = 0
        while f"eval{index}/batch/inputs" in self.record.arrays:
            _, summed = step.eval_metrics(**self._batch(f"eval{index}/batch/"))
            for key in ("loss", "accuracy", "denominator"):
                found = compare(
                    f"eval{index} {key}",
                    self.record.tensor(f"eval{index}/metrics/{key}"),
                    summed[key],
                )
                if found is not None:
                    problems.append(found)
            index += 1
        return problems


def prove_metric(out: Path, name: str) -> tuple[list[str], list[str]]:
    """Prove the metric arithmetic: their counts from their logits, and their summary.

    Args:
      out: Where the reference saved ``metric_<name>.npz``.
      name: ``small`` or ``full``.

    Returns:
      exact: Differences in each batch's correct and one-hot counts, and in
        the summary of their own per-batch sums.
      measured: Differences in each batch's summed loss (their
        ``log_softmax``) and in the perplexity (their ``exp``).

    """
    record = Record(out / f"metric_{name}.npz")
    exact: list[str] = []
    measured: list[str] = []
    theirs_sums: list[Metrics] = []
    index = 0
    while f"logits{index}" in record.arrays:
        logits = record.tensor(f"logits{index}", replicated=False)
        label = record.tensor(f"targets{index}", replicated=False).long()
        ours = metrics(logits, label)
        sums: Metrics = {
            "loss": record.tensor(f"metrics{index}/loss"),
            "accuracy": record.tensor(f"metrics{index}/accuracy"),
            "denominator": record.tensor(f"metrics{index}/denominator"),
        }
        theirs_sums.append(sums)
        for key in ("accuracy", "denominator", "loss"):
            found = compare(f"batch {index} {key}", sums[key], ours[key])
            if found is not None:
                (measured if key == "loss" else exact).append(found)
        index += 1
    summary = summarize(theirs_sums)
    for key in ("loss", "accuracy", "perplexity"):
        theirs = record.tensor(f"summary/{key}", replicated=False)
        found = compare(
            f"summary {key}",
            theirs,
            torch.tensor(summary[key], dtype=theirs.dtype),
        )
        if found is not None:
            (measured if key == "perplexity" else exact).append(found)
    print(f"  {name}: {index} batches; summary {summary}")
    return exact, measured


def main() -> int:
    """Run the reference stages, then every proof.

    Returns:
      result: Exit code, 0 when every exact proof is bit-identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    root = clone_upstream(flags.clone, url=UPSTREAM_URL, commit=UPSTREAM_COMMIT)
    if not flags.reuse:
        for stage in lra_reference.STAGES:
            run_reference(flags.python, root, flags.out, stage)
    print(f"reference {root} @ {UPSTREAM_COMMIT}; saved {flags.out}")
    torch.set_num_threads(1)
    failures = 0
    with tempfile.TemporaryDirectory(prefix="lra-parity-") as scratch:
        for title, exact, measured in _proofs(flags, Path(scratch)):
            failures += len(exact)
            verdict = f"{len(exact)} DIFFERENCE(S)" if exact else "BIT-IDENTICAL"
            print(f"[{title}] {verdict}")
            for line in exact:
                print(f"    {line}")
            if measured:
                print(
                    f"[{title}] MEASURED, NOT BIT-IDENTICAL: {len(measured)} tensor(s)",
                )
                for line in measured:
                    print(f"    {line}")
    return 1 if failures else 0


def run_reference(python: Path, clone: Path, out: Path, stage: str) -> None:
    """Run one ``lra_reference`` stage under their interpreter, on the CPU.

    Args:
      python: The reference environment's interpreter.
      clone: The pinned checkout, put on its ``PYTHONPATH``.
      out: Where the measurements are saved; made if absent.
      stage: The stage.

    """
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [str(python), lra_reference.__file__, str(clone), str(out), stage],
        env={
            **os.environ,
            "PYTHONPATH": str(clone),
            # Bytecode written into the clone would leave it dirty for the next check.
            "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "TF_CPP_MIN_LOG_LEVEL": "2",
        },
        cwd=clone,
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
        default=Path("/opt/scratch/caches/reference/long-range-arena"),
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/opt/scratch/caches/reference/long-range-arena-venv/bin/python"),
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "/opt/scratch/artifacts/priml_baselines/long_range_arena/reference",
        ),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against measurements already under --out.",
    )


def _ordered(bits: Tensor) -> Tensor:
    """Map float bit patterns to int64s that increase with the float's value."""
    wide = bits.to(torch.int64)
    return torch.where(wide < 0, torch.iinfo(bits.dtype).min - wide, wide)


def _copy(theirs: Mapping[str, Tensor], model: nn.Module) -> None:
    """Write their parameters, already in our layout, into ours by name."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in theirs.items():
            params[name].copy_(value)


def _proofs(flags: Flags, scratch: Path) -> Iterator[tuple[str, list[str], list[str]]]:
    """Yield each proof's title, exact differences, and measured differences."""
    for name in ("small", "full"):
        yield f"GENERATOR {name}", prove_generator(flags.out, name, scratch), []
        yield f"DATA {name}", prove_data(flags.out, name), []
        exact, measured = prove_metric(flags.out, name)
        yield f"METRIC {name}", exact, measured
    yield "SCHEDULE", [], prove_schedule(flags.out)
    for stage in lra_reference.TRAIN_STAGES:
        exact, measured, table = ModelProofs(flags.out, stage).run()
        print("\n".join(table))
        yield f"MODEL {stage}", exact, measured


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
