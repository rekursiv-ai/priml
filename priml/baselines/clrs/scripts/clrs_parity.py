#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove the CLRS-30 port bit-identical to google-deepmind/clrs at the pinned commit.

Runs ``clrs_reference.py`` under the reference's own interpreter (``--python``,
an isolated environment beside the clone ``--clone``), reads what it saved
under ``--out``, runs our side the same way, and compares every array with
exact equality, reporting each mismatch: component, field, count, first
differing element, and the largest distance in ULPs.

DATA, per algorithm, twice: with NumPy's generator (``production``) and with
both sides' ``RandomState`` replaced by ``PinnedRandomState``
(``pinned``). Their ``examples/run.py`` ``main`` runs unmodified with a
recording model; every batch it draws -- the model's dummy validation batch,
each training batch, each validation and test batch -- is compared with the
batch our :class:`~priml.baselines.clrs.data.Clrs` serves at the same
point: names, locations, types, dtypes, shapes, and bits. The pinned runs'
draws are counted at each call site on both sides.

TIES: every algorithm on ``algorithms/tie_inputs.py``'s inputs -- keys,
weights, and points from a few integers, so that ties, zero sums, and
collinear points occur -- comparing every probe and every argument after the
call.

MODEL: their eager JAX from their initial weights, copied into ours, on their
batches: the forward, the gradient, five updates, and ``evaluate`` on their
predictions, at their width and depth with batches of 4.

A saved reference record under ``--out`` is valid only on the host that made
it: their float32 kernels round differently on another CPU. After a hardware
change, pass ``--rerun`` so the reference is measured again before comparing.

Examples:
  clrs_parity.py data
  clrs_parity.py data --algorithms bfs dfs
  clrs_parity.py ties

'''
# fmt: on

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast, override
from unittest import mock

import argparse
import contextlib
import os
import subprocess

from numpy.lib.npyio import NpzFile
from treekle import json_loads

import numpy as np
import torch

from priml.baselines.clrs.algorithms.tie_inputs import tie_inputs
from priml.baselines.clrs.data import TASKS, Clrs, processed_spec
from priml.baselines.clrs.evaluation import evaluate
from priml.baselines.clrs.model import Pgn, Probe, probe
from priml.baselines.clrs.net import ClrsNet
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.samplers import ALGORITHMS
from priml.baselines.clrs.scripts import clrs_reference
from priml.baselines.clrs.scripts.clrs_reference import PinnedRandomState
from priml.baselines.clrs.specs import CATEGORIES, CLRS_30_ALGS, Location, Type
from priml.baselines.clrs.train_step import ClrsTrainStep


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from priml.baselines.clrs.samplers import Features, Feedback


UPSTREAM_COMMIT: Final = "67148904783a33e10183ec84de908c706031524f"
"""Revision every comparison is against."""

MODES: Final = ("production", "pinned")
"""The data proof's two generators."""

TIE_SEEDS: Final = 8
"""Tie-laden inputs per algorithm in the ties proof."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Mismatch:
    """One array that differs."""

    component: str
    field: str
    detail: str

    @override
    def __str__(self) -> str:
        return f"[{self.component}] {self.field}: {self.detail}"


def compare(theirs: np.ndarray, ours: np.ndarray) -> str | None:
    """Describe how two arrays differ, or ``None`` when their dtypes, shapes, and bits match.

    Args:
      theirs: The reference's array.
      ours: Ours.

    Returns:
      detail: The dtype or shape mismatch, or the differing element count, the
        first differing index and both values, and the largest ULP distance.

    """
    if theirs.dtype != ours.dtype:
        return f"dtype {theirs.dtype} vs {ours.dtype}"
    if theirs.shape != ours.shape:
        return f"shape {theirs.shape} vs {ours.shape}"
    a = np.ascontiguousarray(theirs).reshape(-1)
    b = np.ascontiguousarray(ours).reshape(-1)
    differ = np.not_equal(
        a.view(np.uint8).reshape(a.size, -1),
        b.view(np.uint8).reshape(b.size, -1),
    )
    rows = np.flatnonzero(np.any(differ, axis=1))
    if not rows.size:
        return None
    first = rows.item(0)
    index = np.unravel_index(first, theirs.shape)
    return (
        f"{rows.size} of {a.size} differ; first at {tuple(int(i) for i in index)}: "
        f"{a[first]!r} vs {b[first]!r}; max ULP {max_ulp(a[rows], b[rows])}"
    )


def max_ulp(a: np.ndarray, b: np.ndarray) -> int | str:
    """Return the largest distance in representable steps, or ``n/a`` for integers.

    Args:
      a: The reference's values.
      b: Ours, the same shape and dtype.

    Returns:
      ulp: The largest count of floats between paired values, or ``n/a``.

    """
    kind = {np.dtype(np.float64): np.int64, np.dtype(np.float32): np.int32}.get(a.dtype)
    if kind is None:
        return "n/a"
    floor = np.iinfo(kind).min
    left = [floor - x if x < 0 else x for x in cast(list[int], a.view(kind).tolist())]
    right = [floor - x if x < 0 else x for x in cast(list[int], b.view(kind).tolist())]
    return max(abs(x - y) for x, y in zip(left, right, strict=True))


def compare_records(
    component: str,
    theirs: Mapping[str, np.ndarray],
    ours: Mapping[str, np.ndarray],
) -> list[Mismatch]:
    """Compare two records key by key; a key on one side only is a mismatch.

    Args:
      component: Reported with each mismatch.
      theirs: The reference's arrays by key.
      ours: Ours.

    Returns:
      mismatches: Every difference.

    """
    found = [
        Mismatch(component=component, field=key, detail="only theirs")
        for key in theirs.keys() - ours.keys()
    ]
    found += [
        Mismatch(component=component, field=key, detail="only ours")
        for key in ours.keys() - theirs.keys()
    ]
    for key in sorted(theirs.keys() & ours.keys()):
        detail = compare(theirs[key], ours[key])
        if detail is not None:
            found.append(Mismatch(component=component, field=key, detail=detail))
    return sorted(found, key=lambda m: m.field)


def our_events(
    config: Clrs.Config,
    *,
    train_steps: int,
    eval_every: int,
) -> dict[str, np.ndarray]:
    """Draw our batches in the order their ``run.py`` ``main`` draws its own.

    The dummy validation batch the model is built on; each step's training
    batch; at steps ``0, eval_every, ...`` a validation pass; after training
    the test pass. A pass reads batches until it has read its sample count,
    recording each batch's features and then all of its outputs, joined.

    Args:
      config: Our data, as :func:`data_config` builds it.
      train_steps: Steps taken.
      eval_every: Steps between validation passes.

    Returns:
      record: Every batch, keyed as ``clrs_reference`` keys its record.

    """
    data = Clrs(config.copy_tree().finalize())
    events: list[tuple[str, dict[str, np.ndarray]]] = [
        ("dummy", _feedback_record(data.dummy_batch)),
    ]
    next_eval = 0
    for step in range(train_steps):
        events.append(("train", _feedback_record(data.next_train())))
        if step >= next_eval:
            events += _pass(data.eval_dataloader("val"))
            next_eval += eval_every
    events += _pass(data.eval_dataloader("test"))
    return {
        f"{index:03d}|{kind}|{key}": value
        for index, (kind, arrays) in enumerate(events)
        for key, value in arrays.items()
    }


def data_config(algorithm: str, dataset_path: Path, validation: str) -> Clrs.Config:
    """Return our data as their ``main`` builds theirs for ``algorithm``.

    Args:
      algorithm: The task.
      dataset_path: Directory of the staged test sets.
      validation: ``main`` validates at the longest training length, as
        ``main`` does; ``create_samplers`` at that function's own choice
        (5/4 of it for string matchers).

    Returns:
      config: run.py's defaults for ``algorithm``.

    """
    config = Clrs.Config()
    config.task = TASKS[algorithm]
    config.working_dir = dataset_path
    if validation != "main" and config.task.haystack:
        config.val_length = config.val_length * 5 // 4
    return config


def prove_data(
    config: Clrs.Config,
    mode: str,
    flags: Flags,
    validation: str = "main",
) -> list[Mismatch]:
    """Compare every batch both sides draw for ``config``'s task under ``mode``.

    Where their run raises, ours must raise the same error, and in pinned
    mode after the same draws.

    Args:
      config: Our data, as :func:`data_config` builds it.
      mode: ``production`` or ``pinned``.
      flags: The comparison's settings.
      validation: Theirs: ``main`` or ``create_samplers`` (:func:`data_config`).

    Returns:
      mismatches: Every difference, and in pinned mode each method whose
        draw count differs.

    """
    algorithm = config.task.name
    out = flags.out / "data" / mode / validation
    out.mkdir(parents=True, exist_ok=True)
    label = f"A {algorithm} {mode} {validation}"
    error = out / f"{algorithm}.error"
    if flags.rerun or not ((out / f"{algorithm}.npz").exists() or error.exists()):
        error.unlink(missing_ok=True)
        message = run_reference(
            flags,
            "data",
            mode,
            algorithm,
            str(out),
            str(flags.dataset_path),
            validation,
        )
        if message:
            error.write_text(message)
    with _pinned(enabled=mode == "pinned"):
        try:
            ours = our_events(
                config,
                train_steps=clrs_reference.TRAIN_STEPS,
                eval_every=clrs_reference.EVAL_EVERY,
            )
        except (ValueError, IndexError) as raised:
            ours = {"error": np.array(f"{type(raised).__name__}: {raised}")}
    if error.exists():
        theirs = {"error": np.array(error.read_text())}
    else:
        path = out / f"{algorithm}.npz"
        with cast(NpzFile, np.load(path)) as archive:
            theirs = {key: archive[key] for key in archive.files}
    found = compare_records(label, theirs, ours)
    if mode == "pinned":
        sites = json_loads(
            (out / f"{algorithm}.sites.json").read_text(),
            dict[str, int],
        )
        found += compare_draws(label, sites, dict(PinnedRandomState.sites))
    elements = sum(v.size for v in theirs.values())
    print(f"  {label}: {len(theirs)} arrays, {elements} elements, {len(found)} differ")
    if "error" in theirs:
        print(f"    both raise: {theirs['error']}")
    return found


def prove_ties(flags: Flags) -> list[Mismatch]:
    """Compare every probe of every algorithm, and its arguments after, on tie-laden inputs.

    ``run.py``'s continuous draws never tie, so the data proof leaves each
    tie-break unexamined; ``tie_inputs`` draws keys, weights, and points from
    a few integers instead.

    Args:
      flags: The comparison's settings.

    Returns:
      mismatches: Every array that differs.

    """
    out = flags.out / "ties"
    out.mkdir(parents=True, exist_ok=True)
    message = run_reference(flags, "ties", str(out), str(TIE_SEEDS), *flags.algorithms)
    if message:
        raise RuntimeError(f"Their tie run failed: {message}")
    with cast(NpzFile, np.load(out / "ties.npz")) as archive:
        theirs = {key: archive[key] for key in archive.files}
    ours: dict[str, np.ndarray] = {}
    for name in flags.algorithms:
        for seed in range(TIE_SEEDS):
            args = tie_inputs(name, seed)
            stages = ALGORITHMS[name][0](*args).split_stages()
            for stage, points in zip(
                ("inputs", "outputs", "hints"),
                stages,
                strict=True,
            ):
                ours |= {
                    f"{name}|{seed}/{key}": value
                    for key, value in _points(stage, points).items()
                }
            for index, arg in enumerate(args):
                ours[f"{name}|{seed}/args|{index}"] = np.asarray(arg)
    found = compare_records("TIES", theirs, ours)
    elements = sum(v.size for v in theirs.values())
    print(f"  TIES: {len(theirs)} arrays, {elements} elements, {len(found)} differ")
    return found


def compare_draws(
    label: str,
    theirs: Mapping[str, int],
    ours: Mapping[str, int],
) -> list[Mismatch]:
    """Compare pinned draw counts per method; both sides' sites are their own files.

    Args:
      label: Reported with each mismatch.
      theirs: Their draws per ``method file:line``.
      ours: Ours.

    Returns:
      mismatches: Each method whose total count differs.

    """
    totals = [Counter[str](), Counter[str]()]
    for counter, sites in zip(totals, (theirs, ours), strict=True):
        for site, count in sites.items():
            counter[site.split(" ")[0]] += count
    return [
        Mismatch(
            component=label,
            field=f"draws {method}",
            detail=f"{totals[0][method]} vs {totals[1][method]}",
        )
        for method in sorted(totals[0].keys() | totals[1].keys())
        if totals[0][method] != totals[1][method]
    ]


@dataclass(slots=True, kw_only=True)
class ModelReport:
    """A model proof's findings: exact components' mismatches, and float rows."""

    exact: list[Mismatch]
    """Mismatches of the components that must be exact: pinned init, the metric."""

    rows: list[str]
    """Each float component's comparison: count differing and max ULP."""


def prove_model(algorithm: str, flags: Flags) -> ModelReport:
    """Compare their model's forward, gradient, five updates, and scores with ours.

    Their code runs eagerly (``JAX_DISABLE_JIT=1``); their initial weights are
    copied into ours. Every ``jax.random`` uniform and bernoulli draw is
    pinned to 0.5 on their side (``clrs_reference._Pins``) and every
    ``torch.rand`` draw on ours.

    Args:
      algorithm: The task.
      flags: The comparison's settings.

    Returns:
      report: EVAL (``evaluate`` on their predictions) as exact mismatches;
        the forward, the gradient, and each update as rows.

    """
    out = flags.out / "model"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"model_{algorithm}.npz"
    arguments = ("model", algorithm, str(out), str(flags.dataset_path))
    if flags.rerun or not path.exists():
        message = run_reference(flags, *arguments)
        # JAX cannot run an empty hint scan eagerly (a batch of one hint step).
        if "zero-length scan" in message:
            message = run_reference(flags, *arguments, eager=False)
        if message:
            raise RuntimeError(f"Their model run failed: {message}")
    with cast(NpzFile, np.load(path)) as archive:
        theirs = {key: archive[key] for key in archive.files}
    label = f"{algorithm} (jit)" if bool(theirs.get("jit", False)) else algorithm
    with mock.patch.object(torch, "rand", _half):
        return model_report(_our_step(algorithm), theirs, label)


def run_reference(flags: Flags, *arguments: str, eager: bool = True) -> str:
    """Run ``clrs_reference.py`` under their interpreter, on the CPU, single-threaded.

    Args:
      flags: The comparison's settings.
      *arguments: The runner's command and its arguments.
      eager: Run their JAX with every jit disabled.

    Returns:
      error: The exception their code raised, ``Type: message``, or empty.

    """
    environment = os.environ | {
        "PYTHONPATH": str(flags.clone),
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
        "JAX_DISABLE_JIT": "1" if eager else "0",
        "JAX_TRACEBACK_FILTERING": "off",
    }
    done = subprocess.run(  # noqa: S603 -- Fixed arguments: their interpreter and our runner.
        [str(flags.python), "-P", clrs_reference.__file__, *arguments],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode == 0:
        return ""
    lines = [line for line in done.stderr.splitlines() if line.strip()]
    return lines[-1] if lines else f"exit {done.returncode}"


def main() -> int:
    """Run the proofs named on the command line.

    Returns:
      result: 0 when every array is identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    print(f"reference {flags.clone} @ {UPSTREAM_COMMIT}")
    if flags.proof == "model":
        failures = 0
        for algorithm in flags.algorithms:
            report = prove_model(algorithm, flags)
            for row in report.rows:
                print(f"  {row}")
            verdict = (
                f"{len(report.exact)} MISMATCH(ES)" if report.exact else "BIT-IDENTICAL"
            )
            print(f"[EVAL {algorithm}] {verdict}")
            for mismatch in report.exact:
                print(f"    {mismatch}")
            failures += len(report.exact)
        return 1 if failures else 0
    if flags.proof == "ties":
        found = prove_ties(flags)
        print(f"[TIES] {f'{len(found)} MISMATCH(ES)' if found else 'BIT-IDENTICAL'}")
        for mismatch in found:
            print(f"    {mismatch}")
        return 1 if found else 0
    found: list[Mismatch] = []
    for algorithm in flags.algorithms:
        validations = ["main"] + (["create_samplers"] * TASKS[algorithm].haystack)
        for mode in MODES:
            for validation in validations:
                config = data_config(algorithm, flags.dataset_path, validation)
                found += prove_data(config, mode, flags, validation)
    verdict = f"{len(found)} MISMATCH(ES)" if found else "BIT-IDENTICAL"
    print(f"[DATA] {verdict}")
    for mismatch in found:
        print(f"    {mismatch}")
    return 1 if found else 0


class Flags(Protocol):
    """Parsed command-line flags."""

    proof: str
    algorithms: list[str]
    clone: Path
    python: Path
    out: Path
    dataset_path: Path
    rerun: bool


def model_report(
    step: ClrsTrainStep,
    theirs: Mapping[str, np.ndarray],
    label: str,
) -> ModelReport:
    """Run our side of :func:`prove_model` against their record.

    Args:
      step: Our step, built as theirs is; its parameters are overwritten.
      theirs: Their record (``clrs_reference.model``).
      label: Names the comparison in every row.

    Returns:
      report: The scores' mismatches and the float rows.

    """
    model = cast(ClrsNet, step.model)
    names = haiku_names(model)
    params = dict(model.named_parameters())
    rows: list[str] = []
    _load(params, names, theirs, "init")
    batch = _batch(theirs, "batch/0")
    outputs, hint_preds = model(
        cast(tuple[Probe, ...], batch["inputs"]),
        cast(tuple[Probe, ...], batch["hints"]),
        cast(torch.Tensor, batch["lengths"]),
        repred=False,
    )
    ours = {f"output/{k}": v.detach().numpy() for k, v in outputs.items()}
    for index, preds in enumerate(hint_preds):
        ours |= {f"hint/{index}/{k}": v.detach().numpy() for k, v in preds.items()}
    rows += _rows(f"forward {label}", _strip(theirs, "forward/"), ours)
    loss, _ = step.loss_and_outputs(batch)
    loss.backward()
    # A parameter the loss never reaches has no gradient here; JAX's is zero.
    grads = {
        names[n]: _haiku_layout(n, torch.zeros_like(p) if p.grad is None else p.grad)
        for n, p in params.items()
    }
    rows += _rows(
        f"loss {label}",
        {"loss": theirs["grad/loss"]},
        {"loss": loss.detach().numpy()},
    )
    rows += _rows(f"grad {label}", _strip(theirs, "grad/"), grads)
    step.optimizer.zero_grad(set_to_none=True)
    for index in range(5):
        result = step.train_step(**_batch(theirs, f"batch/{index}"))
        rows += _rows(
            f"step {index + 1} loss {label}",
            {"loss": theirs[f"step/{index}/loss"]},
            {"loss": result["loss"].reshape(()).numpy()},
        )
        mine = {names[n]: _haiku_layout(n, p.detach()) for n, p in params.items()}
        rows += _rows(
            f"step {index + 1} params {label}",
            _strip(theirs, f"step/{index}/"),
            mine,
        )
    return ModelReport(exact=_prove_scores(label, theirs), rows=rows)


def haiku_names(net: ClrsNet) -> dict[str, str]:
    """Map each of ``net``'s parameters to the name Haiku gives it, ``module/param``.

    Haiku names a module when it is built: encoders and decoders
    ``net/~_construct_encoders_decoders/algo_0_<probe>_{enc,dec}_linear[_k]``;
    the processor's linears ``linear``, ``linear_1``, ... in the order
    ``PGN.__call__`` builds them (``m_1, m_2, m_e, m_g, o1, o2``, the triplet
    linears, ``o3``, the gates), its MLP ``mlp/~/linear_k``, its norm
    ``layer_norm``. A linear's ``weight`` and ``bias`` are Haiku's ``w`` and
    ``b``; the norm's are ``scale`` and ``offset``.

    Args:
      net: The network.

    Returns:
      names: Our parameter name to Haiku's.

    """
    prefix = "net/~_construct_encoders_decoders/algo_0_"
    modules: dict[str, str] = {}
    for attribute, kind, layers in (
        ("encoders", "enc", net.encoder_layers),
        ("decoders", "dec", net.decoder_layers),
    ):
        for name, linears in layers.items():
            for k in range(len(linears)):
                suffix = f"_{k}" if k else ""
                modules[f"{attribute}.{name}.{k}"] = (
                    f"{prefix}{name}_{kind}_linear{suffix}"
                )
    processor = "net/mpnn_aggr_clrs_processor"
    order = ["m_1", "m_2", "m_e", "m_g", "o1", "o2"]
    if isinstance(net.processor, Pgn):
        if net.processor.triplets is not None:
            order += [f"triplets.{i}" for i in range(7)] + ["o3"]
        if net.processor.gates is not None:
            order += [f"gates.{i}" for i in range(3)]
        for index, module in enumerate(order):
            modules[f"processor.{module}"] = (
                f"{processor}/linear{f'_{index}' if index else ''}"
            )
        for i in range(2):
            modules[f"processor.mlp.{i}"] = f"{processor}/mlp/~/linear_{i}"
        modules["processor.ln"] = f"{processor}/layer_norm"
    names: dict[str, str] = {}
    for name, _ in net.named_parameters():
        module, param = name.rsplit(".", 1)
        haiku = modules[module]
        if haiku.endswith("layer_norm"):
            names[name] = f"{haiku}/{'scale' if param == 'weight' else 'offset'}"
        else:
            names[name] = f"{haiku}/{'w' if param == 'weight' else 'b'}"
    return names


def _haiku_layout(name: str, tensor: torch.Tensor) -> np.ndarray:
    """Return a parameter as Haiku holds it: a linear's ``weight`` transposed to ``[in, out]``."""
    return (
        tensor.T if name.endswith("weight") and tensor.dim() == 2 else tensor
    ).numpy()


def _our_step(algorithm: str) -> ClrsTrainStep:
    """Build our step for ``algorithm`` as exp000 builds it, on the CPU."""
    data = Clrs.Config()
    data.task = TASKS[algorithm]
    config = ClrsTrainStep.Config()
    config.model.spec = processed_spec(data)
    config.model.categories = CATEGORIES.get(algorithm, {})
    return config.make()


def _prove_scores(label: str, theirs: Mapping[str, np.ndarray]) -> list[Mismatch]:
    """Score their joined validation predictions with our ``evaluate``; compare each score."""
    outputs = _saved_points(theirs, "eval/batch/0/outputs|")
    later = _saved_points(theirs, "eval/batch/1/outputs|")
    joined = tuple(
        replace(a, data=np.concatenate([a.data, b.data]))
        for a, b in zip(outputs, later, strict=True)
    )
    preds = {p.name: p for p in _saved_points(theirs, "eval/pred/")}
    scores = evaluate(joined, preds)
    mine = {f"score/{k}": np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    return compare_records(
        f"C eval {label}",
        _strip(theirs, "eval/score/", "score/"),
        mine,
    )


def _saved_points(record: Mapping[str, np.ndarray], prefix: str) -> list[DataPoint]:
    """Return the ``DataPoint``s saved under ``prefix``, in their saved order."""
    points: list[DataPoint] = []
    for key in sorted(k for k in record if k.startswith(prefix)):
        *_, name, location, type_ = key.split("|")
        name = name.removeprefix(prefix)
        points.append(
            DataPoint(
                name=name,
                location=Location(location),
                type_=Type(type_),
                data=record[key],
            ),
        )
    return points


def _batch(record: Mapping[str, np.ndarray], prefix: str) -> dict[str, object]:
    """Return their saved batch as our step's input: probes, lengths, outputs."""
    batch: dict[str, object] = {}
    for group in ("inputs", "hints", "outputs"):
        batch[group] = tuple(
            probe(point) for point in _saved_points(record, f"{prefix}/{group}|")
        )
    batch["lengths"] = torch.from_numpy(record[f"{prefix}/lengths"])
    return batch


def _load(
    params: Mapping[str, torch.Tensor],
    names: Mapping[str, str],
    record: Mapping[str, np.ndarray],
    prefix: str,
) -> None:
    """Copy their parameters under ``prefix`` into ours by Haiku name, ``w`` transposed."""
    with torch.no_grad():
        for ours, haiku in names.items():
            value = torch.from_numpy(record[f"{prefix}/{haiku}"])
            params[ours].copy_(value.T if haiku.endswith("/w") else value)


def _strip(
    record: Mapping[str, np.ndarray],
    prefix: str,
    replacement: str = "",
) -> dict[str, np.ndarray]:
    """Return the entries under ``prefix``; a loss saved beside parameters is left out."""
    return {
        replacement + key.removeprefix(prefix): value
        for key, value in record.items()
        if key.startswith(prefix) and key != f"{prefix}loss"
    }


def _rows(
    component: str,
    theirs: Mapping[str, np.ndarray],
    ours: Mapping[str, np.ndarray],
) -> list[str]:
    """One line: arrays and elements compared, how many differ, and the largest ULP."""
    keys = sorted(theirs.keys() & ours.keys())
    missing = sorted(theirs.keys() ^ ours.keys())
    elements = sum(theirs[k].size for k in keys)
    differing = 0
    worst = 0
    relative = 0.0
    own = (0.0, "")
    scale = max([_max_abs(theirs[k]) for k in keys if theirs[k].size] + [1e-300])
    for key in keys:
        a = np.ascontiguousarray(theirs[key]).reshape(-1)
        b = np.ascontiguousarray(ours[key].astype(theirs[key].dtype)).reshape(-1)
        rows = np.any(
            np.not_equal(
                a.view(np.uint8).reshape(a.size, -1),
                b.view(np.uint8).reshape(b.size, -1),
            ),
            axis=1,
        )
        differing += np.count_nonzero(rows)
        if np.any(rows):
            ulp = max_ulp(a[rows], b[rows])
            worst = max(worst, ulp if isinstance(ulp, int) else 0)
            diff = _max_abs(np.subtract(a[rows], b[rows]))
            relative = max(relative, diff / scale)
            own = max(own, (diff / max(_max_abs(a), 1e-300), key))
    tail = f"; unmatched keys {missing[:3]}" if missing else ""
    return [
        (
            f"{component}: {len(keys)} arrays, {elements} elements, {differing} differ, "
            f"max {worst} ULP, max |diff| / max |ref| {relative:.2e}; "
            f"worst array {own[1] or '-'} at {own[0]:.2e} of its own scale{tail}"
        ),
    ]


def _half(*size: int | tuple[int, ...], **kwargs: object) -> torch.Tensor:
    """``torch.rand``'s pinned draw: 0.5 of the asked shape, as one tuple or sizes."""
    del kwargs
    first = size[0]
    shape = first if isinstance(first, tuple) else tuple(cast(tuple[int, ...], size))
    return torch.full(shape, 0.5)


def _max_abs(a: np.ndarray) -> float:
    """Return the largest magnitude in ``a``, as a float64."""
    return np.abs(a).astype(np.float64).max().item()


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "proof",
        choices=("data", "ties", "model"),
        help="The proof to run.",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=list(CLRS_30_ALGS),
        help="Algorithms compared; all thirty by default.",
    )
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/caches/reference/clrs"),
        help="The pinned clone of google-deepmind/clrs.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/opt/scratch/caches/reference/clrs-venv/bin/python"),
        help="The reference's interpreter.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/priml_baselines/clrs"),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        default=Path("/opt/scratch/datasets/clrs"),
        help="Their dataset_path and our staged test sets.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Rerun the reference even where its measurements exist.",
    )


def _pinned(*, enabled: bool) -> contextlib.AbstractContextManager[object]:
    """Replace NumPy's ``RandomState`` with :class:`PinnedRandomState` while enabled."""
    PinnedRandomState.sites.clear()
    if enabled:
        return mock.patch.object(np.random, "RandomState", PinnedRandomState)
    return contextlib.nullcontext()


def _pass(batches: Iterator[Feedback]) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Record each batch's features, then all its outputs joined, as ``collect_and_eval`` reads them."""
    events: list[tuple[str, dict[str, np.ndarray]]] = []
    outputs: list[tuple[DataPoint, ...]] = []
    for feedback in batches:
        events.append(("predict", _features_record(feedback.features)))
        outputs.append(feedback.outputs)
    joined = tuple(_joined(points) for points in zip(*outputs, strict=True))
    events.append(("evaluate", _points("outputs", joined)))
    return events


def _joined(points: tuple[DataPoint, ...]) -> DataPoint:
    first = points[0]
    return type(first)(
        name=first.name,
        location=first.location,
        type_=first.type_,
        data=np.concatenate([p.data for p in points], axis=0),
    )


def _feedback_record(feedback: Feedback) -> dict[str, np.ndarray]:
    return _features_record(feedback.features) | _points("outputs", feedback.outputs)


def _features_record(features: Features) -> dict[str, np.ndarray]:
    record = _points("inputs", features.inputs) | _points("hints", features.hints)
    record["lengths"] = np.asarray(features.lengths)
    return record


def _points(group: str, points: Sequence[DataPoint]) -> dict[str, np.ndarray]:
    return {
        f"{group}|{i:02d}|{dp.name}|{dp.location}|{dp.type_}": np.asarray(dp.data)
        for i, dp in enumerate(points)
    }


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
