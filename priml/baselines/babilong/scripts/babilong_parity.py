#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove the BABILong port identical to booydar/babilong at the pinned commit.

Runs their code unmodified, in their own environment, through
``babilong_reference.py`` (``--python`` is that environment's interpreter,
``--clone`` the pinned checkout), which saves what it measured under
``--out``; then runs ours on the same staged inputs and compares every value
exactly. Proofs:

1. PG19: the test books, in their loader's order, every text.
2. BABI: every ``TaskDataset`` sample of every task's training and test
   file, at every ``max_n_facts`` the generator uses, and their ``len``.
3. GENERATION: ``create_tasks.py`` per task and length, every draw pinned:
   each sample's facts, question, answer, references, background sentences'
   ids, fact positions, input, question, and target ids, and each written
   record (``input``, ``question``, ``target``); the draws (call, generator,
   population, count), their seeds, and each sentence split's input length.
   ``native`` repeats the short lengths from seeded NumPy generators.
4. VARIANTS: their classes on the paths ``create_tasks.py`` leaves off
   (books in order, sentence bounds, a fact window, a window too narrow,
   a list of sizes).
5. SCORES: every published prediction file (``RMT-team/babilong_evals`` and
   the repository's ``babilong_evals``): each row's target, output, and
   question as read and its match; each file's accuracy; each model's table.
6. PROMPTS: every staged hosted sample loaded and formatted with every part
   and with none.

Then one CONSISTENCY check, not a parity proof: how many hosted samples have
a bAbI sample, in the test split and in the training split, of their question
and target whose facts appear, in order, in their input.

Their sentence splitter, NLTK's ``PunktSentenceTokenizer``, runs on their
side; ours replays the spans it returned, checking that each input it is
given has the length theirs was given. Each mismatch is printed with its
task, field, count, and first example.

A saved reference is proof only on the host that made it: the table
averages are floats, and another CPU may round them differently. With
``--reuse``, compare against measurements this host saved.

Examples:
  babilong_parity.py
  babilong_parity.py --reuse

'''
# fmt: on

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast
from unittest import mock

import argparse
import os
import subprocess

from treekle import json_loads

from priml.baselines.babilong.babi import BabiSample, BabiTask
from priml.baselines.babilong.data import (
    LENGTHS,
    TASK_FILES,
    babi_path,
    hosted_records,
    hosted_tasks,
    pg19_books,
)
from priml.baselines.babilong.generation import (
    Injected,
    MixedSizes,
    NoiseInjector,
    NumpyDraws,
    NumpyShuffle,
    Record,
    SentenceSampler,
    SentenceSplitter,
    generate_length,
)
from priml.baselines.babilong.metrics import results_table
from priml.baselines.babilong.predictions import (
    file_accuracy,
    model_results,
    read_predictions,
    run_name,
)
from priml.baselines.babilong.prompts import (
    DEFAULT_PROMPTS,
    TaskPrompt,
    formatted_input,
)
from priml.baselines.babilong.scripts import babilong_reference
from priml.baselines.babilong.scripts.babilong_reference import (
    DrawLog,
    LoggedGenerator,
    LoggedShuffle,
    PinnedGenerator,
    PinnedShuffle,
)
from priml.baselines.babilong.tokenizer import Gpt2Tokenizer
from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    import contextlib

    import numpy as np
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")  # ~90 ms; only the pinned generation patches it.


UPSTREAM_URL: Final = "https://github.com/booydar/babilong.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "7a6efee29f5cac03c3c410e6799c80fd2ffe3610"
"""Revision every comparison is against."""

PARTS: Final = ("pg19", "babi", "generation", "variants", "scores", "prompts")
"""The reference's measurements, in the order they are compared."""


class Report:
    """Mismatches by component: count and first example of each kind."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.first: dict[str, str] = {}
        self.compared: Counter[str] = Counter()

    def check(
        self,
        kind: str,
        theirs: object,
        ours: object,
        *,
        where: str = "",
    ) -> None:
        """Compare one value; count and keep the first of each kind that differs.

        Args:
          kind: The component and field, the unit mismatches are counted in.
          theirs: The reference's value.
          ours: Ours.
          where: The task, length, or file, shown with the first mismatch.

        """
        self.compared[kind] += 1
        if theirs == ours:
            return
        self.counts[kind] += 1
        self.first.setdefault(
            kind,
            f"{where} theirs {_short(theirs)} ours {_short(ours)}",
        )

    def lines(self) -> list[str]:
        """Every mismatch kind: its count of its comparisons, and its first example."""
        return [
            f"{kind}: {count} of {self.compared[kind]} differ; first: {self.first[kind]}"
            for kind, count in sorted(self.counts.items())
        ]


class ReplayedSplitter:
    """Their Punkt splits, replayed: call ``k`` returns call ``k``'s spans of the text."""

    def __init__(self, splits: Sequence[tuple[int, Sequence[tuple[int, int]]]]) -> None:
        self.splits = splits
        self.calls = 0

    def __call__(self, text: str) -> list[str]:
        """Return the recorded sentences of ``text``.

        Raises:
          AssertionError: ``text`` is not the length their splitter was given.

        """
        length, spans = self.splits[self.calls]
        self.calls += 1
        if len(text) != length:
            raise AssertionError(
                f"Split {self.calls - 1}: given {len(text)} characters, theirs {length}.",
            )
        return [text[a:b] for a, b in spans]


def prove_pg19(out: Path, data: Path, report: Report) -> None:
    """Compare the test books, in order.

    Args:
      out: The reference's measurements.
      data: The staged inputs.
      report: Receives every comparison.

    """
    theirs = json_loads((out / "pg19.json").read_text(), list[_Book])
    ours = pg19_books(data)
    report.check("pg19 count", len(theirs), len(ours))
    for book, text in zip(theirs, ours, strict=False):
        report.check("pg19 text", book["text"], text)


def prove_babi(out: Path, data: Path, report: Report) -> None:
    """Compare every bAbI sample at every ``max_n_facts``.

    Args:
      out: The reference's measurements.
      data: The staged inputs.
      report: Receives every comparison.

    """
    theirs = json_loads((out / "babi.json").read_text(), dict[str, "_BabiRecord | str"])
    previous: list[BabiSample] = []
    for key, record in theirs.items():
        task, split, max_n_facts = key.split("/")
        limit = None if max_n_facts == "None" else int(max_n_facts)
        ours = BabiTask(babi_path(data, task.split("_")[0], split), max_n_facts=limit)
        if isinstance(record, str):
            # Theirs found this limit's samples equal to the previous limit's.
            report.check(
                "babi same as previous",
                True,
                ours.samples == previous,
                where=key,
            )
            continue
        previous = ours.samples
        report.check("babi len", record["len"], ours.size, where=key)
        report.check("babi count", len(record["samples"]), len(ours.samples), where=key)
        for sample, mine in zip(record["samples"], ours.samples, strict=False):
            for name in ("facts", "question", "answer", "references"):
                report.check(f"babi {name}", sample[name], mine[name], where=key)


def prove_generation(
    out: Path,
    data: Path,
    books: list[str],
    tokenizer: Gpt2Tokenizer,
    report: Report,
) -> None:
    """Compare every generated task and length, pinned and native.

    Args:
      out: The reference's measurements.
      data: The staged inputs.
      books: The PG-19 test books, in order.
      tokenizer: GPT-2's tokenizer.
      report: Receives every comparison.

    """
    for path in sorted((out / "generation").glob("*/*.json")):
        mode = path.parent.name
        task, name = path.stem.split("_")
        theirs = json_loads(path.read_text(), _Generated)
        splitter = ReplayedSplitter(theirs["splits"])
        ours = run_generation(
            data,
            books,
            tokenizer,
            splitter,
            task=task,
            name=name,
            mode=mode,
        )
        tag = f"generation {mode} {task}_{name}"
        _compare_samples(tag, theirs["samples"], ours["samples"], report)
        _compare_records(tag, theirs["records"], ours["records"], report)
        _compare_draws(tag, theirs, ours, report)
        report.check(f"{tag} splits", len(theirs["splits"]), splitter.calls)
        print(f"  {tag}: {len(ours['samples'])} samples, {len(ours['draws'])} draws")


def run_generation(
    data: Path,
    books: list[str],
    tokenizer: Gpt2Tokenizer,
    splitter: SentenceSplitter,
    *,
    task: str,
    name: str,
    mode: str,
) -> _Generated:
    """Generate one task and length as ``create_tasks.py`` does, draws as theirs.

    Args:
      data: The staged inputs.
      books: The PG-19 test books, in order.
      tokenizer: GPT-2's tokenizer.
      splitter: The sentence splitter.
      task: ``qa1`` to ``qa20``.
      name: A length name, e.g. ``4k``.
      mode: ``pinned`` (every draw by formula) or ``native`` (seeded NumPy).

    Returns:
      generated: Samples, records, and draws, in the reference's format.

    """
    log = DrawLog()
    with _numpy_pinned(log, mode):
        samples, records = generate_length(
            lambda limit: BabiTask(babi_path(data, task), max_n_facts=limit),
            books,
            length=LENGTHS[name],
            num_samples=babilong_reference.SAMPLES[name],
            tokenizer=tokenizer,
            splitter=splitter,
            draws=NumpyDraws,
            shuffle=NumpyShuffle(
                PinnedShuffle(log)
                if mode == "pinned"
                else LoggedShuffle(log, babilong_reference.NATIVE_ORDER_SEED),
            ),
            seed_noise=None
            if mode == "pinned"
            else babilong_reference.NATIVE_NOISE_SEED,
        )
    return {
        "samples": [_their_sample(s) for s in samples],
        "records": records,
        "draws": log.draws,
        "sites": dict(log.sites),
        "generators": log.generators,
        "splits": [],
    }


def prove_variants(
    out: Path,
    data: Path,
    books: list[str],
    tokenizer: Gpt2Tokenizer,
    report: Report,
) -> None:
    """Compare their classes on the paths ``create_tasks.py`` leaves off.

    Args:
      out: The reference's measurements.
      data: The staged inputs.
      books: The PG-19 test books, in order.
      tokenizer: GPT-2's tokenizer.
      report: Receives every comparison.

    """
    theirs = json_loads((out / "variants.json").read_text(), dict[str, _Variant])
    for name in theirs:
        record = theirs[name]
        splitter = ReplayedSplitter(record["splits"])
        ours = run_variant(data, books, tokenizer, splitter, name=name)
        tag = f"variant {name}"
        report.check(f"{tag} error", record["error"], ours["error"])
        _compare_samples(tag, record["samples"], ours["samples"], report)
        _compare_draws(tag, record, ours, report)
        print(f"  {tag}: {len(ours['samples'])} samples, error {bool(ours['error'])}")


def run_variant(
    data: Path,
    books: list[str],
    tokenizer: Gpt2Tokenizer,
    splitter: SentenceSplitter,
    *,
    name: str,
) -> _Variant:
    """Draw one variant's samples as the reference's ``_variants`` does, draws pinned.

    Args:
      data: The staged inputs.
      books: The PG-19 test books, in order.
      tokenizer: GPT-2's tokenizer.
      splitter: The sentence splitter.
      name: A name in ``babilong_reference.VARIANTS``.

    Returns:
      variant: Samples or the error, and draws, in the reference's format.

    """
    variants = {n: (s, i) for n, s, i in babilong_reference.VARIANTS}
    sampler_kwargs, injector_kwargs = variants[name]
    task = babilong_reference.VARIANT_TASK.split("_", maxsplit=1)[0]
    log = DrawLog()
    samples: list[Injected] = []
    error = ""
    with _numpy_pinned(log, "pinned"):
        # Theirs builds the sampler's generator (seed 42) even to read in order.
        sampler_draws = NumpyDraws(42)
        sampler = SentenceSampler(
            books,
            tokenizer=tokenizer,
            splitter=splitter,
            draws=sampler_draws if sampler_kwargs["shuffle"] else None,
            min_sentence_len=cast(int, sampler_kwargs.get("min_sentence_len", 10)),
            max_sentence_len=cast("int | None", sampler_kwargs.get("max_sentence_len")),
        )
        injector = NoiseInjector(
            BabiTask(babi_path(data, task, "test")),
            sampler,
            tokenizer=tokenizer,
            draws=NumpyDraws(42),
            sample_size=_sample_size(injector_kwargs),
            window=cast(
                "tuple[float, float] | None",
                (injector_kwargs["task_start_pct"], injector_kwargs["task_end_pct"])
                if "task_start_pct" in injector_kwargs
                else None,
            ),
        )
        try:
            samples.extend(injector[i] for i in babilong_reference.VARIANT_INDICES)
        except IndexError as raised:
            error = str(raised)
    return {
        "samples": [_their_sample(s) for s in samples],
        "error": error,
        "draws": log.draws,
        "sites": dict(log.sites),
        "generators": log.generators,
        "splits": [],
    }


def prove_scores(out: Path, report: Report) -> None:
    """Compare every published file's rows and accuracy, and every model's table.

    Args:
      out: The reference's measurements.
      report: Receives every comparison.

    """
    theirs = json_loads((out / "scores.json").read_text(), dict[str, _ModelScores])
    for model, record in theirs.items():
        paths = [Path(p) for p in record["files"]]
        for path_text, file in record["files"].items():
            path = Path(path_text)
            task = run_name(path)["task"]
            predictions = read_predictions(path)
            correct, _ = file_accuracy(path, task)
            ours_rows = [
                [p["target"], p["output"], p["question"], c]
                for p, c in zip(predictions, correct, strict=True)
            ]
            report.check(
                "scores file rows",
                len(file["rows"]),
                len(ours_rows),
                where=path_text,
            )
            for row, mine in zip(file["rows"], ours_rows, strict=False):
                report.check("scores row", list(row), mine, where=path_text)
        results, tasks, lengths = model_results(
            paths,
            record["configurations"],
            tasks=[f"qa{n}" for n in range(1, 21)],
        )
        report.check("scores tasks", record["tasks"], tasks, where=model)
        report.check("scores lengths", record["lengths"], lengths, where=model)
        report.check(
            "scores configurations",
            record["configurations"],
            list(results),
            where=model,
        )
        for configuration, accuracies in record["accuracy"].items():
            report.check(
                "scores file accuracy",
                accuracies,
                results.get(configuration),
                where=f"{model} {configuration}",
            )
        _compare_table(model, record, paths, report)


def prove_prompts(out: Path, data: Path, report: Report) -> None:
    """Compare each hosted sample as loaded and each prompt as formatted.

    Args:
      out: The reference's measurements.
      data: The staged inputs.
      report: Receives every comparison.

    """
    for path in sorted((out / "prompts").glob("*/*.jsonl")):
        task, length = path.stem.split("_")
        ours = hosted_records(data, path.parent.name, task, length)
        lines = path.read_text().splitlines()
        tag = f"prompts {path.parent.name}"
        where = f"{path.parent.name} {task} {length}"
        report.check(f"{tag} count", len(lines), len(ours), where=where)
        for line, record in zip(lines, ours, strict=False):
            theirs = json_loads(line, _Prompted)
            report.check(
                f"{tag} question",
                theirs["question"],
                record["question"],
                where=where,
            )
            report.check(
                f"{tag} target",
                theirs["target"],
                record["target"],
                where=where,
            )
            for configuration in babilong_reference.PROMPT_CONFIGURATIONS:
                prompt: TaskPrompt = (
                    DEFAULT_PROMPTS[task]
                    if configuration == "yes"
                    else {"instruction": "", "examples": "", "post_prompt": ""}
                )
                report.check(
                    f"{tag} prompt {configuration}",
                    theirs[configuration],
                    formatted_input(record["input"], record["question"], prompt),
                    where=where,
                )
        print(f"  {tag} {task}_{length}: {len(ours)} samples")


def consistency(data: Path) -> list[str]:
    """Check each hosted sample against bAbI's ``en-10k`` samples.

    Args:
      data: The staged inputs.

    Returns:
      lines: Per hosted set and length, how many samples have a bAbI sample of
        their question and target whose facts appear, in order, in their input:
        in the test split, and in the training split.

    """
    lines: list[str] = []
    candidates: dict[str, dict[str, dict[tuple[str, str], list[BabiSample]]]] = {}
    for split in ("test", "train"):
        candidates[split] = {}
        for task in TASK_FILES:
            index: dict[tuple[str, str], list[BabiSample]] = {}
            for sample in BabiTask(babi_path(data, task, split)).samples:
                key = (sample["question"], sample["answer"])
                index.setdefault(key, []).append(sample)
            candidates[split][task] = index
    for hosted, lengths in babilong_reference.HOSTED.items():
        for length in lengths:
            found: Counter[str] = Counter()
            total = 0
            # Every set holds all 20 tasks at 0k, fewer at longer lengths.
            for task in hosted_tasks(data, hosted, length):
                for record in hosted_records(data, hosted, task, length):
                    total += 1
                    key = (record["question"], record["target"])
                    for split, by_task in candidates.items():
                        found[split] += any(
                            _in_order(record["input"], s["facts"])
                            for s in by_task[task].get(key, [])
                        )
            lines.append(
                f"{hosted} {length}: of {total}, {found['test']} found in bAbI "
                f"test, {found['train']} in train",
            )
    return lines


def main() -> int:
    """Run the reference dump, then every proof.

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
    parts = flags.parts or list(PARTS)
    if not flags.reuse:
        run_reference(flags.python, root, flags.data, flags.out, parts)
    print(f"reference {root} @ {UPSTREAM_COMMIT}; saved {flags.out}")
    tokenizer = Gpt2Tokenizer(
        Gpt2Tokenizer.Config(path=flags.data / "gpt2" / "tokenizer.json"),
    )
    books = pg19_books(flags.data)
    proofs: dict[str, Callable[[Report], None]] = {
        "pg19": lambda r: prove_pg19(flags.out, flags.data, r),
        "babi": lambda r: prove_babi(flags.out, flags.data, r),
        "generation": lambda r: prove_generation(
            flags.out,
            flags.data,
            books,
            tokenizer,
            r,
        ),
        "variants": lambda r: prove_variants(
            flags.out,
            flags.data,
            books,
            tokenizer,
            r,
        ),
        "scores": lambda r: prove_scores(flags.out, r),
        "prompts": lambda r: prove_prompts(flags.out, flags.data, r),
    }
    failures = 0
    for name in parts:
        report = Report()
        proofs[name](report)
        compared = sum(report.compared.values())
        verdict = (
            f"{sum(report.counts.values())} DIFFERENCE(S)"
            if report.counts
            else "IDENTICAL"
        )
        print(f"[{name.upper()}] {verdict} in {compared} comparisons")
        for line in report.lines():
            print(f"    {line}")
        failures += sum(report.counts.values())
    if flags.consistency:
        print("[CONSISTENCY] (a check of the hosted sets, not a parity proof)")
        for line in consistency(flags.data):
            print(f"    {line}")
    return 1 if failures else 0


def run_reference(
    python: Path,
    clone: Path,
    data: Path,
    out: Path,
    parts: Sequence[str],
) -> None:
    """Run ``babilong_reference.dump`` under their interpreter, on the CPU.

    Args:
      python: The reference environment's interpreter.
      clone: The pinned checkout, put on its ``PYTHONPATH``.
      data: The staged inputs.
      out: Where the measurements are saved; made if absent.
      parts: The measurements to take.

    """
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [
            str(python),
            "-P",
            babilong_reference.__file__,
            str(clone),
            str(data),
            str(out),
            *parts,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(clone),
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONHASHSEED": "0",
        },
        check=True,
    )


class Flags(Protocol):
    """Parsed command-line flags."""

    clone: Path
    python: Path
    data: Path
    out: Path
    reuse: bool
    consistency: bool
    parts: list[str]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/caches/reference/babilong"),
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/opt/scratch/caches/reference/babilong-venv/bin/python"),
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/opt/scratch/datasets/babilong"),
        help="The inputs scripts/prepare_data.py staged.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/priml_baselines/babilong/reference"),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against measurements already under --out.",
    )
    parser.add_argument(
        "--consistency",
        action="store_true",
        help="Also check the hosted sets against bAbI.",
    )
    parser.add_argument(
        "--part",
        action="append",
        choices=PARTS,
        default=[],
        dest="parts",
        help="A proof to run; repeatable; all by default.",
    )


class _Book(TypedDict):
    text: str


class _BabiRecord(TypedDict):
    len: int
    samples: list[BabiSample]


class _TheirSample(TypedDict):
    facts: list[str]
    question: str
    answer: str
    references: list[str]
    background_text: list[list[int]]
    fact_positions: list[int]
    input_tokens: list[int]
    question_tokens: list[int]
    target_tokens: list[int]


class _Drawn(TypedDict):
    draws: list[tuple[str, int, int, int]]
    sites: dict[str, int]
    generators: list[int | None]
    splits: list[tuple[int, list[tuple[int, int]]]]


class _Generated(_Drawn):
    samples: list[_TheirSample]
    records: list[Record]


class _Variant(_Drawn):
    samples: list[_TheirSample]
    error: str


class _File(TypedDict):
    rows: list[tuple[str, str, str, bool]]


class _Split(TypedDict):
    index: list[str]
    columns: list[str]
    data: list[list[float | str]]


class _ModelScores(TypedDict):
    files: dict[str, _File]
    configurations: list[str]
    accuracy: dict[str, list[list[float]]]
    tasks: list[str]
    lengths: list[str]
    table_configurations: list[str]
    table_tasks: list[str]
    table_lengths: list[str]
    table: _Split | None


class _Prompted(TypedDict):
    question: str
    target: str
    yes: str
    no: str


def _their_sample(sample: Injected) -> _TheirSample:
    """Our sample under their field names."""
    return {
        "facts": sample["facts"],
        "question": sample["question"],
        "answer": sample["answer"],
        "references": sample["references"],
        "background_text": sample["background"],
        "fact_positions": sample["fact_positions"],
        "input_tokens": sample["input_tokens"],
        "question_tokens": sample["question_tokens"],
        "target_tokens": sample["target_tokens"],
    }


def _compare_samples(
    tag: str,
    theirs: Sequence[_TheirSample],
    ours: Sequence[_TheirSample],
    report: Report,
) -> None:
    """Compare samples field by field, in order."""
    report.check(f"{tag} count", len(theirs), len(ours))
    kind = tag.split(" ", maxsplit=1)[0]
    for sample, mine in zip(theirs, ours, strict=False):
        for name, their_value, our_value in (
            ("facts", sample["facts"], mine["facts"]),
            ("question", sample["question"], mine["question"]),
            ("answer", sample["answer"], mine["answer"]),
            ("references", sample["references"], mine["references"]),
            ("background", sample["background_text"], mine["background_text"]),
            ("fact_positions", sample["fact_positions"], mine["fact_positions"]),
            ("input_tokens", sample["input_tokens"], mine["input_tokens"]),
            ("question_tokens", sample["question_tokens"], mine["question_tokens"]),
            ("target_tokens", sample["target_tokens"], mine["target_tokens"]),
        ):
            report.check(f"{kind} {name}", their_value, our_value, where=tag)


def _compare_records(
    tag: str,
    theirs: Sequence[Record],
    ours: Sequence[Record],
    report: Report,
) -> None:
    """Compare written records field by field, in order."""
    report.check(f"{tag} records", len(theirs), len(ours))
    for record, mine in zip(theirs, ours, strict=False):
        for name in ("input", "question", "target"):
            report.check(
                f"{tag.split(' ', maxsplit=1)[0]} record {name}",
                record[name],
                mine[name],
                where=tag,
            )


# Sites are compared by their counts: theirs name their files, ours ours.
def _compare_draws(tag: str, theirs: _Drawn, ours: _Drawn, report: Report) -> None:
    """Compare the draws, the generators' seeds, and the draw counts per site."""
    kind = tag.split(" ", maxsplit=1)[0]
    report.check(
        f"{kind} draws",
        [list(d) for d in theirs["draws"]],
        [list(d) for d in ours["draws"]],
        where=tag,
    )
    report.check(
        f"{kind} generators",
        theirs["generators"],
        ours["generators"],
        where=tag,
    )
    report.check(
        f"{kind} draws per site",
        sorted(theirs["sites"].values()),
        sorted(ours["sites"].values()),
        where=f"{tag} theirs {theirs['sites']} ours {ours['sites']}",
    )


def _compare_table(
    model: str,
    record: _ModelScores,
    paths: list[Path],
    report: Report,
) -> None:
    """Compare a model's best table: each task's row, chosen configuration, and the average."""
    split = record["table"]
    if split is None:
        return
    results, tasks, lengths = model_results(paths, record["table_configurations"])
    table = results_table(results, tasks, lengths)
    for task, row in zip(split["index"], split["data"], strict=True):
        if task == "avg":
            report.check("scores table average", row[: len(lengths)], table["average"])
            continue
        mine = table["rows"][task]
        report.check("scores table row", row[: len(lengths)], mine["accuracies"])
        report.check("scores table mean", row[len(lengths)], mine["mean"])
        report.check(
            f"scores table configuration {model}",
            row[len(lengths) + 1],
            mine["configuration"],
        )


def _numpy_pinned(log: DrawLog, mode: str) -> contextlib.AbstractContextManager[object]:
    """Answer ``np.random.default_rng`` with the reference's stand-in for ``mode``."""

    def default_rng(seed: int | None = None) -> PinnedGenerator | LoggedGenerator:
        return (
            PinnedGenerator(log, seed)
            if mode == "pinned"
            else LoggedGenerator(log, seed)
        )

    return mock.patch.object(np.random, "default_rng", default_rng)


def _in_order(text: str, facts: Sequence[str]) -> bool:
    """Whether each fact occurs in ``text`` after the previous one."""
    position = 0
    for fact in facts:
        position = text.find(fact, position)
        if position < 0:
            return False
        position += len(fact)
    return True


def _short(value: object) -> str:
    """Return a value's repr, cut to 160 characters."""
    text = repr(value)
    return text if len(text) <= 160 else text[:160] + "..."


def _sample_size(injector_kwargs: Mapping[str, object]) -> int | MixedSizes:
    """Their ``sample_size`` and ``mixed_length_ratio`` (default 0.0) as ours."""
    size = cast("int | list[int]", injector_kwargs["sample_size"])
    if isinstance(size, int):
        return size
    ratio = cast(float, injector_kwargs.get("mixed_length_ratio", 0.0))
    return {"sizes": size, "largest_ratio": ratio}


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
