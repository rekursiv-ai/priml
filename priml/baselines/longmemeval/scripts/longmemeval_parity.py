#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove the LongMemEval port bit-identical to xiaowu0162/LongMemEval at the pinned commit.

Runs their code unmodified, in their own environment, through
``longmemeval_reference.py`` (``--python`` is that environment's interpreter,
``--clone`` the pinned checkout), which saves what it measured under
``--out``; then runs ours on the same staged files and compares every value
exactly: strings by equality, floats by their bits. Three proofs:

1. RETRIEVAL, per file and granularity, through exp000's (session) and
   exp001's (turn) retriever and values: every question's BM25 score vector,
   ranked item ids, each ranked item's text and date, every metric at every
   cutoff; the averages ``run_retrieval.py`` prints; and the text
   ``print_retrieval_metrics.py`` prints.
2. JUDGE, per file: every judge request (model, prompt, sampling) in order,
   every label in their log, and the accuracies ``evaluate_qa.py`` and
   ``print_qa_metrics.py`` print.
3. PROMPTS, per file and reading setting: every reader prompt, or that both
   sides refuse the setting, and every Chain-of-Note request.

The reference runs with NumPy's AVX-512 kernels disabled: their BM25 ranking is
``np.argsort``, whose tie order NumPy 1.26.3 decides differently with and
without AVX-512, and the port reproduces the portable one (see ``introsort``).

Every mismatch is printed: proof, file, setting, field, count, first example.

A saved reference proves parity only on the host that made it: BM25 scores
are compared by their bits, which the CPU's float kernels can change. On a new
host, rerun the reference without ``--reuse``.

Examples:
  longmemeval_parity.py --stages retrieval --files original_oracle
  longmemeval_parity.py --reuse

'''
# fmt: on

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NotRequired, Protocol, TypedDict, cast

import argparse
import json
import os
import struct
import subprocess

from configgle import Fig
from treekle import json_loads

from priml.baselines.longmemeval.benchmark import retrieve
from priml.baselines.longmemeval.bm25 import okapi_scores
from priml.baselines.longmemeval.data import LongMemEval
from priml.baselines.longmemeval.experiments import exp000, exp001
from priml.baselines.longmemeval.judge import ChatRequest, judge_prompt, judge_request
from priml.baselines.longmemeval.metric import (
    QUESTION_TYPES,
    averaged,
    judge_label,
    printed,
    qa_metrics,
)
from priml.baselines.longmemeval.reader import ChunkSource, EncodingBudget, ReaderPrompt
from priml.baselines.longmemeval.retrieval import Bm25
from priml.baselines.longmemeval.scripts import longmemeval_reference
from priml.baselines.longmemeval.scripts.longmemeval_reference import (
    FILES,
    GRANULARITIES,
    CharEncoding,
    PromptSetting,
    hypothesis,
    judge_reply,
    note_reply,
    prompt_settings,
)
from priml.baselines.longmemeval.values import corpus


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from numpy.typing import NDArray

    import numpy as np

    from priml.baselines.longmemeval.data import Instance
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")


UPSTREAM_URL: Final = "https://github.com/xiaowu0162/LongMemEval.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "9e0b455f4ef0e2ab8f2e582289761153549043fc"
"""Revision every comparison is against."""

PORTABLE_NUMPY: Final = (
    "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR "
    "AVX512_KNL AVX512_KNM AVX512FP16"
)
"""``NPY_DISABLE_CPU_FEATURES`` for the reference: every AVX-512 feature NumPy names."""


@dataclass(slots=True, kw_only=True)
class Mismatches:
    """Differences by field: how many, and the first one seen."""

    counts: Counter[str] = field(default_factory=Counter)
    """Mismatches per field."""

    first: dict[str, str] = field(default_factory=dict)
    """The first mismatch per field."""

    compared: Counter[str] = field(default_factory=Counter)
    """Values compared per field."""

    def check(self, label: str, theirs: object, ours: object) -> None:
        """Compare one value exactly; floats by their bits, containers recursively.

        Args:
          label: The field.
          theirs: The reference's value.
          ours: Ours.

        """
        self.compared[label] += 1
        if not same(theirs, ours):
            self.counts[label] += 1
            self.first.setdefault(label, f"theirs {_short(theirs)} ours {_short(ours)}")

    def lines(self) -> list[str]:
        """One line per differing field."""
        return [
            f"{label}: {count} of {self.compared[label]} differ; first: {self.first[label]}"
            for label, count in self.counts.items()
        ]


def same(theirs: object, ours: object) -> bool:
    """Whether two values are identical: same types, float bits, keys in order.

    Args:
      theirs: The reference's value.
      ours: Ours.

    Returns:
      identical: True when every leaf matches in type and bits.

    """
    kinds_match = type(theirs) is type(ours)
    if isinstance(theirs, float) and isinstance(ours, float):
        return struct.pack("<d", theirs) == struct.pack("<d", ours)
    if isinstance(theirs, dict) and isinstance(ours, dict):
        left = cast("dict[object, object]", theirs)
        right = cast("dict[object, object]", ours)
        return list(left) == list(right) and all(same(left[k], right[k]) for k in left)
    if isinstance(theirs, list) and isinstance(ours, list):
        left_items = cast("list[object]", theirs)
        right_items = cast("list[object]", ours)
        return len(left_items) == len(right_items) and all(
            same(a, b) for a, b in zip(left_items, right_items, strict=True)
        )
    return kinds_match and theirs == ours


class _Item(TypedDict):
    corpus_id: str
    text: str
    timestamp: str


class _Results(TypedDict):
    ranked_items: list[_Item]
    metrics: dict[str, dict[str, float]]


class _Logged(TypedDict):
    question_id: str
    retrieval_results: _Results


def prove_retrieval(
    out: Path,
    data: Path,
    file: str,
    granularity: str,
) -> tuple[str, Mismatches]:
    """Prove one file's retrieval equal at one granularity.

    Args:
      out: The reference's measurement root.
      data: The dataset root.
      file: A key of ``FILES``.
      granularity: ``session`` (exp000) or ``turn`` (exp001).

    Returns:
      summary: What was compared.
      mismatches: Every difference.

    """
    experiment = exp000() if granularity == "session" else exp001()
    experiment.dataset.base_dir = None
    experiment.dataset.path = data / FILES[file]
    final = experiment.finalize()
    instances = {i["question_id"]: i for i in final.dataset.make().instances}
    values = final.values.make()
    retriever = final.retriever.make()
    assert isinstance(retriever, Bm25)
    folder = out / "retrieval"
    saved = cast(
        "Mapping[str, NDArray[np.generic]]",
        np.load(folder / f"{file}_{granularity}_scores.npz"),
    )
    their_scores = cast("NDArray[np.float64]", saved["scores"])
    lengths = cast("list[int]", saved["lengths"].tolist())
    found = Mismatches()
    results: list[tuple[Instance, dict[str, dict[str, float]]]] = []
    offset = items_total = 0
    for index, logged in enumerate(
        _log(folder / f"{file}_retrievallog_{granularity}_flat-bm25"),
    ):
        instance = instances[logged["question_id"]]
        record = retrieve(instance, values=values, retriever=retriever, ks=final.ks)
        items = corpus(instance, values)
        ours_scores = okapi_scores(
            [text.split(" ") for text in items.texts],
            instance["question"].split(" "),
            k1=retriever.k1,
            b=retriever.b,
            epsilon=retriever.epsilon,
        )
        theirs = their_scores[offset : offset + lengths[index]]
        offset += lengths[index]
        items_total += len(items.ids)
        found.check(
            "bm25 scores",
            cast("list[int]", theirs.view(np.int64).tolist()),
            cast("list[int]", ours_scores.view(np.int64).tolist()),
        )
        ranked = logged["retrieval_results"]["ranked_items"]
        # Indices, not ids: a filler session can recur in one history (the
        # authors sample fillers with replacement), so an id names no one item.
        rankings = retriever.rank(instance["question"], items)
        found.check(
            "ranked ids",
            [i["corpus_id"] for i in ranked],
            record["ranked_ids"],
        )
        found.check(
            "ranked texts and dates",
            [[i["text"], i["timestamp"]] for i in ranked],
            [[items.texts[i], items.timestamps[i]] for i in rankings],
        )
        found.check(
            "metrics",
            logged["retrieval_results"]["metrics"],
            record["metrics"],
        )
        results.append((instance, record["metrics"]))
    stdout = (folder / f"{file}_{granularity}.stdout").read_text()
    reported = next(
        line for line in stdout.splitlines() if line.startswith('{"session"')
    )
    found.check(
        "run_retrieval averages",
        json_loads(reported, dict[str, dict[str, float]]),
        averaged(results),
    )
    found.check(
        "print_retrieval_metrics text",
        (folder / f"{file}_{granularity}.printed").read_text(),
        printed_text(printed((i["question_id"], m) for i, m in results)),
    )
    return f"{len(results)} questions, {items_total} items", found


def printed_text(means: dict[str, dict[str, float]]) -> str:
    """Return what ``print_retrieval_metrics.py`` prints for ``means``.

    Args:
      means: Per level, the printed names' means.

    Returns:
      text: Its stdout.

    """
    text = ""
    for level, title in (("session", "Session"), ("turn", "Turn")):
        text += f"{title}-level metrics:\n"
        if level in means:
            text += (
                ", ".join(f"\t{n} = {_rounded(v)}" for n, v in means[level].items())
                + "\n"
            )
    return text


def prove_judge(out: Path, data: Path, file: str) -> tuple[str, Mismatches]:
    """Prove one file's judge requests, labels, and accuracies equal.

    Args:
      out: The reference's measurement root.
      data: The dataset root.
      file: A key of ``FILES``.

    Returns:
      summary: What was compared.
      mismatches: Every difference.

    """
    folder = out / "judge"
    instances = _instances(data / FILES[file])
    requests = _lines(folder / f"{file}.requests.jsonl", ChatRequest)
    logged = _lines(
        Path(f"{folder / file}.hypotheses.jsonl.eval-results-gpt-4o"),
        _Labelled,
    )
    found = Mismatches()
    labels: list[tuple[str, bool]] = []
    for index, instance in enumerate(instances):
        prompt = judge_prompt(
            instance["question_type"],
            instance["question"],
            instance["answer"],
            hypothesis(index, instance),
            abstention="_abs" in instance["question_id"],
        )
        request = judge_request(prompt)
        found.check("request", json.dumps(requests[index]), json.dumps(request))
        found.check("prompt", requests[index]["messages"][0]["content"], prompt)
        label = judge_label(judge_reply(prompt))
        found.check(
            "label",
            logged[index]["autoeval_label"],
            {"model": request["model"], "label": label},
        )
        labels.append((instance["question_id"], label))
    stdout = (folder / f"{file}.stdout").read_text().splitlines()
    found.check(
        "evaluate_qa accuracies",
        sorted(line for line in stdout if line.startswith(("Accuracy:", "\t"))),
        sorted(evaluate_qa_lines(labels, instances)),
    )
    found.check(
        "print_qa_metrics text",
        (folder / f"{file}.printed").read_text(),
        print_qa_text(labels, instances),
    )
    return f"{len(instances)} requests", found


def evaluate_qa_lines(
    labels: Sequence[tuple[str, bool]],
    instances: Sequence[Instance],
) -> list[str]:
    """Return the accuracy lines ``evaluate_qa.py`` prints, in any order.

    Args:
      labels: Each question's id and label, in log order.
      instances: The reference file.

    Returns:
      lines: The overall line and one per type present.

    """
    types = {i["question_id"]: i["question_type"] for i in instances}
    by_type: dict[str, list[int]] = {}
    for question_id, label in labels:
        by_type.setdefault(types[question_id], []).append(int(label))
    overall = round(float(np.mean([int(label) for _, label in labels])), 4)
    return [f"Accuracy: {overall}"] + [
        f"\t{name}: {_rounded(float(np.mean(values)))} ({len(values)})"
        for name, values in by_type.items()
    ]


def print_qa_text(
    labels: Sequence[tuple[str, bool]],
    instances: Sequence[Instance],
) -> str:
    """Return what ``print_qa_metrics.py`` prints.

    Args:
      labels: Each question's id and label, in log order.
      instances: The reference file.

    Returns:
      text: Its stdout.

    """
    metrics = qa_metrics(labels, instances)
    types = {i["question_id"]: i["question_type"] for i in instances}
    counts = Counter(types[question_id] for question_id, _ in labels)
    abstentions = sum("_abs" in question_id for question_id, _ in labels)
    lines = ["", "Evaluation results by task:"]
    lines += [
        f"\t{name}: {_rounded(metrics.by_type[name])} ({counts[name]})"
        for name in QUESTION_TYPES
    ]
    lines += [
        "",
        f"Task-averaged Accuracy: {_rounded(metrics.task_averaged)}",
        f"Overall Accuracy: {_rounded(metrics.overall)}",
        f"Abstention Accuracy: {_rounded(metrics.abstention)} ({abstentions})",
    ]
    return "\n".join(lines) + "\n"


class _Prompted(TypedDict):
    question_id: str
    requests: list[ChatRequest]
    prompt: NotRequired[str]
    error: NotRequired[str]


class RecordingNotes:
    """A note reader answering with ``note_reply``, keeping every request."""

    class Config(Fig["RecordingNotes"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config
        self.requests: list[ChatRequest] = []

    def __call__(self, request: ChatRequest) -> str:
        """Record ``request``; return the note."""
        self.requests.append(request)
        return note_reply(request["messages"][0]["content"])


class CodePoints:
    """``CharEncoding`` as a slot."""

    class Config(Fig["CodePoints"]):
        """Takes no settings."""

    def __init__(self, config: Config) -> None:
        del config
        self.encoding = CharEncoding()

    def encode(self, text: str, *, allowed_special: set[str]) -> list[int]:
        """Return each character's code point."""
        return self.encoding.encode(text, allowed_special=allowed_special)

    def decode(self, tokens: list[int]) -> str:
        """Return the characters of the code points."""
        return self.encoding.decode(tokens)


def reader_prompt(setting: PromptSetting) -> ReaderPrompt:
    """Our reader prompt for one of the reference's settings.

    Args:
      setting: Their flags.

    Returns:
      builder: The prompt builder, its notes recorded.

    """
    cfg = ReaderPrompt.Config()
    cfg.chunks = cast("ChunkSource", setting.chunks)
    cfg.topk_context = setting.topk
    cfg.history_format = cast("Literal['json', 'nl']", setting.history_format)
    cfg.useronly = setting.useronly
    cfg.cot = setting.cot
    cfg.model = "reader-model"
    if setting.notes:
        cfg.notes = RecordingNotes.Config()
    budget = cfg.truncation = EncodingBudget.Config()
    budget.max_tokens = setting.budget
    budget.encoding = CodePoints.Config()
    return cfg.make()


def prove_prompts(out: Path, data: Path, file: str) -> tuple[str, Mismatches]:
    """Prove every reader prompt of one file equal, setting by setting.

    Args:
      out: The reference's measurement root.
      data: The dataset root.
      file: A key of ``FILES``.

    Returns:
      summary: What was compared.
      mismatches: Every difference.

    """
    instances = _instances(data / FILES[file])
    ranked = {
        g: {
            logged["question_id"]: [
                i["corpus_id"] for i in logged["retrieval_results"]["ranked_items"]
            ]
            for logged in _log(out / "retrieval" / f"{file}_retrievallog_{g}_flat-bm25")
        }
        for g in GRANULARITIES
    }
    found = Mismatches()
    settings = prompt_settings(file)
    refused: Counter[str] = Counter()
    for setting in settings:
        builder = reader_prompt(setting)
        theirs = _lines(out / "prompts" / file / f"{setting.name}.jsonl", _Prompted)
        unit = setting.chunks.rsplit("-", 1)[-1]
        for index, instance in enumerate(instances):
            ours = _our_prompt(
                builder,
                instance,
                ranked[unit].get(instance["question_id"], []) if unit in ranked else [],
            )
            their = theirs[index]
            if "error" in their or "error" in ours:
                refused[f"{their.get('error')}/{ours.get('error')}"] += 1
                found.check(
                    f"{setting.name} refusal",
                    "error" in their,
                    "error" in ours,
                )
            else:
                found.check(
                    f"{setting.name} prompt",
                    their.get("prompt"),
                    ours.get("prompt"),
                )
            found.check(
                f"{setting.name} requests",
                json.dumps(their["requests"]),
                json.dumps(ours["requests"]),
            )
    return (
        f"{len(settings)} settings x {len(instances)} questions; refusals {dict(refused)}",
        found,
    )


def main() -> int:
    """Run the reference stages, then the proofs.

    Returns:
      result: Exit code, 0 when every comparison is identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast("Flags", parser.parse_args())
    if not flags.reuse:
        for stage in flags.stages:
            run_reference(flags, stage)
    print(f"reference {flags.clone} @ {UPSTREAM_COMMIT}; saved {flags.out}")
    failures = 0
    for stage in flags.stages:
        for label, summary, found in _proofs(flags, stage):
            lines = found.lines()
            verdict = f"{len(lines)} FIELD(S) DIFFER" if lines else "BIT-IDENTICAL"
            print(
                f"[{label}] {summary}: {sum(found.compared.values())} values, {verdict}",
            )
            for line in lines:
                print(f"    {line}")
            failures += len(lines)
    return 1 if failures else 0


def run_reference(flags: Flags, stage: str) -> None:
    """Run one stage of ``longmemeval_reference.dump`` under their interpreter.

    Args:
      flags: The paths and files.
      stage: ``retrieval``, ``judge``, or ``prompts``.

    """
    flags.out.mkdir(parents=True, exist_ok=True)
    # No ``-P``: their Python 3.9 has none. The script's own directory, first on
    # their path, holds only this baseline's scripts, which their code never imports.
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [
            str(flags.python),
            longmemeval_reference.__file__,
            str(flags.clone),
            str(flags.data),
            str(flags.out),
            stage,
            *flags.files,
        ],
        env={
            **os.environ,
            "PYTHONPATH": str(flags.clone),
            "CUDA_VISIBLE_DEVICES": "",
            "NPY_DISABLE_CPU_FEATURES": PORTABLE_NUMPY,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        check=True,
    )


class Flags(Protocol):
    """Parsed command-line flags."""

    clone: Path
    python: Path
    data: Path
    out: Path
    stages: list[str]
    files: list[str]
    reuse: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "--clone",
        type=Path,
        default=Path("/opt/scratch/caches/reference/LongMemEval"),
        help="The pinned reference checkout.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path("/opt/scratch/caches/reference/LongMemEval-venv/bin/python"),
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("/opt/scratch/datasets/longmemeval"),
        help="The dataset root scripts/prepare_data.py staged.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/priml_baselines/longmemeval/reference"),
        help="Where the reference's measurements are saved.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=("retrieval", "judge", "prompts"),
        default=["retrieval", "judge", "prompts"],
        help="Proofs to run; prompts reads the retrieval logs.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        choices=tuple(FILES),
        default=list(FILES),
        help="Staged files to compare.",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against measurements already under --out.",
    )


def _proofs(flags: Flags, stage: str) -> Iterator[tuple[str, str, Mismatches]]:
    """Each proof of a stage, labelled, with its summary and mismatches."""
    for file in flags.files:
        if stage == "retrieval":
            for granularity in GRANULARITIES:
                summary, found = prove_retrieval(
                    flags.out,
                    flags.data,
                    file,
                    granularity,
                )
                yield f"RETRIEVAL {file} {granularity}", summary, found
        elif stage == "judge":
            summary, found = prove_judge(flags.out, flags.data, file)
            yield f"JUDGE {file}", summary, found
        elif prompt_settings(file):
            summary, found = prove_prompts(flags.out, flags.data, file)
            yield f"PROMPTS {file}", summary, found


def _our_prompt(
    builder: ReaderPrompt,
    instance: Instance,
    ranked_ids: list[str],
) -> _Prompted:
    """Our prompt or refusal for one question, and our note requests."""
    notes = builder.notes
    requests: list[ChatRequest] = []
    if isinstance(notes, RecordingNotes):
        notes.requests = requests
    record: _Prompted = {"question_id": instance["question_id"], "requests": requests}
    try:
        record["prompt"] = builder.prompt(instance, ranked_ids)
    except (KeyError, TypeError, ValueError) as error:
        record["error"] = type(error).__name__
    return record


def _instances(path: Path) -> list[Instance]:
    """One staged file's instances, through our loader."""
    cfg = LongMemEval.Config()
    cfg.base_dir = None
    cfg.path = path
    return cfg.make().instances


def _log(path: Path) -> Iterator[_Logged]:
    """Their retrieval log, one question at a time."""
    with path.open() as lines:
        for line in lines:
            yield json_loads(line, _Logged)


def _lines[T](path: Path, kind: type[T]) -> list[T]:
    """Read a JSON-lines file, each line as ``kind``."""
    return [json_loads(line, kind) for line in path.read_text().splitlines()]


def _rounded(value: float) -> str:
    """``str(round(np.float64(value), 4))``: NumPy's rounding, as their prints use it."""
    return str(round(np.float64(value), 4))


def _short(value: object) -> str:
    """Return a value's repr, cut for a report line."""
    text = repr(value)
    return text if len(text) <= 160 else text[:157] + "..."


class _Labelled(TypedDict):
    question_id: str
    autoeval_label: dict[str, object]


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
