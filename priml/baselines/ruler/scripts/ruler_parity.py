#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script; a report printed by main.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Prove RULER's generation and scoring identical to NVIDIA/RULER at the pinned commit.

Runs their code unmodified, in their own environment, through
``ruler_reference.py`` (``--python`` is that environment's interpreter,
``--clone`` the pinned checkout), which saves what it produced under
``--out/reference``; then runs ours in this process and compares with exact
equality. Three proofs:

1. CORPUS (full runs): their ``download_paulgraham_essay.py`` on the pinned
   pages against our ``prepare_data.py``'s ``PaulGrahamEssays.json``, byte
   for byte.
2. GENERATION: for every task and length, every field of every sample, in
   order; and the draws of Python's and NumPy's generators, counted per
   primitive and call site on both sides (``DrawCounter``): totals must be
   equal, and the draw sites of both codebases are listed with any never
   reached.
3. SCORING: predictions made from each sample's references (whole, upper
   case, partial, empty, with control characters, wrong) are scored by their
   ``evaluate.py`` and by ours: every task's score and null count, and every
   cleaned prediction.

``--smoke`` runs every task on the synthetic corpora and whitespace
tokenizer of ``testdata/smoke``, with the sentence splitter
``RegexSentences`` patched into their nltk on their side; a full run uses
the staged corpora, the Phi-3-mini-128k tokenizer, and punkt read from
``--nltk-data`` on both sides. nltk refuses a data directory another account
can write, so ``--nltk-data`` must be private to its owner (``chmod go-w``).
Every mismatch is printed with the task, length, field, count, and first
example.

A saved reference (``--reuse``) is valid only on the host that made it: a
new CPU, interpreter, or library build needs a fresh run without ``--reuse``.

Examples:
  ruler_parity.py --smoke
  ruler_parity.py --lengths 4096 8192 --tasks vt cwe

'''
# fmt: on

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import argparse
import json
import re
import subprocess

from treekle import json_loads

from priml.baselines.nanochat.scripts.karpathy_upstream import clone_upstream
from priml.baselines.ruler.data import PHI3_TEMPLATE, Ruler
from priml.baselines.ruler.generation import (
    HfTokenizer,
    PunktSentences,
    RegexSentences,
    Sample,
)
from priml.baselines.ruler.metrics import postprocess_pred
from priml.baselines.ruler.scripts.ruler_reference import DrawCounter
from priml.baselines.ruler.smoke import SMOKE, smoke_corpora


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


UPSTREAM_URL: Final = "https://github.com/NVIDIA/RULER.git"
"""Repository the reference is cloned from."""

UPSTREAM_COMMIT: Final = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
"""Revision every comparison is against."""

_DRAW: Final = re.compile(r"\.(randint|choices|choice|sample|shuffle|getrandbits)\(")


def main() -> int:
    """Run the proofs.

    Returns:
      result: Exit code, 0 when everything compared is identical.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    clone = clone_upstream(flags.clone, url=UPSTREAM_URL, commit=UPSTREAM_COMMIT)
    if flags.smoke:
        smoke_corpora(flags.out / "smoke")
    config = ruler_config(flags)
    tasks = flags.tasks or list(config.tasks)
    problems: list[str] = []
    if not flags.smoke:
        problems += prove_corpus(flags, clone)
    if not flags.reuse:
        _reference(flags, clone, "generate", *_generate_flags(flags, config, tasks))
    config.tasks = {task: config.tasks[task] for task in tasks}
    ruler = config.make()
    problems += prove_generation(flags, ruler, tasks)
    problems += prove_scoring(flags, clone, ruler, tasks)
    print(f"{len(problems)} DIFFERENCE(S)" if problems else "IDENTICAL")
    for line in problems[:40]:
        print(f"    {line}")
    return 1 if problems else 0


def ruler_config(flags: Flags) -> Ruler.Config:
    """Return the benchmark as compared: smoke-sized, or exp000's tokenizer and template.

    Args:
      flags: ``smoke``, ``corpora``, ``tokenizer``, ``lengths``, ``num_samples``.

    Returns:
      config: The suite with its corpora, tokenizer, template, and sizes.

    """
    config = Ruler.Config()
    config.model_template = PHI3_TEMPLATE
    tokenizer = config.tokenizer = HfTokenizer.Config()
    if flags.smoke:
        config.working_dir = flags.out / "smoke"
        tokenizer.path = SMOKE / "tokenizer" / "tokenizer.json"
        config.splitter = RegexSentences.Config()
        config.seq_lengths = [1024, 4200]
        config.num_samples = 3
    else:
        config.working_dir = flags.corpora
        tokenizer.path = flags.tokenizer / "tokenizer.json"
        punkt = config.splitter = PunktSentences.Config()
        punkt.model_dir = flags.nltk_data / "tokenizers" / "punkt_tab" / "english"
    if flags.lengths:
        config.seq_lengths = flags.lengths
    if flags.num_samples:
        config.num_samples = flags.num_samples
    return config


def prove_corpus(flags: Flags, clone: Path) -> list[str]:
    """Compare their essay JSON, built from the pinned pages, with ours byte for byte.

    Args:
      flags: ``python``, ``corpora``, ``out``.
      clone: The pinned checkout.

    Returns:
      problems: One line when the files differ.

    """
    _reference(flags, clone, "essays")
    theirs = (flags.out / "reference" / "essays" / "PaulGrahamEssays.json").read_bytes()
    ours = (flags.corpora / "PaulGrahamEssays.json").read_bytes()
    same = theirs == ours
    print(
        f"[CORPUS] PaulGrahamEssays.json: {len(ours)} bytes, {'IDENTICAL' if same else 'DIFFERS'}",
    )
    if same:
        return []
    first = next(
        i for i, (a, b) in enumerate(zip(theirs, ours, strict=False)) if a != b
    )
    return [
        f"CORPUS: lengths {len(theirs)} vs {len(ours)}, first difference at byte {first}",
    ]


def prove_generation(flags: Flags, ruler: Ruler, tasks: Sequence[str]) -> list[str]:
    """Compare every sample and the draw counts, per task and length.

    Args:
      flags: ``out``.
      ruler: Our benchmark.
      tasks: Tasks compared.

    Returns:
      problems: Every difference found.

    """
    counter = DrawCounter()
    counter.install()
    problems: list[str] = []
    reached_ours: set[str] = set()
    reached_theirs: set[str] = set()
    for length in ruler.config.seq_lengths:
        for task in tasks:
            counter.sites.clear()
            ours = ruler.samples(task, length)
            saved = flags.out / "reference" / str(length) / task
            theirs = [
                json_loads(line, dict[str, object])
                for line in (saved / "validation.jsonl").read_text().splitlines()
            ]
            their_counts = json_loads(
                (saved / "counts.json").read_text(),
                dict[str, int],
            )
            found = compare_samples(f"{task}@{length}", theirs, ours)
            found += compare_counts(f"{task}@{length}", their_counts, counter.sites)
            reached_ours |= set(counter.sites)
            reached_theirs |= set(their_counts)
            print(
                f"[GENERATION] {task}@{length}: {len(ours)} samples, "
                f"{sum(counter.sites.values())} draws, {len(found)} differ",
            )
            problems += found
    _report_sites("ours", reached_ours, _CWD.parent)
    _report_sites(
        "theirs",
        reached_theirs,
        flags.clone / "scripts" / "data" / "synthetic",
    )
    return problems


def compare_samples(
    label: str,
    theirs: Sequence[Mapping[str, object]],
    ours: Sequence[Sample],
) -> list[str]:
    """Compare two sample lists field by field; one line per differing field.

    Args:
      label: ``task@length``.
      theirs: Their samples, as their jsonl holds them.
      ours: Ours.

    Returns:
      problems: Per field: how many samples differ and the first example.

    """
    if len(theirs) != len(ours):
        return [f"{label}: {len(theirs)} samples vs {len(ours)}"]
    fields = sorted(
        {key for sample in theirs for key in sample} | {k for s in ours for k in s},
    )
    problems: list[str] = []
    for key in fields:
        differ = [
            i
            for i, (a, b) in enumerate(zip(theirs, ours, strict=True))
            if a.get(key) != cast("Mapping[str, object]", b).get(key)
        ]
        if differ:
            i = differ[0]
            problems.append(
                f"{label} {key}: {len(differ)}/{len(ours)} differ; sample {i}: "
                f"theirs {str(theirs[i].get(key))[:200]!r} "
                f"ours {str(cast('Mapping[str, object]', ours[i]).get(key))[:200]!r}",
            )
    return problems


def compare_counts(
    label: str,
    theirs: Mapping[str, int],
    ours: Mapping[str, int],
) -> list[str]:
    """Compare draw totals per primitive; sites differ by file, so only totals must match.

    Args:
      label: ``task@length``.
      theirs: Their draws per ``primitive@site``.
      ours: Ours.

    Returns:
      problems: One line per primitive whose totals differ.

    """
    totals = [_totals(theirs), _totals(ours)]
    return [
        f"{label} draws of {primitive}: theirs {totals[0].get(primitive, 0)} "
        f"ours {totals[1].get(primitive, 0)}"
        for primitive in sorted(totals[0].keys() | totals[1].keys())
        if totals[0].get(primitive, 0) != totals[1].get(primitive, 0)
    ]


def prove_scoring(
    flags: Flags,
    clone: Path,
    ruler: Ruler,
    tasks: Sequence[str],
) -> list[str]:
    """Score the same predictions with their ``evaluate.py`` and ours.

    Args:
      flags: ``python``, ``corpora``, ``out``.
      clone: The pinned checkout.
      ruler: Our benchmark.
      tasks: Tasks compared.

    Returns:
      problems: Every differing score, null count, or cleaned prediction.

    """
    problems: list[str] = []
    for length in ruler.config.seq_lengths:
        directory = flags.out / "predictions" / str(length)
        directory.mkdir(parents=True, exist_ok=True)
        ours: dict[str, tuple[list[str], list[Sample]]] = {}
        for task in tasks:
            saved = flags.out / "reference" / str(length) / task / "validation.jsonl"
            samples = [
                json_loads(line, Sample) for line in saved.read_text().splitlines()
            ]
            preds = predictions(samples)
            ours[task] = preds, samples
            (directory / f"{task}.jsonl").write_text(
                "".join(
                    json.dumps(
                        {
                            "index": s["index"],
                            "pred": p,
                            "input": s["input"],
                            "outputs": s["outputs"],
                            "others": {},
                            "truncation": -1,
                            "length": s["length"],
                        },
                    )
                    + "\n"
                    for s, p in zip(samples, preds, strict=True)
                ),
            )
        out = flags.out / "scores" / str(length)
        _reference(
            flags,
            clone,
            "score",
            "--predictions",
            str(directory),
            "--out",
            str(out),
        )
        theirs = json_loads(
            (out / "scores.json").read_text(),
            dict[str, dict[str, object]],
        )
        for task, (preds, samples) in ours.items():
            score, nulls = ruler.score(task, preds, samples)
            mine: dict[str, object] = {
                "score": score,
                "nulls": nulls,
                "predictions": [postprocess_pred(p) for p in preds],
            }
            found = [
                f"{task}@{length} {key}: theirs {str(theirs[task][key])[:200]!r} "
                f"ours {str(mine[key])[:200]!r}"
                for key in ("score", "nulls", "predictions")
                if theirs[task][key] != mine[key]
            ]
            print(
                f"[SCORING] {task}@{length}: score {score}, nulls {nulls}, {len(found)} differ",
            )
            problems += found
    return problems


def predictions(samples: Sequence[Sample]) -> list[str]:
    """Return one prediction per sample, cycling through six ways to answer.

    Args:
      samples: Samples whose references the predictions are made from.

    Returns:
      preds: Whole, upper-cased with control characters, first reference only,
        empty, half the references joined by control characters, and wrong.

    """
    preds: list[str] = []
    for i, sample in enumerate(samples):
        refs = sample["outputs"]
        preds.append(
            [
                " ".join(refs),
                "\n " + " ,\t".join(r.upper() for r in refs) + "\x0b ",
                refs[0],
                "",
                "\x01".join(refs[: max(1, len(refs) // 2)]) + "\x1f",
                "none of these",
            ][i % 6],
        )
    return preds


class Flags(Protocol):
    """Parsed command-line flags."""

    python: Path
    clone: Path
    corpora: Path
    tokenizer: Path
    nltk_data: Path
    out: Path
    smoke: bool
    lengths: list[int]
    tasks: list[str]
    num_samples: int
    reuse: bool


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    reference = Path("/opt/scratch/caches/reference")
    parser.add_argument(
        "--python",
        type=Path,
        default=reference / "RULER-venv" / "bin" / "python",
        help="The reference environment's interpreter.",
    )
    parser.add_argument(
        "--clone",
        type=Path,
        default=reference / "RULER",
        help="Where the reference is cloned.",
    )
    parser.add_argument(
        "--corpora",
        type=Path,
        default=Path("/opt/scratch/datasets/ruler"),
        help="prepare_data.py's output.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("/opt/scratch/datasets/ruler/tokenizers/phi-3-mini-128k-instruct"),
        help="The model's Hugging Face tokenizer directory.",
    )
    parser.add_argument(
        "--nltk-data",
        type=Path,
        default=Path("/opt/scratch/datasets/ruler/nltk_data"),
        help="Staged nltk models, read by both sides' punkt.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/opt/scratch/artifacts/priml_baselines/ruler/parity"),
        help="Where both sides' outputs are written.",
    )
    parser.add_argument("--smoke", action="store_true", help="Synthetic smoke run.")
    parser.add_argument("--lengths", type=int, nargs="*", default=[], help="Budgets.")
    parser.add_argument("--tasks", nargs="*", default=[], help="Tasks; all if none.")
    parser.add_argument("--num-samples", type=int, default=0, help="0: the config's.")
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Compare against the reference outputs already under --out.",
    )


def _generate_flags(
    flags: Flags,
    config: Ruler.Config,
    tasks: Sequence[str],
) -> list[str]:
    """Return ``ruler_reference.py generate``'s flags for this comparison."""
    tokenizer = SMOKE / "tokenizer" if flags.smoke else flags.tokenizer
    extra = (
        [
            "--wonderwords",
            str(flags.out / "smoke" / "wonderwords"),
            "--split-pattern",
            RegexSentences.Config().pattern,
        ]
        if flags.smoke
        else []
    )
    return [
        "--tokenizer",
        str(tokenizer),
        "--template",
        "Phi3",
        "--lengths",
        *[str(length) for length in config.seq_lengths],
        "--tasks",
        *tasks,
        "--num-samples",
        str(config.num_samples),
        *extra,
    ]


def _reference(flags: Flags, clone: Path, command: str, *extra: str) -> None:
    """Run ``ruler_reference.py <command>`` under the reference interpreter."""
    corpora = flags.out / "smoke" if flags.smoke else flags.corpora
    subprocess.run(  # noqa: S603 -- Fixed argv: the interpreter and paths are this script's own flags.
        [
            str(flags.python),
            "-P",
            str(_CWD / "ruler_reference.py"),
            command,
            "--clone",
            str(clone),
            "--corpora",
            str(corpora),
            "--out",
            str(flags.out / "reference"),
            "--nltk-data",
            str(flags.nltk_data),
            *extra,
        ],
        check=True,
    )


def _totals(sites: Mapping[str, int]) -> dict[str, int]:
    """Sum draws per primitive over sites."""
    totals: dict[str, int] = {}
    for site, count in sites.items():
        primitive = site.split("@")[0]
        totals[primitive] = totals.get(primitive, 0) + count
    return totals


def _report_sites(side: str, reached: set[str], root: Path) -> None:
    """Print the draw sites reached, and the draw call sites in ``root`` never reached."""
    lines = {site.split("@")[1] for site in reached}
    print(f"[SITES] {side}: {sorted(reached)}")
    static = {
        f"{path.name}:{number}"
        for path in sorted(root.glob("*.py"))
        if not path.name.endswith("_test.py")
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if _DRAW.search(line) and not line.lstrip().startswith("#")
    }
    print(f"[SITES] {side} never reached: {sorted(static - lines)}")


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
