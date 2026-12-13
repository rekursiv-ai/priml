"""Run NVIDIA/RULER's own generators and scorer; save what the parity proofs compare.

The reference is https://github.com/NVIDIA/RULER at commit
db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0). This module runs
under the reference's own interpreter, an isolated environment beside the
clone; ``ruler_parity.py`` starts it and compares what it saves. It imports
the standard library and NumPy, never ``loop``. The parity script imports
:class:`DrawCounter` from here to count our side's draws the same way; no
priml library module and no golden imports this file.

``generate`` copies their ``scripts/`` tree unmodified into ``--out``, links
the staged corpora where their generators read them
(``scripts/data/synthetic/json/``), and runs their ``prepare.py`` once per
task and length, as their ``run.sh`` does. ``prepare.py`` starts each task
script through the shell as ``python``; that name resolves to a shim that
runs the script under :class:`DrawCounter`, which counts every draw of
Python's and NumPy's generators by call site.

``score`` runs their ``evaluate.py`` on a directory of prediction files. It
imports NeMo only for ``read_manifest`` and ``write_manifest``, JSON-lines
I/O; NeMo is not installable here, so those two are supplied (:func:`nemo_stub`).

Run-hook (``ruler_parity.py`` runs it; ``generate --help`` lists the flags)::

    <venv>/bin/python -P ruler_reference.py generate --clone C --corpora D ...
    <venv>/bin/python -P ruler_reference.py score --clone C --corpora D ...
"""

from __future__ import annotations

from collections import Counter
from itertools import accumulate
from pathlib import Path
from subprocess import CompletedProcess
from types import BuiltinMethodType, MethodType, ModuleType
from typing import TYPE_CHECKING, ClassVar, Final, Protocol, TypedDict, cast, override
from urllib import request as urllib_request

import argparse
import csv
import gzip
import importlib
import inspect
import io
import json
import os
import random
import re
import runpy
import shlex
import shutil
import subprocess
import sys

import numpy as np


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


_THIS: Final[Path] = Path(__file__).resolve()

CORPORA: Final = (
    "PaulGrahamEssays.json",
    "squad.json",
    "hotpotqa.json",
    "english_words.json",
)
"""Files their generators read from ``scripts/data/synthetic/json/``."""


class DrawCounter:
    """Count every draw of Python's ``random`` and NumPy's legacy generator by site.

    Python's draws all reach ``Random.getrandbits`` or ``Random.random``
    (``randint``, ``choice``, ``sample``, ``shuffle`` through ``_randbelow``;
    ``choices`` through ``random``). :meth:`install` makes ``random.Random``
    a :class:`CountingRandom` and rebinds the module's functions (``seed``,
    ``randint``, ...) to one fresh instance, as ``random`` binds them to its
    own. NumPy's are ``numpy.random.randint`` (their global generator) and
    the ``randint`` of each ``numpy.random.RandomState`` made after
    :meth:`install` (ours). A site is ``file:line`` of the first frame
    outside ``random``, installed packages (NumPy, and any wrapper a tool
    such as mutmut puts around these methods), and this file. Every wrapper
    returns what the original returns.
    """

    def __init__(self) -> None:
        self.sites: Counter[str] = Counter()
        """Draws per ``primitive@file:line``."""

    def install(self) -> None:
        """Wrap the primitives, for the rest of the process."""
        CountingRandom.counter = self
        module = cast(dict[str, object], vars(random))
        own = module["_inst"]
        instance = CountingRandom()
        for name, value in list(module.items()):
            # ``getrandbits`` and ``random`` are bound C methods, not MethodType.
            if (
                isinstance(value, (MethodType, BuiltinMethodType))
                and value.__self__ is own
            ):
                module[name] = cast(object, getattr(instance, name))
        module["_inst"] = instance
        module["Random"] = CountingRandom
        CountingRandomState.counter = self
        numpy_random = cast(dict[str, object], vars(np.random))
        randint = cast("Callable[..., object]", numpy_random["randint"])

        def global_randint(*args: object, **kwargs: object) -> object:
            self.count("randint")
            return randint(*args, **kwargs)

        numpy_random["randint"] = global_randint
        numpy_random["RandomState"] = CountingRandomState

    def count(self, primitive: str) -> None:
        """Count one draw at the first caller outside the generators.

        Args:
          primitive: ``getrandbits``, ``random``, or ``randint``.

        """
        frame = inspect.currentframe()
        while frame is not None and _library(frame.f_code.co_filename):
            frame = frame.f_back
        site = (
            "unknown"
            if frame is None
            else f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}"
        )
        self.sites[f"{primitive}@{site}"] += 1


class CountingRandom(random.Random):
    """Python's generator, each draw of its two primitives counted.

    Overriding both keeps ``_randbelow`` the ``getrandbits`` algorithm the
    base uses (``Random.__init_subclass__``), so every draw is unchanged.
    """

    counter: ClassVar[DrawCounter | None] = None
    """Where draws are counted; set by :meth:`DrawCounter.install`."""

    @override
    def getrandbits(self, k: int, /) -> int:
        if CountingRandom.counter is not None:
            CountingRandom.counter.count("getrandbits")
        return super().getrandbits(k)

    @override
    def random(self) -> float:
        if CountingRandom.counter is not None:
            CountingRandom.counter.count("random")
        return super().random()


class CountingRandomState(np.random.RandomState):
    """NumPy's legacy generator, each ``randint`` counted when it is looked up.

    Counting on lookup leaves ``randint`` itself, and every draw, NumPy's own;
    a ``randint`` fetched is a ``randint`` called (``state.randint(...)``).
    """

    counter: ClassVar[DrawCounter | None] = None
    """Where draws are counted; set by :meth:`DrawCounter.install`."""

    @override
    def __getattribute__(self, name: str) -> object:
        if name == "randint" and CountingRandomState.counter is not None:
            CountingRandomState.counter.count("randint")
        return cast(object, super().__getattribute__(name))


class Scored(TypedDict):
    """One task's result from their ``evaluate.py``."""

    score: float
    nulls: str
    predictions: list[str]


def run(argv: Sequence[str]) -> None:
    """Run one command: ``generate``, ``score``, ``essays``, or ``exec``.

    Args:
      argv: The command and its flags.

    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip())
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))
    if flags.command == "generate":
        generate(flags)
    elif flags.command == "score":
        score(flags)
    elif flags.command == "essays":
        essays(flags)
    else:
        run_counted(flags)


def essays(flags: Flags) -> None:
    """Run their ``download_paulgraham_essay.py`` on the pinned pages; keep its JSON.

    Their script fetches each URL of ``PaulGrahamEssays_URLs.txt``; here each
    fetch reads the pinned body staged under ``--corpora``/``raw/essays``.
    It runs in ``--out``/``essays``, so its output never lands on the staged
    corpus the generators read.

    Args:
      flags: ``clone``, ``corpora``, ``out``.

    """
    scripts = workdir(flags.clone, flags.corpora, flags.out)
    json_dir = scripts / "data" / "synthetic" / "json"
    run = flags.out / "essays"
    run.mkdir(exist_ok=True)
    shutil.copy(json_dir / "PaulGrahamEssays_URLs.txt", run)
    _execute(
        [
            sys.executable,
            "-P",
            str(_THIS),
            "exec",
            "--offline-essays",
            str(flags.corpora / "raw" / "essays"),
            str(json_dir / "download_paulgraham_essay.py"),
        ],
        cwd=run,
    )


def serve_pinned_pages(directory: Path) -> None:
    """Make ``urllib.request.urlopen`` read each essay's pinned body from ``directory``.

    A page (``.html``) is read from ``directory/html``, any other file from
    ``directory/repo``, by the URL's last path segment. A capture the Wayback
    Machine stored gzip-encoded is gunzipped, as the live site served a
    plain ``urlopen`` without encoding.

    Args:
      directory: ``raw/essays`` of the staged corpora.

    """

    def urlopen(url: str) -> io.BytesIO:
        kind = "html" if ".html" in url else "repo"
        raw = (directory / kind / url.rpartition("/")[2]).read_bytes()
        return io.BytesIO(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)

    cast(dict[str, object], vars(urllib_request))["urlopen"] = urlopen


def generate(flags: Flags) -> None:
    """Run their ``prepare.py`` for every task and length; save samples and counts.

    Args:
      flags: ``clone``, ``corpora``, ``tokenizer``, ``template``, ``out``,
        ``lengths``, ``tasks``, ``num_samples``, ``wonderwords``.

    Raises:
      FileNotFoundError: ``--nltk-data`` lacks punkt, which their
        ``prepare.py`` would otherwise download into the home directory.
      RuntimeError: Their run wrote a number of samples other than asked.

    """
    if not (flags.nltk_data / "tokenizers" / "punkt").is_dir():
        raise FileNotFoundError(
            f"No punkt under {flags.nltk_data}; run prepare_data.py.",
        )
    scripts = workdir(flags.clone, flags.corpora, flags.out)
    extras = (
        [] if flags.wonderwords is None else ["--wonderwords", str(flags.wonderwords)]
    )
    if flags.split_pattern is not None:
        extras += ["--split-pattern", flags.split_pattern]
    shim = write_shim(flags.out / "bin", extras)
    for length in flags.lengths:
        for task in flags.tasks:
            save = flags.out / str(length)
            (save / task).mkdir(parents=True, exist_ok=True)
            counts = save / task / "counts.json"
            counts.unlink(missing_ok=True)
            written = save / task / "validation.jsonl"
            written.unlink(missing_ok=True)
            result = _execute(
                prepare_command(flags, task=task, length=length, save=save),
                cwd=scripts / "data",
                env=environment(shim, nltk_data=flags.nltk_data, counts=counts),
            )
            lines = written.read_text().count("\n") if written.exists() else 0
            if lines != flags.num_samples:
                raise RuntimeError(
                    f"{task} at {length}: {lines} samples written, expected "
                    f"{flags.num_samples}.\n{result.stdout}\n{result.stderr}",
                )


def score(flags: Flags) -> None:
    """Run their ``evaluate.py`` on ``--predictions``; save scores and cleaned predictions.

    Args:
      flags: ``clone``, ``corpora``, ``predictions``, ``out``.

    """
    scripts = workdir(flags.clone, flags.corpora, flags.out)
    _execute(
        [
            sys.executable,
            "-P",
            str(_THIS),
            "exec",
            "--nemo-stub",
            str(scripts / "eval" / "evaluate.py"),
            "--data_dir",
            str(flags.predictions),
            "--benchmark",
            "synthetic",
        ],
        cwd=scripts / "eval",
        env={**os.environ, "NLTK_DATA": str(flags.nltk_data)},
    )
    scores = read_scores(flags.predictions)
    (flags.out / "scores.json").write_text(json.dumps(scores))


def read_scores(predictions: Path) -> dict[str, Scored]:
    """Read the summary and ``submission.csv`` their ``evaluate.py`` wrote.

    Their ``write_evaluation`` names the summary ``summary.csv``, or
    ``summary-<task>.csv`` when one task's predictions were evaluated.

    Args:
      predictions: The directory holding the ``<task>.jsonl`` predictions.

    Returns:
      scores: Per task, its score, its null count, and each cleaned prediction.

    """
    evaluated = [path.stem for path in predictions.glob("*.jsonl")]
    summary = f"summary-{evaluated[0]}.csv" if len(evaluated) == 1 else "summary.csv"
    _, tasks, scores, nulls = _csv_rows(predictions / summary)
    out: dict[str, Scored] = {
        task: {"score": float(value), "nulls": null, "predictions": []}
        for task, value, null in zip(tasks[1:], scores[1:], nulls[1:], strict=True)
    }
    for task, _, prediction in _csv_rows(predictions / "submission.csv")[1:]:
        out[task]["predictions"].append(prediction)
    return out


def workdir(clone: Path, corpora: Path, out: Path) -> Path:
    """Copy their ``scripts/`` under ``out`` and link the corpora their generators read.

    Args:
      clone: The pinned checkout.
      corpora: Directory holding :data:`CORPORA`; an absent file is not linked.
      out: Where the copy is made, replacing any earlier one.

    Returns:
      scripts: The copied ``scripts/`` directory.

    """
    scripts = out / "workdir" / "scripts"
    shutil.rmtree(scripts, ignore_errors=True)
    shutil.copytree(clone / "scripts", scripts)
    json_dir = scripts / "data" / "synthetic" / "json"
    for name in CORPORA:
        if (corpora / name).exists():
            (json_dir / name).unlink(missing_ok=True)
            (json_dir / name).symlink_to((corpora / name).resolve())
    return scripts


def write_shim(directory: Path, extras: list[str]) -> Path:
    """Write the ``python`` that ``prepare.py``'s shell finds: this file's ``exec``.

    Args:
      directory: Where the shim is written.
      extras: More ``exec`` flags, before the script.

    Returns:
      directory: The directory to put first on ``PATH``.

    """
    directory.mkdir(exist_ok=True)
    command = shlex.join(
        [sys.executable, "-P", str(_THIS), "exec", *extras, "--counts"],
    )
    shim = directory / "python"
    shim.write_text(f'#!/bin/sh\nexec {command} "$RULER_COUNTS" "$@"\n')
    shim.chmod(0o755)
    return directory


def prepare_command(flags: Flags, *, task: str, length: int, save: Path) -> list[str]:
    """Return their ``run.sh``'s ``prepare.py`` call for one task and length.

    Args:
      flags: ``tokenizer``, ``template``, ``num_samples``.
      task: A task of ``synthetic.yaml``.
      length: ``--max_seq_length``.
      save: ``--save_dir``.

    Returns:
      command: The argument vector, run with the reference's interpreter.

    """
    return [
        sys.executable,
        "prepare.py",
        "--save_dir",
        str(save),
        "--benchmark",
        "synthetic",
        "--task",
        task,
        "--tokenizer_path",
        str(flags.tokenizer),
        "--tokenizer_type",
        "hf",
        "--max_seq_length",
        str(length),
        "--model_template_type",
        flags.template,
        "--num_samples",
        str(flags.num_samples),
    ]


def environment(shim: Path, *, nltk_data: Path, counts: Path) -> dict[str, str]:
    """Return the environment ``prepare.py`` runs in.

    Args:
      shim: Directory of the ``python`` shim, put first on ``PATH``.
      nltk_data: The staged nltk models, so nltk never downloads.
      counts: Where the task script's draw counts are written.

    Returns:
      env: This process's environment with those three set.

    """
    return {
        **os.environ,
        "PATH": f"{shim}{os.pathsep}{os.environ.get('PATH', '')}",
        "NLTK_DATA": str(nltk_data),
        "RULER_COUNTS": str(counts),
    }


def run_counted(flags: Flags) -> None:
    """Run ``script`` as ``python script args`` would, its draws counted.

    Args:
      flags: ``counts`` (None counts nothing), ``nemo_stub``,
        ``wonderwords``, ``script``, ``args``.

    """
    counter = DrawCounter()
    if flags.counts is not None:
        counter.install()
    if flags.nemo_stub:
        sys.modules.update(nemo_stub())
    if flags.wonderwords is not None:
        replace_word_lists(flags.wonderwords)
    if flags.offline_essays is not None:
        serve_pinned_pages(flags.offline_essays)
    if flags.split_pattern is not None:
        split_sentences_on(flags.split_pattern)
    sys.argv = [str(flags.script), *flags.args]
    sys.path.insert(0, str(flags.script.parent))
    try:
        runpy.run_path(str(flags.script), run_name="__main__")
    finally:
        if flags.counts is not None:
            flags.counts.write_text(json.dumps(dict(sorted(counter.sites.items()))))


def split_sentences_on(pattern: str) -> None:
    """Make nltk's ``sent_tokenize`` split on ``pattern``, as ``RegexSentences`` does.

    For smoke runs only, whose synthetic essay needs no punkt model; the
    generators import the name from ``nltk.tokenize`` after this runs.

    Args:
      pattern: The sentence boundary.

    """
    boundary = re.compile(pattern)

    def sent_tokenize(text: str) -> list[str]:
        return cast(list[str], boundary.split(text))

    module = importlib.import_module("nltk.tokenize")
    cast(dict[str, object], vars(module))["sent_tokenize"] = sent_tokenize


def replace_word_lists(directory: Path) -> None:
    """Make wonderwords read its word lists from ``directory``, as it reads its own.

    Args:
      directory: Holds ``nounlist.txt``, ``adjectivelist.txt``, ``verblist.txt``.

    """

    def words_from(word_file: str) -> list[str]:
        with (directory / word_file).open() as f:
            return [word.rstrip() for word in f.readlines()]

    module = importlib.import_module("wonderwords.random_word")
    cast(dict[str, object], vars(module))["_get_words_from_text_file"] = words_from


def nemo_stub() -> dict[str, ModuleType]:
    """Return modules supplying NeMo's ``read_manifest`` and ``write_manifest``.

    Returns:
      modules: By dotted name, each parent package included.

    """
    names = list(
        accumulate(
            ["nemo", "collections", "asr", "parts", "utils", "manifest_utils"],
            "{}.{}".format,
        ),
    )
    modules = {name: ModuleType(name) for name in names}
    cast(dict[str, object], vars(modules[names[-1]])).update(
        read_manifest=read_manifest,
        write_manifest=write_manifest,
    )
    return modules


def read_manifest(path: str | Path) -> list[object]:
    """Read one JSON value per non-empty line, as NeMo's ``read_manifest`` does."""
    lines = Path(path).read_bytes().splitlines()
    return [cast(object, json.loads(line)) for line in lines if line.strip()]


def write_manifest(path: str | Path, lines: list[object]) -> None:
    """Write one JSON value per line, as NeMo's ``write_manifest`` does."""
    Path(path).write_bytes(b"".join(f"{json.dumps(line)}\n".encode() for line in lines))


class Flags(Protocol):
    """Parsed command-line flags."""

    command: str
    clone: Path
    corpora: Path
    tokenizer: Path
    template: str
    out: Path
    lengths: list[int]
    tasks: list[str]
    num_samples: int
    wonderwords: Path | None
    predictions: Path
    counts: Path | None
    nemo_stub: bool
    offline_essays: Path | None
    split_pattern: str | None
    nltk_data: Path
    script: Path
    args: list[str]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the three commands' flags on ``parser``."""
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="Run their generators.")
    sco = commands.add_parser("score", help="Run their evaluate.py.")
    ess = commands.add_parser("essays", help="Run their essay download, offline.")
    for sub in (gen, sco, ess):
        sub.add_argument("--clone", type=Path, required=True, help="Pinned checkout.")
        sub.add_argument("--corpora", type=Path, required=True, help="Staged corpora.")
        sub.add_argument("--out", type=Path, required=True, help="Output directory.")
        sub.add_argument(
            "--nltk-data",
            type=Path,
            default=Path("/opt/scratch/datasets/ruler/nltk_data"),
            help="Staged nltk models (NLTK_DATA).",
        )
    gen.add_argument("--split-pattern", help="Split sentences on this regex instead.")
    gen.add_argument("--tokenizer", type=Path, required=True, help="HF tokenizer dir.")
    gen.add_argument("--template", default="base", help="Their template name.")
    gen.add_argument("--lengths", type=int, nargs="+", required=True, help="Budgets.")
    gen.add_argument("--tasks", nargs="+", required=True, help="Task names.")
    gen.add_argument("--num-samples", type=int, default=500, help="Samples per run.")
    gen.add_argument("--wonderwords", type=Path, help="Word-list directory override.")
    sco.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="<task>.jsonl dir.",
    )
    run = commands.add_parser("exec", help="Internal: run a script under counting.")
    run.add_argument("--counts", type=Path, help="Counts JSON to write.")
    run.add_argument("--nemo-stub", action="store_true", help="Supply NeMo's I/O.")
    run.add_argument("--wonderwords", type=Path, help="Word-list directory override.")
    run.add_argument("--offline-essays", type=Path, help="Pinned essay bodies.")
    run.add_argument("--split-pattern", help="Split sentences on this regex instead.")
    run.add_argument("script", type=Path, help="Their script.")
    run.add_argument("args", nargs=argparse.REMAINDER, help="Its arguments.")


def _library(filename: str) -> bool:
    """Whether a frame of ``filename`` belongs to a generator, not its caller."""
    path = Path(filename)
    return path == _THIS or path.name == "random.py" or "site-packages" in path.parts


def _execute(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
) -> CompletedProcess[str]:
    """Run ``argv`` in ``cwd``; raise on failure; return its captured output."""
    return subprocess.run(  # noqa: S603 -- Fixed argv: this interpreter, their scripts, this script's own flags.
        argv,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _csv_rows(path: Path) -> list[list[str]]:
    """Read a CSV pandas wrote; a quoted field keeps its line breaks as written."""
    with path.open(newline="") as f:
        return list(csv.reader(f))


if __name__ == "__main__":
    run(sys.argv[1:])
