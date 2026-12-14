"""Run booydar/babilong's own code and save what the BABILong parity proofs compare.

The reference is https://github.com/booydar/babilong at commit
7a6efee29f5cac03c3c410e6799c80fd2ffe3610 (Apache-2.0). This module runs under
the reference's own interpreter, an isolated environment beside the clone
holding its ``requirements.txt`` pins (``transformers`` 4.44.2, ``nltk``
3.8.1, ``numpy`` 1.26.4, ``pandas`` 2.2.2, ``datasets`` 2.19.1), with the
clone on ``PYTHONPATH``; ``babilong_parity.py`` starts it and compares what it
saves. Its top level imports only the standard library and NumPy, and its
code imports their modules, never ``loop``; the parity script imports the
pinned primitives below to run our side under the same draws.

Their inputs are read from the staged copies ``scripts/prepare_data.py``
checks (the network is never touched): ``datasets.load_dataset("pg19")``
is answered by their pinned ``pg19.py`` loader run over the staged test
books, and ``AutoTokenizer.from_pretrained('gpt2')`` by the staged GPT-2
files.

Their generator draws from the operating system's entropy, so its draws are
pinned: :class:`PinnedGenerator` stands for every ``np.random.default_rng``,
and :class:`PinnedShuffle` for ``np.random.shuffle``, each answering from
one fixed formula and logging each draw with its call site. A second,
``native`` mode seeds real NumPy generators instead, so the NumPy calls
themselves are compared. Their ``nltk.PunktSentenceTokenizer`` runs
unmodified; each split is recorded as spans of its input.

Run-hook (``babilong_parity.py`` runs it)::

    <venv>/bin/python -P babilong_reference.py <clone> <data> <out> <part>...
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol, TypedDict, cast
from unittest import mock

import ast
import contextlib
import importlib
import inspect
import json
import os
import runpy
import sys
import sysconfig
import tempfile
import traceback

import numpy as np


_THIS: Final[Path] = Path(__file__).resolve()

TASKS: Final = [
    "qa1_single-supporting-fact",
    "qa2_two-supporting-facts",
    "qa3_three-supporting-facts",
    "qa4_two-arg-relations",
    "qa5_three-arg-relations",
    "qa6_yes-no-questions",
    "qa7_counting",
    "qa8_lists-sets",
    "qa9_simple-negation",
    "qa10_indefinite-knowledge",
    "qa11_basic-coreference",
    "qa12_conjunction",
    "qa13_compound-coreference",
    "qa14_time-reasoning",
    "qa15_basic-deduction",
    "qa16_basic-induction",
    "qa17_positional-reasoning",
    "qa18_size-reasoning",
    "qa19_path-finding",
    "qa20_agents-motivations",
]
"""The 20 bAbI task files' stems, as ``data/README.md`` lists them."""

LENGTHS: Final = {
    "0k": 0,
    "1k": 1000,
    "2k": 2000,
    "4k": 4000,
    "8k": 8000,
    "16k": 16_000,
    "32k": 32_000,
    "64k": 64_000,
    "128k": 128_000,
    "256k": 256_000,
    "512k": 512_000,
    "1M": 1_000_000,
}
"""Every length ``create_tasks.py`` generates, by name."""

SAMPLES: Final = {
    name: 100 if value <= 32_000 else 3 for name, value in LENGTHS.items()
}
"""Samples generated per task and length: their 100 up to 32k, 3 beyond."""

NATIVE_LENGTHS: Final = ("0k", "1k", "2k", "4k")
"""Lengths also generated in ``native`` mode, from seeded NumPy generators."""

NATIVE_NOISE_SEED: Final = 1234
"""Seed standing for their sampler's ``default_rng(None)`` in ``native`` mode."""

NATIVE_ORDER_SEED: Final = 5678
"""Seed of NumPy's global generator before each ``native`` task and length."""

MAX_N_FACTS: Final = sorted(
    {(value - 300) // 8 for value in LENGTHS.values() if value > 300},
)
"""Every ``max_n_facts`` ``create_tasks.py`` passes, besides ``None``."""

PROMPT_CONFIGURATIONS: Final = ("yes", "no")
"""Runs format prompts with every part (``yes``) or none (``no``)."""

HOSTED: Final = {
    "babilong": ("0k", "1k", "2k", "4k", "8k", "16k", "32k", "64k", "128k"),
    "babilong-1k-samples": ("0k", "1k", "2k", "4k", "8k", "16k", "32k"),
}
"""Each staged hosted set and its staged lengths."""

_MODULUS: Final = 2**31

# Captured before any patch: the logged stand-ins build real generators while
# ``np.random.default_rng`` and ``np.random.RandomState`` are replaced by them.
_DEFAULT_RNG: Final = np.random.default_rng
_RANDOM_STATE: Final = np.random.RandomState


def pinned_value(k: int) -> int:
    """Return draw ``k`` of the pinned stream: a 31-bit linear congruential value."""
    return (1_103_515_245 * k + 12_345) % _MODULUS


class DrawLog:
    """Every pinned draw: what was drawn, from what, and where."""

    def __init__(self) -> None:
        self.draws: list[tuple[str, int, int, int]] = []
        """Each draw: the call, its generator, its population, and its count."""
        self.sites: Counter[str] = Counter()
        """Draws per call site, ``file:line`` of the first frame outside the draws."""
        self.generators: list[int | None] = []
        """The seed each generator was made with, in order."""

    def record(self, call: str, generator: int, population: int, count: int) -> None:
        """Log one draw at its call site."""
        self.draws.append((call, generator, population, count))
        self.sites[_call_site()] += 1


class PinnedGenerator:
    """A ``numpy.random.Generator`` answering ``choice`` and ``random`` from a formula.

    Draw ``k`` of this generator is :func:`pinned_value` of ``k``, counted per
    generator from 0: ``choice(a)`` takes that modulo the population, as an
    index, ``choice(a, size)`` takes ``size`` consecutive draws, and
    ``random()`` divides one by ``2**31``.
    """

    def __init__(self, log: DrawLog, seed: int | None) -> None:
        self.log = log
        self.number = len(log.generators)
        log.generators.append(seed)
        self.k = 0

    def choice(
        self,
        a: int | Sequence[int] | range,
        size: int | None = None,
    ) -> np.int64 | np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return one element, or ``size`` of them with replacement, by formula.

        Args:
          a: A population size, or the population.
          size: Elements drawn; ``None`` draws one, unwrapped.

        Returns:
          chosen: The element or elements.

        """
        n = a if isinstance(a, int) else len(a)
        values = np.arange(n) if isinstance(a, int) else np.asarray(a)
        count = 1 if size is None else size
        picks = [pinned_value(self.k + i) % n for i in range(count)]
        self.k += count
        self.log.record("choice", self.number, n, -1 if size is None else size)
        chosen = cast(np.ndarray[tuple[int], np.dtype[np.int64]], values[picks])
        return chosen if size is not None else cast(np.int64, chosen[0])

    def random(self) -> float:
        """Return a float in ``[0, 1)`` by formula."""
        value = pinned_value(self.k) / _MODULUS
        self.k += 1
        self.log.record("random", self.number, 0, -1)
        return value


class PinnedShuffle:
    """``np.random.shuffle`` by formula: items ordered by their draws' values."""

    def __init__(self, log: DrawLog) -> None:
        self.log = log
        self.k = 0

    def shuffle(self, items: list[int]) -> None:
        """Permute ``items`` in place, ordering position ``i`` by draw ``k + i``."""
        keys = [pinned_value(self.k + i) for i in range(len(items))]
        self.k += len(items)
        self.log.record("shuffle", -1, len(items), len(items))
        items[:] = [items[i] for i in sorted(range(len(items)), key=keys.__getitem__)]


class LoggedGenerator:
    """A real seeded ``numpy.random.Generator`` whose ``choice`` and ``random`` log."""

    def __init__(self, log: DrawLog, seed: int | None) -> None:
        self.log = log
        self.number = len(log.generators)
        log.generators.append(seed)
        self.generator = _DEFAULT_RNG(seed=seed)

    def choice(
        self,
        a: int | Sequence[int] | range,
        size: int | None = None,
    ) -> np.int64 | np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Return the generator's ``choice``, logged.

        Args:
          a: A population size, or the population.
          size: Elements drawn; ``None`` draws one, unwrapped.

        Returns:
          chosen: The element or elements.

        """
        n = a if isinstance(a, int) else len(a)
        self.log.record("choice", self.number, n, -1 if size is None else size)
        return cast(
            "np.int64 | np.ndarray[tuple[int], np.dtype[np.int64]]",
            self.generator.choice(a, size),
        )

    def random(self) -> float:
        """Return the generator's ``random()``, logged."""
        self.log.record("random", self.number, 0, -1)
        return float(self.generator.random())


class LoggedShuffle:
    """A seeded legacy ``RandomState``'s ``shuffle``, logged."""

    def __init__(self, log: DrawLog, seed: int) -> None:
        self.log = log
        self.state = _RANDOM_STATE(seed)

    def shuffle(self, items: list[int]) -> None:
        """Permute ``items`` in place, logged."""
        self.log.record("shuffle", -1, len(items), len(items))
        self.state.shuffle(items)


class SplitLog:
    """Every sentence split: the input's length and each sentence's span in it."""

    def __init__(self) -> None:
        self.splits: list[tuple[int, list[tuple[int, int]]]] = []


def dump(clone: Path, data: Path, out: Path, parts: Sequence[str]) -> None:
    """Run the named measurements and save each under ``out``.

    Args:
      clone: The pinned babilong checkout.
      data: The staged inputs (``prepare_data.py``'s directory).
      out: Existing directory receiving one file or directory per part.
      parts: Any of ``pg19``, ``babi``, ``generation``, ``variants``,
        ``scores``, ``prompts``.

    """
    sys.path.insert(0, str(clone))
    books = _pg19_test(data)
    for part in parts:
        if part == "pg19":
            _write(out / "pg19.json", books)
        elif part == "babi":
            _write(out / "babi.json", _babi(data))
        elif part == "generation":
            _generation(clone, data, books, out / "generation")
        elif part == "variants":
            _write(out / "variants.json", _variants(data, books))
        elif part == "scores":
            _write(out / "scores.json", _scores(clone))
        elif part == "prompts":
            _prompts(data, out / "prompts")
        else:
            raise ValueError(f"Unknown part {part!r}.")


class Book(TypedDict):
    """One PG-19 test book as their ``load_dataset("pg19")['test']`` row holds it."""

    id: str
    short_book_title: str
    publication_date: int
    url: str
    text: str


def _pg19_test(data: Path) -> list[Book]:
    """Run their pinned ``pg19.py`` over the staged test books, in its order."""
    root = data / "pg19"
    builder = cast(_Pg19, runpy.run_path(str(root / "pg19.py"))["Pg19"])
    local = _LocalDownloads(root)
    generators = builder._split_generators(None, local)  # noqa: SLF001 -- Their loader's own split logic, run without a builder.
    (test,) = [g for g in generators if str(g.name) == "test"]
    examples = builder._generate_examples(None, **test.gen_kwargs)  # noqa: SLF001 -- As above.
    return [
        {
            "id": key,
            "short_book_title": example["short_book_title"],
            "publication_date": example["publication_date"],
            "url": example["url"],
            "text": example["text"],
        }
        for key, example in examples
    ]


class _Example(TypedDict):
    short_book_title: str
    publication_date: int
    url: str
    text: str


class _SplitGenerator(Protocol):
    name: object
    gen_kwargs: dict[str, object]


class _Pg19(Protocol):
    def _split_generators(
        self,
        builder: None,
        dl_manager: _LocalDownloads,
    ) -> list[_SplitGenerator]: ...

    def _generate_examples(
        self,
        builder: None,
        **kwargs: object,
    ) -> Iterator[tuple[str, _Example]]: ...


class _LocalDownloads:
    """Their ``dl_manager``: every PG-19 URL or repository path mapped to a staged file."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def download(self, files: object) -> object:
        """Map a path, or each value of a nested dict, to its staged copy.

        Args:
          files: A URL or repository path, or a dict of them, nested.

        Returns:
          staged: The same shape, each path its staged file's.

        """
        if isinstance(files, dict):
            mapping = cast(dict[str, object], files)
            return {key: self.download(value) for key, value in mapping.items()}
        name = str(files)
        for prefix in ("https://storage.googleapis.com/deepmind-gutenberg/", "data/"):
            name = name.removeprefix(prefix)
        return str(self.root / name)


# A ``max_n_facts`` whose frame equals the previous one's is recorded as ``"same"``
# rather than sampled again.
def _babi(data: Path) -> dict[str, object]:
    """Every ``TaskDataset`` sample, per task, split, and ``max_n_facts``."""
    task_dataset = _utils().TaskDataset
    record: dict[str, object] = {}
    for task in TASKS:
        for split in ("train", "test"):
            path = data / "tasks_1-20_v1-2" / "en-10k" / f"{task}_{split}.txt"
            previous: _TaskDataset | None = None
            for max_n_facts in (None, *MAX_N_FACTS):
                key = f"{task}/{split}/{max_n_facts}"
                dataset = task_dataset(str(path), max_n_facts=max_n_facts)
                if previous is not None and dataset.fact_dataset.equals(
                    previous.fact_dataset,
                ):
                    record[key] = "same"
                    continue
                previous = dataset
                record[key] = {
                    "len": len(dataset),
                    "samples": [
                        _plain_sample(dataset[i]) for i in range(len(dataset) + 1)
                    ],
                }
    return record


class _Frame(Protocol):
    def equals(self, other: _Frame) -> bool: ...


class _TaskDataset(Protocol):
    fact_dataset: _Frame

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> dict[str, object]: ...


def _plain_sample(sample: Mapping[str, object]) -> dict[str, object]:
    """Their sample with every NumPy array as a plain list."""
    return {
        key: cast(list[object], value.tolist())
        if isinstance(value, np.ndarray)
        else value
        for key, value in sample.items()
    }


def _generation(clone: Path, data: Path, books: list[Book], out: Path) -> None:
    """Run ``create_tasks.py`` per task and length, pinned and native, and save each."""
    for mode in ("pinned", "native"):
        for number, task in enumerate(TASKS, start=1):
            for name, value in LENGTHS.items():
                if mode == "native" and name not in NATIVE_LENGTHS:
                    continue
                path = out / mode / f"qa{number}_{name}.json"
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                _write(
                    path,
                    _create_tasks(
                        clone,
                        data,
                        books,
                        task=task,
                        name=name,
                        value=value,
                        mode=mode,
                    ),
                )


# Their script is executed from its source with its settings overlaid:
# ``number_of_samples``, the one length (``message_lengths``, ``names``), and its two
# folders. Every other line runs as written.
def _create_tasks(
    clone: Path,
    data: Path,
    books: list[Book],
    *,
    task: str,
    name: str,
    value: int,
    mode: str,
) -> dict[str, object]:
    """Run their ``create_tasks.py`` for one task and length under pinned draws."""
    log = DrawLog()
    splits = SplitLog()
    samples: list[dict[str, object]] = []
    script = clone / "data" / "create_tasks.py"
    with (
        tempfile.TemporaryDirectory(prefix="babilong-reference-") as scratch,
        _patched(data, books, log=log, splits=splits, mode=mode, samples=samples),
    ):
        tree = _overlay(
            ast.parse(script.read_text()),
            {
                "out_folder": scratch,
                "task_folder": str(data / "tasks_1-20_v1-2" / "en-10k") + "/",
                "number_of_samples": SAMPLES[name],
                "message_lengths": [value],
                "names": [name],
            },
        )
        argv, cwd = sys.argv, Path.cwd()
        sys.argv = [str(script), task]
        os.chdir(scratch)
        code = compile(tree, str(script), "exec")
        try:
            exec(code, {"__name__": "__main__"})  # noqa: S102 -- Their pinned script, run from its source.
        finally:
            sys.argv = argv
            os.chdir(cwd)
        # Theirs writes one file, in a folder named for the task's number.
        (written,) = Path(scratch).glob(f"*/{name}.json")
        records = cast(list[dict[str, str]], json.loads(written.read_text()))
    return {
        "samples": samples,
        "records": records,
        "draws": log.draws,
        "sites": dict(log.sites),
        "generators": log.generators,
        "splits": splits.splits,
    }


def _overlay(tree: ast.Module, settings: Mapping[str, object]) -> ast.Module:
    """Replace each literal assignment to a named setting with the setting's value."""
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in settings
            and isinstance(node.value, (ast.Constant, ast.List))
        ):
            node.value = ast.parse(repr(settings[node.targets[0].id]), mode="eval").body
    ast.fix_missing_locations(tree)
    return tree


@contextlib.contextmanager
def _patched(
    data: Path,
    books: list[Book],
    *,
    log: DrawLog,
    splits: SplitLog,
    mode: str,
    samples: list[dict[str, object]],
) -> Generator[None]:
    """Answer their loads from staged files, pin their draws, record their samples."""
    datasets = cast(_Datasets, importlib.import_module("datasets"))
    transformers = cast(_Transformers, importlib.import_module("transformers"))
    punkt = cast(_Nltk, importlib.import_module("nltk")).PunktSentenceTokenizer
    injection = _utils().NoiseInjectionDataset
    dataset = datasets.Dataset.from_dict(
        {
            "short_book_title": [b["short_book_title"] for b in books],
            "publication_date": [b["publication_date"] for b in books],
            "url": [b["url"] for b in books],
            "text": [b["text"] for b in books],
        },
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(data / "gpt2"))
    shuffle: PinnedShuffle | LoggedShuffle = (
        PinnedShuffle(log)
        if mode == "pinned"
        else LoggedShuffle(log, NATIVE_ORDER_SEED)
    )

    def default_rng(seed: int | None = None) -> PinnedGenerator | LoggedGenerator:
        if mode == "pinned":
            return PinnedGenerator(log, seed)
        return LoggedGenerator(log, NATIVE_NOISE_SEED if seed is None else seed)

    tokenize = punkt.tokenize

    def recorded_split(self: _Punkt, text: str) -> list[str]:
        sentences = tokenize(self, text)
        spans = list(self.span_tokenize(text))
        if [text[a:b] for a, b in spans] != sentences:
            raise AssertionError("Punkt's sentences are not its spans.")
        splits.splits.append((len(text), spans))
        return sentences

    getitem = injection.__getitem__

    def recorded_sample(self: _Injection, ind: int) -> Mapping[str, object]:
        sample = getitem(self, ind)
        samples.append(_plain_sample(sample))
        return sample

    # Their only calls are ``load_dataset("pg19")`` and ``from_pretrained('gpt2')``;
    # any other name is a KeyError.
    def load_dataset(path: str) -> dict[str, _Dataset]:
        return {"pg19": {"test": dataset}}[path]

    def from_pretrained(name: str) -> object:
        return {"gpt2": tokenizer}[name]

    replacements: tuple[tuple[object, str, object], ...] = (
        (datasets, "load_dataset", load_dataset),
        (transformers.AutoTokenizer, "from_pretrained", from_pretrained),
        (np.random, "default_rng", default_rng),
        (np.random, "shuffle", shuffle.shuffle),
        (punkt, "tokenize", recorded_split),
        (injection, "__getitem__", recorded_sample),
    )
    with contextlib.ExitStack() as stack:
        for owner, name, value in replacements:
            stack.enter_context(mock.patch.object(owner, name, value))
        yield


class _Dataset(Protocol):
    def __len__(self) -> int: ...


class _DatasetClass(Protocol):
    def from_dict(self, mapping: Mapping[str, Sequence[object]]) -> _Dataset: ...


class _Datasets(Protocol):
    Dataset: _DatasetClass


class _AutoTokenizer(Protocol):
    def from_pretrained(self, name: str) -> object: ...


class _Transformers(Protocol):
    AutoTokenizer: _AutoTokenizer


class _Punkt(Protocol):
    def tokenize(self, text: str) -> list[str]: ...

    def span_tokenize(self, text: str) -> Iterator[tuple[int, int]]: ...


class _Nltk(Protocol):
    PunktSentenceTokenizer: type[_Punkt]


class _Injection(Protocol):
    def __getitem__(self, ind: int) -> Mapping[str, object]: ...


class _Utils(Protocol):
    TaskDataset: Callable[..., _TaskDataset]
    SentenceSampler: Callable[..., object]
    NoiseInjectionDataset: type[_Injection]


def _utils() -> _Utils:
    """Their ``babilong.babilong_utils``, from the clone on the path."""
    return cast(_Utils, importlib.import_module("babilong.babilong_utils"))


def _variants(data: Path, books: list[Book]) -> dict[str, object]:
    """Their classes on paths ``create_tasks.py`` leaves off, at a small size, pinned."""
    utils = _utils()
    injection = cast(Callable[..., _Injection], utils.NoiseInjectionDataset)
    record: dict[str, object] = {}
    for name, sampler_kwargs, injection_kwargs in VARIANTS:
        log = DrawLog()
        splits = SplitLog()
        samples: list[dict[str, object]] = []
        with _patched(
            data,
            books,
            log=log,
            splits=splits,
            mode="pinned",
            samples=samples,
        ):
            datasets = cast(_LoadDataset, importlib.import_module("datasets"))
            transformers = cast(_Transformers, importlib.import_module("transformers"))
            tokenizer = transformers.AutoTokenizer.from_pretrained("gpt2")
            path = data / "tasks_1-20_v1-2" / "en-10k" / f"{VARIANT_TASK}_test.txt"
            built = injection(
                task_dataset=utils.TaskDataset(str(path)),
                noise_sampler=utils.SentenceSampler(
                    datasets.load_dataset("pg19")["test"],
                    tokenizer=tokenizer,
                    **sampler_kwargs,
                ),
                tokenizer=tokenizer,
                **injection_kwargs,
            )
            error = ""
            try:
                for index in VARIANT_INDICES:
                    _ = built[index]
            except IndexError as raised:
                error = str(raised)
        record[name] = {
            "samples": samples,
            "error": error,
            "draws": log.draws,
            "sites": dict(log.sites),
            "generators": log.generators,
            "splits": splits.splits,
        }
    return record


class _LoadDataset(Protocol):
    def load_dataset(self, path: str) -> Mapping[str, object]: ...


VARIANT_TASK: Final = "qa2_two-supporting-facts"
"""The bAbI file every variant reads, its test split."""

VARIANT_INDICES: Final = (3, 0, 7)
"""Samples drawn from each variant, in order."""

VARIANTS: Final[list[tuple[str, dict[str, object], dict[str, object]]]] = [
    ("in_order", {"shuffle": False}, {"sample_size": 200}),
    (
        "bounded",
        {"shuffle": True, "max_sentence_len": 40, "min_sentence_len": 3},
        {"sample_size": 300, "task_start_pct": 0.2, "task_end_pct": 0.8},
    ),
    (
        "narrow",
        {"shuffle": True},
        {"sample_size": 120, "task_start_pct": 0.5, "task_end_pct": 0.51},
    ),
    (
        "mixed",
        {"shuffle": True},
        {"sample_size": [150, 250, 400], "mixed_length_ratio": 0.5},
    ),
]
"""Each variant's sampler and injector arguments: in-order books; sentence bounds and
a fact window; a window too narrow to fit (their ``IndexError``); a list of sizes."""


def _scores(clone: Path) -> dict[str, object]:
    """Score every published prediction file with their ``collect_results``."""
    module = cast(_CollectResults, importlib.import_module("babilong.collect_results"))
    pandas = cast(_Pandas, importlib.import_module("pandas"))
    read_csv = pandas.read_csv
    compare = module.compare_answers
    # Each file's scored rows, in reading order; a row belongs to the last file read.
    rows: dict[str, list[tuple[str, str, str, bool]]] = {}

    def reading(path: object) -> object:
        rows[str(path)] = []
        return read_csv(path)

    def scoring(
        target: str,
        output: str,
        question: str,
        task_labels: list[str],
    ) -> bool:
        result = compare(
            target=target,
            output=output,
            question=question,
            task_labels=task_labels,
        )
        next(reversed(rows.values())).append((target, output, question, result))
        return result

    record: dict[str, object] = {}
    get_model_results = module.get_model_results
    with (
        mock.patch.object(pandas, "read_csv", reading),
        mock.patch.object(module, "compare_answers", scoring),
    ):
        for root in (clone.parent / "babilong_evals", clone / "babilong_evals"):
            for model in sorted(
                p for p in root.glob("*/*") if p.is_dir() and ".git" not in str(p)
            ):
                key = f"{root.name}@{'repo' if root.parent == clone else 'hf'}/{model.relative_to(root)}"
                all_tasks = [f"qa{n}" for n in range(1, 21)]
                results, tasks, lengths = get_model_results(model, all_tasks, [])
                files = dict(rows)
                rows.clear()
                table_results, table_tasks, table_lengths = get_model_results(
                    model,
                    [],
                    [],
                )
                rows.clear()
                table = (
                    module.get_results_table(
                        model.name,
                        table_results,
                        table_tasks,
                        table_lengths,
                        to_display=False,
                    )
                    if table_results
                    else None
                )
                record[key] = {
                    "files": {
                        path: {"rows": file_rows} for path, file_rows in files.items()
                    },
                    "configurations": list(results),
                    "accuracy": {
                        cfg: cast(list[list[float]], acc.tolist())
                        for cfg, acc in results.items()
                    },
                    "tasks": tasks,
                    "lengths": lengths,
                    "table_configurations": list(table_results),
                    "table_tasks": table_tasks,
                    "table_lengths": table_lengths,
                    "table": None if table is None else table.to_dict("split"),
                }
    return record


class _Accuracy(Protocol):
    def tolist(self) -> object: ...


class _BestTable(Protocol):
    def to_dict(self, orient: str) -> dict[str, object]: ...


class _CollectResults(Protocol):
    def compare_answers(
        self,
        target: str,
        output: str,
        question: str,
        task_labels: list[str],
    ) -> bool: ...

    def get_model_results(
        self,
        results_path: Path,
        tasks: list[str],
        lengths: list[str],
    ) -> tuple[dict[str, _Accuracy], list[str], list[str]]: ...

    def get_results_table(
        self,
        model_name: str,
        results: dict[str, _Accuracy],
        tasks: list[str],
        lengths: list[str],
        *,
        to_display: bool,
    ) -> _BestTable: ...


class _Pandas(Protocol):
    def read_csv(self, path: object) -> object: ...


# One JSON-lines file per set, task, and length: each sample's question, target, and its
# prompt under each configuration.
def _prompts(data: Path, out: Path) -> None:
    """Load each staged hosted set with their ``datasets`` and format every prompt."""
    datasets = importlib.import_module("datasets")
    prompts = importlib.import_module("babilong.prompts")
    default = cast(Mapping[str, Mapping[str, str]], prompts.DEFAULT_PROMPTS)
    formatted = cast(Callable[..., str], prompts.get_formatted_input)
    template = cast(str, prompts.DEFAULT_TEMPLATE)
    load = cast(
        Callable[[str, str], Mapping[str, Iterator[Mapping[str, str]]]],
        datasets.load_dataset,
    )
    for hosted, lengths in HOSTED.items():
        for length in lengths:
            splits = load(str(data / hosted), length)
            for task in splits:
                path = out / hosted / f"{task}_{length}.jsonl"
                if path.exists():
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("w") as f:
                    for sample in splits[task]:
                        line: dict[str, str] = {
                            "question": sample["question"],
                            "target": sample["target"],
                        }
                        for configuration in PROMPT_CONFIGURATIONS:
                            parts = {
                                k: (default[task][k] if configuration == "yes" else "")
                                for k in ("instruction", "examples", "post_prompt")
                            }
                            line[configuration] = formatted(
                                sample["input"],
                                sample["question"],
                                parts["examples"],
                                parts["instruction"],
                                parts["post_prompt"],
                                template=template,
                            )
                        f.write(json.dumps(line) + "\n")


def _write(path: Path, value: object) -> None:
    """Write ``value`` as JSON."""
    path.write_text(json.dumps(value))


# Libraries are the installed packages (NumPy among them) and the standard library; the
# callers wanted are their scripts and ours, which run from checkouts.
def _call_site() -> str:
    """``file:line`` of the innermost caller outside this file, libraries, and our draws."""
    libraries = [Path(sysconfig.get_path(name)).resolve() for name in _LIBRARY_PATHS]
    # Not ``walk_stack(None)``: on 3.12, the export's floor, it starts frames up.
    return next(
        f"{path.name}:{line}"
        for frame, line in traceback.walk_stack(inspect.currentframe())
        if (path := Path(frame.f_code.co_filename).resolve()) != _THIS
        and not any(path.is_relative_to(root) for root in libraries)
        and not (path.name == "generation.py" and frame.f_code.co_name in _DRAW_METHODS)
    )


_LIBRARY_PATHS: Final = ("stdlib", "platstdlib", "purelib", "platlib")
"""``sysconfig`` paths of the standard library and installed packages."""


_DRAW_METHODS: Final = frozenset({"index", "indices", "uniform", "__call__"})


if __name__ == "__main__":
    dump(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
