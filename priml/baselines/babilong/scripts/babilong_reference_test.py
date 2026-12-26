"""Unit tests of the reference runner, against a fake BABILong checkout.

The runner drives booydar/babilong's own code in its own environment, which
CI does not have. Here a fake ``babilong`` package and fake ``datasets``,
``transformers``, ``nltk``, and ``pandas`` modules, written to ``tmp_path``,
stand in for theirs; each fake echoes what it was called with, so these tests
show the runner calls each piece as theirs is called and saves what it
returns. They prove nothing about their code.
"""

from __future__ import annotations

from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, Final, TypedDict, cast

import ast
import contextlib
import importlib
import json
import sys
import traceback

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.babilong.scripts import babilong_reference
from priml.baselines.babilong.scripts.babilong_reference import (
    DrawLog,
    LoggedGenerator,
    LoggedShuffle,
    PinnedGenerator,
    PinnedShuffle,
    pinned_value,
)
from priml.testing.imports import import_isolation


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator
    from pathlib import Path
    from types import FrameType


class _Drawn(TypedDict):
    """A saved draw log, as far as the tests read it."""

    samples: list[dict[str, object]]
    generators: list[int | None]
    draws: list[list[object]]
    splits: list[list[object]]
    sites: dict[str, int]


class _Generation(_Drawn):
    """A saved generation."""

    records: list[dict[str, str]]


class _Variant(_Drawn):
    """A saved variant."""

    error: str


UTILS: Final = """
import nltk
import numpy as np


class TaskDataset:
    def __init__(self, path, max_n_facts=None):
        lines = open(path).read().split("\\n")
        self.path = path
        self.fact_dataset = Frame(lines if max_n_facts is None else lines[:max_n_facts])

    def __len__(self):
        return len(self.fact_dataset.lines) - 1

    def __getitem__(self, ind):
        return {"facts": np.array(self.fact_dataset.lines[:ind]), "question": "q"}


class Frame:
    def __init__(self, lines):
        self.lines = lines

    def equals(self, other):
        return self.lines == other.lines


class SentenceSampler:
    def __init__(self, dataset, tokenizer, shuffle=False, random_seed=42, **kwargs):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.kwargs = kwargs
        self.gen = np.random.default_rng(seed=random_seed)


class NoiseInjectionDataset:
    def __init__(self, task_dataset, noise_sampler, tokenizer, sample_size=1024, **kwargs):
        self.task = task_dataset
        self.sampler = noise_sampler
        self.tokenizer = tokenizer
        self.size = sample_size
        self.kwargs = kwargs
        self.gen = np.random.default_rng(seed=42)

    def __getitem__(self, ind):
        if self.size == 120:
            raise IndexError("Unable to insert facts")
        text = self.sampler.dataset.rows["text"][int(self.sampler.gen.choice(2))]
        return {
            "background": nltk.PunktSentenceTokenizer().tokenize(text),
            "fact_positions": self.gen.choice(range(3), 2),
            "i": ind,
            "size": self.size,
            "task": self.task.path.split("/")[-1],
            "facts": len(self.task),
            "tokenizers": [self.tokenizer, self.sampler.tokenizer],
            "kwargs": sorted([*self.kwargs, *self.sampler.kwargs]),
        }

    def __len__(self):
        return 4
"""

CREATE_TASKS: Final = """
import json
import os
import sys

import datasets
import numpy as np
from transformers import AutoTokenizer

from babilong.babilong_utils import NoiseInjectionDataset, SentenceSampler, TaskDataset

out_folder = "./unused"
task_folder = "./unused/"
number_of_samples = 7

if __name__ == "__main__":
    message_lengths = [5, 6]
    names = ["a", "b"]
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    task = sys.argv[1]
    for name, length in zip(names, message_lengths):
        noise = datasets.load_dataset("pg19")["test"]
        sampler = SentenceSampler(noise, tokenizer=tokenizer, shuffle=True, random_seed=None)
        dataset = NoiseInjectionDataset(
            TaskDataset(task_folder + task + "_train.txt"), sampler, tokenizer, length
        )
        inds = list(range(len(dataset)))
        np.random.shuffle(inds)
        samples = [dataset[i] for i in inds[:number_of_samples]]
        os.makedirs(os.path.join(out_folder, task.split("_")[0]))
        with open(os.path.join(out_folder, task.split("_")[0], name + ".json"), "w") as f:
            json.dump(
                [
                    {
                        "input": str(s["i"]),
                        "question": sys.argv[0] + "|" + os.path.basename(os.getcwd()),
                        "target": str(length),
                    }
                    for s in samples
                ],
                f,
            )
"""

COLLECT_RESULTS: Final = """
import numpy as np
import pandas as pd


def compare_answers(target, output, question, task_labels):
    return target == output and question == "q" and task_labels == ["L"]


def get_model_results(results_path, tasks, lengths):
    files = sorted(results_path.glob("*.csv"))
    tasks = list(tasks) or ["qa1"]
    lengths = list(lengths) or ["0k"]
    accuracy = np.ones((len(tasks), 1)) * -1
    for path in files:
        rows = pd.read_csv(path)
        correct = [compare_answers(t, o, q, ["L"]) for t, o, q in rows]
        accuracy[0, 0] = 100 * sum(correct) / len(correct)
    return ({"cfg": accuracy} if files else {}), tasks, lengths


class Table:
    def __init__(self, fields):
        self.fields = fields

    def to_dict(self, orient):
        return {"orient": orient, **self.fields}


def get_results_table(model_name, results, tasks, lengths, to_display=True):
    return Table(
        {
            "name": model_name,
            "configurations": list(results),
            "tasks": tasks,
            "lengths": lengths,
            "display": to_display,
        },
    )
"""

PROMPTS: Final = """
DEFAULT_TEMPLATE = "{instruction}|{examples}|{post_prompt}|{context}|{question}"
DEFAULT_PROMPTS = {
    "qa1": {"instruction": "I", "examples": "E", "post_prompt": "P"},
    "qa2": {"instruction": "I2", "examples": "E2", "post_prompt": "P2"},
}


def get_formatted_input(context, question, examples, instruction, post_prompt, template):
    return template.format(
        instruction=instruction,
        examples=examples,
        post_prompt=post_prompt,
        context=context.strip(),
        question=question,
    )
"""

PG19: Final = """
class SplitGenerator:
    def __init__(self, name, gen_kwargs):
        self.name = name
        self.gen_kwargs = gen_kwargs


class Pg19:
    def _split_generators(self, dl_manager):
        names = dl_manager.download({"test": "data/test_files.txt"})["test"]
        files = {name.split("/")[1]: name for name in open(names).read().split()}
        downloaded = dl_manager.download(
            {"test": {k: "https://storage.googleapis.com/deepmind-gutenberg/" + v
                      for k, v in files.items()}},
        )["test"]
        return [SplitGenerator("train", {}), SplitGenerator("test", {"files": downloaded})]

    def _generate_examples(self, files):
        for key in sorted(files):
            text = open(files[key]).read()
            yield key, {"short_book_title": key, "publication_date": 1900, "url": "u", "text": text}
"""

LIBRARIES: Final = {
    "datasets": """
import json


class Dataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows["text"])

    @classmethod
    def from_dict(cls, rows):
        return cls(rows)


def load_dataset(path, length):
    return json.load(open(f"{path}/{length}.json"))
""",
    "transformers": """
class AutoTokenizer:
    from_pretrained = staticmethod(str)
""",
    "nltk": """
class PunktSentenceTokenizer:
    def tokenize(self, text):
        return [text[a:b] for a, b in self.span_tokenize(text)]

    def span_tokenize(self, text):
        start = 0
        for end in range(len(text)):
            if text[end] == ".":
                yield start, end + 1
                start = end + 2
""",
    "pandas": """
from pathlib import Path


def read_csv(path):
    return [row.split(",") for row in Path(path).read_text().split()]
""",
}
"""Fake ``datasets``, ``transformers``, ``nltk``, and ``pandas``: what theirs calls."""


@contextlib.contextmanager
def _fake_checkout(tmp_path: Path) -> Generator[Path]:
    """Write the fake checkout and fake libraries; restore imports afterwards."""
    root = tmp_path / "babilong"
    (root / "babilong").mkdir(parents=True)
    (root / "babilong" / "__init__.py").write_text("")
    (root / "babilong" / "babilong_utils.py").write_text(UTILS)
    (root / "babilong" / "collect_results.py").write_text(COLLECT_RESULTS)
    (root / "babilong" / "prompts.py").write_text(PROMPTS)
    (root / "data").mkdir()
    (root / "data" / "create_tasks.py").write_text(CREATE_TASKS)
    libraries = tmp_path / "libraries"
    libraries.mkdir()
    for name, source in LIBRARIES.items():
        (libraries / f"{name}.py").write_text(source)
    (libraries / "babilong.py").write_text(
        "raise ImportError('An installed babilong shadowed the checkout.')",
    )
    fakes = {"babilong", *LIBRARIES}
    with import_isolation():
        for name in [m for m in sys.modules if m.split(".")[0] in fakes]:
            del sys.modules[name]
        sys.path.insert(0, str(libraries))
        yield root


@pytest.fixture
def clone(tmp_path: Path) -> Generator[Path]:
    """Yield the fake checkout, its libraries first on the import path."""
    with _fake_checkout(tmp_path) as root:
        yield root


def test_the_installed_libraries_come_back_with_their_submodules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installed = {name: ModuleType(name) for name in ("pandas", "pandas.errors")}
    for name, module in installed.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = list(sys.path)
    with _fake_checkout(tmp_path):
        fake = importlib.import_module("pandas")
        assert fake.__file__ == str(tmp_path / "libraries" / "pandas.py")
        assert "pandas.errors" not in sys.modules
    assert {name: sys.modules.get(name) for name in installed} == installed
    assert sys.path == path


def _data(tmp_path: Path) -> Path:
    """Stage two books, the bAbI files, and a hosted set of two tasks."""
    data = tmp_path / "data"
    books = data / "pg19" / "test"
    books.mkdir(parents=True)
    (data / "pg19" / "test_files.txt").write_text("test/2.txt\ntest/1.txt\n")
    (books / "1.txt").write_text("One a. One b. One c.")
    (books / "2.txt").write_text("Two a. Two b.")
    (data / "pg19" / "pg19.py").write_text(PG19)
    babi = data / "tasks_1-20_v1-2" / "en-10k"
    babi.mkdir(parents=True)
    for task in babilong_reference.TASKS:
        for split in ("train", "test"):
            (babi / f"{task}_{split}.txt").write_text("1 a\n2 b\n3 c")
    (data / "babilong").mkdir()
    sample = {"input": " ctx ", "question": "Q?", "target": "T"}
    (data / "babilong" / "0k.json").write_text(
        json.dumps({"qa1": [sample, sample], "qa2": [sample]}),
    )
    return data


def test_pg19_runs_their_loader_over_the_staged_books(
    clone: Path,
    tmp_path: Path,
) -> None:
    del clone
    books = babilong_reference._pg19_test(_data(tmp_path))
    assert [(b["id"], b["text"]) for b in books] == [
        ("1.txt", "One a. One b. One c."),
        ("2.txt", "Two a. Two b."),
    ]


def test_dump_saves_every_part_from_their_code(
    clone: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    evals = clone.parent / "babilong_evals"
    (evals / "org" / "model").mkdir(parents=True)
    (evals / "org" / "model" / "qa1_0k_cfg.csv").write_text("a,a,q\nb,c,q\n")
    (evals / "org" / "README.md").write_text("not a model")
    (evals / ".git" / "hooks").mkdir(parents=True)
    (clone / "babilong_evals" / "org" / "empty").mkdir(parents=True)
    task = babilong_reference.TASKS[0]
    monkeypatch.setattr(babilong_reference, "TASKS", [task])
    # 8k, not generated natively, comes before 1k, which is.
    monkeypatch.setattr(babilong_reference, "LENGTHS", {"0k": 0, "8k": 8, "1k": 1000})
    monkeypatch.setattr(babilong_reference, "SAMPLES", {"0k": 3, "1k": 3, "8k": 2})
    monkeypatch.setattr(babilong_reference, "MAX_N_FACTS", [2, 5, 6, 1])
    monkeypatch.setattr(babilong_reference, "HOSTED", {"babilong": ("0k",)})
    argv = list(sys.argv)
    parts = ["pg19", "babi", "generation", "variants", "scores", "prompts"]
    babilong_reference.dump(clone, data, out, parts)
    assert sys.argv == argv
    books = json_loads((out / "pg19.json").read_text(), list[dict[str, object]])
    assert [b["text"] for b in books] == ["One a. One b. One c.", "Two a. Two b."]
    babi = json_loads((out / "babi.json").read_text(), dict[str, object])
    samples = [{"facts": ["1 a", "2 b"][:i], "question": "q"} for i in range(3)]
    assert babi == {
        f"{task}/{split}/{limit}": value
        for split in ("train", "test")
        for limit, value in (
            (None, {"len": 2, "samples": samples}),
            (2, {"len": 1, "samples": samples[:2]}),
            (5, {"len": 2, "samples": samples}),
            (6, "same"),
            (1, {"len": 0, "samples": samples[:1]}),
        )
    }
    generated = sorted(
        p.relative_to(out / "generation") for p in out.glob("generation/*/*")
    )
    assert [str(p) for p in generated] == [
        "native/qa1_0k.json",
        "native/qa1_1k.json",
        "pinned/qa1_0k.json",
        "pinned/qa1_1k.json",
        "pinned/qa1_8k.json",
    ]
    pinned = json_loads(
        (out / "generation" / "pinned" / "qa1_1k.json").read_text(),
        _Generation,
    )
    keys = [pinned_value(i) for i in range(4)]
    order = sorted(range(4), key=keys.__getitem__)
    # Theirs ran as its own script, from a scratch folder of ours.
    script, folder = pinned["records"][0]["question"].split("|")
    assert script == str(clone / "data" / "create_tasks.py")
    assert folder.startswith("babilong-reference-")
    assert pinned["records"] == [
        {"input": str(i), "question": f"{script}|{folder}", "target": "1000"}
        for i in order[:3]
    ]
    assert len(pinned["samples"]) == 3
    assert pinned["generators"] == [None, 42]
    assert pinned["draws"][0] == ["shuffle", -1, 4, 4]
    assert pinned["splits"][0] == [13, [[0, 6], [7, 13]]]
    assert {s.split(":")[0] for s in pinned["sites"]} == {
        "create_tasks.py",
        "babilong_utils.py",
    }
    native = json_loads(
        (out / "generation" / "native" / "qa1_0k.json").read_text(),
        _Generation,
    )
    assert native["generators"] == [babilong_reference.NATIVE_NOISE_SEED, 42]
    assert [r["target"] for r in native["records"]] == ["0"] * 3
    variants = json_loads((out / "variants.json").read_text(), dict[str, _Variant])
    assert variants["narrow"]["error"] == "Unable to insert facts"
    assert variants["in_order"]["error"] == ""
    first = variants["bounded"]["samples"][0]
    # The pinned first draw is odd: the second book, "2.txt" after "1.txt".
    assert pinned_value(0) % 2 == 1
    assert first["background"] == ["Two a.", "Two b."]
    assert first["fact_positions"] == [pinned_value(0) % 3, pinned_value(1) % 3]
    assert first["task"] == f"{babilong_reference.VARIANT_TASK}_test.txt"
    assert (first["facts"], first["size"]) == (2, 300)
    assert first["tokenizers"] == [str(data / "gpt2")] * 2
    assert first["kwargs"] == [
        "max_sentence_len",
        "min_sentence_len",
        "task_end_pct",
        "task_start_pct",
    ]
    assert variants["bounded"]["generators"] == [42, 42]
    scores = json_loads((out / "scores.json").read_text(), dict[str, dict[str, object]])
    assert sorted(scores) == [
        "babilong_evals@hf/org/model",
        "babilong_evals@repo/org/empty",
    ]
    model = scores["babilong_evals@hf/org/model"]
    assert model == {
        "files": {
            str(evals / "org" / "model" / "qa1_0k_cfg.csv"): {
                "rows": [["a", "a", "q", True], ["b", "c", "q", False]],
            },
        },
        "configurations": ["cfg"],
        "accuracy": {"cfg": [[50.0]] + [[-1.0]] * 19},
        "tasks": [f"qa{n}" for n in range(1, 21)],
        "lengths": ["0k"],
        "table_configurations": ["cfg"],
        "table_tasks": ["qa1"],
        "table_lengths": ["0k"],
        "table": {
            "orient": "split",
            "name": "model",
            "configurations": ["cfg"],
            "tasks": ["qa1"],
            "lengths": ["0k"],
            "display": False,
        },
    }
    assert scores["babilong_evals@repo/org/empty"]["table"] is None
    prompts = out / "prompts" / "babilong"
    prompted = (prompts / "qa2_0k.jsonl").read_text()
    assert json_loads(prompted, dict[str, str]) == {
        "question": "Q?",
        "target": "T",
        "yes": "I2|E2|P2|ctx|Q?",
        "no": "|||ctx|Q?",
    }
    # A second dump keeps what is saved and makes what is missing.
    (out / "generation" / "pinned" / "qa1_0k.json").write_text("kept")
    (out / "generation" / "pinned" / "qa1_8k.json").unlink()
    (prompts / "qa1_0k.jsonl").write_text("kept")
    (prompts / "qa2_0k.jsonl").unlink()
    babilong_reference.dump(clone, data, out, ["generation", "prompts"])
    assert (out / "generation" / "pinned" / "qa1_0k.json").read_text() == "kept"
    assert (out / "generation" / "pinned" / "qa1_8k.json").is_file()
    assert (prompts / "qa1_0k.jsonl").read_text() == "kept"
    assert (prompts / "qa2_0k.jsonl").read_text() == prompted
    with pytest.raises(ValueError, match="Unknown part 'x'"):
        babilong_reference.dump(clone, data, out, ["x"])


def test_a_split_that_is_not_its_spans_is_refused(clone: Path, tmp_path: Path) -> None:
    data = _data(tmp_path)
    books = babilong_reference._pg19_test(data)
    sys.path.insert(0, str(clone))
    (tmp_path / "libraries" / "nltk.py").write_text(
        LIBRARIES["nltk"].replace("return [text[a:b]", "return [text]  #"),
    )
    with pytest.raises(AssertionError, match="not its spans"):
        babilong_reference._create_tasks(
            clone,
            data,
            books,
            task=babilong_reference.TASKS[0],
            name="1k",
            value=1000,
            mode="pinned",
        )


def test_the_pinned_stream_is_one_linear_congruential_formula() -> None:
    assert [pinned_value(k) for k in range(3)] == [12_345, 1_103_527_590, 59_559_187]


def test_pinned_draws_follow_one_formula_per_generator() -> None:
    log = DrawLog()
    first, second = PinnedGenerator(log, None), PinnedGenerator(log, 42)
    assert first.choice(10) == pinned_value(0) % 10
    assert first.choice([5, 6, 7], 2).tolist() == [
        [5, 6, 7][pinned_value(1) % 3],
        [5, 6, 7][pinned_value(2) % 3],
    ]
    assert first.random() == pinned_value(3) / 2**31
    assert first.random() == pinned_value(4) / 2**31
    assert second.random() == pinned_value(0) / 2**31
    assert log.generators == [None, 42]
    assert log.draws == [
        ("choice", 0, 10, -1),
        ("choice", 0, 3, 2),
        ("random", 0, 0, -1),
        ("random", 0, 0, -1),
        ("random", 1, 0, -1),
    ]
    shuffle = PinnedShuffle(log)
    for start, size in ((0, 3), (3, 2), (5, 2)):
        items = list(range(10, 10 + size))
        shuffle.shuffle(items)
        keys = [pinned_value(start + i) for i in range(size)]
        assert items == [10 + i for i in sorted(range(size), key=keys.__getitem__)]


def test_logged_draws_are_numpy_s_own_and_logged() -> None:
    log = DrawLog()
    logged = LoggedGenerator(log, 3)
    generator = np.random.default_rng(3)
    assert logged.choice(9) == generator.choice(9)
    assert (
        logged.choice([4, 5, 6], 2).tolist() == generator.choice([4, 5, 6], 2).tolist()
    )
    assert logged.random() == float(generator.random())
    items, expected = [1, 2, 3, 4], [1, 2, 3, 4]
    LoggedShuffle(log, 5).shuffle(items)
    np.random.RandomState(5).shuffle(expected)
    assert items == expected
    assert LoggedGenerator(log, 4).number == 1
    assert log.generators == [3, 4]
    assert log.draws == [
        ("choice", 0, 9, -1),
        ("choice", 0, 3, 2),
        ("random", 0, 0, -1),
        ("shuffle", -1, 4, 4),
    ]


def test_the_overlay_replaces_only_literal_settings() -> None:
    source = "a = 1\nb = [2]\nc = f(3)\na, d = 4, 5\n"
    tree = babilong_reference._overlay(ast.parse(source), {"a": 10, "b": [20], "c": 30})
    assert ast.unparse(tree) == "a = 10\nb = [20]\nc = f(3)\na, d = (4, 5)"


@pytest.mark.parametrize("method", ["index", "indices", "uniform"])
def test_draws_are_counted_per_call_site_outside_our_draw_methods(method: str) -> None:
    log = DrawLog()
    code = compile(
        "for _ in range(2): log.record('x', 0, 1, 1)",
        "generation.py",
        "exec",
    )
    draw = compile(
        f"def {method}(log):\n    log.record('x', 0, 1, 1)\n",
        "generation.py",
        "exec",
    )
    namespace: dict[str, object] = {}
    exec(draw, namespace)  # noqa: S102 -- A frame named like our draw method.
    exec(code, {"log": log})  # noqa: S102 -- A frame in a file named like ours.
    cast("Callable[[DrawLog], None]", namespace[method])(log)
    ours, theirs = log.sites.items()
    assert ours == ("generation.py:1", 2)
    assert theirs[0].startswith("babilong_reference_test.py:")
    assert theirs[1] == 1


def test_the_call_site_walk_starts_at_its_own_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not where ``walk_stack(None)`` starts, which is frames up on 3.12."""
    starts: list[FrameType | None] = []
    walk = partial(_walk_noting, starts, traceback.walk_stack)
    monkeypatch.setattr(traceback, "walk_stack", walk)
    babilong_reference._call_site()
    assert [start and start.f_code.co_filename for start in starts] == [
        babilong_reference.__file__,
    ]


def _walk_noting(
    starts: list[FrameType | None],
    walk: Callable[[FrameType | None], Iterator[tuple[FrameType, int]]],
    start: FrameType | None,
) -> Iterator[tuple[FrameType, int]]:
    """Walk as ``walk_stack`` does, noting in ``starts`` the frame it starts at."""
    starts.append(start)
    return walk(start)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
