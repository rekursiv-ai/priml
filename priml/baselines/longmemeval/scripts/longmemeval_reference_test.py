"""Unit tests of the reference RUNNER, not of the reference.

The runner drives the authors' clone in its own environment, which CI does
not have. Here a stand-in clone (a few lines per entry point, written into
``tmp_path``) plays their modules, so these tests show only that each stage
calls the entry point it names, with the arguments, patches, and captures it
claims, and saves what it measured where the parity script reads it.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final, TypedDict, cast

import contextlib
import importlib
import json
import multiprocessing
import sys

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.longmemeval.data import Instance
from priml.baselines.longmemeval.scripts import longmemeval_reference
from priml.baselines.longmemeval.scripts.longmemeval_reference import (
    CharEncoding,
    PromptSetting,
)
from priml.baselines.longmemeval.testing import tiny_instances
from priml.testing.golden import assert_text_golden
from priml.testing.imports import import_isolation


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    from numpy.typing import NDArray


class _Hypothesis(TypedDict):
    question_id: str


class _Request(TypedDict):
    model: str
    messages: list[dict[str, str]]


RETRIEVAL: Final = """
import argparse, json, multiprocessing as mp
from rank_bm25 import BM25Okapi

def parse_args():
    parser = argparse.ArgumentParser()
    for name in ("--in_file", "--out_dir", "--outfile_prefix", "--retriever", "--granularity"):
        parser.add_argument(name)
    return parser.parse_args()

def score(chunk):
    return [list(BM25Okapi(chunk).get_scores(["a"]))]

def main(args):
    mp.set_start_method("spawn")
    pool = mp.Pool(10)
    found = [d for d in pool.imap_unordered(score, [["a b"], ["a"]])]
    pool.close()
    log = f"{args.out_dir}/{args.outfile_prefix}_retrievallog_{args.granularity}_{args.retriever}"
    with open(log, "w") as out:
        out.write(args.in_file + "\\n")
    print(json.dumps({"session": {"found": found}}), mp.current_process().name)
    print(argparse.ArgumentParser().prog)
"""

PRINTER: Final = """
import os, sys
if __name__ == "__main__":
    print('printed', os.path.basename(sys.argv[0]), sys.argv[1:])
"""

BM25: Final = """
import numpy as np

class BM25Okapi:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, query):
        return np.arange(len(self.corpus), dtype=np.float64) + len(query)
"""

EVALUATE: Final = """
import json, os, sys
from openai import OpenAI
if __name__ == "__main__":
    client = OpenAI(api_key="key", base_url=None)
    references = {e["question_id"]: e for e in json.load(open(sys.argv[3]))}
    for line in open(sys.argv[2]):
        entry = json.loads(line)
        question = references[entry["question_id"]]["question"]
        reply = client.chat.completions.create(
            model=sys.argv[1],
            messages=[{"role": "user", "content": question + entry["hypothesis"]}],
            n=1,
        )
        print(reply.choices[0].message.content)
    print(os.path.basename(sys.argv[0]))
    open(sys.argv[2] + ".eval-results-gpt-4o", "w").write("log\\n")
"""

GENERATION: Final = """
def prepare_prompt(entry, retriever_type, topk_context, useronly, history_format, cot,
                   tokenizer, tokenizer_backend, max_retrieval_length,
                   merge_key_expansion_into_value, con=False, con_client=None,
                   con_model=None):
    if retriever_type == "orig-turn":
        raise TypeError("refused")
    if con:
        con_client.chat.completions.create(
            model=con_model, messages=[{"role": "user", "content": "note me"}]
        )
    ranked = [i["corpus_id"] for i in entry["retrieval_results"]["ranked_items"]]
    print("ignored")
    sessions = len(entry["haystack_sessions"])
    entry["haystack_sessions"].clear()
    return "|".join([entry["question_id"], str(sessions), retriever_type, str(topk_context),
                     str(useronly), history_format, str(cot), tokenizer_backend,
                     str(max_retrieval_length), merge_key_expansion_into_value,
                     tokenizer.decode(tokenizer.encode("ab", allowed_special=set())),
                     ",".join(ranked)])
"""


def _clone(root: Path, files: dict[str, str]) -> Path:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


_CLONE_MODULES: Final = frozenset({"src", "rank_bm25"})
"""Top-level names the stand-in clone defines; earlier ones are set aside."""


@contextlib.contextmanager
def _clone_imports() -> Generator[Callable[[Path], None]]:
    """Yield a function putting a stand-in clone first; drop its modules on exit."""

    def prepend(clone: Path) -> None:
        sys.path.insert(0, str(clone))

    with import_isolation():
        for name in [m for m in sys.modules if m.split(".")[0] in _CLONE_MODULES]:
            del sys.modules[name]
        yield prepend


@pytest.fixture
def isolated(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[[Path], None]]:
    """Yield a function putting a stand-in clone first on a restored import path."""
    monkeypatch.setattr(multiprocessing.current_process(), "name", "MainProcess")
    with _clone_imports() as prepend:
        yield prepend


def test_the_clone_s_modules_and_path_are_gone_afterwards(tmp_path: Path) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/__init__.py": "",
            "src/generation/__init__.py": "",
            "src/generation/run_generation.py": GENERATION,
            "rank_bm25.py": BM25,
        },
    )
    path = list(sys.path)
    before = {
        m: sys.modules[m] for m in sys.modules if m.split(".")[0] in _CLONE_MODULES
    }
    with _clone_imports() as prepend:
        prepend(clone)
        importlib.import_module("src.generation.run_generation")
        importlib.import_module("rank_bm25")
        assert sys.modules["src"].__file__ == str(clone / "src" / "__init__.py")
    after = {
        m: sys.modules[m] for m in sys.modules if m.split(".")[0] in _CLONE_MODULES
    }
    assert after == before
    assert sys.path == path


def test_prompt_settings_per_file() -> None:
    oracle = longmemeval_reference.prompt_settings("original_oracle")
    assert len(oracle) == 7 * 2 * 2 * 2 + 7 * 2 + 4
    assert len({s.name for s in oracle}) == len(oracle)
    assert all(
        type(v) is type(d) for s in oracle for v, d in zip(s, oracle[0], strict=True)
    )
    assert_text_golden(
        test_file=__file__,
        name="prompt_settings",
        rendered="\n".join(s.name for s in oracle),
    )
    assert longmemeval_reference.prompt_settings("cleaned_s") == [
        PromptSetting(
            "orig-session",
            "json",
            False,
            True,
            1000,
            False,
            longmemeval_reference.NO_LIMIT,
        ),
        PromptSetting(
            "orig-turn",
            "nl",
            True,
            False,
            50,
            False,
            longmemeval_reference.NO_LIMIT,
        ),
    ]
    assert longmemeval_reference.prompt_settings("original_m") == []


def test_the_stand_ins_are_deterministic() -> None:
    q1, q2_abs, _ = tiny_instances()
    assert longmemeval_reference.hypothesis(0, q1) == (
        "Hypothesis 0 {x}: the answer is something else. Ünïcödé ✓"
    )
    assert (
        longmemeval_reference.hypothesis(4, q2_abs)
        == "Hypothesis 4 {x}: the answer is 3. Ünïcödé ✓"
    )
    assert longmemeval_reference.hypothesis(3, q1) == (
        "Hypothesis 3 {x}: the answer is something else. Ünïcödé ✓"
    )
    assert [longmemeval_reference.judge_reply("x" * n) for n in range(5)] == [
        "Yes.",
        "no",
        " YES, mostly",
        "No, it is not.",
        "Yes.",
    ]
    assert longmemeval_reference.note_reply("abc") == "  note 3: abc  "
    assert longmemeval_reference.note_reply("a" * 30) == f"  note 30: {'a' * 24}  "
    encoding = CharEncoding()
    assert encoding.encode("Aé", allowed_special={"x"}) == [65, 233]
    assert encoding.decode([65, 233]) == "Aé"


def test_dump_runs_the_stage_on_each_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated: Callable[[Path], None],
) -> None:
    del isolated
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(longmemeval_reference, "_retrieval", _recorder(calls, "r"))
    monkeypatch.setattr(longmemeval_reference, "_judge", _recorder(calls, "j"))
    monkeypatch.setattr(longmemeval_reference, "_prompts", _recorder(calls, "p"))
    for stage in ("retrieval", "judge", "prompts", "judge"):
        longmemeval_reference.dump(
            tmp_path / "clone",
            tmp_path / "data",
            tmp_path / "out",
            stage,
            ["original_m"],
        )
    assert calls == [
        ("r", "clone", "longmemeval_m", "retrieval", "original_m", "session"),
        ("r", "clone", "longmemeval_m", "retrieval", "original_m", "turn"),
        ("j", "clone", "longmemeval_m", "judge", "original_m"),
        ("p", "longmemeval_m", "retrieval", "prompts", "original_m"),
        ("j", "clone", "longmemeval_m", "judge", "original_m"),
    ]
    assert sys.path[0] == str(tmp_path / "clone")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "judge",
        "prompts",
        "retrieval",
    ]


def test_retrieval_runs_their_main_in_process_and_saves_scores(
    tmp_path: Path,
    isolated: Callable[[Path], None],
) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/__init__.py": "",
            "src/retrieval/__init__.py": "",
            "src/retrieval/run_retrieval.py": RETRIEVAL,
            "src/evaluation/print_retrieval_metrics.py": PRINTER,
            "rank_bm25.py": BM25,
        },
    )
    isolated(clone)
    target = tmp_path / "retrieval"
    target.mkdir()
    pool, start = multiprocessing.Pool, multiprocessing.set_start_method
    longmemeval_reference._retrieval(
        clone,
        tmp_path / "data.json",
        target,
        "original_s",
        "turn",
    )
    assert (multiprocessing.Pool, multiprocessing.set_start_method) == (pool, start)
    log = target / "original_s_retrievallog_turn_flat-bm25"
    assert log.read_text() == f"{tmp_path / 'data.json'}\n"
    stdout = (target / "original_s_turn.stdout").read_text()
    assert stdout.startswith(
        '{"session": {"found": [[[1.0]], [[1.0]]]}} InlineWorker-1\nrun_retrieval.py\n',
    )
    assert "numpy_version" in stdout
    saved = cast(
        "Mapping[str, NDArray[np.float64]]",
        np.load(target / "original_s_turn_scores.npz"),
    )
    assert np.array_equal(saved["scores"], np.array([1.0, 1.0]))
    assert np.array_equal(saved["lengths"], np.array([1, 1]))
    assert (target / "original_s_turn.printed").read_text() == (
        f"printed print_retrieval_metrics.py ['{log}']\n"
    )


def test_judge_records_every_request_and_prints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated: Callable[[Path], None],
) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/evaluation/evaluate_qa.py": EVALUATE,
            "src/evaluation/print_qa_metrics.py": PRINTER,
        },
    )
    isolated(clone)
    openai = ModuleType("openai")
    monkeypatch.setattr(openai, "OpenAI", object, raising=False)
    monkeypatch.setitem(sys.modules, "openai", openai)
    data = tmp_path / "data.json"
    data.write_text(json.dumps(tiny_instances()[:2]))
    target = tmp_path / "judge"
    target.mkdir()
    longmemeval_reference._judge(clone, data, target, "cleaned_oracle")
    hypotheses = (target / "cleaned_oracle.hypotheses.jsonl").read_text().splitlines()
    assert [json_loads(line, _Hypothesis)["question_id"] for line in hypotheses] == [
        "q1",
        "q2_abs",
    ]
    requests = [
        json_loads(line, _Request)
        for line in (target / "cleaned_oracle.requests.jsonl").read_text().splitlines()
    ]
    assert [r["model"] for r in requests] == ["gpt-4o", "gpt-4o"]
    contents = [
        instance["question"] + longmemeval_reference.hypothesis(index, instance)
        for index, instance in enumerate(tiny_instances()[:2])
    ]
    assert [r["messages"][0]["content"] for r in requests] == contents
    replies = [longmemeval_reference.judge_reply(c) for c in contents]
    assert (target / "cleaned_oracle.stdout").read_text() == (
        "\n".join([*replies, "evaluate_qa.py"]) + "\n"
    )
    assert vars(openai)["OpenAI"] is object
    printed = (target / "cleaned_oracle.printed").read_text()
    assert printed == (
        "printed print_qa_metrics.py "
        f"['{target}/cleaned_oracle.hypotheses.jsonl.eval-results-gpt-4o', "
        f"'{data}']\n"
    )


def test_prompts_call_prepare_prompt_on_fresh_copies(
    tmp_path: Path,
    isolated: Callable[[Path], None],
) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/__init__.py": "",
            "src/generation/__init__.py": "",
            "src/generation/run_generation.py": GENERATION,
        },
    )
    isolated(clone)
    data = tmp_path / "data.json"
    data.write_text(json.dumps(tiny_instances()[:2]))
    retrieval = tmp_path / "retrieval"
    retrieval.mkdir()
    for granularity, ids in (("session", ["f_1", "answer_a1"]), ("turn", ["f_1_1"])):
        entry = {
            "question_id": "q1",
            "retrieval_results": {"ranked_items": [{"corpus_id": i} for i in ids]},
        }
        log = retrieval / f"cleaned_s_retrievallog_{granularity}_flat-bm25"
        log.write_text(json.dumps(entry) + "\n")
    target = tmp_path / "prompts"
    for _ in range(2):
        longmemeval_reference._prompts(data, retrieval, target, "cleaned_s")
    first = (
        target / "cleaned_s" / "orig-session.json.u0.c1.k1000.n0.b1000000000.jsonl"
    ).read_text()
    assert [json_loads(line, dict[str, object]) for line in first.splitlines()] == [
        {
            "question_id": "q1",
            "prompt": "q1|3|orig-session|1000|False|json|True|openai|1000000000|none|"
            "ab|f_1,answer_a1",
            "requests": [],
        },
        {
            "question_id": "q2_abs",
            "prompt": "q2_abs|2|orig-session|1000|False|json|True|openai|1000000000|"
            "none|ab|",
            "requests": [],
        },
    ]
    assert first.endswith("}\n")
    second = (
        target / "cleaned_s" / "orig-turn.nl.u1.c0.k50.n0.b1000000000.jsonl"
    ).read_text()
    assert json_loads(second.splitlines()[0], dict[str, object]) == {
        "question_id": "q1",
        "error": "TypeError",
        "requests": [],
    }
    assert json_loads(data.read_text(), list[Instance])[0]["haystack_sessions"]
    longmemeval_reference._prompts(data, retrieval, target, "original_m")
    assert not (target / "original_m").exists()


def test_each_setting_reads_a_fresh_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated: Callable[[Path], None],
) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/__init__.py": "",
            "src/generation/__init__.py": "",
            "src/generation/run_generation.py": GENERATION,
        },
    )
    isolated(clone)
    data = tmp_path / "data.json"
    data.write_text(json.dumps(tiny_instances()[:1]))
    retrieval = tmp_path / "retrieval"
    retrieval.mkdir()
    for granularity in ("session", "turn"):
        log = retrieval / f"original_oracle_retrievallog_{granularity}_flat-bm25"
        log.write_text("")
    settings = [
        PromptSetting("no-retrieval", "json", False, False, 3, False, 9),
        PromptSetting("no-retrieval", "nl", False, False, 3, False, 9),
    ]
    monkeypatch.setattr(
        longmemeval_reference,
        "prompt_settings",
        {"original_oracle": settings}.__getitem__,
    )
    longmemeval_reference._prompts(data, retrieval, tmp_path / "out", "original_oracle")
    second = tmp_path / "out" / "original_oracle" / f"{settings[1].name}.jsonl"
    assert json_loads(second.read_text(), dict[str, object])["prompt"] == (
        "q1|3|no-retrieval|3|False|nl|False|openai|9|none|ab|"
    )


def test_run_restores_argv_and_returns_the_output() -> None:
    saved = sys.argv
    assert longmemeval_reference._run(lambda: print(sys.argv), ["x", "y"]) == (
        "['x', 'y']\n"
    )
    assert sys.argv is saved


def test_a_prompt_with_notes_records_the_note_requests(
    tmp_path: Path,
    isolated: Callable[[Path], None],
) -> None:
    clone = _clone(
        tmp_path / "clone",
        {
            "src/__init__.py": "",
            "src/generation/__init__.py": "",
            "src/generation/run_generation.py": GENERATION,
        },
    )
    isolated(clone)
    module = importlib.import_module("src.generation.run_generation")
    entry: dict[str, object] = {
        "question_id": "q",
        "haystack_sessions": [],
        "retrieval_results": {"ranked_items": []},
    }
    setting = PromptSetting("flat-turn", "nl", False, True, 5, True, 7)
    record = longmemeval_reference._prompt(
        cast("longmemeval_reference._Generation", module),
        entry,
        setting,
    )
    assert record["requests"] == [
        {"model": "reader-model", "messages": [{"role": "user", "content": "note me"}]},
    ]
    assert record["prompt"] == "q|0|flat-turn|5|False|nl|True|openai|7|none|ab|"


class _Owner:
    def __init__(self) -> None:
        self.value = 1


def _fail_while_patched(owner: _Owner) -> None:
    with longmemeval_reference._patched(owner, "value", 2):
        assert owner.value == 2
        raise RuntimeError


def test_patched_restores_after_an_error() -> None:
    owner = _Owner()
    with pytest.raises(RuntimeError):
        _fail_while_patched(owner)
    assert owner.value == 1
    longmemeval_reference._ignore(1, key=2)


def _recorder(calls: list[tuple[str, ...]], tag: str) -> Callable[..., None]:
    def record(*args: object) -> None:
        calls.append((tag, *(a.name if isinstance(a, Path) else str(a) for a in args)))

    return record


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
