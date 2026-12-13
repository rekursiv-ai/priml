from __future__ import annotations

from pathlib import Path
from subprocess import CalledProcessError, CompletedProcess
from types import ModuleType
from typing import Final, cast
from urllib import request

import argparse
import gzip
import io
import itertools
import os
import random
import re
import shlex
import stat
import sys

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.ruler.scripts import ruler_reference
from priml.baselines.ruler.scripts.ruler_reference import (
    CountingRandom,
    CountingRandomState,
    DrawCounter,
)


_THIS: Final[Path] = Path(__file__).resolve()
_CWD: Final[Path] = _THIS.parent


class Recorder:
    """A stand-in that records each call and returns one value."""

    def __init__(self, returns: object = None) -> None:
        self.returns = returns
        self.calls: list[tuple[object, ...]] = []

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls.append((*args, *kwargs.values()))
        return self.returns


@pytest.fixture
def restored(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore every global a ``DrawCounter.install`` replaces, after the test."""
    namespace = cast(dict[str, object], vars(random))
    for name, value in list(namespace.items()):
        monkeypatch.setitem(namespace, name, value)
    for name in ("randint", "RandomState"):
        monkeypatch.setattr(np.random, name, cast(object, getattr(np.random, name)))
    monkeypatch.setattr(CountingRandom, "counter", None)
    monkeypatch.setattr(CountingRandomState, "counter", None)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))


DRAWS = """\
import json, random, sys
import numpy as np
random.seed(7)
drawn = [random.getrandbits(5) for _ in range(3)]
picked = random.Random(5).choices(["a", "b"], k=2)
die = random.randint(1, 6)
np.random.seed(3)
first = int(np.random.randint(10, high=99))
state = np.random.RandomState(3)
second = int(state.randint(10, high=99))
json.dump([drawn, picked, die, first, second], open(sys.argv[1], "w"))
"""
"""A script drawing through each module's functions and a new generator."""


@pytest.mark.usefixtures("restored")
def test_draws_are_counted_by_site_and_unchanged(tmp_path: Path) -> None:
    script = tmp_path / "draws.py"
    script.write_text(DRAWS)
    out = tmp_path / "out.json"
    flags = _flags(tmp_path, counts=tmp_path / "c.json", script=script, args=[str(out)])
    ruler_reference.run_counted(flags)
    assert isinstance(vars(random)["_inst"], CountingRandom)
    assert sys.argv == [str(script), str(out)]
    assert sys.path[0] == str(tmp_path)
    sites = json_loads((tmp_path / "c.json").read_text(), dict[str, int])
    assert sites["getrandbits@draws.py:4"] == 3
    assert sites["random@draws.py:5"] == 2
    assert sites["getrandbits@draws.py:6"] >= 1
    assert sites["randint@draws.py:8"] == sites["randint@draws.py:10"] == 1
    drawn, picked, die, first, second = json_loads(
        out.read_text(),
        tuple[list[int], list[str], int, int, int],
    )
    plain = random.Random.__mro__[1]
    reference = cast(random.Random, plain(7))
    assert drawn == [reference.getrandbits(5) for _ in range(3)]
    assert picked == cast(random.Random, plain(5)).choices(["a", "b"], k=2)
    assert die == reference.randint(1, 6)
    # The global generator seeded 3 and a fresh one seeded 3 draw alike.
    assert first == second


def test_a_draw_outside_any_caller_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ruler_reference, "_library", Recorder(returns=True))
    drawn = DrawCounter()
    drawn.count("random")
    assert drawn.sites == {"random@unknown": 1}


def test_uninstalled_counting_generators_count_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(CountingRandom, "counter", None)
    monkeypatch.setattr(CountingRandomState, "counter", None)
    assert CountingRandom(1).random() == CountingRandom(1).random()
    assert CountingRandomState(1).randint(5) == CountingRandomState(1).randint(5)


def _flags(tmp_path: Path, **values: object) -> ruler_reference.Flags:
    defaults: dict[str, object] = {
        "command": "generate",
        "clone": tmp_path / "clone",
        "corpora": tmp_path / "corpora",
        "tokenizer": tmp_path / "tok",
        "template": "Phi3",
        "out": tmp_path / "out",
        "lengths": [100, 200],
        "tasks": ["vt"],
        "num_samples": 2,
        "wonderwords": None,
        "predictions": tmp_path / "preds",
        "counts": None,
        "nemo_stub": False,
        "offline_essays": None,
        "split_pattern": None,
        "nltk_data": tmp_path / "nltk",
        "script": tmp_path / "script.py",
        "args": [],
    }
    namespace = type("Namespace", (), defaults | values)
    return cast(ruler_reference.Flags, namespace())


def _clone(tmp_path: Path) -> Path:
    json_dir = tmp_path / "clone" / "scripts" / "data" / "synthetic" / "json"
    json_dir.mkdir(parents=True)
    (json_dir / "english_words.json").write_text("theirs")
    (json_dir / "PaulGrahamEssays_URLs.txt").write_text("https://x.test/a.html\n")
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora" / "english_words.json").write_text("ours")
    (tmp_path / "corpora" / "squad.json").write_text("{}")
    return tmp_path / "clone"


def test_the_workdir_copies_their_scripts_and_links_the_staged_corpora(
    tmp_path: Path,
) -> None:
    _clone(tmp_path)
    paths = (tmp_path / "clone", tmp_path / "corpora", tmp_path / "out")
    ruler_reference.workdir(*paths)
    scripts = ruler_reference.workdir(*paths)
    json_dir = scripts / "data" / "synthetic" / "json"
    assert (json_dir / "english_words.json").read_text() == "ours"
    assert (json_dir / "squad.json").is_symlink()
    assert not (json_dir / "hotpotqa.json").exists()
    assert (
        tmp_path
        / "clone"
        / "scripts"
        / "data"
        / "synthetic"
        / "json"
        / "english_words.json"
    ).read_text() == "theirs"


def test_generate_runs_their_prepare_per_task_and_length(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clone(tmp_path)
    (tmp_path / "nltk" / "tokenizers" / "punkt").mkdir(parents=True)
    calls: list[tuple[list[str], Path, dict[str, str] | None]] = []

    def execute(
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None = None,
    ) -> CompletedProcess[str]:
        calls.append((argv, cwd, env))
        save = Path(argv[argv.index("--save_dir") + 1])
        (save / "vt" / "validation.jsonl").write_text("{}\n{}\n")
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ruler_reference, "_execute", execute)
    flags = _flags(tmp_path, wonderwords=tmp_path / "ww", split_pattern=r"\. ")
    ruler_reference.generate(flags)
    calls.clear()
    ruler_reference.generate(flags)
    out = tmp_path / "out"
    assert [argv for argv, _, _ in calls] == [
        ruler_reference.prepare_command(flags, task="vt", length=n, save=out / str(n))
        for n in (100, 200)
    ]
    _, cwd, env = calls[0]
    assert cwd == out / "workdir" / "scripts" / "data"
    assert env is not None
    assert env["PATH"].startswith(str(out / "bin"))
    assert env["NLTK_DATA"] == str(tmp_path / "nltk")
    assert env["RULER_COUNTS"] == str(out / "100" / "vt" / "counts.json")
    shim = out / "bin" / "python"
    command = shlex.join(
        [
            sys.executable,
            "-P",
            str(ruler_reference._THIS),
            "exec",
            "--wonderwords",
            str(tmp_path / "ww"),
            "--split-pattern",
            r"\. ",
            "--counts",
        ],
    )
    assert shim.read_text() == f'#!/bin/sh\nexec {command} "$RULER_COUNTS" "$@"\n'
    assert stat.S_IMODE(shim.stat().st_mode) == 0o755


def test_prepare_command_is_their_run_sh_call(tmp_path: Path) -> None:
    save = tmp_path / "s"
    assert ruler_reference.prepare_command(
        _flags(tmp_path),
        task="vt",
        length=100,
        save=save,
    ) == [
        sys.executable,
        "prepare.py",
        "--save_dir",
        str(save),
        "--benchmark",
        "synthetic",
        "--task",
        "vt",
        "--tokenizer_path",
        str(tmp_path / "tok"),
        "--tokenizer_type",
        "hf",
        "--max_seq_length",
        "100",
        "--model_template_type",
        "Phi3",
        "--num_samples",
        "2",
    ]


def test_the_environment_puts_the_shim_first_on_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shim, nltk, counts = tmp_path / "bin", tmp_path / "nltk", tmp_path / "c.json"
    monkeypatch.setenv("PATH", "/usr/bin")
    env = ruler_reference.environment(shim, nltk_data=nltk, counts=counts)
    assert env["PATH"] == f"{shim}{os.pathsep}/usr/bin"
    assert env["NLTK_DATA"] == str(nltk)
    assert env["RULER_COUNTS"] == str(counts)
    monkeypatch.delenv("PATH")
    env = ruler_reference.environment(shim, nltk_data=nltk, counts=counts)
    assert env["PATH"] == f"{shim}{os.pathsep}"


def test_generate_refuses_a_wrong_sample_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clone(tmp_path)
    (tmp_path / "nltk" / "tokenizers" / "punkt").mkdir(parents=True)
    monkeypatch.setattr(
        ruler_reference,
        "_execute",
        Recorder(CompletedProcess[str]([], 0, "out", "err")),
    )
    with pytest.raises(RuntimeError, match="vt at 100: 0 samples written, expected 2"):
        ruler_reference.generate(_flags(tmp_path))
    # No word-list or splitter flag: the shim passes only the counts file.
    shim = (tmp_path / "out" / "bin" / "python").read_text()
    assert shlex.split(shim.split("\n")[1])[5:] == ["--counts", "$RULER_COUNTS", "$@"]


def test_generate_refuses_to_let_nltk_download(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No punkt"):
        ruler_reference.generate(_flags(tmp_path))


def test_score_runs_their_evaluate_and_reads_its_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clone(tmp_path)
    preds = tmp_path / "preds"
    preds.mkdir()
    (preds / "vt.jsonl").touch()
    (preds / "qa_1.jsonl").touch()
    seen: list[list[str]] = []

    def execute(
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None = None,
    ) -> CompletedProcess[str]:
        seen.append(argv)
        assert cwd == tmp_path / "out" / "workdir" / "scripts" / "eval"
        assert env is not None
        assert env["NLTK_DATA"] == str(tmp_path / "nltk")
        (preds / "summary.csv").write_text(
            "0,1,2\nTasks,vt,qa_1\nScore,53.33,100.0\nNulls,1/3,0/3\n",
        )
        (preds / "submission.csv").write_text(
            'Task,ID,Prediction\nvt,0,"a\r\nb"\nqa_1,0,x\nvt,1,\n',
        )
        return CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(ruler_reference, "_execute", execute)
    ruler_reference.score(_flags(tmp_path, command="score"))
    assert seen == [
        [
            sys.executable,
            "-P",
            str(ruler_reference._THIS),
            "exec",
            "--nemo-stub",
            str(tmp_path / "out" / "workdir" / "scripts" / "eval" / "evaluate.py"),
            "--data_dir",
            str(preds),
            "--benchmark",
            "synthetic",
        ],
    ]
    assert json_loads((tmp_path / "out" / "scores.json").read_text()) == {
        "vt": {"score": 53.33, "nulls": "1/3", "predictions": ["a\r\nb", ""]},
        "qa_1": {"score": 100.0, "nulls": "0/3", "predictions": ["x"]},
    }


def test_one_task_s_summary_is_named_after_it(tmp_path: Path) -> None:
    """Their ``write_evaluation`` names a lone task's file ``summary-<task>.csv``."""
    (tmp_path / "vt.jsonl").touch()
    (tmp_path / "summary-vt.csv").write_text("0,1\nTasks,vt\nScore,40.0\nNulls,2/3\n")
    (tmp_path / "submission.csv").write_text("Task,ID,Prediction\nvt,0,a\n")
    assert ruler_reference.read_scores(tmp_path) == {
        "vt": {"score": 40.0, "nulls": "2/3", "predictions": ["a"]},
    }


def test_a_summary_with_a_missing_cell_is_refused(tmp_path: Path) -> None:
    (tmp_path / "vt.jsonl").touch()
    (tmp_path / "qa_1.jsonl").touch()
    (tmp_path / "summary.csv").write_text(
        "0,1,2\nTasks,vt,qa_1\nScore,1,2\nNulls,0/3\n",
    )
    (tmp_path / "submission.csv").write_text("Task,ID,Prediction\n")
    with pytest.raises(ValueError, match="zip"):
        ruler_reference.read_scores(tmp_path)


def test_essays_runs_their_download_offline_in_its_own_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clone(tmp_path)
    execute = Recorder(CompletedProcess[str]([], 0))
    monkeypatch.setattr(ruler_reference, "_execute", execute)
    flags = _flags(tmp_path, command="essays")
    ruler_reference.essays(flags)
    ruler_reference.essays(flags)
    argv, cwd = cast(tuple[list[str], Path], execute.calls[-1])
    assert cwd == tmp_path / "out" / "essays"
    assert (cwd / "PaulGrahamEssays_URLs.txt").exists()
    json_dir = tmp_path / "out" / "workdir" / "scripts" / "data" / "synthetic" / "json"
    assert argv == [
        sys.executable,
        "-P",
        str(ruler_reference._THIS),
        "exec",
        "--offline-essays",
        str(tmp_path / "corpora" / "raw" / "essays"),
        str(json_dir / "download_paulgraham_essay.py"),
    ]


def test_pinned_pages_are_served_decoded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(request, "urlopen", request.urlopen)
    (tmp_path / "html").mkdir()
    (tmp_path / "repo").mkdir()
    (tmp_path / "html" / "a.html").write_bytes(gzip.compress(b"<p>A</p>"))
    (tmp_path / "repo" / "b.txt").write_bytes(b"B")
    ruler_reference.serve_pinned_pages(tmp_path)
    with cast(io.BytesIO, request.urlopen("http://x.test/a.html")) as page:
        assert page.read() == b"<p>A</p>"
    with cast(io.BytesIO, request.urlopen("https://g.test/raw/b.txt")) as text:
        assert text.read() == b"B"


@pytest.mark.usefixtures("restored")
def test_a_script_can_run_with_every_stand_in_and_no_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(request, "urlopen", request.urlopen)
    for package, module in (("wonderwords", "random_word"), ("nltk", "tokenize")):
        parent, child = ModuleType(package), ModuleType(f"{package}.{module}")
        vars(parent)[module] = child
        monkeypatch.setitem(sys.modules, package, parent)
        monkeypatch.setitem(sys.modules, f"{package}.{module}", child)
    (tmp_path / "ww").mkdir()
    (tmp_path / "ww" / "nounlist.txt").write_text("owl \nant\n")
    (tmp_path / "html").mkdir()
    (tmp_path / "html" / "a.html").write_bytes(b"<p>A</p>")
    script = tmp_path / "use.py"
    script.write_text(
        "import sys\n"
        "from urllib.request import urlopen\n"
        "from nemo.collections.asr.parts.utils.manifest_utils import read_manifest\n"
        "from nltk.tokenize import sent_tokenize\n"
        "from wonderwords import random_word\n"
        "if __name__ == '__main__':\n"
        "    out = [\n"
        "        sent_tokenize('A. B'),\n"
        "        random_word._get_words_from_text_file('nounlist.txt'),\n"
        "        urlopen('https://x.test/a.html').read(),\n"
        "    ]\n"
        "    open(sys.argv[1], 'w').write(repr(out))\n",
    )
    flags = _flags(
        tmp_path,
        command="exec",
        script=script,
        args=[str(tmp_path / "o")],
        nemo_stub=True,
        wonderwords=tmp_path / "ww",
        offline_essays=tmp_path,
        split_pattern=r"(?<=\.)\s+",
    )
    before = set(sys.modules)
    try:
        ruler_reference.run_counted(flags)
    finally:
        for name in set(sys.modules) - before:
            del sys.modules[name]
    assert (tmp_path / "o").read_text() == "[['A.', 'B'], ['owl', 'ant'], b'<p>A</p>']"


def test_the_nemo_stand_in_reads_and_writes_json_lines(tmp_path: Path) -> None:
    modules = ruler_reference.nemo_stub()
    assert list(modules) == [
        "nemo",
        "nemo.collections",
        "nemo.collections.asr",
        "nemo.collections.asr.parts",
        "nemo.collections.asr.parts.utils",
        "nemo.collections.asr.parts.utils.manifest_utils",
    ]
    assert [module.__name__ for module in modules.values()] == list(modules)
    manifest_utils = vars(modules["nemo.collections.asr.parts.utils.manifest_utils"])
    assert manifest_utils["read_manifest"] is ruler_reference.read_manifest
    assert manifest_utils["write_manifest"] is ruler_reference.write_manifest
    path = tmp_path / "m.jsonl"
    ruler_reference.write_manifest(path, [{"a": 1}, [2]])
    path.write_text(path.read_text() + "\n")
    assert ruler_reference.read_manifest(path) == [{"a": 1}, [2]]


@pytest.mark.parametrize("command", ["generate", "score", "essays", "exec"])
def test_run_dispatches_each_command(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorders = {
        name: Recorder() for name in ("generate", "score", "essays", "run_counted")
    }
    for name, recorder in recorders.items():
        monkeypatch.setattr(ruler_reference, name, recorder)
    common = ["--clone", "c", "--corpora", "d", "--out", "o"]
    argv = {
        "generate": [
            "generate",
            *common,
            "--tokenizer",
            "t",
            "--lengths",
            "1",
            "--tasks",
            "vt",
        ],
        "score": ["score", *common, "--predictions", "p"],
        "essays": ["essays", *common],
        "exec": ["exec", "--counts", "c.json", "s.py", "--flag", "x"],
    }[command]
    ruler_reference.run(argv)
    called = [name for name, recorder in recorders.items() if recorder.calls]
    assert called == [{"exec": "run_counted"}.get(command, command)]
    ((flags,),) = recorders[called[0]].calls
    assert cast(ruler_reference.Flags, flags).command == command


def test_help_shows_the_module_docstring(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit, match="0"):
        ruler_reference.run(["--help"])
    summary = (ruler_reference.__doc__ or "").splitlines()[0]
    assert summary in " ".join(capsys.readouterr().out.split())


def _help(argv: list[str], capsys: pytest.CaptureFixture[str]) -> list[str]:
    """Return the lines ``--help`` prints for ``argv``, unwrapped by a wide terminal."""
    with pytest.raises(SystemExit, match="0"):
        ruler_reference.run([*argv, "--help"])
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize("command", ["generate", "score", "essays", "exec"])
def test_every_command_and_flag_has_help(
    command: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each ``--help`` entry has help: after two spaces, or on the next, deeper line."""
    monkeypatch.setenv("COLUMNS", "300")
    listed = [line for line in _help([], capsys) if line.startswith(f"    {command} ")]
    assert len(listed) == 1
    assert re.fullmatch(rf"    {command} {{2,}}\S.*", listed[0])
    lines = [*_help([command], capsys), ""]
    entries = [
        (line, after)
        for line, after in itertools.pairwise(lines)
        if re.match(r"  [-\w]", line) and not line.startswith("  -h, --help")
    ]
    assert len(entries) >= 2
    bare = [
        line
        for line, after in entries
        if not re.fullmatch(r"  \S.*? {2,}\S.*", line)
        and not re.match(r" {3,}\S", after)
    ]
    assert bare == []


COMMON: Final = ["--clone", "c", "--corpora", "d", "--out", "o"]
"""The flags every command but ``exec`` requires."""

GENERATE: Final = [
    "generate",
    *COMMON,
    "--tokenizer",
    "t",
    "--lengths",
    "4",
    "8",
    "--tasks",
    "vt",
    "qa_1",
]
"""A ``generate`` with only its required flags."""


def _parsed(argv: list[str]) -> dict[str, object]:
    parser = argparse.ArgumentParser()
    ruler_reference._add_arguments(parser)
    return cast(dict[str, object], vars(parser.parse_args(argv)))


@pytest.mark.parametrize(
    ("argv", "parsed"),
    [
        (
            GENERATE,
            {
                "split_pattern": None,
                "tokenizer": Path("t"),
                "template": "base",
                "lengths": [4, 8],
                "tasks": ["vt", "qa_1"],
                "num_samples": 500,
                "wonderwords": None,
                "nltk_data": Path("/opt/scratch/datasets/ruler/nltk_data"),
            },
        ),
        (
            [
                *GENERATE,
                "--split-pattern",
                "x",
                "--template",
                "Phi3",
                "--num-samples",
                "3",
                "--wonderwords",
                "w",
                "--nltk-data",
                "n",
            ],
            {
                "split_pattern": "x",
                "tokenizer": Path("t"),
                "template": "Phi3",
                "lengths": [4, 8],
                "tasks": ["vt", "qa_1"],
                "num_samples": 3,
                "wonderwords": Path("w"),
                "nltk_data": Path("n"),
            },
        ),
        (
            ["score", *COMMON, "--predictions", "p"],
            {
                "predictions": Path("p"),
                "nltk_data": Path("/opt/scratch/datasets/ruler/nltk_data"),
            },
        ),
        (
            ["essays", *COMMON],
            {"nltk_data": Path("/opt/scratch/datasets/ruler/nltk_data")},
        ),
    ],
)
def test_commands_parse_to_typed_flags(
    argv: list[str],
    parsed: dict[str, object],
) -> None:
    assert _parsed(argv) == {
        "command": argv[0],
        "clone": Path("c"),
        "corpora": Path("d"),
        "out": Path("o"),
        **parsed,
    }


def test_exec_takes_the_script_and_everything_after_it() -> None:
    assert _parsed(
        [
            "exec",
            "--counts",
            "c.json",
            "--nemo-stub",
            "--wonderwords",
            "w",
            "--offline-essays",
            "e",
            "--split-pattern",
            "x",
            "s.py",
            "--flag",
            "y",
        ],
    ) == {
        "command": "exec",
        "counts": Path("c.json"),
        "nemo_stub": True,
        "wonderwords": Path("w"),
        "offline_essays": Path("e"),
        "split_pattern": "x",
        "script": Path("s.py"),
        "args": ["--flag", "y"],
    }
    assert _parsed(["exec", "s.py"]) == {
        "command": "exec",
        "counts": None,
        "nemo_stub": False,
        "wonderwords": None,
        "offline_essays": None,
        "split_pattern": None,
        "script": Path("s.py"),
        "args": [],
    }


@pytest.mark.parametrize(
    ("argv", "flag"),
    [
        *((GENERATE, flag) for flag in ("--clone", "--corpora", "--out")),
        *((GENERATE, flag) for flag in ("--tokenizer", "--lengths", "--tasks")),
        (["score", *COMMON, "--predictions", "p"], "--predictions"),
    ],
)
def test_a_missing_required_flag_is_refused(argv: list[str], flag: str) -> None:
    start = argv.index(flag)
    end = start + 2 + (flag in {"--lengths", "--tasks"})
    with pytest.raises(SystemExit, match="2"):
        _parsed(argv[:start] + argv[end:])


def test_a_command_is_required() -> None:
    with pytest.raises(SystemExit, match="2"):
        _parsed([])


def test_execute_runs_a_command_and_raises_on_failure(tmp_path: Path) -> None:
    ok = tmp_path / "ok.py"
    ok.write_text("import os\nprint(os.getcwd(), os.environ['RULER_PROBE'])\n")
    bad = tmp_path / "bad.py"
    bad.write_text("raise SystemExit(3)\n")
    env = {**os.environ, "RULER_PROBE": "x"}
    assert (
        ruler_reference._execute(
            [sys.executable, str(ok)],
            cwd=tmp_path,
            env=env,
        ).stdout
        == f"{tmp_path.resolve()} x\n"
    )
    with pytest.raises(CalledProcessError, match="returned non-zero exit status 3"):
        ruler_reference._execute([sys.executable, str(bad)], cwd=tmp_path)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
