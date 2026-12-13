"""Unit tests of the parity HARNESS, not of parity.

The proofs run against booydar/babilong at the pinned commit
(``babilong_parity.py``; measurements under
``/opt/scratch/artifacts/priml_baselines/babilong``), which CI does not have.
Here our own code, saved in the reference's format from a tiny staged world,
plays the reference, so these tests show that each proof compares what it
says (a changed sample, draw, row, table, or prompt is reported) and that
``main`` runs the proofs. They prove nothing about agreement with theirs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import argparse
import json
import re
import subprocess
import sys

import pytest

from priml.baselines.babilong.babi import BabiTask
from priml.baselines.babilong.data import babi_path, hosted_records, pg19_books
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
from priml.baselines.babilong.scripts import babilong_parity, babilong_reference
from priml.baselines.babilong.scripts.babilong_parity import ReplayedSplitter, Report
from priml.baselines.babilong.tokenizer import Gpt2Tokenizer
from priml.baselines.babilong.tokenizer_test import byte_level_tokenizer


if TYPE_CHECKING:
    from pathlib import Path


BOOK: Final = "Who goes there? A friend, sir! It is late. Is it not? " * 120
"""A background book: short sentences, longer than the 3,000 characters a 0k
sample's drawn stretch is cut back by, as theirs would loop forever on less."""

STORY: Final = (
    "1 Mary moved to the bathroom.\n"
    "2 John went to the hallway.\n"
    "3 Where is Mary? \tbathroom\t1\n"
)
"""One bAbI story of one question."""


class RecordingSplitter:
    """Splits after each sentence's end and records each split as theirs saves it."""

    def __init__(self) -> None:
        self.splits: list[tuple[int, list[tuple[int, int]]]] = []

    def __call__(self, text: str) -> list[str]:
        spans = [m.span() for m in re.finditer(r"[^.?!]+[.?!]", text)]
        self.splits.append((len(text), spans))
        return [text[a:b] for a, b in spans]


def _stage(root: Path) -> Path:
    """Stage a tiny world: two books, every task's bAbI files, a hosted set."""
    books = root / "pg19" / "test"
    books.mkdir(parents=True)
    (root / "pg19" / "test_files.txt").write_text("test/b.txt\ntest/a.txt\n")
    (books / "a.txt").write_text(BOOK)
    (books / "b.txt").write_text(BOOK.upper())
    for task in babilong_reference.TASKS:
        for split in ("train", "test"):
            path = babi_path(root, task.split("_")[0], split)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(STORY * 9)
    hosted = root / "babilong" / "data" / "qa1" / "0k.json"
    hosted.parent.mkdir(parents=True)
    record = {
        "input": "Mary moved to the bathroom. John went to the hallway.",
        "question": "Where is Mary? ",
        "target": "bathroom",
    }
    hosted.write_text(json.dumps([record, record]))
    (root / "gpt2").mkdir()
    byte_level_tokenizer(root / "gpt2" / "tokenizer.json")
    return root


def _predictions(root: Path) -> list[Path]:
    """One model's prediction files: two configurations, five tasks."""
    model = root / "evals" / "org" / "model"
    model.mkdir(parents=True)
    paths: list[Path] = []
    for n in range(1, 6):
        for configuration, output in (("a", "kitchen"), ("b", "office")):
            path = model / f"qa{n}_0k_{configuration}.csv"
            rows = ",target,output,question\n0,kitchen,{output},Q\n1,office,office,Q\n"
            path.write_text(rows.format(output=output))
            paths.append(path)
    return paths


def _save(out: Path, root: Path) -> None:
    """Save every measurement our code makes, in the reference's format."""
    out.mkdir()
    (out / "pg19.json").write_text(json.dumps([{"text": t} for t in pg19_books(root)]))
    babi: dict[str, object] = {}
    task = babilong_reference.TASKS[0]
    for limit, value in ((None, None), (2, None), (3, None), (4, "same")):
        ours = BabiTask(babi_path(root, "qa1"), max_n_facts=limit)
        babi[f"{task}/train/{limit}"] = value or {
            "len": ours.size,
            "samples": ours.samples,
        }
    (out / "babi.json").write_text(json.dumps(babi))
    tokenizer = Gpt2Tokenizer(
        Gpt2Tokenizer.Config(path=root / "gpt2" / "tokenizer.json"),
    )
    books = pg19_books(root)
    for mode, name in (("pinned", "1k"), ("native", "0k")):
        splitter = RecordingSplitter()
        generated = babilong_parity.run_generation(
            root,
            books,
            tokenizer,
            splitter,
            task="qa1",
            name=name,
            mode=mode,
        )
        generated["splits"] = splitter.splits
        path = out / "generation" / mode / f"qa1_{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(generated))
    variants: dict[str, object] = {}
    for name, _, _ in babilong_reference.VARIANTS:
        splitter = RecordingSplitter()
        variant = babilong_parity.run_variant(
            root,
            books,
            tokenizer,
            splitter,
            name=name,
        )
        variant["splits"] = splitter.splits
        variants[name] = variant
    (out / "variants.json").write_text(json.dumps(variants))
    (out / "scores.json").write_text(json.dumps({"org/model": _scores(root)}))
    prompts = out / "prompts" / "babilong" / "qa1_0k.jsonl"
    prompts.parent.mkdir(parents=True)
    empty: TaskPrompt = {"instruction": "", "examples": "", "post_prompt": ""}
    lines = [
        {
            "question": r["question"],
            "target": r["target"],
            "yes": formatted_input(r["input"], r["question"], DEFAULT_PROMPTS["qa1"]),
            "no": formatted_input(r["input"], r["question"], empty),
        }
        for r in hosted_records(root, "babilong", "qa1", "0k")
    ]
    prompts.write_text("".join(json.dumps(line) + "\n" for line in lines))


def _scores(root: Path) -> dict[str, object]:
    """One model's scores, in the reference's format."""
    paths = _predictions(root)
    files: dict[str, object] = {}
    for path in paths:
        correct = file_accuracy(path, run_name(path)["task"])[0]
        rows = [
            [p["target"], p["output"], p["question"], c]
            for p, c in zip(read_predictions(path), correct, strict=True)
        ]
        files[str(path)] = {"rows": rows}
    tasks = [f"qa{n}" for n in range(1, 21)]
    results, _, lengths = model_results(paths, ["a", "b"], tasks=tasks)
    table_results, table_tasks, table_lengths = model_results(paths, ["a", "b"])
    table = results_table(table_results, table_tasks, table_lengths)
    data = [
        [
            *table["rows"][t]["accuracies"],
            table["rows"][t]["mean"],
            table["rows"][t]["configuration"],
        ]
        for t in table_tasks
    ]
    data.append([*table["average"], -1.0, ""])
    return {
        "files": files,
        "configurations": list(results),
        "accuracy": results,
        "tasks": tasks,
        "lengths": lengths,
        "table_configurations": list(table_results),
        "table_tasks": table_tasks,
        "table_lengths": table_lengths,
        "table": {"index": [*table_tasks, "avg"], "columns": [], "data": data},
    }


@pytest.fixture
def world(tmp_path: Path) -> tuple[Path, Path]:
    """Stage a world and save our measurements of it as theirs."""
    root = _stage(tmp_path / "data")
    out = tmp_path / "out"
    _save(out, root)
    return root, out


def _prove_all(root: Path, out: Path) -> Report:
    report = Report()
    tokenizer = Gpt2Tokenizer(
        Gpt2Tokenizer.Config(path=root / "gpt2" / "tokenizer.json"),
    )
    books = pg19_books(root)
    babilong_parity.prove_pg19(out, root, report)
    babilong_parity.prove_babi(out, root, report)
    babilong_parity.prove_generation(out, root, books, tokenizer, report)
    babilong_parity.prove_variants(out, root, books, tokenizer, report)
    babilong_parity.prove_scores(out, report)
    babilong_parity.prove_prompts(out, root, report)
    return report


def test_every_proof_of_our_own_measurements_is_identical(
    world: tuple[Path, Path],
) -> None:
    report = _prove_all(*world)
    assert report.lines() == []
    for kind in (
        "pg19 text",
        "babi facts",
        "babi same as previous",
        "generation input_tokens",
        "generation record input",
        "generation draws",
        "variant background",
        "scores row",
        "scores file accuracy",
        "scores table average",
        "prompts babilong prompt yes",
    ):
        assert report.compared[kind] > 0, kind


def _edit(path: Path, change: str, to: str) -> None:
    text = path.read_text()
    assert change in text, change
    path.write_text(text.replace(change, to, 1))


@pytest.mark.parametrize(
    ("file", "change", "to", "kind"),
    [
        ("pg19.json", "Who goes", "Who went", "pg19 text"),
        ("babi.json", "John went", "John ran", "babi facts"),
        (
            "babi.json",
            '/train/4": "same"',
            '/train/1": "same"',
            "babi same as previous",
        ),
        (
            "generation/pinned/qa1_1k.json",
            '"fact_positions": [',
            '"fact_positions": [99, ',
            "generation fact_positions",
        ),
        (
            "generation/pinned/qa1_1k.json",
            '"records": [{"input": "',
            '"records": [{"input": "x',
            "generation record input",
        ),
        (
            "generation/native/qa1_0k.json",
            '"generators": [',
            '"generators": [7, ',
            "generation generators",
        ),
        ("variants.json", '"error": "', '"error": "x', "variant in_order error"),
        (
            "scores.json",
            '"office", "office", "Q", true',
            '"office", "office", "Q", false',
            "scores row",
        ),
        (
            "scores.json",
            '"accuracy": {"a": [[100.0',
            '"accuracy": {"a": [[99.0',
            "scores file accuracy",
        ),
        (
            "scores.json",
            '"configurations": ["a", "b"], "acc',
            '"configurations": ["a", "b", "c"], "acc',
            "scores configurations",
        ),
        ("scores.json", '[80.0, -1.0, ""]', '[81.0, -1.0, ""]', "scores table average"),
        (
            "scores.json",
            '100.0, "a"]',
            '100.0, "b"]',
            "scores table configuration org/model",
        ),
        (
            "prompts/babilong/qa1_0k.jsonl",
            '"no": "<context>',
            '"no": "<c>',
            "prompts babilong prompt no",
        ),
    ],
)
def test_a_changed_measurement_is_reported(
    world: tuple[Path, Path],
    file: str,
    change: str,
    to: str,
    kind: str,
) -> None:
    root, out = world
    _edit(out / file, change, to)
    report = _prove_all(root, out)
    assert report.counts[kind] >= 1
    assert kind in "\n".join(report.lines())


def test_report_counts_mismatches_and_keeps_the_first() -> None:
    report = Report()
    report.check("k", 1, 1)
    report.check("k", 1, 2, where="w")
    report.check("k", 3, 4)
    assert report.lines() == ["k: 2 of 3 differ; first: w theirs 1 ours 2"]
    report.check("long", "x" * 200, "y")
    assert report.first["long"].endswith("... ours 'y'")


def test_the_replayed_splitter_refuses_text_of_another_length() -> None:
    splitter = ReplayedSplitter([(5, [(0, 2), (3, 5)])])
    assert splitter("ab cd") == ["ab", "cd"]
    with pytest.raises(AssertionError, match="Split 0: given 4 characters, theirs 5"):
        ReplayedSplitter([(5, [])])("abcd")


def test_consistency_counts_hosted_samples_found_in_each_split(tmp_path: Path) -> None:
    root = _stage(tmp_path / "data")
    lines = babilong_parity.consistency(root)
    assert lines[0] == "babilong 0k: of 2, 2 found in bAbI test, 2 in train"
    assert lines[1] == "babilong 1k: of 0, 0 found in bAbI test, 0 in train"


def test_main_runs_the_dump_then_the_proofs_and_reports(
    world: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, out = world
    calls: list[tuple[object, ...]] = []

    def clone(path: Path, *, url: str, commit: str) -> Path:
        calls.append((url, commit))
        return path

    def run(*args: object) -> None:
        calls.append(args)

    monkeypatch.setattr(babilong_parity, "clone_upstream", clone)
    monkeypatch.setattr(babilong_parity, "run_reference", run)
    argv = ["babilong_parity", "--data", str(root), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--consistency"])
    assert babilong_parity.main() == 0
    printed = capsys.readouterr().out
    for part in babilong_parity.PARTS:
        assert f"[{part.upper()}] IDENTICAL in " in printed
    assert "[CONSISTENCY]" in printed
    assert calls[0] == (babilong_parity.UPSTREAM_URL, babilong_parity.UPSTREAM_COMMIT)
    assert len(calls) == 2
    _edit(out / "pg19.json", "Who goes", "Who went")
    monkeypatch.setattr(sys, "argv", [*argv, "--reuse", "--part", "pg19"])
    assert babilong_parity.main() == 1
    printed = capsys.readouterr().out
    assert "[PG19] 1 DIFFERENCE(S) in 3 comparisons\n    pg19 text: 1 of 2" in printed
    assert "[CONSISTENCY]" not in printed
    assert len(calls) == 3


def test_the_reference_runs_under_their_interpreter_on_the_cpu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, object] = {}

    def run(argv: list[str], *, env: dict[str, str], check: bool) -> None:
        seen.update(argv=argv, env=env, check=check)

    monkeypatch.setattr(subprocess, "run", run)
    out = tmp_path / "nested" / "out"
    babilong_parity.run_reference(
        tmp_path / "py",
        tmp_path / "c",
        tmp_path / "d",
        out,
        ["pg19"],
    )
    assert out.is_dir()
    argv = cast(list[str], seen["argv"])
    assert argv[:2] == [str(tmp_path / "py"), "-P"]
    assert argv[2].endswith("babilong_reference.py")
    assert argv[3:] == [str(tmp_path / "c"), str(tmp_path / "d"), str(out), "pg19"]
    env = cast(dict[str, str], seen["env"])
    assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"], env["PYTHONHASHSEED"]) == (
        str(tmp_path / "c"),
        "",
        "0",
    )
    assert seen["check"] is True


def test_the_flags_default_to_the_pinned_clone_and_environment() -> None:
    parser = argparse.ArgumentParser()
    babilong_parity._add_arguments(parser)
    flags = cast(babilong_parity.Flags, parser.parse_args([]))
    assert str(flags.clone) == "/opt/scratch/caches/reference/babilong"
    assert str(flags.python) == "/opt/scratch/caches/reference/babilong-venv/bin/python"
    assert str(flags.data) == "/opt/scratch/datasets/babilong"
    assert str(flags.out) == "/opt/scratch/artifacts/priml_baselines/babilong/reference"
    assert (flags.reuse, flags.consistency, flags.parts) == (False, False, [])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
