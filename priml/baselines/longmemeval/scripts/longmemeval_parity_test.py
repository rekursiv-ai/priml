"""Unit tests of the parity HARNESS, not of parity.

The proofs run against the real reference (``longmemeval_parity.py``;
measurements under ``/opt/scratch/artifacts/priml_baselines/longmemeval``)
and need its clone and environment, which CI does not have. Here our own port
writes the reference's files, so these tests show only that the harness reads
what the runner saves, compares what it says, and reports a changed value. They
prove nothing about agreement with LongMemEval.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import argparse
import json
import subprocess
import sys

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.longmemeval.benchmark import retrieve
from priml.baselines.longmemeval.bm25 import okapi_scores
from priml.baselines.longmemeval.experiments import exp000, exp001
from priml.baselines.longmemeval.judge import judge_prompt, judge_request
from priml.baselines.longmemeval.metric import averaged, judge_label, printed
from priml.baselines.longmemeval.scripts import longmemeval_parity
from priml.baselines.longmemeval.scripts.longmemeval_reference import (
    FILES,
    PromptSetting,
    hypothesis,
    judge_reply,
)
from priml.baselines.longmemeval.testing import tiny_instances
from priml.baselines.longmemeval.values import corpus


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from numpy.typing import NDArray

    from priml.baselines.longmemeval.data import Instance


FILE = "original_oracle"


def _data(root: Path) -> Path:
    path = root / FILES[FILE]
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(tiny_instances()))
    return root


def _retrieval(out: Path, granularity: str) -> None:
    """Write what the runner saves, from our port."""
    folder = out / "retrieval"
    folder.mkdir(parents=True, exist_ok=True)
    final = (exp000() if granularity == "session" else exp001()).finalize()
    values = final.values.make()
    retriever = final.retriever.make()
    lines: list[str] = []
    scores: list[NDArray[np.float64]] = []
    results: list[tuple[Instance, dict[str, dict[str, float]]]] = []
    for instance in tiny_instances():
        items = corpus(instance, values)
        record = retrieve(instance, values=values, retriever=retriever, ks=final.ks)
        position = {d: n for n, d in enumerate(items.ids)}
        ranked = [
            {
                "corpus_id": d,
                "text": items.texts[position[d]],
                "timestamp": items.timestamps[position[d]],
            }
            for d in record["ranked_ids"]
        ]
        lines.append(
            json.dumps(
                {
                    "question_id": instance["question_id"],
                    "retrieval_results": {
                        "ranked_items": ranked,
                        "metrics": record["metrics"],
                    },
                },
            ),
        )
        scores.append(
            okapi_scores(
                [t.split(" ") for t in items.texts],
                instance["question"].split(" "),
                k1=1.5,
                b=0.75,
                epsilon=0.25,
            ),
        )
        results.append((instance, record["metrics"]))
    (folder / f"{FILE}_retrievallog_{granularity}_flat-bm25").write_text(
        "\n".join(lines) + "\n",
    )
    np.savez(
        folder / f"{FILE}_{granularity}_scores.npz",
        scores=np.concatenate(scores),
        lengths=np.array([len(s) for s in scores]),
    )
    (folder / f"{FILE}_{granularity}.stdout").write_text(
        f"noise\n{json.dumps(averaged(results))}\nmore noise\n",
    )
    (folder / f"{FILE}_{granularity}.printed").write_text(
        longmemeval_parity.printed_text(
            printed((i["question_id"], m) for i, m in results),
        ),
    )


def _judge(out: Path) -> list[tuple[str, bool]]:
    """Write what the runner saves for the judge, from our port."""
    folder = out / "judge"
    folder.mkdir(parents=True)
    requests: list[str] = []
    logged: list[str] = []
    labels: list[tuple[str, bool]] = []
    for index, instance in enumerate(tiny_instances()):
        prompt = judge_prompt(
            instance["question_type"],
            instance["question"],
            instance["answer"],
            hypothesis(index, instance),
            abstention="_abs" in instance["question_id"],
        )
        request = judge_request(prompt)
        label = judge_label(judge_reply(prompt))
        requests.append(json.dumps(request))
        logged.append(
            json.dumps(
                {
                    "question_id": instance["question_id"],
                    "autoeval_label": {"model": request["model"], "label": label},
                },
            ),
        )
        labels.append((instance["question_id"], label))
    (folder / f"{FILE}.requests.jsonl").write_text("\n".join(requests) + "\n")
    (folder / f"{FILE}.hypotheses.jsonl.eval-results-gpt-4o").write_text(
        "\n".join(logged) + "\n",
    )
    return labels


def _instances() -> list[Instance]:
    return tiny_instances()


def test_a_port_compared_with_itself_retrieves_identically(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    for granularity in ("session", "turn"):
        _retrieval(tmp_path / "out", granularity)
        summary, found = longmemeval_parity.prove_retrieval(
            tmp_path / "out",
            data,
            FILE,
            granularity,
        )
        assert found.lines() == []
        assert summary.startswith("3 questions, ")
        assert sum(found.compared.values()) == 3 * 4 + 2


def test_a_changed_score_and_metric_are_reported(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    _retrieval(tmp_path / "out", "session")
    folder = tmp_path / "out" / "retrieval"
    saved = cast(
        "Mapping[str, NDArray[np.float64]]",
        np.load(folder / f"{FILE}_session_scores.npz"),
    )
    scores = saved["scores"].copy()
    scores[:1] = np.nextafter(scores[:1], 1.0)
    np.savez(
        folder / f"{FILE}_session_scores.npz",
        scores=scores,
        lengths=saved["lengths"],
    )
    log = folder / f"{FILE}_retrievallog_session_flat-bm25"
    first, *rest = log.read_text().splitlines()
    logged = json_loads(first, longmemeval_parity._Logged)
    logged["retrieval_results"]["metrics"]["session"]["ndcg_any@50"] = 0.5
    log.write_text("\n".join([json.dumps(logged), *rest]) + "\n")
    _, found = longmemeval_parity.prove_retrieval(
        tmp_path / "out",
        data,
        FILE,
        "session",
    )
    assert [line.split(":")[0] for line in found.lines()] == ["bm25 scores", "metrics"]
    assert found.lines()[0].startswith("bm25 scores: 1 of 3 differ; first: theirs [")


def test_judge_compared_with_itself_is_identical(tmp_path: Path) -> None:
    data = _data(tmp_path / "data")
    labels = _judge(tmp_path / "out")
    folder = tmp_path / "out" / "judge"
    (folder / f"{FILE}.stdout").write_text(
        '{\n    "question": 1\n}\n'
        + "\n".join(longmemeval_parity.evaluate_qa_lines(labels, _instances())[::-1])
        + "\nSaved to x\n",
    )
    with pytest.warns(RuntimeWarning):
        expected = longmemeval_parity.print_qa_text(labels, _instances())
    (folder / f"{FILE}.printed").write_text(expected)
    with pytest.warns(RuntimeWarning):
        summary, found = longmemeval_parity.prove_judge(tmp_path / "out", data, FILE)
    assert summary == "3 requests"
    assert found.lines() == []
    (folder / f"{FILE}.printed").write_text("other\n")
    with pytest.warns(RuntimeWarning):
        _, found = longmemeval_parity.prove_judge(tmp_path / "out", data, FILE)
    assert [line.split(":")[0] for line in found.lines()] == ["print_qa_metrics text"]


def test_the_printed_texts_follow_the_reference_scripts() -> None:
    means = {"session": {"recall_all@5": 0.123456, "ndcg_any@5": 1.0}}
    assert longmemeval_parity.printed_text(means) == (
        "Session-level metrics:\n\trecall_all@5 = 0.1235, \tndcg_any@5 = 1.0\n"
        "Turn-level metrics:\n"
    )
    labels = [("q1", True), ("q2_abs", False), ("q3", True)]
    assert sorted(longmemeval_parity.evaluate_qa_lines(labels, _instances())) == [
        "\tmulti-session: 0.0 (1)",
        "\tsingle-session-user: 1.0 (1)",
        "\ttemporal-reasoning: 1.0 (1)",
        "Accuracy: 0.6667",
    ]
    with pytest.warns(RuntimeWarning):
        text = longmemeval_parity.print_qa_text(labels, _instances())
    assert text.splitlines()[:3] == [
        "",
        "Evaluation results by task:",
        "\tsingle-session-user: 1.0 (1)",
    ]
    assert text.splitlines()[-3:] == [
        "Task-averaged Accuracy: nan",
        "Overall Accuracy: 0.6667",
        "Abstention Accuracy: 0.0 (1)",
    ]


def test_prompts_compared_with_themselves_are_identical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data(tmp_path / "data")
    for granularity in ("session", "turn"):
        _retrieval(tmp_path / "out", granularity)
    settings = [
        PromptSetting("flat-turn", "json", False, True, 3, True, 10**9),
        PromptSetting("flat-turn", "json", True, True, 3, False, 10**9),
        PromptSetting("no-retrieval", "nl", False, False, 3, False, 10**9),
    ]
    monkeypatch.setattr(longmemeval_parity, "prompt_settings", {FILE: settings}.get)
    folder = tmp_path / "out" / "prompts" / FILE
    folder.mkdir(parents=True)
    ranked = {
        logged["question_id"]: [
            i["corpus_id"] for i in logged["retrieval_results"]["ranked_items"]
        ]
        for logged in longmemeval_parity._log(
            tmp_path / "out" / "retrieval" / f"{FILE}_retrievallog_turn_flat-bm25",
        )
    }
    for setting in settings:
        builder = longmemeval_parity.reader_prompt(setting)
        lines = [
            json.dumps(
                longmemeval_parity._our_prompt(builder, i, ranked[i["question_id"]]),
            )
            for i in tiny_instances()
        ]
        (folder / f"{setting.name}.jsonl").write_text("\n".join(lines) + "\n")
    summary, found = longmemeval_parity.prove_prompts(tmp_path / "out", data, FILE)
    assert found.lines() == []
    assert summary == "3 settings x 3 questions; refusals {'TypeError/TypeError': 3}"
    changed = folder / f"{settings[2].name}.jsonl"
    changed.write_text(
        changed.read_text().replace("What is my cat", "What was my cat", 1),
    )
    _, found = longmemeval_parity.prove_prompts(tmp_path / "out", data, FILE)
    assert [line.split(":")[0] for line in found.lines()] == [
        f"{settings[2].name} prompt",
    ]


def test_reader_prompt_takes_every_flag() -> None:
    builder = longmemeval_parity.reader_prompt(
        PromptSetting("orig-turn", "nl", True, False, 4, True, 9),
    )
    config = builder.config
    assert (config.chunks, config.history_format, config.useronly, config.cot) == (
        "orig-turn",
        "nl",
        True,
        False,
    )
    assert (config.topk_context, config.model) == (4, "reader-model")
    assert isinstance(builder.notes, longmemeval_parity.RecordingNotes)
    plain = longmemeval_parity.reader_prompt(
        PromptSetting("orig-turn", "nl", True, False, 4, False, 9),
    )
    assert plain.notes is None
    encoding = longmemeval_parity.CodePoints.Config().make()
    assert encoding.decode(encoding.encode("ab", allowed_special=set())) == "ab"


@pytest.mark.parametrize(
    ("theirs", "ours", "equal"),
    [
        (1.0, 1.0, True),
        (0.0, -0.0, False),
        (1, 1.0, False),
        ({"a": 1, "b": 2}, {"b": 2, "a": 1}, False),
        ({"a": [1.5]}, {"a": [1.5]}, True),
        ([1, 2], [1, 2, 3], False),
        ("x", "x", True),
        (True, 1, False),
    ],
)
def test_same_compares_types_bits_and_order(
    theirs: object,
    ours: object,
    equal: bool,
) -> None:
    assert longmemeval_parity.same(theirs, ours) is equal


def test_mismatches_keep_counts_and_the_first_example() -> None:
    found = longmemeval_parity.Mismatches()
    found.check("f", 1, 1)
    found.check("f", 1, 2)
    found.check("f", "x" * 200, "y")
    assert found.compared["f"] == 3
    (line,) = found.lines()
    assert line == "f: 2 of 3 differ; first: theirs 1 ours 2"
    assert longmemeval_parity._short("z" * 200).endswith("...")
    assert len(longmemeval_parity._short("z" * 200)) == 160


def test_run_reference_starts_their_interpreter_with_portable_numpy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[list[str], dict[str, str]]] = []

    def run(argv: list[str], *, env: dict[str, str], check: bool) -> None:
        assert check
        calls.append((argv, env))

    monkeypatch.setattr(subprocess, "run", run)
    flags = _flags(tmp_path, ["--python", "/py", "--files", "cleaned_s"])
    longmemeval_parity.run_reference(flags, "judge")
    ((argv, env),) = calls
    assert argv[0] == "/py"
    assert argv[1].endswith("longmemeval_reference.py")
    assert argv[2:] == [
        str(flags.clone),
        str(flags.data),
        str(tmp_path / "out"),
        "judge",
        "cleaned_s",
    ]
    assert env["NPY_DISABLE_CPU_FEATURES"].split()[0] == "AVX512F"
    assert (env["PYTHONPATH"], env["CUDA_VISIBLE_DEVICES"]) == (str(flags.clone), "")
    assert (tmp_path / "out").is_dir()


def _flags(tmp_path: Path, extra: list[str]) -> longmemeval_parity.Flags:
    parser = argparse.ArgumentParser()
    longmemeval_parity._add_arguments(parser)
    return cast(
        "longmemeval_parity.Flags",
        parser.parse_args(["--out", str(tmp_path / "out"), *extra]),
    )


def test_the_defaults_point_at_the_staged_paths(tmp_path: Path) -> None:
    flags = _flags(tmp_path, [])
    assert flags.clone == Path("/opt/scratch/caches/reference/LongMemEval")
    assert flags.data == Path("/opt/scratch/datasets/longmemeval")
    assert flags.stages == ["retrieval", "judge", "prompts"]
    assert flags.files == list(FILES)
    assert not flags.reuse


@pytest.mark.parametrize("failures", [0, 2])
def test_main_runs_each_stage_then_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failures: int,
) -> None:
    ran: list[str] = []

    def run_reference(flags: longmemeval_parity.Flags, stage: str) -> None:
        assert flags.out == tmp_path
        ran.append(stage)

    monkeypatch.setattr(longmemeval_parity, "run_reference", run_reference)

    def proofs(
        flags: longmemeval_parity.Flags,
        stage: str,
    ) -> Iterator[tuple[str, str, longmemeval_parity.Mismatches]]:
        del flags
        found = longmemeval_parity.Mismatches()
        for index in range(failures):
            found.check(f"field{index}", 1, 2)
        yield stage.upper(), "summary", found

    monkeypatch.setattr(longmemeval_parity, "_proofs", proofs)
    monkeypatch.setattr(
        sys,
        "argv",
        ["parity", "--out", str(tmp_path), "--stages", "judge", "prompts"],
    )
    assert longmemeval_parity.main() == (1 if failures else 0)
    assert ran == ["judge", "prompts"]
    out = capsys.readouterr().out
    verdict = f"{failures} FIELD(S) DIFFER" if failures else "BIT-IDENTICAL"
    assert f"[JUDGE] summary: {failures} values, {verdict}" in out
    monkeypatch.setattr(sys, "argv", ["parity", "--reuse", "--stages", "judge"])
    longmemeval_parity.main()
    assert ran == ["judge", "prompts"]


def test_proofs_dispatch_per_stage_and_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, ...]] = []

    def proof(tag: str) -> Callable[..., tuple[str, longmemeval_parity.Mismatches]]:
        def run(*args: object) -> tuple[str, longmemeval_parity.Mismatches]:
            seen.append((tag, *(a for a in args if isinstance(a, str))))
            return "s", longmemeval_parity.Mismatches()

        return run

    monkeypatch.setattr(longmemeval_parity, "prove_retrieval", proof("r"))
    monkeypatch.setattr(longmemeval_parity, "prove_judge", proof("j"))
    monkeypatch.setattr(longmemeval_parity, "prove_prompts", proof("p"))
    flags = _flags(tmp_path, ["--files", "original_m", "cleaned_oracle"])
    labels = [
        label
        for stage in ("retrieval", "judge", "prompts")
        for label, _, _ in longmemeval_parity._proofs(flags, stage)
    ]
    assert labels == [
        "RETRIEVAL original_m session",
        "RETRIEVAL original_m turn",
        "RETRIEVAL cleaned_oracle session",
        "RETRIEVAL cleaned_oracle turn",
        "JUDGE original_m",
        "JUDGE cleaned_oracle",
        "PROMPTS cleaned_oracle",
    ]
    assert seen[-1] == ("p", "cleaned_oracle")
    assert ("p", "original_m") not in seen


def test_our_prompt_records_refusals_and_notes() -> None:
    q1 = tiny_instances()[0]
    builder = longmemeval_parity.reader_prompt(
        PromptSetting("orig-session", "nl", False, True, 3, True, 9),
    )
    record = longmemeval_parity._our_prompt(builder, q1, [])
    assert record == {
        "question_id": "q1",
        "error": "KeyError",
        "requests": record["requests"],
    }
    assert len(record["requests"]) == 3
    again = longmemeval_parity._our_prompt(builder, q1, [])
    assert len(again["requests"]) == 3
    plain = longmemeval_parity.reader_prompt(
        PromptSetting("orig-session", "json", False, True, 3, False, 10**9),
    )
    assert longmemeval_parity._our_prompt(plain, q1, [])["requests"] == []


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
