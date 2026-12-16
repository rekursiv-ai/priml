"""The evaluation job, and the golden pinning exp000's and exp001's numbers.

``testdata/benchmark.txt`` holds, for exp000 (sessions) and exp001 (turns) on
``tiny_instances``: every indexed item, every BM25 score as ``float.hex``, the
ranking, every metric at every cutoff, and both averages. It was minted from
this port after ``scripts/longmemeval_parity.py`` proved the port equal to the
reference on the released files; the parity script run on these instances
finds every score, ranking, metric, and average equal to the reference's.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import json
import logging

from configgle import Fig
from treekle import json_loads

import pytest

from priml.baselines.longmemeval import benchmark
from priml.baselines.longmemeval.benchmark import Benchmark, retrieve
from priml.baselines.longmemeval.bm25 import okapi_scores
from priml.baselines.longmemeval.experiments import exp000, exp001
from priml.baselines.longmemeval.judge import ChatRequest, judge_prompt, judge_request
from priml.baselines.longmemeval.metric import KS, averaged, every_question, printed
from priml.baselines.longmemeval.reader import ReaderPrompt
from priml.baselines.longmemeval.retrieval import Bm25, Oracle
from priml.baselines.longmemeval.testing import tiny_instances
from priml.baselines.longmemeval.values import Sessions, corpus
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from priml.baselines.longmemeval.data import Instance


def rendered() -> str:
    """Return exp000's and exp001's pipeline on the tiny instances, every value shown.

    Returns:
      text: One section per experiment.

    """
    text = ""
    for experiment in (exp000(), exp001()):
        final = experiment.finalize()
        values = final.values.make()
        retriever = final.retriever.make()
        assert isinstance(retriever, Bm25)
        results: list[tuple[Instance, benchmark.Retrieved]] = []
        text += f"## {final.experiment_name}\n"
        for instance in tiny_instances():
            items = corpus(instance, values)
            scores = okapi_scores(
                [t.split(" ") for t in items.texts],
                instance["question"].split(" "),
                k1=retriever.k1,
                b=retriever.b,
                epsilon=retriever.epsilon,
            )
            record = retrieve(instance, values=values, retriever=retriever, ks=final.ks)
            results.append((instance, record))
            text += f"### {instance['question_id']}\n"
            for doc_id, item, date, score in zip(
                items.ids,
                items.texts,
                items.timestamps,
                cast("list[float]", scores.tolist()),
                strict=True,
            ):
                text += f"item {doc_id} | {date} | {float(score).hex()} | {item}\n"
            text += f"ranked {record['ranked_ids']}\n"
            for level, metrics in record["metrics"].items():
                for name, value in metrics.items():
                    text += f"{level} {name} {float(value).hex()}\n"
        means = averaged((i, r["metrics"]) for i, r in results)
        shown = printed((r["question_id"], r["metrics"]) for _, r in results)
        every = every_question(r["metrics"] for _, r in results)
        for title, table in (("averaged", means), ("printed", shown), ("every", every)):
            for level, metrics in table.items():
                for name, value in metrics.items():
                    text += f"{title} {level} {name} {float(value).hex()}\n"
    return text.removesuffix("\n")


def test_exp000_and_exp001_match_the_golden(regenerate_golden: bool) -> None:
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="benchmark",
        rendered=rendered(),
    )


def test_retrieve_ranks_and_scores_every_cutoff() -> None:
    q1 = tiny_instances()[0]
    record = retrieve(
        q1,
        values=Sessions.Config().make(),
        retriever=Oracle.Config().make(),
        ks=[1, 3],
    )
    assert record["question_id"] == "q1"
    assert record["ranked_ids"] == ["answer_a1", "f_1", "f_2"]
    assert record["metrics"] == {
        "session": {
            "recall_any@1": 1.0,
            "recall_all@1": 1.0,
            "ndcg_any@1": 1.0,
            "recall_any@3": 1.0,
            "recall_all@3": 1.0,
            "ndcg_any@3": 1.0,
        },
        "turn": {},
    }
    assert all(type(v) is float for v in record["metrics"]["session"].values())


class Echo:
    """A reader and judge answering ``Yes`` and its prompt's length; logs requests."""

    class Config(Fig["Echo"]):
        """Where requests are logged."""

        log: Path | None = None
        """A JSON-lines file each request is appended to; None logs nothing."""

    def __init__(self, config: Config) -> None:
        self.log = config.log

    def __call__(self, request: ChatRequest) -> str:
        """Log ``request``; reply to it."""
        if self.log is not None:
            with self.log.open("a") as out:
                out.write(json.dumps(request) + "\n")
        return f"Yes, {len(request['messages'][0]['content'])}"


def _config(tmp_path: Path) -> Benchmark.Config:
    data = tmp_path / "data.json"
    data.write_text(json.dumps(tiny_instances()))
    cfg = exp000()
    cfg.base_dir = tmp_path
    cfg.dataset.base_dir = None
    cfg.dataset.path = data
    return cfg


def test_run_writes_retrieval_and_metrics(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _config(tmp_path)
    with caplog.at_level(logging.INFO, logger=benchmark.__name__):
        cfg.make().run()
    assert [r.name for r in caplog.records] == [benchmark.__name__] * 4
    assert caplog.messages[:3] == ["q1", "q2_abs", "q3"]
    assert caplog.messages[3].startswith("metrics: {'every_question': {'session': ")
    out = tmp_path / "artifacts/priml_baselines/longmemeval/exp000"
    assert (out / "metrics.json").read_text().startswith('{\n  "every_question": {\n')
    lines = (out / "retrieval.jsonl").read_text().splitlines()
    first = json_loads(lines[0], benchmark.Retrieved)
    assert first == retrieve(
        tiny_instances()[0],
        values=Sessions.Config().make(),
        retriever=Bm25.Config().make(),
        ks=list(KS),
    )
    assert len(lines) == len(tiny_instances())
    assert (out / "qa.jsonl").read_text() == ""
    summary = json_loads((out / "metrics.json").read_text(), dict[str, object])
    assert list(summary) == [
        "every_question",
        "run_retrieval",
        "print_retrieval_metrics",
        "qa",
    ]
    assert summary["qa"] is None
    records = [json_loads(line, benchmark.Retrieved) for line in lines]
    assert summary["every_question"] == every_question(r["metrics"] for r in records)
    with pytest.raises(FileExistsError):
        cfg.make().run()


def test_run_reads_and_judges(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.experiment_name = "qa"
    reader = cfg.reader = ReaderPrompt.Config()
    reader.chunks = "flat-session"
    reader.reader = Echo.Config()
    judge = cfg.judge = Echo.Config()
    judge.log = tmp_path / "judge.jsonl"
    # Four of the six question types have no tiny question; their means are NaN.
    with pytest.warns(RuntimeWarning) as caught:
        cfg.make().run()
    assert {str(w.message) for w in caught} == {
        "Mean of empty slice",
        "invalid value encountered in scalar divide",
    }
    out = tmp_path / "artifacts/priml_baselines/longmemeval/qa"
    judged = [
        json_loads(line, benchmark.Judged)
        for line in (out / "qa.jsonl").read_text().splitlines()
    ]
    assert [(j["question_id"], j["label"]) for j in judged] == [
        ("q1", True),
        ("q2_abs", True),
        ("q3", True),
    ]
    assert all(j["hypothesis"].startswith("Yes, ") for j in judged)
    requests = [
        json_loads(line, ChatRequest)
        for line in (tmp_path / "judge.jsonl").read_text().splitlines()
    ]
    assert requests == [
        judge_request(
            judge_prompt(
                i["question_type"],
                i["question"],
                i["answer"],
                j["hypothesis"],
                abstention=i["question_id"] == "q2_abs",
            ),
        )
        for i, j in zip(tiny_instances(), judged, strict=True)
    ]
    assert requests[1]["messages"][0]["content"].startswith(
        "I will give you an unanswerable question",
    )
    summary = json_loads(
        (out / "metrics.json").read_text(),
        dict[str, dict[str, object]],
    )
    assert summary["qa"]["overall"] == 1.0


def test_run_reads_without_judging(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.experiment_name = "unjudged"
    reader = cfg.reader = ReaderPrompt.Config()
    reader.reader = Echo.Config()
    cfg.make().run()
    out = tmp_path / "artifacts/priml_baselines/longmemeval/unjudged"
    labels = [
        json_loads(line, benchmark.Judged)["label"]
        for line in (out / "qa.jsonl").read_text().splitlines()
    ]
    assert labels == [None, None, None]


def test_run_takes_no_arguments(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match=r"^This benchmark accepts configuration fields only\.$",
    ):
        _config(tmp_path).make().run("--flag")


def test_the_working_dir_is_named_by_study_and_experiment() -> None:
    final = exp000().finalize()
    assert final.working_dir == Path(
        "/opt/scratch/artifacts/priml_baselines/longmemeval/exp000",
    )
    cfg = exp000()
    cfg.working_dir = Path("/x/{study_name}")
    assert cfg.finalize().working_dir == Path("/opt/scratch/x/{study_name}")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
