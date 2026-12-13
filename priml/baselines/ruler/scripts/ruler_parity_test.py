from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import json
import random
import subprocess

from treekle import json_loads

import numpy as np
import pytest

from priml.baselines.ruler.data import Ruler
from priml.baselines.ruler.generation import PunktSentences, Sample
from priml.baselines.ruler.metrics import postprocess_pred
from priml.baselines.ruler.scripts import ruler_parity
from priml.baselines.ruler.scripts.ruler_reference import (
    CountingRandom,
    CountingRandomState,
    DrawCounter,
)
from priml.baselines.ruler.smoke import SMOKE, smoke_corpora


class Recorder:
    """A stand-in that records each call and returns one value."""

    def __init__(self, returns: object = None) -> None:
        self.returns = returns
        self.calls: list[tuple[object, ...]] = []
        self.keywords: list[dict[str, object]] = []

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls.append(args)
        self.keywords.append(kwargs)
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


def _flags(tmp_path: Path, **values: object) -> ruler_parity.Flags:
    defaults: dict[str, object] = {
        "python": tmp_path / "python",
        "clone": tmp_path / "clone",
        "corpora": tmp_path / "corpora",
        "tokenizer": tmp_path / "tok",
        "nltk_data": tmp_path / "nltk",
        "out": tmp_path / "out",
        "smoke": True,
        "lengths": [],
        "tasks": [],
        "num_samples": 0,
        "reuse": False,
    }
    return cast(ruler_parity.Flags, type("Namespace", (), defaults | values)())


def _sample(index: int, outputs: list[str]) -> Sample:
    return {
        "index": index,
        "input": f"in{index}",
        "outputs": outputs,
        "length": 7,
        "length_w_model_temp": 7,
        "answer_prefix": " A:",
    }


def test_the_smoke_config_is_the_synthetic_suite_at_two_lengths(tmp_path: Path) -> None:
    config = ruler_parity.ruler_config(_flags(tmp_path))
    assert config.working_dir == tmp_path / "out" / "smoke"
    assert (config.seq_lengths, config.num_samples) == ([1024, 4200], 3)
    assert config.splitter is not None
    assert config.model_template.startswith("<|user|>")


def test_a_full_config_reads_the_staged_corpora_and_any_overrides(
    tmp_path: Path,
) -> None:
    flags = _flags(tmp_path, smoke=False, lengths=[4096], num_samples=9)
    config = ruler_parity.ruler_config(flags)
    assert config.working_dir == tmp_path / "corpora"
    assert isinstance(config.splitter, PunktSentences.Config)
    english = tmp_path / "nltk" / "tokenizers" / "punkt_tab" / "english"
    assert config.splitter.model_dir == english
    assert (config.seq_lengths, config.num_samples) == ([4096], 9)


def test_samples_compare_field_by_field() -> None:
    ours = [_sample(0, ["a"]), _sample(1, ["b"])]
    theirs: list[dict[str, object]] = [dict(s) for s in ours]
    assert ruler_parity.compare_samples("t@1", theirs, ours) == []
    theirs[1]["outputs"] = ["c"]
    theirs[1]["extra"] = 1
    problems = ruler_parity.compare_samples("t@1", theirs, ours)
    assert problems == [
        "t@1 extra: 1/2 differ; sample 1: theirs '1' ours 'None'",
        "t@1 outputs: 1/2 differ; sample 1: theirs \"['c']\" ours \"['b']\"",
    ]
    assert ruler_parity.compare_samples("t@1", theirs[:1], ours) == [
        "t@1: 1 samples vs 2",
    ]


def test_draws_compare_by_total_per_primitive() -> None:
    theirs = {"random@a.py:1": 2, "getrandbits@a.py:2": 3}
    ours = {"random@b.py:9": 2, "getrandbits@b.py:3": 1, "getrandbits@b.py:4": 2}
    assert ruler_parity.compare_counts("t@1", theirs, ours) == []
    assert ruler_parity.compare_counts("t@1", theirs, {"randint@b.py:1": 1}) == [
        "t@1 draws of getrandbits: theirs 3 ours 0",
        "t@1 draws of randint: theirs 0 ours 1",
        "t@1 draws of random: theirs 2 ours 0",
    ]


def test_predictions_cycle_through_six_ways_to_answer() -> None:
    preds = ruler_parity.predictions([_sample(i, ["x", "y"]) for i in range(7)])
    assert preds == ["x y", "\n X ,\tY\x0b ", "x", "", "x\x1f", "none of these", "x y"]


def test_the_corpus_proof_compares_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    essays = tmp_path / "out" / "reference" / "essays"
    essays.mkdir(parents=True)
    (tmp_path / "corpora").mkdir()
    (tmp_path / "corpora" / "PaulGrahamEssays.json").write_bytes(b"abcd")
    reference = Recorder()
    monkeypatch.setattr(ruler_parity, "_reference", reference)
    flags = _flags(tmp_path, smoke=False)
    (essays / "PaulGrahamEssays.json").write_bytes(b"abcd")
    assert ruler_parity.prove_corpus(flags, tmp_path) == []
    (essays / "PaulGrahamEssays.json").write_bytes(b"abXd")
    assert ruler_parity.prove_corpus(flags, tmp_path) == [
        "CORPUS: lengths 4 vs 4, first difference at byte 2",
    ]
    assert [call[2] for call in reference.calls] == ["essays", "essays"]


class _Prediction(TypedDict):
    pred: str


def _saved(tmp_path: Path, flags: ruler_parity.Flags) -> Ruler:
    """Save our own qa_1 samples and draw counts as if the reference wrote them."""
    smoke_corpora(flags.out / "smoke")
    config = ruler_parity.ruler_config(flags)
    config.seq_lengths = [1024]
    config.num_samples = 2
    config.tasks = {"qa_1": config.tasks["qa_1"]}
    ruler = config.make()
    counter = DrawCounter()
    counter.install()
    samples = ruler.samples("qa_1", 1024)
    saved = tmp_path / "out" / "reference" / "1024" / "qa_1"
    saved.mkdir(parents=True)
    (saved / "validation.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in samples),
    )
    (saved / "counts.json").write_text(json.dumps(dict(counter.sites)))
    return ruler


@pytest.mark.usefixtures("restored")
def test_generation_matches_the_saved_samples_and_counts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    flags = _flags(tmp_path)
    ruler = _saved(tmp_path, flags)
    assert ruler_parity.prove_generation(flags, ruler, ["qa_1"]) == []
    out = capsys.readouterr().out
    assert "[GENERATION] qa_1@1024: 2 samples" in out
    assert "[SITES] ours never reached:" in out
    saved = tmp_path / "out" / "reference" / "1024" / "qa_1" / "validation.jsonl"
    saved.write_text(saved.read_text().replace('"index": 1', '"index": 5'))
    assert ruler_parity.prove_generation(flags, ruler, ["qa_1"])[0].startswith(
        "qa_1@1024 index: 1/2 differ",
    )


@pytest.mark.usefixtures("restored")
def test_scoring_writes_predictions_and_compares_their_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    flags = _flags(tmp_path)
    ruler = _saved(tmp_path, flags)
    shift = {"score": 0.0}

    def reference(
        flags: ruler_parity.Flags,
        clone: Path,
        command: str,
        *extra: str,
    ) -> None:
        del flags, clone
        assert command == "score"
        directory, out = Path(extra[1]), Path(extra[3])
        written = (directory / "qa_1.jsonl").read_text().splitlines()
        saved = (
            directory.parents[1] / "reference" / "1024" / "qa_1" / "validation.jsonl"
        )
        samples = [json_loads(line, Sample) for line in saved.read_text().splitlines()]
        preds = [json_loads(line, _Prediction)["pred"] for line in written]
        score, nulls = ruler.score("qa_1", preds, samples)
        out.mkdir(parents=True, exist_ok=True)
        (out / "scores.json").write_text(
            json.dumps(
                {
                    "qa_1": {
                        "score": score + shift["score"],
                        "nulls": nulls,
                        "predictions": [postprocess_pred(p) for p in preds],
                    },
                },
            ),
        )

    monkeypatch.setattr(ruler_parity, "_reference", reference)
    assert ruler_parity.prove_scoring(flags, tmp_path, ruler, ["qa_1"]) == []
    assert "[SCORING] qa_1@1024: score" in capsys.readouterr().out
    shift["score"] = 1.0
    assert ruler_parity.prove_scoring(flags, tmp_path, ruler, ["qa_1"])[0].startswith(
        "qa_1@1024 score:",
    )


@pytest.mark.parametrize("smoke", [True, False])
def test_main_runs_each_proof_and_reports(
    smoke: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A smoke run generates and passes; a full reused run compares and fails."""
    argv = ["ruler_parity", "--out", str(tmp_path), "--tasks", "vt", "niah_single_2"]
    monkeypatch.setattr("sys.argv", argv + (["--smoke"] if smoke else ["--reuse"]))
    monkeypatch.setattr(ruler_parity, "clone_upstream", Recorder(tmp_path / "clone"))
    reference, corpus = Recorder(), Recorder([])
    generation = Recorder([] if smoke else ["bad"])
    monkeypatch.setattr(ruler_parity, "_reference", reference)
    monkeypatch.setattr(ruler_parity, "prove_corpus", corpus)
    made: list[Ruler.Config] = []

    def make(config: Ruler.Config) -> None:
        made.append(config)

    monkeypatch.setattr(Ruler.Config, "make", make)
    monkeypatch.setattr(ruler_parity, "prove_generation", generation)
    monkeypatch.setattr(ruler_parity, "prove_scoring", Recorder([]))
    assert ruler_parity.main() == (0 if smoke else 1)
    out = capsys.readouterr().out
    tasks = generation.calls[0][2]
    assert tasks == ["vt", "niah_single_2"]
    # Only the compared tasks are built.
    assert [list(config.tasks) for config in made] == [tasks]
    if smoke:
        assert [call[2] for call in reference.calls] == ["generate"]
        assert corpus.calls == []
        assert (tmp_path / "smoke" / "english_words.json").is_file()
        assert out.strip().endswith("IDENTICAL")
    else:
        assert (reference.calls, len(corpus.calls)) == ([], 1)
        assert "1 DIFFERENCE(S)\n    bad" in out


def test_the_reference_is_run_under_its_interpreter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = Recorder()
    monkeypatch.setattr(subprocess, "run", run)
    ruler_parity._reference(
        _flags(tmp_path, smoke=False),
        tmp_path / "c",
        "essays",
        "--x",
    )
    assert run.calls == [
        (
            [
                str(tmp_path / "python"),
                "-P",
                str(Path(ruler_parity.__file__).parent / "ruler_reference.py"),
                "essays",
                "--clone",
                str(tmp_path / "c"),
                "--corpora",
                str(tmp_path / "corpora"),
                "--out",
                str(tmp_path / "out" / "reference"),
                "--nltk-data",
                str(tmp_path / "nltk"),
                "--x",
            ],
        ),
    ]
    assert run.keywords == [{"check": True}]


@pytest.mark.parametrize("smoke", [True, False])
def test_generate_flags_name_the_tokenizer_and_smoke_stand_ins(
    smoke: bool,
    tmp_path: Path,
) -> None:
    flags = _flags(tmp_path, smoke=smoke)
    config = ruler_parity.ruler_config(flags)
    argv = ruler_parity._generate_flags(flags, config, ["vt"])
    assert argv[:4] == [
        "--tokenizer",
        str(SMOKE / "tokenizer" if smoke else tmp_path / "tok"),
        "--template",
        "Phi3",
    ]
    assert ("--split-pattern" in argv) == smoke
    words = str(tmp_path / "out" / "smoke" / "wonderwords")
    assert (words in argv) == smoke


def test_unreached_draw_sites_are_listed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "a.py").write_text(
        "x = rng.choice(w)\n# rng.sample(a, 1)\ny = rng.sample(a, 1)\n",
    )
    (tmp_path / "a_test.py").write_text("rng.choice(w)\n")
    ruler_parity._report_sites("ours", {"getrandbits@a.py:1"}, tmp_path)
    assert (
        capsys.readouterr().out.splitlines()[-1]
        == "[SITES] ours never reached: ['a.py:3']"
    )


def test_help_shows_the_docstring_prose(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.argv", ["ruler_parity", "--help"])
    with pytest.raises(SystemExit):
        ruler_parity.main()
    out = capsys.readouterr().out
    assert "Prove RULER's generation" in out
    assert "exec uv" not in out


def test_help_runs_without_a_docstring(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(ruler_parity, "__doc__", None)
    monkeypatch.setattr("sys.argv", ["ruler_parity", "--help"])
    with pytest.raises(SystemExit):
        ruler_parity.main()
    assert "--smoke" in capsys.readouterr().out


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
