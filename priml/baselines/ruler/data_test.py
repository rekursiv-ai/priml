from __future__ import annotations

from pathlib import Path
from typing import Final

from priml.baselines.ruler.data import PHI3_TEMPLATE, Ruler, synthetic
from priml.baselines.ruler.generation import HfTokenizer, RegexSentences
from priml.baselines.ruler.niah import EssayHaystack, Niah, Words
from priml.baselines.ruler.qa import Qa, Squad
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent

SMOKE: Final[Path] = _CWD / "testdata" / "smoke"


def test_the_suite_is_their_thirteen_tasks_in_order() -> None:
    assert list(synthetic()) == [
        "niah_single_1",
        "niah_single_2",
        "niah_single_3",
        "niah_multikey_1",
        "niah_multikey_2",
        "niah_multikey_3",
        "niah_multivalue",
        "niah_multiquery",
        "vt",
        "cwe",
        "fwe",  # codespell:ignore fwe
        "qa_1",
        "qa_2",
    ]


def test_the_benchmark_config_matches_the_golden() -> None:
    """Pin every task's arguments (``synthetic.yaml``) and every default, finalized."""
    assert_pprint_golden(test_file=__file__, name="ruler", config=Ruler.Config())


def test_the_benchmark_defaults_are_theirs() -> None:
    config = Ruler.Config()
    assert config.seq_lengths == [131_072, 65_536, 32_768, 16_384, 8_192, 4_096]
    assert (config.num_samples, config.seed) == (500, 42)
    assert config.model_template.format(task_template="T") == "T"
    assert (
        PHI3_TEMPLATE.format(task_template="T") == "<|user|>\nT<|end|>\n<|assistant|>\n"
    )


def test_the_root_and_splitter_reach_every_task_that_lacks_them() -> None:
    config = Ruler.Config()
    config.working_dir = SMOKE
    splitter = config.splitter = RegexSentences.Config()
    mine = Niah.Config()
    mine.haystack = EssayHaystack.Config()
    mine.haystack.working_dir = "/elsewhere"
    mine.haystack.splitter = RegexSentences.Config()
    config.tasks["mine"] = mine
    config.finalize()
    essay = config.tasks["niah_single_2"]
    assert isinstance(essay, Niah.Config)
    assert isinstance(essay.haystack, EssayHaystack.Config)
    assert isinstance(essay.key, Words.Config)
    assert (essay.haystack.working_dir, essay.key.working_dir) == (SMOKE, SMOKE)
    assert essay.haystack.splitter is splitter
    qa = config.tasks["qa_1"]
    assert isinstance(qa, Qa.Config)
    assert isinstance(qa.source, Squad.Config)
    assert qa.source.working_dir == SMOKE
    assert mine.haystack.working_dir == "/elsewhere"
    assert mine.haystack.splitter is not splitter


def test_samples_are_generated_and_scored_by_the_named_task() -> None:
    config = Ruler.Config()
    config.tasks = {"qa_1": config.tasks["qa_1"]}
    config.model_template = PHI3_TEMPLATE
    config.working_dir = SMOKE
    tokenizer = config.tokenizer = HfTokenizer.Config()
    tokenizer.path = SMOKE / "tokenizer" / "tokenizer.json"
    config.num_samples = 3
    ruler = config.make()
    samples = ruler.samples("qa_1", 1024)
    assert samples == ruler.tasks["qa_1"].generate(
        tokens=ruler.tokenizer,
        model_template=PHI3_TEMPLATE,
        max_seq_length=1024,
        num_samples=3,
        seed=42,
    )
    assert [s["index"] for s in samples] == [0, 1, 2]
    assert samples[0]["input"].startswith("<|user|>\nAnswer the question")
    preds = [samples[0]["outputs"][0].upper(), "", " \x01no"]
    # Part match: the first holds an answer; the second is empty, a null.
    assert ruler.score("qa_1", preds, samples) == (round(1 / 3 * 100, 2), "1/3")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
