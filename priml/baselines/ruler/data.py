"""The RULER benchmark: its 13 tasks, generated per length and scored.

A port of NVIDIA/RULER ``scripts/data/prepare.py``, ``scripts/synthetic.yaml``,
``scripts/config_tasks.sh``, and the model templates of
``scripts/data/template.py`` at commit
db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER). Each task generator is ported in its own
module; ``scripts/ruler_parity.py`` proves every sample and score equal to
theirs.

Their ``run.sh`` runs ``prepare.py`` once per task and length, each in a fresh
process with ``--random_seed 42``, so every (task, length) pair starts its
streams from the seed: here each :meth:`Ruler.samples` call does.

The essay haystack's corpus (``PaulGrahamEssays.json``) is scraped by their
``download_paulgraham_essay.py`` from live web pages; the authors' 2024 copy
was never released and cannot be recovered. ``scripts/prepare_data.py``
rebuilds it from Wayback Machine captures pinned by timestamp and digest, so
"the authors' samples" means their generator run on that pinned corpus, not
the samples behind their published predictions.

Their published numbers predate this commit and are not reconstructible from
the repository: 32 commits touched ``scripts/data`` after the Phi3-mini row
(README ``88f1b54``), among them the binary-search sizing (``56ea4ef``) that
changes every haystack's size; the essays were concatenated in filesystem
order until ``fb07f10``; and the ``Phi3`` template postdates the row
(``190af59``). At this commit ``qa_2`` at 4,096 tokens never finishes with the
Phi-3 tokenizer and seed 42 (question 7 retries 8 documents forever); the
README gives the evidence.
"""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import Final, Self, override

from configgle import Fig, Makeable

from priml.baselines.ruler.common_words import CommonWords
from priml.baselines.ruler.freq_words import FreqWords
from priml.baselines.ruler.generation import (
    Corpus,
    HfTokenizer,
    PunktSentences,
    Sample,
    SentenceSplitter,
    Task,
    TokenCounter,
)
from priml.baselines.ruler.metrics import task_score
from priml.baselines.ruler.niah import (
    EssayHaystack,
    NeedleHaystack,
    Niah,
    NoiseHaystack,
    Uuids,
)
from priml.baselines.ruler.qa import HotpotQa, Qa
from priml.baselines.ruler.variable_tracking import VariableTracking


PHI3_TEMPLATE: Final = "<|user|>\n{task_template}<|end|>\n<|assistant|>\n"
"""Their ``Templates['Phi3']``."""


def synthetic() -> dict[str, Makeable[Task]]:
    """Return the 13 tasks of their ``synthetic`` benchmark, in its order.

    Returns:
      tasks: ``synthetic.yaml``'s configurations by name.

    """
    niah_single_1 = Niah.Config()
    niah_single_1.haystack = NoiseHaystack.Config()
    niah_single_2 = Niah.Config()
    niah_single_3 = Niah.Config()
    niah_single_3.value = Uuids.Config()
    niah_multikey_1 = Niah.Config()
    niah_multikey_1.num_needle_k = 4
    niah_multikey_2 = Niah.Config()
    niah_multikey_2.haystack = NeedleHaystack.Config()
    niah_multikey_3 = Niah.Config()
    niah_multikey_3.haystack = NeedleHaystack.Config()
    niah_multikey_3.key = Uuids.Config()
    niah_multikey_3.value = Uuids.Config()
    niah_multivalue = Niah.Config()
    niah_multivalue.num_needle_v = 4
    niah_multiquery = Niah.Config()
    niah_multiquery.num_needle_q = 4
    qa_2 = Qa.Config()
    qa_2.source = HotpotQa.Config()
    return {
        "niah_single_1": niah_single_1,
        "niah_single_2": niah_single_2,
        "niah_single_3": niah_single_3,
        "niah_multikey_1": niah_multikey_1,
        "niah_multikey_2": niah_multikey_2,
        "niah_multikey_3": niah_multikey_3,
        "niah_multivalue": niah_multivalue,
        "niah_multiquery": niah_multiquery,
        "vt": VariableTracking.Config(),
        "cwe": CommonWords.Config(),
        "fwe": FreqWords.Config(),  # spellchecker:disable-line
        "qa_1": Qa.Config(),
        "qa_2": qa_2,
    }


class Ruler:
    """Every task of the benchmark, generated at a length and scored."""

    class Config(Fig["Ruler"]):
        """The task suite, the model's tokenizer and template, and the sample count."""

        tasks: dict[str, Makeable[Task]] = field(default_factory=synthetic)
        """Tasks by name, in their order (``synthetic.yaml``, ``config_tasks.sh``)."""

        seq_lengths: list[int] = field(
            default_factory=lambda: [131_072, 65_536, 32_768, 16_384, 8_192, 4_096],
        )
        """Token budgets evaluated, in their order (``SEQ_LENGTHS``)."""

        num_samples: int = 500
        """Samples per task and length (``NUM_SAMPLES``)."""

        seed: int = 42
        """Seed of every task's streams; part of the benchmark (``--random_seed``)."""

        model_template: str = "{task_template}"
        """The model's chat template, with a ``{task_template}`` field (``base``)."""

        tokenizer: Makeable[TokenCounter] = field(default_factory=HfTokenizer.Config)
        """The model's tokenizer, which sizes every haystack."""

        splitter: Makeable[SentenceSplitter] = field(
            default_factory=PunktSentences.Config,
        )
        """Sentence splitter given to every essay haystack lacking one."""

        working_dir: str | Path = "/opt/scratch/datasets/ruler"
        """Staged corpora (``scripts/prepare_data.py``), given to every task lacking one."""

        @override
        def finalize(self) -> Self:
            for task in self.tasks.values():
                nodes: list[object] = [task]
                if isinstance(task, Niah.Config):
                    nodes += [task.haystack, task.key, task.value]
                if isinstance(task, Qa.Config):
                    nodes.append(task.source)
                for node in nodes:
                    if isinstance(node, Corpus) and node.working_dir is None:
                        node.working_dir = self.working_dir
                    if isinstance(node, EssayHaystack.Config) and node.splitter is None:
                        node.splitter = self.splitter
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.tokenizer = config.tokenizer.make()
        self.tasks = {name: task.make() for name, task in config.tasks.items()}

    def samples(self, task: str, max_seq_length: int) -> list[Sample]:
        """Generate one task's samples at one length, as ``prepare.py`` does.

        Args:
          task: A name in ``tasks``.
          max_seq_length: Token budget of input plus generated answer.

        Returns:
          samples: ``num_samples`` samples, in order.

        """
        return self.tasks[task].generate(
            tokens=self.tokenizer,
            model_template=self.config.model_template,
            max_seq_length=max_seq_length,
            num_samples=self.config.num_samples,
            seed=self.config.seed,
        )

    def score(
        self,
        task: str,
        preds: list[str],
        samples: list[Sample],
    ) -> tuple[float, str]:
        """Score one task's raw predictions on its samples, as ``evaluate.py`` does.

        Args:
          task: A name in ``tasks``.
          preds: The model's generated text per sample, in sample order.
          samples: The samples the predictions answer.

        Returns:
          score: The task's metric, percent to 2 decimals.
          nulls: ``"<empty predictions>/<predictions>"``.

        """
        return task_score(
            self.tasks[task].metric,
            preds,
            [sample["outputs"] for sample in samples],
        )
