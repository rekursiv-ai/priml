"""Question answering (RULER's ``qa``): answer from one document among distractors.

A port of NVIDIA/RULER ``scripts/data/synthetic/qa.py`` at commit
db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER). ``scripts/ruler_parity.py`` proves every
sample equal to theirs.

Sample ``i`` asks question ``i`` of a short-context QA set (SQuAD 2.0 dev's
answerable questions, or HotpotQA dev distractor), with its gold documents
hidden among enough other documents of the set to fill the budget: first
those of the same article, then random others.

Randomness is theirs, draw for draw: one ``random.stream(seed)`` (their
``random.seed``) picks the distractors, and a fresh ``random.stream(seed)``
shuffles each sample's documents.
"""

from __future__ import annotations

from dataclasses import field
from functools import partial
from itertools import cycle, islice
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict

from configgle import Fig, Makeable
from treekle import json_loads

from priml.baselines.ruler.generation import (
    Sample,
    TokenCounter,
    corpus_root,
    first_fitting,
    largest_fitting,
    measured,
    split_answer_prefix,
    stream,
)
from priml.baselines.ruler.metrics import Metric, string_match_part


if TYPE_CHECKING:
    from random import Random


DOCUMENT: Final = "Document {i}:\n{document}"
"""How each document is shown (``DOCUMENT_PROMPT``)."""


class Question(TypedDict):
    """One question, its answers, and the documents it draws on, by index."""

    query: str
    outputs: list[str]
    context: list[int]
    more_context: list[int]


class QaSource(Protocol):
    """A QA set read as questions and a sorted list of distinct documents."""

    questions: list[Question]
    documents: list[str]


class Squad:
    """SQuAD 2.0 dev's answerable questions (``read_squad``)."""

    class Config(Fig["Squad"]):
        """Where the set is."""

        working_dir: str | Path | None = None
        """Holds ``squad.json``, SQuAD 2.0's ``dev-v2.0.json``; None inherits."""

    def __init__(self, config: Config) -> None:
        path = corpus_root(config.working_dir) / "squad.json"
        data = json_loads(path.read_bytes().decode(), _SquadFile)
        self.documents = sorted(
            {p["context"] for d in data["data"] for p in d["paragraphs"]},
        )
        index = {document: i for i, document in enumerate(self.documents)}
        self.questions: list[Question] = []
        for article in data["data"]:
            siblings = [index[p["context"]] for p in article["paragraphs"]]
            for p in article["paragraphs"]:
                own = index[p["context"]]
                self.questions.extend(
                    {
                        "query": qa["question"],
                        "outputs": [a["text"] for a in qa["answers"]],
                        "context": [own],
                        "more_context": [i for i in siblings if i != own],
                    }
                    for qa in p["qas"]
                    if not qa["is_impossible"]
                )


class HotpotQa:
    """HotpotQA dev distractor's questions (``read_hotpotqa``)."""

    class Config(Fig["HotpotQa"]):
        """Where the set is."""

        working_dir: str | Path | None = None
        """Holds ``hotpotqa.json``, ``hotpot_dev_distractor_v1.json``; None inherits."""

    def __init__(self, config: Config) -> None:
        path = corpus_root(config.working_dir) / "hotpotqa.json"
        data = json_loads(path.read_bytes().decode(), list[_HotpotItem])
        self.documents = sorted(
            {
                _hotpot_document(title, lines)
                for d in data
                for title, lines in d["context"]
            },
        )
        index = {document: i for i, document in enumerate(self.documents)}
        self.questions: list[Question] = [
            {
                "query": d["question"],
                "outputs": [d["answer"]],
                "context": [
                    index[_hotpot_document(title, lines)]
                    for title, lines in d["context"]
                ],
                "more_context": [],
            }
            for d in data
        ]


class Qa:
    """One QA task: its source set."""

    class Config(Fig["Qa"]):
        """Their ``qa.py`` arguments and ``TASKS['qa']``."""

        source: Makeable[QaSource] = field(default_factory=Squad.Config)
        """The QA set (``--dataset``)."""

        template: str = (
            "Answer the question based on the given documents. Only give me the "
            "answer and do not output any other words.\n\nThe following are "
            "given documents.\n\n{context}\n\nAnswer the question based on the "
            "given documents. Only give me the answer and do not output any "
            "other words.\n\nQuestion: {query}"
        )
        """Task prompt, inserted into the model's chat template (``template``)."""

        answer_prefix: str = " Answer:"
        """Text after the prompt that starts the answer (``answer_prefix``)."""

        tokens_to_generate: int = 32
        """Tokens reserved for the answer (``tokens_to_generate``)."""

        metric: Metric = string_match_part
        """How predictions are scored (their eval ``metric_fn``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metric = config.metric
        self.source = config.source.make()

    def generate(
        self,
        *,
        tokens: TokenCounter,
        model_template: str,
        max_seq_length: int,
        num_samples: int,
        seed: int,
    ) -> list[Sample]:
        """Generate samples as their ``generate_samples`` does.

        Args:
          tokens: The model's token counter.
          model_template: The chat template, with a ``{task_template}`` field.
          max_seq_length: Token budget of input plus generated answer.
          num_samples: Samples generated; sample ``i`` asks question ``i``.
          seed: Seed of every random stream.

        Returns:
          samples: In order, indexed from 0.

        """
        c = self.config
        rng = stream(seed)
        template = model_template.format(task_template=c.template) + c.answer_prefix
        render = partial(self._input_output, rng=rng, template=template, seed=seed)
        tokens_per_doc = tokens.count(render(0, 10)[0]) / 10
        best = largest_fitting(
            lambda size: tokens.count(render(0, size)[0]) + c.tokens_to_generate,
            lower=10,
            upper=max(int((max_seq_length / tokens_per_doc) * 3), 20),
            budget=max_seq_length,
        )
        samples: list[Sample] = []
        for index in range(num_samples):
            (text, answer), length = first_fitting(
                partial(measured, partial(render, index), tokens, c.tokens_to_generate),
                size=10 if best is None else best,
                incremental=10,
                budget=max_seq_length,
            )
            prompt, prefix = split_answer_prefix(text, c.answer_prefix)
            samples.append(
                {
                    "index": index,
                    "input": prompt,
                    "outputs": answer,
                    "length": length,
                    "length_w_model_temp": length,
                    "answer_prefix": prefix,
                },
            )
        return samples

    def _input_output(
        self,
        index: int,
        num_docs: int,
        *,
        rng: Random,
        template: str,
        seed: int,
    ) -> tuple[str, list[str]]:
        """Render question ``index`` among ``num_docs`` documents (``generate_input_output``)."""
        question = self.source.questions[index]
        documents = self.source.documents
        gold, more = question["context"], question["more_context"]
        if num_docs < len(documents):
            if num_docs - len(gold) > len(more):
                taken = set(gold + more)
                others = [i for i in range(len(documents)) if i not in taken]
                chosen = (
                    gold + more + rng.sample(others, num_docs - len(gold) - len(more))
                )
            else:
                chosen = gold + rng.sample(more, num_docs - len(gold))
            shown = [documents[i] for i in chosen]
        else:
            shown = list(islice(cycle(documents), num_docs))
        stream(seed).shuffle(shown)
        context = "\n\n".join(
            DOCUMENT.format(i=i + 1, document=document)
            for i, document in enumerate(shown)
        )
        text = template.format(context=context, query=question["query"])
        return text, question["outputs"]


def _hotpot_document(title: str, lines: list[str]) -> str:
    """Return a HotpotQA document: its title, a newline, its sentences joined."""
    return f"{title}\n{''.join(lines)}"


class _SquadAnswer(TypedDict):
    text: str


class _SquadQuestion(TypedDict):
    question: str
    answers: list[_SquadAnswer]
    is_impossible: bool


class _SquadParagraph(TypedDict):
    context: str
    qas: list[_SquadQuestion]


class _SquadArticle(TypedDict):
    paragraphs: list[_SquadParagraph]


class _SquadFile(TypedDict):
    data: list[_SquadArticle]


class _HotpotItem(TypedDict):
    question: str
    answer: str
    context: list[tuple[str, list[str]]]
