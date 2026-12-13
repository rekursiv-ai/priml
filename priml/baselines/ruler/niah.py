"""Needle in a haystack (RULER's ``niah``): find the values hidden for some keys.

A port of NVIDIA/RULER ``scripts/data/synthetic/niah.py`` at commit
db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER). ``scripts/ruler_parity.py`` proves every
sample equal to theirs.

Needles ``"One of the special magic {type} for {key} is: {value}."`` are hidden
in a haystack; the prompt asks for the values of ``num_needle_q`` of the keys.
The haystack is repeated noise sentences, an essay corpus split into
sentences, or more needles with other keys (distractors); keys and values are
words, 7-digit numbers, or UUIDs. Each choice is an injected piece here where
theirs is a string argument.

Randomness is theirs, draw for draw: one ``random.stream(seed)`` (their
``random.seed(args.random_seed)``) draws keys, values, distractors, positions,
and queries in their order, and a fresh ``random.stream(seed)`` shuffles each
sample's needles (their ``random.Random(args.random_seed).shuffle``).
"""

from __future__ import annotations

from dataclasses import field
from functools import cache, partial
from itertools import cycle, islice
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast

import math
import re

from configgle import Fig, Makeable
from treekle import json_loads

import numpy as np

from priml.baselines.ruler.generation import (
    Sample,
    SentenceSplitter,
    TokenCounter,
    corpus_root,
    draw_uuid,
    first_fitting,
    largest_fitting,
    measured,
    split_answer_prefix,
    stream,
    word_list,
)
from priml.baselines.ruler.metrics import Metric, string_match_all


if TYPE_CHECKING:
    from collections.abc import Callable
    from random import Random


NEEDLE: Final = "One of the special magic {type_needle_v} for {key} is: {value}."
"""One needle; also each line of the distractor haystack."""

NOISE: Final = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. There "
    "and back again."
)
"""One line of the noise haystack."""

DEPTHS: Final = cast(
    list[int],
    np.round(np.linspace(0, 100, num=40)).astype(int).tolist(),
)
"""Percent depths an essay needle may sit at (``DEPTHS``)."""


class NeedleKind(Protocol):
    """What keys or values are: a plural name for the prompt and a draw."""

    name: str
    """Plural noun the prompt calls them, e.g. ``numbers``."""

    def draw(self, rng: Random) -> str:
        """Draw one (``generate_random``)."""
        ...


class Numbers:
    """Random numbers of a fixed digit count (``generate_random_number``)."""

    class Config(Fig["Numbers"]):
        """Digit count."""

        digits: int = 7
        """Digits of each number (``num_digits``)."""

    def __init__(self, config: Config) -> None:
        self.name = "numbers"
        self.digits = config.digits

    def draw(self, rng: Random) -> str:
        """Draw a number of ``digits`` digits."""
        lower = math.prod([10] * (self.digits - 1))
        return str(rng.randint(lower, 10 * lower - 1))


class Words:
    """Random ``adjective-noun`` pairs from wonderwords' lists (``generate_random_word``)."""

    class Config(Fig["Words"]):
        """Where the word lists are."""

        working_dir: str | Path | None = None
        """Holds ``wonderwords/{adjective,noun}list.txt``; None inherits Ruler's."""

    def __init__(self, config: Config) -> None:
        self.name = "words"
        self.words = adjective_nouns(corpus_root(config.working_dir) / "wonderwords")

    def draw(self, rng: Random) -> str:
        """Draw one pair."""
        return rng.choice(self.words)


class Uuids:
    """Random version-4 UUIDs (``generate_random_uuid``)."""

    class Config(Fig["Uuids"]):
        """No parameters."""

    def __init__(self, config: Config) -> None:
        del config
        self.name = "uuids"

    def draw(self, rng: Random) -> str:
        """Draw one UUID."""
        return draw_uuid(rng)


class Haystack(Protocol):
    """Builds the context the needles are hidden in."""

    def incremental(self, max_seq_length: int) -> int:
        """Return the size step of the haystack search at ``max_seq_length``."""
        ...

    def context(
        self,
        size: int,
        needles: list[str],
        *,
        rng: Random,
        distractor: Callable[[], str],
    ) -> str:
        """Return a haystack of ``size`` units with ``needles`` inserted, in order.

        Args:
          size: Haystack units: words, noise lines, or distractor lines.
          needles: The needles, already shuffled.
          rng: The task's generator.
          distractor: Draws one distractor needle.

        Returns:
          context: The haystack text.

        """
        ...


class NoiseHaystack:
    """Repeated noise lines, needles inserted between them (``type_haystack=noise``)."""

    class Config(Fig["NoiseHaystack"]):
        """No parameters."""

    def __init__(self, config: Config) -> None:
        del config

    def incremental(self, max_seq_length: int) -> int:
        """Return 5 below 4096 tokens, else 25."""
        return 5 if max_seq_length < 4096 else 25

    def context(
        self,
        size: int,
        needles: list[str],
        *,
        rng: Random,
        distractor: Callable[[], str],
    ) -> str:
        """Return ``size`` noise lines with the needles inserted."""
        del distractor
        return _insert_lines([NOISE] * size, needles, rng)


class NeedleHaystack:
    """Distractor needles with other keys and values (``type_haystack=needle``)."""

    class Config(Fig["NeedleHaystack"]):
        """No parameters."""

    def __init__(self, config: Config) -> None:
        del config

    def incremental(self, max_seq_length: int) -> int:
        """Return 5 below 4096 tokens, else 25."""
        return 5 if max_seq_length < 4096 else 25

    def context(
        self,
        size: int,
        needles: list[str],
        *,
        rng: Random,
        distractor: Callable[[], str],
    ) -> str:
        """Return ``size`` distractor lines with the needles inserted."""
        return _insert_lines([distractor() for _ in range(size)], needles, rng)


class EssayHaystack:
    """An essay corpus cut to a word count, needles between its sentences.

    Their ``type_haystack=essay``: the corpus's words joined, repeated when
    too short, split into sentences, and each needle inserted at a depth
    drawn from :data:`DEPTHS`.
    """

    class Config(Fig["EssayHaystack"]):
        """The corpus and the sentence splitter."""

        working_dir: str | Path | None = None
        """Holds ``PaulGrahamEssays.json``, ``{"text": ...}``; None inherits Ruler's."""

        splitter: Makeable[SentenceSplitter] | None = None
        """Sentence splitter (their nltk ``sent_tokenize``); required."""

    def __init__(self, config: Config) -> None:
        if config.splitter is None:
            raise ValueError(
                "EssayHaystack needs a sentence splitter.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
            )
        self.splitter = config.splitter.make()
        path = corpus_root(config.working_dir) / "PaulGrahamEssays.json"
        text = json_loads(path.read_bytes().decode(), _Essay)
        self.words = re.sub(r"\s+", " ", text["text"]).split(" ")

    def incremental(self, max_seq_length: int) -> int:
        """Return 500 at every length."""
        del max_seq_length
        return 500

    def context(
        self,
        size: int,
        needles: list[str],
        *,
        rng: Random,
        distractor: Callable[[], str],
    ) -> str:
        """Return the first ``size`` words, repeated as needed, with the needles.

        Args:
          size: Words of the corpus kept.
          needles: The needles, already shuffled.
          rng: The task's generator; draws each needle's depth.
          distractor: Unused; the essay holds no distractors.

        Returns:
          context: Sentences with a needle after each drawn depth.

        """
        del distractor
        text = " ".join(islice(cycle(self.words), size))
        sentences = self.splitter(text.strip())
        positions = [
            0,
            *sorted(
                int(len(sentences) * (depth / 100))
                for depth in rng.sample(DEPTHS, len(needles))
            ),
            len(sentences),
        ]
        parts: list[str] = []
        for i in range(1, len(positions)):
            parts.append(" ".join(sentences[positions[i - 1] : positions[i]]))
            if i - 1 < len(needles):
                parts.append(needles[i - 1])
        return " ".join(parts)


class Niah:
    """One needle-in-a-haystack task: its haystack, needles, and query count."""

    class Config(Fig["Niah"]):
        """Their ``niah.py`` arguments and ``TASKS['niah']``."""

        haystack: Makeable[Haystack] = field(default_factory=EssayHaystack.Config)
        """Context the needles hide in (``--type_haystack``)."""

        key: Makeable[NeedleKind] = field(default_factory=Words.Config)
        """What keys are (``--type_needle_k``)."""

        value: Makeable[NeedleKind] = field(default_factory=Numbers.Config)
        """What values are (``--type_needle_v``)."""

        num_needle_k: int = 1
        """Keys hidden; raised to ``num_needle_q`` (``--num_needle_k``)."""

        num_needle_v: int = 1
        """Values hidden per key (``--num_needle_v``)."""

        num_needle_q: int = 1
        """Keys asked about (``--num_needle_q``)."""

        template: str = (
            "Some special magic {type_needle_v} are hidden within the following "
            "text. Make sure to memorize it. I will quiz you about the "
            "{type_needle_v} afterwards.\n{context}\nWhat are all the special "
            "magic {type_needle_v} for {query} mentioned in the provided text?"
        )
        """Task prompt, inserted into the model's chat template (``template``)."""

        answer_prefix: str = (
            " The special magic {type_needle_v} for {query} mentioned in the "
            "provided text are"
        )
        """Text after the prompt that starts the answer (``answer_prefix``)."""

        tokens_to_generate: int = 128
        """Tokens reserved for the answer (``tokens_to_generate``)."""

        metric: Metric = string_match_all
        """How predictions are scored (their eval ``metric_fn``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metric = config.metric
        self.haystack = config.haystack.make()
        self.key = config.key.make()
        self.value = config.value.make()
        self.num_needle_k = max(config.num_needle_k, config.num_needle_q)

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
          num_samples: Samples generated.
          seed: Seed of every random stream.

        Returns:
          samples: In order, indexed from 0.

        """
        c = self.config
        rng = stream(seed)
        template = model_template.format(task_template=c.template) + c.answer_prefix
        render = partial(self._input_output, rng=rng, template=template, seed=seed)
        incremental = self.haystack.incremental(max_seq_length)
        tokens_per_haystack = tokens.count(render(incremental)[0]) / incremental
        best = largest_fitting(
            lambda size: tokens.count(render(size)[0]) + c.tokens_to_generate,
            lower=incremental,
            upper=max(int((max_seq_length / tokens_per_haystack) * 3), incremental * 2),
            budget=max_seq_length,
        )
        samples: list[Sample] = []
        for index in range(num_samples):
            (text, answer), length = first_fitting(
                partial(measured, render, tokens, c.tokens_to_generate),
                size=incremental if best is None else best,
                incremental=incremental,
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
                    "token_position_answer": tokens.count(
                        prompt[: prompt.find(answer[0])],
                    ),
                },
            )
        return samples

    def _input_output(
        self,
        size: int,
        *,
        rng: Random,
        template: str,
        seed: int,
    ) -> tuple[str, list[str]]:
        """Render one prompt and its answers (``generate_input_output``)."""
        c = self.config
        keys: list[str] = []
        values: list[list[str]] = []
        needles: list[str] = []
        for _ in range(self.num_needle_k):
            keys.append(self.key.draw(rng))
            value: list[str] = []
            for _ in range(c.num_needle_v):
                value.append(self.value.draw(rng))
                needles.append(
                    NEEDLE.format(
                        type_needle_v=self.value.name,
                        key=keys[-1],
                        value=value[-1],
                    ),
                )
            values.append(value)
        stream(seed).shuffle(needles)
        context = self.haystack.context(
            size,
            needles,
            rng=rng,
            distractor=partial(self._distractor, rng),
        )
        indices = rng.sample(range(self.num_needle_k), c.num_needle_q)
        queries = [keys[i] for i in indices]
        answers = [a for i in indices for a in values[i]]
        query = (
            ", ".join(queries[:-1]) + ", and " + queries[-1]
            if len(queries) > 1
            else queries[0]
        )
        type_needle_v = self.value.name
        if c.num_needle_q * c.num_needle_v == 1:
            for old, new in (
                ("Some", "A"),
                ("are all", "is"),
                ("are", "is"),
                ("answers", "answer"),
            ):
                template = template.replace(old, new)
            type_needle_v = type_needle_v[:-1]
        text = template.format(
            type_needle_v=type_needle_v,
            context=context,
            query=query,
        )
        return text, answers

    def _distractor(self, rng: Random) -> str:
        """Draw one distractor needle: a key, then a value."""
        return NEEDLE.format(
            type_needle_v=self.value.name,
            key=self.key.draw(rng),
            value=self.value.draw(rng),
        )


@cache
def adjective_nouns(directory: Path) -> list[str]:
    """Return every distinct ``adjective-noun`` pair, sorted (their ``words``).

    Args:
      directory: Holds ``adjectivelist.txt`` and ``nounlist.txt``.

    Returns:
      words: Sorted, without duplicates.

    """
    nouns = word_list(directory / "nounlist.txt")
    adjectives = word_list(directory / "adjectivelist.txt")
    return sorted({f"{adj}-{noun}" for adj in adjectives for noun in nouns})


def _insert_lines(lines: list[str], needles: list[str], rng: Random) -> str:
    """Insert each needle at a drawn line index, last index first; join by lines."""
    indexes = sorted(rng.sample(range(len(lines)), len(needles)), reverse=True)
    for i, index in enumerate(indexes):
        lines.insert(index, needles[i])
    return "\n".join(lines)


class _Essay(TypedDict):
    text: str
