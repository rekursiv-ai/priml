"""Common words extraction (RULER's ``cwe``): name the most repeated words of a list.

A port of NVIDIA/RULER ``scripts/data/synthetic/common_words_extraction.py``
at commit db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER). ``scripts/ruler_parity.py`` proves every
sample equal to theirs.

A numbered word list repeats ``num_cw`` common words ``freq_cw`` times and the
rest ``freq_ucw`` times; the answer is the common words. Words come from
wonderwords' noun, adjective, and verb lists, shuffled once, or from a large
English list when the sample needs more. Below 4096 tokens, frequencies drop
to 6 and 1. Each prompt is preceded by ``num_fewshot`` solved examples.

Randomness is theirs, draw for draw: one ``random.stream(seed)`` (their
``random.seed``) samples every word list, and a fresh ``random.stream(seed)``
shuffles the vocabulary once and each word list (their
``random.Random(args.random_seed).shuffle``).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from configgle import Fig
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
    word_list,
)
from priml.baselines.ruler.metrics import Metric, string_match_all


if TYPE_CHECKING:
    from random import Random


class CommonWords:
    """One common-words task: frequencies, common-word count, and shots."""

    class Config(Fig["CommonWords"]):
        """Their ``common_words_extraction.py`` arguments and constants."""

        freq_cw: int = 30
        """Repeats of each common word (``--freq_cw``)."""

        freq_ucw: int = 3
        """Repeats of each uncommon word (``--freq_ucw``)."""

        num_cw: int = 10
        """Common words, the answer's length (``--num_cw``)."""

        num_fewshot: int = 1
        """Solved examples before the prompt (``--num_fewshot``)."""

        working_dir: str | Path | None = None
        """Holds ``wonderwords/*list.txt`` and ``english_words.json``; None inherits."""

        template: str = (
            "Below is a numbered list of words. In these words, some appear more "
            "often than others. Memorize the ones that appear most often.\n"
            "{context}\nQuestion: What are the 10 most common words in the above "
            "list?"
        )
        """Task prompt, inserted into the model's chat template (``template``)."""

        answer_prefix: str = (
            " Answer: The top 10 words that appear most often in the list are:"
        )
        """Text after the prompt that starts the answer (``answer_prefix``)."""

        tokens_to_generate: int = 120
        """Tokens reserved for the answer (``tokens_to_generate``)."""

        metric: Metric = string_match_all
        """How predictions are scored (their eval ``metric_fn``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metric = config.metric
        root = corpus_root(config.working_dir)
        self.english = list(
            json_loads(
                (root / "english_words.json").read_bytes().decode(),
                dict[str, str],
            ).values(),
        )
        self.lists = [
            word_list(root / "wonderwords" / name)
            for name in ("nounlist.txt", "adjectivelist.txt", "verblist.txt")
        ]

    def generate(
        self,
        *,
        tokens: TokenCounter,
        model_template: str,
        max_seq_length: int,
        num_samples: int,
        seed: int,
    ) -> list[Sample]:
        """Generate samples as their ``sys_word_pair_random`` does.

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
        words = sorted(set(self.lists[0] + self.lists[1] + self.lists[2]))
        stream(seed).shuffle(words)
        template = model_template.format(task_template=c.template) + c.answer_prefix
        render = partial(
            self._input_output,
            rng=rng,
            words=words,
            template=template,
            seed=seed,
            short=max_seq_length < 4096,
        )
        tokens_per_word = tokens.count(render(4096)[0]) / 4096
        best = largest_fitting(
            lambda size: tokens.count(render(size)[0]) + c.tokens_to_generate,
            lower=10,
            upper=max(int(max_seq_length // tokens_per_word) * 2, 20),
            budget=max_seq_length,
        )
        samples: list[Sample] = []
        for index in range(num_samples):
            (text, answer), length = first_fitting(
                partial(measured, render, tokens, c.tokens_to_generate),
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
        num_words: int,
        *,
        rng: Random,
        words: list[str],
        template: str,
        seed: int,
        short: bool,
    ) -> tuple[str, list[str]]:
        """Render the solved examples, then the prompt (``generate_input_output``)."""
        c = self.config
        example = partial(self._example, rng=rng, words=words, seed=seed)
        if short:
            shots = [example(20, 3, 1) for _ in range(c.num_fewshot)]
            context, answer = example(num_words, 6, 1)
        else:
            shots = [example(40, 10, 3) for _ in range(c.num_fewshot)]
            context, answer = example(num_words, c.freq_cw, c.freq_ucw)
        rendered = [
            template.format(num_cw=c.num_cw, context=shot, query="")
            + " "
            + _numbered(shot_answer)
            for shot, shot_answer in shots
        ]
        prompt = template.format(num_cw=c.num_cw, context=context, query="")
        return "\n".join(rendered) + "\n" + prompt, answer

    def _example(
        self,
        num_words: int,
        common_repeats: int,
        uncommon_repeats: int,
        *,
        rng: Random,
        words: list[str],
        seed: int,
    ) -> tuple[str, list[str]]:
        """Draw one numbered word list and its common words (``get_example``)."""
        pool = words if num_words <= len(words) else self.english
        chosen = rng.sample(pool, num_words)
        common = chosen[: self.config.num_cw]
        uncommon = chosen[self.config.num_cw :]
        listed = common * common_repeats + uncommon * uncommon_repeats
        stream(seed).shuffle(listed)
        return _numbered(listed), common


def _numbered(words: list[str]) -> str:
    """Return ``"1. w1 2. w2 ..."``."""
    return " ".join(f"{i + 1}. {word}" for i, word in enumerate(words))
