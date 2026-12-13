"""Frequent words extraction (RULER's ``fwe``): name the three most frequent coded words.

A port of NVIDIA/RULER ``scripts/data/synthetic/freq_words_extraction.py`` at
commit db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER). ``scripts/ruler_parity.py`` proves every
sample equal to theirs.

A vocabulary of random lowercase words is ranked; word ``k`` appears
``floor(n k^-alpha / zeta(alpha))`` times in a shuffled text, the top-ranked
one replaced by the noise ``...``; the answer is ranks 2 to 4. The word count
``n`` is found once by growing it until the text exceeds the budget, then
every sample shrinks it until its own vocabulary fits.

Randomness is theirs, draw for draw: one ``random.Random(seed)`` (their
``random.seed``) draws every vocabulary, and a fresh ``random.Random(seed)``
shuffles each vocabulary and each text.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import string

from configgle import Fig

from priml.baselines.ruler.generation import (
    Sample,
    TokenCounter,
    split_answer_prefix,
    stream,
)
from priml.baselines.ruler.metrics import Metric, string_match_all


if TYPE_CHECKING:
    from random import Random

    from scipy.special import zeta

    import numpy as np
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")
    zeta = lazy_import("scipy.special", "zeta")


class FreqWords:
    """One frequent-words task: the Zipf exponent and word shape."""

    class Config(Fig["FreqWords"]):
        """Their ``freq_words_extraction.py`` arguments and constants."""

        alpha: float = 2.0
        """Zeta-distribution exponent; lower is harder (``--alpha``)."""

        coded_wordlen: int = 6
        """Letters per coded word (``--coded_wordlen``)."""

        vocab_size: int = -1
        """Coded words; -1 is a fiftieth of the input budget (``--vocab_size``)."""

        template: str = (
            "Read the following coded text and track the frequency of each coded "
            "word. Find the three most frequently appeared coded words. {context}"
            "\nQuestion: Do not provide any explanation. Please ignore the dots "
            "'....'. What are the three most frequently appeared words in the "
            "above coded text?"
        )
        """Task prompt, inserted into the model's chat template (``template``)."""

        answer_prefix: str = (
            " Answer: According to the coded text above, the three most "
            "frequently appeared words are:"
        )
        """Text after the prompt that starts the answer (``answer_prefix``)."""

        tokens_to_generate: int = 50
        """Tokens reserved for the answer (``tokens_to_generate``)."""

        metric: Metric = string_match_all
        """How predictions are scored (their eval ``metric_fn``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.metric = config.metric

    def generate(
        self,
        *,
        tokens: TokenCounter,
        model_template: str,
        max_seq_length: int,
        num_samples: int,
        seed: int,
    ) -> list[Sample]:
        """Generate samples as their ``sys_kwext`` does.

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
        coder = _Coder(
            rng=stream(seed),
            seed=seed,
            tokens=tokens,
            template=model_template.format(task_template=c.template) + c.answer_prefix,
            config=c,
        )
        budget = max_seq_length - c.tokens_to_generate
        vocab_size = budget // 50 if c.vocab_size == -1 else c.vocab_size
        num_words = coder.input_output(budget, vocab_size=vocab_size)[2]
        samples: list[Sample] = []
        for index in range(num_samples):
            text, answer, _ = coder.input_output(
                budget,
                vocab_size=vocab_size,
                num_words=num_words,
            )
            length = tokens.count(text) + c.tokens_to_generate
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


class _Coder:
    """Draws vocabularies and texts from one stream (their module globals)."""

    def __init__(
        self,
        *,
        rng: Random,
        seed: int,
        tokens: TokenCounter,
        template: str,
        config: FreqWords.Config,
    ) -> None:
        self.rng = rng
        self.seed = seed
        self.tokens = tokens
        self.template = template
        self.config = config

    def input_output(
        self,
        max_len: int,
        *,
        vocab_size: int,
        num_words: int = -1,
    ) -> tuple[str, list[str], int]:
        """Draw a vocabulary, then size the text to ``max_len`` (``generate_input_output``).

        Args:
          max_len: Most tokens the text may hold.
          vocab_size: Coded words drawn.
          num_words: Starting word count, shrunk until the text fits; -1
            grows one from ``max_len // coded_wordlen`` until it overflows.

        Returns:
          text: The rendered prompt.
          answer: Ranks 2 to 4 of the vocabulary.
          num_words: The word count used.

        """
        c = self.config
        vocab: list[str] = [
            "".join(self.rng.choices(string.ascii_lowercase, k=c.coded_wordlen))
            for _ in range(vocab_size)
        ]
        while len(set(vocab)) < vocab_size:
            vocab.append(
                "".join(self.rng.choices(string.ascii_lowercase, k=c.coded_wordlen)),
            )
        vocab = sorted(set(vocab))
        stream(self.seed).shuffle(vocab)
        vocab[0] = "..."
        incremental = max_len // 32
        if num_words > 0:
            text = self._text(vocab, num_words)
            while self.tokens.count(text) > max_len:
                num_words -= incremental
                text = self._text(vocab, num_words)
        else:
            num_words = max_len // c.coded_wordlen
            text = self._text(vocab, num_words)
            while self.tokens.count(text) < max_len:
                num_words += incremental
                text = self._text(vocab, num_words)
            num_words -= incremental
        return self._text(vocab, num_words), vocab[1:4], num_words

    def _text(self, vocab: list[str], num_words: int) -> str:
        """Render the shuffled text of ``num_words`` Zipf-distributed words (``gen_text``)."""
        k = np.arange(len(vocab)) + 1
        counts = num_words * (k**-self.config.alpha) / zeta(self.config.alpha)
        floors = cast(list[int], counts.astype(int).tolist())
        repeated = [word for i, word in enumerate(vocab) for _ in range(floors[i])]
        stream(self.seed).shuffle(repeated)
        return self.template.format(context=" ".join(repeated), query="")
