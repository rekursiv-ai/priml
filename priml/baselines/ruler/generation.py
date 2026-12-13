"""Pieces every RULER task generator shares: the sample, the tokenizer, the fitting.

A port of the shared parts of NVIDIA/RULER ``scripts/data`` at commit
db43f92ff634bbce1c33d1fb15858aec4bba509a (Apache-2.0,
https://github.com/NVIDIA/RULER): the record each ``synthetic/*.py`` writes,
the token count its ``HFTokenizer.text_to_tokens`` gives, the binary search
each generator runs for the largest haystack that fits, and the retry loop
that shrinks a sample until it fits.
"""

from __future__ import annotations

from pathlib import Path
from random import Random
from typing import (
    TYPE_CHECKING,
    NotRequired,
    Protocol,
    TypedDict,
    cast,
    runtime_checkable,
)

import io
import random
import re
import uuid

from configgle import Fig
from nltk.tabdata import PunktDecoder
from nltk.tokenize.punkt import PunktParameters, PunktSentenceTokenizer
from tokenizers import Tokenizer


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.ruler.metrics import Metric


class Sample(TypedDict):
    """One generated example, field for field the jsonl line RULER writes."""

    index: int
    input: str
    outputs: list[str]
    length: int
    length_w_model_temp: int
    answer_prefix: str
    token_position_answer: NotRequired[int]


@runtime_checkable
class Corpus(Protocol):
    """A config reading staged files beneath one directory."""

    working_dir: str | Path | None
    """The directory; None until a parent gives it one."""


def corpus_root(working_dir: str | Path | None) -> Path:
    """Return ``working_dir`` as a path, refusing one never given.

    Args:
      working_dir: A corpus config's directory.

    Returns:
      root: The directory.

    Raises:
      ValueError: It is None.

    """
    if working_dir is None:
        raise ValueError(
            "A corpus needs a working_dir; Ruler.Config gives its own.",  # pragma: no mutate[diagnostic-text] -- Only a person reads it.
        )
    return Path(working_dir)


class TokenCounter(Protocol):
    """Counts the tokens a model's tokenizer splits text into."""

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``, special tokens not added."""
        ...


class SentenceSplitter(Protocol):
    """Splits a document into sentences."""

    def __call__(self, text: str) -> list[str]:
        """Return the sentences of ``text``, in order."""
        ...


class Task(Protocol):
    """A RULER task generator: one ``synthetic/*.py`` script and its arguments."""

    metric: Metric
    """How the task's predictions are scored."""

    def generate(
        self,
        *,
        tokens: TokenCounter,
        model_template: str,
        max_seq_length: int,
        num_samples: int,
        seed: int,
    ) -> list[Sample]:
        """Generate ``num_samples`` samples of at most ``max_seq_length`` tokens.

        Args:
          tokens: The model's token counter.
          model_template: The chat template, with a ``{task_template}`` field.
          max_seq_length: Token budget of input plus generated answer.
          num_samples: Samples generated.
          seed: Seed of every random stream (``--random_seed``).

        Returns:
          samples: In order, indexed from 0.

        """
        ...


class HfTokenizer:
    """A Hugging Face ``tokenizer.json``, counted as RULER's ``HFTokenizer`` counts."""

    class Config(Fig["HfTokenizer"]):
        """Where the tokenizer file is."""

        path: str | Path = (
            "/opt/scratch/datasets/ruler/tokenizers/phi-3-mini-128k-instruct/"
            "tokenizer.json"
        )
        """The model's ``tokenizer.json``."""

    def __init__(self, config: Config) -> None:
        self.tokenizer = Tokenizer.from_file(str(config.path))

    def count(self, text: str) -> int:
        """Return the number of tokens of ``text``, as ``tokenizer.tokenize`` splits it."""
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


class RegexSentences:
    """Sentences split where a regular expression matches (``re.split``).

    Not RULER's splitter, which is nltk's punkt: a stand-in that needs no
    model, for smoke runs.
    """

    class Config(Fig["RegexSentences"]):
        """The boundary pattern."""

        pattern: str = r"(?<=[.!?])\s+"
        """Where one sentence ends and the next begins."""

    def __init__(self, config: Config) -> None:
        self.pattern = re.compile(config.pattern)

    def __call__(self, text: str) -> list[str]:
        """Return the pieces of ``text`` between matches."""
        return cast(list[str], self.pattern.split(text))


class PunktSentences:
    """Sentences as nltk's ``sent_tokenize`` splits them, RULER's splitter.

    ``sent_tokenize`` builds a ``PunktTokenizer``, which finds its
    ``punkt_tab`` model on the ``NLTK_DATA`` search path and reads it with
    ``load_punkt_params``. That reader refuses a directory outside the search
    path, so this reads the same four files from the configured directory
    with the same decoder.
    """

    class Config(Fig["PunktSentences"]):
        """Where the model is."""

        model_dir: str | Path = (
            "/opt/scratch/datasets/ruler/nltk_data/tokenizers/punkt_tab/english"
        )
        """A ``punkt_tab`` language directory."""

    def __init__(self, config: Config) -> None:
        model = Path(config.model_dir)
        decoder = PunktDecoder()
        params = PunktParameters()
        params.collocations = set(
            decoder.tab2tups(text_lines(model / "collocations.tab")),
        )
        params.sent_starters = decoder.txt2set(text_lines(model / "sent_starters.txt"))
        params.abbrev_types = decoder.txt2set(text_lines(model / "abbrev_types.txt"))
        params.ortho_context = decoder.tab2intdict(
            text_lines(model / "ortho_context.tab"),
        )
        self.tokenizer = PunktSentenceTokenizer(params)

    def __call__(self, text: str) -> list[str]:
        """Return the sentences of ``text``."""
        return self.tokenizer.tokenize(text)


def word_list(path: Path) -> list[str]:
    """Read one word per line, as wonderwords' ``_get_words_from_text_file`` does.

    Args:
      path: A word list.

    Returns:
      words: Each line, right-stripped, in file order.

    """
    return [word.rstrip() for word in text_lines(path)]


def text_lines(path: Path) -> list[str]:
    """Return a file's lines as a UTF-8 text-mode ``open`` reads them.

    Args:
      path: A text file.

    Returns:
      lines: Each line with its newline; CRLF and a lone CR read as LF
        (universal newlines).

    """
    return io.StringIO(path.read_bytes().decode(), newline=None).readlines()


def largest_fitting(
    total_tokens: Callable[[int], int],
    *,
    lower: int,
    upper: int,
    budget: int,
) -> int | None:
    """Binary-search the largest size whose sample fits, as each generator does.

    Args:
      total_tokens: Generates a sample of a size; returns its token total.
      lower: Smallest size tried.
      upper: Largest size tried.
      budget: Most tokens a sample may total.

    Returns:
      size: The largest fitting size found, or None when none fit.

    """
    best = None
    while lower <= upper:
        mid = (lower + upper) // 2
        if total_tokens(mid) <= budget:
            best = mid
            lower = mid + 1
        else:
            upper = mid - 1
    return best


def first_fitting[T](
    attempt: Callable[[int], tuple[T, int]],
    *,
    size: int,
    incremental: int,
    budget: int,
) -> tuple[T, int]:
    """Generate until a sample fits, shrinking by ``incremental`` while it can.

    Their loop retries under a bare ``except``: a sample over the budget, or a
    draw that cannot be made at this size (``random.sample`` raising
    ``ValueError``, a short variable chain raising ``IndexError``), costs its
    random draws and is tried again, smaller while the size exceeds
    ``incremental`` and at the same size after.

    Args:
      attempt: Generates a sample of a size; returns it and its token total.
      size: First size tried.
      incremental: Step the size shrinks by.
      budget: Most tokens a sample may total.

    Returns:
      result: The first sample that fits.
      length: Its token total.

    """
    while True:
        try:
            result, length = attempt(size)
        except (ValueError, IndexError):
            pass
        else:
            if length <= budget:
                return result, length
        if size > incremental:
            size -= incremental


def measured(
    render: Callable[[int], tuple[str, list[str]]],
    tokens: TokenCounter,
    tokens_to_generate: int,
    size: int,
) -> tuple[tuple[str, list[str]], int]:
    """Render a sample of ``size``; return it and its tokens plus those reserved.

    Args:
      render: Renders a prompt and its answers at a size.
      tokens: The model's token counter.
      tokens_to_generate: Tokens reserved for the answer.
      size: Haystack size.

    Returns:
      sample: The prompt and its answers.
      length: The prompt's tokens plus ``tokens_to_generate``.

    """
    text, answer = render(size)
    return (text, answer), tokens.count(text) + tokens_to_generate


def split_answer_prefix(text: str, answer_prefix: str) -> tuple[str, str]:
    """Split the rendered answer prefix off the input, as each generator does.

    Args:
      text: The rendered prompt, ending in the answer prefix.
      answer_prefix: The task's unrendered answer prefix; its first ten
        characters locate the rendered one.

    Returns:
      input: The prompt before the prefix.
      prefix: The rendered prefix.

    """
    index = text.rfind(answer_prefix[:10])
    return text[:index], text[index:]


def stream(seed: int) -> Random:
    """Return Python's Mersenne Twister seeded as ``random.seed`` seeds it.

    Every RULER sample is defined by this generator's draws, so no other
    generator can stand in for it.

    Args:
      seed: The seed.

    Returns:
      rng: A fresh generator.

    """
    # Looked up on the module per call: ruler_parity.py counts every draw by
    # installing a counting subclass there, and a name bound at import would
    # escape it.
    return random.Random(seed)  # noqa: S311 -- The benchmark's samples are defined by this generator; it guards no secret.


def draw_uuid(rng: Random) -> str:
    """Return a version-4 UUID string from 128 drawn bits (``generate_random_uuid``)."""
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))
