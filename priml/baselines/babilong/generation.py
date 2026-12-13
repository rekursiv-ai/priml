"""BABILong samples: bAbI facts hidden among sentences of background text.

A port of ``SentenceSampler`` and ``NoiseInjectionDataset`` from
``babilong/babilong_utils.py`` and of the per-length loop of
``data/create_tasks.py``, booydar/babilong at commit
7a6efee29f5cac03c3c410e6799c80fd2ffe3610 (Apache-2.0,
https://github.com/booydar/babilong). ``scripts/babilong_parity.py`` proves
every sample equal to theirs: background, fact positions, token ids, and
decoded text, in order, with every random draw pinned.

A sample of ``sample_size`` tokens takes its question's facts, then fills the
rest with whole sentences of background text drawn from random places in
random books, cutting the last one to fit, and scatters the facts between the
sentences. Lengths are GPT-2 tokens; the facts keep their order.

Randomness is theirs, stream for stream. Three draw from separate sources,
each injected so a test can pin it:

- the background sampler's ``Generator``: a book (``choice(len(books))``),
  then a start in it (``choice(len(text))``); theirs is seeded with ``None``,
  the operating system's entropy, so their generated sets are not
  reproducible.
- the injector's ``Generator``, seeded 42 per length: each fact's slot
  between sentences (``choice(positions, len(facts))``), and, for a list of
  sizes, the size of each sample.
- NumPy's global generator, unseeded: the order in which samples are drawn
  (``np.random.shuffle``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np

    from priml.baselines.babilong.babi import BabiTask
    from priml.baselines.babilong.tokenizer import TextTokenizer
else:
    from wrapt import lazy_import

    np = lazy_import("numpy")  # ~90 ms; only NumpyDraws draws from it.


PROMPT_TOKENS: Final = 300
"""Tokens ``create_tasks.py`` sets aside for the prompt: a length's samples are that
much shorter than the length."""

TOKENS_PER_FACT: Final = 8
"""``create_tasks.py`` drops samples of more than ``length // 8`` lines."""


class Draws(Protocol):
    """The calls their code makes on a NumPy ``Generator``."""

    def index(self, n: int) -> int:
        """Return ``choice(n)``: one of ``range(n)``."""
        ...

    def indices(self, candidates: Sequence[int], k: int) -> list[int]:
        """Return ``choice(candidates, k)``: ``k`` of them, with replacement."""
        ...

    def uniform(self) -> float:
        """Return ``random()``: a float in ``[0, 1)``."""
        ...


class Shuffle(Protocol):
    """``np.random.shuffle`` on a list."""

    def __call__(self, items: list[int]) -> None:
        """Permute ``items`` in place."""
        ...


class SentenceSplitter(Protocol):
    """Splits a document into sentences."""

    def __call__(self, text: str) -> list[str]:
        """Return the sentences of ``text``, in order."""
        ...


class NumpyDraws:
    """A NumPy ``Generator``, called as theirs is called."""

    def __init__(self, seed: int | None) -> None:
        self.generator = np.random.default_rng(seed=seed)

    def index(self, n: int) -> int:
        """Return ``choice(n)``."""
        return self.generator.choice(n)

    def indices(self, candidates: Sequence[int], k: int) -> list[int]:
        """Return ``choice(candidates, k)``."""
        return cast(list[int], self.generator.choice(candidates, k).tolist())

    def uniform(self) -> float:
        """Return ``random()``."""
        return float(self.generator.random())


class ShuffleState(Protocol):
    """What ``np.random.shuffle`` calls on NumPy's global ``RandomState``."""

    def shuffle(self, x: list[int], /) -> None:
        """Permute ``x`` in place."""
        ...


class NumpyShuffle:
    """A legacy ``RandomState``'s ``shuffle``, the one ``np.random.shuffle`` calls."""

    def __init__(self, state: ShuffleState) -> None:
        """Shuffle with ``state``: ``np.random.RandomState(seed)`` for a seed."""
        self.state = state

    def __call__(self, items: list[int]) -> None:
        """Permute ``items`` in place."""
        self.state.shuffle(items)


class Injected(TypedDict):
    """``NoiseInjectionDataset.__getitem__``'s sample: the bAbI sample and its tokens."""

    facts: list[str]
    question: str
    answer: str
    references: list[str]
    background: list[list[int]]
    """Token ids of each background sentence, the last one cut to fit."""

    fact_positions: list[int]
    """Each fact's slot: before background sentence ``p``, or after all at the end."""

    input_tokens: list[int]
    """Facts and background interleaved, the sample's whole context."""

    question_tokens: list[int]
    target_tokens: list[int]


class MixedSizes(TypedDict):
    """Sizes to draw a sample's from: the largest with a chance, else any."""

    sizes: list[int]
    """Tokens per sample to pick from."""

    largest_ratio: float
    """Chance of the largest rather than a uniform pick (``mixed_length_ratio``)."""


class Record(TypedDict):
    """One line of ``create_tasks.py``'s output: what a model is shown and scored on."""

    input: str
    question: str
    target: str


class SentenceSampler:
    """Background text served as tokenized sentences (their ``SentenceSampler``)."""

    def __init__(
        self,
        books: Sequence[str],
        *,
        tokenizer: TextTokenizer,
        splitter: SentenceSplitter,
        draws: Draws | None,
        min_sentence_len: int | None,
        max_sentence_len: int | None,
    ) -> None:
        """Serve ``books`` sentence by sentence.

        Args:
          books: Each book's text, in the order of the dataset's rows.
          tokenizer: Measures and encodes each sentence.
          splitter: Cuts a stretch of text into sentences.
          draws: Picks a book and a start in it (their ``shuffle=True``);
            ``None`` reads the books in order from the start (``shuffle=False``).
          min_sentence_len: Skip sentences of fewer tokens; ``None`` keeps all
            (theirs defaults to 10).
          max_sentence_len: Skip sentences of more tokens; ``None`` keeps all
            (their default).

        """
        self.books = books
        self.tokenizer = tokenizer
        self.splitter = splitter
        self.draws = draws
        self.min_sentence_len = min_sentence_len
        self.max_sentence_len = max_sentence_len
        self.sentences: list[str] = []
        """Sentences split but not yet served."""
        self.book = 0
        """The next book read in order, when nothing is drawn."""

    def sample(self, size: int) -> list[list[int]]:
        """Return whole sentences totaling ``size`` tokens, the last cut to fit.

        Sentences are encoded with a leading space. Sentences left over stay
        for the next call; when they run out, more are split from a new
        stretch of text.

        Args:
          size: Tokens wanted; at most 0 still takes one sentence, cut to nothing.

        Returns:
          sentences: Each sentence's ids.

        """
        sample: list[list[int]] = []
        total = 0
        while True:
            for i, sentence in enumerate(list(self.sentences)):
                ids = self.tokenizer.encode(" " + sentence)
                if not self._length_is_ok(ids):
                    continue
                total += len(ids)
                sample.append(ids)
                if total >= size:
                    self.sentences = self.sentences[i + 1 :]
                    cutoff = total - size
                    if cutoff > 0:
                        sample[-1] = sample[-1][:-cutoff]
                    return sample
            self._split_more(size)

    def _length_is_ok(self, ids: list[int]) -> bool:
        """Whether a sentence's token count is within the bounds."""
        if self.max_sentence_len is not None and len(ids) > self.max_sentence_len:
            return False
        return self.min_sentence_len is None or len(ids) >= self.min_sentence_len

    # A drawn stretch is cut to ``size * 10`` characters to save tokenizing, and its
    # first and last sentences, likely partial, are dropped; at a size of at most 0
    # the cut counts back from the stretch's end, as Python slicing does.
    def _split_more(self, size: int) -> None:
        """Replace the served sentences with those of the next stretch that keeps any."""
        sentences: list[str] = []
        while not sentences:
            text = self._next_book()
            if self.draws is not None:
                if not text:
                    continue
                text = text[self.draws.index(len(text)) :]
                text = text[: size * 10]
            sentences = self.splitter(text)
            if self.draws is not None:
                sentences = sentences[1:-1]
        self.sentences = sentences

    def _next_book(self) -> str:
        """Return a drawn book, or the next one in order."""
        if self.draws is not None:
            return self.books[self.draws.index(len(self.books))]
        text = self.books[self.book]
        self.book = (self.book + 1) % len(self.books)
        return text


class NoiseInjector:
    """Hides a bAbI sample's facts in background text (their ``NoiseInjectionDataset``)."""

    def __init__(
        self,
        task: BabiTask,
        sampler: SentenceSampler,
        *,
        tokenizer: TextTokenizer,
        draws: Draws,
        sample_size: int | MixedSizes,
        window: tuple[float, float] | None,
    ) -> None:
        """Build samples of ``task`` padded with ``sampler``'s sentences.

        Args:
          task: The bAbI samples.
          sampler: The background sentences.
          tokenizer: Encodes facts, question, and answer.
          draws: Places the facts and picks a size from a list.
          sample_size: Tokens per sample, or sizes to draw each from (their
            ``sample_size`` list with its ``mixed_length_ratio``).
          window: Shares of the sample the facts start at or after and end
            before (their ``task_start_pct`` and ``task_end_pct``, which go
            together); ``None`` lets them go anywhere.

        """
        self.task = task
        self.sampler = sampler
        self.tokenizer = tokenizer
        self.draws = draws
        self.sample_size = sample_size
        self.window = window

    @property
    def size(self) -> int:
        """Return their ``len``: the task's."""
        return self.task.size

    def __getitem__(self, index: int) -> Injected:
        """Return sample ``index`` hidden in background text.

        Args:
          index: The bAbI sample.

        Returns:
          sample: The bAbI sample, its background, positions, and tokens.

        Raises:
          IndexError: No sentence boundary lies in the allowed range.

        """
        sample = self.task[index]
        facts = [self.tokenizer.encode(" " + fact) for fact in sample["facts"]]
        size = self._sample_size()
        facts_len = sum(len(fact) for fact in facts)
        background = self.sampler.sample(size - facts_len)
        positions = sorted(
            self.draws.indices(
                self._positions(background, size, facts_len),
                len(facts),
            ),
        )
        # Facts at position ``p`` go before sentence ``p``; at the end, after all.
        input_tokens: list[int] = []
        k = 0
        for i, sentence in enumerate([*background, list[int]()]):
            while k < len(facts) and positions[k] == i:
                input_tokens += facts[k]
                k += 1
            input_tokens += sentence
        return {
            "facts": list(sample["facts"]),
            "question": sample["question"],
            "answer": sample["answer"],
            "references": list(sample["references"]),
            "background": background,
            "fact_positions": positions,
            "input_tokens": input_tokens,
            "question_tokens": self.tokenizer.encode(sample["question"]),
            "target_tokens": self.tokenizer.encode(sample["answer"]),
        }

    def _sample_size(self) -> int:
        """Return the fixed size, or draw one from the list."""
        if isinstance(self.sample_size, int):
            return self.sample_size
        sizes = self.sample_size["sizes"]
        if self.draws.uniform() > self.sample_size["largest_ratio"]:
            return sizes[self.draws.index(len(sizes))]
        return max(sizes)

    def _positions(
        self,
        background: list[list[int]],
        size: int,
        facts_len: int,
    ) -> Sequence[int]:
        """Return the slots a fact may take."""
        if self.window is None:
            return range(len(background) + 1)
        start = int(size * self.window[0])
        end = int(size * self.window[1])
        positions: list[int] = []
        current = 0
        for i, sentence in enumerate(background):
            if start <= current < end - facts_len:
                positions.append(i)
            current += len(sentence)
        if not positions:
            raise IndexError(
                f"Unable to insert facts in specified place: "
                f"{self.window}.Total fact length: "
                f"{facts_len}, sentences length: {[len(s) for s in background]}. "
                "Make the range wider or increase the sample size.",  # pragma: no mutate[diagnostic-text, case-insensitive] -- Their message; only a person reads it.
            )
        return positions


def generate_length(
    task: Callable[[int | None], BabiTask],
    books: Sequence[str],
    *,
    length: int,
    num_samples: int,
    tokenizer: TextTokenizer,
    splitter: SentenceSplitter,
    draws: Callable[[int | None], Draws],
    shuffle: Shuffle,
    seed_noise: int | None = None,
    seed_positions: int = 42,
) -> tuple[list[Injected], list[Record]]:
    """Generate one task's samples at one length, as ``create_tasks.py`` does.

    Args:
      task: Reads the task's training file, keeping samples of at most the
        given line count (``None`` keeps all).
      books: The background books, in dataset order.
      length: The length named, in tokens (``1000`` for ``1k``).
      num_samples: Samples kept, after shuffling the order.
      tokenizer: GPT-2's tokenizer.
      splitter: The sentence splitter.
      draws: Builds a generator from a seed, as ``np.random.default_rng``.
      shuffle: The global shuffle that orders the samples.
      seed_noise: The background sampler's seed (theirs ``None``).
      seed_positions: The injector's seed (theirs 42).

    Returns:
      samples: Each drawn sample, in draw order.
      records: Each sample's decoded ``input``, ``question``, and ``target``.

    """
    message_length = length - PROMPT_TOKENS
    babi = task(message_length // TOKENS_PER_FACT if message_length > 0 else None)
    sampler = SentenceSampler(
        books,
        tokenizer=tokenizer,
        splitter=splitter,
        draws=draws(seed_noise),
        min_sentence_len=10,
        max_sentence_len=None,
    )
    injector = NoiseInjector(
        babi,
        sampler,
        tokenizer=tokenizer,
        draws=draws(seed_positions),
        sample_size=message_length,
        window=None,
    )
    order = list(range(injector.size))
    shuffle(order)
    samples = [injector[i] for i in order[:num_samples]]
    records: list[Record] = [
        {
            "input": tokenizer.decode(s["input_tokens"]).strip(),
            "question": s["question"],
            "target": tokenizer.decode(s["target_tokens"]),
        }
        for s in samples
    ]
    return samples, records
