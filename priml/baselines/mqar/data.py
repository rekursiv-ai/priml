"""Multi-query associative recall (MQAR), generated as Zoology generates it.

A port of HazyResearch/zoology ``zoology/data/multiquery_ar.py`` and the
``prepare_data`` / ``_SyntheticDataset`` pair of ``zoology/data/utils.py`` at
commit 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb (Apache-2.0,
https://github.com/HazyResearch/zoology). ``scripts/zoology_parity.py`` proves
every example, label, and batch equal to theirs.

An example lists ``num_kv_pairs`` key-value pairs, then a query region where
each key reappears once, at a gap drawn from a power law; the label at a
query is its value, and every other label is ``-100``, not scored. Keys come
from ``[1, vocab_size // 2)``, values from ``[vocab_size // 2, vocab_size)``.

Randomness is theirs, draw for draw: one NumPy ``RandomState`` seeded with
``seed`` gives each segment its seed, train segments first; each segment is
then generated from a ``RandomState`` of its own seed, keys for every example,
then values, then gaps. ``random_non_queries`` fills the zeros between
queries from torch's global generator, as ``multiquery_ar`` does, so under the
training loop it draws after model initialization, as their ``train`` does.

Their sweeps cache each generated segment on disk under ``cache_dir``, keyed
by config and seed. Within a sweep, a segment drawing ``random_non_queries``
from torch's global generator was cached by whichever run generated it first,
after THAT run's model initialization; their published sweeps therefore did
not necessarily train on the draw an uncached run makes. This module makes
the uncached draw.

Batches are never shuffled: each segment in order, ``batch_size`` examples at
a time, its last batch short; every pass serves the same batches. They are
served through a torch ``DataLoader``, as theirs are, because its ``iter``
draws from torch's global generator and so moves every later dropout mask.
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, TypedDict, cast, override

from configgle import Fig
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

import numpy as np
import torch

from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Batch(TypedDict):
    """Token ids and their labels, both ``int64`` ``[B, T]``; ``-100`` is not scored."""

    media: Tensor
    label: Tensor


class Segment(TypedDict):
    """One generated segment: every example's inputs and labels, ``int64`` ``[N, T]``."""

    inputs: Tensor
    labels: Tensor


class MqarSegment:
    """One block of MQAR examples of one length and pair count (their ``MQARConfig``)."""

    class Config(Fig["MqarSegment"]):
        """Vocabulary, size, length, pairs, gap law, and the filler."""

        vocab_size: int = 8192
        """Tokens; keys take the lower half, values the upper (``vocab_size``)."""

        num_examples: int = 1000
        """Examples generated (``num_examples``)."""

        seq_len: int = 64
        """Tokens per example (``input_seq_len``); even."""

        num_kv_pairs: int = 8
        """Key-value pairs per example (``num_kv_pairs``)."""

        power_a: float = 0.01
        """Exponent of the power law the query gaps are drawn from (``power_a``)."""

        random_non_queries: bool = True
        """Fill the query region's zeros with random tokens (``random_non_queries``)."""

    def __init__(self, config: Config) -> None:
        if config.seq_len % 2:
            raise ValueError(f"seq_len {config.seq_len} must be even.")
        if config.vocab_size <= config.seq_len:
            raise ValueError(
                f"vocab_size {config.vocab_size} must exceed seq_len {config.seq_len}.",
            )
        if 4 * config.num_kv_pairs > config.seq_len:
            raise ValueError(
                f"{config.num_kv_pairs} pairs and their queries need "
                f"{4 * config.num_kv_pairs} tokens; seq_len is {config.seq_len}.",
            )
        self.config = config

    def generate(self, seed: int) -> Segment:
        """Generate the segment from ``seed``, as ``multiquery_ar`` does.

        Args:
          seed: Seed of the segment's NumPy generator.

        Returns:
          segment: ``inputs`` and ``labels``, ``int64`` ``[num_examples, seq_len]``.

        """
        c = self.config
        rng = np.random.RandomState(seed)
        context_size = 2 * c.num_kv_pairs
        key_vocab_size = c.vocab_size // 2
        key_choices = np.arange(1, key_vocab_size)
        value_choices = np.arange(key_vocab_size, c.vocab_size)
        # ``np.apply_along_axis`` calls ``choice`` once per row, in row order: every
        # key row, then every value row, then every gap row.
        keys = np.stack(
            [
                rng.choice(
                    key_choices,
                    replace=False,  # pragma: no mutate[truthiness] -- choice tests only its truth.
                    size=c.num_kv_pairs,
                )
                for _ in range(c.num_examples)
            ],
        )
        values = np.stack(
            [
                rng.choice(
                    value_choices,
                    replace=False,  # pragma: no mutate[truthiness] -- choice tests only its truth.
                    size=c.num_kv_pairs,
                )
                for _ in range(c.num_examples)
            ],
        )
        kvs = np.zeros((c.num_examples, context_size), dtype=np.int64)
        kvs[:, 0::2] = keys
        kvs[:, 1::2] = values
        space = (c.seq_len - context_size) // 2
        p = c.power_a * np.arange(1, space + 1) ** (c.power_a - 1)
        p = p / p.sum()
        gap_choices = np.arange(space)
        gaps = np.stack(
            [
                rng.choice(
                    gap_choices,
                    replace=False,  # pragma: no mutate[truthiness] -- choice tests only its truth.
                    p=p,
                    size=c.num_kv_pairs,
                )
                for _ in range(c.num_examples)
            ],
        )
        queries = np.zeros(
            (c.num_examples, c.seq_len - context_size + 1),
            dtype=np.int64,
        )
        np.put_along_axis(queries, gaps * 2, values=keys, axis=1)
        examples = np.concatenate([kvs, queries], axis=1)
        labels = np.full((c.num_examples, c.seq_len + 1), -100)
        np.put_along_axis(labels, gaps * 2 + context_size + 1, values=values, axis=1)
        inputs = torch.from_numpy(examples[:, :-1].copy())
        if c.random_non_queries:
            fill = torch.randint(c.vocab_size, size=inputs.shape)
            inputs[inputs == 0] = fill[inputs == 0]
        return {"inputs": inputs, "labels": torch.from_numpy(labels[:, 1:].copy())}


class Mqar:
    """Train and test segments, batched in order (their ``prepare_data``)."""

    class Config(Fig["Mqar"]):
        """The segments, batch sizes, and the seed every segment's seed comes from."""

        train: list[MqarSegment.Config] = field(
            default_factory=lambda: [MqarSegment.Config()],
        )
        """Training segments, served in order (``train_configs``)."""

        test: list[MqarSegment.Config] = field(
            default_factory=lambda: [MqarSegment.Config()],
        )
        """Test segments, scored in order (``test_configs``)."""

        batch_size: int = 32
        """Training examples per batch (``batch_size``, or its first element)."""

        eval_batch_size: int = 32
        """Test examples per batch (``batch_size``, or its second element)."""

        seed: int = 123
        """Seed of the generator that seeds each segment (``DataConfig.seed``)."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the training data."""
        # ``prepare_data``: train seeds below 2**31, test seeds at or above it.
        rng = np.random.RandomState(config.seed)
        half = 2**31
        train_seeds = cast(
            list[int],
            rng.randint(half, size=len(config.train)).tolist(),
        )
        test_seeds = cast(
            list[int],
            rng.randint(half, 2 * half, size=len(config.test)).tolist(),
        )
        self.train = [
            MqarSegment(segment).generate(train_seeds[index])
            for index, segment in enumerate(config.train)
        ]
        """Training segments, in order."""
        self.test = [
            MqarSegment(segment).generate(test_seeds[index])
            for index, segment in enumerate(config.test)
        ]
        """Test segments, in order."""

    def train_dataloader(self) -> DataLoader[Batch]:
        """Return every training batch, in order, on each pass (their train loader)."""
        return _loader(SegmentBatches(self.train, batch_size=self.config.batch_size))

    def eval_dataloader(self) -> DataLoader[Batch]:
        """Return every test batch, in order (their test loader)."""
        return _loader(
            SegmentBatches(self.test, batch_size=self.config.eval_batch_size),
        )

    class StateDict(TypedDict):
        """The pass timer; the data itself is a function of the config."""

        timer_epoch: CheckpointableStepTimer.StateDict

    def state_dict(self) -> StateDict:
        """Return the pass timer's state."""
        return {"timer_epoch": self.timer_epoch.state_dict()}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore the pass timer."""
        state = cast(Mqar.StateDict, state_dict)
        self.timer_epoch.load_state_dict(state["timer_epoch"])


class SegmentBatches(Dataset[Batch]):
    """Each segment's examples in order, ``batch_size`` at a time (their ``_SyntheticDataset``).

    Each segment is batched on its own, so no batch mixes two; its last batch
    may be short.
    """

    def __init__(self, segments: Sequence[Segment], *, batch_size: int) -> None:
        self.segments = segments
        self.batch_size = batch_size
        self.starts = [
            (index, start)
            for index, segment in enumerate(segments)
            for start in range(0, len(segment["inputs"]), batch_size)
        ]
        """Each batch's segment and first example, in order."""

    def __len__(self) -> int:
        """Return the number of batches."""
        return len(self.starts)

    @override
    def __getitem__(self, index: int) -> Batch:
        """Return batch ``index``: ``media`` and ``label``, ``[B, T]``."""
        segment, start = self.starts[index]
        rows = slice(start, start + self.batch_size)
        return {
            "media": self.segments[segment]["inputs"][rows],
            "label": self.segments[segment]["labels"][rows],
        }


# Every ``iter`` draws one 64-bit seed from torch's global generator, as theirs does;
# the dropout masks after it depend on that draw.
def _loader(batches: SegmentBatches) -> DataLoader[Batch]:
    """Serve ``batches`` as their ``DataLoader`` does: unbatched, in order, in process."""
    return DataLoader(batches, batch_size=None)
