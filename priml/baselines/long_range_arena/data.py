"""ListOps as Long Range Arena's input pipeline serves it: ids, padded batches, shuffled passes.

A port of google-research/long-range-arena
``lra_benchmarks/listops/input_pipeline.py`` at commit
cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8 (Apache-2.0,
https://github.com/google-research/long-range-arena), with the
``TokenTextEncoder`` of tensorflow-datasets 4.5.2 it builds.
``scripts/lra_parity.py`` proves every example, id, label, pad and batch equal
to theirs, train, validation and test.

Per example, as theirs: ``]`` becomes ``X`` and parentheses are dropped
(``rename_close_brackets``); the tokens are split as their encoder splits them
(operators whole, then on non-word characters); token ``i`` of the vocabulary
is id ``i + 1``, an unknown token ``len(vocab) + 1``, padding 0; the ids are cut
to ``max_length``. Batches are padded to ``max_length``.

Their order is drawn from unseeded TensorFlow shuffles: ``make_csv_dataset``
shuffles each split through a 10,000-example buffer, and the training split
again through 1,024 before batching; every pass reshuffles. No canonical order
therefore exists to match. Here each split's ``shuffles`` are buffer shuffles
of those sizes drawn from the dataset's seeded generator; the parity proof
runs their pipeline and this one with every shuffle the identity.

Their vocabulary is ``list(set(...))`` over the tokens of the first 1,002
validation examples, an order that depends on the hash seed; ``vocab`` is the
order their code gives with that ``set`` kept in insertion order.
"""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, Self, TypedDict, cast, override

import csv
import re

from configgle import Fig, Makeable
from torch import Tensor

import torch

from priml.data.passes import Passes
from priml.paths import resolve_working_dir
from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


VOCAB: Final = (
    "[MED",
    "8",
    "[MAX",
    "2",
    "5",
    "4",
    "3",
    "0",
    "X",
    "[MIN",
    "7",
    "[SM",
    "6",
    "9",
    "1",
)
"""Their encoder's ``tokens`` over exp000's data, measured from their pipeline
with its ``set`` kept in insertion order (``scripts/lra_reference.py``)."""


class Batch(TypedDict):
    """Ids ``int64`` ``[B, max_length]``, 0 padding; each example's class ``int64`` ``[B]``."""

    media: Tensor
    label: Tensor


class Example(TypedDict):
    """One encoded example: its ids, ``int64`` ``[T]``, and its class."""

    ids: Tensor
    label: int


class Shuffle(Protocol):
    """An order over a stream of example indices, drawn from a generator."""

    def __call__(
        self,
        stream: Iterator[int],
        generator: torch.Generator,
    ) -> Iterator[int]:
        """Yield ``stream``'s items in this shuffle's order."""
        ...


class BufferShuffle:
    """``tf.data.Dataset.shuffle``: a buffer of ``buffer_size``, a uniform pick from it.

    The buffer fills from the stream; then each output is a uniformly drawn
    slot, which the next input refills; once the stream ends, the buffer
    drains the same way, the last slot filling the drawn one.
    """

    class Config(Fig["BufferShuffle"]):
        """The buffer."""

        buffer_size: int = 1024
        """Examples held (``buffer_size``)."""

    def __init__(self, config: Config) -> None:
        if config.buffer_size < 1:
            raise ValueError(f"buffer_size {config.buffer_size} must be positive.")
        self.buffer_size = config.buffer_size

    def __call__(
        self,
        stream: Iterator[int],
        generator: torch.Generator,
    ) -> Iterator[int]:
        """Yield ``stream`` reordered through the buffer.

        Args:
          stream: Example indices, in input order.
          generator: Source of every pick.

        Yields:
          index: The next example.

        """
        buffer: list[int] = []
        for item in stream:
            if len(buffer) < self.buffer_size:
                buffer.append(item)
                continue
            slot = int(
                torch.randint(len(buffer), (), generator=generator, device="cpu"),
            )
            yield buffer[slot]
            buffer[slot] = item
        while buffer:
            slot = int(
                torch.randint(len(buffer), (), generator=generator, device="cpu"),
            )
            yield buffer[slot]
            buffer[slot] = buffer[-1]
            buffer.pop()


class Encoder:
    """Their ``TokenTextEncoder`` over ``vocab``: operators whole, ids shifted by one."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        self.ids = {token: index + 1 for index, token in enumerate(self.vocab)}
        self.unknown = len(self.vocab) + 1
        """The id of every token outside ``vocab`` (their one OOV bucket)."""
        # Their reserved tokens: those mixing word and non-word characters.
        reserved = [
            t for t in self.vocab if len([s for s in re.split(r"(\W+)", t) if s]) > 1
        ]
        self.reserved = frozenset(reserved)
        self._reserved = (
            re.compile("(" + "|".join(re.escape(t) for t in reserved) + ")")
            if reserved
            else None
        )

    @property
    def vocab_size(self) -> int:
        """Ids in use, padding and the unknown id included."""
        return len(self.vocab) + 2

    def encode(self, text: str) -> list[int]:
        """Return the ids of ``text``, as their ``encode``.

        Args:
          text: One renamed source.

        Returns:
          ids: Each token's id.

        """
        pieces = self._reserved.split(text) if self._reserved else [text]
        tokens: list[str] = []
        for piece in pieces:
            if piece in self.reserved:
                tokens.append(piece)
            else:
                tokens.extend(re.split(r"\W+", piece))
        return [self.ids.get(token, self.unknown) for token in tokens if token]


def rename_close_brackets(source: str) -> str:
    """Their ``rename_close_brackets``: ``]`` to ``X``, parentheses dropped."""
    return source.replace("]", "X").replace("(", "").replace(")", "")


class ListOps:
    """ListOps' three splits, encoded, served as padded batches in shuffled passes."""

    class Config(Fig["ListOps"]):
        """Where the files live, the vocabulary, lengths, batches, and each split's shuffles."""

        base_dir: Path | str | None = None
        """Resource root supplied during parent finalization."""

        working_dir: Path | str = "/datasets/long_range_arena/listops"
        """Logical directory holding ``basic_{train,val,test}.tsv``."""

        task_name: str = "basic"
        """File prefix (``task_name``)."""

        vocab: list[str] = field(default_factory=lambda: list(VOCAB))
        """Tokens in id order from 1 (their encoder's ``tokens``)."""

        max_length: int = 2000
        """Ids kept per example and the padded length (``max_length``)."""

        batch_size: int = 32
        """Examples per batch, every split (``batch_size``)."""

        train_shuffles: list[Makeable[Shuffle]] = field(
            default_factory=lambda: [
                BufferShuffle.Config(buffer_size=10_000),
                BufferShuffle.Config(buffer_size=1024),
            ],
        )
        """The training order: ``make_csv_dataset``'s shuffle, then the pipeline's."""

        eval_shuffles: list[Makeable[Shuffle]] = field(
            default_factory=lambda: [BufferShuffle.Config(buffer_size=10_000)],
        )
        """The validation and test order: ``make_csv_dataset``'s shuffle."""

        seed: int = 0
        """Seed of the generator every shuffle draws from."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the training split."""
        self.generator = torch.Generator().manual_seed(config.seed)
        """Source of every shuffle."""
        self.encoder = Encoder(config.vocab)
        directory = Path(config.working_dir)
        self.splits: dict[str, list[Example]] = {}
        """Each split's examples, in file order."""
        for split in ("train", "val", "test"):
            path = directory / f"{config.task_name}_{split}.tsv"
            if not path.is_file():
                # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
                raise FileNotFoundError(
                    f"{path} not found. Run `uv --quiet run --frozen python -m "
                    "priml.baselines.long_range_arena.scripts.prepare_data` first.",
                )
                # pragma: no mutate end
            self.splits[split] = read_split(path, self.encoder, config.max_length)
        self.train_shuffles = [s.make() for s in config.train_shuffles]
        self.eval_shuffles = [s.make() for s in config.eval_shuffles]

    def train_dataloader(self) -> Passes[Batch]:
        """Return the training stream; each pass reshuffles."""
        return Passes(draw=lambda: self._batches("train", self.train_shuffles))

    def eval_dataloader(self, split: str = "val") -> Iterator[Batch]:
        """Yield one split's batches, reshuffled, the last one short.

        Args:
          split: ``val`` or ``test``.

        Yields:
          batch: ``media`` ``[B, max_length]`` and ``label`` ``[B]``.

        """
        yield from self._batches(split, self.eval_shuffles)

    class StateDict(TypedDict):
        """The pass timer and the generator, which fixes every later order."""

        timer_epoch: CheckpointableStepTimer.StateDict
        generator: Tensor

    def state_dict(self) -> StateDict:
        """Return the pass timer and the generator's state."""
        return {
            "timer_epoch": self.timer_epoch.state_dict(),
            "generator": self.generator.get_state(),
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore the pass timer and the generator."""
        state = cast(ListOps.StateDict, state_dict)
        self.timer_epoch.load_state_dict(state["timer_epoch"])
        self.generator.set_state(state["generator"])

    def _batches(self, split: str, shuffles: Sequence[Shuffle]) -> Iterator[Batch]:
        """Serve one pass of ``split`` through ``shuffles``, ``batch_size`` at a time."""
        examples = self.splits[split]
        order: Iterator[int] = iter(range(len(examples)))
        for shuffle in shuffles:
            order = shuffle(order, self.generator)
        chunk: list[Example] = []
        for index in order:
            chunk.append(examples[index])
            if len(chunk) == self.config.batch_size:
                yield pad_batch(chunk, self.config.max_length)
                chunk = []
        if chunk:
            yield pad_batch(chunk, self.config.max_length)


def read_split(path: Path, encoder: Encoder, max_length: int) -> list[Example]:
    """Read one TSV as their pipeline reads it: header, then ``Source``, ``Target``.

    Args:
      path: The file.
      encoder: Maps renamed sources to ids.
      max_length: Ids kept per example.

    Returns:
      examples: Each row's ids and class, in file order.

    """
    with path.open(newline="") as f:
        rows = list(csv.reader(f, delimiter="\t"))
    header, *body = rows
    source, target = header.index("Source"), header.index("Target")
    return [
        {
            "ids": torch.tensor(
                encoder.encode(rename_close_brackets(row[source]))[:max_length],
                dtype=torch.int64,
            ),
            "label": int(row[target]),
        }
        for row in body
    ]


def pad_batch(examples: Sequence[Example], max_length: int) -> Batch:
    """Stack examples, padding each to ``max_length`` with 0 (their ``padded_batch``).

    Args:
      examples: The batch's examples.
      max_length: The padded length.

    Returns:
      batch: ``media`` and ``label``.

    """
    media = torch.zeros(len(examples), max_length, dtype=torch.int64)
    for row, example in enumerate(examples):
        media[row, : len(example["ids"])] = example["ids"]
    label = torch.tensor([e["label"] for e in examples])
    return {"media": media, "label": label}
