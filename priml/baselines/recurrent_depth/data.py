"""The Huginn dataset as their loader serves it: shuffled row groups, shifted rows.

A port of ``ParquetStreamPure`` (``recpre/huggingface_dataset.py``) and the
``all_block_size_tensors`` path of ``generic_collate_fn``
(``recpre/data_loading_utils.py``) from seal-rg/recurrent-pretraining at commit
1ea7220ec7eb42d13e89db0663df254d0bcdc28e (Apache-2.0), as ``train.py``'s
``create_dataloaders`` builds them for the paper's run:

- A split is the ``*.parquet`` files of its directory, sorted by path, then
  shuffled by ``random.Random(seed + rank)``; a rank takes every
  ``max(8, world)``-th file from its own rank on.
- A file is read one row group at a time. Each group's rows are shuffled by
  one ``random.Random(seed + rank)`` kept across groups, files, and passes, and
  served from the END of the shuffled list (``list.pop()``).
- A batch stacks ``batch_size`` rows of 4,097 tokens; the input is every token
  but the last, with their pad id replaced by their end-of-text id, and the
  label every token but the first.
- Training reads one stream that continues across ``iter`` calls; evaluation
  restarts its stream at every ``iter`` (their ``stateful=False``).
- Both are served through a ``torch.utils.data.DataLoader``, whose ``iter``
  draws one ``int64`` from torch's generator, as theirs does: the draw moves
  every later state the model samples.

One of their behaviors is not kept: their stream does not stop at the end of
its last file, but raises ``IndexError`` while printing the name of the file
after it (measured; their run never reached it). This one ends there, and a
short last batch is served.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Self, TypedDict, cast, override

import random

from configgle import Fig
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

import pyarrow.parquet as pq
import torch
import torch.distributed as dist

from priml.paths import resolve_working_dir
from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


class Batch(TypedDict):
    """Input ids and next-token labels, both ``int64`` ``[B, S]``."""

    media: Tensor
    label: Tensor


class RowStream(IterableDataset[Tensor]):
    """Their ``ParquetStreamPure``: one rank's rows, group by group, shuffled."""

    def __init__(
        self,
        files: Sequence[Path],
        *,
        seed: int,
        shuffle: bool,
        stateful: bool,
    ) -> None:
        if not files:
            raise ValueError("This rank's shard holds no file.")
        self.files = list(files)
        self.seed = seed
        self.shuffle = shuffle
        self.stateful = stateful
        self._reset()

    @override
    def __iter__(self) -> Iterator[Tensor]:
        if not self.stateful:
            self._reset()
        while self.file_index < len(self.files):
            if not self.buffer:
                parquet = pq.ParquetFile(self.files[self.file_index])
                if self.group_index >= parquet.num_row_groups:
                    self.file_index += 1
                    self.group_index = 0
                    continue
                self._read(parquet)
                self.group_index += 1
            while self.buffer:
                yield torch.as_tensor(self.buffer.pop(), dtype=torch.long)

    class StateDict(TypedDict):
        """Their checkpoint: the open group, rows left in it, the shuffle's start."""

        file_index: int
        group_index: int
        rows_left: int
        rng: tuple[object, ...]

    def state_dict(self) -> StateDict:
        """Return the open group, the rows left in it, and the state its shuffle read.

        Returns:
          state: Their checkpoint's four fields.

        """
        return {
            "file_index": self.file_index,
            "group_index": self.group_index - 1,
            "rows_left": len(self.buffer),
            "rng": self.shuffled_from,
        }

    def load_state_dict(self, state: StateDict) -> None:
        """Their ``load_state_dict``: re-read and re-shuffle the open group, keep its rows left.

        As theirs, the group index is not advanced past the re-read group, so
        that group is served again once its rows left are spent. A stream saved
        after its last file has no open group and resumes spent.

        Args:
          state: What :meth:`state_dict` returned.

        """
        self.file_index = state["file_index"]
        self.group_index = max(state["group_index"], 0)
        self.rng.setstate(state["rng"])
        no_open_group = state["group_index"] < 0 and not state["rows_left"]
        if self.file_index == len(self.files) and no_open_group:
            self.buffer = []
            self.shuffled_from = state["rng"]
            return
        self._read(pq.ParquetFile(self.files[self.file_index]))
        self.buffer = self.buffer[: state["rows_left"]]

    def _reset(self) -> None:
        """Start from the first group of the first file, generator freshly seeded."""
        self.rng = random.Random(self.seed)  # noqa: S311 -- Their shuffle's generator, reproduced.
        self.shuffled_from = self.rng.getstate()
        self.file_index = 0
        self.group_index = 0
        self.buffer: list[list[int]] = []

    def _read(self, parquet: pq.ParquetFile) -> None:
        """Their ``_read_buffer``: the group's rows as lists, shuffled in place."""
        group = parquet.read_row_group(self.group_index)
        self.buffer = [
            cast(list[int], row) for row in group.column("input_ids").to_pylist()
        ]
        if self.shuffle:
            self.shuffled_from = self.rng.getstate()
            self.rng.shuffle(self.buffer)


def shard_files(
    directory: Path,
    *,
    prefix: str,
    seed: int,
    rank: int,
    world: int,
    stride_floor: int,
) -> list[Path]:
    """Their file selection: sort, shuffle by ``seed``, take every ``stride``-th from ``rank``.

    Args:
      directory: The split's directory.
      prefix: File-name prefix the glob requires.
      seed: The shuffle's seed (their ``seed + rank``).
      rank: This process's rank.
      world: Ranks in all.
      stride_floor: Their ``plan_for_later_rank_expansion_to``: the stride is
        at least this, so ranks added later find files of their own.

    Returns:
      files: This rank's files, in reading order.

    """
    files = sorted(str(p) for p in directory.glob(f"{prefix}*.parquet"))
    random.Random(seed).shuffle(files)  # noqa: S311 -- Their file shuffle, reproduced.
    # Their branches on a floor of zero and a stride of one select the same files.
    return [Path(name) for name in files[rank :: max(stride_floor, world)]]


def collate(rows: list[Tensor], *, pad_id: int, eos_id: int) -> Batch:
    """Their ``generic_collate_fn`` with ``all_block_size_tensors``: stack, then shift.

    Args:
      rows: Equal-length ``int64`` token rows.
      pad_id: Their pad token, replaced in the inputs.
      eos_id: Their end-of-text token, put in its place.

    Returns:
      batch: ``media``, every token but the last, and ``label``, every token
        but the first.

    """
    inputs = torch.stack(rows)
    labels = inputs.clone()
    length = inputs.shape[1]
    media = inputs[:, 0 : (length - 1)].contiguous().long()
    label = labels[:, 1:length].contiguous().long()
    media[media == pad_id] = eos_id
    return {"media": media, "label": label}


class BatchStream(IterableDataset[Batch]):
    """A row stream's rows, ``batch_size`` at a time, collated; a short last batch kept.

    What a ``DataLoader`` with ``batch_size`` and ``collate_fn`` makes of an
    iterable dataset, done here so the loader serves typed batches unbatched.
    """

    def __init__(
        self,
        rows: RowStream,
        *,
        batch_size: int,
        pad_id: int,
        eos_id: int,
    ) -> None:
        self.rows = rows
        self.batch_size = batch_size
        self.pad_id = pad_id
        self.eos_id = eos_id

    @override
    def __iter__(self) -> Iterator[Batch]:
        rows: list[Tensor] = []
        for row in self.rows:
            rows.append(row)
            if len(rows) == self.batch_size:
                yield collate(rows, pad_id=self.pad_id, eos_id=self.eos_id)
                rows = []
        if rows:
            yield collate(rows, pad_id=self.pad_id, eos_id=self.eos_id)


class Huginn:
    """The Huginn shards in ``train/`` and ``validation/``, served as theirs are."""

    class Config(Fig["Huginn"]):
        """Where the shards live, how they are split across ranks, and the batch."""

        base_dir: Path | str | None = None
        """Resource root supplied during parent finalization."""

        working_dir: Path | str = "/datasets/recurrent_depth"
        """Logical directory holding ``train/`` and ``validation/``."""

        prefix: str = ""
        """File-name prefix every shard shares (``prefix``)."""

        seed: int = 233
        """Seed of the file and row shuffles; rank ``r`` uses ``seed + r``."""

        shuffle: bool = True
        """Shuffle each row group (``shuffle_blocks``)."""

        stride_floor: int = 8
        """Least stride between a rank's files (``plan_for_later_rank_expansion_to``)."""

        batch_size: int = 1
        """Rows per batch, per rank (``micro_batch_size``)."""

        pad_id: int = 65_509
        """Their tokenizer's ``<|pad|>``."""

        eos_id: int = 65_505
        """Their tokenizer's ``<|end_text|>``."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the training data."""
        rank, world = (
            (dist.get_rank(), dist.get_world_size())
            if dist.is_initialized()
            else (0, 1)
        )
        self.rank = rank
        self.seed = config.seed + rank
        root = Path(config.working_dir)
        self.files = {
            split: shard_files(
                root / split,
                prefix=config.prefix,
                seed=self.seed,
                rank=rank,
                world=world,
                stride_floor=config.stride_floor,
            )
            for split in ("train", "validation")
        }
        """Each split's files for this rank, in reading order."""
        self.train_stream = RowStream(
            self.files["train"],
            seed=self.seed,
            shuffle=config.shuffle,
            stateful=True,
        )

    def train_dataloader(self) -> DataLoader[Batch]:
        """Return the training loader; its stream continues across ``iter`` calls."""
        return self._loader(self.train_stream)

    def eval_dataloader(self) -> DataLoader[Batch]:
        """Return a validation loader whose stream restarts at every ``iter``.

        Returns:
          loader: This rank's validation batches, one pass per ``iter``.

        """
        stream = RowStream(
            self.files["validation"],
            seed=self.seed,
            shuffle=self.config.shuffle,
            stateful=False,  # pragma: no mutate[truthiness] -- Only its truth value is read.
        )
        return self._loader(stream)

    class StateDict(TypedDict):
        """The pass timer and the training stream's position."""

        timer_epoch: CheckpointableStepTimer.StateDict
        stream: RowStream.StateDict

    def state_dict(self) -> StateDict:
        """Return the pass timer and the training stream's position."""
        return {
            "timer_epoch": self.timer_epoch.state_dict(),
            "stream": self.train_stream.state_dict(),
        }

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        """Restore the pass timer and the training stream's position."""
        state = cast(Huginn.StateDict, state_dict)
        self.timer_epoch.load_state_dict(state["timer_epoch"])
        self.train_stream.load_state_dict(state["stream"])

    def _loader(self, stream: RowStream) -> DataLoader[Batch]:
        """Batch ``stream`` as their loader does, in this process, unbatched by torch."""
        batches = BatchStream(
            stream,
            batch_size=self.config.batch_size,
            pad_id=self.config.pad_id,
            eos_id=self.config.eos_id,
        )
        return DataLoader(batches, batch_size=None)
