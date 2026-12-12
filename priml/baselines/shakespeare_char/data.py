"""Character-level text as ids: contiguous splits, random training windows, scored windows.

The defaults are karpathy/nanoGPT's shakespeare_char (``data/shakespeare_char/prepare.py``,
commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291): tiny Shakespeare's ``input.txt``,
the vocabulary its characters sorted, the first 90% training and the rest
validation. A training batch is ``batch_size`` windows drawn as ``train.py``'s
``get_batch`` draws them: ``torch.randint(len(ids) - max_seq_len, (batch_size,))``
starts, each window and its successor shifted by one.

Every random window comes from one generator, in ``train.py``'s order: the first
training batch, then each update draws its successor, and an evaluation draws
each split's batches in ``scorers`` order, as ``estimate_loss`` does, from where
training left the generator.

Other published protocols are values of the same fields:

- ``splits``: contiguous shares of the text, in file order. TFDS
  ``tiny_shakespeare`` is ``[("train", 0.9), ("val", 0.05), ("test", 0.05)]``.
  nanoGPT has no test split and reports validation, so ``held_out`` is
  empty by default.
- ``normalize``: a text transform before the vocabulary is read, such as
  ``str.lower``.
- ``scorers``: how each split's evaluation windows are drawn and averaged.
  :class:`RandomWindows` is ``estimate_loss``; :class:`StridedWindows`
  scores fixed windows, every position (tiled) or only the last ones (a
  character predicted from exactly ``context`` before it).
- ``held_out``: splits scored only by an ``eval_only`` run, so no choice made
  during training reads them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Protocol,
    Self,
    TypedDict,
    cast,
    override,
    runtime_checkable,
)

import math

from configgle import Fig, Makeable
from torch import Tensor

import torch

from priml.data.passes import Passes
from priml.paths import resolve_working_dir
from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping, Sequence


class Batch(TypedDict):
    """Character ids and each position's next character, both ``int64`` ``[B, T]``.

    A label of ``-1`` is a position not scored.
    """

    media: Tensor
    label: Tensor


class Scorer(Protocol):
    """How one split is scored: the windows it is read in, and how their losses average."""

    def windows(self, ids: Tensor, generator: torch.Generator) -> Iterator[Batch]:
        """Yield the split's evaluation batches."""
        ...

    def mean(self, losses: Sequence[float], windows: Sequence[int]) -> float:
        """Return the split's loss from each batch's mean loss and its window count."""
        ...


class ScoredData(Protocol):
    """Data whose splits are each scored as their scorer says."""

    scorers: Mapping[str, Scorer]
    held_out: Collection[str]

    def eval_dataloader(self, split: str = "val") -> Iterator[Mapping[str, object]]:
        """Yield one split's evaluation batches."""
        ...


@runtime_checkable
class WindowShape(Protocol):
    """A scorer whose window length and batch size the data may fill in."""

    context: int
    batch_size: int


class RandomWindows:
    """``estimate_loss``: ``num_batches`` random batches, their losses averaged in float32.

    The batches are drawn from the data's generator, as ``get_batch`` draws
    from torch's global one, and every position is scored. The split's loss
    is the mean of the batch losses read into a float32 CPU vector, as
    ``train.py`` reads them into ``torch.zeros(eval_iters)``.
    """

    class Config(Fig["RandomWindows"]):
        """Batch count, batch size, and window length."""

        num_batches: int = 200
        """Batches drawn per evaluation (``eval_iters``)."""

        batch_size: int = -1
        """Windows per batch; -1 takes the data's ``eval_batch_size``."""

        context: int = -1
        """Characters per window; -1 takes the data's ``max_seq_len``."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def windows(self, ids: Tensor, generator: torch.Generator) -> Iterator[Batch]:
        """Yield ``num_batches`` random batches drawn from ``generator``.

        Args:
          ids: The split's character ids, ``int64`` ``[N]``.
          generator: Source of the window starts, advanced by each draw.

        Yields:
          batch: ``batch_size`` windows of ``context`` characters, every label scored.

        """
        for _ in range(self.config.num_batches):
            yield windows(
                ids,
                batch_size=self.config.batch_size,
                max_seq_len=self.config.context,
                generator=generator,
            )

    def mean(self, losses: Sequence[float], windows: Sequence[int]) -> float:
        """Return the float32 mean of the batch losses; every batch is one size.

        Args:
          losses: Each batch's mean loss, in draw order.
          windows: Each batch's window count; equal, so unused.

        Returns:
          loss: The mean of a float32 CPU vector of ``losses``.

        """
        del windows
        # On the CPU whatever the default device, as train.py's vector is.
        return torch.tensor(losses, dtype=torch.float32, device="cpu").mean().item()


class StridedWindows:
    """Fixed windows ``stride`` apart, scoring each one's last ``stride`` labels.

    Windows of ``context`` characters start at ``0, stride, 2 stride, ...``
    while a successor remains for every label. ``stride == context`` tiles
    the split once and scores every position; ``stride == 1`` scores each
    character after the first ``context`` from exactly ``context`` before
    it. The generator is never drawn from. The split's loss weights each
    batch's mean by its windows, so every scored label counts once.
    """

    class Config(Fig["StridedWindows"]):
        """Window length, stride, and batch size."""

        context: int = -1
        """Characters per window; -1 takes the data's ``max_seq_len``."""

        stride: int = -1
        """Characters between window starts, and labels scored per window; -1 is ``context``."""

        batch_size: int = -1
        """Windows per batch; -1 takes the data's ``eval_batch_size``."""

    def __init__(self, config: Config) -> None:
        self.context = config.context
        self.stride = config.context if config.stride == -1 else config.stride
        if self.stride < 1 or self.stride > self.context:
            raise ValueError(
                f"stride {self.stride} must be in 1..context ({self.context}).",
            )
        self.batch_size = config.batch_size

    def windows(self, ids: Tensor, generator: torch.Generator) -> Iterator[Batch]:
        """Yield the windows in text order, ``batch_size`` at a time; the last may be short.

        Args:
          ids: The split's character ids, ``int64`` ``[N]``.
          generator: Unused: the windows are fixed.

        Yields:
          batch: ``media`` and ``label`` ``[B, context]``; each label but the
            last ``stride`` of a window is ``-1``, not scored.

        """
        del generator
        # A window starting at s needs ids up to s + context for its labels.
        starts = range(0, len(ids) - self.context, self.stride)
        for first in range(0, len(starts), self.batch_size):
            chunk = torch.tensor(starts[first : first + self.batch_size], device="cpu")
            offsets = chunk[:, None] + torch.arange(self.context, device="cpu")
            label = ids[offsets + 1]
            label[:, : self.context - self.stride] = -1
            yield {"media": ids[offsets], "label": label}

    def mean(self, losses: Sequence[float], windows: Sequence[int]) -> float:
        """Return the batch losses' mean, each weighted by its windows.

        Args:
          losses: Each batch's mean loss over its scored labels.
          windows: Each batch's window count.

        Returns:
          loss: The mean over every scored label; each window scores ``stride``.

        Raises:
          ValueError: There were no windows: the split is shorter than one.

        """
        total = 0.0
        count = 0
        for loss, size in zip(losses, windows, strict=True):
            total += loss * size
            count += size
        if count == 0:
            # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
            raise ValueError("The split has no window to score.")
            # pragma: no mutate end
        return total / count


class ShakespeareChar:
    """A character-level text as ids, split in file order, served as windows."""

    class Config(Fig["ShakespeareChar"]):
        """Where the text lives, its splits, and how windows are drawn and scored."""

        base_dir: Path | str | None = None
        """Resource root supplied during parent finalization."""

        working_dir: Path | str = "/datasets/shakespeare_char"
        """Logical directory holding ``input.txt``."""

        normalize: Callable[[str], str] | None = None
        """Transform of the text before the vocabulary is read; ``None`` keeps it."""

        vocab_size: int = 65
        """Distinct characters in the text; checked against it at load."""

        splits: list[tuple[str, float]] = field(
            default_factory=lambda: [("train", 0.9), ("val", 0.1)],
        )
        """Each split's name and share, contiguous in file order (a list, since
        order is the split); "train" trains, the last takes the rest."""

        scorers: dict[str, Makeable[Scorer]] = field(
            default_factory=lambda: {
                "train": RandomWindows.Config(),
                "val": RandomWindows.Config(),
            },
        )
        """How each scored split is evaluated, in scoring order."""

        held_out: list[str] = field(default_factory=list[str])
        """Splits scored only by an ``eval_only`` run."""

        max_seq_len: int = 256
        """Characters per training window (``block_size``)."""

        batch_size: int = 64
        """Windows per training batch (``batch_size``)."""

        eval_batch_size: int = 64
        """Windows per evaluation batch where a scorer leaves it to the data."""

        num_train_batches: int = 5000
        """Batches per pass; each pass draws new windows."""

        seed: int = 0
        """Seed of the generator every random window is drawn from."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            for scorer in self.scorers.values():
                if isinstance(scorer, WindowShape):
                    if scorer.context == -1:
                        scorer.context = self.max_seq_len
                    if scorer.batch_size == -1:
                        scorer.batch_size = self.eval_batch_size
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the data."""
        # A generator is on the CPU even under the run's default device.
        self.generator = torch.Generator().manual_seed(config.seed)
        """Source of every random window, as ``train.py``'s global generator is."""
        path = Path(config.working_dir) / "input.txt"
        if not path.is_file():
            # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
            raise FileNotFoundError(
                f"{path} not found. Run `uv --quiet run --frozen python -m "
                "priml.baselines.shakespeare_char.scripts.prepare_data` first.",
            )
            # pragma: no mutate end
        text = path.read_bytes().decode()
        if config.normalize is not None:
            text = config.normalize(text)
        self.chars = sorted(set(text))
        """The vocabulary: id ``i`` is ``chars[i]``."""
        if len(self.chars) != config.vocab_size:
            raise ValueError(
                f"{path} holds {len(self.chars)} distinct characters; the config "
                f"declares vocab_size {config.vocab_size}.",
            )
        index = {c: i for i, c in enumerate(self.chars)}
        # The text is not empty here, so its ids are ``int64`` and so is every slice.
        ids = torch.tensor([index[c] for c in text])
        self.splits = split_ids(ids, config.splits)
        """Each split's character ids, ``int64``, in file order."""
        if "train" not in self.splits:
            raise ValueError(f"splits {list(self.splits)} name no 'train' split.")
        unknown = (set(config.scorers) | set(config.held_out)) - set(self.splits)
        if unknown:
            raise ValueError(
                f"scorers or held_out name {sorted(unknown)}, not among the "
                f"splits {list(self.splits)}.",
            )
        self.scorers: dict[str, Scorer] = {
            name: scorer.make() for name, scorer in config.scorers.items()
        }
        """How each scored split is evaluated, in scoring order."""
        self.held_out: Collection[str] = frozenset(config.held_out)
        """Splits scored only by an ``eval_only`` run."""

    def train_dataloader(self) -> Passes[Batch]:
        """Return the training stream; each batch is drawn one update ahead."""
        return Passes(draw=self._train_pass)

    def eval_dataloader(self, split: str = "val") -> Iterator[Batch]:
        """Yield one split's evaluation batches, as its scorer reads it.

        Args:
          split: A key of ``scorers``.

        Raises:
          KeyError: For a split with no scorer.

        Yields:
          batch: ``media`` and ``label``, ``[B, T]``.

        """
        yield from self.scorers[split].windows(self.splits[split], self.generator)

    class StateDict(TypedDict):
        """The pass timer and the generator, which fixes every later draw."""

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
        state = cast(ShakespeareChar.StateDict, state_dict)
        self.timer_epoch.load_state_dict(state["timer_epoch"])
        self.generator.set_state(state["generator"])

    # ``train.py`` draws its first batch before the loop (line 250) and each update's
    # successor during that update (line 303), so an evaluation between two updates
    # draws after the batch the next update trains on.
    def _train_pass(self) -> Iterator[Batch]:
        """Serve one pass, drawing each batch's successor before serving it."""
        batch = self._train_batch()
        for _ in range(self.config.num_train_batches):
            following = self._train_batch()
            yield batch
            batch = following

    def _train_batch(self) -> Batch:
        """Draw one training batch."""
        return windows(
            self.splits["train"],
            batch_size=self.config.batch_size,
            max_seq_len=self.config.max_seq_len,
            generator=self.generator,
        )


def split_ids(ids: Tensor, shares: Sequence[tuple[str, float]]) -> dict[str, Tensor]:
    """Cut ``ids`` into contiguous splits, in order, by their shares.

    Split ``k`` ends at ``int(len(ids) * (s_0 + ... + s_k))``, as nanoGPT's
    ``int(n * 0.9)``; the last ends at ``len(ids)``.

    Args:
      ids: The text's ids, ``[N]``.
      shares: Each split's name and share of the text, in file order.

    Returns:
      splits: Each split's ids, views of ``ids``, in file order.

    Raises:
      ValueError: A share is not positive, the shares do not sum to 1, or a
        name repeats.

    """
    values = [share for _, share in shares]
    if any(share <= 0 for share in values) or not math.isclose(sum(values), 1.0):
        raise ValueError(f"split shares {list(shares)} must be positive and sum to 1.")
    if len({name for name, _ in shares}) != len(shares):
        raise ValueError(f"split names repeat in {list(shares)}.")
    splits: dict[str, Tensor] = {}
    start = 0
    total = 0.0
    for index, (name, share) in enumerate(shares):
        total += share
        end = len(ids) if index == len(shares) - 1 else int(len(ids) * total)
        splits[name] = ids[start:end]
        start = end
    return splits


def windows(
    ids: Tensor,
    *,
    batch_size: int,
    max_seq_len: int,
    generator: torch.Generator | None,
) -> Batch:
    """Draw windows as nanoGPT's ``get_batch`` draws them.

    Args:
      ids: Character ids, ``int64`` ``[N]``.
      batch_size: Windows to draw.
      max_seq_len: Characters per window.
      generator: Source of the starts; ``None`` draws from torch's default,
        as the reference does.

    Returns:
      batch: ``media`` ``[B, T]`` and ``label``, the same windows one later.

    """
    # The CPU is named: a default device set by the launcher would otherwise
    # move the draw off the generator's device.
    ix = torch.randint(
        len(ids) - max_seq_len,
        (batch_size,),
        generator=generator,
        device="cpu",
    )
    # One gather per tensor, the same ids as get_batch's per-window slices and
    # stack without a Python loop; each is contiguous, as a stack is, since the
    # reference's forward calls ``view`` on its targets.
    offsets = ix[:, None] + torch.arange(max_seq_len, device="cpu")
    return {"media": ids[offsets], "label": ids[offsets + 1]}
