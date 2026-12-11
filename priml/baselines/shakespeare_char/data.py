"""nanoGPT's shakespeare_char data: character ids and random windows of them.

The text is tiny Shakespeare's ``input.txt``. As in karpathy/nanoGPT
``data/shakespeare_char/prepare.py`` (commit
3adf61e154c3fe3fca428ad6bc3818b27a3b8291), the vocabulary is the file's
characters, sorted; training is the first 90% of the characters and
validation the rest. A batch is ``batch_size`` windows drawn as ``train.py``'s
``get_batch`` draws them: ``torch.randint(len(ids) - max_seq_len, (batch_size,))``
starts, each window and its successor shifted by one.

Every window comes from one generator, in ``train.py``'s order: the first
training batch, then each update draws its successor, and an evaluation draws
``num_eval_batches`` training-split batches and then as many validation
batches, as ``estimate_loss`` does, from where training left the generator.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self, TypedDict, cast, override

from configgle import Fig
from torch import Tensor

import torch

from priml.data.passes import Passes
from priml.paths import resolve_working_dir
from priml.timer import CheckpointableStepTimer


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping


class Batch(TypedDict):
    """Character ids and each position's next character, both ``int64`` ``[B, T]``."""

    media: Tensor
    label: Tensor


class SplitEvalData(Protocol):
    """Data scored as ``estimate_loss`` scores it: one split at a time."""

    def eval_dataloader(self, split: str = "val") -> Iterator[Mapping[str, object]]:
        """Yield one split's evaluation batches."""
        ...


class ShakespeareChar:
    """Tiny Shakespeare as character ids, served as random windows."""

    class Config(Fig["ShakespeareChar"]):
        """Where the text lives, the split, and how windows are drawn."""

        base_dir: Path | str | None = None
        """Resource root supplied during parent finalization."""

        working_dir: Path | str = "/datasets/shakespeare_char"
        """Logical directory holding ``input.txt``."""

        vocab_size: int = 65
        """Distinct characters in the file; checked against it at load."""

        train_fraction: float = 0.9
        """Leading share of the characters used for training."""

        max_seq_len: int = 256
        """Characters per window (``block_size``)."""

        batch_size: int = 64
        """Windows per training batch (``batch_size``)."""

        eval_batch_size: int = 64
        """Windows per evaluation batch; the reference scores at its batch size."""

        num_train_batches: int = 5000
        """Batches per pass; each pass draws new windows."""

        num_eval_batches: int = 200
        """Batches per split per evaluation (``eval_iters``), drawn anew each time."""

        seed: int = 0
        """Seed of the generator every window is drawn from."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.config = config
        self.timer_epoch = CheckpointableStepTimer()
        """Passes over the data."""
        # The CPU is named: the loop builds data under the run's device.
        self.generator = torch.Generator(device="cpu").manual_seed(config.seed)
        """Source of every window, as ``train.py``'s global generator is."""
        path = Path(config.working_dir) / "input.txt"
        if not path.is_file():
            # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
            raise FileNotFoundError(
                f"Tiny Shakespeare not found at {path}. Run `uv --quiet run --frozen "
                "python -m priml.baselines.shakespeare_char.scripts.prepare_data` first.",
            )
            # pragma: no mutate end
        text = path.read_text(encoding="utf-8")
        self.chars = sorted(set(text))
        """The vocabulary: id ``i`` is ``chars[i]``."""
        if len(self.chars) != config.vocab_size:
            raise ValueError(
                f"{path} holds {len(self.chars)} distinct characters; the config "
                f"declares vocab_size {config.vocab_size}.",
            )
        index = {c: i for i, c in enumerate(self.chars)}
        split = int(len(text) * config.train_fraction)
        self.train = torch.tensor([index[c] for c in text[:split]], dtype=torch.long)
        """Training character ids, ``int64`` ``[N_train]``."""
        self.eval = torch.tensor([index[c] for c in text[split:]], dtype=torch.long)
        """Validation character ids, ``int64`` ``[N_eval]``."""

    def train_dataloader(self) -> Passes[Batch]:
        """Return the training stream; each batch is drawn one update ahead."""
        return Passes(draw=self._train_pass)

    def eval_dataloader(self, split: str = "val") -> Iterator[Batch]:
        """Yield one split's evaluation batches, as ``get_batch(split)`` draws them.

        Args:
          split: ``"train"`` for the training text; anything else validates,
            as ``get_batch`` reads it.

        Yields:
          batch: ``media`` and ``label``, ``[B, T]``.

        """
        config = self.config
        ids = self.train if split == "train" else self.eval
        for _ in range(config.num_eval_batches):
            yield windows(
                ids,
                batch_size=config.eval_batch_size,
                max_seq_len=config.max_seq_len,
                generator=self.generator,
            )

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
            self.train,
            batch_size=self.config.batch_size,
            max_seq_len=self.config.max_seq_len,
            generator=self.generator,
        )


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
    media = torch.stack([ids[i : i + max_seq_len] for i in ix])
    label = torch.stack([ids[i + 1 : i + 1 + max_seq_len] for i in ix])
    return {"media": media, "label": label}
