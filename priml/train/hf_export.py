"""A train step's policy written as a Hugging Face checkpoint.

The step supplies the ``config.json``, the tensors in Hugging Face names, and
the checkpoint it came from (:class:`~priml.train.custom_types.ExportsHFState`);
the export picks the directory and the cadence, and copies the source's
tokenizer and generation files beside the weights. It is a checkpointer: the
training loop's ``checkpointer`` slot holds it, alone or as a part of a
:class:`~priml.train.checkpointer.MultiCheckpointer`, and calls it on
every rank -- gathering the tensors is collective under sharding, and rank zero
alone writes. An export never resumes a run.
"""

from __future__ import annotations

from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Self, override, runtime_checkable

from configgle import Fig

from priml import hub
from priml.paths import resolve_working_dir
from priml.runtime import is_rank_zero
from priml.train.custom_types import ExportsHFState


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.custom_types import CheckpointableProtocol


class HfExport:
    """Writes the policy as ``config.json``, ``model.safetensors`` and the source's files."""

    class Config(Fig["HfExport"]):
        every: int | None = None
        """Updates between ``checkpoint-N`` exports; None writes only the end of
        training, into ``working_dir`` itself."""

        auxiliary_files: list[str] = field(
            default_factory=lambda: [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.json",
                "merges.txt",
                "tokenizer.model",
                "chat_template.jinja",
                "generation_config.json",
            ],
        )
        """Files of the source checkpoint copied beside each export when it has them."""

        base_dir: Path | str | None = None
        """The run's directory; the training loop fills it."""

        working_dir: Path | str = "export"
        """Where exports go, beneath ``base_dir``."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        """Hold the cadence and the destination.

        Raises:
          ValueError: ``every`` is below one.

        """
        if config.every is not None and config.every < 1:
            raise ValueError(f"every must be positive or None, got {config.every}.")
        self.every = config.every
        self.auxiliary_files = list(config.auxiliary_files)
        self.working_dir = Path(config.working_dir)
        self._written_steps: set[int] = set()
        """Updates already written; ``save`` at one of them has nothing to add."""

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        """Write ``working_dir/checkpoint-{step}`` when ``every`` divides ``step``.

        The step is checked at every update, so a step that cannot be exported
        fails after one update rather than at the end of the run.

        Args:
          target: The training loop.
          step: Optimizer updates so far.

        Returns:
          saved: Whether this update was written.

        """
        source = _exportable(target)
        if self.every is None or step % self.every:
            return False
        self._write(source, self.working_dir / f"checkpoint-{step}", step=step)
        return True

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        """Write the end of training, unless this update was already written.

        The export lands in ``checkpoint-{step}`` when ``every`` is set, else in
        ``working_dir`` itself.

        Args:
          target: The training loop.
          step: Optimizer updates so far.

        """
        source = _exportable(target)
        if step in self._written_steps:
            return
        directory = self.working_dir
        if self.every is not None:
            directory = directory / f"checkpoint-{step}"
        self._write(source, directory, step=step)

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        """Write nothing on an eval: the export follows the update count alone."""
        del target, step, metrics
        return False

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        """Resume nothing: an export holds no optimizer or loop state."""
        del target, max_steps, guard
        return False

    def available_steps(self) -> list[int]:
        """Return no steps: an export is not a checkpoint a run resumes from."""
        return []

    def close(self) -> None:
        """Release nothing: every write finishes before ``save`` returns."""

    def _write(self, source: ExportsHFState, directory: Path, *, step: int) -> None:
        """Gather the policy on every rank; rank zero writes it to ``directory``."""
        checkpoint = source.hf_source
        if checkpoint is None or checkpoint == "":
            raise ValueError(
                "An export carries its source checkpoint's config and tokenizer; "
                "the step names no source checkpoint.",
            )
        config = source.hf_config()
        state = source.hf_state_dict()
        self._written_steps.add(step)
        if is_rank_zero():
            hub.save_hf_checkpoint(
                directory,
                config,
                state,
                auxiliary_files=hub.hf_auxiliary_files(
                    checkpoint,
                    self.auxiliary_files,
                ),
            )


@runtime_checkable
class _HasStep(Protocol):
    """What an export reads of the training loop: its train step."""

    @property
    def step(self) -> object: ...


def _exportable(target: object) -> ExportsHFState:
    """Return ``target``'s train step as a Hugging Face exportable step."""
    if not isinstance(target, _HasStep):
        raise TypeError(
            f"HfExport exports a training loop's train step; got "
            f"{type(target).__qualname__}, which has none.",
        )
    step = target.step
    if not isinstance(step, ExportsHFState):
        raise TypeError(
            "HfExport writes a train step implementing ExportsHFState; got "
            f"{type(step).__qualname__}.",
        )
    return step
