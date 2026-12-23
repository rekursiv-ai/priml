"""Checkpointing: save/load/retention of training state on a step cadence.

One ``Checkpointer`` class. The plain-vs-distributed choice is not a subclass --
it is decided per save by the state's shape inside ``StateDictStorer``:

- Plain state -> a single ``.pt`` file, written via temp file + atomic rename
  (a present file is therefore always complete).
- DTensor-bearing state -> a distributed-checkpoint *directory* written
  collectively across ranks, whose ``.metadata`` marker (written last) signals
  completeness and whose load reshards to the current placement.

``StateDictStorer`` owns byte I/O and the single notion of completeness. The
``Checkpointer`` owns the directory, the step<->path naming, and one directory
scan producing the ``Checkpoint`` inventory that every selection/retention/
collision decision reads -- so no consumer re-derives "what exists" with a
divergent definition.

``MultiCheckpointer`` fills the training loop's one ``checkpointer`` slot with
several checkpointers -- resumable state on a cadence and a Hugging Face export,
say. Every call reaches every part, and by default at most one part may resume:
two parts each rewinding the loop to their own step would leave a run no
checkpoint describes.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from string import Formatter
from typing import TYPE_CHECKING, Literal, Protocol, Self, cast, override

import contextlib
import logging
import math
import os
import re
import shutil
import time


if TYPE_CHECKING:
    from torch.distributed.checkpoint import state_dict_loader, state_dict_saver
    from torch.distributed.tensor import DTensor

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    from priml.custom_types import CheckpointableProtocol
else:
    from wrapt import lazy_import

    DTensor = lazy_import(
        "torch.distributed.tensor",
        "DTensor",
    )  # ~1050 ms; state inspection needs it.
    state_dict_loader = lazy_import(
        "torch.distributed.checkpoint",
        "state_dict_loader",
    )  # ~1050 ms; checkpoint I/O needs it.
    state_dict_saver = lazy_import(
        "torch.distributed.checkpoint",
        "state_dict_saver",
    )  # ~1050 ms; checkpoint I/O needs it.
    torch = lazy_import("torch")  # ~1050 ms; checkpoint I/O needs it.
    dist = lazy_import(
        "torch.distributed",
    )  # ~1050 ms; distributed coordination needs it.
    dcp = lazy_import("torch.distributed.checkpoint")  # ~1050 ms; async saves need it.

from configgle import Fig, Makeable
from treekle import from_plain, json_dumps, json_loads

from priml.custom_types import HasNormalizedWorkingDirPattern
from priml.paths import resolve_working_dir, validated_output_path
from priml.runtime import error_propagating, is_rank_zero
from priml.train.custom_types import CheckpointerProtocol


logger = logging.getLogger(__name__)

type StateDict = dict[str, object]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Checkpoint:
    """A checkpoint found on disk (internal scan record): step, path, complete."""

    step: int

    path: Path

    complete: bool
    """A plain ``.pt`` file (atomic rename) is always complete; a shard dir is
    complete once its ``.metadata`` marker is present."""


class UnlikeResumeError(RuntimeError):
    """Ranks that are to train together found other checkpoints to resume from."""


class StateDictStorer(Protocol):
    """The byte-I/O seam: write, read, and judge completeness at a path.

    The boundary an alternative backend (async, remote, mmap) implements to plug
    into ``Checkpointer`` without touching its step/cadence/retention policy.
    Keys are fully-resolved paths chosen by the ``Checkpointer``; the backend
    never parses them. ``SyncLocalStateDictStorer`` is the default.

    Contract (the invariants that keep ``Checkpointer`` correct across sync,
    async, and distributed backends):

    - **``write`` returning does not mean durable.** It means the in-memory
      ``state`` is captured (safe for the caller to mutate). The bytes may still
      be landing on a background thread. ``after_write`` runs once they are
      durable; ``flush`` blocks until all pending writes (and their
      ``after_write``) finish.
    - **``is_complete`` never blocks, joins, or barriers.** Known pending
      writes report incomplete; other paths are judged by their disk markers.
      Distributed overwrites invalidate the old marker before payload writes,
      so a failed overwrite cannot certify partial data to a fresh reader.
      Invalidation does not preserve the previous snapshot or provide atomic
      replacement to readers that already began loading it.
    - **Synchronization happens only in ``flush`` (and a backend's own
      ``write``/``read``), collectively.** ``Checkpointer`` calls ``write`` /
      ``read`` / ``flush`` on every rank in lockstep, so a backend's barriers are
      always reached in step. ``is_complete`` must never barrier (it runs in
      rank-divergent scan loops).
    """

    def write(
        self,
        path: Path,
        state_dict: StateDict,
        after_write: Callable[[], None] = lambda: None,
    ) -> None:
        """Capture ``state_dict`` and begin persisting it at ``path``.

        On return, ``state_dict`` is captured (safe to mutate) but the checkpoint
        is durable only once ``is_complete(path)`` is true -- immediately for a
        synchronous backend, later for an async one. ``after_write`` runs once
        the bytes are durable (synchronously for a sync backend; on the
        background thread, after the write lands, for an async one) -- this is
        how retention rides the write pipeline. May be collective; called in
        lockstep on all ranks.

        Args:
          path: Filesystem location where checkpoint is written.
          state_dict: Model, optimizer, and other stateful tensors to persist.
          after_write: Hook run once the checkpoint is durable (for cleanup
            or logging); noop by default.

        """
        ...

    def read(self, path: Path, into: StateDict) -> StateDict:
        """Load the checkpoint at ``path``; ``into`` is the resharding template.

        Returns the restored state (callers use the return, not ``into``).
        ``path`` is assumed complete (the caller selected it via ``is_complete``).
        May be collective; called in lockstep on all ranks.

        Args:
          path: Filesystem location of the checkpoint to load.
          into: Template state dict to reshard into (for distributed
            checkpoints); ignored by synchronous single-rank loads.

        Returns:
          state: Restored model, optimizer, and auxiliary state dict.

        """
        ...

    def is_complete(self, path: Path) -> bool:
        """Whether ``path`` is a finished, durable checkpoint -- not a partial.

        The completion signal retention/collision decisions gate on. A backend
        with a still-running write to ``path`` reports it incomplete *without
        blocking* (so the hot path stays clear); ``flush`` forces those writes
        to land. True only once all ranks' bytes are durable.

        Args:
          path: Checkpoint path to check (dir for distributed, file for local).

        Returns:
          complete: Whether the checkpoint is fully written and safe to load.

        """
        ...

    def flush(self) -> None:
        """Block until all in-flight writes (and their ``after_write``) finish.

        A synchronous backend is a no-op. The single "finish pending writes"
        operation -- called before ``load`` (so a resume sees a just-issued
        write) and once at end of run. Must be reached on every rank in lockstep.
        An asynchronous backend coordinates completion across ranks.
        """
        ...


class SyncLocalStateDictStorer:
    """Local-disk ``StateDictStorer``: writes/reads both formats, judges completeness.

    The format is chosen by the *state* on write (``_has_dtensor``) and by the
    *path* on read (``is_dir``), so one directory may legitimately hold both a
    ``.pt`` file and a ``.pt`` directory across saves.
    """

    class Config(Fig["SyncLocalStateDictStorer"]):
        """Synchronous local storer configuration (empty)."""

    def __init__(self, config: Config | None = None) -> None:
        del config

    def write(
        self,
        path: Path,
        state_dict: StateDict,
        after_write: Callable[[], None] = lambda: None,
    ) -> None:
        """Persist ``state_dict`` at ``path`` durably, then run ``after_write``.

        DTensor-bearing state is written collectively as a distributed
        checkpoint directory (``.metadata`` last, ending on a barrier so ranks
        stay in lockstep). Plain state is written by rank 0 as a temp file then
        atomically renamed, so a present file is never partial. ``after_write``
        (retention) runs on every rank once the write is durable; it self-guards
        rank-0-only work.

        Args:
          path: Destination directory or file path.
          state_dict: Model, optimizer, and other stateful objects to save.
          after_write: Callback after durability; runs on all ranks in
            lockstep (handles rank-0-only operations via is_rank_zero()).

        """
        start = time.perf_counter()
        if _has_dtensor(state_dict):
            _invalidate_distributed_checkpoint(path)
            with _named_in_errors(path):
                state_dict_saver.save(state_dict, checkpoint_id=str(path))
            if dist.is_initialized():
                dist.barrier()
            if is_rank_zero():
                logger.info(
                    "Saved distributed checkpoint -> %s (%.2fs).",
                    path,
                    time.perf_counter() - start,
                )
        else:
            error: list[str | None] = [None]
            local_error: Exception | None = None
            if not dist.is_initialized() or is_rank_zero():
                try:
                    _write_plain_checkpoint(path, state_dict)
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    local_error = exc
                    error[0] = str(exc)
            if local_error is not None and not dist.is_initialized():
                raise local_error
            if dist.is_initialized():
                dist.broadcast_object_list(error, src=0)
            if error[0] is not None:
                raise OSError(f"Checkpoint write to {path} failed: {error[0]}")
            if dist.is_initialized():
                dist.barrier()
            if is_rank_zero():
                logger.info(
                    "Saved checkpoint -> %s (%.1f MB, %.2fs).",
                    path,
                    path.stat().st_size / 1024**2,
                    time.perf_counter() - start,
                )
        after_write()

    def read(self, path: Path, into: StateDict) -> StateDict:
        """Load the checkpoint at ``path`` (DCP dir reshards; ``.pt`` file loads).

        Args:
          path: Checkpoint location (dir for distributed, file for local).
          into: Template state dict for resharding (used by DCP only).

        Returns:
          state: Restored checkpoint; DCP reshards into ``into``, while a plain
            file stages on CPU for the receiving target to place.

        """
        return _read_checkpoint(path, into)

    def is_complete(self, path: Path) -> bool:
        """Whether ``path`` is a finished checkpoint, not a crashed partial.

        Args:
          path: Checkpoint path (dir for distributed, file for local).

        Returns:
          complete: True if .metadata exists (dir) or file exists and is not
            temp (.tmp suffix).

        """
        return _is_complete(path)

    def flush(self) -> None:
        """No-op: synchronous writes are durable on return."""


class AsyncLocalStateDictStorer:
    """``StateDictStorer`` that stages to CPU synchronously then writes off the hot path.

    Backed by ``torch.distributed.checkpoint.async_save``: ``write`` de-stages
    the state dict to CPU (the snapshot -- so the caller may mutate its tensors
    immediately) and returns while a background thread performs the disk write.

    The synchronization model keeps async genuinely asynchronous AND
    multi-rank-safe:

    - ``is_complete`` never joins or barriers. The pending destination stays
      incomplete until joined; other paths use their on-disk marker. Every
      overwrite collectively invalidates the old marker before payload writes.
    - The join is performed only at explicit, **all-rank** call sites: the start
      of the next ``write`` (one save in flight at a time), ``read`` (a resume
      must see a just-issued write), and ``flush``. Because none is reached on a
      rank-divergent path, the collective barrier inside ``_join`` never desyncs.
    - ``after_write`` (retention) runs at the join, *after* the write is durable,
      on the main thread in lockstep -- so prune sees its own write complete (no
      trailing) and never deletes files from a background thread.
    - A join as an error propagates on this rank enters no collective, since the other
      ranks may never reach it. It still lets the write in flight land.

    Same DCP on-disk format as ``SyncLocalStateDictStorer`` -- loads still reshard across a
    world-size change. ``flush`` must be reached once after the final save (the
    trainer does this in cleanup) to drain the last write and its retention.
    """

    class Config(Fig["AsyncLocalStateDictStorer"]):
        """Asynchronous local storer configuration (empty)."""

    def __init__(self, config: Config | None = None) -> None:
        del config
        self._pending: Future[object] | None = None
        self._after_write: Callable[[], None] = lambda: None
        self._pending_path: Path | None = None
        self._pending_start: float = 0.0

    def write(
        self,
        path: Path,
        state_dict: StateDict,
        after_write: Callable[[], None] = lambda: None,
    ) -> None:
        """Stage ``state_dict`` to CPU synchronously; write in the background.

        Joins any prior in-flight write first (running its ``after_write``), then
        de-stages and launches this one. ``state_dict`` is safe to mutate on
        return; durability and ``after_write`` complete at the next join
        (``write``/``read``/``flush``).

        Args:
          path: Destination distributed-checkpoint directory.
          state_dict: Model, optimizer, and other stateful objects to save.
          after_write: Callback after durability (see SyncLocalStateDictStorer).

        """
        self._join()
        _invalidate_distributed_checkpoint(path)
        # async_save returns either a bare Future or an AsyncSaveResponse; join on
        # the upload (disk-write) future either way.
        self._pending_start = time.perf_counter()
        response: object = dcp.async_save(state_dict, checkpoint_id=str(path))
        upload: object = getattr(response, "upload_completion", response)
        self._pending = cast(Future[object], upload)
        self._pending_path = path
        self._after_write = after_write

    def read(self, path: Path, into: StateDict) -> StateDict:
        """Join any pending write, then load (DCP dir reshards; ``.pt`` file loads).

        Dispatches on the on-disk format just like the sync backend, so toggling
        ``async_save`` on for a resume of a sync-written run loads correctly.

        Args:
          path: Checkpoint location (dir for distributed, file for local).
          into: Template state dict for resharding (used by DCP only).

        Returns:
          state: Restored checkpoint; DCP reshards into ``into``, while a plain
            file stages on CPU for the receiving target to place.

        """
        self._join()
        return _read_checkpoint(path, into)

    def is_complete(self, path: Path) -> bool:
        """Check completion without joining an in-flight write.

        A completed disk marker may precede the explicit join and its callback;
        the owning instance stays incomplete until that join finishes.

        Args:
          path: Checkpoint path (dir for distributed, file for local).

        Returns:
          complete: True if .metadata exists (dir) or file exists (never blocks
            on pending async writes).

        """
        return path != self._pending_path and _is_complete(path)

    def flush(self) -> None:
        """Block until the in-flight write is durable, then run its retention."""
        self._join()

    # Called only from all-rank entry points (``write``, ``read``, ``flush``), so the
    # barrier is reached in lockstep. ``after_write`` (retention) runs after the write
    # is durable and before the barrier.
    def _join(self) -> None:
        """Await the in-flight write, run its ``after_write``, barrier -- lockstep."""
        error: Exception | None = None
        if self._pending is not None:
            pending, self._pending = self._pending, None
            path, self._pending_path = self._pending_path, None
            after_write, self._after_write = self._after_write, lambda: None
            try:
                with _named_in_errors(path):
                    pending.result()
            except (RuntimeError, ValueError, TypeError, OSError, LookupError) as exc:
                error = exc
            _raise_write_error(error, path=path)
            # Telemetry at completion: the async write is durable only now, so
            # duration (dispatch -> join) and on-disk size are measured here, to
            # match the synchronous backend's save logging as closely as async
            # allows.
            try:
                if is_rank_zero() and path is not None:
                    logger.info(
                        "Saved async checkpoint -> %s (%.1f MB, %.2fs).",
                        path,
                        _dir_size_mb(path),
                        time.perf_counter() - self._pending_start,
                    )
                after_write()
            except (RuntimeError, ValueError, TypeError, OSError, LookupError) as exc:
                error = exc
            _raise_write_error(error, path=path)
        if dist.is_initialized() and not error_propagating():
            dist.barrier()


# A DCP *directory* is loaded in place into ``into``, resharding each tensor to this
# rank's current placement (so a load survives a world-size change), and returned. A
# plain ``.pt`` *file* is ``torch.load``ed and the fresh dict returned. Shared by every
# ``StateDictStorer`` because the format is a property of what is on disk, not of which
# backend wrote it -- so a dir written by one backend loads through another. ``path`` is
# assumed complete.
#
# The ``.pt`` load stages every tensor on CPU. The receiving target's
# ``load_state_dict`` owns the actual placement: models, optimizers, and other
# leaves can each have different destinations, so visible hardware cannot choose
# one valid map location for the whole serialized tree. CPU staging also preserves
# the RNG blob's required CPU ``ByteTensor`` placement.
def _read_checkpoint(path: Path, into: StateDict) -> StateDict:
    """Load a checkpoint, dispatching on its on-disk format (backend-agnostic)."""
    if path.is_dir():
        state_dict_loader.load(into, checkpoint_id=str(path))
        return into
    return cast(
        StateDict,
        torch.load(path, weights_only=True, map_location=torch.device("cpu")),
    )


def _invalidate_distributed_checkpoint(path: Path) -> None:
    """Agree that the old completion marker is gone before any payload write."""
    error: list[str | None] = [None]
    if is_rank_zero():
        try:
            if path.is_file():
                error[0] = f"Checkpoint format mismatch: {path} is a file."
            else:
                path.mkdir(parents=True, exist_ok=True)
                _clear_distributed_checkpoint(path)
        except OSError as exc:
            error[0] = str(exc)
    if dist.is_initialized():
        dist.broadcast_object_list(error, src=0)
    message = error[0]
    if message is not None:
        raise OSError(f"Cannot invalidate checkpoint completion marker: {message}")


def _clear_distributed_checkpoint(path: Path) -> None:
    (path / ".metadata").unlink(missing_ok=True)
    for entry in path.iterdir():
        if entry.is_dir():
            shutil.rmtree(entry)
        else:
            entry.unlink()


# A plain file is complete by existence (atomic rename). A DCP directory is complete
# once its ``.metadata`` marker -- written last -- is present. Pure disk read; shared by
# every ``StateDictStorer`` (completeness is a disk property).
def _is_complete(path: Path) -> bool:
    """Whether ``path`` is a finished checkpoint, not a crashed partial."""
    if path.is_dir():
        return (path / ".metadata").exists()
    return path.is_file()


# DTensor-bearing state (sharded model/optimizer under FSDP/HSDP) cannot be persisted by
# a plain ``torch.save`` of one rank -- that stores a single shard mislabeled as the
# whole tensor -- so it is routed to distributed checkpointing instead.
def _has_dtensor(obj: object) -> bool:
    """Whether ``obj`` contains a ``DTensor`` anywhere in its structure."""
    if isinstance(obj, DTensor):
        return True
    if isinstance(obj, Mapping):
        return any(_has_dtensor(v) for v in cast(Iterable[object], obj.values()))
    if isinstance(obj, (list, tuple, set)):
        return any(_has_dtensor(v) for v in cast(Iterable[object], obj))
    return False


class Checkpointer:
    """The stepped disk engine: save cadence, resume, overwrite-guard, retention.

    Driven per training step against a *target* (any ``CheckpointableProtocol``,
    in practice the ``TrainLoop``) passed to each call. The checkpointer owns
    cadence, retention and best-metric state. ``maybe_save`` saves on cadence;
    ``save`` forces an end-of-run save; ``load`` resumes (per config) and guards
    against overwriting existing checkpoints; ``close`` drains a final async
    write. The training loop does no disk work itself -- it calls these.
    """

    class Config(Fig["Checkpointer"]):
        base_dir: Path | str | None = None
        """Owner directory supplied during parent finalization."""

        working_dir: Path | str = "/checkpoints"
        """Logical checkpoint directory."""

        filename: str = "step_{step:08d}.pt"
        """Checkpoint filename template containing one decimal ``{step}`` field."""

        save_every: int = 1000
        """Save cadence: a checkpoint is written at every multiple of this step."""

        keep_last_n: int = -1
        """Retain at most this many newest checkpoints (-1 = keep all)."""

        keep_every: int = 0
        """Also retain every checkpoint whose step is a multiple of this (0 =
        off). Archival retention on top of ``keep_last_n``: checkpoints on
        this interval are never pruned, so a long run keeps periodic
        trajectory snapshots (ensembling, transfer sources, analysis) while
        the rolling window stays small. Must be a multiple of ``save_every``
        so the archival steps actually land on the save cadence."""

        storer: Makeable[StateDictStorer] = field(
            default_factory=SyncLocalStateDictStorer.Config,
        )
        """Backend that persists/restores the state dict. Defaults to synchronous
        local-disk; use ``AsyncLocalStateDictStorer.Config`` to overlap the disk
        write with training (one save in flight, a CPU snapshot per save)."""

        resume: bool = True
        """Resume from an existing checkpoint on ``load`` when one is present.

        Preemption-restart is the common case, so this defaults on. With
        ``resume_step=-1`` (latest): load the largest checkpoint if any exist,
        else start fresh. With ``resume_step>=0``: load exactly that step or
        raise. ``resume=False`` never loads (always starts fresh)."""

        resume_step: int = -1
        """Which checkpoint ``load`` restores: -1 = latest, >=0 = that exact step."""

        allow_checkpoint_overwrite: bool = False
        """Permit writes into a prior run's checkpoint destination.

        Off by default: startup rejects any complete checkpoint for a fresh
        run, or any reachable newer checkpoint after a rewind. Terminal and
        best saves need not follow the cadence. This process may refresh its
        own checkpoints without opting into foreign overwrites."""

        best_metric: str = ""
        """Eval metric name whose improvement forces a save; empty keeps
        cadence-only saving.

        The best step is recorded in a ``best.json`` sidecar beside the
        checkpoints (not in the filename: the ``filename`` template is the
        only naming scheme, so ``_list`` and resume see one inventory) and is
        exempt from ``keep_last_n`` pruning -- a best checkpoint that gets
        pruned is useless. It becomes prunable again once a later eval beats
        it. ``load`` restores the record, so a resumed run keeps protecting
        the checkpoint that actually was best rather than crowning its own
        first eval."""

        best_mode: Literal["max", "min"] = "max"
        """Whether a larger (``"max"``) or smaller (``"min"``) ``best_metric``
        value is the improvement."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            return super().finalize()

    def __init__(self, config: Config):
        if config.save_every <= 0:
            raise ValueError(f"save_every must be positive, got {config.save_every}")
        if config.keep_last_n < -1 or config.keep_last_n == 0:
            raise ValueError(
                "keep_last_n must be -1 (keep all) or a positive count, got "
                f"{config.keep_last_n}",
            )
        if config.keep_every < 0 or (
            config.keep_every > 0 and config.keep_every % config.save_every != 0
        ):
            raise ValueError(
                f"keep_every must be 0 (off) or a positive multiple of "
                f"save_every ({config.save_every}) so archival steps land on "
                f"the save cadence, got {config.keep_every}",
            )
        try:
            filename_fields = list(Formatter().parse(config.filename))
            rendered_filename = config.filename.format(step=0)
        except (IndexError, KeyError, ValueError) as error:
            raise ValueError(
                f"invalid checkpoint filename template: {config.filename!r}",
            ) from error
        prefix: list[str] = []
        suffix: list[str] = []
        found_step = False
        for literal, field_name, format_spec, conversion in filename_fields:
            (suffix if found_step else prefix).append(literal)
            if field_name is None:
                continue
            if (
                found_step
                or field_name != "step"
                or conversion is not None
                or format_spec is None
                or re.fullmatch(r"(?:0?\d+)?d?", format_spec) is None
            ):
                raise ValueError(
                    "filename must contain exactly one decimal {step} field, got "
                    f"{config.filename!r}",
                )
            found_step = True
        if not found_step:
            raise ValueError(
                "filename must contain exactly one decimal {step} field, got "
                f"{config.filename!r}",
            )
        if Path(rendered_filename).name != rendered_filename:
            raise ValueError(
                f"checkpoint filename must not contain a directory: {config.filename!r}",
            )
        if config.base_dir is None and Path(config.working_dir) == Path("/checkpoints"):
            raise ValueError("Set base_dir or an explicit checkpoint working_dir.")
        self.checkpoint_dir = validated_output_path(config.working_dir)
        self.filename = config.filename
        self._filename_pattern = re.compile(
            rf"{re.escape(''.join(prefix))}(?P<step> *\d+){re.escape(''.join(suffix))}",
        )
        self.save_every = config.save_every
        self.keep_last_n = config.keep_last_n
        self.keep_every = config.keep_every
        self.resume = config.resume
        if config.resume_step < -1:
            raise ValueError("resume_step must be -1 (latest) or a non-negative step.")
        self.resume_step = config.resume_step
        self.allow_checkpoint_overwrite = config.allow_checkpoint_overwrite
        if config.best_mode not in ("max", "min"):
            raise ValueError(
                f"best_mode must be 'max' or 'min'; got {config.best_mode!r}.",
            )
        self.best_metric = config.best_metric
        self.best_mode = config.best_mode
        self.best_value = -math.inf if config.best_mode == "max" else math.inf
        """Best ``best_metric`` value offered so far; the sentinel until one is."""
        self.best_step: int | None = None
        """Step of the checkpoint holding ``best_value``; exempt from pruning."""
        self._eval_saved_step: int | None = None
        """Step ``on_eval`` wrote; the cadence at that step then has nothing to add."""
        self._written_steps: set[int] = set()
        self.storage: StateDictStorer = config.storer.make()

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        """Save ``target`` at ``step`` iff it is on the cadence; return whether saved.

        The cadence decision and the write are one call (no should/do gap). Step
        0 is never saved. Pruning rides the write's ``after_write`` callback.

        Args:
          target: Checkpointable object (typically TrainLoop) to serialize.
          step: Training step number (0 is skipped, only multiples of
            save_every trigger a save).

        Returns:
          saved: True if checkpoint was written; False if not on cadence.

        """
        if step < 0:
            raise ValueError(f"checkpoint step must be non-negative, got {step}")
        if step == 0 or step % self.save_every != 0:
            return False
        if step == self._eval_saved_step:
            return True
        self._write(target, step)
        return True

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        """Force-save ``target`` at ``step`` or reject an occupied destination.

        For the end-of-training save at an off-cadence step. The exists-check is
        collective (rank 0's verdict broadcast) so ranks never disagree and
        strand each other at the save barrier.

        Refresh this process's own checkpoint: equal optimizer steps can have
        different dataset cursors, completed epochs, or evaluation RNG state.
        The overwrite guard protects checkpoints another process left behind.

        Drains any pending async write first: its background barrier must
        complete before this method's collective broadcast, or the two
        collectives interleave and desync the ranks.

        Args:
          target: Checkpointable object (typically TrainLoop) to serialize.
          step: Non-negative training step number.

        """
        if step < 0:
            raise ValueError(f"checkpoint step must be non-negative, got {step}")
        self.storage.flush()
        exists = step in self.available_steps() and step not in self._written_steps
        if _agreed_across_ranks(exists) and not self.allow_checkpoint_overwrite:
            raise RuntimeError(
                f"a forced save would overwrite existing checkpoint at step "
                f"{step} in {self.checkpoint_dir}; set "
                "allow_checkpoint_overwrite=True to deliberately re-mint it.",
            )
        self._write(target, step)

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        """Save ``target`` at ``step`` iff ``best_metric`` improved; return whether.

        Rank 0's verdict is broadcast: the loop's eval scalars are per-rank
        (``total_loss`` is a local mean), so a local comparison could send one
        rank into the collective write while another returns. The best step is
        exempt from ``keep_last_n`` pruning until a later eval supersedes it.

        A step already on disk is recorded as the best without being rewritten,
        so a checkpoint just written is never clobbered nor, for an async
        storer, raced by its own in-flight write. The converse holds too: the
        loop evaluates before it saves, so a step this method wrote is one the
        cadence skips. The terminal save refreshes it after final epoch/RNG work.

        Args:
          target: The object whose state is saved.
          step: The global step the metrics were measured at.
          metrics: The eval's metrics by name.

        Returns:
          saved: Whether ``best_metric`` improved and a checkpoint was written.

        Raises:
          KeyError: ``best_metric`` is set but absent from ``metrics``.

        """
        if step < 0:
            raise ValueError(f"checkpoint step must be non-negative, got {step}")
        if not self.best_metric:
            return False
        self.storage.flush()
        if self.best_metric not in metrics:
            raise KeyError(
                f"best_metric {self.best_metric!r} is not an eval metric; "
                f"available: {sorted(metrics)}",
            )
        value = metrics[self.best_metric]
        improved = (
            value > self.best_value
            if self.best_mode == "max"
            else value < self.best_value
        )
        if not _agreed_across_ranks(improved):
            return False
        if _agreed_across_ranks(step in self.available_steps()):
            self._commit_best(step, value)
            return False
        self._write(target, step, after_write=partial(self._commit_best, step, value))
        self._eval_saved_step = step
        return True

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        """Resume ``target`` per config, then guard overwrites; return whether loaded.

        Atomic over one inventory read (resume selection and the collision guard
        share it -- no time-of-check/use gap):

        - If ``resume`` is on, restore the checkpoint chosen by ``resume_step``
          (-1 = latest, with fallback past a crashed-latest; >=0 = that exact
          step, or raise if absent). ``resume=False`` or an empty dir starts
          fresh.
        - Unless ``allow_checkpoint_overwrite`` or ``guard=False``, reject an
          occupied destination when starting fresh. After resume, reject every
          complete checkpoint in ``(start_step, max_steps]``: final and best
          saves can land off cadence.

        Returns True iff a checkpoint was restored (so the loop's start step is
        the resumed one, already set inside ``target``).

        Resume is keyed by directory, not by launch: ``load`` continues whatever
        was saved under ``working_dir``, which a ``TrainLoop`` derives from its
        run's name (``/runs/{study_name}/{experiment_name}/checkpoints``). Two
        launches under one name are one run; point a launch at a fresh
        ``working_dir`` to start over. A resume logs a warning naming the
        checkpoint, its step, write time and the steps available; a fresh start
        logs the directory it starts in.

        Args:
          target: Checkpointable object (typically TrainLoop) to restore state.
          max_steps: Upper bound on training steps for rewind collision checks.
          guard: Reject occupied fresh destinations and reachable rewind collisions.

        Returns:
          resumed: True if a checkpoint was loaded; False if starting fresh.

        """
        self.storage.flush()  # A just-issued async write must be visible to resume.
        inventory = [c for c in self._list() if c.complete]
        resumed_step = self._resume(target, inventory) if self.resume else None
        if guard and not self.allow_checkpoint_overwrite:
            self._guard_overwrite(inventory, resumed_step, max_steps)
        if resumed_step is not None:
            self._restore_best_record([c for c in inventory if c.step <= resumed_step])
        else:
            logger.info(
                "Starting fresh at step 0 in %s: %s. A later launch that checkpoints "
                "here resumes from it.",
                self.checkpoint_dir,
                "nothing to resume there" if self.resume else "resume is off",
            )
            if is_rank_zero():
                (self.checkpoint_dir / "best.json").unlink(missing_ok=True)
        if is_rank_zero() and self.checkpoint_dir.exists():
            for entry in self.checkpoint_dir.iterdir():
                if (
                    entry.is_file()
                    and entry.name.endswith(".tmp")
                    and (
                        entry.name == "best.json.tmp"
                        or self._parse_step(entry.name.removesuffix(".tmp")) is not None
                    )
                ):
                    entry.unlink()
        return resumed_step is not None

    def available_steps(self) -> list[int]:
        """Return ascending steps of all complete checkpoints on disk."""
        return sorted(c.step for c in self._list() if c.complete)

    def close(self) -> None:
        """Finish any pending async write and its retention. Call once at run end.

        A no-op for the synchronous backend; for the async backend it drains the
        last in-flight write and runs its prune, enforcing ``keep_last_n``.
        """
        self.storage.flush()

    # An absent explicit step raises; latest resumes from an empty directory do not.
    def _resume(
        self,
        target: CheckpointableProtocol,
        inventory: list[_Checkpoint],
    ) -> int | None:
        """Restore the checkpoint selected by ``resume_step``; return its step."""
        if self.resume_step >= 0:
            chosen = next((c for c in inventory if c.step == self.resume_step), None)
        else:
            chosen = inventory[-1] if inventory else None
        _require_one_resume(
            None if chosen is None else chosen.step,
            directory=self.checkpoint_dir,
        )
        if chosen is None:
            if self.resume_step < 0:
                return None
            raise RuntimeError(
                f"resume_step={self.resume_step} requested but not found in "
                f"{self.checkpoint_dir} (available={[c.step for c in inventory]}). "
                "Verify the checkpoint location and step.",
            )
        # A warning, not info: the directory, not the launch, decides what this run
        # is, and a relaunch under a used name silently continues the old run.
        logger.warning(
            "Resuming from checkpoint %s at step %d (written %s; available steps %s): "
            "this run continues whatever was saved under %s, which the run's name "
            "chooses by default; a fresh directory starts over.",
            chosen.path,
            chosen.step,
            _written_at(chosen.path),
            [c.step for c in inventory],
            self.checkpoint_dir,
        )
        blob = self.storage.read(chosen.path, dict(target.state_dict()))
        target.load_state_dict(blob)
        return chosen.step

    # Predicts the full collision set up front from existing complete checkpoints
    # (incomplete partials are not protected). Uses ``max_steps`` as the trajectory
    # bound, so an early-stopping run may be refused over a collision it would not reach
    # -- a deliberate bias toward refusing rather than silently overwriting.
    def _guard_overwrite(
        self,
        inventory: list[_Checkpoint],
        start_step: int | None,
        max_steps: float,
    ) -> None:
        """Reject a fresh run in an occupied destination or a rewind collision."""
        collisions = [
            c.step
            for c in inventory
            if start_step is None or start_step < c.step <= max_steps
        ]
        if not collisions:
            return
        raise RuntimeError(
            f"a future save would overwrite existing checkpoints at steps "
            f"{collisions} in {self.checkpoint_dir} (start_step={start_step}, "
            f"max_steps={max_steps}). Resume to continue the run, change the run "
            "name / checkpoint location, or set allow_checkpoint_overwrite=True "
            "to deliberately re-mint over them.",
        )

    # The record is a sidecar rather than part of the checkpoint blob because the
    # checkpointer never parses the blob (the target owns its structure), and
    # because the best step must outlive the checkpoint that was current when it
    # was set. Rank 0 writes; the metric name and mode are recorded so a run
    # that switches what "best" means does not inherit the old comparison.
    def _write_best_record(self) -> None:
        """Persist ``best_step``/``best_value`` beside the checkpoints."""
        if not is_rank_zero():
            return
        path = self.checkpoint_dir / "best.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "metric": self.best_metric,
            "mode": self.best_mode,
            "step": self.best_step,
            "value": self.best_value,
        }
        temp_path = path.with_suffix(".json.tmp")
        temp_path.write_text(json_dumps(payload))
        temp_path.replace(path)

    # A record naming a checkpoint no longer in the inventory protects nothing
    # and is dropped, as is one written for another metric or mode.
    def _restore_best_record(self, inventory: list[_Checkpoint]) -> None:
        """Adopt the persisted best if it names a complete checkpoint on disk."""
        if not self.best_metric:
            return
        path = self.checkpoint_dir / "best.json"
        if not path.is_file():
            return
        record = json_loads(path.read_text(), dict[str, object])
        if (
            from_plain(record.get("metric"), str, default="") != self.best_metric
            or from_plain(record.get("mode"), str, default="") != self.best_mode
        ):
            return
        step = from_plain(record.get("step"), int)
        if all(c.step != step for c in inventory):
            return
        self.best_step = step
        self.best_value = from_plain(record.get("value"), float)
        logger.info(
            "Restored best %s=%s at step %d from %s.",
            self.best_metric,
            self.best_value,
            step,
            path,
        )

    def _commit_best(self, step: int, value: float) -> None:
        """Publish a durable best checkpoint before retention considers pruning."""
        self.best_step = step
        self.best_value = value
        self._write_best_record()
        self._prune()

    def _write(
        self,
        target: CheckpointableProtocol,
        step: int,
        *,
        after_write: Callable[[], None] | None = None,
    ) -> None:
        """Serialize ``target`` and write it at ``step``; retention rides the write."""
        self.storage.write(
            self._path(step),
            dict(target.state_dict()),
            after_write=self._prune if after_write is None else after_write,
        )
        self._written_steps.add(step)

    # A file and a shard dir share this stem.
    def _path(self, step: int) -> Path:
        """Return the on-disk path for ``step``."""
        return self.checkpoint_dir / self.filename.format(step=step)

    def _list(self) -> list[_Checkpoint]:
        """Scan the directory once into checkpoint records (the only scan)."""
        if not self.checkpoint_dir.exists():
            return []
        out: list[_Checkpoint] = []
        for entry in self.checkpoint_dir.iterdir():
            step = self._parse_step(entry.name)
            if step is None:
                continue  # Malformed (e.g. ``step_latest.pt``) or a temp file.
            out.append(
                _Checkpoint(
                    step=step,
                    path=entry,
                    complete=self.storage.is_complete(entry),
                ),
            )
        out.sort(key=lambda c: c.step)
        return out

    # None covers a non-matching prefix/suffix, a temp file (``.pt.tmp``), and a
    # matching shape whose middle is not an integer (e.g. ``step_latest.pt``).
    def _parse_step(self, name: str) -> int | None:
        """Decode a checkpoint step from ``name``; None if it does not match."""
        match = self._filename_pattern.fullmatch(name)
        if match is None:
            return None
        step = int(match.group("step"))
        return step if self._path(step).name == name else None

    # Runs as ``storage.write``'s ``after_write`` on every rank, so it self-guards to
    # rank 0 (deletion is rank-0 file I/O; no other rank reads an aged-out checkpoint
    # mid-run, so no barrier is needed). Counts and deletes only *complete* checkpoints:
    # a partial is either crashed or an in-flight write, never a retention candidate.
    # Checkpoints on the ``keep_every`` archival interval and the current
    # ``best_step`` are exempt.
    def _prune(self) -> None:
        """Delete complete checkpoints beyond ``keep_last_n``, oldest first."""
        if not is_rank_zero() or self.keep_last_n < 0:
            return
        complete = [c for c in self._list() if c.complete]
        for doomed in complete[: max(0, len(complete) - self.keep_last_n)]:
            if self.keep_every > 0 and doomed.step % self.keep_every == 0:
                continue  # Archival snapshot: retained forever.
            if doomed.step == self.best_step:
                continue  # Best eval so far: retained until superseded.
            try:
                if doomed.path.is_dir():  # A shard checkpoint.
                    shutil.rmtree(doomed.path)
                else:  # A plain .pt file.
                    doomed.path.unlink()
                logger.info(
                    "Purged checkpoint %s (keep_last_n=%d).",
                    doomed.path,
                    self.keep_last_n,
                )
            except OSError as e:
                logger.warning("Failed to delete checkpoint %s: %s", doomed.path, e)


class MultiCheckpointer:
    """Drives several checkpointers as one.

    Args:
      config: The parts, in the order every call reaches them.

    Raises:
      ValueError: ``parts`` is empty.

    """

    class Config(Fig["MultiCheckpointer"]):
        parts: list[Makeable[CheckpointerProtocol]] = field(
            default_factory=list[Makeable[CheckpointerProtocol]],
        )
        """The checkpointers, e.g. ``[Checkpointer.Config(), HfExport.Config()]``."""

        allow_multiple_resumes: bool = False
        """Let more than one part resume the run; by default a second raises."""

        base_dir: Path | str | None = None
        """The run's directory; the training loop fills it."""

        working_dir: Path | str = "."
        """The parts' shared directory beneath ``base_dir``; each part's own
        ``working_dir`` lies beneath it."""

        @override
        def finalize(self) -> Self:
            self.working_dir = resolve_working_dir(self.base_dir, self.working_dir)
            # A standalone multi has no run directory; pushing its "." down would
            # re-root a part's absolute path beneath the current directory.
            if self.base_dir is not None:
                for part in self.parts:
                    if (
                        isinstance(part, HasNormalizedWorkingDirPattern)
                        and part.base_dir is None
                    ):
                        part.base_dir = self.working_dir
            return super().finalize()

    def __init__(self, config: Config) -> None:
        if not config.parts:
            raise ValueError("MultiCheckpointer needs at least one part.")
        self.parts: list[CheckpointerProtocol] = [part.make() for part in config.parts]
        self.allow_multiple_resumes = config.allow_multiple_resumes

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        """Offer update ``step`` to every part; return whether any saved."""
        # A list, not a generator: ``any`` would stop at the first part that saved.
        saved = [part.maybe_save(target, step) for part in self.parts]
        return any(saved)

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        """Save ``target`` at ``step`` in every part."""
        for part in self.parts:
            part.save(target, step)

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        """Offer an eval result to every part; return whether any saved."""
        saved = [part.on_eval(target, step, metrics) for part in self.parts]
        return any(saved)

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        """Let every part resume and guard what it owns; return whether any resumed.

        Args:
          target: Stateful object a part may load its checkpoint into.
          max_steps: Step limit for each part's collision prediction.
          guard: Enable each part's overwrite guard; False for eval-only runs.

        Returns:
          loaded: True if a part restored a checkpoint.

        Raises:
          ValueError: More than one part resumed and ``allow_multiple_resumes``
            is off.

        """
        resumed = [
            part.load(target, max_steps=max_steps, guard=guard) for part in self.parts
        ]
        if sum(resumed) > 1 and not self.allow_multiple_resumes:
            raise ValueError(
                f"{sum(resumed)} checkpointers resumed this run, each to its own "
                "step; keep one resuming part or set allow_multiple_resumes=True.",
            )
        return any(resumed)

    def available_steps(self) -> list[int]:
        """Return every part's complete checkpoint steps, ascending."""
        return sorted({step for part in self.parts for step in part.available_steps()})

    def close(self) -> None:
        """Close every part, then raise the first part's failure, if any.

        Raises:
          Exception: The first exception a part's ``close`` raised.

        """
        failure: Exception | None = None
        for part in self.parts:
            try:
                part.close()
            except Exception as error:  # noqa: BLE001 -- Held, then re-raised below once every part closed.
                failure = failure or error
        if failure is not None:
            raise failure


def _dir_size_mb(path: Path) -> float:
    """On-disk size in MB of a checkpoint -- a single file or a shard directory."""
    if path.is_dir():
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    else:
        total = path.stat().st_size
    return total / 1024**2


def _written_at(path: Path) -> str:
    """Local ISO time a checkpoint finished writing; a shard dir by its last marker."""
    finished = path / ".metadata" if path.is_dir() else path
    return (
        datetime.fromtimestamp(finished.stat().st_mtime)
        .astimezone()
        .isoformat(timespec="seconds")
    )


# A per-rank checkpoint-existence check can disagree (a shard becomes visible on one
# rank before another), which would let one rank skip a save while the others enter the
# save barrier -- a deadlock. Rank 0's view wins.
def _agreed_across_ranks(verdict: bool) -> bool:
    """Broadcast rank 0's boolean ``verdict`` so every rank takes the same branch."""
    if not dist.is_initialized():
        return verdict
    shared = [verdict]
    dist.broadcast_object_list(shared, src=0)
    return shared[0]


# Rank 0 writes a plain checkpoint to its own machine's disk. Without a shared disk the
# ranks of another machine find none, and would start at step 0 beside those that resumed.
def _require_one_resume(step: int | None, *, directory: Path) -> None:
    """Raise on every rank unless all would resume from one ``step``; collective."""
    if not dist.is_initialized():
        return
    steps: list[int | None] = [None] * dist.get_world_size()
    dist.all_gather_object(steps, step)
    if len({*steps}) > 1:
        raise UnlikeResumeError(
            f"Ranks would resume from different steps of {directory}: {steps}, by "
            "rank; None starts fresh. Copy the checkpoint to every machine's disk.",
        )


# Written through a handle of ours: torch, given a path, reports a full disk as
# "iostream error", and does not sync. Unsynced, a crash of the machine could leave the
# checkpoint's name on a file whose bytes never landed.
def _write_plain_checkpoint(path: Path, state_dict: StateDict) -> None:
    """Write ``path`` whole and durably, or leave no trace of it."""
    if path.is_dir():
        raise IsADirectoryError(f"Checkpoint format mismatch: {path} is a directory.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with _named_in_errors(path), temp_path.open("wb") as stream:
            torch.save(state_dict, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.rename(path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


# A full disk is reported without the file. ``BaseException`` since torch's
# ``CheckpointException`` is no ``Exception``.
@contextlib.contextmanager
def _named_in_errors(path: Path | None) -> Generator[None]:
    """Note the checkpoint on an error of its write."""
    try:
        yield
    except BaseException as error:
        error.add_note(f"The checkpoint was {path}.")
        raise


def _raise_write_error(error: Exception | None, *, path: Path | None) -> None:
    """Raise a rank's error on every rank, or, as another propagates, on its own."""
    if dist.is_initialized() and not error_propagating():
        errors: list[str | None] = [None] * dist.get_world_size()
        dist.all_gather_object(errors, None if error is None else str(error))
        if any(message is not None for message in errors):
            raise OSError(f"Checkpoint write to {path} failed: {errors}") from error
    elif error is not None:
        raise error
