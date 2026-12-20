#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Derive a corpus of whole, capped, or windowed episodes drawn at random from archives.

The training episodes of every SOURCE, a frozen corpus or an archive root
whose published workers are all read, are pooled per arm. Arm A gets
SHARES[A] / sum(SHARES) of --decisions training decisions: its episodes,
each cut to its first --max-decisions decisions when that is positive, are
taken in a seeded random order, each ranked by itself, until the arm has its
share. So every episode of an arm has the same chance of inclusion, where a
corpus of whole shards gives an arm that needs one shard the episodes of
whichever shard it draws, and capture fills a shard in the order episodes end.
The chosen episodes, a replay shard's replayed, are written, in that order, as
new frame shards of about --shard-decisions decisions under OUT/train/arm{A}/w0/,
each published with a manifest line. OUT/corpora/NAME.json lists them with the
validation shards of --validation (default the SOURCEs), unchanged, so corpora
derived by different rules are scored on the same validation decisions. The
same sources and --seed rank episodes the same way, so a smaller corpus is a
prefix of a larger one arm by arm: nested corpora for a data-scaling test.

--window-decisions W, a multiple of 256, instead cuts every episode into
consecutive windows of W decisions, the last one shorter, and ranks each
window by itself, keyed by its episode's world and sampling seeds and its
first decision: every window is admitted at one rate, so the corpus keeps the
stream's mix of floors and of short and long episodes, as the Lean pipeline's
recorder admitted its 8,192-decision windows. A window that starts later in
its episode is a branch of it (``archive.py``), its origin the state before
its first decision; one that ends before its episode's end is truncated, as a
capped episode is. --validation-decisions draws that many validation
decisions, in the arms' shares, from the validation episodes the same way,
written under OUT/val/arm{A}/w0/, in place of keeping --validation's shards.

A cut episode keeps the actions, frames, rewards, and state hashes of its
prefix; it has no terminal decision, so the loader never scores one for it,
and its summary records the original length as "capped_from". Its record is
truncated (archive.py): its last hash is of the state after its last
decision, taken by replaying the prefix unless the cap is a multiple of 256,
where the episode already holds it, so the cut episode replays alone.
Each source episode appears at most once; a branch shares its parent's world
seed, so a source holding branches repeats worlds.

Examples:
  priml/baselines/craftax/world_model/scripts/data_derive.py /opt/scratch/datasets/craftax/world-model/archive-v1/corpora/data-200m.json /opt/scratch/datasets/craftax/world-model/derived-v1/base-cap16k --name base-cap16k --decisions 50_000_000 --max-decisions 16_384 --validation /opt/scratch/datasets/craftax/world-model/archive-v1/corpora/base.json
  priml/baselines/craftax/world_model/scripts/data_derive.py /opt/scratch/datasets/craftax/world-model/exp016-v2-exp016_s74 /opt/scratch/datasets/craftax/world-model/exp016-v3-exp016_s74 --name lean --decisions 35_000_000 --shares 1,0,0,0 --window-decisions 8192 --validation-decisions 5_000_000

'''
# fmt: on

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import argparse
import dataclasses
import hashlib

from treekle import from_plain

import numpy as np
import torch

from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    Episode,
    EpisodeSummary,
    ManifestLine,
    read_manifest,
    read_summaries,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.capture.worker import shard_directory
from priml.baselines.craftax.world_model.index import FLOOR_AUX, FLOORS
from priml.baselines.craftax.world_model.scripts.data_stats import discover
from priml.baselines.craftax.world_model.snapshots import replay_episodes


type _Pick = tuple[tuple[Path, ManifestLine], EpisodeSummary]
"""A source episode: its shard's corpus entry and its summary line."""


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Unit:
    """What one draw admits: decisions ``[start, stop)`` of one source episode."""

    pick: _Pick
    start: int
    stop: int


def main() -> int:
    """Run the program; return the process exit code.

    Returns:
      status: 0 once the corpus is written.

    Raises:
      FileExistsError: The corpus is already written.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    path = flags.out / "corpora" / f"{flags.name}.json"
    if path.exists():
        raise FileExistsError(f"Corpus {path} is already written.")
    entries = derive(
        flags.sources,
        # The corpus names the derived shards by it: absolute, they read from
        # any working directory.
        flags.out.absolute(),
        decisions=flags.decisions,
        shares=flags.shares,
        max_decisions=flags.max_decisions,
        seed=flags.seed,
        shard_decisions=flags.shard_decisions,
        validation=flags.validation,
        window_decisions=flags.window_decisions,
        validation_decisions=flags.validation_decisions,
    )
    write_corpus(path, entries=entries)
    for directory, _ in entries:
        print(directory)
    print(f"Corpus: {path}, {len(entries)} shards, drawn with seed {flags.seed}.")
    return 0


def derive(
    sources: Sequence[Path],
    out: Path,
    *,
    decisions: int,
    shares: Sequence[int],
    max_decisions: int,
    seed: int,
    shard_decisions: int,
    validation: Path | None = None,
    window_decisions: int = 0,
    validation_decisions: int = 0,
) -> list[tuple[Path, ManifestLine]]:
    """Write each arm's drawn episodes as shards; return the corpus entries.

    Args:
      sources: Frozen corpora or archive roots whose training episodes are drawn.
      out: Root of the derived shards, ``out/{train,val}/arm{A}/w0/``.
      decisions: Training decisions of the derived corpus, before the last
        episode's or window's overshoot per arm.
      shares: Relative share of each of the four arms; 0 leaves an arm out.
      max_decisions: Decisions kept of each episode; 0 keeps whole episodes.
      seed: Seed of the draw.
      shard_decisions: A derived shard closes at the first episode boundary at
        or after this many decisions.
      validation: Corpus whose validation shards the derived corpus keeps;
        ``None`` keeps those of ``sources``.
      window_decisions: Decisions per window, a multiple of 256, each window
        drawn by itself; 0 draws episodes.
      validation_decisions: Validation decisions drawn from the sources'
        validation episodes as the training ones are; 0 keeps the validation
        shards of ``validation`` instead.

    Returns:
      entries: The derived training shards, then the validation shards.

    Raises:
      ValueError: ``shares`` does not weight four arms, the window is not a
        positive multiple of 256 or comes with a cap, an arm is short of its
        share, or ``out`` already holds a derived arm.

    """
    if len(shares) != 4 or min(shares) < 0 or sum(shares) <= 0:
        raise ValueError(f"Expected four nonnegative shares, not {tuple(shares)}.")
    if window_decisions % replay.HASH_STRIDE or (window_decisions and max_decisions):
        raise ValueError(
            f"window_decisions={window_decisions} must be a multiple of "
            f"{replay.HASH_STRIDE} and comes without max_decisions.",
        )
    entries = _entries(sources)
    origin = {
        "derived_from": ",".join(str(source) for source in sources),
        "max_decisions": str(max_decisions),
    }
    # Only a windowed draw names its window, so episode draws keep their bytes.
    if window_decisions:
        origin["window_decisions"] = str(window_decisions)
    drawn = [(TRAIN, decisions)]
    if validation_decisions:
        drawn.append((VALIDATION, validation_decisions))
    derived: list[tuple[Path, ManifestLine]] = []
    for split, total in drawn:
        pools = _pools(entries, split=split)
        for arm, share in enumerate(shares):
            if not share:
                continue
            target = -(-total * share // sum(shares))
            units = _units(
                pools.get(arm, []),
                cap=max_decisions,
                window=window_decisions,
            )
            chosen = _draw(units, target=target, seed=seed, window=window_decisions)
            directory = shard_directory(out, split=split, arm=arm, worker=0)
            if read_manifest(directory):
                raise ValueError(f"{directory} already holds derived shards.")
            directory.mkdir(parents=True, exist_ok=True)
            derived += _write(directory, chosen, shard=shard_decisions, origin=origin)
    if validation_decisions:
        return derived
    return derived + [
        entry
        for entry in _entries([validation] if validation else sources)
        if read_summaries(*entry)[0].receipt.split == VALIDATION
    ]


class Flags(Protocol):
    """Parsed command-line flags."""

    sources: list[Path]
    out: Path
    name: str
    decisions: int
    shares: tuple[int, ...]
    max_decisions: int
    seed: int
    shard_decisions: int
    validation: Path | None
    window_decisions: int
    validation_decisions: int


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument(
        "sources",
        type=Path,
        nargs="+",
        help="Frozen corpora or archive roots to draw from.",
    )
    parser.add_argument("out", type=Path, help="Root of the derived shards.")
    parser.add_argument("--name", required=True, help="Corpus name.")
    parser.add_argument(
        "--decisions",
        type=int,
        required=True,
        help="Training decisions.",
    )
    parser.add_argument(
        "--shares",
        type=lambda text: tuple(int(share) for share in text.split(",")),
        default=(70, 10, 10, 10),
        help="Relative shares of arms 0-3, comma-separated; default 70,10,10,10.",
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=0,
        help="Decisions kept of each episode; default 0, whole episodes.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the draw; default 0.",
    )
    parser.add_argument(
        "--shard-decisions",
        type=int,
        default=2_000_000,
        help="Decisions per derived shard; default 2,000,000.",
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=None,
        help="Corpus whose validation shards are kept; default the SOURCEs'.",
    )
    parser.add_argument(
        "--window-decisions",
        type=int,
        default=0,
        help="Decisions per window, a multiple of 256, each drawn by itself; "
        "default 0, whole or capped episodes.",
    )
    parser.add_argument(
        "--validation-decisions",
        type=int,
        default=0,
        help="Validation decisions drawn as the training ones are; default 0, "
        "keep --validation's shards.",
    )


def _entries(sources: Sequence[Path]) -> list[tuple[Path, ManifestLine]]:
    """Return the published shards of ``sources``, each once however many list it."""
    unique = {
        (directory.resolve(), line.shard): (directory, line)
        for group in discover(sources).values()
        for directory, line in group
    }
    return list(unique.values())


def _pools(
    entries: Sequence[tuple[Path, ManifestLine]],
    *,
    split: int,
) -> dict[int, list[_Pick]]:
    """Return every episode of ``split`` in ``entries`` by arm, in corpus order."""
    pools: dict[int, list[_Pick]] = {}
    for entry in entries:
        for summary in read_summaries(*entry):
            if summary.receipt.split == split:
                pools.setdefault(summary.receipt.arm, []).append((entry, summary))
    return pools


def _units(pool: Sequence[_Pick], *, cap: int, window: int) -> list[_Unit]:
    """Return what a draw ranks: each episode, capped, or each of its windows."""
    if not window:
        return [
            _Unit(
                pick=pick,
                start=0,
                stop=min(pick[1].decisions, cap or pick[1].decisions),
            )
            for pick in pool
        ]
    return [
        _Unit(pick=pick, start=start, stop=min(start + window, pick[1].decisions))
        for pick in pool
        for start in range(0, pick[1].decisions, window)
    ]


def _draw(
    units: Sequence[_Unit],
    *,
    target: int,
    seed: int,
    window: int,
) -> list[_Unit]:
    """Return ``units`` in a seeded random order until ``target`` decisions."""
    ranked = sorted(units, key=lambda unit: _rank(unit, seed=seed, window=window))
    chosen: list[_Unit] = []
    total = 0
    for unit in ranked:
        if total >= target:
            break
        chosen.append(unit)
        total += unit.stop - unit.start
    if total < target:
        raise ValueError(f"The source holds {total:,} decisions; {target:,} needed.")
    return chosen


def _rank(unit: _Unit, *, seed: int, window: int) -> bytes:
    """Return the hash a unit is ranked by in the draw of ``seed``."""
    summary = unit.pick[1]
    receipt = summary.receipt
    # A fresh episode's world seed is its own, so its key hashes that alone, as
    # every corpus derived so far was drawn: they stay reproducible and nest with
    # later draws. A branch shares its parent's world seed; keyed by it alone, a
    # family of branches would tie and be drawn as one block. A window's episode
    # may replay a pool world others share, so its key names its episode's
    # sampling seed and its own start.
    key = f"{seed}/{receipt.world_seed}"
    if window:
        key += f"/{receipt.sampling_seed}/{unit.start}"
    elif "branch" in summary.summary:
        key += f"/{receipt.sampling_seed}"
    return hashlib.sha256(key.encode()).digest()


def _write(
    directory: Path,
    chosen: Sequence[_Unit],
    *,
    shard: int,
    origin: dict[str, str],
) -> list[tuple[Path, ManifestLine]]:
    """Publish ``chosen`` in order as shards of about ``shard`` decisions."""
    entries: list[tuple[Path, ManifestLine]] = []
    episodes: list[Episode] = []
    for position, unit in enumerate(chosen):
        (source, line), summary = unit.pick
        (episode,) = replay_episodes(source, line, summaries=[summary])
        episodes.append(_window(episode, start=unit.start, stop=unit.stop))
        size = sum(len(e.actions) for e in episodes)
        if size >= shard or position == len(chosen) - 1:
            written = write_shard(
                directory,
                index=len(entries),
                episodes=episodes,
                provenance=line.provenance | origin,
            )
            entries.append((directory, written))
            episodes = []
    return entries


# A window that starts after decision 0 is a branch of the episode, its origin the state
# before ``start``, a multiple of 256 so the episode holds its hash; one that stops
# before the episode's end is truncated.
def _window(episode: Episode, *, start: int, stop: int) -> Episode:
    """Return decisions ``[start, stop)`` of ``episode``, or all of it."""
    decisions = len(episode.actions)
    if start == 0 and stop == decisions:
        return episode
    stride = replay.HASH_STRIDE
    # Hashes before decisions start, start + 256, ... of the window, then the
    # state after its last decision: the episode's final hash at its end, as a
    # truncated record ends otherwise.
    first = start // stride
    held = episode.hashes[first : first + (stop - start + stride - 1) // stride]
    last = (
        episode.hashes[-1:] if stop == decisions else _hash_at(episode, decision=stop)
    )
    summary: dict[str, object] = {
        **episode.summary,
        "floors": _kept_floors(episode, start=start, stop=stop),
    }
    if stop < decisions:
        summary["capped_from"] = decisions
    receipt, origin = episode.receipt, episode.origin
    if start:
        summary["window"] = {"decision": start}
        # Hashes are uint64 stored as int64; the receipt holds the unsigned value.
        unsigned = int(held[0]) % 2**64
        receipt = dataclasses.replace(receipt, initial_state_hash=unsigned)
        origin = replay.origin(episode, decision=start)
    return dataclasses.replace(
        episode,
        receipt=receipt,
        actions=episode.actions[start:stop],
        hashes=torch.cat([held, last]),
        cells=episode.cells[start:stop],
        aux=episode.aux[start:stop],
        reward=episode.reward[start:stop],
        done=episode.done[start:stop],
        summary=summary,
        origin=origin,
        truncated=stop < decisions,
    )


def _hash_at(episode: Episode, *, decision: int) -> torch.Tensor:
    """Return the state hash before ``decision`` of ``episode``, int64 ``[1]``."""
    if decision % replay.HASH_STRIDE == 0:
        index = decision // replay.HASH_STRIDE
        return episode.hashes[index : index + 1]
    # ``origin`` replays to the decision, checking every hash on the way, and
    # XORs the state with its world's reset, a branch's too; XORed back, it is
    # the state.
    reset = replay.save(*replay.reset_world(episode.receipt.world_seed))
    origin = replay.origin(episode, decision=decision)
    states, _ = replay.load(replay.xor_bytes(origin, right=reset))
    digest = np.array([replay.fnv1a_numba(states.view(np.uint8))], dtype=np.uint64)
    return torch.from_numpy(digest.view(np.int64))


# Kills, clears, and descents keep the whole episode's counts: the frames do not say
# when they happened.
def _kept_floors(episode: Episode, *, start: int, stop: int) -> list[dict[str, object]]:
    """Return the summary's floor records with reach and decisions of the window."""
    kept = episode.aux[start:stop, FLOOR_AUX].long().bincount(minlength=FLOORS)
    return [
        {**record, "reached": int(count > 0), "decisions": int(count)}
        for record, count in zip(
            from_plain(
                episode.summary.get("floors"),
                list[dict[str, object]],
                default=list[dict[str, object]](),
            ),
            kept,
            strict=True,
        )
    ]


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
