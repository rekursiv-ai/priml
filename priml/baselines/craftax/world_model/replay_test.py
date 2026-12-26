"""Tests for token frames, record, replay, snapshots, branches, and truncation.

The original implementation checked its C replay library this way; the same
checks hold here without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import dataclasses

import numpy as np
import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game.observation import compute_observations_numba
from priml.baselines.craftax.game.state import (
    ATN_DIM,
    DEFAULT_MAX_TIMESTEPS,
    INVENTORY_OBS_SIZE,
    NUM_BLOCK_TYPES,
    NUM_ITEM_TYPES,
    NUM_MOB_TYPES,
    OBS_SIZE,
    env_state,
)
from priml.baselines.craftax.game.world_gen import (
    DUNGEON_LEVEL_CONFIGS,
    SMOOTH_LEVEL_CONFIGS,
)
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import (
    Episode,
    read_manifest,
    read_shard,
    write_shard,
)
from priml.baselines.craftax.world_model.schema import craftax_schema, number_id


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from numpy.typing import NDArray

    from priml.baselines.craftax.game.state import Array1, EnvState


_DEFAULT_STRIDE: Final = replay.HASH_STRIDE
"""The stride replay hashes at, read before any test sets :data:`_STRIDE`."""

_STRIDE: Final = 4
"""The stride these tests hash at: every rule of it holds at any stride, and a
replay costs about 0.5 ms a decision as Python."""

_LONG: Final = 6
"""The world whose episode passes several hashes: a starving player's 10 decisions."""


# Its stream is the world's seed at a reset. At 1 HP with neither food nor drink and
# its recovery clock at -6, the player loses its last point 10 decisions in, scoring
# a death's -1; every other world's clock runs out 3 ticks in.
def _world(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill a tiny world, starving for :data:`_LONG`, else 3 ticks before its timeout."""
    if int(rng[0]) == _LONG:
        tiny_world(state, rng)
        state.player_health = np.float32(1.0)
        state.player_food = state.player_drink = 0
        state.player_recover = np.float32(-6.0)
    else:
        tiny_world(state, rng, timestep=DEFAULT_MAX_TIMESTEPS - 3)


@pytest.fixture(scope="module", autouse=True)
def kernels() -> Iterator[None]:
    """Run the game as Python on tiny worlds, hashing every :data:`_STRIDE` decisions."""
    with pytest.MonkeyPatch.context() as patch, eager(world=_world):
        patch.setattr(replay, "HASH_STRIDE", _STRIDE)
        yield


@pytest.fixture(scope="module")
def episode() -> Episode:
    """Return world :data:`_LONG`'s episode, past several hashes."""
    return replay.record(world_seed=_LONG, sampling_seed=2, max_decisions=2_000)


def test_replay_hashes_every_256_decisions_as_the_c_library_does() -> None:
    assert _DEFAULT_STRIDE == 256


@pytest.fixture(scope="module")
def short() -> Episode:
    """Return an episode of a few decisions, which every hash brackets."""
    return replay.record(world_seed=7, sampling_seed=2, max_decisions=2_000)


def test_recorded_episode_is_complete(episode: Episode) -> None:
    decisions = len(episode.actions)
    assert decisions > _STRIDE
    assert episode.hashes.shape == (-(-decisions // _STRIDE) + 1,)
    assert episode.hashes[0] == _signed(episode.receipt.initial_state_hash)
    assert episode.done[-1]
    assert not episode.done[:-1].any()
    assert episode.cells.shape == (decisions, 99, 8)
    assert episode.aux.shape == (decisions, 51)
    assert (episode.actions.dtype, episode.cells.dtype) == (torch.uint8, torch.uint8)
    assert (episode.aux.dtype, episode.reward.dtype) == (torch.int16, torch.int16)
    assert episode.done.dtype == torch.bool
    assert (episode.receipt.world_seed, episode.receipt.sampling_seed) == (_LONG, 2)
    assert (episode.receipt.arm, episode.receipt.split) == (0, 0)
    assert episode.summary == {}


@pytest.mark.parametrize("world_seed", [0, 2**32 - 1])
def test_every_32_bit_seed_records_and_replays(world_seed: int) -> None:
    recorded = replay.record(world_seed=world_seed, sampling_seed=2, max_decisions=9)
    assert replay.verify(recorded) == replay.MATCHED


def test_the_reset_world_is_generated_by_the_games_level_recipe() -> None:
    given: list[tuple[int, tuple[object, ...]]] = []

    def generate(state: EnvState, rng: Array1[np.uint32], *configs: object) -> None:
        del state
        given.append((int(rng[0]), configs))

    with eager(generate_world_numba=generate):
        replay.reset_world(3)
    ((seed, configs),) = given
    assert seed == 3
    assert configs == (SMOOTH_LEVEL_CONFIGS, DUNGEON_LEVEL_CONFIGS)


def test_replay_matches_every_hash(short: Episode) -> None:
    assert replay.verify(short) == replay.MATCHED


def test_initial_hash_mismatch(short: Episode) -> None:
    receipt = dataclasses.replace(
        short.receipt,
        initial_state_hash=short.receipt.initial_state_hash ^ 1,
    )
    assert replay.verify(dataclasses.replace(short, receipt=receipt)) == -1


def test_mutated_action_reports_first_mismatched_hash(episode: Episode) -> None:
    decisions = len(episode.actions)
    for check in range(1, len(episode.hashes)):
        decision = min(_STRIDE * check, decisions) - 1
        if not episode.aux[decision, 44:46].any():
            break
    else:
        pytest.fail("Every checkpoint follows a sleeping or resting decision.")
    facing = int(episode.aux[decision, 31:35].argmax()) + 1
    original = int(episode.actions[decision])
    move = next(a for a in range(1, 5) if a not in {facing, original})
    actions = episode.actions.clone()
    actions[decision] = move
    mutated = dataclasses.replace(episode, actions=actions)
    assert replay.verify(mutated) == check + 1


def test_regenerated_frames_equal_recorded(short: Episode) -> None:
    regenerated = replay.replay(short)
    for name in ("cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(regenerated, name)),
            cast("torch.Tensor", getattr(short, name)),
        ), name


def test_record_is_deterministic(short: Episode) -> None:
    replay.record(world_seed=8, sampling_seed=3, max_decisions=2_000)
    again = replay.record(world_seed=7, sampling_seed=2, max_decisions=2_000)
    assert again.receipt == short.receipt
    for name in ("actions", "hashes", "cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(again, name)),
            cast("torch.Tensor", getattr(short, name)),
        ), name


def test_different_worlds_differ(short: Episode) -> None:
    other = replay.record(world_seed=8, sampling_seed=2, max_decisions=2_000)
    assert other.receipt.initial_state_hash != short.receipt.initial_state_hash


def test_terminal_hash_depends_on_the_terminal_state(short: Episode) -> None:
    other = replay.record(world_seed=7, sampling_seed=3, max_decisions=2_000)
    assert other.hashes[0] == short.hashes[0]
    assert other.hashes[-1] != short.hashes[-1]


@pytest.mark.parametrize("change", [-1, 1])
def test_episode_of_wrong_length_fails_last_hash(short: Episode, change: int) -> None:
    decisions = len(short.actions) + change
    assert -(-decisions // _STRIDE) + 1 == len(short.hashes)
    actions = torch.cat([short.actions, torch.zeros(1, dtype=torch.uint8)])
    changed = dataclasses.replace(short, actions=actions[:decisions])
    assert replay.verify(changed) == len(short.hashes)


def test_unfinished_episode_is_rejected() -> None:
    with pytest.raises(ValueError, match="terminal"):
        replay.record(world_seed=6, sampling_seed=2, max_decisions=3)


def test_invalid_arguments_are_rejected(short: Episode) -> None:
    receipt = dataclasses.replace(short.receipt, world_seed=1 << 32)
    with pytest.raises(ValueError, match="arguments"):
        replay.verify(dataclasses.replace(short, receipt=receipt))
    with pytest.raises(ValueError, match="arguments"):
        replay.verify(dataclasses.replace(short, hashes=short.hashes[:-1]))
    actions = short.actions.clone()
    actions[0] = 43
    with pytest.raises(ValueError, match="arguments"):
        replay.verify(dataclasses.replace(short, actions=actions))


def test_frames_of_mismatched_episode_raise(short: Episode) -> None:
    hashes = short.hashes.clone()
    hashes[-1] ^= 1
    with pytest.raises(ValueError, match=f"hash {len(hashes) - 1} "):
        replay.replay(dataclasses.replace(short, hashes=hashes))


def test_token_values_lie_in_schema(episode: Episode) -> None:
    schema = craftax_schema()
    for index, field in enumerate(schema.cell_fields):
        assert int(episode.cells[..., index].max()) < field.valid, field.name
    low, high = torch.tensor(schema.scalar_ranges).T - number_id(0)
    assert bool(((episode.aux >= low) & (episode.aux <= high)).all())
    assert int(episode.reward.min()) >= -1
    assert int(episode.reward[-1]) == -1


def test_archive_round_trip_replays(short: Episode, tmp_path: Path) -> None:
    write_shard(tmp_path, index=0, episodes=[short], provenance={"test": "1"})
    (restored,) = read_shard(tmp_path, read_manifest(tmp_path)[0])
    assert restored.receipt == short.receipt
    assert replay.verify(restored) == replay.MATCHED
    regenerated = replay.replay(restored)
    for name in ("actions", "hashes", "cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(regenerated, name)),
            cast("torch.Tensor", getattr(short, name)),
        ), name


def test_snapshots_lie_on_the_stride(episode: Episode) -> None:
    taken = replay.snapshots(episode, stride=_STRIDE)
    decisions = len(episode.actions)
    assert [s.decision for s in taken] == list(range(0, decisions, _STRIDE))
    assert len({s.state for s in taken}) == len(taken)
    assert all(len(s.state) == replay.SNAPSHOT_BYTES for s in taken)


def test_a_snapshot_is_the_state_then_the_stream_as_the_c_library_lays_them_out() -> (
    None
):
    assert replay.SNAPSHOT_BYTES == 80_248 + 4
    states, rng = replay.reset_world(6)
    rng[0] = 0x0102_0304
    saved = replay.save(states, rng)
    assert saved[-4:] == bytes([4, 3, 2, 1])
    loaded, stream = replay.load(saved)
    assert loaded.tobytes() == states.tobytes()
    assert np.array_equal(stream, rng)
    assert stream.dtype == rng.dtype == np.uint32


def test_initial_snapshot_is_the_reset_world(short: Episode) -> None:
    assert replay.initial(short) == replay.snapshots(short, stride=_STRIDE)[0]
    receipt = dataclasses.replace(
        short.receipt,
        initial_state_hash=short.receipt.initial_state_hash ^ 1,
    )
    with pytest.raises(ValueError, match="initial state hash"):
        replay.initial(dataclasses.replace(short, receipt=receipt))


@pytest.mark.parametrize("offset", [0, 1])
def test_segment_from_every_snapshot_equals_recorded_frames(
    episode: Episode,
    offset: int,
) -> None:
    decisions = len(episode.actions)
    for snapshot in replay.snapshots(episode, stride=_STRIDE):
        start = snapshot.decision + offset
        stop = min(start + _STRIDE + 2, decisions)
        frames = replay.segment(episode, start=start, stop=stop, snapshot=snapshot)
        _assert_frames(frames, episode, start=start, stop=stop)


def test_segment_from_the_seed_equals_recorded_frames(short: Episode) -> None:
    decisions = len(short.actions)
    frames = replay.segment(short, start=1, stop=decisions)
    _assert_frames(frames, short, start=1, stop=decisions)


def test_damaged_snapshot_fails_its_hash(episode: Episode) -> None:
    snapshot = replay.snapshots(episode, stride=_STRIDE)[1]
    state = bytearray(snapshot.state)
    state[0] ^= 1
    damaged = dataclasses.replace(snapshot, state=bytes(state))
    with pytest.raises(ValueError, match="hash 1 "):
        replay.segment(episode, start=_STRIDE, stop=_STRIDE + 2, snapshot=damaged)


def test_snapshots_verify_the_whole_episode(short: Episode) -> None:
    hashes = short.hashes.clone()
    hashes[-1] ^= 1
    with pytest.raises(ValueError, match=f"hash {len(hashes) - 1} "):
        replay.snapshots(dataclasses.replace(short, hashes=hashes), stride=_STRIDE)


def test_segment_and_snapshot_arguments_are_checked(episode: Episode) -> None:
    decisions = len(episode.actions)
    snapshot = replay.snapshots(episode, stride=_STRIDE)[1]
    for stride in (_STRIDE + 2, 0):
        with pytest.raises(ValueError, match=f"stride {stride} is not a multiple"):
            replay.snapshots(episode, stride=stride)
    with pytest.raises(ValueError, match="segment"):
        replay.segment(episode, start=_STRIDE - 2, stop=_STRIDE + 2, snapshot=snapshot)
    with pytest.raises(ValueError, match="segment"):
        replay.segment(episode, start=2, stop=decisions + 1)
    with pytest.raises(ValueError, match="segment"):
        replay.segment(episode, start=2, stop=2)
    unaligned = dataclasses.replace(snapshot, decision=_STRIDE + 2)
    with pytest.raises(ValueError, match="snapshot"):
        replay.segment(episode, start=_STRIDE + 2, stop=_STRIDE + 3, snapshot=unaligned)
    with pytest.raises(ValueError, match="snapshot"):
        replay.segment(
            episode,
            start=_STRIDE,
            stop=_STRIDE + 2,
            snapshot=dataclasses.replace(snapshot, state=b""),
        )


def test_truncated_record_replays_without_a_terminal(episode: Episode) -> None:
    cut = dataclasses.replace(
        episode,
        actions=episode.actions[:_STRIDE],
        hashes=episode.hashes[:2],
    )
    truncated = dataclasses.replace(cut, truncated=True)
    regenerated = replay.replay(truncated)
    for name in ("cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(regenerated, name)),
            cast("torch.Tensor", getattr(episode, name))[:_STRIDE],
        )
    assert not regenerated.done.any()
    assert len(replay.snapshots(truncated, stride=_STRIDE)) == 1
    frames = replay.segment(truncated, start=1, stop=_STRIDE)
    _assert_frames(frames, episode, start=1, stop=_STRIDE)
    with pytest.raises(ValueError, match="end differs"):
        replay.replay(cut)
    with pytest.raises(ValueError, match="end differs"):
        replay.replay(dataclasses.replace(episode, truncated=True))


def test_an_end_the_record_lacks_is_named_and_verify_keeps_the_c_librarys_status(
    short: Episode,
) -> None:
    lying = dataclasses.replace(short, truncated=True)
    last = len(short.actions) - 1
    assert replay.verify(lying) == last // _STRIDE + 2
    following = last // _STRIDE + 1
    with pytest.raises(
        ValueError,
        match=rf"end differs from its record's before hash {following}\.",
    ):
        replay.replay(lying)


def test_branch_replays_from_its_origin(episode: Episode) -> None:
    parent_state = replay.snapshots(episode, stride=_STRIDE)[1].state
    branch = Episode(
        receipt=dataclasses.replace(
            episode.receipt,
            initial_state_hash=int(episode.hashes[1]) % (1 << 64),
        ),
        actions=episode.actions[_STRIDE:],
        hashes=episode.hashes[1:],
        cells=episode.cells[_STRIDE:],
        aux=episode.aux[_STRIDE:],
        reward=episode.reward[_STRIDE:],
        done=episode.done[_STRIDE:],
        summary={},
        origin=replay.origin(episode, decision=_STRIDE),
    )
    assert len(branch.origin) == len(parent_state)
    assert replay.initial(branch).state == parent_state
    assert replay.verify(branch) == replay.MATCHED
    regenerated = replay.replay(branch)
    for name in ("cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(regenerated, name)),
            cast("torch.Tensor", getattr(branch, name)),
        ), name
    taken = replay.snapshots(branch, stride=_STRIDE)
    assert taken[0].state == parent_state
    tail = len(branch.actions)
    _assert_frames(
        replay.segment(branch, start=5, stop=tail),
        branch,
        start=5,
        stop=tail,
    )
    damaged = bytearray(branch.origin)
    damaged[0] ^= 1
    with pytest.raises(ValueError, match="initial state hash"):
        replay.replay(dataclasses.replace(branch, origin=bytes(damaged)))


def test_origin_of_a_later_decision_steps_from_a_snapshot(episode: Episode) -> None:
    snapshot = replay.snapshots(episode, stride=_STRIDE)[1]
    assert replay.origin(
        episode,
        decision=_STRIDE + 2,
        snapshot=snapshot,
    ) == replay.origin(episode, decision=_STRIDE + 2)
    with pytest.raises(ValueError, match="decision"):
        replay.origin(episode, decision=len(episode.actions))


def test_origin_at_a_snapshots_own_decision_checks_its_hash(episode: Episode) -> None:
    wrong = replay.Snapshot(decision=_STRIDE, state=replay.initial(episode).state)
    with pytest.raises(ValueError, match="hash 1 "):
        replay.origin(episode, decision=_STRIDE, snapshot=wrong)


def test_a_hash_with_its_top_bit_set_still_restores_its_snapshot(
    episode: Episode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record stores such a hash as a negative int64."""
    snapshot = replay.snapshots(episode, stride=_STRIDE)[1]
    expected = replay.origin(episode, decision=_STRIDE, snapshot=snapshot)

    def top_bit_set(data: Array1[int]) -> np.uint64:
        del data
        return np.uint64(2**64 - 5)

    monkeypatch.setattr(replay, "fnv1a_numba", top_bit_set)
    negative = dataclasses.replace(episode, hashes=torch.full_like(episode.hashes, -5))
    assert replay.origin(negative, decision=_STRIDE, snapshot=snapshot) == expected


@pytest.mark.parametrize("seed", [0, 73, 8191])
def test_the_cells_are_the_packed_observations_integers(seed: int) -> None:
    cells, _, observation = _frame(seed)
    assert np.array_equal(cells, observation[: replay.CELL_VALUES].astype(np.uint8))
    assert cells.any()


def test_a_fresh_player_has_full_meters_and_attributes_of_one() -> None:
    _, aux, observation = _frame(0)
    meters = replay.CELL_VALUES + 22
    assert aux[22] == round(observation.item(meters) * 10 * 20)
    assert np.equal(aux[28:31], 1).all()
    assert aux[:11].sum() == 0


def test_rewards_are_integers_from_minus_one_through_234() -> None:
    assert replay.reward_token_numba(np.float32(-1.0)) == -1
    assert replay.reward_token_numba(np.float32(234.0)) == 234
    assert replay.reward_token_numba(np.float32(0.5)) == -2
    assert replay.reward_token_numba(np.float32(235.0)) == -2
    assert replay.reward_token_numba(np.float32(np.nan)) == -2


def test_the_schema_admits_every_cell_value_the_game_writes() -> None:
    assert replay.CELL_LIMIT.tolist() == [
        NUM_BLOCK_TYPES,
        NUM_ITEM_TYPES + 1,
        2,
        *[NUM_MOB_TYPES + 1] * 5,
    ]
    assert len(replay.AUX_LOW) == len(replay.AUX_HIGH) == INVENTORY_OBS_SIZE


def test_the_state_hash_uses_the_c_librarys_offset_basis() -> None:
    assert replay.fnv1a_numba(np.zeros(0, dtype=np.uint8)) == np.uint64(
        1_469_598_103_934_665_603,
    )
    assert replay.fnv1a_numba(np.array([0], dtype=np.uint8)) == np.uint64(
        1_469_598_103_934_665_603 * 1_099_511_628_211 % 2**64,
    )


def test_a_seed_beyond_32_bits_is_refused() -> None:
    with pytest.raises(ValueError, match="32 bits"):
        replay.reset_world(2**32)


def test_a_frame_outside_the_schema_is_refused_at_its_first_offender() -> None:
    states, _ = replay.reset_world(6)
    cells = np.zeros(replay.CELL_VALUES, dtype=np.uint8)
    aux = np.zeros(INVENTORY_OBS_SIZE, dtype=np.int16)
    state = env_state(states, 0)
    states["inventory"]["wood"][0] = replay.AUX_HIGH[0] + 1
    assert replay.token_frame_numba(state, cells, aux) == 1 + replay.CELL_VALUES
    states["inventory"]["wood"][0] = replay.AUX_HIGH[0]
    level = int(state.player_level)  # pyrefly: ignore[unnecessary-type-conversion] -- The stub's type hides the runtime value (numpy/torch scalar or non-str key); the conversion is load-bearing.
    row, col = (v for v in state.player_position)
    states["map"][0, level, row, col] = replay.CELL_LIMIT[0]
    assert replay.token_frame_numba(state, cells, aux) == 1 + (4 * 11 + 5) * 8


def test_replay_raises_on_a_frame_outside_the_schema(short: Episode) -> None:
    seed = short.receipt.world_seed
    states, rng = replay.reset_world(seed)
    states["inventory"]["wood"][0] = replay.AUX_HIGH[0] + 1
    initial = int(replay.fnv1a_numba(states.view(np.uint8)))
    branch = dataclasses.replace(
        short,
        receipt=dataclasses.replace(short.receipt, initial_state_hash=initial),
        actions=short.actions[:1],
        hashes=torch.tensor([_signed(initial), 0]),
        origin=replay.xor_bytes(
            replay.save(states, rng),
            right=replay.save(*replay.reset_world(seed)),
        ),
        truncated=True,
    )
    with pytest.raises(ValueError, match="outside the schema"):
        replay.segment(branch, start=0, stop=1)


def _overstocked_world(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill the tiny world, the player holding one more wood than the schema can say."""
    tiny_world(state, rng)
    state.inventory.wood = replay.AUX_HIGH[0] + 1


def test_record_refuses_a_world_whose_first_frame_is_outside_the_schema() -> None:
    with (
        eager(world=_overstocked_world),
        pytest.raises(ValueError, match="A token value lies outside the schema"),
    ):
        replay.record(world_seed=6, sampling_seed=2, max_decisions=8)


def _frame(
    seed: int,
) -> tuple[NDArray[np.uint8], NDArray[np.int16], NDArray[np.float32]]:
    states, _ = replay.reset_world(seed)
    state = env_state(states, 0)
    cells = np.zeros(replay.CELL_VALUES, dtype=np.uint8)
    aux = np.zeros(INVENTORY_OBS_SIZE, dtype=np.int16)
    assert replay.token_frame_numba(state, cells, aux) == 0
    observation = np.zeros(OBS_SIZE, dtype=np.float32)
    mask = np.zeros(ATN_DIM, dtype=np.uint8)
    compute_observations_numba(state, observation, mask)
    return cells, aux, observation


def _assert_frames(
    frames: replay.Frames,
    episode: Episode,
    *,
    start: int,
    stop: int,
) -> None:
    for name in ("cells", "aux", "reward", "done"):
        assert torch.equal(
            cast("torch.Tensor", getattr(frames, name)),
            cast("torch.Tensor", getattr(episode, name))[start:stop],
        )


def _signed(value: int) -> int:
    """Return the int64 bits of a uint64 hash."""
    return value - (1 << 64) if value >= 1 << 63 else value


def test_a_snapshot_of_another_length_is_refused() -> None:
    with pytest.raises(ValueError, match="bytes, not 3"):
        replay.load(b"abc")


def test_only_equal_lengths_xor() -> None:
    with pytest.raises(ValueError, match="equal lengths"):
        replay.xor_bytes(b"ab", right=b"abc")


def test_an_episode_without_decisions_is_refused(short: Episode) -> None:
    empty = dataclasses.replace(short, actions=short.actions[:0])
    with pytest.raises(ValueError, match="Invalid replay arguments"):
        replay.verify(empty)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
