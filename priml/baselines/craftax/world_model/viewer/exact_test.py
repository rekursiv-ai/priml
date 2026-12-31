"""Check exact game bundles: an episode's frames, creature health, hash checks, and files.

The episode is ``testing``'s: four decisions of the game, played as Python
(``eager``) on the tiny world, a nine-tick sleep among them. How a long
record's stride hashes are checked is tested on a stand-in replay that hands
back chosen hashes, since a stride hash needs 256 decisions.
"""

from collections.abc import Callable, Generator, Sequence
from functools import partial
from pathlib import Path
from typing import Final, cast

import dataclasses
import gzip
import hashlib
import shutil
import subprocess

import numpy as np
import numpy.typing as npt
import pytest
import torch

from priml.baselines.craftax.eager import eager, scripted, tiny_world
from priml.baselines.craftax.game.mobs import (
    MELEE_HEALTH,
    PASSIVE_HEALTH,
    RANGED_HEALTH,
)
from priml.baselines.craftax.game.state import (
    MAX_ACHIEVEMENT_RETURN,
    NUM_MOB_TYPES,
    VISIBLE_LIGHT_THRESHOLD,
    Action,
    Array1,
    BlockType,
    EnvState,
    EnvStats,
    env_state,
)
from priml.baselines.craftax.game.step import Rules, observe_numba, play_numba
from priml.baselines.craftax.lib.arrays import int_rows, ints, typed
from priml.baselines.craftax.world_model import replay
from priml.baselines.craftax.world_model.archive import Episode, Receipt
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.viewer import exact, testing
from priml.baselines.craftax.world_model.viewer.exact import (
    Manifest,
    Replayed,
    frame_dtype,
    health_dtype,
    read_frame,
    read_health,
    read_manifest,
    replay_episode,
    replay_frames,
    write_bundle,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

_DECISIONS: Final = len(testing.SCRIPT)


@pytest.fixture(scope="module")
def episode() -> Episode:
    with eager(world=testing.world):
        return testing.episode()


@pytest.fixture(scope="module")
def played(episode: Episode) -> Replayed:
    with eager(world=testing.world):
        return replay_episode(episode)


@pytest.fixture(autouse=True)
def tiny(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    with eager(world=testing.world, monkeypatch=monkeypatch):
        yield


def test_the_facings_hold_each_projectile_shown_in_view_by_its_cell() -> None:
    states, _ = replay.reset_world(4)
    state = env_state(states, 0)
    level = state.player_level
    row, col = state.player_position
    # Two arrows of the player's and an enemy's arrow in view, and one out of it.
    arrows, enemy = state.player_projectiles[level], state.mob_projectiles[level]
    arrow_directions = state.player_projectile_directions
    enemy_directions = state.mob_projectile_dirs
    for slot, (at, direction) in enumerate(
        (((row, col - 2), (0, -1)), ((row + 1, col), (1, 0)), ((row + 6, col), (0, 1))),
    ):
        arrows.mask[slot], arrows.type_id[slot] = 1, 0
        arrows.position[slot, 0], arrows.position[slot, 1] = at
        arrow_directions[level, slot, 0], arrow_directions[level, slot, 1] = direction
    enemy.mask[0], enemy.type_id[0] = 1, 0
    enemy.position[0, 0], enemy.position[0, 1] = row - 1, col + 3
    enemy_directions[level, 0, 0], enemy_directions[level, 0, 1] = 0, 1
    frames, health = np.zeros(1, frame_dtype()), np.zeros(1, health_dtype())
    frame, creatures = exact._record(frames, 0), exact._record(health, 0)
    facings = np.zeros(99, np.uint8)
    exact._before(frame, creatures, facings, states)
    expected = np.zeros(99, np.uint8)
    expected[4 * 11 + 3] = Action.LEFT.value << 4
    expected[5 * 11 + 5] = Action.DOWN.value << 4
    expected[3 * 11 + 8] = Action.RIGHT.value
    np.testing.assert_array_equal(facings, expected)
    enemy_directions[level, 0, 0], enemy_directions[level, 0, 1] = 1, 1
    with pytest.raises(ValueError, match="flies"):
        exact._before(frame, creatures, facings, states)


@pytest.mark.parametrize(
    ("offset", "cell"),
    [
        ((-4, 0), 5),
        ((4, 0), 8 * 11 + 5),
        ((0, -5), 4 * 11),
        ((0, 5), 4 * 11 + 10),
        ((-5, 0), None),
        ((5, 0), None),
        ((0, -6), None),
        ((0, 6), None),
    ],
)
def test_facings_reach_every_edge_of_the_view_and_stop_there(
    offset: tuple[int, int],
    cell: int | None,
) -> None:
    states, rng = replay.reset_world(4)
    _shoot(env_state(states, 0), slot=0, offset=offset, flies=(-1, 0))
    expected = np.zeros(99, np.uint8)
    if cell is not None:
        expected[cell] = Action.UP.value
    np.testing.assert_array_equal(_first_facings(states, rng), expected)


@pytest.mark.parametrize("filled", [[2], [0, 2]], ids=["empty-slot", "out-of-view"])
def test_an_earlier_slot_hides_no_later_projectile(filled: list[int]) -> None:
    states, rng = replay.reset_world(4)
    for slot in filled:
        offset = (1, 1) if slot == 2 else (6, 0)
        _shoot(env_state(states, 0), slot=slot, offset=offset, flies=(0, 1))
    shown = np.flatnonzero(_first_facings(states, rng))
    assert shown.tolist() == [5 * 11 + 6]


@pytest.mark.parametrize("above_threshold", [0, 1])
def test_only_a_projectile_on_a_lit_tile_has_a_facing(above_threshold: int) -> None:
    states, rng = replay.reset_world(4)
    state = env_state(states, 0)
    _shoot(state, slot=0, offset=(1, 1), flies=(0, 1))
    row, col = state.player_position
    light = VISIBLE_LIGHT_THRESHOLD + above_threshold
    state.light_map[state.player_level][row + 1, col + 1] = light
    assert np.count_nonzero(_first_facings(states, rng)) == above_threshold


def test_a_later_projectile_covers_an_earlier_one_on_its_tile() -> None:
    states, rng = replay.reset_world(4)
    state = env_state(states, 0)
    _shoot(state, slot=0, offset=(1, 1), flies=(0, -1))
    _shoot(state, slot=1, offset=(1, 1), flies=(1, 0))
    assert _first_facings(states, rng)[5 * 11 + 6] == Action.DOWN.value


def _shoot(
    state: EnvState,
    *,
    slot: int,
    offset: tuple[int, int],
    flies: tuple[int, int],
) -> None:
    """Put an enemy's arrow in ``slot``, ``offset`` from the player."""
    level = state.player_level
    row, col = state.player_position
    enemy, directions = state.mob_projectiles[level], state.mob_projectile_dirs
    enemy.mask[slot], enemy.type_id[slot] = 1, 0
    enemy.position[slot, 0] = row + offset[0]
    enemy.position[slot, 1] = col + offset[1]
    directions[level, slot, 0], directions[level, slot, 1] = flies


def _first_facings(
    states: npt.NDArray[np.void],
    rng: npt.NDArray[np.uint32],
) -> npt.NDArray[np.uint8]:
    return np.asarray(_wait(states, rng).facings[0, :])


def _wait(states: npt.NDArray[np.void], rng: npt.NDArray[np.uint32]) -> Replayed:
    """Replay one decision, a wait; its first frame reads ``states`` as given."""
    return replay_frames(states, rng, actions=np.array([Action.NOOP.value], np.uint8))


def test_a_frame_holds_every_tile_of_the_floor() -> None:
    states, rng = replay.reset_world(4)
    state = env_state(states, 0)
    level = state.player_level
    state.map[level, 3, 5], state.item_map[level, 7, 9] = BlockType.STONE, 1
    state.light_map[level, 11, 2] = 9
    grids = (state.map, state.item_map, state.light_map)
    floor = np.stack([np.array(grid[level]) for grid in grids], axis=-1)
    frame = read_frame(_wait(states, rng).frames, 0)
    np.testing.assert_array_equal(np.asarray(frame.map).reshape(floor.shape), floor)


def test_a_frame_lists_the_floors_creatures_and_their_health() -> None:
    states, rng = replay.reset_world(4)
    state = env_state(states, 0)
    melee, passive = state.melee_mobs[0], state.passive_mobs[0]
    for slot, kind in ((1, 2), (2, 0)):
        melee.mask[slot], melee.type_id[slot] = 1, kind
        melee.position[slot, 0], melee.position[slot, 1] = 30, 31 + slot
        melee.health[slot] = np.float32(slot)
    passive.health[0] = np.float32(3)
    replayed = _wait(states, rng)
    frame, health = read_frame(replayed.frames, 0), read_health(replayed.health, 0)
    assert int_rows(np.asarray(frame.mobs, np.int64).reshape(-1, 4)[:4]) == [
        (0, 2, 30, 32),
        (0, 0, 30, 33),
        (1, 0, *testing.COW),
        (0, 0, 0, 0),
    ]
    assert frame.mob_count == 3
    assert np.asarray(health.current)[:4].tolist() == [1, 2, 3, 0]
    full = [MELEE_HEALTH[2], MELEE_HEALTH[0], PASSIVE_HEALTH[0], 0]
    assert np.asarray(health.maximum)[:4].tolist() == full


def test_a_frame_counts_the_achievements_unlocked() -> None:
    states, rng = replay.reset_world(4)
    achievements = env_state(states, 0).achievements
    achievements[2] = achievements[5] = 1
    assert read_frame(_wait(states, rng).frames, 0).achievements == 2


def test_a_projectile_the_observation_does_not_show_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    states, _ = replay.reset_world(4)
    state = env_state(states, 0)
    level = state.player_level
    row, col = state.player_position
    arrows = state.player_projectiles[level]
    arrows.mask[0], arrows.type_id[0] = 1, 0
    arrows.position[0, 0], arrows.position[0, 1] = row, col - 2
    directions = state.player_projectile_directions
    directions[level, 0, 0], directions[level, 0, 1] = 0, -1
    frames, health = np.zeros(1, frame_dtype()), np.zeros(1, health_dtype())
    frame, creatures = exact._record(frames, 0), exact._record(health, 0)
    facings = np.zeros(99, np.uint8)
    exact._before(frame, creatures, facings, states)

    # The same arrow, but an observation that shows no projectile anywhere.
    def blind(
        state: EnvState,
        obs: Array1[np.float32],
        mask: Array1[int],
        rules: Rules,
    ) -> None:
        observe_numba(state, obs, mask, rules)
        assert isinstance(obs, np.ndarray)
        # The kernel writes the float32 buffer it was handed; a view keeps the edit.
        cells = cast("npt.NDArray[np.float32]", obs)[: exact.CELL_BYTES].reshape(99, 8)
        cells[:, 6:8] = 0

    monkeypatch.setattr(exact, "observe_numba", blind)
    with pytest.raises(ValueError, match="player_projectiles are not where"):
        exact._before(frame, creatures, facings, states)


def test_frame_and_health_reads_refuse_another_dtype() -> None:
    with pytest.raises(ValueError, match="frame_dtype"):
        read_frame(np.zeros(1, health_dtype()), 0)
    with pytest.raises(ValueError, match="health_dtype"):
        read_health(np.zeros(1, frame_dtype()), 0)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Part:
    frame_count: int


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Nested:
    schema_name: str
    part_list: list[_Part]


def test_manifest_keys_inside_lists_are_renamed_both_ways() -> None:
    manifest = _Nested(schema_name="é", part_list=[_Part(frame_count=2)])
    text = exact.manifest_json(manifest)
    assert text == (
        '{\n  "schema": "é",\n  "partList": [\n    {\n      "frameCount": 2\n'
        "    }\n  ]\n}\n"
    )
    assert read_manifest(text, _Nested) == manifest


def test_frame_and_health_records_keep_their_byte_layout() -> None:
    frame = frame_dtype.__wrapped__()
    health = health_dtype.__wrapped__()
    assert frame == frame_dtype()
    assert health == health_dtype()
    assert health.descr == [("current", "<f4", (15,)), ("maximum", "<f4", (15,))]
    assert (frame_dtype().itemsize, health_dtype().itemsize) == (7_858, 120)
    health_fields = health_dtype().fields
    assert health_fields is not None
    assert {name: entry[1] for name, entry in health_fields.items()} == {
        "current": 0,
        "maximum": 60,
    }
    fields = frame_dtype().fields
    assert fields is not None
    # games.mjs reads the action, tick, score and achievement count at these offsets.
    offsets = {name: entry[1] for name, entry in fields.items()}
    assert (offsets["action"], offsets["tick_before"], offsets["score"]) == (12, 4, 20)
    assert (offsets["achievements"], offsets["map"], offsets["mobs"]) == (
        832,
        885,
        7_798,
    )


def test_every_decision_has_a_frame_and_the_last_board_follows(
    episode: Episode,
    played: Replayed,
) -> None:
    frames = played.frames
    assert len(frames) == len(played.health) == _DECISIONS + 1
    assert played.facings.shape == (_DECISIONS + 1, 99)
    assert frames["step"].tolist() == list(range(_DECISIONS + 1))
    assert frames["action"].tolist() == [*testing.SCRIPT, 255]
    assert frames["terminal"].tolist() == [0] * (_DECISIONS - 1) + [1, 1]
    assert played.ended
    for name in ("tick", "floor", "health", "mana"):
        after, before = frames[f"{name}_after"], frames[f"{name}_before"]
        assert np.array_equal(after[:-1], before[1:])
        assert after[-1] == before[-1]
    ticks = ints(np.diff(typed(frames["tick_before"], np.uint32)))
    assert ticks == [1, testing.SLEEP_TICKS, 1, 1]
    unlocked = episode.reward.clamp(min=0).cumsum(0).tolist()
    assert frames["score"].tolist() == [*unlocked, unlocked[-1]]
    assert int(episode.reward.clamp(min=0).sum()) > 0
    hashes = episode.hashes.numpy().view(np.uint64)
    assert played.hashes[-1] == hashes[-1]


def test_frames_hold_what_the_policy_saw(episode: Episode, played: Replayed) -> None:
    frames = played.frames[:-1]
    decisions = len(episode.actions)
    cells = episode.cells.reshape(decisions, -1).numpy()
    assert np.array_equal(frames["observation"], cells)
    names = craftax_schema().scalar_names
    aux = episode.aux.long().numpy()
    for name in ("food", "drink", "energy", "floor", "sleeping"):
        field = "floor_before" if name == "floor" else name
        assert np.array_equal(frames[field], aux[:, names.index(name)]), name
    for slot, name in enumerate(
        ("wood", "stone", "coal", "iron", "diamond", "sapling"),
    ):
        assert np.array_equal(
            frames["inventory"][:, slot],
            aux[:, names.index(name)],
        ), name
    facing = aux[
        :,
        [names.index(f"facing_{d}") for d in ("left", "right", "up", "down")],
    ]
    assert np.array_equal(frames["direction"], facing.argmax(-1) + 1)
    assert np.array_equal(frames["health_max"], 8 + aux[:, names.index("strength")])


def test_a_sleep_gives_a_frame_every_stride_ticks_it_sleeps_through(
    episode: Episode,
    played: Replayed,
) -> None:
    slept = replay_episode(episode, sleep_stride=4)
    assert slept.frames.tobytes() == played.frames.tobytes()
    assert (len(played.sleeps), len(played.sleep_frames)) == (0, 0)
    decision = testing.SCRIPT.index(Action.SLEEP)
    count = (testing.SLEEP_TICKS - 1) // 4
    assert int_rows(slept.sleeps) == [(decision, testing.SLEEP_TICKS, 0)]
    assert len(slept.sleep_frames) == len(slept.sleep_health) == count
    assert slept.sleep_facings.shape == (count, 99)
    frames = slept.sleep_frames
    assert frames["sleeping"].all()
    before = read_frame(slept.frames, decision).tick_before
    assert frames["tick_before"].tolist() == [before + 4 * k for k in (1, 2)]
    assert np.equal(frames["step"], decision).all()
    assert np.equal(frames["row"], read_frame(slept.frames, decision).row).all()
    for frame in range(count):
        listed = int_rows(
            typed(frames["mobs"], np.uint8)[frame, : 4 * frames["mob_count"][frame]]
            .reshape(-1, 4)
            .astype(np.int64),
        )
        assert (1, 0, *testing.COW) in listed


@pytest.mark.parametrize("drifts", ["world", "stream"])
def test_a_sleep_whose_ticks_end_elsewhere_is_refused(
    episode: Episode,
    monkeypatch: pytest.MonkeyPatch,
    drifts: str,
) -> None:
    monkeypatch.setattr(exact, "play_numba", partial(_play_drifting, drifts=drifts))
    with pytest.raises(ValueError, match="ends off its collapsed step"):
        replay_episode(episode, sleep_stride=4)


def _play_drifting(
    state: EnvState,
    rng: npt.NDArray[np.uint32],
    stats: EnvStats,
    action: int,
    rules: Rules,
    *,
    drifts: str,
) -> tuple[np.float32, bool]:
    """Stand in for the game: a sleep's last lone tick moves the world or its stream."""
    played = play_numba(state, rng, stats, action, rules)
    if not rules.collapse_sleep and not state.is_sleeping:
        if drifts == "world":
            state.timestep += 1
        else:
            rng[0] += 1
    return played


def _sleepy(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill the tiny world, the player so nearly rested that a sleep takes two ticks."""
    tiny_world(state, rng)
    state.player_energy = 8
    state.player_fatigue = np.float32(-10)


@pytest.mark.parametrize(
    ("world", "sleeps"),
    [(_sleepy, [(0, 2, 0)]), (tiny_world, [])],
    ids=["two-ticks", "already-rested"],
)
def test_only_a_sleep_of_more_than_one_tick_is_indexed(
    world: Callable[[EnvState, Array1[np.uint32]], None],
    sleeps: list[tuple[int, int, int]],
) -> None:
    with eager(world=world):
        record = scripted([Action.SLEEP.value], world_seed=4, truncated=True)
        slept = replay_episode(record, sleep_stride=1)
    assert int_rows(slept.sleeps) == sleeps
    assert len(slept.sleep_frames) == sum(ticks - 1 for _, ticks, _ in sleeps)


def test_a_sleep_that_ticks_apart_from_its_step_is_refused(
    episode: Episode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        exact,
        "_sleep_frames",
        partial(_one_tick_more, exact._sleep_frames),
    )
    with pytest.raises(ValueError, match="one at a time, not its step's"):
        replay_episode(episode, sleep_stride=4)


def _wounded(state: EnvState, rng: Array1[np.uint32]) -> None:
    """Fill the tiny world, the player a point short of full health, six ticks from healing."""
    tiny_world(state, rng)
    state.player_health = np.float32(8.0)
    state.player_recover = np.float32(20.0)


def test_a_rest_plays_its_ticks_but_takes_no_sleep_frames() -> None:
    with eager(world=_wounded):
        rest = scripted(
            [Action.REST.value, Action.NOOP.value],
            world_seed=4,
            truncated=True,
        )
        rested = replay_episode(rest, sleep_stride=4)
    assert ints(np.diff(typed(rested.frames["tick_before"], np.uint32)))[0] > 4
    assert (len(rested.sleeps), len(rested.sleep_frames)) == (0, 0)


def test_a_replay_without_sleeps_holds_empty_arrays_of_their_types() -> None:
    replayed = _wait(*replay.reset_world(4))
    assert replayed.facings.dtype == np.uint8
    for array, shape, dtype in (
        (replayed.sleeps, (0, 3), np.dtype(np.int64)),
        (replayed.sleep_frames, (0,), frame_dtype()),
        (replayed.sleep_health, (0,), health_dtype()),
        (replayed.sleep_facings, (0, 99), np.dtype(np.uint8)),
    ):
        assert (array.shape, array.dtype) == (shape, dtype)


def test_the_map_and_creatures_are_the_players_floor(played: Replayed) -> None:
    seen = 0
    for t in range(len(played.frames)):
        frame, health = read_frame(played.frames, t), read_health(played.health, t)
        # ``read_frame``'s map: the floor's 48 x 48 cells, each block, item and light.
        board = np.asarray(frame.map).reshape(48, 48, 3)
        view = np.asarray(frame.observation).reshape(9, 11, 8)
        row, col = int(frame.row), int(frame.col)  # pyrefly: ignore[unnecessary-type-conversion] -- The stub's type hides the runtime value (numpy/torch scalar or non-str key); the conversion is load-bearing.
        centre = view[4, 5, :]
        if centre[2]:
            assert (centre[0], centre[1]) == (
                board[row, col, 0],
                board[row, col, 1] + 1,
            )
        count = frame.mob_count
        mobs = int_rows(np.asarray(frame.mobs, np.int64)[: 4 * count].reshape(count, 4))
        listed: set[tuple[int, int, int]] = set()
        for i, (klass, kind, mob_row, mob_col) in enumerate(mobs):
            r, c = mob_row - row + 4, mob_col - col + 5
            if 0 <= r < 9 and 0 <= c < 11 and view[r, c, 2]:
                listed.add((r, c, klass))
            if klass < 3:
                table = (MELEE_HEALTH, PASSIVE_HEALTH, RANGED_HEALTH)[klass]
                assert health.maximum[i] == table[kind] > 0
                assert 0 < health.current[i] <= health.maximum[i]
            else:
                assert health.maximum[i] == health.current[i] == 0
        assert not np.any(health.maximum[count:])
        cells = {(r, c, k) for r, c, k in int_rows(np.argwhere(view[:, :, 3:]))}
        assert cells == listed
        seen += len(listed)
    assert seen > 0


def test_a_prefix_ends_where_it_is_cut(episode: Episode, played: Replayed) -> None:
    cut = _DECISIONS - 1
    prefix = replay_episode(episode, limit=cut)
    assert len(prefix.frames) == cut + 1
    assert prefix.frames[:-1].tobytes() == played.frames[:cut].tobytes()
    assert not prefix.ended
    final = read_frame(prefix.frames, -1)
    assert (final.step, final.action, final.terminal) == (cut, 255, 0)
    for name in ("tick_before", "health_before", "observation", "map", "mobs"):
        assert np.array_equal(
            prefix.frames[-1:][name],
            played.frames[cut : cut + 1][name],
        ), name
    assert prefix.health[-1:].tobytes() == played.health[cut : cut + 1].tobytes()


@pytest.mark.parametrize("index", [0, -1])
def test_a_recorded_hash_the_replay_misses_is_refused(
    episode: Episode,
    index: int,
) -> None:
    hashes = episode.hashes.clone()
    hashes[index] ^= 1
    with pytest.raises(ValueError, match="hash"):
        replay_episode(dataclasses.replace(episode, hashes=hashes))


@pytest.mark.parametrize(
    ("index", "limit", "message"),
    [
        (0, None, "hash 0"),
        (1, None, "hash 1"),
        (2, None, "hash 2"),
        (1, 299, "hash 1"),
        (2, 299, ""),
        (1, 255, ""),
    ],
)
@pytest.mark.parametrize(("world_seed", "python_hash"), [(1, False), (2, True)])
def test_a_long_records_stride_hashes_are_checked_up_to_its_cut(
    monkeypatch: pytest.MonkeyPatch,
    *,
    world_seed: int,
    python_hash: bool,
    index: int,
    limit: int | None,
    message: str,
) -> None:
    # 300 decisions: a hash before decision 0, one before 256 and one after the
    # last. The stand-in replay's State hash after decision ``t`` is ``t + 7``.
    monkeypatch.setattr(exact, "replay_frames", _stand_in_replay)
    with eager(world=tiny_world, monkeypatch=monkeypatch):
        states, _ = replay.reset_world(world_seed)
        initial = int(replay.fnv1a_numba(states.view(np.uint8)))
        if python_hash:
            monkeypatch.setattr(
                replay,
                "fnv1a_numba",
                partial(_as_python_int, replay.fnv1a_numba),
            )
            # `numpy` reads so small a hash as int64, which beside uint64 widens to
            # float64.
            assert initial < 2**63
        record = _long_record(initial, world_seed=world_seed)
        hashes = record.hashes.clone()
        hashes[index] ^= 1
        damaged = dataclasses.replace(record, hashes=hashes)
        assert replay_episode(record, limit=limit).hashes[-1] == (limit or 300) + 6
        if message:
            with pytest.raises(ValueError, match=message):
                replay_episode(damaged, limit=limit)
        else:
            replay_episode(damaged, limit=limit)


def test_an_episode_that_ends_before_its_last_action_is_refused(
    episode: Episode,
) -> None:
    with pytest.raises(ValueError, match=f"ended at decision {_DECISIONS - 1}"):
        replay_frames(
            *replay.load(replay.initial(episode).state),
            actions=np.append(episode.actions.numpy(), 0),
        )
    with pytest.raises(ValueError, match="at least one decision"):
        replay_episode(episode, limit=0)


def test_a_complete_record_must_end_at_its_last_decision(
    episode: Episode,
    played: Replayed,
) -> None:
    with pytest.raises(ValueError, match="did not end at its last decision"):
        replay_episode(_cut(episode, played, decisions=_DECISIONS - 1))


def test_a_truncated_record_must_not_end(episode: Episode) -> None:
    with pytest.raises(ValueError, match="though its record was truncated"):
        replay_episode(dataclasses.replace(episode, truncated=True))


def test_a_truncated_record_replays_to_its_cut(
    episode: Episode,
    played: Replayed,
) -> None:
    cut = _DECISIONS - 1
    record = dataclasses.replace(_cut(episode, played, decisions=cut), truncated=True)
    truncated = replay_episode(record)
    assert truncated.frames[:-1].tobytes() == played.frames[:cut].tobytes()
    assert not truncated.ended


@pytest.mark.parametrize("species", [-1, NUM_MOB_TYPES])
def test_a_creature_of_no_species_is_refused(species: int) -> None:
    states, rng = replay.reset_world(7)
    melee = env_state(states, 0).melee_mobs[0]
    melee.mask[0], melee.type_id[0] = 1, species
    with pytest.raises(ValueError, match=f"class 0 has species {species}"):
        replay_frames(states, rng, actions=np.zeros(1, dtype=np.uint8))


def test_a_bundle_holds_frames_health_and_their_digests(
    tmp_path: Path,
    played: Replayed,
) -> None:
    output = tmp_path / "games" / "random"
    write_bundle(played, output, title="Random play", mean_score=12.5)
    manifest = read_manifest((output / "manifest.json").read_text(), Manifest)
    final = read_frame(played.frames, -1)
    assert manifest.schema_name == "craftax-exact-game/v1"
    assert (manifest.frames, manifest.actions) == (_DECISIONS + 1, _DECISIONS)
    assert (manifest.tick, manifest.score) == (final.tick_before, final.score)
    assert manifest.achievements == final.achievements > 0
    assert manifest.description == f"{_DECISIONS} recorded actions"
    assert manifest.end_label == "Episode end"
    assert manifest.provenance.startswith("Replayed on the port's game;")
    assert manifest.mean_score == 12.5
    assert manifest.mean_return_pct == 100 * 12.5 / float(MAX_ACHIEVEMENT_RETURN)
    for name, raw, packed, payload in (
        ("frames", manifest.frames_sha256, manifest.gzip_sha256, played.frames),
        ("health", manifest.health_sha256, manifest.health_gzip_sha256, played.health),
    ):
        compressed = (output / f"{name}.bin.gz").read_bytes()
        assert hashlib.sha256(compressed).hexdigest() == packed
        assert gzip.decompress(compressed) == payload.tobytes()
        assert hashlib.sha256(payload.tobytes()).hexdigest() == raw
    with pytest.raises(FileExistsError):
        write_bundle(played, output, title="Again")


def test_a_bundles_files_carry_no_write_time(tmp_path: Path, played: Replayed) -> None:
    write_bundle(played, tmp_path / "game", title="Random play")
    for path in (tmp_path / "game").glob("*.gz"):
        with gzip.open(path) as stream:
            stream.read()
            assert stream.mtime == 0, path.name


def test_a_cut_recording_says_so_and_has_no_mean(tmp_path: Path) -> None:
    manifest = write_bundle(
        _wait(*replay.reset_world(4)),
        tmp_path / "cut",
        title="Cut",
        provenance="arm 0",
    )
    assert manifest.end_label == "End of recording"
    assert manifest.provenance == "arm 0"
    assert manifest.mean_score is manifest.mean_return_pct is None


@pytest.mark.cli_node
@pytest.mark.skipif(shutil.which("node") is None, reason="The viewer builds with Node.")
def test_viewer_builder_accepts_an_exact_bundle(
    tmp_path: Path,
    played: Replayed,
) -> None:
    write_bundle(played, tmp_path / "game", title="Random play", mean_score=3.0)
    page = tmp_path / "page.html"
    node = shutil.which("node")
    assert node is not None
    command = [node, str(_CWD / "games.mjs"), "build", "--output", str(page)]
    command.append(str(tmp_path / "game"))
    subprocess.run(command, check=True, capture_output=True, text=True)  # noqa: S603 -- Fixed argv: resolved node, our games.mjs.
    html = page.read_text()
    assert '"kind":"exact"' in html
    assert '"meanScore":3' in html
    (tmp_path / "game" / "health.bin.gz").write_bytes(gzip.compress(b"x"))
    broken = subprocess.run(command, check=False, capture_output=True, text=True)  # noqa: S603 -- Fixed argv: resolved node, our games.mjs.
    assert broken.returncode != 0
    assert "Health payload hash mismatch" in broken.stderr


def _one_tick_more(
    play: Callable[..., tuple[int, Sequence[object]]],
    states: np.ndarray,
    rng: np.ndarray,
    stats: np.ndarray,
    *,
    action: int,
    stride: int,
    after: tuple[np.ndarray, np.ndarray],
) -> tuple[int, Sequence[object]]:
    """Stand in for ``exact._sleep_frames``: one tick more than it played, no frames."""
    ticks, _ = play(states, rng, stats, action=action, stride=stride, after=after)
    return ticks + 1, []


def _cut(episode: Episode, played: Replayed, *, decisions: int) -> Episode:
    """Return ``episode``'s record cut after ``decisions``, its last hash the State then."""
    last = played.hashes[decisions - 1 : decisions].view(np.int64)
    kept = -(-decisions // 256)
    return dataclasses.replace(
        episode,
        actions=episode.actions[:decisions],
        hashes=torch.cat([episode.hashes[:kept], torch.from_numpy(last)]),
    )


def _as_python_int(
    kernel: Callable[[Array1[int]], np.uint64],
    data: Array1[int],
) -> int:
    """Return the hash as the compiled kernel hands it back."""
    return int(kernel(data))


def _long_record(initial: int, *, world_seed: int) -> Episode:
    """Return a 300-decision record whose hashes the stand-in replay gives."""
    hashes = np.array([initial, 256 + 6, 300 + 6], np.uint64)
    empty = torch.empty(0)
    return Episode(
        receipt=Receipt(
            world_seed=world_seed,
            sampling_seed=0,
            initial_state_hash=initial,
            arm=0,
            split=0,
        ),
        actions=torch.zeros(300, dtype=torch.uint8),
        hashes=torch.from_numpy(hashes.view(np.int64)),
        cells=empty,
        aux=empty,
        reward=empty,
        done=empty,
        summary={},
    )


def _stand_in_replay(
    states: np.ndarray,
    rng: np.ndarray,
    *,
    actions: np.ndarray,
    sleep_stride: int | None = None,
) -> Replayed:
    """Stand in for ``replay_frames``: after decision ``t`` the State hash is ``t + 7``."""
    del states, rng, sleep_stride
    decisions = len(ints(actions))
    empty = np.zeros(0, frame_dtype())
    return Replayed(
        frames=empty,
        health=np.zeros(0, health_dtype()),
        hashes=np.arange(decisions, dtype=np.uint64) + 7,
        ended=decisions == 300,
        facings=np.zeros((0, 99), np.uint8),
        sleeps=np.zeros((0, 3), np.int64),
        sleep_frames=empty,
        sleep_health=np.zeros(0, health_dtype()),
        sleep_facings=np.zeros((0, 99), np.uint8),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
