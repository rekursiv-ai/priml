"""Tests of the small worlds and of the builder an intrinsic's codegen writes into."""

from __future__ import annotations

from llvmlite import ir

import numpy as np

from priml.baselines.craftax.eager import eager
from priml.baselines.craftax.game.rng import rand_r_numba
from priml.baselines.craftax.game.rules import LAND_BLOCKS
from priml.baselines.craftax.game.state import (
    MAP_SIZE,
    STATE_DTYPE,
    Action,
    BlockType,
    env_state,
    new_states,
)
from priml.baselines.craftax.game.testing import (
    build_small_pool,
    generate_small_world,
    ir_builder,
    small_worlds,
)
from priml.baselines.craftax.lib.arrays import typed


def test_small_worlds_are_playable_quiet_and_told_apart_by_their_marker() -> None:
    worlds = small_worlds(3)
    assert worlds.dtype == STATE_DTYPE
    centre = MAP_SIZE // 2
    maps = typed(worlds["map"], np.uint8)
    assert [maps.item(k, 0, 0, k) for k in range(3)] == [BlockType.STONE] * 3
    assert np.equal(maps[:, 0, centre, centre], BlockType.SAND).all()
    assert not LAND_BLOCKS[BlockType.SAND]
    assert not typed(worlds["spawn_land"], np.uint64).any()
    assert np.equal(typed(worlds["light_map"], np.uint8)[:, 0], 255).all()
    assert np.equal(typed(worlds["player_position"], np.int32), centre).all()
    assert np.equal(typed(worlds["player_direction"], np.int32), Action.UP).all()
    assert np.equal(typed(worlds["player_health"], np.float32), 9.0).all()
    ranged = typed(worlds["ranged_mobs"]["health"], np.float32)
    assert np.array_equal(ranged[:, 0], np.tile([1.0, 1.0, 0.0], (3, 1)))
    potions = typed(worlds["potion_mapping"], np.int32)
    assert np.array_equal(potions, np.tile(np.arange(6), (3, 1)))
    assert len({worlds[k : k + 1].tobytes() for k in range(3)}) == 3
    assert np.equal(maps[:, 0, centre - 1, centre], BlockType.TREE).all()


def test_a_small_pool_is_zeroed_then_marked_by_each_worlds_seed() -> None:
    pool = new_states(2)
    pool_bytes = pool.view(np.uint8).reshape(2, -1)
    pool_bytes[:] = 7
    build_small_pool(pool, pool_bytes, None, None, first_seed=MAP_SIZE - 1)
    assert pool.tobytes() == small_worlds(MAP_SIZE)[[MAP_SIZE - 1, 0]].tobytes()


def test_a_generated_small_world_is_marked_by_one_draw_of_its_stream() -> None:
    states = new_states(1)
    rng = np.array([5], np.uint32)
    with eager():
        draw = int(rand_r_numba(np.array([5], np.uint32)))
        generate_small_world(env_state(states, 0), rng, None, None)
    assert rng.tolist() != [5]
    assert states.tobytes() == small_worlds(MAP_SIZE)[[draw % MAP_SIZE]].tobytes()


def test_an_ir_builder_writes_into_a_fresh_function_of_its_arguments() -> None:
    word, flag = ir.IntType(64), ir.IntType(1)
    builder, (first, second) = ir_builder(word, flag)
    assert (first.type, second.type) == (word, flag)
    builder.ret_void()
    assert 'define void @"kernel"(i64 %".1", i1 %".2")' in str(builder.module)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
