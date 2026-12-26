"""Check the Craftax slot schema against the design's vocabulary."""

import pytest
import torch

from priml.baselines.craftax.world_model.schema import (
    CellField,
    FrameSchema,
    action_id,
    craftax_schema,
    done_id,
    number_id,
)


def test_craftax_vocabulary_ranges() -> None:
    schema = craftax_schema()
    assert schema.vocab_size == 461
    assert schema.cell_slots == 99
    assert [field.offset for field in schema.cell_fields] == [
        0,
        64,
        72,
        74,
        90,
        106,
        122,
        138,
    ]
    assert [field.size for field in schema.cell_fields] == [
        64,
        8,
        2,
        16,
        16,
        16,
        16,
        16,
    ]
    assert schema.frame_slots == 150
    assert schema.local_slots == 152


def test_craftax_number_and_action_ids() -> None:
    assert number_id(5) == 160
    assert number_id(180) == 335
    assert number_id(-1) == 154
    assert number_id(260) == 415
    assert action_id(15) == 431
    assert done_id(done=False) == 459
    assert done_id(done=True) == 460
    assert len(craftax_schema().scalar_names) == 51


def test_the_auxiliary_slots_keep_the_order_and_bounds_archives_were_written_in() -> (
    None
):
    """Archives and checkpoints name a slot by position alone: moving one misreads them."""
    # Built anew: mutation testing edits the builder after other modules cached it, so
    # the cached schema would pass whatever the edit.
    schema = craftax_schema.__wrapped__()
    counts = "wood stone coal iron diamond sapphire ruby sapling torches arrows books"
    colors = "red green blue pink cyan yellow"
    expected = [
        *((name, 0, 99) for name in counts.split()),
        *(("pickaxe", 0, 4), ("sword", 0, 4)),
        *(("sword_enchantment", 0, 2), ("bow_enchantment", 0, 2), ("bow", 0, 1)),
        *((f"potion_{color}", 0, 99) for color in colors.split()),
        ("health", 0, 13 * 20),
        *((need, 0, 7 + 2 * 5) for need in ("food", "drink", "energy")),
        *(("mana", 0, 6 + 3 * 5), ("xp", 0, 8)),
        *(("dexterity", 1, 5), ("strength", 1, 5), ("intelligence", 1, 5)),
        *((f"facing_{way}", 0, 1) for way in ("left", "right", "up", "down")),
        *((f"armour_{piece}", 0, 2) for piece in range(4)),
        *((f"armour_enchantment_{piece}", 0, 2) for piece in range(4)),
        *(("light", 0, 255), ("sleeping", 0, 1), ("resting", 0, 1)),
        *(("learned_fireball", 0, 1), ("learned_iceball", 0, 1)),
        *(("floor", 0, 8), ("floor_clear", 0, 1), ("boss_vulnerable", 0, 1)),
    ]
    assert schema.scalar_names == tuple(name for name, _, _ in expected)
    assert schema.scalar_ranges == tuple(
        (155 + low, 155 + high) for _, low, high in expected
    )


@pytest.mark.parametrize("value", [-2, 261])
def test_a_number_outside_the_vocabulary_is_refused(value: int) -> None:
    with pytest.raises(ValueError, match=str(value)):
        number_id(value)


@pytest.mark.parametrize("action", [-1, 43])
def test_an_action_outside_the_game_is_refused(action: int) -> None:
    assert (action_id(0), action_id(42)) == (416, 458)
    with pytest.raises(ValueError, match=str(action)):
        action_id(action)


def test_craftax_local_masks_follow_valid_ranges() -> None:
    schema = craftax_schema()
    allowed = schema.local_allowed()
    assert allowed.shape == (152, 461)
    reward = allowed[0].nonzero().flatten().tolist()
    assert reward == list(range(154, 390))
    assert allowed[1].nonzero().flatten().tolist() == [459, 460]
    floor_slot = 2 + 99 + 48
    assert allowed[floor_slot].nonzero().flatten().tolist() == list(range(155, 164))
    health_slot = 2 + 99 + 22
    assert allowed[health_slot].nonzero().flatten().tolist() == list(range(155, 416))
    cell_slot = 2
    assert not bool(allowed[cell_slot].any())


def test_craftax_cell_index_table_masks_reserved_values() -> None:
    schema = craftax_schema()
    table = schema.cell_index_table()
    assert table.shape == (8, 64)
    block = table[0]
    assert block[:37].tolist() == list(range(37))
    assert bool((block[37:] == schema.vocab_size).all())
    item = table[1]
    assert item[:6].tolist() == list(range(64, 70))
    assert bool((item[6:] == schema.vocab_size).all())
    melee = table[3]
    assert melee[:9].tolist() == list(range(74, 83))


def test_schema_is_cached_and_frozen() -> None:
    assert craftax_schema() is craftax_schema()
    assert isinstance(craftax_schema(), FrameSchema)
    assert isinstance(craftax_schema().cell_fields[0], CellField)
    assert craftax_schema().local_allowed().dtype == torch.bool


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
