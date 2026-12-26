"""Check the legal-action rules on decoded frames, by hand and against the game."""

from collections.abc import Mapping, Sequence
from typing import cast

from torch import Tensor

import numpy as np
import pytest
import torch

from priml.baselines.craftax.eager import eager, tiny_world
from priml.baselines.craftax.game.observation import compute_action_mask_numba
from priml.baselines.craftax.game.state import (
    ATN_DIM,
    INVENTORY_OBS_SIZE,
    MAP_SIZE,
    ItemType,
    env_state,
)
from priml.baselines.craftax.world_model.replay import (
    CELL_VALUES,
    reset_world,
    token_frame_numba,
)
from priml.baselines.craftax.world_model.rules import legal_actions
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.testing import played_frames


def frame(*, item: int = 1, **values: int) -> tuple[Tensor, Tensor]:
    """Return a visible grass board and aux values: attributes 1, the rest 0.

    Args:
      item: Item field (``item + 1``) of the player's cell.
      **values: Auxiliary values by schema name.

    Returns:
      cells: Cell values, uint8 ``[99, 8]``.
      aux: Auxiliary values, int16 ``[51]``.

    """
    names = craftax_schema().scalar_names
    defaults = {"dexterity": 1, "strength": 1, "intelligence": 1, "health": 180}
    defaults |= {"food": 9, "drink": 9, "energy": 9}
    merged = defaults | values
    aux = torch.tensor([merged.get(name, 0) for name in names], dtype=torch.int16)
    cells = torch.zeros(99, 8, dtype=torch.uint8)
    cells[:, :3] = torch.tensor([2, 1, 1], dtype=torch.uint8)
    cells[49, 1] = item
    return cells, aux


def legal(**values: int) -> set[int]:
    """Return the legal actions of ``frame(**values)`` as a set."""
    return set(
        cast(Sequence[int], legal_actions(*frame(**values)).nonzero()[:, 0].tolist()),
    )


@pytest.mark.parametrize("world_seed", [3, 11, 29])
def test_frames_of_played_states_allow_what_the_games_mask_allows(
    world_seed: int,
) -> None:
    with eager(world=tiny_world):
        played = played_frames(world_seed=world_seed, decisions=8)
    got = legal_actions(played.cells, played.aux)
    dark = played.cells[:, 49, 2] == 0
    expected = played.masks.clone()
    expected[dark, 18:20] = True
    assert len(played.masks) == 8
    assert torch.equal(got, expected)


def test_each_craft_agrees_with_the_games_mask_on_both_sides_of_its_cost() -> None:
    changes: Sequence[Mapping[str, object]] = [
        {},
        {"bow": 0},
        *({name: value} for name in _counted() for value in (0, 1, 2, 3, 99)),
        *({tool: k} for tool in ("pickaxe", "sword") for k in range(5)),
        *({"armour": (level,) * 4} for level in (0, 1, 2)),
        *({"armour": worn} for worn in ((0, 2, 2, 2), (2, 2, 2, 1))),
        *({"potions": tuple(int(i == k) for i in range(6))} for k in range(6)),
        {"ruby": 0, "sapphire": 0},
    ]
    cells, aux, masks = _affordable_frames(changes)
    assert torch.equal(legal_actions(cells, aux), masks)


def test_each_player_rule_agrees_with_the_games_mask_at_its_threshold() -> None:
    changes: Sequence[Mapping[str, object]] = [
        *({"player_mana": mana} for mana in (1, 2, 8, 9)),
        {"player_mana": 8, "sword": 1},
        *({"learned_spells": spells} for spells in ((0, 0), (0, 1), (1, 0))),
        {"player_xp": 0},
        *(
            {f"player_{name}": value}
            for name in ("dexterity", "strength", "intelligence")
            for value in (4, 5)
        ),
        *(
            {"player_energy": 7 + 2 * dexterity - below, "player_dexterity": dexterity}
            for dexterity in (1, 5)
            for below in (0, 1)
        ),
        *(
            {"player_health": 8 + strength - below, "player_strength": strength}
            for strength in (1, 5)
            for below in (0, 0.05)
        ),
        {"is_sleeping": 1},
        {"is_resting": 1},
        {"is_sleeping": 1, "is_resting": 1},
    ]
    cells, aux, masks = _affordable_frames(changes)
    assert torch.equal(legal_actions(cells, aux), masks)


def test_ladders_agree_with_the_games_mask_on_every_floor() -> None:
    changes: list[dict[str, object]] = [
        {"player_level": floor, "monsters_killed": killed, "item_map": item}
        for floor in (0, 1, 7, 8)
        for killed in (7, 8)
        for item in ItemType
    ]
    cells, aux, masks = _affordable_frames(changes)
    assert torch.equal(legal_actions(cells, aux), masks)
    assert masks[:, 18].any()
    assert masks[:, 19].any()


def _affordable_frames(
    changes: Sequence[Mapping[str, object]],
) -> tuple[Tensor, Tensor, Tensor]:
    """Return token frames and the game's masks of a rich player under each change."""
    affords: dict[str, object] = {
        **dict.fromkeys(_counted(), 3),
        "pickaxe": 0,
        "sword": 0,
        "bow": 1,
        "armour": (1, 0, 0, 0),
        "potions": (1,) * 6,
    }
    cells = np.zeros((len(changes), CELL_VALUES), dtype=np.uint8)
    aux = np.zeros((len(changes), INVENTORY_OBS_SIZE), dtype=np.int16)
    masks = np.zeros((len(changes), ATN_DIM), dtype=np.uint8)
    with eager(world=tiny_world):
        base, _ = reset_world(3)
        base["light_map"] = 255
        base["player_health"] = 8
        base["player_xp"] = 1
        base["learned_spells"] = 1
        for name, value in affords.items():
            base["inventory"][name][0] = value
        for i, change in enumerate(changes):
            states = base.copy()
            for name, value in change.items():
                fields = states["inventory"] if name in affords else states
                if name == "item_map":
                    fields[name][:, :, MAP_SIZE // 2, MAP_SIZE // 2] = value
                else:
                    fields[name][0] = value
            state = env_state(states, 0)
            assert token_frame_numba(state, cells[i, :], aux[i, :]) == 0
            compute_action_mask_numba(state, masks[i, :])
    return (
        torch.from_numpy(cells).view(-1, 99, 8),
        torch.from_numpy(aux),
        torch.from_numpy(masks).bool(),
    )


def _counted() -> tuple[str, ...]:
    """Return the inventory fields that count items, 0 through 99."""
    return (
        *("wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby", "sapling"),
        *("torches", "arrows", "books"),
    )


def test_aux_values_of_another_schema_are_refused() -> None:
    cells, aux = frame()
    with pytest.raises(ValueError, match="longer"):
        legal_actions(cells, torch.cat([aux, aux[:1]]))


def test_empty_inventory_allows_movement_do_and_noop_only() -> None:
    assert legal(energy=9, health=180) == {0, 1, 2, 3, 4, 5}


def test_sleeping_or_resting_allows_only_noop() -> None:
    assert legal(sleeping=1, wood=5) == {0}
    assert legal(resting=1, wood=5) == {0}


def test_needs_and_health_below_maximum_allow_sleep_and_rest() -> None:
    assert {6, 17} <= legal(energy=8, health=179)
    assert 6 in legal(energy=10, dexterity=2)
    assert 6 not in legal(energy=11, dexterity=2)
    assert 17 not in legal(health=180)
    assert 17 in legal(health=199, strength=2)


def test_crafting_follows_inventory_and_tool_level() -> None:
    assert {8, 11, 14} <= legal(wood=2)
    assert 8 not in legal(wood=1)
    assert {7, 9, 12, 15, 25} <= legal(wood=1, stone=1)
    assert 11 not in legal(wood=1, pickaxe=1)
    iron = legal(wood=1, stone=1, iron=1, coal=1)
    assert {13, 16, 38} <= iron
    assert 38 not in legal(wood=1, coal=1, torches=99)
    assert 22 not in iron
    assert 22 in legal(iron=3, coal=3, armour_0=1, armour_1=2)
    assert 22 not in legal(
        iron=3,
        coal=3,
        armour_0=1,
        armour_1=1,
        armour_2=1,
        armour_3=1,
    )
    assert {20, 21, 23} <= legal(wood=1, diamond=3)
    assert 20 not in legal(wood=1, diamond=2)
    assert 25 not in legal(wood=1, stone=1, arrows=99)


def test_ladders_need_the_item_under_the_player() -> None:
    assert 18 in legal(item=3, floor_clear=1)
    assert 18 not in legal(item=3)
    assert 18 not in legal(item=3, floor_clear=1, floor=8)
    assert 19 in legal(item=4, floor=1)
    assert 19 not in legal(item=4)
    assert 19 not in legal(item=3, floor=1)


def test_dark_player_cell_leaves_ladders_undetermined_and_allowed() -> None:
    cells, aux = frame(floor=1, floor_clear=1)
    cells[49] = 0
    mask = legal_actions(cells, aux)
    assert bool(mask[18])
    assert bool(mask[19])


def test_spells_potions_books_and_attributes() -> None:
    assert {26, 27} <= legal(learned_fireball=1, learned_iceball=1, mana=2)
    assert 26 not in legal(learned_fireball=1, mana=1)
    assert 24 in legal(bow=1, arrows=1)
    assert 24 not in legal(bow=1)
    assert 24 not in legal(arrows=1)
    assert legal(potion_pink=1) - legal() == {32}
    assert 35 in legal(books=1)
    enchant = legal(mana=9, ruby=1, sword=1, bow=1, armour_2=1)
    assert {36, 37, 42} <= enchant
    assert 42 not in legal(mana=9, ruby=1, sword=1, armour_2=1)
    assert 36 not in legal(mana=8, ruby=1, sword=1)
    assert 36 in legal(mana=9, sapphire=1, sword=1)
    assert {39, 40, 41} <= legal(xp=1)
    assert 39 not in legal(xp=1, dexterity=5)
    assert 28 in legal(torches=1)
    assert 10 in legal(sapling=1)


def test_mask_is_rank_agnostic() -> None:
    cells, aux = frame(wood=1)
    batch = legal_actions(cells.expand(2, 3, 99, 8), aux.expand(2, 3, 51))
    assert batch.shape == (2, 3, 43)
    assert torch.equal(batch[1, 2], legal_actions(cells, aux))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
