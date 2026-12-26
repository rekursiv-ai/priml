"""Check episode cutting, padding, summary statistics, and their comparison."""

from typing import cast

import dataclasses

from treekle import from_plain

import pytest
import torch

from priml.baselines.craftax.game.state import Action
from priml.baselines.craftax.world_model.archive import Episode, Receipt
from priml.baselines.craftax.world_model.dream import Rollout
from priml.baselines.craftax.world_model.episodes import (
    DEPARTURE_INVENTORY,
    Episodes,
    archived_episodes,
    compare,
    departures,
    first_episodes,
    summarize,
)
from priml.baselines.craftax.world_model.schema import craftax_schema


def _rollout(done: list[list[bool]]) -> Rollout:
    """Return a rollout whose row ``b`` holds ``10 * b + d`` at frame ``d``."""
    rows, decisions = len(done), len(done[0])
    aux = torch.zeros(rows, decisions + 1, 51, dtype=torch.int16)
    aux[..., 0] = 10 * torch.arange(rows)[:, None] + torch.arange(decisions + 1)
    cells = torch.zeros(rows, decisions + 1, 99, 8, dtype=torch.uint8)
    cells[..., 0, 0] = aux[..., 0]
    flags = torch.tensor(done)
    starts = torch.cat([torch.ones(rows, 1, dtype=torch.bool), flags], dim=1)
    zeros = torch.zeros(rows, decisions)
    return Rollout(
        cells=cells,
        aux=aux,
        starts=starts,
        frame_logp=torch.zeros(rows, decisions + 1, 150),
        invalid=torch.zeros(rows, decisions + 1, 99, dtype=torch.bool),
        action=torch.arange(decisions, dtype=torch.uint8).expand(rows, -1),
        reward=torch.ones(rows, decisions, dtype=torch.int16),
        done=flags,
        action_logp=zeros,
        reward_logp=zeros,
        done_logp=zeros,
    )


def test_first_episodes_cut_each_row_at_its_first_done() -> None:
    done = [[False] * 4, [False, False, True, False], [False, True, False, True]]
    episodes = first_episodes(_rollout(done))
    assert episodes.length.tolist() == [4, 3, 2]
    assert episodes.ended.tolist() == [False, True, True]
    frames = [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]
    assert episodes.aux[..., 0].tolist() == frames
    assert episodes.cells[..., 0, 0].tolist() == frames
    assert episodes.action.shape == episodes.reward.shape == (3, 4)


def _archived(decisions: int) -> Episode:
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    return Episode(
        receipt=Receipt(
            world_seed=1,
            sampling_seed=2,
            initial_state_hash=3,
            arm=0,
            split=1,
        ),
        actions=torch.arange(decisions, dtype=torch.uint8),
        hashes=torch.zeros(1, dtype=torch.int64),
        cells=torch.ones(decisions, 99, 8, dtype=torch.uint8),
        aux=torch.full((decisions, 51), 2, dtype=torch.int16),
        reward=torch.ones(decisions, dtype=torch.int16),
        done=done,
        summary={},
    )


def test_archived_episodes_pad_short_and_cut_long_episodes() -> None:
    episodes = archived_episodes([_archived(3), _archived(6), _archived(4)], horizon=4)
    assert episodes.length.tolist() == [3, 4, 4]
    assert episodes.ended.tolist() == [True, False, True]
    assert episodes.action.tolist()[:2] == [[0, 1, 2, 0], [0, 1, 2, 3]]
    assert episodes.cells.shape == (3, 4, 99, 8)
    assert bool((episodes.aux[1] == 2).all())


def test_one_archived_episode_pads_to_the_horizon() -> None:
    episodes = archived_episodes([_archived(2)], horizon=3)
    assert episodes.length.tolist() == [2]
    assert episodes.reward.tolist() == [[1, 1, 0]]
    assert episodes.cells.shape == (1, 3, 99, 8)


def test_archived_episodes_cut_by_the_stall_cap_never_ended() -> None:
    capped = dataclasses.replace(
        _archived(3),
        done=torch.zeros(3, dtype=torch.bool),
        truncated=True,
    )
    episodes = archived_episodes([_archived(3), capped], horizon=4)
    assert episodes.length.tolist() == [3, 3]
    assert episodes.ended.tolist() == [True, False]


# Episode 0 sees a grass cell and a melee mob, gets reward 1 then dies (-1). Episode 1
# moves every decision, reaches floor 2 at decision 3, and at decision 2 shows health
# above the maximum its strength allows.
def _episodes() -> Episodes:
    """Two episodes over a horizon of 4: one dies at decision 1, one survives."""
    names = [field.name for field in craftax_schema().cell_fields]
    cells = torch.zeros(2, 4, 99, 8, dtype=torch.uint8)
    cells[..., names.index("visibility")] = 1
    cells[..., names.index("block")] = 2
    cells[0, :, 0, names.index("melee")] = 1
    # Episode 1's first cell turns to stone (4) at decision 1 and back at 3.
    cells[1, 1:3, 0, names.index("block")] = 4
    # Episode 1 never sees its last row: unseen cells are all zeros.
    cells[1, :, 90:] = 0
    aux = torch.zeros(2, 4, 51, dtype=torch.int16)
    scalars = craftax_schema().scalar_names
    for name in ("dexterity", "strength", "intelligence"):
        aux[..., scalars.index(name)] = 1
    aux[1, 3, scalars.index("floor")] = 2
    # Health at its maximum is legal; one grid step above it is not.
    aux[1, 1, scalars.index("health")] = 20 * 9
    aux[1, 2, scalars.index("health")] = 20 * 9 + 1
    # Past episode 0's end: a deep floor and impossible health, both ignored.
    aux[0, 3, scalars.index("floor")] = 5
    aux[0, 3, scalars.index("health")] = 999
    return Episodes(
        cells=cells,
        aux=aux,
        action=torch.tensor([[0, 5, 9, 9], [1, 1, 1, 2]], dtype=torch.uint8),
        reward=torch.tensor([[1, -1, 7, 7], [0, 0, 0, 3]], dtype=torch.int16),
        length=torch.tensor([2, 4]),
        ended=torch.tensor([True, False]),
    )


def test_summarize_measures_survival_return_and_floors() -> None:
    summary = summarize(_episodes())
    assert summary["episodes"] == 2
    assert summary["horizon"] == 4
    assert summary["ended"] == 0.5
    assert from_plain(summary["survival"], dict[str, float]) == {"1": 1.0, "2": 0.5}
    assert summary["return_mean"] == pytest.approx((0 + 3) / 2)
    assert summary["rewards_per_1000"] == pytest.approx(1000 * 2 / 6)
    reached = from_plain(summary["floor_reached"], list[float])
    assert reached[:6] == [1.0, 0.5, 0.5, 0.0, 0.0, 0.0]
    occupancy = from_plain(summary["floor_occupancy"], list[float])
    assert occupancy[0] == pytest.approx(5 / 6)
    assert occupancy[2] == pytest.approx(1 / 6)


def test_summarize_measures_actions_board_and_hud() -> None:
    summary = summarize(_episodes())
    actions = from_plain(summary["action_frequency"], list[float])
    assert len(actions) == 43
    assert actions[1] == pytest.approx(3 / 6)
    assert actions[9] == 0.0
    blocks = from_plain(summary["block_frequency"], list[float])
    assert blocks[4] == pytest.approx(2 / (2 * 99 + 4 * 90))
    mobs = from_plain(summary["mobs_per_frame"], dict[str, float])
    assert from_plain(mobs["melee"], float) == pytest.approx(2 / 6)
    assert from_plain(mobs["passive"], float) == 0.0
    assert summary["cell_change_rate"] == pytest.approx(2 / (4 * 99))
    assert summary["invalid_cell_rate"] == 0.0
    assert summary["hud_bound_violation_rate"] == pytest.approx(1 / 6)
    assert from_plain(
        from_plain(summary["aux_mean"], dict[str, float])["floor"],
        float,
    ) == pytest.approx(2 / 6)


def test_summarize_flags_cells_no_observation_holds() -> None:
    episodes = _episodes()
    names = [field.name for field in craftax_schema().cell_fields]
    episodes.cells[0, 0, 0, names.index("passive")] = 1
    assert summarize(episodes)["invalid_cell_rate"] == pytest.approx(1 / (6 * 99))


def test_compare_reports_both_summaries_and_total_variation() -> None:
    same = compare(_episodes(), _episodes())
    assert from_plain(same["distance"], dict[str, float]) == {
        "action_tv": 0.0,
        "block_tv": 0.0,
        "floor_occupancy_tv": 0.0,
    }
    moved = _episodes()
    moved.action.fill_(42)
    distance = from_plain(compare(moved, _episodes())["distance"], dict[str, float])
    assert distance["action_tv"] == pytest.approx(1.0)
    assert set(compare(moved, _episodes())) == {"generated", "real", "distance"}


def test_departures_count_hud_violations_and_floor_changes_without_a_ladder() -> None:
    found = departures(_episodes())
    assert (found["episodes"], found["decisions"]) == (2, 6)
    rates = from_plain(found["hud_violation_rate_by_field"], dict[str, float])
    assert rates == {
        "health": pytest.approx(1 / 6),
        "mana": 0.0,
        "food": 0.0,
        "drink": 0.0,
        "energy": 0.0,
    }
    assert found["episodes_with_violation"] == 0.5
    assert found["first_violation_decision_median"] == 2.0
    assert found["floor_changes_per_1000"] == 250.0
    assert found["floor_change_without_ladder_action_fraction"] == 1.0
    assert (found["floor_jump_gt1"], found["floor_changes"]) == (1, 1)
    reach = from_plain(found["first_reach"], dict[str, dict[str, object]])
    assert reach["5"] == {"fraction": 0.0, "median_decision": None}
    alignment = from_plain(found["ladder_alignment"], dict[str, float])
    assert alignment["ladder_at_t+0"] == 0.0
    assert alignment["descend_actions"] == 0


def test_departures_find_a_descend_followed_by_its_floor() -> None:
    episodes = _episodes()
    episodes.action[1, 2] = 18
    episodes.aux[1, 3, craftax_schema().scalar_names.index("floor")] = 1
    found = departures(episodes)
    assert found["floor_change_without_ladder_action_fraction"] == 0.0
    assert found["floor_jump_gt1"] == 0
    alignment = from_plain(found["ladder_alignment"], dict[str, float])
    assert alignment["ladder_at_t+0"] == 1.0
    assert alignment["ladder_at_t-1"] == 0.0
    assert alignment["descend_actions"] == 1
    assert alignment["descend_followed_by_floor_up"] == 1.0


def test_ladder_alignment_reads_no_decision_outside_the_episode() -> None:
    episodes = _episodes()
    floor = craftax_schema().scalar_names.index("floor")
    episodes.aux[0, 1, floor] = 1
    episodes.action[0, 2] = 18
    episodes.action[1, 0] = 18
    alignment = from_plain(departures(episodes)["ladder_alignment"], dict[str, float])
    assert alignment["ladder_at_t-2"] == 0.5
    assert alignment["ladder_at_t+2"] == 0.0


def test_a_hud_value_breaks_a_rule_only_above_its_attributes_maximum() -> None:
    names = craftax_schema().scalar_names
    episodes = _still(1, 6)
    for name, value in (("dexterity", 2), ("strength", 3), ("intelligence", 4)):
        episodes.aux[..., names.index(name)] = value
    maxima = {
        "health": 20 * (8 + 3),
        "mana": 6 + 3 * 4,
        "food": 7 + 2 * 2,
        "drink": 7 + 2 * 2,
        "energy": 7 + 2 * 2,
    }
    for k, (name, most) in enumerate(maxima.items()):
        episodes.aux[..., names.index(name)] = most
        episodes.aux[0, k + 1, names.index(name)] = most + 1
    found = departures(episodes)
    assert found["hud_violation_rate_by_field"] == {
        name: pytest.approx(1 / 6) for name in maxima
    }
    assert found["first_violation_decision_median"] == 1.0
    assert summarize(episodes)["hud_bound_violation_rate"] == pytest.approx(5 / 6)


def test_a_violation_at_the_first_decision_counts() -> None:
    episodes = _still(1, 3)
    episodes.aux[0, 0, craftax_schema().scalar_names.index("food")] = 99
    found = departures(episodes)
    assert found["episodes_with_violation"] == 1.0
    assert found["first_violation_decision_median"] == 0.0


def test_inventory_changes_count_gains_losses_and_jumps_per_1000_pairs() -> None:
    names = craftax_schema().scalar_names
    episodes = _still(2, 5)
    episodes.aux[0, :, names.index("coal")] = torch.tensor([0, 1, 3, 0, 0]).short()
    episodes.aux[0, :, names.index("xp")] = torch.tensor([0, 1, 3, 3, 1]).short()
    episodes.length[1] = 1
    episodes.aux[1, 1:] = 9
    found = departures(episodes)
    still = {
        "increase_per_1000": 0.0,
        "decrease_per_1000": 0.0,
        "jump_gt1_per_1000": 0.0,
    }
    assert found["inventory"] == dict.fromkeys(DEPARTURE_INVENTORY, still) | {
        "coal": {
            "increase_per_1000": 500.0,
            "decrease_per_1000": 250.0,
            "jump_gt1_per_1000": 500.0,
        },
        "xp": {
            "increase_per_1000": 500.0,
            "decrease_per_1000": 250.0,
            "jump_gt1_per_1000": 500.0,
        },
    }
    assert found["xp_increase_per_1000"] == 500.0


def test_first_reach_takes_each_deep_floors_first_arrival() -> None:
    episodes = _still(3, 6)
    floors = torch.tensor([[4, 4, 4, 4, 4, 5], [4, 5, 7, 8, 8, 8], [5] * 6])
    episodes.aux[..., craftax_schema().scalar_names.index("floor")] = floors.short()
    found = departures(episodes)
    third = pytest.approx(1 / 3)
    assert found["first_reach"] == {
        "5": {"fraction": 1.0, "median_decision": 1.0},
        "6": {"fraction": third, "median_decision": 2.0},
        "7": {"fraction": third, "median_decision": 2.0},
        "8": {"fraction": third, "median_decision": 3.0},
    }
    assert (found["floor_jump_gt1"], found["floor_changes"]) == (1, 4)
    assert found["floor_changes_per_1000"] == pytest.approx(1000 * 4 / 15)
    assert found["floor_change_without_ladder_action_fraction"] == 1.0
    assert summarize(episodes)["floor_reached"] == [1.0] * 6 + [third] * 3


@pytest.mark.parametrize("ladder", [Action.DESCEND, Action.ASCEND])
@pytest.mark.parametrize("shift", [-2, -1, 0, 1, 2])
def test_a_ladder_action_aligns_at_its_offset_from_the_floor_change(
    shift: int,
    ladder: Action,
) -> None:
    episodes = _still(1, 8)
    floor = craftax_schema().scalar_names.index("floor")
    descends = ladder is Action.DESCEND
    episodes.aux[0, 4:, floor] = int(descends)
    episodes.aux[0, :4, floor] = int(not descends)
    episodes.action[0, 3 + shift] = int(ladder)
    found = departures(episodes)
    assert found["ladder_alignment"] == {
        **{f"ladder_at_t{at:+d}": float(at == shift) for at in (-2, -1, 0, 1, 2)},
        "descend_actions": int(descends),
        "descend_followed_by_floor_up": float(descends and shift == 0),
    }
    assert found["floor_change_without_ladder_action_fraction"] == float(shift != 0)


def test_half_the_descends_are_followed_by_a_lower_floor() -> None:
    episodes = _still(1, 6)
    episodes.action[0, [1, 3]] = int(Action.DESCEND)
    episodes.aux[0, 2:, craftax_schema().scalar_names.index("floor")] = 1
    alignment = cast(dict[str, float], departures(episodes)["ladder_alignment"])
    assert alignment["descend_actions"] == 2
    assert alignment["descend_followed_by_floor_up"] == 0.5


@pytest.mark.parametrize("horizon", [3, 5], ids=["at-the-horizon", "padded"])
def test_a_descend_as_the_episode_ends_counts_nowhere(horizon: int) -> None:
    episodes = _still(1, horizon)
    episodes.length[0] = 3
    episodes.action[0, [0, 2]] = int(Action.DESCEND)
    floor = craftax_schema().scalar_names.index("floor")
    episodes.aux[0, 1:3, floor] = 1
    episodes.aux[0, 3:, floor] = 5
    alignment = cast(dict[str, float], departures(episodes)["ladder_alignment"])
    assert alignment["descend_actions"] == 1
    assert alignment["descend_followed_by_floor_up"] == 1.0


def test_summarize_reads_every_mob_class_floor_and_longer_survival() -> None:
    episodes = _still(2, 8)
    names = [field.name for field in craftax_schema().cell_fields]
    episodes.cells[..., names.index("visibility")] = 1
    for count, name in enumerate(("melee", "passive", "ranged"), start=1):
        episodes.cells[0, :, count * 3 : count * 4, names.index(name)] = 2
    episodes.cells[0, 2:, 0, names.index("item")] = 1
    episodes.length[1] = 1
    episodes.aux[..., craftax_schema().scalar_names.index("floor")] = 8
    summary = summarize(episodes)
    assert summary["mobs_per_frame"] == {
        "melee": pytest.approx(1 * 8 / 9),
        "passive": pytest.approx(2 * 8 / 9),
        "ranged": pytest.approx(3 * 8 / 9),
    }
    assert summary["cell_change_rate"] == pytest.approx(1 / (7 * 99))
    assert summary["survival"] == {"1": 0.5, "2": 0.5, "4": 0.5}
    assert summary["floor_reached"] == [1.0] * 9
    assert summary["floor_occupancy"] == [0.0] * 8 + [1.0]
    assert summary["block_frequency"] == [1.0] + [0.0] * 36
    assert summary["return_mean"] == 0.0


def test_the_frequencies_of_a_single_decision_sum_to_one() -> None:
    episodes = _still(1, 2)
    episodes.length[0] = 1
    summary = summarize(episodes)
    assert summary["floor_occupancy"] == [1.0] + [0.0] * 8
    assert summary["action_frequency"] == [1.0] + [0.0] * 42


def _still(rows: int, horizon: int) -> Episodes:
    """Return whole episodes of an empty board and zero values, playing NOOP."""
    return Episodes(
        cells=torch.zeros(rows, horizon, 99, 8, dtype=torch.uint8),
        aux=torch.zeros(rows, horizon, 51, dtype=torch.int16),
        action=torch.zeros(rows, horizon, dtype=torch.uint8),
        reward=torch.zeros(rows, horizon, dtype=torch.int16),
        length=torch.full((rows,), horizon),
        ended=torch.zeros(rows, dtype=torch.bool),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
