"""Check coverage counters, transition signatures, merging, and the report."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import dataclasses
import itertools
import json

from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    read_manifest,
    write_shard,
)
from priml.baselines.craftax.world_model.coverage import (
    Coverage,
    count_shard,
    load_coverage,
    merge,
    report,
    transition_signatures,
)
from priml.baselines.craftax.world_model.index import FLOOR_AUX, EpisodeReader
from priml.baselines.craftax.world_model.index_test import inline_pools
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.snapshots_test import replay_twin


def _episode(
    decisions: int,
    *,
    floors: Sequence[int] | None = None,
    split: int = 0,
    achievements: list[int] | None = None,
) -> Episode:
    aux = torch.zeros(decisions, 51, dtype=torch.int16)
    aux[:, 31] = 1
    if floors is not None:
        aux[:, FLOOR_AUX] = torch.tensor(floors, dtype=torch.int16)
    summary = {"achievements": achievements or []}
    return Episode(
        receipt=Receipt(
            world_seed=0,
            sampling_seed=0,
            initial_state_hash=0,
            arm=0,
            split=split,
        ),
        actions=torch.zeros(decisions, dtype=torch.uint8),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=torch.zeros(decisions, 99, 8, dtype=torch.uint8),
        aux=aux,
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=torch.zeros(decisions, dtype=torch.bool),
        summary=summary,
    )


def test_values_are_counted_per_floor_on_the_training_split() -> None:
    train = _episode(3, floors=[0, 0, 1])
    train.cells[:2, :, 0] = 5
    train.cells[2, :, 0] = 7
    train.cells[0, 4, 3] = 2
    train.cells[1, 4, 6] = 63
    val = _episode(2, split=1)
    val.cells[:, :, 0] = 9
    coverage = count_shard([train, val])
    assert coverage.decisions.tolist() == [2, 1] + [0] * 7
    assert coverage.cells[0, 0, 5] == 2 * 99
    assert coverage.cells[1, 0, 7] == 99
    assert coverage.cells[0, 0, 9] == 0
    assert coverage.cells[0, 3, [0, 2]].tolist() == [2 * 99 - 1, 1]
    assert coverage.cells[0, 6, [0, 63]].tolist() == [2 * 99 - 1, 1]
    assert int(coverage.cells[0, [1, 2, 4, 5, 7], 0].sum()) == 5 * 2 * 99
    assert coverage.aux[0, FLOOR_AUX, 0] == 2
    assert coverage.aux[1, FLOOR_AUX, 1] == 1


def test_reach_counts_episodes_per_split_and_floor() -> None:
    coverage = count_shard(
        [
            _episode(3, floors=[0, 1, 1]),
            _episode(2, floors=[0, 0]),
            _episode(1, floors=[2], split=1),
        ],
    )
    assert coverage.reach[0, :3].tolist() == [2, 1, 0]
    assert coverage.reach[1, :3].tolist() == [0, 0, 1]


def test_achievements_come_from_training_summaries() -> None:
    coverage = count_shard(
        [
            _episode(1, achievements=[0, 5]),
            _episode(1, achievements=[5]),
            _episode(1, split=1, achievements=[6]),
        ],
    )
    assert coverage.achievements[[0, 5, 6]].tolist() == [1, 2, 0]
    assert int(count_shard([_episode(1, achievements=[66])]).achievements[66]) == 1


@pytest.mark.parametrize(
    "summary",
    [
        {},
        {"achievements": None},
        {"achievements": "0,5"},
        {"achievements": {"0": True}},
        {"achievements": [0, "5"]},
        {"achievements": [0, 5.0]},
        {"achievements": [True]},
        {"achievements": [5, 0]},
        {"achievements": [5, 5]},
        {"achievements": [-1]},
        {"achievements": [67]},
    ],
)
@pytest.mark.parametrize("split", [0, 1])
def test_malformed_achievements_fail_closed(
    summary: dict[str, object],
    split: int,
) -> None:
    episode = dataclasses.replace(_episode(1, split=split), summary=summary)
    with pytest.raises(ValueError, match="achievements"):
        count_shard([episode])


def _set_action(e: Episode) -> None:
    e.actions[0] = 3


def _set_facing_block(e: Episode) -> None:
    e.cells[0, 48, 0] = 5


def _set_facing_item(e: Episode) -> None:
    e.cells[0, 48, 1] = 2


def _set_neighbor_mob(e: Episode) -> None:
    e.cells[0, 38, 3] = 2


def _set_inventory_gain(e: Episode) -> None:
    e.aux[1, 0] = 1


def _set_inventory_loss(e: Episode) -> None:
    e.aux[0, 21] = 1


def _set_reward(e: Episode) -> None:
    e.reward[0] = 1


def _set_done(e: Episode) -> None:
    e.done[0] = True


def _set_floor(e: Episode) -> None:
    e.aux[0, FLOOR_AUX] = 1


def _set_other_neighbor_block(e: Episode) -> None:
    e.cells[0, 50, 0] = 5


def _set_far_mob(e: Episode) -> None:
    e.cells[0, 0, 3] = 2


def _set_health(e: Episode) -> None:
    e.aux[1, 22] = 5


@pytest.mark.parametrize(
    "mutate",
    [
        _set_action,
        _set_facing_block,
        _set_facing_item,
        _set_neighbor_mob,
        _set_inventory_gain,
        _set_inventory_loss,
        _set_reward,
        _set_done,
        _set_floor,
    ],
)
def test_each_signature_component_changes_the_signature(
    mutate: Callable[[Episode], None],
) -> None:
    episode = _episode(2)
    base = transition_signatures(episode)[0].clone()
    mutate(episode)
    assert not torch.equal(transition_signatures(episode)[0], base)


@pytest.mark.parametrize(
    "mutate",
    [_set_other_neighbor_block, _set_far_mob, _set_health],
)
def test_signature_ignores_everything_else(mutate: Callable[[Episode], None]) -> None:
    episode = _episode(2)
    base = transition_signatures(episode)[0].clone()
    mutate(episode)
    assert torch.equal(transition_signatures(episode)[0], base)


# Cells beside the player at slot 49 (row 4, column 5 of the 9 x 11 view), in
# the order of the facing flags aux 31-34: left, right, up, down.
_BESIDE = (48, 50, 38, 60)


def _facing(direction: int) -> Episode:
    episode = _episode(2)
    episode.aux[:, 31:35] = 0
    episode.aux[:, 31 + direction] = 1
    return episode


@pytest.mark.parametrize("direction", range(4))
def test_signature_reads_the_cell_the_player_faces(direction: int) -> None:
    base = transition_signatures(_facing(direction))[0]
    for slot in _BESIDE:
        episode = _facing(direction)
        episode.cells[0, slot, 0] = 5
        changed = not torch.equal(transition_signatures(episode)[0], base)
        assert changed == (slot == _BESIDE[direction]), slot


@pytest.mark.parametrize("largest", [1, 255], ids=["smallest", "largest"])
def test_every_combination_of_components_has_a_signature_of_its_own(
    largest: int,
) -> None:
    sizes = [field.size for field in craftax_schema().cell_fields]
    most = torch.tensor([8, 42, 235, 1, 1, *(size - 1 for size in sizes)])
    toggles = torch.cartesian_prod(*[torch.arange(2)] * len(most))
    values = toggles * most.clamp(max=largest)
    floor, action, reward, done, mob, *faced = values.T
    episode = _episode(len(values))
    episode.aux[:, FLOOR_AUX] = floor
    episode.actions[:] = action
    episode.reward[:] = reward - 1
    episode.done[:] = done.bool()
    episode.cells[:, 60, 3] = mob
    episode.cells[:, 48] = torch.stack(faced, dim=1)
    signatures = transition_signatures(episode)
    assert len(signatures.unique(dim=0)) == len(values)
    assert torch.equal(signatures[:, 0] >> 53, floor)


def test_a_signature_tells_the_mob_class_on_each_side_of_the_player() -> None:
    classes = torch.cartesian_prod(*[torch.arange(4)] * 4)
    episode = _episode(len(classes))
    for side, slot in enumerate(_BESIDE):
        for mob, channel in ((1, 3), (2, 4), (3, 5)):
            episode.cells[:, slot, channel] = classes[:, side] == mob
    assert len(transition_signatures(episode).unique(dim=0)) == len(classes)


@pytest.mark.parametrize(("first", "second"), [(3, 4), (3, 5), (4, 5)])
def test_a_signature_names_the_first_of_two_mob_classes_in_a_cell(
    first: int,
    second: int,
) -> None:
    episode = _episode(2)
    episode.cells[:, 50, first] = 1
    episode.cells[0, 50, second] = 1
    alone, both = transition_signatures(episode)
    assert torch.equal(alone, both)


@pytest.mark.parametrize("change", [1, 4])
def test_a_signature_tells_which_way_each_inventory_field_moved(change: int) -> None:
    seen: list[torch.Tensor] = []
    for moves in itertools.product((-1, 0, 1), repeat=3):
        episode = _episode(3)
        episode.aux[0, :3] = 9
        episode.aux[1:, :3] = 5
        episode.aux[2, :3] += change * torch.tensor(moves)
        seen.append(transition_signatures(episode)[1])
    assert len(torch.stack(seen).unique(dim=0)) == 3**3


def test_each_decision_reads_the_cell_it_faces() -> None:
    episode = _episode(4)
    episode.aux[:, 31:35] = torch.eye(4)
    episode.aux[:, 35] = 2
    episode.cells[:, _BESIDE, 0] = torch.tensor([1, 2, 3, 4]).byte()
    assert len(transition_signatures(episode).unique(dim=0)) == 4


def test_a_shards_counters_equal_counting_every_decision_by_hand() -> None:
    episode = _varied(40, seed=8)
    generator = torch.Generator().manual_seed(8)
    episode.cells[..., 3:] = torch.randint(0, 9, (40, 99, 5), generator=generator)
    coverage = count_shard([episode])
    floors = episode.aux[:, FLOOR_AUX].long()
    for floor in range(9):
        here = floors == floor
        assert coverage.decisions[floor] == here.sum()
        for channel in range(8):
            values = episode.cells[here][..., channel].flatten().long()
            expected = values.bincount(minlength=64)
            assert torch.equal(coverage.cells[floor, channel], expected)
        for field in range(51):
            expected = episode.aux[here, field].long().bincount(minlength=261)
            assert torch.equal(coverage.aux[floor, field], expected)
    signatures, counts = transition_signatures(episode).unique(
        dim=0,
        return_counts=True,
    )
    assert torch.equal(coverage.signatures, signatures)
    assert torch.equal(coverage.signature_counts, counts)


def test_last_decision_has_no_inventory_change() -> None:
    episode = _episode(2)
    episode.aux[1, 0] = 1
    assert len(transition_signatures(episode).unique(dim=0)) == 2
    assert transition_signatures(episode).shape == (2, 2)


def _assert_same(left: Coverage, right: Coverage) -> None:
    for name in Coverage.__dataclass_fields__:
        assert torch.equal(
            cast("torch.Tensor", getattr(left, name)),
            cast("torch.Tensor", getattr(right, name)),
        ), name


def _varied(decisions: int, *, seed: int, split: int = 0) -> Episode:
    generator = torch.Generator().manual_seed(seed)
    episode = _episode(
        decisions,
        floors=cast(
            Sequence[int],
            torch.randint(0, 3, (decisions,), generator=generator).tolist(),
        ),
        split=split,
        achievements=[seed],
    )
    episode.actions[:] = torch.randint(0, 4, (decisions,), generator=generator)
    episode.cells[:, 48, 0] = torch.randint(0, 3, (decisions,), generator=generator)
    return episode


def test_merge_equals_counting_the_concatenation() -> None:
    first = [_varied(20, seed=1), _varied(5, seed=2, split=1)]
    second = [_varied(30, seed=3)]
    merged = merge([count_shard(first), count_shard(second)])
    _assert_same(merged, count_shard(first + second))


def _signature_episode(actions: list[int], *, floor: int = 0) -> Episode:
    episode = _episode(len(actions), floors=[floor] * len(actions))
    episode.actions[:] = torch.tensor(actions, dtype=torch.uint8)
    return episode


def _loose(
    parts: list[Coverage],
    *,
    min_train_reach: int = 1,
    min_count: int = 1,
    max_new_rate: float = 2.0,
    increment_decisions: int = 1,
) -> dict[str, object]:
    result = report(
        parts,
        min_train_reach=min_train_reach,
        min_val_reach=0,
        min_count=min_count,
        max_unseen_mass=2.0,
        max_new_rate=max_new_rate,
        increment_decisions=increment_decisions,
    )
    return json_loads(json.dumps(result), dict[str, object])


def _floor(result: dict[str, object], floor: int) -> dict[str, object]:
    return from_plain(result["floors"], list[dict[str, object]])[floor]


def _values(entry: dict[str, object], group: str, field: str) -> list[int]:
    return from_plain(from_plain(entry[group], dict[str, object])[field], list[int])


def test_good_turing_unseen_mass_is_singletons_over_transitions() -> None:
    parts = [count_shard([_signature_episode([1, 1, 2, 3])])]
    floor = _floor(_loose(parts), 0)
    assert floor["transitions"] == 4
    assert floor["signatures"] == 3
    assert floor["singletons"] == 2
    assert floor["unseen_mass"] == 0.5


def test_new_signature_rate_compares_the_last_increment_with_the_rest() -> None:
    parts = [
        count_shard([_signature_episode([1, 2, 2, 2])]),
        count_shard([_signature_episode([1, 3])]),
    ]
    assert _floor(_loose(parts, increment_decisions=2), 0)["new_rate"] == 0.5
    assert _floor(_loose(parts, increment_decisions=10), 0)["new_rate"] is None


def test_report_lists_rare_and_never_observed_values() -> None:
    episode = _signature_episode([0, 0])
    episode.cells[0, 0, 0] = 5
    floor = _floor(_loose([count_shard([episode])], min_count=2), 0)
    assert _values(floor, "rare", "block") == [5]
    assert 1 in _values(floor, "never", "block")
    assert 0 not in _values(floor, "never", "block")
    assert _values(floor, "never", "floor") == list(range(1, 9))


# Read straight from the report: its JSON round trip, which ``_loose`` tests, walks
# every floor's value lists.
def _checks(
    parts: list[Coverage],
    *,
    min_train_reach: int = 1,
    min_count: int = 0,
    max_new_rate: float = 2.0,
) -> dict[str, bool]:
    """Return the loose report's checks and its verdict as ``sufficient``."""
    result = report(
        parts,
        min_train_reach=min_train_reach,
        min_val_reach=0,
        min_count=min_count,
        max_unseen_mass=2.0,
        max_new_rate=max_new_rate,
        increment_decisions=1,
    )
    checks = from_plain(result["checks"], dict[str, bool])
    return {**checks, "sufficient": from_plain(result["sufficient"], bool)}


def test_report_sufficiency_checks() -> None:
    parts = [count_shard([_signature_episode([1, 1, 1, 1], floor=f)]) for f in range(9)]
    assert _checks(parts) == {
        "reach": True,
        "values": True,
        "missing_mass": True,
        "sufficient": True,
    }
    assert _checks(parts, min_train_reach=2) == {
        "reach": False,
        "values": True,
        "missing_mass": True,
        "sufficient": False,
    }
    assert _checks(parts, min_count=5)["values"] is False
    assert _checks(parts, max_new_rate=1.0)["missing_mass"] is False


def test_the_report_passes_a_corpus_that_just_meets_its_default_criteria() -> None:
    parts = _parts_reaching(
        train=5_000,
        val=500,
        signatures=(100, 1),
        achievements=(100, 0),
    )
    result = report(parts, max_new_rate=1.5, increment_decisions=9)
    assert result["checks"] == {"reach": True, "values": True, "missing_mass": True}
    assert result["sufficient"] is True
    assert result["increment_decisions"] == 9
    assert result["reach"] == {"train": [5_000] * 9, "val": [500] * 9}
    assert result["achievements"] == {
        "counts": [100] + [0] * 66,
        "rare": [],
        "never": list(range(1, 67)),
    }
    floors = cast(list[dict[str, object]], result["floors"])
    assert [floor["floor"] for floor in floors] == list(range(9))
    assert {floor["new_rate"] for floor in floors} == {1.0}
    assert {floor["unseen_mass"] for floor in floors} == {1 / 101}


@pytest.mark.parametrize(
    ("train", "val", "signatures", "achievements", "failed"),
    [
        (4_999, 500, (100, 1), (), "reach"),
        (5_000, 499, (100, 1), (), "reach"),
        (5_000, 500, (100, 1), (99,), "values"),
        (5_000, 500, (100, 1), (1,), "values"),
        (5_000, 500, (99, 1), (), "missing_mass"),
    ],
    ids=[
        "training-reach",
        "validation-reach",
        "achievement",
        "achievement-once",
        "unseen-mass",
    ],
)
def test_the_report_fails_a_corpus_just_short_of_a_default_criterion(
    train: int,
    val: int,
    signatures: Sequence[int],
    achievements: Sequence[int],
    failed: str,
) -> None:
    parts = _parts_reaching(
        train=train,
        val=val,
        signatures=signatures,
        achievements=achievements,
    )
    result = report(parts, max_new_rate=1.5, increment_decisions=9)
    checks = cast(dict[str, bool], result["checks"])
    assert {name for name, passed in checks.items() if not passed} == {failed}
    assert result["sufficient"] is False


def test_the_first_floor_alone_can_fail_the_report() -> None:
    old, new = _parts_reaching(train=5_000, val=500, signatures=(100, 1))
    cells = old.cells.clone()
    cells[0, 0, 5] = 1
    surface = old.signatures[:, 0] == 0
    unseen = old.signature_counts.clone()
    unseen[surface] = 1
    for part, failed in (
        (dataclasses.replace(old, cells=cells), "values"),
        (dataclasses.replace(old, signature_counts=unseen), "missing_mass"),
    ):
        result = report([part, new], max_new_rate=1.5, increment_decisions=9)
        checks = cast(dict[str, bool], result["checks"])
        assert {name for name, passed in checks.items() if not passed} == {failed}


def test_new_signatures_on_the_first_floor_alone_fail_the_report() -> None:
    old, new = _parts_reaching(train=5_000, val=500, signatures=(100, 1))
    known = dataclasses.replace(
        old,
        signatures=torch.cat([old.signatures, new.signatures[1:]]),
        signature_counts=torch.cat([old.signature_counts, new.signature_counts[1:]]),
    )
    result = report([known, new], max_new_rate=1.0, increment_decisions=9)
    assert cast(dict[str, bool], result["checks"])["missing_mass"] is False


@pytest.mark.parametrize(("known", "passes"), [(999, False), (1_000, True)])
def test_the_report_needs_new_signatures_below_one_in_a_thousand(
    known: int,
    *,
    passes: bool,
) -> None:
    old, new = _parts_reaching(train=5_000, val=500, signatures=(200, 1))
    increment = dataclasses.replace(
        new,
        decisions=torch.full((9,), known + 1),
        signatures=torch.cat([old.signatures, new.signatures]),
        signature_counts=torch.tensor([known] * 9 + [1] * 9),
    )
    result = report([old, increment], increment_decisions=9)
    assert cast(dict[str, bool], result["checks"])["missing_mass"] is passes


def test_the_report_measures_its_last_hundred_million_decisions_by_default() -> None:
    parts = _parts_reaching(train=5_000, val=500, signatures=(100, 1))
    result = report(parts)
    assert result["increment_decisions"] == 100_000_000
    floors = cast(list[dict[str, object]], result["floors"])
    assert {floor["new_rate"] for floor in floors} == {None}
    assert cast(dict[str, bool], result["checks"])["missing_mass"] is False


def test_an_unvisited_floor_has_no_mass_and_lists_no_values() -> None:
    old = [_signature_episode([1, 1]), _signature_episode([1], floor=1)]
    new = [_signature_episode([1, 2]), _signature_episode([1], floor=1)]
    parts = [count_shard(old), count_shard(new)]
    result = _loose(parts)
    assert [_floor(result, floor)["new_rate"] for floor in range(2)] == [0.5, 0.0]
    empty = _floor(result, 8)
    assert empty == {
        "floor": 8,
        "transitions": 0,
        "signatures": 0,
        "singletons": 0,
        "unseen_mass": None,
        "new_rate": 0.0,
        "rare": {},
        "never": {},
    }
    assert _checks(parts)["missing_mass"] is True


def test_a_shard_without_training_episodes_counts_only_reach() -> None:
    coverage = count_shard([_episode(2, split=1, floors=[0, 3])])
    assert coverage.reach[1].tolist() == [1, 0, 0, 1, 0, 0, 0, 0, 0]
    assert coverage.signatures.shape == (0, 2)
    counters = coverage.decisions, coverage.cells, coverage.aux, coverage.achievements
    assert not any(counter.any() for counter in counters)


def test_load_coverage_builds_once_then_reads_the_cache(tmp_path: Path) -> None:
    shards = tmp_path / "w0"
    shards.mkdir()
    line = write_shard(shards, index=0, episodes=[_varied(9, seed=4)], provenance={})
    cache = tmp_path / "cache"
    built = load_coverage(shards, line, coverage_dir=cache)
    for path in shards.glob("shard-*"):
        path.unlink()
    _assert_same(load_coverage(shards, line, coverage_dir=cache), built)


def test_republished_summaries_miss_the_coverage_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    for achievement in (1, 2):
        directory = tmp_path / f"achievement{achievement}"
        directory.mkdir()
        episodes = [_episode(3, achievements=[achievement])]
        line = write_shard(directory, index=0, episodes=episodes, provenance={})
        coverage = load_coverage(directory, line, coverage_dir=cache, workers=1)
        assert coverage.achievements.nonzero()[:, 0].tolist() == [achievement]


def test_load_coverage_defaults_to_the_measured_fastest_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = count_shard([_episode(2)])
    selected: list[int] = []

    def chunks(
        directory: Path,
        line: ManifestLine,
        function: Callable[[list[Episode]], Coverage],
        *,
        workers: int,
        chunk_decisions: int,
        read: EpisodeReader,
    ) -> list[Coverage]:
        del directory, line, function, chunk_decisions, read
        selected.append(workers)
        return [expected]

    monkeypatch.setattr(
        "priml.baselines.craftax.world_model.coverage.map_chunks",
        chunks,
    )
    line = ManifestLine(
        shard="shard-000000",
        episodes=1,
        decisions=2,
        sha256={"bin": "a" * 64, "frames": "b" * 64, "meta": "c" * 64},
        provenance={},
    )

    actual = load_coverage(tmp_path, line, coverage_dir=tmp_path / "cache")

    assert selected == [4]
    _assert_same(actual, expected)


def test_chunked_coverage_equals_counting_the_whole_shard(tmp_path: Path) -> None:
    episodes = [_varied(9, seed=4), _varied(6, seed=5, split=1), _varied(7, seed=6)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={})
    chunked = load_coverage(
        tmp_path,
        line,
        coverage_dir=tmp_path / "cache",
        workers=1,
        chunk_decisions=1,
    )
    _assert_same(chunked, count_shard(episodes))


def test_a_replay_shard_counts_as_its_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episodes = [_varied(9, seed=4), _varied(6, seed=5, split=1), _varied(7, seed=6)]
    name = "train/arm0/w0"
    (tmp_path / "frames" / name).mkdir(parents=True)
    write_shard(tmp_path / "frames" / name, index=0, episodes=episodes, provenance={})
    replay_twin(tmp_path / "frames", tmp_path / "replay", monkeypatch)
    directory = tmp_path / "replay" / name
    (line,) = read_manifest(directory)
    coverage = load_coverage(
        directory,
        line,
        coverage_dir=tmp_path / "cache",
        workers=1,
        chunk_decisions=1,
    )
    _assert_same(coverage, count_shard(episodes))


def test_coverage_in_a_process_pool_equals_counting_the_whole_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = inline_pools(monkeypatch)
    episodes = [_varied(9, seed=4), _varied(6, seed=5, split=1), _varied(7, seed=6)]
    line = write_shard(tmp_path, index=0, episodes=episodes, provenance={})
    pooled = load_coverage(
        tmp_path,
        line,
        coverage_dir=tmp_path / "cache",
        workers=2,
        chunk_decisions=1,
    )
    assert [workers for workers, _, _ in built] == [2]
    _assert_same(pooled, count_shard(episodes))


def _parts_reaching(
    *,
    train: int,
    val: int,
    signatures: Sequence[int],
    achievements: Sequence[int] = (),
) -> list[Coverage]:
    """Return an old and a new shard that visited every floor, nothing on it rare."""
    empty = count_shard([])
    unlocked = empty.achievements.clone()
    unlocked[: len(achievements)] = torch.tensor(achievements, dtype=torch.int64)
    words = torch.tensor(
        [(floor << 53, s) for floor in range(9) for s in range(len(signatures))],
    )
    counts = torch.tensor(list(signatures) * 9)
    fresh = words[:, 1] == len(signatures) - 1
    return [
        dataclasses.replace(
            empty,
            decisions=torch.full((9,), sum(signatures[:-1])),
            cells=torch.full_like(empty.cells, 100),
            aux=torch.full_like(empty.aux, 100),
            achievements=unlocked,
            reach=torch.tensor([[train] * 9, [val] * 9]),
            signatures=words[~fresh],
            signature_counts=counts[~fresh],
        ),
        dataclasses.replace(
            empty,
            decisions=torch.full((9,), 1),
            signatures=words[fresh],
            signature_counts=counts[fresh],
        ),
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
