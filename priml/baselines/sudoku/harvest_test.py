from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final, override

import hashlib

from torch import Tensor
from torch._inductor import config as inductor_config
from treekle import json_loads

import numpy as np
import pytest
import torch

from priml.baselines.sudoku import harvest
from priml.baselines.sudoku.harvest import (
    Harvest,
    _exhaustive_pin_trace,
    _PinTrace,
    fixed_hps_node_count,
    make_random_unstuck_starts,
    rows_per_view,
    select_harvest_views,
    write_npz,
)
from priml.baselines.sudoku.rollout import LearnedCheckpointRollout
from priml.baselines.sudoku.runner import open_npz
from priml.baselines.sudoku.testing import Harness, write_dataset
from priml.data.arrays import load_array
from priml.testing.bfb import host_agnostic_numerics


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_harvest_plan_helpers_count_select_and_corrupt() -> None:
    grid = torch.arange(2 * 81).reshape(2, 81) % 9 + 2
    assert fixed_hps_node_count(depth=2, candidates=3, cell_attempts=2) == 24
    assert (
        rows_per_view(
            search_depth=2,
            search_candidates=3,
            search_cell_attempts=2,
            random_corruption_strengths=(2, 4),
            random_starts_per_strength=2,
        )
        == 29
    )
    assert fixed_hps_node_count(depth=1, candidates=1, cell_attempts=1) == 1
    for depth, candidates, cell_attempts in ((0, 2, 2), (2, 0, 2), (2, 2, 0)):
        with pytest.raises(
            ValueError,
            match=r"^fixed HPS dimensions must all be positive\.$",
        ):
            fixed_hps_node_count(
                depth=depth,
                candidates=candidates,
                cell_attempts=cell_attempts,
            )
    with pytest.raises(ValueError, match="nonempty"):
        rows_per_view(
            search_depth=2,
            search_candidates=2,
            search_cell_attempts=2,
            random_corruption_strengths=(),
            random_starts_per_strength=2,
        )
    selected = select_harvest_views(
        torch.tensor([0, 2, 4, 6]),
        group_count=2,
        views_per_group=2,
        seed=3,
    )
    assert selected.flat_view_id.shape == (4,)
    originals = grid[:2].clone()
    originals[:, :4] = 1
    starts = make_random_unstuck_starts(
        originals,
        grid[:2],
        base_group_ids=torch.tensor([0, 2]),
        view_ids=torch.tensor([1, 0]),
        seed=4,
        corruption_strengths=(2,),
        starts_per_strength=2,
    )
    assert starts.current_state.shape == (4, 81)
    assert torch.equal(
        starts.current_state[:, 4:],
        grid[:2, 4:].repeat_interleave(2, dim=0),
    )
    with pytest.raises(ValueError, match="no blank"):
        make_random_unstuck_starts(
            torch.full((2, 81), 2),
            grid[:2],
            base_group_ids=torch.tensor([0, 1]),
            view_ids=torch.tensor([0, 0]),
            seed=0,
            corruption_strengths=(2,),
            starts_per_strength=2,
        )


def test_view_selection_follows_the_documented_draws() -> None:
    """Group ``g`` keeps the head of one permutation seeded ``seed + g * 1_000_003``."""
    sizes = (5, 4, 6)
    selected = select_harvest_views(
        torch.tensor([0, 5, 9, 15]),
        group_count=2,
        views_per_group=3,
        seed=7,
    )
    views = [
        torch.randperm(
            size,
            generator=torch.Generator().manual_seed(7 + group * 1_000_003),
        )[:3]
        for group, size in enumerate(sizes[:2])
    ]
    assert torch.equal(selected.view_id, torch.cat(views))
    assert torch.equal(selected.flat_view_id, torch.cat([views[0], 5 + views[1]]))
    assert selected.base_group_id.tolist() == [0, 0, 0, 1, 1, 1]
    assert {
        field.dtype
        for field in (selected.view_id, selected.flat_view_id, selected.base_group_id)
    } == {torch.int64}


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int64])
def test_unstuck_starts_redraw_blank_cells_of_the_clamped_root(
    dtype: torch.dtype,
) -> None:
    originals = torch.tensor([[1, 4, 1, 1, 9], [1, 1, 1, 3, 1]], dtype=dtype)
    roots = torch.tensor([[0, 7, 10, 2, 5], [6, 1, 10, 8, 3]], dtype=dtype)
    starts = make_random_unstuck_starts(
        originals,
        roots,
        base_group_ids=torch.tensor([2, 5]),
        view_ids=torch.tensor([3, 1]),
        seed=11,
        corruption_strengths=(2, 9),
        starts_per_strength=2,
    )
    assert starts.puzzle_rows.tolist() == [0] * 4 + [1] * 4
    assert starts.start_index.tolist() == [0, 1, 2, 3] * 2
    assert starts.corruption_strength.tolist() == [2, 2, 9, 9] * 2
    assert starts.start_seed.tolist() == [
        11 + group * 10_000_019 + view * 10_007 + start
        for group, view in ((2, 3), (5, 1))
        for start in range(4)
    ]
    assert starts.current_state.dtype == dtype
    clamped = torch.where(originals == 1, roots, originals)[starts.puzzle_rows]
    redrawn = starts.current_state != clamped
    assert redrawn.sum(dim=-1).tolist() == [2, 2, 3, 3, 2, 2, 4, 4]
    assert not redrawn[originals[starts.puzzle_rows] != 1].any()
    assert starts.current_state[redrawn].aminmax() == (2, 10)


def test_harvest_plan_helpers_reject_malformed_plans() -> None:
    bounds = torch.tensor([0, 2, 3])
    select = partial(select_harvest_views, group_count=2, views_per_group=1, seed=0)
    for malformed in (torch.tensor([0]), torch.tensor([[0, 2], [2, 3]])):
        with pytest.raises(ValueError, match="nonempty boundary vector"):
            select(malformed)
    for overrides in ({"views_per_group": 0}, {"seed": -1}):
        with pytest.raises(ValueError, match="views_per_group must be positive"):
            select(bounds, **overrides)
    for group_count in (0, 3):
        with pytest.raises(ValueError, match=r"must lie in \[1, 2\]"):
            select(bounds, group_count=group_count)
    with pytest.raises(ValueError, match="base group 1 has 1 views"):
        select(bounds, views_per_group=2)
    assert select(torch.tensor([0, 2]), group_count=1).base_group_id.tolist() == [0]
    with pytest.raises(ValueError, match="nonempty"):
        rows_per_view(
            search_depth=2,
            search_candidates=2,
            search_cell_attempts=2,
            random_corruption_strengths=(1,),
            random_starts_per_strength=0,
        )


def test_unstuck_starts_reject_a_malformed_plan() -> None:
    grid = torch.ones(2, 3, dtype=torch.int64)
    ids = torch.tensor([0, 1])
    starts = partial(
        make_random_unstuck_starts,
        base_group_ids=ids,
        seed=0,
        corruption_strengths=(1,),
        starts_per_strength=1,
    )
    with pytest.raises(ValueError, match="aligned grids"):
        starts(grid, grid[:1], view_ids=ids)
    with pytest.raises(ValueError, match="aligned grids"):
        starts(grid[0], grid[0], view_ids=ids)
    with pytest.raises(ValueError, match="align with puzzle rows"):
        starts(grid, grid, view_ids=ids[:1])
    with pytest.raises(ValueError, match="align with puzzle rows"):
        starts(grid, grid, view_ids=ids, base_group_ids=ids[:1])
    with pytest.raises(ValueError, match="count positive"):
        starts(grid, grid, view_ids=ids, starts_per_strength=0)
    with pytest.raises(ValueError, match="count positive"):
        starts(grid, grid, view_ids=ids, seed=-1)
    with pytest.raises(ValueError, match="positive and nonempty"):
        starts(grid, grid, view_ids=ids, corruption_strengths=())
    with pytest.raises(ValueError, match="positive and nonempty"):
        starts(grid, grid, view_ids=ids, corruption_strengths=(0,))


_GRID: Final = 4
"""Cells of the toy board the pin-trace tests search."""

_VOCAB: Final = 11
"""Token vocabulary: pad, blank, and the nine digits."""


def _uniform_rollout(boards: Tensor, rows: Tensor) -> LearnedCheckpointRollout:
    """Return uniform logits, so pins go to the first blank cell, digits 2 then 3."""
    del rows
    n = boards.shape[0]
    return LearnedCheckpointRollout(
        logits=torch.zeros(n, _GRID, _VOCAB),
        q_scores=torch.zeros(n, 1),
        predictions=boards.unsqueeze(1),
    )


def _pin_trace(*, budget: int = 6, checkpoint_count: int = 1) -> _PinTrace:
    return _exhaustive_pin_trace(
        _uniform_rollout,
        media=torch.ones(3, _GRID, dtype=torch.int64),
        base_logits=torch.zeros(3, _GRID, _VOCAB),
        active=torch.ones(3, dtype=torch.bool),
        depth=2,
        candidates=2,
        cell_attempts=1,
        budget=budget,
        max_rows=5,
        checkpoint_count=checkpoint_count,
    )


def test_pin_trace_expands_every_node_within_budget() -> None:
    """Depth 2, two branches: 2 level-one then 4 level-two nodes per puzzle."""
    trace = _pin_trace()
    assert (
        trace.puzzle_rows.tolist() == [0, 0, 1, 1, 2, 2] + [0] * 4 + [1] * 4 + [2] * 4
    )
    assert trace.node_index.tolist() == [0, 1] * 3 + [2, 3, 4, 5] * 3
    assert trace.boards[6:10, :2].tolist() == [[2, 2], [2, 3], [3, 2], [3, 3]]
    assert trace.boards[:, 2:].eq(1).all()


def test_pin_trace_stops_where_the_budget_ends() -> None:
    """Budget 3 holds level one but not level two; budget 1 holds nothing."""
    assert _pin_trace(budget=3).node_index.tolist() == [0, 1] * 3
    empty = _pin_trace(budget=1)
    assert empty.puzzle_rows.shape == (0,)
    assert empty.boards.shape == (0, _GRID)
    assert empty.predictions.shape == (0, 1, _GRID)


def test_pin_trace_types_its_fields_whether_or_not_a_node_fits() -> None:
    """Budget 1 fits no node, 6 the whole tree; int32 boards stay int32."""
    for budget, rows in ((1, 0), (6, 18)):
        trace = _exhaustive_pin_trace(
            _uniform_rollout,
            media=torch.ones(3, _GRID, dtype=torch.int32),
            base_logits=torch.zeros(3, _GRID, _VOCAB),
            active=torch.ones(3, dtype=torch.bool),
            depth=2,
            candidates=2,
            cell_attempts=1,
            budget=budget,
            max_rows=5,
            checkpoint_count=1,
        )
        assert [
            (field.dtype, tuple(field.shape))
            for field in (
                trace.puzzle_rows,
                trace.node_index,
                trace.boards,
                trace.q_scores,
                trace.predictions,
            )
        ] == [
            (torch.int64, (rows,)),
            (torch.int64, (rows,)),
            (torch.int32, (rows, _GRID)),
            (torch.float32, (rows, 1)),
            (torch.int64, (rows, 1, _GRID)),
        ]


def test_pin_trace_rejects_a_rollout_with_the_wrong_checkpoint_count() -> None:
    with pytest.raises(ValueError, match="checkpoint_count"):
        _pin_trace(checkpoint_count=2)


class _FixedShardHarvest(Harvest):
    """A harvest whose every shard is one fixed array set; no model is built."""

    def __init__(
        self,
        tmp_path: Path,
        shard: dict[str, np.ndarray],
        *,
        group_count: int = 3,
        views_per_group: int = 1,
    ) -> None:
        self.config = Harvest.Config(
            group_count=group_count,
            views_per_group=views_per_group,
        )
        self.run_dir = tmp_path / "harvest"
        self.checkpoint_path = tmp_path / "source.pt"
        self._rows_per_view = 2
        self._selected = select_harvest_views(
            torch.arange(group_count + 1) * views_per_group,
            group_count=group_count,
            views_per_group=views_per_group,
            seed=0,
        )
        self._shard = shard

    @override
    def _shard_arrays(
        self,
        *,
        flat_ids: Tensor,
        group_ids: Tensor,
        view_ids: Tensor,
        first_group: int,
    ) -> dict[str, np.ndarray]:
        del flat_ids, group_ids, view_ids, first_group
        return self._shard


def _shard(*, solved: bool) -> dict[str, np.ndarray]:
    return {
        "original": np.ones((2, _GRID), dtype=np.uint8),
        "exact_solved": np.array([solved, False]),
        "q_halt": np.array([[1.0], [-1.0]], dtype=np.float32),
        "source_kind": np.array([0, 2], dtype=np.uint8),
    }


def test_harvest_writes_a_shard_per_eight_groups_and_sums_them(tmp_path: Path) -> None:
    shard = _shard(solved=True)
    shard["q_halt"] = np.array([[-1.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    out = _FixedShardHarvest(tmp_path, shard, group_count=9, views_per_group=2).run()
    digest = hashlib.sha256((out / "shard-00000.npz").read_bytes()).hexdigest()
    assert json_loads((out / "manifest.json").read_text(), dict[str, object]) == {
        "schema_version": 1,
        "source_checkpoint": str(tmp_path / "source.pt"),
        "checkpoints": [1, 2, 4, 8, 16, 24, 32],
        "group_count": 9,
        "views_per_group": 2,
        "groups_per_shard": 8,
        "rows_per_view": 2,
        "seed": 0,
        "row_count": 4,
        "shard_count": 2,
        "solved_count": 2,
        "high_q_wrong_count": 2,
        "source_counts": {"0": 2, "2": 2},
        "replay_semantics": {
            "0": "input=original; initial_feedback=original",
            "1": "input=current_state; initial_feedback=current_state",
            "2": "input=original; initial_feedback=current_state",
        },
        "shards": [
            {"file": "shard-00000.npz", "rows": 2, "sha256": digest},
            {"file": "shard-00001.npz", "rows": 2, "sha256": digest},
        ],
    }


def test_harvest_resumes_only_onto_a_matching_shard(tmp_path: Path) -> None:
    out = _FixedShardHarvest(tmp_path, _shard(solved=True)).run()
    manifest = out / "manifest.json"
    first = json_loads(manifest.read_text(), dict[str, object])
    assert first["row_count"] == 2
    assert first["solved_count"] == 1
    assert first["high_q_wrong_count"] == 0
    assert first["source_counts"] == {"0": 1, "2": 1}
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _FixedShardHarvest(tmp_path, _shard(solved=True)).run()
    manifest.unlink()
    _FixedShardHarvest(tmp_path, _shard(solved=True)).run()
    assert json_loads(manifest.read_text(), dict[str, object]) == first
    manifest.unlink()
    fewer = _shard(solved=True)
    del fewer["original"]
    for other in (_shard(solved=False), fewer):
        with pytest.raises(ValueError, match="does not match the deterministic"):
            _FixedShardHarvest(tmp_path, other).run()


def test_harvested_rows_keep_their_views_whatever_the_rollout_batch(
    tmp_path: Path,
) -> None:
    config = _generator_config(tmp_path)
    rows = _harvested_rows(config)
    assert rows["candidate_index"].tolist() == [*range(7)] * 4
    assert rows["source_kind"].tolist() == [0, 1, 1, 2, 2, 2, 2] * 4
    assert rows["corruption_strength"].tolist() == [0, 0, 0, 1, 1, 3, 3] * 4
    assert rows["base_group_id"].tolist() == [0] * 14 + [1] * 14
    inputs = load_array(tmp_path / "data/train/all__inputs.npy", np.uint8)
    assert np.array_equal(rows["original"], inputs[rows["flat_view_id"]])
    assert rows["q_halt"].shape == (28, 2)
    assert rows["checkpoints"].tolist() == [1, 2]

    chunked = _harvested_rows(config.update(search_max_rows=3, run_dir="/chunked"))
    assert chunked.keys() == rows.keys()
    for name in rows.keys() - {"q_halt"}:
        assert np.array_equal(chunked[name], rows[name]), name
    np.testing.assert_allclose(chunked["q_halt"], rows["q_halt"], rtol=1e-5)


def test_each_shard_numbers_its_groups_from_zero(tmp_path: Path) -> None:
    config = _generator_config(tmp_path)
    config.group_count, config.views_per_group = 9, 1
    np.save(tmp_path / "data/train/all__group_indices.npy", np.arange(10))
    with open_npz(config.make().run() / "shard-00001.npz") as shard:
        assert shard["base_group_id"].tolist() == [0] * 7
        assert shard["flat_view_id"].tolist() == [8] * 7


def test_an_object_array_is_refused_before_the_shard_appears(tmp_path: Path) -> None:
    path = tmp_path / "shard.npz"
    with pytest.raises(ValueError, match="allow_pickle=False"):
        write_npz(path, {"rows": np.array([None, None])})
    assert not path.exists()


def test_a_harvested_row_is_solved_when_its_candidate_is_the_solution(
    tmp_path: Path,
) -> None:
    config = _generator_config(tmp_path)
    rows = _harvested_rows(config)
    path = tmp_path / "data/train/all__labels.npy"
    labels = load_array(path, np.uint8)
    labels[rows["flat_view_id"][0]] = rows["candidate"][0]
    np.save(path, labels)
    rescored = _harvested_rows(config.update(run_dir="/rescored"))
    candidates = torch.from_numpy(rows["candidate"])
    solutions = torch.from_numpy(labels[rows["flat_view_id"]])
    solved = (candidates == solutions).all(dim=-1)
    assert bool(solved[0])
    assert torch.equal(torch.from_numpy(rescored["exact_solved"]), solved)


@pytest.mark.parametrize("dtype", [None, torch.float16])
def test_harvest_rolls_out_under_its_autocast(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dtype: torch.dtype | None,
) -> None:
    monkeypatch.setattr(
        harvest,
        "learned_checkpoint_rollout_rows",
        partial(_require_autocast, dtype),
    )
    config = _generator_config(tmp_path)
    config.dtype_autocast = dtype
    with pytest.raises(_RolloutReachedError):
        config.make().run()


@pytest.mark.parametrize("emulate", [True, False])
def test_building_a_harvest_sets_inductors_cast_flag(
    tmp_path: Path,
    emulate: bool,
) -> None:
    config = _generator_config(tmp_path)
    config.emulate_precision_casts = emulate
    with inductor_config.patch(emulate_precision_casts=not emulate):
        config.make()
        assert inductor_config.emulate_precision_casts is emulate


def test_a_harvest_freezes_its_generator_and_resolves_its_paths(tmp_path: Path) -> None:
    config = _generator_config(tmp_path)
    job = config.make()
    assert not job.model.training
    assert not any(p.requires_grad for p in job.model.parameters())
    assert job.run_dir == tmp_path / "runs/harvest/harvest"
    literal = tmp_path / "elsewhere.pt"
    job.checkpoint_path.rename(literal)
    config.harvest_source_checkpoint = literal
    assert config.make().checkpoint_path == literal


def _generator_config(tmp_path: Path) -> Harvest.Config:
    """Return a two-group, two-view harvest over the stored tiny generator."""
    stored = Harness(tmp_path, train=False)
    write_dataset(stored.data)
    return Harvest.Config(
        harvest_source_checkpoint=stored.generator("gen_a", seed=0),
        model=stored.model(),
        base_dir=tmp_path,
        working_dir="/data",
        group_count=2,
        max_act_steps=2,
        checkpoints=(1, 2),
        search_depth=1,
        search_candidates=2,
        search_cell_attempts=1,
        search_budget=2,
        random_corruption_strengths=(1, 3),
        random_starts_per_strength=2,
        dtype_autocast=None,
        device="cpu",
    )


def _harvested_rows(config: Harvest.Config) -> dict[str, np.ndarray]:
    """Run ``config`` and return its one shard's arrays."""
    with open_npz(config.make().run() / "shard-00000.npz") as shard:
        return {name: np.array(shard[name]) for name in shard.files}


def _require_autocast(
    dtype: torch.dtype | None,
    *args: object,
    **kwargs: object,
) -> None:
    del args, kwargs
    assert torch.is_autocast_enabled("cpu") is (dtype is not None)
    assert dtype is None or torch.get_autocast_dtype("cpu") is dtype
    assert not torch.is_autocast_cache_enabled()
    raise _RolloutReachedError


class _RolloutReachedError(Exception):
    """Raised by a stub rollout, so a test stops once the harvest reaches it."""


def test_harvest_publishes_the_corpus_training_froze(tmp_path: Path) -> None:
    """A real rollout from the stored generator writes the stored shard, byte for byte.

    The pipeline goldens harvest end to end; this pins the harvest alone, on
    the generator the evaluation goldens share, against the shard it froze.
    """
    stored = Harness(tmp_path, train=False)
    write_dataset(stored.data)
    source = stored.generator("gen_a", seed=0)
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(0)
        live = Harness(tmp_path / "live", train=True)
        live.scratch = tmp_path
        harvested = live.harvest(source)
    frozen = Harness(tmp_path / "frozen", train=False)
    write_dataset(frozen.data)
    expected = frozen.harvest(source)
    shard = "shard-00000.npz"
    assert (harvested / shard).read_bytes() == (expected / shard).read_bytes()
    manifest = json_loads((harvested / "manifest.json").read_text(), dict[str, object])
    assert manifest["row_count"] == 3 * rows_per_view(
        search_depth=1,
        search_candidates=2,
        search_cell_attempts=1,
        random_corruption_strengths=(1,),
        random_starts_per_strength=1,
    )


def _short_trace(
    rollout: Callable[[Tensor, Tensor], LearnedCheckpointRollout],
    *,
    media: Tensor,
    base_logits: Tensor,
    active: Tensor,
    depth: int,
    candidates: int,
    cell_attempts: int,
    budget: int,
    max_rows: int,
    checkpoint_count: int,
) -> _PinTrace:
    """Stand in for the HPS census, dropping its last node: one row short a view."""
    trace = _exhaustive_pin_trace(
        rollout,
        media=media,
        base_logits=base_logits,
        active=active,
        depth=depth,
        candidates=candidates,
        cell_attempts=cell_attempts,
        budget=budget,
        max_rows=max_rows,
        checkpoint_count=checkpoint_count,
    )
    return _PinTrace(
        puzzle_rows=trace.puzzle_rows[:-1],
        node_index=trace.node_index[:-1],
        boards=trace.boards[:-1],
        q_scores=trace.q_scores[:-1],
        predictions=trace.predictions[:-1],
    )


def test_harvest_refuses_a_census_short_of_rows_per_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored = Harness(tmp_path, train=False)
    write_dataset(stored.data)
    source = stored.generator("gen_a", seed=0)
    monkeypatch.setattr(harvest, "_exhaustive_pin_trace", _short_trace)
    live = Harness(tmp_path / "live", train=True)
    live.scratch = tmp_path
    with pytest.raises(ValueError, match="exactly rows_per_view rows"):
        live.harvest(source)


def test_harvest_needs_a_source_checkpoint() -> None:
    with pytest.raises(ValueError, match="checkpoint"):
        Harvest.Config().make()


def test_harvest_rejects_an_invalid_plan_before_loading() -> None:
    plans: tuple[tuple[dict[str, object], str], ...] = (
        ({"group_count": 0}, "group_count"),
        ({"views_per_group": 0}, "group_count"),
        ({"seed": -1}, "group_count"),
        ({"search_max_rows": 0}, "search_max_rows"),
        ({"checkpoints": ()}, "strictly increasing"),
        ({"checkpoints": (2, 1)}, "strictly increasing"),
        ({"checkpoints": (0, 1)}, "strictly increasing"),
        ({"checkpoints": (1, 33)}, "strictly increasing"),
        ({"search_budget": 1}, "cannot exhaust"),
        ({"search_budget": 2 * (5 + 5**2) - 1}, "cannot exhaust 60"),
        ({"random_corruption_strengths": ()}, "random-start"),
    )
    for overrides, message in plans:
        cfg = Harvest.Config()
        cfg.harvest_source_checkpoint = "/runs/source.pt"
        for name, value in overrides.items():
            setattr(cfg, name, value)
        with pytest.raises(ValueError, match=message):
            cfg.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
