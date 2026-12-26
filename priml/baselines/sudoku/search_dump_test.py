from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch

from priml.baselines.sudoku.search import SearchResult
from priml.baselines.sudoku.search_dump import (
    learned_hps_output_width,
    pack_search_rows,
    solution_visited_flags,
    summarize_search,
    write_member_dump,
)


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.lib.npyio import NpzFile


def _result(preds: torch.Tensor, **visited: list[torch.Tensor]) -> SearchResult:
    return SearchResult(
        accepted=torch.tensor([True, False]),
        root_predictions=preds,
        final_predictions=preds,
        scores=torch.tensor([2.0, -1.0]),
        root_scores=torch.tensor([2.0, -1.0]),
        nodes=torch.tensor([0, 3]),
        depth=torch.tensor([0, -1]),
        scored=torch.tensor([True, True]),
        visited_predictions=visited.get("predictions", []),
        visited_puzzles=visited.get("puzzles", []),
    )


def test_packed_rows_round_trip_through_a_member_dump(tmp_path: Path) -> None:
    media = torch.full((2, 81), 1, dtype=torch.long)
    media[:, 0] = 2
    preds = torch.full((2, 81), 2, dtype=torch.long)
    rows = pack_search_rows(_result(preds))
    assert rows.shape == (2, learned_hps_output_width(81))
    assert rows[:, :7].tolist() == [
        [2.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 3.0, -1.0, 4.0, 0.0, 0.0],
    ]
    path = tmp_path / "member.npz"
    write_member_dump(path, rows, media=media, label=preds)
    with cast("NpzFile", np.load(path)) as dump:
        assert dump["rows"].dtype == np.float32
        assert np.array_equal(dump["rows"], rows.numpy())
        assert dump["media"].dtype == dump["label"].dtype == np.uint8
        assert np.array_equal(dump["label"], preds.numpy())
    assert summarize_search(rows, preds)["accepted"] == 1.0
    with pytest.raises(ValueError, match="packed width 168"):
        write_member_dump(tmp_path / "bad.npz", rows[:, :-1], media=media)


def test_dump_and_summary_guards_reject_misaligned_rows(tmp_path: Path) -> None:
    width = learned_hps_output_width(81)
    rows = torch.zeros(2, width)
    media = torch.full((2, 81), 2, dtype=torch.long)
    with pytest.raises(ValueError, match="packed width 168"):
        summarize_search(rows[:, :-1], media)
    with pytest.raises(ValueError, match="disagree on N: 1 != 2"):
        write_member_dump(tmp_path / "n.npz", rows[:1], media=media)
    with pytest.raises(ValueError, match="disagree on shape"):
        write_member_dump(tmp_path / "s.npz", rows, media=media, label=media[:, :3])
    unlabeled = tmp_path / "unlabeled.npz"
    write_member_dump(unlabeled, rows, media=media)
    with cast("NpzFile", np.load(unlabeled)) as dump:
        assert sorted(dump.files) == ["media", "rows"]


def test_solution_visited_flags_find_the_solution_at_any_node() -> None:
    """The root misses both puzzles; a level-1 candidate solves puzzle 0 only."""
    label = torch.stack([torch.full((81,), 3), torch.full((81,), 4)])
    label[:, 0] = -100
    wrong = torch.full((2, 81), 2)
    candidates = torch.stack([torch.full((81,), 3), torch.full((81,), 5)])
    result = _result(wrong, predictions=[candidates], puzzles=[torch.tensor([0, 1])])
    assert solution_visited_flags(result, label).tolist() == [True, False]
    rows = pack_search_rows(result, solution_visited=torch.tensor([True, False]))
    assert rows[:, 5].tolist() == [1.0, 0.0]
    assert summarize_search(rows, label)["solution_visited"] == 1.0


def test_packed_rows_lay_out_every_field_in_its_column() -> None:
    root = torch.tensor([[2, 3, 4], [5, 6, 7], [0, 0, 0]])
    result = SearchResult(
        accepted=torch.tensor([True, False, False]),
        root_predictions=root,
        final_predictions=root + 1,
        scores=torch.tensor([8.5, -2.0, 0.0], dtype=torch.float64),
        root_scores=torch.tensor([1.0, -2.0, 0.0]),
        nodes=torch.tensor([10, 3, 0]),
        depth=torch.tensor([2, -1, -1]),
        scored=torch.tensor([True, True, False]),
        visited_predictions=[],
        visited_puzzles=[],
    )
    visited = torch.tensor([True, True, False])
    rows = pack_search_rows(result, solution_visited=visited)
    assert rows.dtype == torch.float32
    assert rows.tolist() == [
        [8.5, 1, 10, 2, 11, 1, 0, 2, 3, 4, 3, 4, 5],
        [-2.0, 0, 3, -1, 4, 1, 0, 5, 6, 7, 6, 7, 8],
        [0.0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 1, 1],
    ]


def test_packed_rows_stay_on_the_results_device() -> None:
    grids = torch.zeros(2, 3, dtype=torch.int64, device="meta")
    counts = torch.zeros(2, dtype=torch.int64, device="meta")
    flags = torch.zeros(2, dtype=torch.bool, device="meta")
    result = SearchResult(
        accepted=flags,
        root_predictions=grids,
        final_predictions=grids,
        scores=counts.float(),
        root_scores=counts.float(),
        nodes=counts,
        depth=counts,
        scored=flags,
        visited_predictions=[],
        visited_puzzles=[],
    )
    rows = pack_search_rows(result)
    assert (rows.device.type, rows.shape) == ("meta", (2, 7 + 2 * 3))


@pytest.mark.parametrize("ignore", [-100, 0])
def test_summary_scores_each_row_against_its_counted_cells(ignore: int) -> None:
    """Accept right, accept wrong twice, reject two visited solutions, and pad."""
    label = torch.tensor(
        [[2, 3, 4], [5, 6, 7], [5, 5, 5], [8, ignore, ignore], [2, 2, 2], [ignore] * 3],
    )
    final = torch.tensor(
        [[2, 3, 4], [5, 6, 2], [4, 4, 4], [8, 9, 5], [3, 3, 3], [4, 4, 4]],
    )
    columns = torch.tensor(
        [
            [9.0, 1, 0, 0, 1, 1, 0],
            [8.0, 1, 4, 3, 5, 0, 0],
            [8.0, 1, 1, 1, 2, 0, 0],
            [1.0, 0, 6, -1, 7, 1, 0],
            [0.0, 0, 2, -1, 3, 1, 0],
            [0.0, 0, 0, -1, 0, 0, 0],
        ],
    )
    rows = torch.cat([columns, torch.full((6, 3), 9.0), final.float()], dim=-1)
    assert summarize_search(rows, label, ignore_label_id=ignore) == {
        "n_puzzles": 5.0,
        "exact_accuracy": 2 / 5,
        "cell_accuracy": (3 + 2 + 0 + 1 + 0) / (3 + 3 + 3 + 1 + 3),
        "accepted": 3.0,
        "false_accepts": 2.0,
        "false_rejects": 2.0,
        "solution_visited": 3.0,
        "candidate_count": 18.0,
        "nodes": 13.0,
        "depth": (0 + 3 + 1) / 3,
        "algorithmic_decision_calls": 0.0,
    }


def test_a_summary_of_one_accepted_cell_is_not_diluted() -> None:
    row = torch.tensor([[9.0, 1, 2, 3, 3, 0, 0, 2, 2, 2, 4, 5, 6]])
    summary = summarize_search(row, torch.tensor([[4, -100, -100]]))
    assert (summary["exact_accuracy"], summary["cell_accuracy"]) == (1.0, 1.0)
    assert summary["depth"] == 3.0


def test_a_summary_with_nothing_accepted_or_counted_is_zero() -> None:
    rows = torch.zeros(2, learned_hps_output_width(3))
    summary = summarize_search(rows, torch.full((2, 3), -100))
    assert summary == dict.fromkeys(summary, 0.0)


def test_a_padding_row_never_counts_as_a_visited_solution() -> None:
    preds = torch.tensor([[3, 3, 3], [5, 5, 5]])
    label = torch.tensor([[3, 0, 0], [0, 0, 0]])
    result = _result(preds)
    visited = solution_visited_flags(result, label, ignore_label_id=0)
    assert visited.tolist() == [True, False]


def test_a_member_dump_creates_its_directory_and_leaves_no_partial_file(
    tmp_path: Path,
) -> None:
    rows = torch.arange(2 * learned_hps_output_width(3)).reshape(2, -1).double()
    media = torch.tensor([[1, 2, 10], [3, 1, 4]])
    path = tmp_path / "a" / "b" / "member.npz"
    for _ in range(2):
        write_member_dump(path, rows, media=media, label=media + 1)
    assert list(path.parent.iterdir()) == [path]
    with cast("NpzFile", np.load(path)) as dump:
        assert sorted(dump.files) == ["label", "media", "rows"]
        assert dump["rows"].dtype == np.float32
        assert np.array_equal(dump["rows"], rows.numpy())
        assert np.array_equal(dump["media"], media.numpy())
        assert np.array_equal(dump["label"], media.numpy() + 1)
    write_member_dump(path, rows, media=media)
    with cast("NpzFile", np.load(path)) as unlabeled:
        assert unlabeled["rows"].dtype == np.float32
        assert unlabeled["media"].dtype == np.uint8
        assert np.array_equal(unlabeled["rows"], rows.numpy())
        assert np.array_equal(unlabeled["media"], media.numpy())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
