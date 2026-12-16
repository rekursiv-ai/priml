from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from torch import Tensor

import pytest
import torch

from priml.baselines.sudoku import views
from priml.baselines.sudoku.views import (
    IDENTITY_DIGITS,
    NINE_VIEWS,
    View,
    validate_grid_permutation,
    validate_views,
)


if TYPE_CHECKING:
    from collections.abc import Callable


def test_every_view_inverts_and_lines_must_map_bands_onto_bands() -> None:
    grid = torch.arange(2 * 81).reshape(2, 81) % 9 + 2
    for view in NINE_VIEWS:
        assert torch.equal(view.invert(view.apply(grid)), grid)
    with pytest.raises(ValueError, match="permutation"):
        validate_grid_permutation("rows", (0, 0, 1, 2, 3, 4, 5, 6, 7))
    with pytest.raises(ValueError, match="band"):
        validate_grid_permutation("rows", (0, 1, 3, 2, 4, 5, 6, 7, 8))


@pytest.mark.parametrize(
    ("method", "expected"),
    [(View.apply, [-100, 0, 1, 3, 2, 11]), (View.invert, [-100, 0, 1, 10, 9, 11])],
)
def test_a_view_relabels_digits_and_passes_other_tokens_through(
    method: Callable[[View, Tensor], Tensor],
    expected: list[int],
) -> None:
    shift = View("shift", (2, 3, 4, 5, 6, 7, 8, 9, 1), False)
    grid = torch.full((2, 81), 5, dtype=torch.int32)
    grid[:, :6] = torch.tensor([-100, 0, 1, 2, 10, 11])
    out = method(shift, grid)
    assert out.dtype == torch.int32
    assert out[:, :6].tolist() == [expected, expected]


@pytest.mark.parametrize("method", [View.apply, View.invert])
def test_a_transpose_only_view_moves_positions_on_the_grid_device(
    monkeypatch: pytest.MonkeyPatch,
    method: Callable[[View, Tensor], Tensor],
) -> None:
    transpose = View("transpose", IDENTITY_DIGITS, True)
    grid = torch.arange(2 * 81).reshape(2, 81) % 9 + 2
    out = method(transpose, grid)
    # The 9x9 board is square: `_position_index` transposes it in place.
    assert torch.equal(out, grid.reshape(2, 9, 9).transpose(1, 2).reshape(2, 81))
    position_index = Mock(wraps=views._position_index)
    monkeypatch.setattr(views, "_position_index", position_index)
    meta = grid.to("meta")
    assert method(transpose, meta).device == meta.device
    assert position_index.call_args.kwargs["device"] == meta.device


def test_view_validation_rejects_a_non_permutation() -> None:
    bad = View("bad", (1, 1, 2, 3, 4, 5, 6, 7, 8), False)
    with pytest.raises(ValueError, match="digit_permutation"):
        validate_views((bad,))


def test_view_validation_accepts_the_frozen_table_and_checks_both_line_axes() -> None:
    validate_views(NINE_VIEWS)
    bad_lines = (0, 1, 3, 2, 4, 5, 6, 7, 8)
    with pytest.raises(ValueError, match="row_permutation"):
        validate_views(
            (View("rows", IDENTITY_DIGITS, False, row_permutation=bad_lines),),
        )
    with pytest.raises(ValueError, match="col_permutation"):
        validate_views(
            (View("cols", IDENTITY_DIGITS, False, col_permutation=bad_lines),),
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
