from __future__ import annotations

from torch import nn

import pytest
import torch

from priml.baselines.sudoku.losses import (
    CardinalityLoss,
    csp_cardinality_per_sample,
    token_cross_entropy,
)
from priml.baselines.sudoku.puzzle_spec import SudokuSpec, sudoku_group_indices
from priml.baselines.sudoku.testing import sudoku_solution


def test_token_cross_entropy_is_per_token_and_zero_where_ignored() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[1, 4, -100], [0, 2, 3]], dtype=torch.int32)
    loss = token_cross_entropy(logits, labels, label_smoothing=0.1, ignore_index=-100)
    expected = nn.functional.cross_entropy(
        logits.reshape(6, 5),
        labels.reshape(6).long(),
        label_smoothing=0.1,
        ignore_index=-100,
        reduction="none",
    ).reshape(2, 3)
    assert loss.shape == (2, 3)
    assert torch.equal(loss, expected)
    assert loss[0, 2] == 0


def test_cardinality_loss_matches_its_closed_form_on_uniform_logits() -> None:
    """Uniform logits give every token mass 9/11 in every group.

    A solved row needs mass 1 on digits 2-10 and 0 on the blank, so each group
    contributes (9 * (2/11)^2 + (9/11)^2) / 10 = 117/1210. An all-ignore row has
    an all-zero target: (9/11)^2 = 81/121.
    """
    labels = torch.stack([sudoku_solution(), torch.full((81,), -100)])
    per_sample = csp_cardinality_per_sample(
        torch.zeros(2, 81, 11),
        labels,
        sudoku_group_indices(SudokuSpec()),
    )
    torch.testing.assert_close(per_sample, torch.tensor([117 / 1210, 81 / 121]))
    with pytest.raises(ValueError, match="prefix-stripped"):
        csp_cardinality_per_sample(
            torch.zeros(2, 80, 11),
            labels[:, :80],
            sudoku_group_indices(SudokuSpec()),
        )


def test_cardinality_term_reduces_over_the_slots_that_trained() -> None:
    """Padding rows and inactive slots add nothing; the mean is over active slots."""
    config = CardinalityLoss.Config()
    config.spec = SudokuSpec()
    loss = config.make()
    loss.to(torch.device("cpu"))
    labels = torch.stack(
        [sudoku_solution(), sudoku_solution(), torch.full((81,), -100)],
    )
    logits = torch.zeros(3, 81, 11)
    active = torch.tensor([True, False, True])
    reduced = loss(logits, labels, active=active, ignore_index=-100)
    torch.testing.assert_close(reduced, torch.tensor(117 / 1210 / 2))
    assert loss.weight == 1.0
    assert loss.warmup_steps == 0


def test_cardinality_term_needs_a_consistent_sudoku_spec() -> None:
    with pytest.raises(ValueError, match="filled by its loop"):
        CardinalityLoss.Config().make()
    for spec in (
        SudokuSpec(grid_shape=(4, 6), box_shape=(2, 2), vocab_size=6),
        SudokuSpec(grid_shape=(4, 4), box_shape=(3, 3), vocab_size=6),
        SudokuSpec(grid_shape=(4, 4), box_shape=(2, 1), vocab_size=6),
        SudokuSpec(grid_shape=(4, 4), box_shape=(2, 2), vocab_size=7),
        SudokuSpec(grid_shape=(4, 4), box_shape=(-2, -2), vocab_size=6),
        SudokuSpec(grid_shape=(0, 0), box_shape=(0, 3), vocab_size=2),
        SudokuSpec(grid_shape=(0, 0), box_shape=(3, 0), vocab_size=2),
        SudokuSpec().update(box_shape=(4.5, 2)),
        SudokuSpec().update(box_shape=(2, 4.5)),
    ):
        config = CardinalityLoss.Config()
        config.spec = spec
        with pytest.raises(ValueError, match="grid, boxes, and vocabulary"):
            config.make()
    config = CardinalityLoss.Config()
    config.spec = SudokuSpec(grid_shape=(4, 4), box_shape=(1, 4), vocab_size=6)
    assert config.make().groups.shape == (3 * 4, 4)


def test_token_cross_entropy_ignores_the_given_label() -> None:
    logits = torch.randn(2, 3, 5, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([[1, 0, 4], [0, 2, 3]])
    loss = token_cross_entropy(logits, labels, label_smoothing=0.0, ignore_index=0)
    assert loss.eq(0).tolist() == labels.eq(0).tolist()


def test_cardinality_targets_the_symbols_the_labels_hold() -> None:
    """Uniform logits put mass 9/11 on each of the ten tokens in every group."""
    groups = sudoku_group_indices(SudokuSpec())
    unlabeled = torch.full((2, 81), -100)
    logits = torch.zeros(2, 81, 11)
    torch.testing.assert_close(
        csp_cardinality_per_sample(logits, unlabeled, groups),
        torch.full((2,), (9 / 11) ** 2),
    )
    unlabeled[1, 40] = 2
    torch.testing.assert_close(
        csp_cardinality_per_sample(logits, unlabeled, groups),
        torch.tensor([(9 / 11) ** 2, ((9 / 11 - 1) ** 2 + 9 * (9 / 11) ** 2) / 10]),
    )


@pytest.mark.parametrize("ignore_index", [255, 1, 3])
def test_cardinality_skips_the_ignored_cells_whatever_their_label(
    ignore_index: int,
) -> None:
    config = CardinalityLoss.Config()
    config.spec = SudokuSpec()
    term = config.make()
    labels = sudoku_solution().repeat(3, 1)
    ignored = labels == 3
    ignored[1] = True
    ignored[2, :5] = True
    logits = torch.randn(3, 81, 11, generator=torch.Generator().manual_seed(0))
    outcomes: list[tuple[torch.Tensor, torch.Tensor]] = []
    for sentinel in (-100, ignore_index):
        leaf = logits.clone().requires_grad_()
        loss = term(
            leaf,
            labels.masked_fill(ignored, sentinel),
            active=torch.ones(3, dtype=torch.bool),
            ignore_index=sentinel,
        )
        (gradient,) = torch.autograd.grad(loss, leaf)
        outcomes.append((loss, gradient))
    (expected_loss, expected_gradient), (loss, gradient) = outcomes
    assert expected_loss > 0
    assert torch.equal(loss, expected_loss)
    assert torch.equal(gradient, expected_gradient)


def test_cardinality_temperature_divides_the_logits() -> None:
    config = CardinalityLoss.Config()
    config.spec = SudokuSpec()
    config.temperature = 4.0
    loss = config.make()
    labels = sudoku_solution().repeat(2, 1)
    logits = torch.randn(2, 81, 11, generator=torch.Generator().manual_seed(0))
    expected = csp_cardinality_per_sample(logits / 4, labels, loss.groups)
    unscaled = csp_cardinality_per_sample(logits, labels, loss.groups)
    assert not torch.allclose(expected, unscaled)
    for row in range(2):
        active = torch.arange(2) == row
        reduced = loss(logits, labels, active=active, ignore_index=-100)
        torch.testing.assert_close(reduced, expected[row])
    idle = loss(logits, labels, active=torch.zeros(2).bool(), ignore_index=-100)
    assert idle == 0.0


def test_cardinality_groups_move_to_the_steps_device() -> None:
    config = CardinalityLoss.Config()
    config.spec = SudokuSpec()
    loss = config.make()
    loss.to(torch.device("meta"))
    assert loss.groups.device.type == "meta"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
