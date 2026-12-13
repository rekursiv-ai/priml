from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from priml.baselines.long_range_arena import generator
from priml.baselines.long_range_arena.generator import (
    END,
    FIRST,
    LAST,
    MAX,
    MED,
    MIN,
    SUM_MOD,
    Tree,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class _Scripted:
    """Draws read from three scripts, one per kind, in order."""

    def __init__(
        self,
        randoms: list[float],
        choices: list[int],
        randints: list[int],
    ) -> None:
        self.randoms, self.choices, self.randints = randoms, choices, randints
        self.calls: list[str] = []

    def random(self) -> float:
        self.calls.append("random")
        return self.randoms.pop(0)

    def choice[T](self, seq: Sequence[T]) -> T:
        self.calls.append(f"choice{len(seq)}")
        return seq[self.choices.pop(0)]

    def randint(self, a: int, b: int) -> int:
        self.calls.append(f"randint{a},{b}")
        return self.randints.pop(0)


def test_a_draw_above_value_p_makes_a_leaf() -> None:
    rng = _Scripted([0.26], [7], [])
    assert generator.generate_tree(rng, depth=1, max_depth=3, max_args=4) == (7, 1)
    assert rng.calls == ["random", "choice10"]


def test_an_operator_folds_its_operands_left_and_closes() -> None:
    """Root draws an operator of 2 operands; its leaves draw at depth 2; then the op."""
    rng = _Scripted([0.25, 0.9, 0.9], [3, 4, 1], [2])
    tree, length = generator.generate_tree(rng, depth=1, max_depth=3, max_args=4)
    assert tree == (((MAX, 3), 4), END)
    assert length == 2 + 1 + 1
    assert rng.calls == [
        "random",
        "randint2,4",
        "random",
        "choice10",
        "random",
        "choice10",
        "choice4",
    ]


def test_at_max_depth_every_node_is_a_leaf_without_a_random_draw() -> None:
    rng = _Scripted([], [5], [])
    assert generator.generate_tree(rng, depth=3, max_depth=3, max_args=4) == (5, 1)
    assert rng.calls == ["choice10"]


def test_children_are_one_level_deeper() -> None:
    """Under a root at depth 1 of 2, the operands are leaves drawn without a random."""
    rng = _Scripted([0.0], [6, 7, 0], [2])
    tree, length = generator.generate_tree(rng, depth=1, max_depth=2, max_args=2)
    assert tree == (((MIN, 6), 7), END)
    assert length == 4
    assert rng.calls == ["random", "randint2,2", "choice10", "choice10", "choice4"]


_NESTED: Final[Tree] = ((((SUM_MOD, 7), ((((MIN, 4), 2), 9), END)), 8), END)


def test_to_string_spaces_each_pair_in_parentheses() -> None:
    assert generator.to_string(_NESTED) == (
        "( ( ( ( [SM 7 ) ( ( ( ( [MIN 4 ) 2 ) 9 ) ] ) ) 8 ) ] )"
    )


@pytest.mark.parametrize(
    ("operator", "operands", "value"),
    [
        (MIN, [4, 2, 9], 2),
        (MAX, [4, 2, 9], 9),
        (FIRST, [4, 2, 9], 4),
        (LAST, [4, 2, 9], 9),
        (MED, [4, 2, 9], 4),
        (MED, [4, 1, 2, 9], 3),
        (MED, [3, 4], 3),
        (SUM_MOD, [4, 2, 9], 5),
    ],
)
def test_each_operator_has_their_value(
    operator: str,
    operands: list[int],
    value: int,
) -> None:
    tree = generator.pair(operator, operands[0])
    for operand in operands[1:]:
        tree = generator.pair(tree, operand)
    assert generator.to_value(generator.pair(tree, END)) == value


def test_nested_equations_fold_inside_out() -> None:
    assert generator.to_value(_NESTED) == (7 + 2 + 8) % 10


def test_a_digit_is_its_own_value() -> None:
    assert generator.to_value(6) == 6


@pytest.mark.parametrize(
    ("tree", "message"),
    [
        ((MIN, 3), "not a whole equation"),
        ((3, 4), "applies a digit"),
        (((MIN, (MAX, 3)), END), "not an operand"),
        ((("[NOPE", 3), END), "Unknown operator"),
    ],
)
def test_a_malformed_equation_is_refused(tree: Tree, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        generator.to_value(tree)


def test_generation_dedupes_filters_lengths_and_splits_in_first_drawn_order() -> None:
    rng = generator.seeded(0)
    splits = generator.generate(
        rng,
        num_train=5,
        num_valid=3,
        num_test=2,
        max_depth=4,
        max_args=5,
        min_length=6,
        max_length=60,
    )
    assert [len(splits[s]) for s in ("train", "val", "test")] == [5, 3, 2]
    rows = [row for s in ("train", "val", "test") for row in splits[s]]
    assert len({source for source, _ in rows}) == 10
    replay = generator.seeded(0)
    kept: list[tuple[str, int]] = []
    while len(kept) < 10:
        tree, length = generator.generate_tree(replay, depth=1, max_depth=4, max_args=5)
        row = (generator.to_string(tree), generator.to_value(tree))
        if 6 < length < 60 and row not in kept:
            kept.append(row)
    assert rows == kept


def test_generation_keeps_lengths_strictly_between_the_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lengths 5 and 8 are the bounds and are redrawn; a repeat is dropped."""
    drawn = iter([5, 6, 8, 6, 7])

    def generate_tree(
        rng: object,
        *,
        depth: int,
        max_depth: int,
        max_args: int,
    ) -> tuple[Tree, int]:
        del rng, depth, max_depth, max_args
        length = next(drawn)
        return generator.pair(generator.pair(MIN, length), END), length

    monkeypatch.setattr(generator, "generate_tree", generate_tree)
    splits = generator.generate(
        generator.seeded(0),
        num_train=1,
        num_valid=1,
        num_test=0,
        max_depth=2,
        max_args=2,
        min_length=5,
        max_length=8,
    )
    assert splits == {
        "train": [("( ( [MIN 6 ) ] )", 6)],
        "val": [("( ( [MIN 7 ) ] )", 7)],
        "test": [],
    }


def test_files_are_tab_separated_with_a_header_and_crlf_lines(tmp_path: Path) -> None:
    path = tmp_path / "basic_train.tsv"
    generator.write_tsv(path, [("( [MIN 1 2 ] )", 1), ("3", 3)])
    assert path.read_bytes() == b"Source\tTarget\r\n( [MIN 1 2 ] )\t1\r\n3\t3\r\n"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
