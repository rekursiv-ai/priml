"""ListOps generation, as Long Range Arena's generator writes its three files.

A port of google-research/long-range-arena ``lra_benchmarks/data/listops.py``
at commit cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8 (Apache-2.0,
https://github.com/google-research/long-range-arena): ``generate_tree``,
``to_string``, ``to_value``, ``write_to_file`` and the dedupe-then-split of
``main``. ``scripts/lra_parity.py`` proves the files byte for byte equal to
theirs.

Their generator draws from Python's global ``random`` without a seed and
dedupes through a ``set``, whose iteration order on CPython follows the string
hash seed; so their files have no canonical order or content to match. Here
the draws come from one ``random.Random(seed)``, in their call order, and the
dedupe keeps first-generated order: the parity proof runs their code under
exactly those two pins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Protocol

import csv
import random
import statistics


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


MIN: Final = "[MIN"
MAX: Final = "[MAX"
MED: Final = "[MED"
FIRST: Final = "[FIRST"
LAST: Final = "[LAST"
SUM_MOD: Final = "[SM"
END: Final = "]"

OPERATORS: Final = (MIN, MAX, MED, SUM_MOD)
"""The operators drawn (theirs leaves ``FIRST`` and ``LAST`` commented out)."""

VALUES: Final = range(10)
"""The digits a leaf draws from."""

VALUE_P: Final = 0.25
"""A node below ``max_depth`` is an operator when its draw is at most this."""


class Draws(Protocol):
    """The three draws of Python's ``random`` the generator makes."""

    def random(self) -> float:
        """Draw a float in [0, 1)."""
        ...

    def choice[T](self, seq: Sequence[T]) -> T:
        """Draw an element of ``seq``."""
        ...

    def randint(self, a: int, b: int) -> int:
        """Draw an integer in ``[a, b]``."""
        ...


type Tree = int | str | tuple[Tree, Tree]
"""A leaf digit, an operator or ``]``, or a pair: their left-nested equation."""


def seeded(seed: int) -> random.Random:
    """Return the source of their draws: Python's Mersenne Twister from ``seed``."""
    return random.Random(seed)  # noqa: S311 -- Their generator's stream is this generator's, not a secret.


def generate_tree(
    rng: Draws,
    *,
    depth: int,
    max_depth: int,
    max_args: int,
) -> tuple[Tree, int]:
    """Draw one equation, as ``generate_tree`` does.

    Args:
      rng: The source of every draw, in their order.
      depth: The node's depth; the root is 1.
      max_depth: Depth at which every node is a leaf.
      max_args: Most operands an operator takes; at least 2.

    Returns:
      tree: The equation.
      length: Its token count: each leaf 1, each operator 2 plus its operands.

    """
    if depth >= max_depth or rng.random() > VALUE_P:
        return rng.choice(VALUES), 1
    length = 2
    values: list[Tree] = []
    for _ in range(rng.randint(2, max_args)):
        sub_tree, sub_length = generate_tree(
            rng,
            depth=depth + 1,
            max_depth=max_depth,
            max_args=max_args,
        )
        values.append(sub_tree)
        length += sub_length
    tree = pair(rng.choice(OPERATORS), values[0])
    for value in values[1:]:
        tree = pair(tree, value)
    return pair(tree, END), length


def pair(left: Tree, right: Tree) -> Tree:
    """Return the node ``(left, right)``: how their equations nest, left to right."""
    return (left, right)


def to_string(tree: Tree) -> str:
    """Return the equation as their ``to_string``: each pair in spaced parentheses."""
    if isinstance(tree, str):
        return tree
    if isinstance(tree, int):
        return str(tree)
    return f"( {to_string(tree[0])} {to_string(tree[1])} )"


type _Partial = int | str | tuple[str, list[int]]


def to_value(tree: Tree) -> int:
    """Return the equation's value, as their ``to_value`` folds it.

    Args:
      tree: A whole equation, or a digit.

    Returns:
      value: Its value, a digit.

    Raises:
      TypeError: ``tree`` is not a whole equation.

    """
    value = _fold(tree)
    if not isinstance(value, int):
        raise TypeError(f"{tree!r} is not a whole equation.")
    return value


def generate(
    rng: Draws,
    *,
    num_train: int,
    num_valid: int,
    num_test: int,
    max_depth: int,
    max_args: int,
    min_length: int,
    max_length: int,
) -> dict[str, list[tuple[str, int]]]:
    """Draw distinct equations until there are enough, then split them, as ``main`` does.

    Args:
      rng: The source of every draw.
      num_train: Training examples (``num_train_samples``).
      num_valid: Validation examples (``num_valid_samples``).
      num_test: Test examples (``num_test_samples``).
      max_depth: Depth at which every node is a leaf (``max_depth``).
      max_args: Most operands per operator (``max_args``).
      min_length: Lengths at or below this are redrawn (``min_length``).
      max_length: Lengths at or above this are redrawn (``max_length``).

    Returns:
      splits: ``train``, ``val`` and ``test``: each example's string and
        value, in first-generated order.

    """
    total = num_train + num_valid + num_test
    data: dict[Tree, None] = {}
    while len(data) < total:
        tree, length = generate_tree(
            rng,
            depth=1,
            max_depth=max_depth,
            max_args=max_args,
        )
        if min_length < length < max_length:
            data.setdefault(tree)
    rows = [(to_string(tree), to_value(tree)) for tree in data]
    held = rows[num_train:]
    return {
        "train": rows[:num_train],
        "val": held[:num_valid],
        "test": held[num_valid:],
    }


def write_tsv(path: Path, rows: Sequence[tuple[str, int]]) -> None:
    """Write a header and ``rows`` as their ``write_to_file``: tab-separated, CRLF lines."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["Source", "Target"])
        writer.writerows(rows)


def _fold(tree: Tree) -> _Partial:
    """Fold a pair: an operator opens a list, an operand extends it, ``]`` closes it."""
    if not isinstance(tree, tuple):
        return tree
    left, right = _fold(tree[0]), _fold(tree[1])
    if isinstance(left, str):
        return (left, [_digit(right)])
    if not isinstance(left, tuple):
        raise TypeError(f"{tree!r} applies a digit.")
    if right == END:
        return _apply(*left)
    return (left[0], [*left[1], _digit(right)])


def _digit(value: _Partial) -> int:
    """Narrow an operand, which a whole subtree folds to."""
    if not isinstance(value, int):
        raise TypeError(f"{value!r} is not an operand.")
    return value


def _apply(operator: str, operands: list[int]) -> int:
    """Their operators; ``MED`` truncates the median, as ``int(np.median(...))``."""
    if operator == MIN:
        return min(operands)
    if operator == MAX:
        return max(operands)
    if operator == FIRST:
        return operands[0]
    if operator == LAST:
        return operands[-1]
    if operator == MED:
        return int(statistics.median(operands))
    if operator == SUM_MOD:
        return sum(operands) % 10
    raise ValueError(f"Unknown operator {operator!r}.")
