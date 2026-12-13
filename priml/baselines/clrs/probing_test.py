"""Tests for probe recording and the probe helpers' refusals."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pytest

from priml.baselines.clrs import probing
from priml.baselines.clrs.probing import ProbeError, Probes
from priml.baselines.clrs.specs import Location, Stage, Type


_SPEC = MappingProxyType(
    {
        "x": (Stage.INPUT, Location.NODE, Type.SCALAR),
        "m": (Stage.HINT, Location.NODE, Type.MASK_ONE),
        "y": (Stage.OUTPUT, Location.GRAPH, Type.MASK),
    },
)


def test_probes_stack_hints_and_add_a_batch_axis() -> None:
    probes = Probes(_SPEC)
    probes.push(Stage.INPUT, {"x": np.array([0.5, 0.25]), "extra": 3})
    probes.push(Stage.HINT, {"m": np.array([1.0, 0.0])})
    probes.push(Stage.HINT, {"m": np.array([0.0, 1.0])})
    probes.push(Stage.OUTPUT, {"y": 1})
    probes.finalize()
    (x,), (y,), (m,) = probes.split_stages()
    assert x.data.tolist() == [[0.5, 0.25]]
    assert m.data.shape == (2, 1, 2)
    assert y.data.tolist() == [1]
    assert (y.location, y.type_) == (Location.GRAPH, Type.MASK)


def test_push_refuses_a_missing_probe() -> None:
    with pytest.raises(ProbeError, match="Missing probe for x"):
        Probes(_SPEC).push(Stage.INPUT, {})


def test_finalized_probes_refuse_pushes_and_refinalizing() -> None:
    probes = Probes(_SPEC)
    probes.push(Stage.INPUT, {"x": np.zeros(2)})
    probes.push(Stage.HINT, {"m": np.array([1.0, 0.0])})
    probes.push(Stage.OUTPUT, {"y": 0})
    probes.finalize()
    with pytest.raises(
        ProbeError,
        match=r"^Attempting to push to finalized `ProbesDict`\.$",
    ):
        probes.push(Stage.INPUT, {"x": np.zeros(2)})
    with pytest.raises(
        ProbeError,
        match=r"^Attempting to re-finalize a finalized `ProbesDict`\.$",
    ):
        probes.finalize()


def test_split_stages_needs_finalized_probes() -> None:
    with pytest.raises(
        ProbeError,
        match=r'^Invalid `data` for probe "x"\. Did you forget to call `probing\.finalize`\?$',
    ):
        Probes(_SPEC).split_stages()


_CATEGORIES = MappingProxyType(
    {
        "c": (Stage.HINT, Location.NODE, Type.CATEGORICAL),
        "k": (Stage.OUTPUT, Location.NODE, Type.MASK),
    },
)


def test_split_stages_checks_each_node_one_hot_and_allows_masked_entries() -> None:
    # Two steps of three nodes over four classes: each node one-hot, step by step.
    probes = Probes(_CATEGORIES)
    probes.push(Stage.HINT, {"c": np.eye(4)[[0, 1, 3]]})
    probes.push(Stage.HINT, {"c": np.eye(4)[[2, 2, 0]]})
    probes.push(Stage.OUTPUT, {"k": np.array([1.0, -1.0, 1.0])})
    probes.finalize()
    _, (k,), (c,) = probes.split_stages()
    assert (c.name, k.name) == ("c", "k")
    assert c.data.shape == (2, 1, 3, 4)
    assert np.array_equal(k.data, [[1.0, -1.0, 1.0]])


@pytest.mark.parametrize(
    ("hint", "message"),
    [
        (np.array([2.0, 0.0]), r'^0\|1\|-1 `data` for probe "m"$'),
        (np.array([-2.0, 0.0]), r'^0\|1\|-1 `data` for probe "m"$'),
        (np.array([1.0, 1.0]), r'^Expected one-hot `data` for probe "m"$'),
    ],
)
def test_split_stages_refuses_malformed_masks(hint: np.ndarray, message: str) -> None:
    probes = Probes(_SPEC)
    probes.push(Stage.INPUT, {"x": np.zeros(2)})
    probes.push(Stage.HINT, {"m": hint})
    probes.push(Stage.OUTPUT, {"y": 0})
    probes.finalize()
    with pytest.raises(ProbeError, match=message):
        probes.split_stages()


def test_helpers_take_a_size_of_one() -> None:
    # The smallest size each helper accepts.
    assert probing.array_cat(np.array([0, 0]), 1).tolist() == [[1.0], [1.0]]
    assert probing.heap(np.array([1, 0]), 1).tolist() == [0, 1]
    pair_cat = probing.strings_pair_cat(np.zeros((2, 3)), 1)
    assert pair_cat.shape == (5, 5, 2)


def test_graph_adds_a_self_loop_even_where_one_is() -> None:
    graph = probing.graph(
        np.array([[1.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]),
    )
    assert graph.tolist() == [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]


def test_helpers_refuse_empty_sizes() -> None:
    with pytest.raises(ProbeError, match="positive class count"):
        probing.array_cat(np.array([0]), 0)
    with pytest.raises(ProbeError, match="positive size"):
        probing.heap(np.array([0, 1]), 0)
    with pytest.raises(ProbeError, match="mask_one of 3 among 3"):
        probing.mask_one(3, 3)
    with pytest.raises(ProbeError, match="positive classes"):
        probing.strings_pair_cat(np.zeros((2, 3)), 0)


def test_order_helpers() -> None:
    # Order 2, 0, 1: 0 follows 2, 1 follows 0; the first, 2, keeps itself.
    assert probing.array(np.array([2, 0, 1])).tolist() == [2, 0, 2]
    # Heap of the first two slots: slot 1 (node 0) has parent slot 0 (node 2).
    assert probing.heap(np.array([2, 0, 1]), 2).tolist() == [2, 1, 2]
    # Slots 3 and 4 (nodes 0, 2) hang under slot 1 (node 3); slots 1, 2 under node 4.
    assert probing.heap(np.array([4, 3, 1, 0, 2]), 5).tolist() == [3, 4, 3, 4, 4]
    assert probing.array_cat(np.array([1, 0]), 3).tolist() == [[0, 1, 0], [1, 0, 0]]
    assert probing.graph(np.array([[0.0, 2.0], [0.0, 0.0]])).tolist() == [
        [1.0, 1.0],
        [0.0, 1.0],
    ]
    assert probing.mask_one(np.int64(1), 3).tolist() == [0.0, 1.0, 0.0]


def test_string_helpers_place_the_pattern_after_the_text() -> None:
    t_pos, p_pos = np.arange(3), np.arange(2)
    assert probing.strings_id(t_pos, p_pos).tolist() == [0, 0, 0, 1, 1]
    assert probing.strings_pos(t_pos, p_pos).tolist() == [0.0, 1 / 3, 2 / 3, 0.0, 0.5]
    assert probing.strings_pred(t_pos, p_pos).tolist() == [0, 0, 1, 3, 3]
    assert probing.strings_pred(np.arange(2), np.arange(3)).tolist() == [0, 0, 2, 2, 3]
    assert probing.strings_pi(t_pos, p_pos, np.array([1, 0])).tolist() == [
        0,
        1,
        2,
        4,
        3,
    ]
    pair = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    square = probing.strings_pair(pair)
    assert square.shape == (5, 5)
    assert square[:3, 3:].tolist() == pair.tolist()
    assert square[3:].sum() == square[:, :3].sum() == 0
    cat = probing.strings_pair_cat(np.array([[0, 1], [1, 0], [0, 0]]), 2)
    assert cat.shape == (5, 5, 3)
    assert np.array_equal(cat[0, 3, ...], [1, 0, 0])
    assert np.array_equal(cat[0, 4, ...], [0, 1, 0])
    assert np.array_equal(cat[1, 2, ...], [0, 0, -1])
    assert np.array_equal(cat[4, 0, ...], [0, 0, -1])
    assert np.array_equal(cat[1, 3, ...], [0, 1, 0])
    assert np.array_equal(cat[4, 4, ...], [0, 0, -1])


def test_cyclic_predecessor_closes_the_order_and_marks_the_first() -> None:
    # Order 2 -> 0 -> 1 -> 3: node 2 points to itself, every other to its predecessor.
    pointers = np.array([[2, 0, 2, 1], [0, 0, 1, 2]])
    permutation, first = probing.predecessor_to_cyclic_predecessor_and_first(pointers)
    assert permutation.dtype == first.dtype == np.float32
    assert first.tolist() == [[0, 0, 1, 0], [1, 0, 0, 0]]
    assert np.array_equal(permutation[0, ...].argmax(-1), [2, 0, 3, 1])
    assert np.array_equal(permutation[1, ...].argmax(-1), [3, 0, 1, 2])
    assert permutation.sum(-1).tolist() == [[1.0] * 4] * 2


def test_cyclic_predecessor_works_on_every_leading_axis() -> None:
    # [2, 3, 4]: the two orders above, then 1 -> 0 -> 3 -> 2 and 3 -> 0 -> 2 -> 1.
    pointers = np.array(
        [
            [[2, 0, 2, 1], [0, 0, 1, 2], [1, 1, 3, 0]],
            [[0, 0, 1, 2], [2, 0, 2, 1], [3, 2, 0, 3]],
        ],
    )
    permutation, first = probing.predecessor_to_cyclic_predecessor_and_first(pointers)
    assert permutation.shape == (2, 3, 4, 4)
    assert np.array_equal(first.argmax(-1), [[2, 0, 1], [0, 2, 3]])
    assert np.array_equal(
        permutation.argmax(-1),
        [
            [[2, 0, 3, 1], [3, 0, 1, 2], [1, 2, 3, 0]],
            [[3, 0, 1, 2], [2, 0, 3, 1], [3, 2, 0, 1]],
        ],
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
