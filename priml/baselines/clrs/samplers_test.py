"""Tests for the CLRS samplers: distributions, batching, and run.py's preprocessing."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import Final, cast, override

import numpy as np
import pytest

from priml.baselines.clrs import samplers
from priml.baselines.clrs.algorithms import sorting
from priml.baselines.clrs.probing import DataPoint, Probes, Value
from priml.baselines.clrs.samplers import (
    ALGORITHMS,
    CLRS30,
    Features,
    Feedback,
    Sampler,
    build_sampler,
)
from priml.baselines.clrs.specs import CLRS_30_ALGS, SPECS, Location, Stage, Type
from priml.testing.golden import assert_text_golden


NODES: Final = 5


def test_every_benchmark_algorithm_has_a_sampler() -> None:
    assert set(ALGORITHMS) == set(CLRS_30_ALGS)
    assert CLRS30["test"].length == 64


@pytest.mark.parametrize("name", CLRS_30_ALGS)
def test_each_distribution_feeds_its_algorithm(name: str) -> None:
    sampler = build_sampler(name, -1, seed=1, length=NODES, track_max_steps=False)
    probes = ALGORITHMS[name][0](*sampler.sample())
    inputs, outputs, hints = probes.split_stages()
    assert [dp.name for dp in inputs + outputs + hints] == [
        n for n, (s, _, _) in SPECS[name].items() if s == Stage.INPUT
    ] + [n for n, (s, _, _) in SPECS[name].items() if s == Stage.OUTPUT] + [
        n for n, (s, _, _) in SPECS[name].items() if s == Stage.HINT
    ]


def render_batch(label: str, batch: Feedback) -> list[str]:
    """Return every probe of ``batch``, with its location, type, and dtype, as lines."""
    points = (*batch.features.inputs, *batch.features.hints, *batch.outputs)
    return [
        f"{label} lengths {batch.features.lengths.tolist()}",
        *(
            f"{label} {dp.name} {dp.location} {dp.type_} {dp.data.dtype} {dp.data.tolist()}"
            for dp in points
        ),
    ]


# Spelled out: golden_owners attributes each draws_<name>.txt by its literal.
@pytest.mark.parametrize(
    "name",
    [
        "articulation_points",
        "activity_selector",
        "bellman_ford",
        "bfs",
        "binary_search",
        "bridges",
        "bubble_sort",
        "dag_shortest_paths",
        "dfs",
        "dijkstra",
        "find_maximum_subarray_kadane",
        "floyd_warshall",
        "graham_scan",
        "heapsort",
        "insertion_sort",
        "jarvis_march",
        "kmp_matcher",
        "lcs_length",
        "matrix_chain_order",
        "minimum",
        "mst_kruskal",
        "mst_prim",
        "naive_string_matcher",
        "optimal_bst",
        "quickselect",
        "quicksort",
        "segments_intersect",
        "strongly_connected_components",
        "task_scheduling",
        "topological_sort",
    ],
)
def test_draws_match_the_golden(name: str, regenerate_golden: bool) -> None:
    """Pin a fixed dataset, a batch drawn from it, and an on-the-fly batch.

    ``scripts/clrs_parity.py data`` proved every batch equal to the
    reference's at run.py's sizes; this golden pins the same code at a small
    one.
    """
    fixed = build_sampler(name, 3, seed=0, length=NODES + 1)
    fly = build_sampler(name, -1, seed=1, length=NODES + 1, max_steps_samples=2)
    lines = [
        *render_batch("all", fixed.next()),
        *render_batch("two", fixed.next(2)),
        *render_batch("fly", fly.next(2)),
        f"max_steps {fly.max_steps}",
    ]
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"draws_{name}",
        rendered="\n".join(lines),
    )


def test_the_draws_goldens_cover_the_benchmark_in_order() -> None:
    (mark,) = cast(list[pytest.Mark], vars(test_draws_match_the_golden)["pytestmark"])
    assert tuple(cast(list[str], mark.args[1])) == CLRS_30_ALGS


def test_kwargs_reach_only_distributions_that_take_them() -> None:
    sampler = build_sampler(
        "bfs",
        -1,
        seed=0,
        length=3,
        kwargs={"p": (1.0,), "length_needle": 2},
        track_max_steps=False,
    )
    assert sampler.kwargs == {"length": 3, "p": (1.0,)}
    graph, source = sampler.sample()
    assert isinstance(graph, np.ndarray)
    # Nodes x nodes: bfs_data's random_er_graph adjacency.
    assert graph.tolist() == np.ones((3, 3)).tolist()
    assert 0 <= int(source) < 3


@pytest.mark.parametrize(("needle", "lengths"), [(2, {2}), (-2, {1, 2})])
def test_needles_are_fixed_or_drawn(needle: int, lengths: set[int]) -> None:
    sampler = build_sampler(
        "naive_string_matcher",
        -1,
        seed=0,
        length=8,
        kwargs={"length_needle": needle},
        track_max_steps=False,
    )
    seen = {np.size(sampler.sample()[1]) for _ in range(20)}
    assert seen == lengths


def test_a_fixed_dataset_serves_random_batches_with_replacement() -> None:
    sampler = build_sampler("insertion_sort", 3, seed=0, length=4)
    whole = sampler.next()
    assert whole.outputs[0].data.shape == (3, 4)
    batch = sampler.next(2)
    whole_rows = whole.features.inputs[1].data
    batch_rows = batch.features.inputs[1].data
    assert all(
        any(np.array_equal(batch_rows[b, ...], whole_rows[w, ...]) for w in range(3))
        for b in range(2)
    )
    with pytest.raises(ValueError, match="Batch size 4 > dataset size 3"):
        sampler.next(4)


def test_an_untracked_sampler_keeps_no_longest_hint() -> None:
    untracked = build_sampler("bfs", -1, seed=0, length=4, track_max_steps=False)
    assert untracked.max_steps == -1
    untracked.next(2)
    assert untracked.max_steps == -1


def test_er_graphs_by_kind() -> None:
    sampler = Sampler(
        sorting.insertion_sort,
        samplers.sorting_data,
        -1,
        seed=0,
        track_max_steps=False,
    )
    undirected = sampler.random_er_graph(NODES, p=0.5)
    assert np.array_equal(undirected, undirected.T)
    dag = sampler.random_er_graph(NODES, p=1.0, directed=True, acyclic=True)
    assert dag.sum() == NODES * (NODES - 1) / 2
    order = np.argsort(-dag.sum(1))
    assert np.array_equal(np.tril(dag[order][:, order]), np.zeros((NODES, NODES)))
    weighted = sampler.random_er_graph(NODES, p=1.0, weighted=True)
    assert np.array_equal(weighted, weighted.T)
    assert np.all(np.greater_equal(weighted, np.sqrt(np.array(1e-3))))
    directed = sampler.random_er_graph(NODES, p=1.0, directed=True, weighted=True)
    assert not np.array_equal(directed, directed.T)


def test_community_graphs_need_a_node_per_community() -> None:
    sampler = Sampler(
        sorting.insertion_sort,
        samplers.sorting_data,
        -1,
        seed=0,
        track_max_steps=False,
    )
    assert sampler.random_community_graph(NODES, k=2, p=1.0, eps=0.0).shape == (
        NODES,
        NODES,
    )
    with pytest.raises(ValueError, match=r"too many \(6\) communities"):
        sampler.random_community_graph(NODES, k=6, p=0.5, eps=0.01)


class _Collinear(Sampler):
    """Draws every point at angle 0 until ``good`` draws remain unspent."""

    def __init__(self, bad: int) -> None:
        super().__init__(
            sorting.insertion_sort,
            samplers.sorting_data,
            -1,
            seed=0,
            track_max_steps=False,
        )
        self.bad = bad

    @override
    def random_sequence(self, length: int, low: float, high: float) -> np.ndarray:
        if self.bad:
            self.bad -= 1
            return np.zeros(length)
        return super().random_sequence(length, low, high)


def test_convex_hull_points_are_redrawn_until_no_three_are_collinear() -> None:
    xs, ys = samplers.convex_hull_data(_Collinear(bad=2), 3)
    assert isinstance(xs, np.ndarray)
    assert isinstance(ys, np.ndarray)
    assert np.hypot(xs, ys).max() < 2.0
    assert np.unique(np.arctan2(ys, xs)).size == 3
    with pytest.raises(RuntimeError, match="3 stable points within 2 tries"):
        samplers.convex_hull_data(
            _Collinear(bad=4),
            3,
            collinearity_resampling_attempts=2,
        )


def test_segments_intersect_as_the_coin_says() -> None:
    sampler = build_sampler(
        "segments_intersect",
        -1,
        seed=0,
        length=NODES,
        track_max_steps=False,
    )
    algorithm = ALGORITHMS["segments_intersect"][0]
    crossings = {
        int(algorithm(*sampler.sample()).split_stages()[1][0].data[0, ...])
        for _ in range(8)
    }
    assert crossings == {0, 1}


def _point(name: str, t: Type, data: np.ndarray) -> DataPoint:
    return DataPoint(name=name, location=Location.NODE, type_=t, data=data)


def test_batch_hints_zero_pad_to_the_longest() -> None:
    # One trajectory each: Probes.split_stages gives a run's hints a batch of 1.
    short = [_point("h", Type.SCALAR, np.ones((2, 1, 3)))]
    long = [_point("h", Type.SCALAR, np.full((4, 1, 3), 2.0))]
    (hint,), lengths = samplers.batch_hints([short, long], 3)
    assert hint.data.shape == (4, 2, 3)
    assert hint.data[2:, 0].tolist() == [[0.0] * 3] * 2
    assert lengths.tolist() == [2.0, 4.0]
    (padded,), _ = samplers.batch_hints([short], 5)
    assert padded.data.shape == (5, 1, 3)


def test_process_permutations_splits_every_stage() -> None:
    sampler = build_sampler(
        "insertion_sort",
        -1,
        seed=0,
        length=3,
        track_max_steps=False,
    )
    feedback = samplers.process_permutations(sampler.next(2))
    assert [(p.name, p.type_) for p in feedback.outputs] == [
        ("pred", Type.PERMUTATION_POINTER),
        ("pred_mask", Type.MASK_ONE),
    ]
    assert [p.name for p in feedback.features.inputs] == ["pos", "key"]
    assert "pred_h" in [p.name for p in feedback.features.hints]


def test_permutations_split_into_pointer_and_first_node() -> None:
    pred = _point("pred", Type.SHOULD_BE_PERMUTATION, np.array([[1, 1, 0]]))
    # One run: permutations reads Probes.split_stages output, batch 1.
    key = _point("key", Type.SCALAR, np.zeros((1, 3)))
    perm, mask, kept = samplers.permutations((pred, key))
    assert (perm.type_, mask.name, mask.type_) == (
        Type.PERMUTATION_POINTER,
        "pred_mask",
        Type.MASK_ONE,
    )
    assert mask.data.tolist() == [[0.0, 1.0, 0.0]]
    assert kept is key
    spec = samplers.permutations_spec(SPECS["insertion_sort"])
    assert spec["pred"] == (Stage.OUTPUT, Location.NODE, Type.PERMUTATION_POINTER)
    assert spec["pred_mask"] == (Stage.OUTPUT, Location.NODE, Type.MASK_ONE)
    assert spec["key"] == SPECS["insertion_sort"]["key"]


def _feedback(hints: tuple[DataPoint, ...], lengths: list[float]) -> Feedback:
    return Feedback(
        features=Features(
            inputs=(
                _point(
                    "pos",
                    Type.SCALAR,
                    np.array([[0.0, 0.5, 0.0], [0.0, 0.5, 0.75]]),
                ),
            ),
            hints=hints,
            lengths=np.array(lengths),
        ),
        outputs=(),
    )


def test_a_constant_pred_hint_becomes_an_input() -> None:
    pred_h = _point("pred_h", Type.POINTER, np.array([[[1, 1, 0], [0, 0, 1]]] * 4))
    other = _point("i", Type.MASK_ONE, np.zeros((4, 2, 3)))
    moved = samplers.process_pred_as_input(_feedback((pred_h, other), [3.0, 2.0]))
    assert [p.name for p in moved.features.inputs] == ["pos", "pred"]
    assert moved.features.inputs[1].data.tolist() == [[1, 1, 0], [0, 0, 1]]
    assert moved.features.hints == (other,)
    assert samplers.pred_as_input_spec(SPECS["binary_search"])["pred"] == (
        Stage.INPUT,
        Location.NODE,
        Type.POINTER,
    )
    untouched = _feedback((other,), [3.0, 2.0])
    assert samplers.process_pred_as_input(untouched) is untouched
    changing = replace(pred_h, data=pred_h.data.copy())
    changing.data[1, 0, 0] = 2
    with pytest.raises(ValueError, match="pred_h changes"):
        samplers.process_pred_as_input(_feedback((changing,), [3.0, 2.0]))
    # A change after a trajectory's end is padding, not a change.
    changing.data[1, 0, 0] = 1
    changing.data[2, 1, 0] = 2
    samplers.process_pred_as_input(_feedback((changing,), [3.0, 2.0]))


def test_random_positions_are_sorted_within_each_string() -> None:
    feedback = _feedback((), [1.0, 1.0])
    key = _point("key", Type.SCALAR, np.zeros((2, 3)))
    feedback = replace(
        feedback,
        features=replace(feedback.features, inputs=(key, *feedback.features.inputs)),
    )
    moved = samplers.random_pos(feedback, np.random.RandomState(0))
    kept, pos = moved.features.inputs
    assert kept is key
    # Row 0 is two strings (a zero at 0 and at 2), each sorted alone; row 1 one.
    drawn = np.random.RandomState(0).uniform(size=(2, 3))
    expected = np.concatenate(
        [np.sort(drawn[0, :2]), drawn[0, 2:], np.sort(drawn[1, :])],
    ).reshape(2, 3)
    assert np.array_equal(pos.data, expected)
    assert moved.outputs == feedback.outputs


def test_pred_as_input_spec_keeps_every_other_probe() -> None:
    spec = samplers.pred_as_input_spec(SPECS["binary_search"])
    assert {k: v for k, v in spec.items() if k != "pred"} == {
        k: v for k, v in SPECS["binary_search"].items() if k != "pred_h"
    }


def test_a_pred_hint_is_read_from_its_first_step_within_each_length() -> None:
    # Trajectory 1 ends after one step; its padded second step differs.
    pred_h = _point("pred_h", Type.POINTER, np.array([[[1, 1, 0], [0, 0, 1]]] * 3))
    pred_h.data[1:, 1] = [2, 2, 2]
    moved = samplers.process_pred_as_input(_feedback((pred_h,), [3.0, 1.0]))
    pred = moved.features.inputs[1]
    assert (pred.location, pred.type_) == (Location.NODE, Type.POINTER)
    assert pred.data.tolist() == [[1, 1, 0], [0, 0, 1]]
    # Trajectory 1, two steps long, changes at its second.
    with pytest.raises(ValueError, match=r"^pred_h changes along a trajectory\.$"):
        samplers.process_pred_as_input(_feedback((pred_h,), [3.0, 2.0]))


def test_permutations_are_split_in_inputs_and_hints_too() -> None:
    order = np.array([[1, 1, 0]])
    feedback = Feedback(
        features=Features(
            inputs=(_point("a", Type.SHOULD_BE_PERMUTATION, order),),
            hints=(_point("b", Type.SHOULD_BE_PERMUTATION, order),),
            lengths=np.array([1.0]),
        ),
        outputs=(),
    )
    split = samplers.process_permutations(feedback)
    assert [p.name for p in split.features.inputs] == ["a", "a_mask"]
    assert [p.name for p in split.features.hints] == ["b", "b_mask"]
    perm, mask = split.features.inputs
    # Order 1 -> 0 -> 2: 0 points to 1, 2 to 0, and the first, 1, to the last, 2.
    assert perm.data.argmax(-1).tolist() == [[1, 2, 0]]
    assert mask.location == Location.NODE


def test_random_streams_honor_their_ranges() -> None:
    sampler = Sampler(
        sorting.insertion_sort,
        samplers.sorting_data,
        -1,
        seed=0,
        track_max_steps=False,
    )
    drawn = [
        *samplers.sorting_data(sampler, 3, low=2.0, high=3.0),
        *samplers.search_data(sampler, 3, low=2.0, high=3.0),
        *samplers.max_subarray_data(sampler, 3, low=2.0, high=3.0),
        *samplers.activity_data(sampler, 3, low=2.0, high=3.0),
        samplers.task_data(sampler, 3, low=2.0, high=3.0)[1],
        *samplers.segments_data(sampler, 3, low=2.0, high=3.0),
    ]
    assert all(np.all((np.asarray(x) >= 2.0) & (np.asarray(x) < 3.0)) for x in drawn)
    strings = [
        *samplers.lcs_data(sampler, 5, chars=2),
        *samplers.matcher_data(sampler, 9, chars=2),
    ]
    assert [np.size(s) for s in strings] == [3, 2, 8, 1]
    assert all(np.all(np.isin(s, (0, 1))) for s in strings)


@pytest.mark.parametrize(("length", "needle"), [(4, 1), (10, 2), (12, 2)])
def test_a_default_needle_is_a_fifth_of_the_length_at_least_one(
    length: int,
    needle: int,
) -> None:
    sampler = build_sampler(
        "naive_string_matcher",
        -1,
        seed=0,
        length=length,
        track_max_steps=False,
    )
    assert np.size(sampler.sample()[1]) == needle


def test_a_zero_needle_is_kept() -> None:
    sampler = build_sampler(
        "naive_string_matcher",
        -1,
        seed=0,
        length=4,
        track_max_steps=False,
    )
    haystack, needle = samplers.matcher_data(sampler, 4, length_needle=0, chars=4)
    assert (np.size(haystack), np.size(needle)) == (4, 0)


class _Hinted(Probes):
    """A run whose one hint lasts ``steps`` steps."""

    def __init__(self, steps: int) -> None:
        super().__init__(MappingProxyType({}))
        self.steps = steps

    @override
    def split_stages(self) -> tuple[list[DataPoint], list[DataPoint], list[DataPoint]]:
        # Batch 1: Probes.split_stages gives one run's hints a batch axis of 1.
        hint = DataPoint(
            name="h",
            location=Location.NODE,
            type_=Type.SCALAR,
            data=np.zeros((self.steps, 1, 2)),
        )
        return [], [], [hint]


def test_on_the_fly_samplers_estimate_the_longest_hint_from_1000_runs() -> None:
    runs: list[int] = []

    def algorithm() -> Probes:
        runs.append(len(runs))
        return _Hinted(len(runs))

    def sample_data(sampler: Sampler) -> list[Value]:
        del sampler
        return []

    sampler = Sampler(algorithm, sample_data, -1, seed=0)
    assert (len(runs), sampler.max_steps) == (1000, 1000)


def test_on_the_fly_batches_pad_to_the_longest_hint_seen() -> None:
    steps = iter([2, 5, 3, 4, 7, 1, 2, 2])

    def algorithm() -> Probes:
        return _Hinted(next(steps))

    def sample_data(sampler: Sampler) -> list[Value]:
        del sampler
        return []

    sampler = Sampler(algorithm, sample_data, -1, seed=0, max_steps_samples=2)
    assert sampler.max_steps == 5
    for padded, lengths in [(5, [3, 4]), (7, [7, 1]), (7, [2, 2])]:
        features = sampler.next(2).features
        assert features.hints[0].data.shape == (padded, 2, 2)
        assert features.lengths.tolist() == lengths
        assert sampler.max_steps == padded
    with pytest.raises(ValueError, match="no whole dataset"):
        sampler.next()


def test_convex_hull_gives_up_after_1000_collinear_draws() -> None:
    # Two draws per attempt: 2000 collinear draws spend all 1000 attempts.
    with pytest.raises(RuntimeError, match="Could not sample 3 stable points"):
        samplers.convex_hull_data(_Collinear(bad=2000), 3)
    xs, _ = samplers.convex_hull_data(_Collinear(bad=1998), 3)
    assert isinstance(xs, np.ndarray)


def test_a_dataset_needs_a_sample_and_serves_a_batch_of_its_size() -> None:
    with pytest.raises(IndexError):
        build_sampler("insertion_sort", 0, seed=0, length=3)
    sampler = build_sampler("insertion_sort", 3, seed=0, length=3)
    assert sampler.next(3).outputs[0].data.shape == (3, 3)
    fly = build_sampler("insertion_sort", -1, seed=0, length=3, track_max_steps=False)
    assert fly.next(1).outputs[0].data.shape == (1, 3)
    with pytest.raises(
        ValueError,
        match=r"^An on-the-fly sampler has no whole dataset\.$",
    ):
        fly.next()


def test_community_graphs_match_the_golden(regenerate_golden: bool) -> None:
    sampler = Sampler(
        sorting.insertion_sort,
        samplers.sorting_data,
        -1,
        seed=0,
        track_max_steps=False,
    )
    lines = [
        f"k={k} p={p} eps={eps} {sampler.random_community_graph(6, k=k, p=p, eps=eps).tolist()}"
        for k, p, eps in [(2, 0.5, 0.5), (3, 1.0, 1.0), (6, 0.25, 0.75)]
    ]
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="community",
        rendered="\n".join(lines),
    )


def test_collinearity_and_turns() -> None:
    p1, p2, p3 = np.array([1.0, 1.0]), np.array([2.0, 3.0]), np.array([3.0, 5.0])
    assert samplers._is_collinear(p1, p2, p3)
    assert not samplers._is_collinear(p1, p2, np.array([3.0, 4.0]))
    assert not samplers._is_collinear(p1, np.array([1.0, 2.0]), np.array([2.0, 1.0]))
    # Within 1e-12 is collinear; exactly 1e-12 off is not.
    assert samplers._is_collinear(
        np.zeros(2),
        np.array([1.0, 0.0]),
        np.array([1.0, 1e-13]),
    )
    assert not samplers._is_collinear(
        np.zeros(2),
        np.array([1.0, 0.0]),
        np.array([1.0, 1e-12]),
    )
    xs, ys = np.array([0.0, 1.0, 2.0, 0.0]), np.array([0.0, 1.0, 2.0, 1.0])
    assert samplers._ccw(xs, ys, (0, 1, 3))
    assert not samplers._ccw(xs, ys, (0, 1, 2))


class _Drawn(Sampler):
    """Draws the given sequences in turn."""

    def __init__(self, draws: list[np.ndarray]) -> None:
        super().__init__(
            sorting.insertion_sort,
            samplers.sorting_data,
            -1,
            seed=0,
            track_max_steps=False,
        )
        self.draws = draws

    @override
    def random_sequence(self, length: int, low: float, high: float) -> np.ndarray:
        return self.draws.pop(0)


@pytest.mark.parametrize(
    ("low", "high"),
    # The generator draws from float64 bounds, where 2**62 and 2**62 + 1 are equal.
    [(0.5, 0.5), (0.0, 1e-170), (2**62, 2**62 + 1)],
)
def test_segments_refuse_a_range_too_small_to_cross_in(low: float, high: float) -> None:
    sampler = _Drawn([])
    with pytest.raises(ValueError, match="too small"):
        samplers.segments_data(sampler, 4, low=low, high=high)
    assert sampler.rng.uniform() == np.random.RandomState(0).uniform()


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (np.float16(0), np.float16(1e-4)),
        (np.float32(0), np.float32(1e-23)),
        (np.uint8(0), np.uint8(16)),
        (np.int32(0), np.int32(65_536)),
    ],
)
def test_segments_take_a_range_whose_square_is_zero_in_its_own_dtype(
    low: np.floating | np.integer,
    high: np.floating | np.integer,
) -> None:
    typed, plain = (
        build_sampler(
            "segments_intersect",
            -1,
            seed=0,
            length=4,
            kwargs={"low": least, "high": bound},
            track_max_steps=False,
        )
        for least, bound in ((low, high), (float(low), float(high)))
    )
    assert np.array_equal(np.stack(typed.sample()), np.stack(plain.sample()))


def test_segments_span_a_range_centered_on_zero() -> None:
    sampler = build_sampler(
        "segments_intersect",
        -1,
        seed=0,
        length=4,
        kwargs={"low": -1.0, "high": 1.0},
        track_max_steps=False,
    )
    coordinates = np.stack(sampler.sample())
    assert -1.0 <= coordinates.min() < 0.0 < coordinates.max() < 1.0


def test_convex_hull_coordinates_are_never_negative_zero() -> None:
    # Radius 0 at 3 pi / 2: cos and sin are negative, so 0 * each is -0.0.
    angles = np.full(2, 1.5 * np.pi)
    xs, ys = samplers.convex_hull_data(_Drawn([angles, np.zeros(2)]), 2)
    assert not np.signbit(xs).any()
    assert not np.signbit(ys).any()


def test_a_collinear_draw_names_its_tries() -> None:
    with pytest.raises(
        RuntimeError,
        match=r"^Could not sample 3 stable points within 1 tries\.$",
    ):
        samplers.convex_hull_data(
            _Collinear(bad=2),
            3,
            collinearity_resampling_attempts=1,
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
