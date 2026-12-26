"""Samplers: random inputs for each algorithm, run and batched into trajectories.

A port of google-deepmind/clrs ``clrs/_src/samplers.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). Every draw is a NumPy
``RandomState`` draw, as the reference's comment requires ("deterministic
sampling across Numpy versions"), in the reference's order; the arrays,
their dtypes, and the padding equal theirs.

A sampler either generates a fixed dataset up front and serves random
batches of it, drawn with replacement, or (``num_samples < 0``) generates
every batch afresh, padding hints to the longest trajectory seen so far.
Each algorithm's input distribution is one ``*_data`` function here, the
reference's ``_sample_data`` of the sampler class ``SAMPLERS`` maps it to.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, Unpack, cast
from typing_extensions import TypedDict

import inspect
import itertools

import numpy as np

from priml.baselines.clrs.algorithms import (
    divide_and_conquer,
    dynamic_programming,
    geometry,
    graphs,
    graphs_paths,
    greedy,
    searching,
    sorting,
    strings,
)
from priml.baselines.clrs.probing import (
    Array,
    DataPoint,
    Floats,
    Ints,
    Probes,
    Value,
    predecessor_to_cyclic_predecessor_and_first,
)
from priml.baselines.clrs.specs import Location, Spec, Stage, Type


@dataclass(frozen=True, slots=True, kw_only=True)
class SplitSettings:
    """A split's sample count, problem size, and seed (a ``CLRS30`` entry)."""

    num_samples: int
    length: int
    seed: int


CLRS30: Final = MappingProxyType(
    {
        "train": SplitSettings(num_samples=1000, length=16, seed=1),
        "val": SplitSettings(num_samples=32, length=16, seed=2),
        "test": SplitSettings(num_samples=32, length=64, seed=3),
    },
)
"""The benchmark's splits (``CLRS30``)."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Features:
    """A batch's model inputs: inputs, hints, and each trajectory's length."""

    inputs: tuple[DataPoint, ...]
    hints: tuple[DataPoint, ...]
    lengths: Array


@dataclass(frozen=True, slots=True, kw_only=True)
class Feedback:
    """A batch: its features and the outputs to predict."""

    features: Features
    outputs: tuple[DataPoint, ...]


type Algorithm = Callable[..., Probes]
"""An algorithm: its inputs in, its probes out."""

type SampleData = Callable[..., list[Value]]
"""An input distribution: ``(sampler, length, **kwargs)`` to an algorithm's inputs."""


class SamplerOptions(TypedDict, total=False, closed=True):
    """:class:`Sampler`'s max-step tracking, as :func:`build_sampler` forwards it."""

    track_max_steps: bool
    """On the fly, pad every batch to the longest hint seen."""

    max_steps_samples: int
    """Samples drawn up front to estimate that longest hint."""


class Sampler:
    """Random inputs for one algorithm, run and batched (``Sampler``)."""

    def __init__(
        self,
        algorithm: Algorithm,
        sample_data: SampleData,
        num_samples: int,
        *,
        seed: int | None,
        kwargs: Mapping[str, object] = MappingProxyType({}),
        track_max_steps: bool = True,
        max_steps_samples: int = 1000,
    ) -> None:
        self.rng = np.random.RandomState(seed)
        self.num_samples = num_samples
        self.run_algorithm = algorithm
        self.sample_data = sample_data
        self.kwargs = kwargs
        self.track_max_steps = track_max_steps
        self.max_steps = -1
        """The longest hint seen, padded to when sampling on the fly."""
        self.dataset: Feedback | None = None
        """The generated dataset, or ``None`` when sampling on the fly."""
        if num_samples >= 0:
            self.dataset = self.make_batch(num_samples, 0)
        elif track_max_steps:
            for _ in range(max_steps_samples):
                probes = self.run_algorithm(*self.sample())
                for dp in probes.split_stages()[2]:
                    self.max_steps = max(self.max_steps, dp.data.shape[0])

    def sample(self) -> list[Value]:
        """Draw one algorithm input; each draw is a fresh array, so no copy is needed."""
        return self.sample_data(self, **self.kwargs)

    def make_batch(self, num_samples: int, min_length: int) -> Feedback:
        """Sample ``num_samples`` trajectories; pad hints to at least ``min_length``.

        Args:
          num_samples: Trajectories sampled.
          min_length: The least hint length padded to.

        Returns:
          batch: The batched trajectories.

        """
        inputs: list[list[DataPoint]] = []
        outputs: list[list[DataPoint]] = []
        hints: list[list[DataPoint]] = []
        for _ in range(num_samples):
            inp, outp, hint = self.run_algorithm(*self.sample()).split_stages()
            inputs.append(inp)
            outputs.append(outp)
            hints.append(hint)
        batched_hints, lengths = batch_hints(hints, min_length)
        return Feedback(
            features=Features(
                inputs=batch_io(inputs),
                hints=batched_hints,
                lengths=lengths,
            ),
            outputs=batch_io(outputs),
        )

    def next(self, batch_size: int = 0) -> Feedback:
        """Return a batch: fresh, or drawn with replacement from the dataset.

        Args:
          batch_size: Trajectories per batch; 0 returns the whole dataset.

        Returns:
          batch: The batch.

        Raises:
          ValueError: The batch is larger than the dataset, or sampling on the
            fly was asked for the whole dataset.

        """
        if self.dataset is None:
            if not batch_size:
                raise ValueError("An on-the-fly sampler has no whole dataset.")
            min_length = self.max_steps if self.track_max_steps else 0
            batch = self.make_batch(batch_size, min_length)
            if self.track_max_steps:
                self.max_steps = max(
                    self.max_steps,
                    batch.features.hints[0].data.shape[0],
                )
            return batch
        if not batch_size:
            return self.dataset
        if batch_size > self.num_samples:
            raise ValueError(
                f"Batch size {batch_size} > dataset size {self.num_samples}.",
            )
        indices = self.rng.choice(self.num_samples, (batch_size,))
        features = self.dataset.features
        return Feedback(
            features=Features(
                inputs=subsample(features.inputs, indices, axis=0),
                hints=subsample(features.hints, indices, axis=1),
                lengths=features.lengths[indices],
            ),
            outputs=subsample(self.dataset.outputs, indices, axis=0),
        )

    def random_sequence(self, length: int, low: float, high: float) -> Floats:
        """Return ``length`` uniform draws in ``[low, high)`` (``_random_sequence``)."""
        return cast(Floats, self.rng.uniform(low=low, high=high, size=(length,)))

    def random_string(self, length: int, chars: int) -> Ints:
        """Return ``length`` characters in ``[0, chars)`` (``_random_string``)."""
        return cast(Ints, self.rng.randint(0, high=chars, size=(length,)))

    def random_er_graph(
        self,
        nb_nodes: int,
        p: float,
        *,
        directed: bool = False,
        acyclic: bool = False,
        weighted: bool = False,
    ) -> Floats | Ints:
        """Return an Erdos-Renyi graph, weights U[0, 1) if ``weighted`` (``_random_er_graph``).

        Args:
          nb_nodes: Nodes.
          p: Each edge's probability.
          directed: Keep each direction's draw; otherwise an edge needs both.
          acyclic: Directed only: keep the upper triangle, nodes then shuffled.
          weighted: Multiply each edge by a weight; undirected weights are
            ``sqrt(w_ij * w_ji + 1e-3)``.

        Returns:
          graph: ``[nb_nodes, nb_nodes]``: 0/1 integers, or float weights.

        """
        mat = self.rng.binomial(1, p, size=(nb_nodes, nb_nodes))
        if not directed:
            mat *= np.transpose(mat)
        elif acyclic:
            mat = np.triu(mat, k=1)
            perm = self.rng.permutation(nb_nodes)
            mat = mat[perm, :][:, perm]
        if weighted:
            weights = self.rng.uniform(size=(nb_nodes, nb_nodes))
            if not directed:
                weights *= np.transpose(weights)
                weights = np.sqrt(weights + 1e-3)
            mat = mat * weights
        return cast(Floats | Ints, mat)

    def random_community_graph(
        self,
        nb_nodes: int,
        k: int,
        p: float,
        eps: float,
    ) -> Floats:
        """Return ``k`` directed ER communities joined by sparse edges (``_random_community_graph``).

        Args:
          nb_nodes: Nodes.
          k: Communities, each a run of consecutive nodes.
          p: Each edge's probability within a community.
          eps: Each edge's chance of being toggled; only toggles from a later
            community to an earlier one are kept.

        Returns:
          graph: ``[nb_nodes, nb_nodes]`` 0/1 floats, nodes shuffled.

        Raises:
          ValueError: There are more communities than nodes.

        """
        mat = np.zeros((nb_nodes, nb_nodes))
        if k > nb_nodes:
            raise ValueError(f"Cannot generate graph of too many ({k}) communities.")
        los: list[int] = []
        his: list[int] = []
        lo = 0
        for i in range(k):
            hi = nb_nodes if i == k - 1 else lo + nb_nodes // k
            mat[lo:hi, lo:hi] = self.random_er_graph(hi - lo, p=p, directed=True)
            los.append(lo)
            his.append(hi)
            lo = hi
        toggle = self.random_er_graph(nb_nodes, p=eps, directed=True)
        for i in range(k):
            for j in range(i):
                toggle[los[i] : his[i], los[j] : his[j]] = 0
        mat = np.where(toggle > 0.0, (1.0 - (mat > 0.0)) * toggle, mat)
        perm = self.rng.permutation(nb_nodes)
        return cast(Floats, mat[perm, :][:, perm])


def sorting_data(
    sampler: Sampler,
    length: int,
    low: float = 0.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw a sequence of U[low, high) (``SortingSampler``)."""
    return [sampler.random_sequence(length=length, low=low, high=high)]


def search_data(
    sampler: Sampler,
    length: int,
    low: float = 0.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw a target and a sorted sequence, all U[low, high) (``SearchSampler``)."""
    arr = sampler.random_sequence(length=length, low=low, high=high)
    arr.sort()
    x = sampler.rng.uniform(low=low, high=high)
    return [x, arr]


def max_subarray_data(
    sampler: Sampler,
    length: int,
    low: float = -1.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw a sequence of U[-1, 1) (``MaxSubarraySampler``)."""
    return [sampler.random_sequence(length=length, low=low, high=high)]


def lcs_data(sampler: Sampler, length: int, chars: int = 4) -> list[Value]:
    """Draw two strings, ``length`` characters together (``LCSSampler``)."""
    length_2 = length // 2
    length -= length_2
    a = sampler.random_string(length=length, chars=chars)
    b = sampler.random_string(length=length_2, chars=chars)
    return [a, b]


def optimal_bst_data(sampler: Sampler, length: int) -> list[Value]:
    """Draw key and gap probabilities, normalized together (``OptimalBSTSampler``)."""
    arr = sampler.random_sequence(length=length + (length + 1), low=0.0, high=1.0)
    arr /= np.sum(arr)
    return [arr[:length], arr[length:]]


def activity_data(
    sampler: Sampler,
    length: int,
    low: float = 0.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw start and finish times: the smaller and larger of two draws (``ActivitySampler``)."""
    arr_1 = sampler.random_sequence(length=length, low=low, high=high)
    arr_2 = sampler.random_sequence(length=length, low=low, high=high)
    return [np.minimum(arr_1, arr_2), np.maximum(arr_1, arr_2)]


def task_data(
    sampler: Sampler,
    length: int,
    low: float = 0.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw integer deadlines in ``[1, length]`` and U[0, 1) values (``TaskSampler``)."""
    d = sampler.random_string(length=length, chars=length) + 1
    w = sampler.random_sequence(length=length, low=low, high=high)
    return [d, w]


def dfs_data(sampler: Sampler, length: int, p: Sequence[float] = (0.5,)) -> list[Value]:
    """Draw a directed ER graph of an edge rate drawn from ``p`` (``DfsSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        directed=True,
    )
    return [graph]


def bfs_data(sampler: Sampler, length: int, p: Sequence[float] = (0.5,)) -> list[Value]:
    """Draw an undirected ER graph and a source node (``BfsSampler``)."""
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
    )
    return [graph, sampler.rng.choice(length)]


def topo_data(
    sampler: Sampler,
    length: int,
    p: Sequence[float] = (0.5,),
) -> list[Value]:
    """Draw a directed acyclic ER graph, its nodes shuffled (``TopoSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        directed=True,
        acyclic=True,
    )
    return [graph]


def articulation_data(
    sampler: Sampler,
    length: int,
    p: Sequence[float] = (0.2,),
) -> list[Value]:
    """Draw an undirected ER graph (``ArticulationSampler``)."""
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
    )
    return [graph]


def mst_data(sampler: Sampler, length: int, p: Sequence[float] = (0.2,)) -> list[Value]:
    """Draw an undirected weighted ER graph (``MSTSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        weighted=True,
    )
    return [graph]


def bellman_ford_data(
    sampler: Sampler,
    length: int,
    p: Sequence[float] = (0.5,),
) -> list[Value]:
    """Draw an undirected weighted ER graph and a source (``BellmanFordSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph and the source.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        weighted=True,
    )
    return [graph, sampler.rng.choice(length)]


def dag_path_data(
    sampler: Sampler,
    length: int,
    p: Sequence[float] = (0.5,),
) -> list[Value]:
    """Draw a weighted directed acyclic ER graph and a source (``DAGPathSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph and the source.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        directed=True,
        acyclic=True,
        weighted=True,
    )
    return [graph, sampler.rng.choice(length)]


def floyd_warshall_data(
    sampler: Sampler,
    length: int,
    p: Sequence[float] = (0.5,),
) -> list[Value]:
    """Draw an undirected weighted ER graph (``FloydWarshallSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      p: Edge rates; one is drawn per graph.

    Returns:
      inputs: The graph.

    """
    graph = sampler.random_er_graph(
        nb_nodes=length,
        p=cast(float, sampler.rng.choice(p)),
        weighted=True,
    )
    return [graph]


def scc_data(
    sampler: Sampler,
    length: int,
    k: int = 4,
    p: Sequence[float] = (0.5,),
    eps: float = 0.01,
) -> list[Value]:
    """Draw a directed graph of ``k`` communities (``SccSampler``).

    Args:
      sampler: Draws from its generator.
      length: Nodes.
      k: Communities.
      p: Edge rates within a community; one is drawn per graph.
      eps: Each edge's chance of a toggle between communities.

    Returns:
      inputs: The graph.

    """
    graph = sampler.random_community_graph(
        nb_nodes=length,
        k=k,
        p=cast(float, sampler.rng.choice(p)),
        eps=eps,
    )
    return [graph]


def matcher_data(
    sampler: Sampler,
    length: int,
    length_needle: int | None = None,
    chars: int = 4,
) -> list[Value]:
    """Draw a haystack with a needle embedded in it (``MatcherSampler``).

    Args:
      sampler: Draws from its generator.
      length: Characters of haystack and needle together.
      length_needle: The needle's length; negative draws it from
        ``[1, -length_needle]``; ``None`` is a fifth of ``length``, at least 1.
      chars: The alphabet's size.

    Returns:
      inputs: The haystack and the needle.

    """
    if length_needle is None:
        length_needle = max(1, length // 5)
    elif length_needle < 0:
        length_needle = sampler.rng.randint(1, high=1 - length_needle)
    length_haystack = length - length_needle
    needle = sampler.random_string(length=length_needle, chars=chars)
    haystack = sampler.random_string(length=length_haystack, chars=chars)
    embed_pos = sampler.rng.choice(length_haystack - length_needle)
    haystack[embed_pos : embed_pos + length_needle] = needle
    return [haystack, needle]


def segments_data(
    sampler: Sampler,
    length: int,
    low: float = 0.0,
    high: float = 1.0,
) -> list[Value]:
    """Draw two segments that intersect with probability one half (``SegmentsSampler``).

    Args:
      sampler: Draws from its generator.
      length: Ignored; two segments have four endpoints.
      low: The coordinates' least value.
      high: One past their greatest.

    Returns:
      inputs: The endpoints' x and y coordinates.

    Raises:
      ValueError: The square of ``high - low`` is 0, so no two segments cross.

    """
    del length
    width = float(high) - float(low)
    if width * width == 0.0:
        raise ValueError(f"Range [{low}, {high}) is too small for segments to cross.")
    coin_flip = sampler.rng.binomial(1, 0.5)
    xs = sampler.random_sequence(length=4, low=low, high=high)
    ys = sampler.random_sequence(length=4, low=low, high=high)
    while _intersect(xs, ys) != coin_flip:
        xs = sampler.random_sequence(length=4, low=low, high=high)
        ys = sampler.random_sequence(length=4, low=low, high=high)
    return [xs, ys]


def convex_hull_data(
    sampler: Sampler,
    length: int,
    radius: float = 2.0,
    collinearity_resampling_attempts: int = 1000,
) -> list[Value]:
    """Draw points uniform over a disk, no three collinear (``ConvexHullSampler``).

    Args:
      sampler: Draws from its generator.
      length: Points.
      radius: The disk's radius.
      collinearity_resampling_attempts: Draws before giving up.

    Returns:
      inputs: The points' x and y coordinates.

    Raises:
      RuntimeError: Every attempt drew three collinear points.

    """
    for _ in range(collinearity_resampling_attempts):
        thetas = sampler.random_sequence(length=length, low=0.0, high=2.0 * np.pi)
        rs = radius * np.sqrt(sampler.random_sequence(length=length, low=0.0, high=1.0))
        xs = rs * np.cos(thetas) + 0.0
        ys = rs * np.sin(thetas) + 0.0
        points = np.stack([xs, ys], axis=1)
        if not any(
            _is_collinear(points[i, ...], points[j, ...], points[k, ...])
            for i, j, k in itertools.combinations(range(len(points)), 3)
        ):
            return [xs, ys]
    raise RuntimeError(
        f"Could not sample {length} stable points within "
        f"{collinearity_resampling_attempts} tries.",
    )


ALGORITHMS: Final[Mapping[str, tuple[Algorithm, SampleData]]] = MappingProxyType(
    {
        "insertion_sort": (sorting.insertion_sort, sorting_data),
        "bubble_sort": (sorting.bubble_sort, sorting_data),
        "heapsort": (sorting.heapsort, sorting_data),
        "quicksort": (sorting.quicksort, sorting_data),
        "quickselect": (searching.quickselect, sorting_data),
        "minimum": (searching.minimum, sorting_data),
        "binary_search": (searching.binary_search, search_data),
        "find_maximum_subarray_kadane": (
            divide_and_conquer.find_maximum_subarray_kadane,
            max_subarray_data,
        ),
        "matrix_chain_order": (dynamic_programming.matrix_chain_order, sorting_data),
        "lcs_length": (dynamic_programming.lcs_length, lcs_data),
        "optimal_bst": (dynamic_programming.optimal_bst, optimal_bst_data),
        "activity_selector": (greedy.activity_selector, activity_data),
        "task_scheduling": (greedy.task_scheduling, task_data),
        "dfs": (graphs.dfs, dfs_data),
        "topological_sort": (graphs.topological_sort, topo_data),
        "strongly_connected_components": (
            graphs.strongly_connected_components,
            scc_data,
        ),
        "articulation_points": (graphs.articulation_points, articulation_data),
        "bridges": (graphs.bridges, articulation_data),
        "bfs": (graphs.bfs, bfs_data),
        "mst_kruskal": (graphs_paths.mst_kruskal, mst_data),
        "mst_prim": (graphs_paths.mst_prim, bellman_ford_data),
        "bellman_ford": (graphs_paths.bellman_ford, bellman_ford_data),
        "dag_shortest_paths": (graphs_paths.dag_shortest_paths, dag_path_data),
        "dijkstra": (graphs_paths.dijkstra, bellman_ford_data),
        "floyd_warshall": (graphs_paths.floyd_warshall, floyd_warshall_data),
        "naive_string_matcher": (strings.naive_string_matcher, matcher_data),
        "kmp_matcher": (strings.kmp_matcher, matcher_data),
        "segments_intersect": (geometry.segments_intersect, segments_data),
        "graham_scan": (geometry.graham_scan, convex_hull_data),
        "jarvis_march": (geometry.jarvis_march, convex_hull_data),
    },
)
"""Each algorithm and its input distribution (``SAMPLERS``)."""


def build_sampler(
    name: str,
    num_samples: int,
    *,
    seed: int,
    length: int,
    kwargs: Mapping[str, object] = MappingProxyType({}),
    **options: Unpack[SamplerOptions],
) -> Sampler:
    """Return ``name``'s sampler, passing only the ``kwargs`` its distribution takes.

    Args:
      name: The algorithm.
      num_samples: Trajectories generated up front; negative samples on the fly.
      seed: The sampler's ``RandomState`` seed.
      length: The problem size.
      kwargs: Distribution settings; ones it does not take are ignored.
      **options: :class:`Sampler`'s max-step tracking; its defaults otherwise.

    Returns:
      sampler: The sampler.

    """
    algorithm, sample_data = ALGORITHMS[name]
    accepted = inspect.signature(sample_data).parameters
    return Sampler(
        algorithm,
        sample_data,
        num_samples,
        seed=seed,
        kwargs={"length": length} | {k: v for k, v in kwargs.items() if k in accepted},
        **options,
    )


def batch_io(traj_io: list[list[DataPoint]]) -> tuple[DataPoint, ...]:
    """Join each probe's one-sample batches along the batch axis (``_batch_io``)."""
    return tuple(
        replace(first, data=np.concatenate([sample[k].data for sample in traj_io]))
        for k, first in enumerate(traj_io[0])
    )


def batch_hints(
    traj_hints: list[list[DataPoint]],
    min_steps: int,
) -> tuple[tuple[DataPoint, ...], Array]:
    """Zero-pad each sample's hints to the longest and join them (``_batch_hints``).

    Args:
      traj_hints: Each sample's hints, ``[T_i, 1, ...]``.
      min_steps: The least time length padded to.

    Returns:
      hints: Each hint, float64 ``[T, B, ...]``.
      lengths: Each sample's time length, float64 ``[B]``.

    """
    max_steps = max(
        [min_steps, *(dp.data.shape[0] for hints in traj_hints for dp in hints)],
    )
    batched = [
        replace(dp, data=np.zeros((max_steps, len(traj_hints), *dp.data.shape[2:])))
        for dp in traj_hints[0]
    ]
    hint_lengths = np.zeros(len(traj_hints))
    for sample_idx, sample in enumerate(traj_hints):
        for k, dp in enumerate(sample):
            target = batched[k]
            length = dp.data.shape[0]
            target.data[:length, sample_idx : sample_idx + 1] = dp.data
            hint_lengths[sample_idx] = length
    return tuple(batched), hint_lengths


def subsample(
    trajectory: tuple[DataPoint, ...],
    idx: Ints,
    *,
    axis: int,
) -> tuple[DataPoint, ...]:
    """Take ``idx`` along ``axis`` of every probe (``_subsample_data``)."""
    return tuple(
        replace(dp, data=np.take(dp.data, idx, axis=axis)) for dp in trajectory
    )


def permutations(probes: tuple[DataPoint, ...]) -> tuple[DataPoint, ...]:
    """Split each should-be permutation into a permutation pointer and its first node.

    The reference's ``_preprocess_permutations`` with ``enforce_permutations``.

    Args:
      probes: A stage's probes.

    Returns:
      probes: The same, each ``SHOULD_BE_PERMUTATION`` replaced by a
        ``PERMUTATION_POINTER`` and a ``<name>_mask`` ``MASK_ONE``.

    """
    output: list[DataPoint] = []
    for x in probes:
        if x.type_ != Type.SHOULD_BE_PERMUTATION:
            output.append(x)
            continue
        new_x, mask = predecessor_to_cyclic_predecessor_and_first(x.data)
        output.append(replace(x, type_=Type.PERMUTATION_POINTER, data=new_x))
        output.append(
            DataPoint(
                name=f"{x.name}_mask",
                location=x.location,
                type_=Type.MASK_ONE,
                data=mask,
            ),
        )
    return tuple(output)


def permutations_spec(spec: Spec) -> Spec:
    """Return ``spec`` with each should-be permutation split as :func:`permutations` does.

    Args:
      spec: An algorithm's spec.

    Returns:
      spec: The same, each node ``SHOULD_BE_PERMUTATION`` a
        ``PERMUTATION_POINTER`` followed by its ``<name>_mask`` ``MASK_ONE``.

    """
    new_spec: dict[str, tuple[Stage, Location, Type]] = {}
    for k, (stage, loc, t) in spec.items():
        if loc == Location.NODE and t == Type.SHOULD_BE_PERMUTATION:
            new_spec[k] = (stage, loc, Type.PERMUTATION_POINTER)
            new_spec[f"{k}_mask"] = (stage, loc, Type.MASK_ONE)
        else:
            new_spec[k] = (stage, loc, t)
    return MappingProxyType(new_spec)


def process_permutations(feedback: Feedback) -> Feedback:
    """Apply :func:`permutations` to the inputs, hints, and outputs (``process_permutations``).

    Args:
      feedback: A batch.

    Returns:
      feedback: The batch, its permutations split.

    """
    features = feedback.features
    return Feedback(
        features=replace(
            features,
            inputs=permutations(features.inputs),
            hints=permutations(features.hints),
        ),
        outputs=permutations(feedback.outputs),
    )


def pred_as_input_spec(spec: Spec) -> Spec:
    """Return ``spec`` with the ``pred_h`` hint made a ``pred`` input, in its place.

    Args:
      spec: An algorithm's spec.

    Returns:
      spec: The same, ``pred_h`` renamed ``pred``, a node pointer input.

    """
    return MappingProxyType(
        {
            ("pred" if k == "pred_h" else k): (
                (Stage.INPUT, Location.NODE, Type.POINTER) if k == "pred_h" else v
            )
            for k, v in spec.items()
        },
    )


def process_pred_as_input(feedback: Feedback) -> Feedback:
    """Move the constant ``pred_h`` hint to a ``pred`` input (``process_pred_as_input``).

    Args:
      feedback: A batch.

    Returns:
      feedback: The batch, ``pred`` appended to its inputs.

    Raises:
      ValueError: ``pred_h`` changes along a trajectory.

    """
    features = feedback.features
    pred_h = next((h for h in features.hints if h.name == "pred_h"), None)
    if pred_h is None:
        return feedback
    for i in range(len(features.lengths)):
        length = int(features.lengths[i, ...])
        if np.any(np.not_equal(pred_h.data[1:length, i], pred_h.data[0, i, ...])):
            raise ValueError("pred_h changes along a trajectory.")
    pred = DataPoint(
        name="pred",
        location=pred_h.location,
        type_=pred_h.type_,
        data=pred_h.data[0, ...],
    )
    return replace(
        feedback,
        features=replace(
            features,
            inputs=(*features.inputs, pred),
            hints=tuple(h for h in features.hints if h.name != "pred_h"),
        ),
    )


def random_pos(feedback: Feedback, rng: np.random.RandomState) -> Feedback:
    """Replace the evenly spaced ``pos`` with sorted uniform draws (``process_random_pos``).

    Each run of positions starting at a 0 (the two strings of a string
    algorithm, or the whole graph) is redrawn and sorted on its own.

    Args:
      feedback: A batch.
      rng: The run's generator.

    Returns:
      feedback: The batch with its new ``pos``.

    """
    inputs = feedback.features.inputs
    (pos,) = (x for x in inputs if x.name == "pos")
    batch_size, num_nodes = pos.data.shape
    unsorted = rng.uniform(size=(batch_size, num_nodes))
    new_pos: list[Floats] = []
    for i in range(batch_size):
        (split,) = np.where(np.equal(pos.data[i, ...], 0))
        split = np.concatenate([split, [num_nodes]])
        new_pos.append(
            np.concatenate(
                [
                    np.sort(unsorted[i, split[j] : split[j + 1]])
                    for j in range(len(split) - 1)
                ],
            ),
        )
    pos = replace(pos, data=np.array(new_pos))
    return replace(
        feedback,
        features=replace(
            feedback.features,
            inputs=tuple(pos if x.name == "pos" else x for x in inputs),
        ),
    )


def _intersect(xs: Floats, ys: Floats) -> int:
    """Whether segments 0-1 and 2-3 cross, collinearity ignored (``intersect``)."""
    return int(
        _ccw(xs, ys, (0, 2, 3)) != _ccw(xs, ys, (1, 2, 3))
        and _ccw(xs, ys, (0, 1, 2)) != _ccw(xs, ys, (0, 1, 3)),
    )


def _ccw(xs: Floats, ys: Floats, abc: tuple[int, int, int]) -> bool:
    """Whether ``a, b, c`` turn counter-clockwise (``ccw``)."""
    a, b, c = abc
    xa, xb, xc = xs.item(a), xs.item(b), xs.item(c)
    ya, yb, yc = ys.item(a), ys.item(b), ys.item(c)
    return (yc - ya) * (xb - xa) > (yb - ya) * (xc - xa)


def _is_collinear(p1: Floats, p2: Floats, p3: Floats) -> bool:
    """Whether three points are collinear within 1e-12 (``_is_collinear``)."""
    v_1 = p2 - p1
    v_2 = p3 - p1
    cross = v_1[..., 0] * v_2[..., 1] - v_1[..., 1] * v_2[..., 0]
    return bool(abs(cross) < 1e-12)
