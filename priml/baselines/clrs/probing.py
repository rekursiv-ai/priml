"""Probes: an algorithm's recorded inputs, outputs, and per-step hints.

A port of google-deepmind/clrs ``clrs/_src/probing.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). The arrays are NumPy's, as the
reference's are: the algorithms that fill them run in NumPy on draws from a
NumPy ``RandomState``, and every value and dtype here must equal theirs.

An algorithm pushes one snapshot of its inputs, one per step of its hints,
and one of its outputs; :meth:`Probes.finalize` stacks the hints on a leading
time axis and :meth:`Probes.split_stages` returns each stage's probes in the
spec's order, each with a batch axis of one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

from priml.baselines.clrs.specs import MASKED, POSITIVE, Location, Stage, Type


if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from priml.baselines.clrs.specs import Spec


# Shapes typed as integers, so ``a.shape[0]`` is an ``int``, not ``Any``.
type Array = np.ndarray[tuple[int, ...], np.dtype[np.bool | np.number]]
"""A probe's values: booleans or numbers, of the dtype the algorithm produced."""

type Floats = np.ndarray[tuple[int, ...], np.dtype[np.float64]]
"""Real values: keys, weights, coordinates, masks."""

type Ints = np.ndarray[tuple[int, ...], np.dtype[np.int64]]
"""Integer values: positions, pointers, characters, deadlines."""

type Value = Array | float | int
"""One snapshot of one probe: an array, or a graph-level number."""


@dataclass(slots=True, kw_only=True)
class DataPoint:
    """One probe's values for a batch (``probing.DataPoint``)."""

    name: str
    location: Location
    type_: Type
    data: Array


class ProbeError(Exception):
    """A probe was pushed, finalized, or read out of order or with bad values."""


class Probes:
    """Each stage's probes of one algorithm run (``ProbesDict``)."""

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.values: dict[str, list[Value]] = {name: [] for name in spec}
        """Each probe's pushed snapshots, in order."""
        self.final: dict[str, Array] = {}
        """Each probe's stacked values, once finalized."""

    def push(self, stage: Stage, probe: Mapping[str, Value]) -> None:
        """Record one snapshot of every probe of ``stage``; extra names are ignored.

        Args:
          stage: The stage pushed.
          probe: A value for each of the stage's probes, at least.

        Raises:
          ProbeError: A probe of ``stage`` is missing, or the probes are final.

        """
        for loc in Location:
            for name, (s, location, _) in self.spec.items():
                if s != stage or location != loc:
                    continue
                if name not in probe:
                    raise ProbeError(f"Missing probe for {name}.")
                if self.final:
                    raise ProbeError("Attempting to push to finalized `ProbesDict`.")
                self.values[name].append(probe[name])

    def finalize(self) -> None:
        """Stack each hint on a time axis; squeeze each input's and output's one snapshot.

        Raises:
          ProbeError: The probes are already final.

        """
        if self.final:
            raise ProbeError("Attempting to re-finalize a finalized `ProbesDict`.")
        for name, (stage, _, _) in self.spec.items():
            data = self.values[name]
            if stage == Stage.HINT:
                self.final[name] = np.stack([np.asarray(v) for v in data])
            else:
                self.final[name] = np.squeeze(np.array(data))

    def split_stages(self) -> tuple[list[DataPoint], list[DataPoint], list[DataPoint]]:
        """Return the inputs, outputs, and hints, each with a batch axis of one.

        Returns:
          inputs: Input probes, in spec order, ``[1, ...]``.
          outputs: Output probes, ``[1, ...]``.
          hints: Hint probes, ``[T, 1, ...]``.

        Raises:
          ProbeError: The probes are not final, or a mask or one-hot is malformed.

        """
        stages: dict[Stage, list[DataPoint]] = {stage: [] for stage in Stage}
        for name, (stage, loc, t) in self.spec.items():
            if name not in self.final:
                raise ProbeError(
                    f'Invalid `data` for probe "{name}". '
                    "Did you forget to call `probing.finalize`?",
                )
            data = self.final[name]
            _check(name, t, data)
            axis = 1 if stage == Stage.HINT else 0
            stages[stage].append(
                DataPoint(
                    name=name,
                    location=loc,
                    type_=t,
                    data=np.expand_dims(data, axis),
                ),
            )
        return stages[Stage.INPUT], stages[Stage.OUTPUT], stages[Stage.HINT]


def array(a_pos: Ints) -> Ints:
    """Return each position's predecessor in ``a_pos``'s order (``array``)."""
    probe = np.arange(a_pos.shape[0])
    for i in range(1, a_pos.shape[0]):
        probe[a_pos[i]] = a_pos[i - 1]
    return probe


def array_cat(a: NDArray[np.integer], n: int) -> Floats:
    """Return ``a`` one-hot over ``n`` classes (``array_cat``).

    Args:
      a: Each element's class.
      n: The class count.

    Returns:
      one_hot: ``[len(a), n]``.

    Raises:
      ProbeError: ``n`` is not positive.

    """
    if n <= 0:
        raise ProbeError(f"array_cat needs a positive class count, not {n}.")
    probe = np.zeros((len(a), n))
    for i in range(len(a)):
        probe[i, a[i]] = 1
    return probe


def heap(a_pos: Ints, heap_size: int) -> Ints:
    """Return each heap slot's parent, positions in ``a_pos``'s order (``heap``).

    Args:
      a_pos: The node in each slot.
      heap_size: Slots in the heap.

    Returns:
      parents: Each node's parent's node; outside the heap, itself.

    Raises:
      ProbeError: ``heap_size`` is not positive.

    """
    if heap_size <= 0:
        raise ProbeError(f"heap needs a positive size, not {heap_size}.")
    probe = np.arange(a_pos.shape[0])
    for i in range(1, heap_size):
        probe[a_pos[i]] = a_pos[(i - 1) // 2]
    return probe


def graph(a: NDArray[np.float64 | np.int64]) -> Floats:
    """Return ``a``'s adjacency with self-loops, as floats (``graph``)."""
    return cast(Floats, np.not_equal(a + np.eye(len(a)), 0).astype(np.float64))


def mask_one(i: int | np.integer, n: int | np.integer) -> Floats:
    """Return the one-hot of ``i`` among ``n`` (``mask_one``)."""
    if n <= i:
        raise ProbeError(f"mask_one of {i} among {n}.")
    probe = np.zeros(n)
    probe[i] = 1
    return probe


def strings_id(t_pos: Ints, p_pos: Ints) -> Floats:
    """Return 0 on the text's nodes and 1 on the pattern's (``strings_id``)."""
    ids = np.concatenate([np.zeros(t_pos.shape[0]), np.ones(p_pos.shape[0])])
    return cast(Floats, ids)


def strings_pair(pair_probe: Floats) -> Floats:
    """Place an ``[n, m]`` text-by-pattern table in its ``[n + m]`` square (``strings_pair``).

    Args:
      pair_probe: The ``[n, m]`` table.

    Returns:
      square: The table at rows ``< n``, columns ``>= n``; zero elsewhere.

    """
    n, m = pair_probe.shape[0], pair_probe.shape[1]
    probe_ret = np.zeros((n + m, n + m))
    for i in range(n):
        for j in range(m):
            probe_ret[i, j + n] = pair_probe[i, j]
    return probe_ret


def strings_pair_cat(pair_probe: Floats, nb_classes: int) -> Floats:
    """Place a categorical table in its square, unused cells masked (``strings_pair_cat``).

    Args:
      pair_probe: The ``[n, m]`` table of classes.
      nb_classes: The class count.

    Returns:
      square: ``[n + m, n + m, nb_classes + 1]`` one-hots; the extra class
        marks cells outside the table ``MASKED``.

    Raises:
      ProbeError: ``nb_classes`` is not positive.

    """
    if nb_classes <= 0:
        raise ProbeError(f"strings_pair_cat needs positive classes, not {nb_classes}.")
    n, m = pair_probe.shape[0], pair_probe.shape[1]
    probe_ret = np.zeros((n + m, n + m, nb_classes + 1))
    for i in range(n):
        for j in range(m):
            probe_ret[i, j + n, int(pair_probe.item(i, j))] = POSITIVE
    for i_1 in range(n):
        for i_2 in range(n):
            probe_ret[i_1, i_2, nb_classes] = MASKED
    for j_1 in range(m):
        for x in range(n + m):
            probe_ret[j_1 + n, x, nb_classes] = MASKED
    return probe_ret


def strings_pi(t_pos: Ints, p_pos: Ints, pi: Ints) -> Ints:
    """Return the pattern's prefix pointers, offset past the text (``strings_pi``)."""
    probe = np.arange(t_pos.shape[0] + p_pos.shape[0])
    for j in range(p_pos.shape[0]):
        probe[t_pos.shape[0] + p_pos[j]] = t_pos.shape[0] + pi[p_pos[j]]
    return probe


def strings_pos(t_pos: Ints, p_pos: Ints) -> Floats:
    """Return each string's positions scaled to ``[0, 1)``, text then pattern (``strings_pos``)."""
    probe_t = t_pos / t_pos.shape[0]
    probe_p = p_pos / p_pos.shape[0]
    return cast(Floats, np.concatenate([probe_t, probe_p]))


def strings_pred(t_pos: Ints, p_pos: Ints) -> Ints:
    """Return each string's predecessor pointers, text then pattern (``strings_pred``).

    Args:
      t_pos: The text's positions.
      p_pos: The pattern's.

    Returns:
      pointers: Each node's predecessor within its string; a first, itself.

    """
    probe = np.arange(t_pos.shape[0] + p_pos.shape[0])
    for i in range(1, t_pos.shape[0]):
        probe[t_pos[i]] = t_pos[i - 1]
    for j in range(1, p_pos.shape[0]):
        probe[t_pos.shape[0] + p_pos[j]] = t_pos.shape[0] + p_pos[j - 1]
    return probe


def predecessor_to_cyclic_predecessor_and_first(pointers: Array) -> tuple[Array, Array]:
    """Return a linear order's cyclic permutation matrix and its first node.

    The reference computes this in JAX (``jnp.vectorize`` over the leading
    axes, ``jax.nn.one_hot`` in float32); every value is 0 or 1, so float32
    NumPy gives the same bits.

    Args:
      pointers: ``[..., N]`` predecessors; the first node points to itself.

    Returns:
      permutation: ``[..., N, N]`` float32 one-hots; the first node points to
        the last.
      first: ``[..., N]`` float32 one-hot of the first node.

    """
    nb_nodes = pointers.shape[-1]
    one_hot = np.equal(pointers[..., None], np.arange(nb_nodes)).astype(np.float32)
    last = one_hot.sum(-2).argmin(-1)
    first = np.diagonal(one_hot, axis1=-2, axis2=-1).argmax(-1)
    mask = np.equal(first[..., None], np.arange(nb_nodes)).astype(np.float32)
    last_hot = np.equal(last[..., None], np.arange(nb_nodes)).astype(np.float32)
    one_hot += mask[..., None] * last_hot[..., None, :]
    one_hot -= mask[..., None] * mask[..., None, :]
    return one_hot, mask


def _check(name: str, t: Type, data: Array) -> None:
    """Refuse a mask, one-hot, or categorical with a value other than 0, 1, or -1."""
    if t not in (Type.MASK, Type.MASK_ONE, Type.CATEGORICAL):
        return
    if not np.all(np.isin(data, (0, 1, -1))):
        raise ProbeError(f'0|1|-1 `data` for probe "{name}"')
    if t != Type.MASK and not np.all(np.equal(np.sum(np.abs(data), -1), 1)):
        raise ProbeError(f'Expected one-hot `data` for probe "{name}"')
