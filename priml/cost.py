"""Whole-invocation cost of a model, traced from what torch dispatches.

:func:`cost` builds the module a config makes on ``meta``, runs one forward
and one backward on fake tensors, and counts every dispatched aten op. Host
inputs are faked on ``cpu:1``, so the trace also checks placement: a tensor
the model leaves on the host, in either pass, raises :class:`MixedDeviceError`
as an accelerator would; :func:`mixed_devices` turns torch's device-mismatch
errors into one naming the model line, for any harness that runs code on fake
devices. Work is attributed to six kernel silos, one per roofline regime:

- ``matmul``: any op with a FLOP formula in torch's registry (mm, bmm, addmm,
  convolution, sdpa). A custom op joins it by
  :func:`torch.utils.flop_counter.register_flop_formula`.
- ``elementwise``: every op not named below; one FLOP per floating output
  element.
- ``reduction``: sum, mean, max, softmax and their kin; one FLOP per input
  element.
- ``selection``: gather, index, scatter, embedding; no FLOPs.
- ``sort``: sort, argsort, topk; no FLOPs.
- ``copy``: ops that only move values (cast, copy, clone, cat, pad, fill);
  no FLOPs, bounded by bandwidth alone.

``bytes`` count every tensor an op reads or writes, each at its own dtype, so
traffic reads per dtype; views and allocations move nothing. These are the
operands torch dispatches, not HBM traffic: a fused kernel that keeps an
intermediate on chip still counts it.

A :class:`Cost` is a sparse table over ``measure x phase x kernel x dtype``,
with integer counts for one invocation, plus the parameters it owns.
:class:`Report` is the separate floating table for derived ratios, ceilings,
and utilization.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    cast,
    overload,
    override,
    runtime_checkable,
)

import math
import traceback

from configgle import Makeable
from torch import Tensor, nn
from torch._dynamo.source import LocalSource
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorDeviceMismatchError,
    FakeTensorMode,
)
from torch.distributed._tools.mem_tracker import MemTracker
from torch.fx.experimental.symbolic_shapes import (
    DimDynamic,
    GuardOnDataDependentSymNode,
    ShapeEnv,
    StatelessSymbolicContext,
)
from torch.multiprocessing.reductions import StorageWeakRef
from torch.optim import Optimizer
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves, tree_map
from torch.utils.flop_counter import flop_registry, shape_wrapper

import sympy
import torch

from priml.optimizers.composite import build_optimizer


if TYPE_CHECKING:
    from collections.abc import Generator

    from torch._ops import OpOverload

    from priml.train.custom_types import ParallelStrategyProtocol

__all__ = [
    "COLLECTIVES",
    "KERNELS",
    "MEASURES",
    "MEMORY",
    "PHASES",
    "Axis",
    "Collective",
    "Cost",
    "CostFormula",
    "Device",
    "Index",
    "Kernel",
    "Key",
    "Measure",
    "MixedDeviceError",
    "Phase",
    "Report",
    "cost",
    "duration",
    "intensity",
    "location",
    "mixed_devices",
    "nbytes",
    "occupancy",
    "peak",
    "register_reference",
    "resolve_dtype",
    "ring_bytes",
    "utilization",
]


type Measure = Literal["flops", "bytes"]
type Phase = Literal["primal", "adjoint", "step"]
type Kernel = Literal["matmul", "elementwise", "reduction", "selection", "sort", "copy"]
type Collective = Literal["all_reduce", "all_gather", "reduce_scatter"]
type Axis = str | torch.dtype
type Key = tuple[Axis, Axis, Axis, Axis]
"""Every axis of a four-axis table named, in any order: reads one value."""
type Index = Axis | tuple[Axis] | tuple[Axis, Axis] | tuple[Axis, Axis, Axis]
"""Fewer than four axes, in any order: reads a sub-table, or a three-axis report's value."""

_COST_AXES: Final = ("measure", "phase", "kernel", "dtype")
_REPORT_AXES: Final = ("phase", "kernel", "dtype")
MEASURES: Final = ("flops", "bytes")
_REPORT_MEASURES: Final = (*MEASURES, "intensity", "memory", "capacity", "occupancy")
PHASES: Final = ("primal", "adjoint", "step")
KERNELS: Final = ("matmul", "elementwise", "reduction", "selection", "sort", "copy")
COLLECTIVES: Final = ("all_reduce", "all_gather", "reduce_scatter")
"""Kernel-axis values for traffic between ranks; they move bytes, not FLOPs."""
MEMORY: Final = (
    "parameter",
    "buffer",
    "gradient",
    "optimizer",
    "activation",
    "input",
    "temporary",
)
"""What holds a device's peak memory, in :attr:`Cost.memory`."""
DTYPE_ALIASES: Final[Mapping[str, torch.dtype]] = {
    "bf16": torch.bfloat16,
    "f16": torch.float16,
    "f32": torch.float32,
    "f64": torch.float64,
    "fp8e4m3": torch.float8_e4m3fn,
    "fp8e5m2": torch.float8_e5m2,
    "fp4": torch.float4_e2m1fn_x2,
}
"""Short dtype spellings an index accepts and a grid header prints."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Cost:
    """Whole-invocation cost of one module: a sparse table plus ownership.

    ``cells`` is a ``measure x phase x kernel x dtype`` grid of integer counts;
    a cell never written is zero. Index with axis values in any order -- each
    value names its own axis, since measures, phases, kernels and dtypes never
    collide -- and get the count when all four are named, else the sub-table
    over the axes left. A combination no cell holds is an empty table, i.e.
    zero. A sub-table keeps its ``axes``, so it answers as a full one does,
    empty or not: a value that names no axis it has (``"gemm"``), or two
    values on one axis, is a ``KeyError``, and so is naming every axis of a
    sub-table, whose count is its :meth:`sum`.

    The three ownership fields are not per cell: a slice owns nothing; they
    add under ``+`` and scale only by ``copies`` in :meth:`tile`. ``memory``
    is not per cell either: under ``+`` every category adds but a temporary,
    which is freed before the next invocation and so takes the larger; in
    :meth:`tile` what is owned scales by ``copies``, what each execution
    keeps for its backward by ``repetitions``, and a temporary not at all.
    """

    cells: Mapping[tuple[object, ...], int] = field(
        default_factory=dict[tuple[object, ...], int],
    )
    """Nonzero integer invocation counts; zeros are dropped on construction."""

    axes: tuple[str, ...] = field(default=(), compare=False)
    """Each key position's axis; read from the cells, or all four when empty."""

    params: int = 0
    """Parameters the module owns."""

    params_active: int = 0
    """Parameters this invocation reads; fewer than ``params`` when routed."""

    bytes_state: int = 0
    """Bytes of state carried to the next invocation."""

    memory: Mapping[str, int] = field(default_factory=dict[str, int])
    """Bytes live at the invocation's peak, by :data:`MEMORY` category."""

    def __post_init__(self) -> None:
        for key, value in self.cells.items():
            if "intensity" in key:
                raise ValueError("Cost cells cannot contain reporting intensity.")
            _validate_nonnegative_integer("cell", value)
        _validate_nonnegative_integer("params", self.params)
        _validate_nonnegative_integer("params_active", self.params_active)
        _validate_nonnegative_integer("bytes_state", self.bytes_state)
        for category, value in self.memory.items():
            if category not in MEMORY:
                raise KeyError(
                    f"{category!r} is not a memory category; one of {MEMORY}.",
                )
            _validate_nonnegative_integer("memory", value)
        if not self.axes:
            object.__setattr__(self, "axes", _key_axes(self.cells, _COST_AXES))
        object.__setattr__(
            self,
            "cells",
            MappingProxyType(
                {key: value for key, value in self.cells.items() if value != 0},
            ),
        )
        object.__setattr__(
            self,
            "memory",
            MappingProxyType(
                {key: value for key, value in self.memory.items() if value != 0},
            ),
        )

    @overload
    def __getitem__(self, index: Key) -> int: ...
    @overload
    def __getitem__(self, index: Index) -> Cost: ...
    def __getitem__(self, index: Key | Index) -> int | Cost:
        parts = index if isinstance(index, tuple) else (index,)
        return self._select([_canonical(p) for p in parts])

    def _select(self, wanted: list[object]) -> int | Cost:
        if "intensity" in wanted:
            raise KeyError("'intensity' is a reporting-only measure")
        if not wanted:
            return self
        fixed = _fixed_positions(self.axes, wanted, reads=len(_COST_AXES))
        if len(fixed) == len(self.axes):
            return self.cells.get(tuple(fixed[i] for i in range(len(self.axes))), 0)
        keep = [i for i in range(len(self.axes)) if i not in fixed]
        return Cost(
            cells={
                tuple(key[i] for i in keep): value
                for key, value in self.cells.items()
                if all(key[i] == want for i, want in fixed.items())
            },
            axes=tuple(self.axes[i] for i in keep),
        )

    def only(self, value: Axis) -> Cost:
        """Keep the cells at one axis value, the axis included, owning nothing.

        Where ``cost["primal"]`` drops the phase axis, ``cost.only("primal")``
        keeps it, so the result still adds to a full table: a layer whose
        primal runs three times and adjoint once is
        ``c + c.only("primal").tile(2)``.

        Args:
          value: A measure, phase, kernel, dtype or device the table's keys hold.

        Returns:
          kept: The matching cells at their original keys.

        Raises:
          KeyError: ``value`` names no axis.

        """
        want = _canonical(value)
        axis = _position(self.axes, want)
        return Cost(
            cells={key: v for key, v in self.cells.items() if key[axis] == want},
            axes=self.axes,
        )

    def relabel(self, value: Axis) -> Cost:
        """Move every cell to ``value`` on its axis, owning nothing.

        A frozen layer's adjoint is its input gradient alone, the primal's
        size: ``c.only("primal") + c.only("primal").relabel("adjoint")``.

        Args:
          value: A measure, phase, kernel, dtype or device.

        Returns:
          moved: The cells with that axis rewritten; colliding cells add.

        Raises:
          KeyError: ``value`` names no axis.

        """
        want = _canonical(value)
        axis = _position(self.axes, want)
        merged: dict[tuple[object, ...], int] = {}
        for key, cell_value in self.cells.items():
            moved = (*key[:axis], want, *key[axis + 1 :])
            merged[moved] = merged.get(moved, 0) + cell_value
        return Cost(cells=merged, axes=self.axes)

    def sum(self) -> int:
        """Total over every cell."""
        return sum(self.cells.values())

    def __add__(self, other: Cost) -> Cost:
        merged = dict(self.cells)
        for key, value in other.cells.items():
            merged[key] = merged.get(key, 0) + value
        held = dict(self.memory)
        for category, value in other.memory.items():
            mine = held.get(category, 0)
            held[category] = (
                max(mine, value) if category == "temporary" else mine + value
            )
        return Cost(
            cells=merged,
            params=self.params + other.params,
            params_active=self.params_active + other.params_active,
            bytes_state=self.bytes_state + other.bytes_state,
            memory=held,
        )

    def tile(self, repetitions: int, *, copies: int = 1) -> Cost:
        """Repeat an invocation an integer number of times.

        Execution repetitions and parameter copies are independent: a shared
        child may run repeatedly while its parameters remain owned once.

        Args:
          repetitions: Number of concrete executions represented by ``self``.
          copies: Number of parameter copies represented by ``self``.

        Returns:
          tiled: Counts and carried state scaled by ``repetitions``; ownership
            scaled by ``copies``.

        Raises:
          TypeError: A repetition or copy count is not an integer.
          ValueError: A repetition or copy count is negative.

        """
        _validate_integer("repetitions", repetitions)
        _validate_integer("copies", copies)
        if repetitions < 0 or copies < 0:
            raise ValueError("repetitions and copies must be nonnegative.")
        scale = {
            "activation": repetitions,
            "input": repetitions,
            "temporary": min(repetitions, 1),
        }
        return Cost(
            cells={key: value * repetitions for key, value in self.cells.items()},
            params=copies * self.params,
            params_active=copies * self.params_active,
            bytes_state=self.bytes_state * repetitions,
            axes=self.axes,
            memory={
                category: value * scale.get(category, copies)
                for category, value in self.memory.items()
            },
        )

    @override
    def __hash__(self) -> int:
        return hash(
            (
                frozenset(self.cells.items()),
                self.params,
                self.params_active,
                self.bytes_state,
                frozenset(self.memory.items()),
            ),
        )

    @override
    def __repr__(self) -> str:
        held = (
            "\n"
            + _grid({(category, "memory"): v for category, v in self.memory.items()})
            if self.memory
            else ""
        )
        return (
            f"Cost(params={self.params}, params_active={self.params_active}, "
            f"bytes_state={self.bytes_state})\n{_grid(self.cells, derive_intensity=True)}"
            f"{held}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Floating reporting table derived from concrete execution counts.

    Indexed as :class:`Cost` is. The derived reports (:func:`intensity`,
    :func:`utilization`) and one device's ceilings (``peak()["h100"]``) have
    three axes and read a value when all three are named; :func:`peak` adds a
    device axis, so it reads one at four and a sub-table at three.
    """

    cells: Mapping[tuple[object, ...], float] = field(
        default_factory=dict[tuple[object, ...], float],
    )
    """Nonzero reporting values; zeros are dropped on construction."""

    axes: tuple[str, ...] = field(default=(), compare=False)
    """Each key position's axis; read from the cells, or a derived report's when empty."""

    def __post_init__(self) -> None:
        if not self.axes:
            object.__setattr__(self, "axes", _key_axes(self.cells, _REPORT_AXES))
        object.__setattr__(
            self,
            "cells",
            MappingProxyType(
                {key: float(value) for key, value in self.cells.items() if value != 0},
            ),
        )

    @overload
    def __getitem__(self, index: Key) -> float: ...
    @overload
    def __getitem__(self, index: tuple[Axis, Axis, Axis]) -> float | Report: ...
    @overload
    def __getitem__(self, index: Axis | tuple[Axis] | tuple[Axis, Axis]) -> Report: ...
    def __getitem__(self, index: Key | Index) -> float | Report:
        parts = index if isinstance(index, tuple) else (index,)
        return self._select([_canonical(part) for part in parts])

    def _select(self, wanted: list[object]) -> float | Report:
        if not wanted:
            return self
        fixed = _fixed_positions(self.axes, wanted, reads=len(_REPORT_AXES))
        if len(fixed) == len(self.axes):
            return self.cells.get(
                tuple(fixed[index] for index in range(len(self.axes))),
                0.0,
            )
        keep = [index for index in range(len(self.axes)) if index not in fixed]
        return Report(
            cells={
                tuple(key[index] for index in keep): value
                for key, value in self.cells.items()
                if all(key[index] == want for index, want in fixed.items())
            },
            axes=tuple(self.axes[index] for index in keep),
        )

    def sum(self) -> float:
        """Total over every reporting cell."""
        return sum(self.cells.values(), 0.0)

    @override
    def __repr__(self) -> str:
        return _grid(self.cells)


def resolve_dtype(dtype: torch.dtype | None) -> torch.dtype:
    """Return ``dtype``, or torch's default when a config left it ``None``."""
    return torch.get_default_dtype() if dtype is None else dtype


def nbytes(elements: int, dtype: torch.dtype | None) -> int:
    """Return the bytes ``elements`` values of ``dtype`` occupy.

    ``torch.float4_e2m1fn_x2`` packs two values into its one-byte element, so
    ``itemsize`` alone counts fp4 at twice its size.

    Args:
      elements: Values stored, not storage elements.
      dtype: Storage dtype; ``None`` is torch's default.

    Returns:
      nbytes: Whole storage elements' bytes; a partial element takes a whole one.

    """
    dt = resolve_dtype(dtype)
    per_element = 2 if dt == torch.float4_e2m1fn_x2 else 1
    return -(-elements // per_element) * dt.itemsize


@overload
def cost(
    config: Makeable[nn.Module],
    /,
    *inputs: object,
    keywords: Mapping[str, object] | None = None,
    dtype: torch.dtype | None = None,
    dynamic: None = None,
    optimizer: Makeable[Callable[..., Optimizer]] | None = None,
    memory: bool = False,
    parallelism: Makeable[ParallelStrategyProtocol] | None = None,
    mesh: Mapping[str, int] | None = None,
) -> Cost: ...
@overload
def cost(
    config: Makeable[nn.Module],
    /,
    *inputs: object,
    keywords: Mapping[str, object] | None = None,
    dtype: torch.dtype | None = None,
    dynamic: Mapping[str, tuple[int, int]],
    optimizer: Makeable[Callable[..., Optimizer]] | None = None,
    memory: bool = False,
    parallelism: Makeable[ParallelStrategyProtocol] | None = None,
    mesh: Mapping[str, int] | None = None,
) -> CostFormula: ...
def cost(
    config: Makeable[nn.Module],
    /,
    *inputs: object,
    keywords: Mapping[str, object] | None = None,
    dtype: torch.dtype | None = None,
    dynamic: Mapping[str, tuple[int, int]] | None = None,
    optimizer: Makeable[Callable[..., Optimizer]] | None = None,
    memory: bool = False,
    parallelism: Makeable[ParallelStrategyProtocol] | None = None,
    mesh: Mapping[str, int] | None = None,
) -> Cost | CostFormula:
    """Count one forward and one backward of the module ``config`` makes.

    Builds the module on ``meta`` and runs it on fake tensors, counting what
    torch dispatches, at no real compute. The fakes of host inputs live on
    ``cpu:1``, a device no host tensor is on, so combining one with a tensor
    the module made without naming its input's device fails, as on an
    accelerator. A module whose work depends on the values it reads (routing,
    ``nonzero``) is counted on a real run of these inputs instead, checked for
    placement only up to the first value read. Given ``dynamic``, the counts
    come back as a :class:`CostFormula` over the named input sizes.

    Args:
      config: Makes the module.
      *inputs: Positional forward arguments; tensors, alone or inside lists,
        tuples, dicts and dataclasses, are read for shape and dtype only;
        anything else is passed as is.
      keywords: Keyword forward arguments, read the same way; their sizes stay
        fixed in a formula.
      dtype: The autocast dtype; ``None`` runs without autocast.
      dynamic: Size names, each the ``(input, dim)`` of a positional tensor it
        measures.
      optimizer: An optimizer slot's config, as a train step holds it; one
        step of it is counted in phase ``step``. A warm-up step runs first, so
        the state its first step allocates is not counted, as the warm-up
        forward already keeps lazy caches out of the count.
      memory: Fill :attr:`Cost.memory` with the bytes live on the module's
        device at the trace's peak, forward through ``step``, by torch's
        ``MemTracker``; the host is not counted.
      parallelism: A parallel strategy's config whose class is a
        :class:`Placement`: its collectives join the cells, the ``step`` cells
        shrink to the rank's shard, and the memory becomes one rank's.
        ``inputs`` are then one rank's batch.
      mesh: The mesh's dimension sizes, ``{"dp": 8}``; needed with
        ``parallelism``.

    Returns:
      cost: The whole-invocation integer cost, or its formula.

    Raises:
      MixedDeviceError: The forward or backward combined tensors on different
        devices.
      ValueError: ``memory`` with ``dynamic``, or ``parallelism`` without
        ``mesh``.
      TypeError: ``parallelism`` makes no :class:`Placement`.

    """
    if memory and dynamic is not None:
        raise ValueError("memory is traced at concrete sizes; omit dynamic.")
    if parallelism is None:
        step = _Step(optimizer=optimizer, memory=memory)
    else:
        if mesh is None:
            raise ValueError("parallelism needs mesh, its dimension sizes.")
        strategy = parallelism.parent_class
        if not isinstance(strategy, Placement):
            name = strategy.__qualname__ if isinstance(strategy, type) else strategy
            raise TypeError(
                f"{name} has no collectives, rank_memory and shards; cost cannot "
                "place it.",
            )
        step = _Step(
            optimizer=optimizer,
            memory=memory,
            collectives=partial(strategy.collectives, parallelism, mesh=mesh),
            rank_memory=lambda module, held: strategy.rank_memory(
                parallelism,
                module,
                mesh,
                held,
            ),
            shards=strategy.shards(parallelism, mesh),
        )
    named = dict(keywords or {})
    if dynamic is None:
        return _trace(config, inputs, named, dtype, {}, step=step).concrete()
    return CostFormula(config, inputs, named, dtype, dynamic, step=step)


@runtime_checkable
class Placement(Protocol):
    """A parallel strategy's per-step traffic and per-rank memory, from its config.

    The strategy CLASS answers, through classmethods: building a strategy
    needs a live device mesh, which costing a placement must not.
    """

    def collectives(
        self,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """Bytes each rank sends per step, at collective kernels."""
        ...

    def rank_memory(
        self,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> Mapping[str, int]:
        """One rank's peak memory, given one device's for the whole model."""
        ...

    def shards(
        self,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Ranks each parameter is split across, so each steps that fraction."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class _Step:
    """What a trace runs and records beyond one forward and backward."""

    optimizer: Makeable[Callable[..., Optimizer]] | None
    memory: bool
    collectives: Callable[[nn.Module], Cost] | None = None
    """A :class:`Placement`'s traffic, bound to its config and mesh."""

    rank_memory: Callable[[nn.Module, Mapping[str, int]], Mapping[str, int]] | None = (
        None
    )
    """A :class:`Placement`'s per-rank memory, bound to its config and mesh."""

    shards: int = 1
    """Ranks each parameter is split across."""


class CostFormula:
    """Traced cost as integer polynomials in named input sizes.

    One symbolic trace gives a polynomial per cell, valid where the shape
    guards torch recorded hold. A size outside every traced region is traced
    once more and kept, so callers see one formula however many regions the
    model's branches create.
    """

    def __init__(
        self,
        config: Makeable[nn.Module],
        inputs: Sequence[object],
        keywords: Mapping[str, object],
        dtype: torch.dtype | None,
        dynamic: Mapping[str, tuple[int, int]],
        *,
        step: _Step,
    ) -> None:
        self.config = config
        self.inputs = tuple(inputs)
        self.keywords = dict(keywords)
        self.dtype = dtype
        self.dynamic = dict(dynamic)
        self.step = step
        self.pieces = [
            _trace(config, inputs, self.keywords, dtype, self.dynamic, step=step),
        ]

    def __call__(self, **sizes: int) -> Cost:
        """Evaluate at ``sizes``, one integer per name in ``dynamic``.

        Raises:
          TypeError: ``sizes`` names differ from ``dynamic``.
          ValueError: The work depends on input values and ``sizes`` lie
            outside the traced ones, so no example values exist there.

        """
        if sizes.keys() != self.dynamic.keys():
            raise TypeError(
                f"Formula takes sizes {sorted(self.dynamic)}, not {sorted(sizes)}.",
            )
        for piece in self.pieces:
            if piece.holds(sizes):
                return piece.at(sizes)
        unknown = ValueError(
            "The work depends on the inputs' values, so it is known only at the "
            f"traced sizes; trace real inputs at {sizes}.",
        )
        if self.pieces[0].measured:
            raise unknown
        inputs = list(self.inputs)
        for name, (index, dim) in self.dynamic.items():
            tensor = cast(Tensor, inputs[index])
            shape = list(tensor.shape)
            shape[dim] = sizes[name]
            inputs[index] = torch.empty(shape, dtype=tensor.dtype)
        piece = _trace(
            self.config,
            inputs,
            self.keywords,
            self.dtype,
            self.dynamic,
            step=self.step,
        )
        if piece.measured:
            raise unknown
        self.pieces.append(piece)
        return piece.at(sizes)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Traced:
    """One trace's cells: integers, or SymInts over the named sizes."""

    cells: Mapping[tuple[object, ...], int | torch.SymInt]
    params: int
    params_active: int
    values: Callable[..., Sequence[int]]
    """Each cell's count at keyword sizes, in ``cells`` order."""

    guards: Callable[..., Sequence[bool]]
    """Each recorded shape guard's truth at keyword sizes."""

    measured: bool
    """Counted on a real run: the work depends on these inputs' values."""

    memory: Mapping[str, int]

    def concrete(self) -> Cost:
        return Cost(
            cells={key: int(value) for key, value in self.cells.items()},
            params=self.params,
            params_active=self.params_active,
            memory=self.memory,
        )

    def holds(self, sizes: Mapping[str, int]) -> bool:
        return all(self.guards(**sizes))

    def at(self, sizes: Mapping[str, int]) -> Cost:
        return Cost(
            cells=dict(zip(self.cells, self.values(**sizes), strict=True)),
            params=self.params,
            params_active=self.params_active,
        )


_SILO_MEMBERS: Final[Mapping[Kernel, tuple[str, ...]]] = {
    "matmul": (
        "mm",
        "bmm",
        "addmm",
        "baddbmm",
        "addbmm",
        "convolution",
        "_convolution",
        "convolution_backward",
    ),
    "reduction": (
        "sum",
        "mean",
        "max",
        "min",
        "amax",
        "amin",
        "argmax",
        "argmin",
        "var",
        "var_mean",
        "std",
        "norm",
        "linalg_vector_norm",
        "logsumexp",
        "_softmax",
        "_log_softmax",
        "_softmax_backward_data",
        "_log_softmax_backward_data",
        "cumsum",
        "cumprod",
        "prod",
        "any",
        "all",
        "max_pool2d_with_indices",
        "max_pool2d_with_indices_backward",
        "avg_pool2d",
        "avg_pool2d_backward",
    ),
    "selection": (
        "index",
        "index_select",
        "gather",
        "scatter",
        "scatter_add",
        "index_add",
        "index_put",
        "index_put_",
        "_index_put_impl_",
        "index_add_",
        "scatter_",
        "scatter_add_",
        "embedding",
        "embedding_dense_backward",
        "embedding_backward",
        "take",
        "masked_select",
        "masked_scatter",
    ),
    "sort": ("sort", "argsort", "topk"),
    "copy": (
        "_to_copy",
        "copy",
        "copy_",
        "clone",
        "cat",
        "stack",
        "constant_pad_nd",
        "fill",
        "fill_",
        "zero_",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "full",
        "full_like",
        "new_zeros",
        "new_ones",
        "new_full",
        "scalar_tensor",
        "arange",
        "lift_fresh_copy",
        "_unsafe_view",
    ),
}
"""Aten op names by silo; an op with a FLOP formula is matmul, any other elementwise."""

_SILO_OPS: Final[Mapping[str, Kernel]] = {
    op: silo for silo, ops in _SILO_MEMBERS.items() for op in ops
}

_ALLOCATIONS: Final = frozenset(
    {
        "empty",
        "empty_like",
        "empty_strided",
        "new_empty",
        "new_empty_strided",
        "empty_permuted",
    },
)
"""Ops that reserve memory without writing values."""


def _convolution_backward_flops(
    grad_out_shape: tuple[int, ...],
    x_shape: tuple[int, ...],
    w_shape: tuple[int, ...],
    *args: object,
    **kwargs: object,
) -> int:
    # Torch's weight-gradient formula drops groups; the weight shape retains them.
    del kwargs
    transposed = args[4]
    output_mask = cast("Sequence[bool]", args[7])
    shape = x_shape if transposed else grad_out_shape
    products = shape[0] * math.prod(shape[2:]) * math.prod(w_shape)
    return 2 * products * (int(output_mask[0]) + int(output_mask[1]))


_FLOP_OVERRIDES: Final[Mapping[object, Callable[..., int]]] = {
    torch.ops.aten.convolution_backward: shape_wrapper(_convolution_backward_flops),
}


_REFERENCES: Final[dict[str, Callable[..., object]]] = {}
"""Custom ops counted as the torch ops of their reference implementation."""


def register_reference(op: str, reference: Callable[..., object]) -> Callable[[], None]:
    """Count every call of custom op ``op`` as the torch ops ``reference`` runs.

    A custom op hides its kernel from the trace; registering the torch
    implementation it replaces makes :func:`cost` count, op by op and kernel by
    kernel, what that implementation would, so a model costs the same whichever
    path it runs. ``reference`` takes the op's arguments and returns its outputs.

    Args:
      op: The op's qualified name, ``"namespace::name"``.
      reference: The torch implementation, called with the op's arguments.

    Returns:
      unregister: Restores the reference ``op`` had before this call, or none.

    """
    replaced = _REFERENCES.get(op)
    _REFERENCES[op] = reference
    return partial(_restore_reference, op, replaced)


def intensity(execution: Cost) -> Report:
    """Derive FLOP-per-byte reporting values from an execution cost.

    Args:
      execution: Concrete whole-invocation FLOP and byte counts.

    Returns:
      report: Floating intensity keyed by phase, kernel, and dtype.

    """
    flops = execution["flops"]
    moved = execution["bytes"]
    return Report(
        cells={
            key: _div(float(value), float(moved.cells.get(key, 0)))
            for key, value in flops.cells.items()
        },
        axes=flops.axes,
    )


type Device = Literal[
    "a100",
    "a100-40g",
    "a100-80g-pcie",
    "h100",
    "h100-pcie",
    "h200",
    "b200",
    "rtx5050",
    "rtx5070",
    "rtx5090",
    "rtxpro6000",
]

# Dense figures, one device, at FP32 accumulate (what training runs): TB/s, then
# tensor-core TFLOP/s by dtype, then the CUDA-core TFLOP/s every non-matmul silo
# runs at. Sparse (2:4) is twice these and is not what a dense model achieves. The
# ``float32`` tensor entry is TF32, what a matmul runs at under
# ``torch.backends.cuda.matmul.allow_tf32``.
#
# A bare name carries the form factor the entry above was sourced from, so
# ``"a100"`` stays the 80GB SXM and ``"h100"`` stays SXM5. SXM parts move more
# memory per second than the PCIe board of the same GPU, so naming the form is
# what selects the right ridge: a bare name is the fastest member of the family,
# and asking for a slower one is how you get the right answer for the card that
# is actually in the machine.
#
# A100 80GB SXM: https://www.nvidia.com/en-us/data-center/a100/ "Specifications";
#   the starred SXM column is "with sparsity", so each is halved (TF32 312 -> 156,
#   BF16 624 -> 312, INT8 1248 -> 624). No FP8. FP64 TC 19.5; FP32 CUDA 19.5.
# A100 80GB PCIe and A100 40GB (PCIe or SXM): NVIDIA A100 datasheet --
#   https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
#   1.935 TB/s HBM2e and 1.555 TB/s HBM2. Both share the die and tensor rates of
#   the 80GB SXM; compute is unaffected by the form factor, so only the bandwidth
#   differs.
# H100 SXM5: NVIDIA H100 Tensor Core GPU datasheet, "no sparsity" column
#   (FP64 TC 67 is not used; the vector rate is FP32 CUDA 67). Mirrored at
#   https://www.spheron.network/blog/nvidia-h100-specs/ "Throughput by Precision".
# H100 PCIe: the same datasheet's PCIe column --
#   https://www.arrow.com/globalecs-media/15wfdnib/h100-datasheet-2430615.pdf
#   -- whose starred tensor figures are "with sparsity", so each is halved (TF32
#   756 -> 378, BF16 1513 -> 756.5, FP8/INT8 3026 -> 1513); FP64 26, FP32 CUDA
#   51. The board clocks lower than SXM5, so its rates are NOT the SXM5 rates.
#   2.0 TB/s HBM2e is 60% of the SXM5 bandwidth.
# H200 SXM: same GH100 die and rates; 4.8 TB/s HBM3e from the same source.
# B200: HGX B200 PCF summary (8 GPUs) divided by 8 --
#   https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf
#   (FP4 72/8 = 9 PF, FP8 36/8 = 4.5, BF16 18/8 = 2.25, TF32 9/8 = 1.125,
#   FP32 600/8 = 75, FP64 296/8 = 37; sparse marketing halved). 8 TB/s HBM3e.
# RTX 5090, RTX 5070: NVIDIA RTX Blackwell GPU Architecture whitepaper --
#   https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
#   Table 3 (5090) and Table 6 (5070), the dense figure of each "x/y" pair, at
#   "with FP32 Accumulate". GeForce Blackwell halves FP16/FP8 tensor throughput
#   under FP32 accumulate (5090 FP16: 419 fp16-acc, 209.5 fp32-acc), so the
#   table's bf16 is half the "AI TOPS"-style number. INT8 has no accumulate
#   split and equals the FP8 fp16-acc rate. FP4 is only published at FP32 acc.
# RTX PRO 6000 Blackwell Workstation Edition: NVIDIA RTX PRO Blackwell GPU
#   Architecture whitepaper Table 4 --
#   https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf
#   Dense figures; RTX PRO does not halve under FP32 accumulate (503.8 both).
# RTX 5050: not in either whitepaper. NVIDIA's compare page --
#   https://www.nvidia.com/en-us/geforce/graphics-cards/compare/ -- gives 2560
#   CUDA cores (20 SMs), 2.57 GHz boost, 320 GB/s, 421 AI TOPS (FP4 sparse).
#   Every tensor row is the RTX 5070 row times the SM x clock ratio
#   20 x 2.57 / (48 x 2.512) = 0.4263: FP4 493.9 x 0.4263 = 210.5, twice which
#   is the published 421, so the scaling is consistent. FP32 is
#   2 x 2560 x 2.57 GHz = 13.2.
#
# Link is each device's GB/s to its peers in ONE direction, the bus bandwidth a
# ring collective is bounded by (nccl-tests doc/PERFORMANCE.md, "Bus
# Bandwidth"). Datasheets quote both directions summed, so each is halved:
# NVLink 600 (A100 SXM), 900 (H100/H200 SXM), 1800 (B200; the HGX page's
# "NVLink GPU-to-GPU Bandwidth" https://www.nvidia.com/en-us/data-center/hgx/);
# PCIe Gen4 x16 64 (A100 PCIe), Gen5 x16 128 (H100 PCIe, RTX 5070, 5090, PRO
# 6000), Gen5 x8 64 (RTX 5050, TechPowerUp's "Bus Interface"). A PCIe board's
# optional NVLink bridge is not assumed. Intra-node only: across nodes the NIC
# binds instead.
#
# Capacity is the datasheet's memory in GiB, as NVIDIA's "GB" of HBM and GDDR
# counts; the driver keeps some (an RTX 5090 here reports 33,733,804,032 bytes
# of 32 GiB). B200 is DGX B200's 1,440 GB over 8 GPUs. The 40GB A100 entry is
# the SXM part, whose NVLink a PCIe board lacks.
_DEVICES: Final[
    Mapping[Device, tuple[float, Mapping[torch.dtype, float], float, float, int]]
] = {
    "a100": (
        2.039,
        {
            torch.float64: 19.5,
            torch.float32: 156,
            torch.bfloat16: 312,
            torch.float16: 312,
            torch.int8: 624,
        },
        19.5,
        300,
        80,
    ),
    "a100-40g": (
        1.555,
        {
            torch.float64: 19.5,
            torch.float32: 156,
            torch.bfloat16: 312,
            torch.float16: 312,
            torch.int8: 624,
        },
        19.5,
        300,
        40,
    ),
    "a100-80g-pcie": (
        1.935,
        {
            torch.float64: 19.5,
            torch.float32: 156,
            torch.bfloat16: 312,
            torch.float16: 312,
            torch.int8: 624,
        },
        19.5,
        32,
        80,
    ),
    "h100": (
        3.35,
        {
            torch.float64: 34,
            torch.float32: 494,
            torch.bfloat16: 989,
            torch.float16: 989,
            torch.float8_e4m3fn: 1979,
            torch.float8_e5m2: 1979,
            torch.int8: 1979,
        },
        67,
        450,
        80,
    ),
    "h100-pcie": (
        2.0,
        {
            torch.float64: 26,
            torch.float32: 378,
            torch.bfloat16: 756.5,
            torch.float16: 756.5,
            torch.float8_e4m3fn: 1513,
            torch.float8_e5m2: 1513,
            torch.int8: 1513,
        },
        51,
        64,
        80,
    ),
    "h200": (
        4.8,
        {
            torch.float64: 34,
            torch.float32: 494,
            torch.bfloat16: 989,
            torch.float16: 989,
            torch.float8_e4m3fn: 1979,
            torch.float8_e5m2: 1979,
            torch.int8: 1979,
        },
        67,
        450,
        141,
    ),
    "b200": (
        8.0,
        {
            torch.float64: 37,
            torch.float32: 1125,
            torch.bfloat16: 2250,
            torch.float16: 2250,
            torch.float8_e4m3fn: 4500,
            torch.float8_e5m2: 4500,
            torch.int8: 4500,
            torch.float4_e2m1fn_x2: 9000,
        },
        75,
        900,
        180,
    ),
    "rtx5050": (
        0.320,
        {
            torch.float32: 13.2,
            torch.bfloat16: 26.3,
            torch.float16: 26.3,
            torch.float8_e4m3fn: 52.6,
            torch.float8_e5m2: 52.6,
            torch.int8: 105.3,
            torch.float4_e2m1fn_x2: 210.5,
        },
        13.2,
        32,
        8,
    ),
    "rtx5070": (
        0.672,
        {
            torch.float32: 30.9,
            torch.bfloat16: 61.7,
            torch.float16: 61.7,
            torch.float8_e4m3fn: 123.5,
            torch.float8_e5m2: 123.5,
            torch.int8: 246.9,
            torch.float4_e2m1fn_x2: 493.9,
        },
        30.9,
        64,
        12,
    ),
    "rtx5090": (
        1.792,
        {
            torch.float32: 104.8,
            torch.bfloat16: 209.5,
            torch.float16: 209.5,
            torch.float8_e4m3fn: 419,
            torch.float8_e5m2: 419,
            torch.int8: 838,
            torch.float4_e2m1fn_x2: 1676,
        },
        104.8,
        64,
        32,
    ),
    "rtxpro6000": (
        1.792,
        {
            torch.float32: 251.9,
            torch.bfloat16: 503.8,
            torch.float16: 503.8,
            torch.float8_e4m3fn: 1007.6,
            torch.float8_e5m2: 1007.6,
            torch.int8: 1007.6,
            torch.float4_e2m1fn_x2: 2015.2,
        },
        126.0,
        64,
        96,
    ),
}
"""``(TB/s, {dtype: TFLOP/s}, CUDA-core TFLOP/s, link GB/s, capacity GiB)`` per device."""


def peak() -> Report:
    """Return floating device ceilings and their arithmetic-intensity ridges.

    Keyed ``(device, dtype, measure, kernel)`` with measures ``flops`` (FLOP/s),
    ``bytes`` (B/s), and ``intensity`` (FLOP/B: the ridge). A ``matmul`` cell
    is the dense tensor-core peak for its dtype; every other silo runs on the
    CUDA cores at the FP32 vector rate regardless of dtype, index dtypes
    included, since a gather or a sort moves ``int64`` at the same rate.

    ``peak()["h100", torch.bfloat16]`` is one device at one dtype, measures by
    kernel. Sums across devices or dtypes rank alternatives and mean nothing.

    A device name may name its form factor: ``"h100-pcie"`` and ``"a100-40g"``
    price the board in the machine rather than the fastest member of the family.
    A bare name is the SXM part for the datacenter GPUs, which is the form the
    table was sourced from.

    Every cell also carries ``capacity``, the device's memory in bytes, which
    :func:`occupancy` divides by. A collective kernel (``all_reduce``,
    ``all_gather``, ``reduce_scatter``) has only ``bytes``: the B/s each rank
    sends to its peers in one direction, which :func:`duration` divides
    :func:`ring_bytes` by.

    Returns:
      peak: The floating datasheet table, owning nothing.

    """
    cells: dict[tuple[object, ...], float] = {}
    for device, (bandwidth, tensor, vector, link, capacity) in _DEVICES.items():
        for dtype in (*tensor, torch.int64, torch.int32, torch.bool):
            for kernel in (*KERNELS, *COLLECTIVES):
                cells[(device, dtype, "capacity", kernel)] = capacity * 2**30
                if kernel in COLLECTIVES:
                    cells[(device, dtype, "bytes", kernel)] = link * 1e9
                    continue
                rate = tensor.get(dtype) if kernel == "matmul" else vector
                if rate is None:
                    continue
                cells[(device, dtype, "flops", kernel)] = rate * 1e12
                cells[(device, dtype, "bytes", kernel)] = bandwidth * 1e12
                cells[(device, dtype, "intensity", kernel)] = rate / bandwidth
    return Report(cells=cells)


def utilization(
    cost: Cost,
    *,
    device: str | Report,
    duration_sec: float = math.inf,
) -> Report:
    """Report how well each whole invocation uses ``device``.

    Without ``duration_sec`` the answer is the invocation's intensity over the
    device ridge. With ``duration_sec`` the answer is achieved FLOP/s over the
    roofline ceiling that applies -- the lower of compute peak and intensity
    times bandwidth. This report intentionally returns float ratios.

    Args:
      cost: Whole-invocation cost at one concrete geometry.
      device: Device name or a single-device peak report, such as
        ``peak()["h100"]``, keyed by dtype, measure, and kernel.
      duration_sec: Wall seconds the invocation took, accelerator work
        complete; omit for the shape limit alone.

    Returns:
      ratio: At ``(phase, kernel, dtype)`` keys, owning nothing; ``inf`` where
        the device lists no peak for the cell.

    Raises:
      ValueError: ``duration_sec`` is not positive.

    """
    if math.isnan(duration_sec) or duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive; got {duration_sec}.")
    ceiling = (peak()[device] if isinstance(device, str) else device).cells
    ratios = intensity(cost).cells
    executed = cost["flops"]
    cells: dict[tuple[object, ...], float] = {}
    for key, flops in executed.cells.items():
        _, kernel, dtype = key
        compute = ceiling.get((dtype, "flops", kernel), 0.0)
        if math.isinf(duration_sec):
            ridge = ceiling.get((dtype, "intensity", kernel), 0.0)
            cells[key] = _div(ratios[key], ridge)
            continue
        bandwidth = ceiling.get((dtype, "bytes", kernel), 0.0)
        memory = ratios[key] * bandwidth
        achieved = flops / duration_sec
        cells[key] = _div(achieved, min(compute, memory))
    return Report(cells=cells, axes=executed.axes)


def ring_bytes(collective: Collective, size: int, *, ranks: int) -> int:
    """Return the bytes each rank sends to move ``size`` bytes by ``collective``.

    The bandwidth-optimal bound every point-to-point algorithm meets at best,
    and a ring meets exactly: an all-reduce sends ``2 (n - 1) / n`` of the
    array from each rank, an all-gather or reduce-scatter ``(n - 1) / n``.
    Divided by the link's one-way B/s it is the collective's time without its
    per-step latency.

    References:
      https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md
        NVIDIA, NCCL tests, "Bus Bandwidth".
      https://doi.org/10.1177/1094342005051521
        Thakur, Rabenseifner & Gropp (2005), Optimization of collective
        communication operations in MPICH.

    Args:
      collective: What the ranks do with the array.
      size: Bytes of the whole array: every rank's input to an all-reduce, the
        gathered output of an all-gather, the input of a reduce-scatter.
      ranks: Ranks taking part.

    Returns:
      sent: Bytes one rank sends, rounded up to a whole byte.

    """
    factor = 2 if collective == "all_reduce" else 1
    return -(-factor * (ranks - 1) * size // ranks)


def duration(cost: Cost, *, device: str | Report) -> Report:
    """Return each cell's roofline seconds on ``device``.

    A cell takes the longer of its FLOPs over the compute ceiling and its bytes
    over the bandwidth that moves them: HBM for a kernel, the peer link for a
    collective. Cells overlap or serialize as the schedule decides, so the
    total is a sum of bounds, not a step time.

    Args:
      cost: Whole-invocation cost at one concrete geometry.
      device: Device name or a single-device peak report, as
        :func:`utilization` takes.

    Returns:
      seconds: At ``(phase, kernel, dtype)`` keys, owning nothing; ``inf``
        where the device lists no ceiling for work the cell does.

    """
    ceiling = (peak()[device] if isinstance(device, str) else device).cells
    tables = {measure: cost[measure] for measure in MEASURES}
    cells: dict[tuple[object, ...], float] = {}
    for key in {key: None for table in tables.values() for key in table.cells}:
        _, kernel, dtype = key
        cells[key] = max(
            _div(table.cells[key], ceiling.get((dtype, measure, kernel), 0.0))
            for measure, table in tables.items()
            if key in table.cells
        )
    return Report(cells=cells, axes=tables["flops"].axes)


def occupancy(cost: Cost) -> Report:
    """Return the peak memory over each device's capacity: below one, it fits.

    Args:
      cost: A cost traced with ``memory=True``; its categories are summed.

    Returns:
      occupancy: Keyed ``(device, measure)`` for every device :func:`peak`
        lists, with ``memory`` (peak bytes), ``capacity`` (bytes), and
        ``occupancy`` (their ratio). Two axes, so read a value from
        ``.cells``; indexing names a sub-table.

    """
    held = sum(cost.memory.values())
    cells: dict[tuple[object, ...], float] = {}
    for device, (*_, capacity) in _DEVICES.items():
        cells[(device, "memory")] = held
        cells[(device, "capacity")] = capacity * 2**30
        cells[(device, "occupancy")] = held / (capacity * 2**30)
    return Report(cells=cells)


class MixedDeviceError(ValueError):
    """A forward combined tensors that live on different devices."""


@contextmanager
def mixed_devices(subject: str, *, skip: tuple[str, ...]) -> Generator[None]:
    """Raise :class:`MixedDeviceError` for an operation inside that mixes devices.

    Args:
      subject: What runs inside; it leads the error message.
      skip: Files of the harness running ``subject``, whose frames
        :func:`location` passes over.

    Yields:
      None: The block runs once.

    Raises:
      MixedDeviceError: An operation combined tensors on different devices.

    """
    try:
        yield
    except FakeTensorDeviceMismatchError as error:
        raise MixedDeviceError(
            f"{subject} mixes devices in {error.func.name()} at "
            f"{location(error, skip=skip)}: {error}",
        ) from error
    except RuntimeError as error:
        if "same device" in str(error):
            raise MixedDeviceError(
                f"{subject} mixes devices at {location(error, skip=skip)}: {error}",
            ) from error
        raise


def location(error: BaseException, *, skip: tuple[str, ...]) -> str:
    """Name the innermost frame outside torch, here and ``skip``: the model line.

    Args:
      error: The raised error whose traceback is walked.
      skip: Files whose frames are passed over.

    Returns:
      where: ``file:line in qualname`` of that frame.

    """
    frame, line = [
        (frame, line)
        for frame, line in traceback.walk_tb(error.__traceback__)
        if not frame.f_code.co_filename.startswith((torch.__path__[0], __file__, *skip))
    ][-1]
    return f"{frame.f_code.co_filename}:{line} in {frame.f_code.co_qualname}"


# Checked before any cell is read, so an empty table refuses ``"gemm"`` as a full one
# does, and ``("primal", "adjoint")`` cannot let the last one win.
def _validate_axes(wanted: list[object]) -> None:
    """Raise unless each value names an axis, and no axis is named twice."""
    kinds: set[str] = set()
    for want in wanted:
        kind = _kind(want)
        if kind in kinds:
            raise KeyError(f"{want!r} names the {kind} axis twice.")
        kinds.add(kind)


# A table with fewer than ``reads`` axes is a sub-table, and naming all of them is
# refused: its count is its sum, and a scalar there would contradict the type the
# lookup's length promises.
def _fixed_positions(
    axes: tuple[str, ...],
    wanted: list[object],
    *,
    reads: int,
) -> dict[int, object]:
    """Return each wanted value keyed by its axis's position in ``axes``."""
    _validate_axes(wanted)
    fixed = {_position(axes, want): want for want in wanted}
    if len(fixed) == len(axes) < reads:
        raise KeyError(
            f"{tuple(wanted)!r} names every axis of a sub-table; read its count "
            "with .sum().",
        )
    return fixed


def _position(axes: tuple[str, ...], value: object) -> int:
    """Return the position of the axis that holds values like ``value``."""
    kind = _kind(value)
    if kind not in axes:
        raise KeyError(f"{value!r} names no axis of a {len(axes)}-axis table.")
    return axes.index(kind)


def _key_axes(
    cells: Mapping[tuple[object, ...], object],
    empty: tuple[str, ...],
) -> tuple[str, ...]:
    """Return the axis at each key position, or ``empty`` for a table with no cells."""
    return tuple(_kind(value) for value in next(iter(cells))) if cells else empty


def _canonical(value: object) -> object:
    """Spell a dtype given by name or alias as the ``torch.dtype`` the keys hold."""
    if isinstance(value, str):
        named: object = DTYPE_ALIASES.get(value, getattr(torch, value, None))
        if isinstance(named, torch.dtype):
            return named
    return value


def _kind(value: object) -> str:
    if isinstance(value, torch.dtype):
        return "dtype"
    if value in _REPORT_MEASURES:
        return "measure"
    if value in PHASES:
        return "phase"
    if value in KERNELS or value in COLLECTIVES:
        return "kernel"
    if value in _DEVICES:
        return "device"
    raise KeyError(f"{value!r} is not a measure, phase, kernel, dtype or device.")


def _validate_integer(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer; got {value!r}.")


def _validate_nonnegative_integer(name: str, value: object) -> None:
    _validate_integer(name, value)
    assert isinstance(value, int)
    if value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value}.")


# The ``measure`` axis, wherever it sits, becomes the column group; the last other
# axis joins it as columns (or, with only one other axis, labels the rows); every
# axis between labels the rows.
def _grid(
    cells: Mapping[tuple[object, ...], int | float],
    *,
    derive_intensity: bool = False,
) -> str:
    """Render a table with totals and optional derived FLOP-per-byte columns."""
    if not cells:
        return "(empty)"
    width = len(next(iter(cells)))
    if width == 0:
        return _si(next(iter(cells.values())))
    axis = next(
        (i for i in range(width) if all(k[i] in _REPORT_MEASURES for k in cells)),
        None,
    )
    measures: list[object] = (
        [m for m in _REPORT_MEASURES if any(k[axis] == m for k in cells)]
        if axis is not None
        else [None]
    )
    derive_intensity = derive_intensity and axis is not None
    if derive_intensity:
        measures = [*MEASURES, "intensity"]
    others = [i for i in range(width) if i != axis]
    rows_only = axis is not None and len(others) == 1
    column_axis = None if rows_only or not others else others[-1]
    row_axes = others if rows_only else others[:-1]
    columns_axis: list[object] = (
        [()]
        if column_axis is None
        else sorted({k[column_axis] for k in cells}, key=_column_order)
    )
    order = (*PHASES, *KERNELS, *COLLECTIVES, *MEMORY)
    labels = sorted(
        {tuple(str(k[i]) for i in row_axes) for k in cells},
        key=lambda label: tuple(
            (x in order, order.index(x) if x in order else x) for x in label
        ),
    )
    depth = max(1, *(len(label) for label in labels))
    # The measure and the column axis stack as two header lines rather than
    # widening every column to ``flops[bfloat16]``.
    if column_axis is None:
        header = [[_axis_name(m) for m in measures]]
    elif axis is None:
        header = [[_axis_name(d) for d in columns_axis]]
    else:
        header = [
            [str(m) for m in measures for _ in columns_axis],
            [_axis_name(d) for _ in measures for d in columns_axis],
        ]
    lookup = {
        tuple(str(x) if i in row_axes else x for i, x in enumerate(k)): v
        for k, v in cells.items()
    }
    rows: list[list[str]] = [[*[""] * depth, *line] for line in header]
    totals: list[int | float] = [0] * (len(measures) * len(columns_axis))
    values_by_row: list[tuple[tuple[str, ...], list[int | float]]] = []
    for label in labels:
        fixed = {axis: label[i] for i, axis in enumerate(row_axes)}
        values = [
            lookup.get(_key(width, fixed, (axis, m), (column_axis, d)), 0)
            for m in measures
            for d in columns_axis
        ]
        totals = [total + values[i] for i, total in enumerate(totals)]
        values_by_row.append((label, values))
    ratios = {"intensity", "occupancy"}.intersection(measures)
    if len(labels) > 1 and (derive_intensity or not ratios):
        values_by_row.append((("total",), totals))
    for label, values in values_by_row:
        if derive_intensity:
            n = len(columns_axis)
            values[2 * n :] = [
                _div(values[i], values[n + i]) if values[i] else 0 for i in range(n)
            ]
        rows.append(_line(label, values, depth=depth))
    present = [
        i
        for i in range(len(rows[0]))
        if i < depth or any(row[i] != "-" for row in rows[len(header) :])
    ]
    rows = [[row[i] for i in present] for row in rows]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        " ".join(
            cell.ljust(widths[i]) if i < depth else cell.rjust(widths[i])
            for i, cell in enumerate(row)
        ).rstrip()
        for row in rows
    )


def _key(
    width: int,
    fixed: Mapping[int, object],
    *placed: tuple[int | None, object],
) -> tuple[object, ...]:
    """Assemble a cell key from row labels plus the measure and column axes."""
    parts = {**fixed, **{index: value for index, value in placed if index is not None}}
    return tuple(parts[i] for i in range(width))


def _column_order(axis: object) -> tuple[int, str]:
    if isinstance(axis, torch.dtype):
        return (axis.itemsize, str(axis))
    order = (*_REPORT_MEASURES, *PHASES, *KERNELS, *COLLECTIVES)
    return (order.index(axis) if axis in order else -1, str(axis))


def _line(
    label: tuple[str, ...],
    values: list[int | float],
    *,
    depth: int,
) -> list[str]:
    """Format one grid row."""
    return [*label, *[""] * (depth - len(label)), *(_si(v) for v in values)]


def _axis_name(axis: object) -> str:
    for alias, dtype in DTYPE_ALIASES.items():
        if axis == dtype:
            return alias
    return str(axis).removeprefix("torch.")


def _si(value: float) -> str:
    """Format with an SI suffix at four significant digits; zero is ``-``."""
    if value == 0:
        return "-"
    if not math.isfinite(value):
        return str(value)
    magnitude = abs(value)
    for exponent, suffix in ((12, "T"), (9, "G"), (6, "M"), (3, "K")):
        if magnitude >= 10**exponent:
            return f"{value / 10**exponent:.4g}{suffix}"
    return f"{value:.4g}"


def _div(numerator: float, denominator: float) -> float:
    if denominator:
        return numerator / denominator
    if numerator == 0 or math.isnan(numerator):
        return math.nan
    if math.copysign(1, denominator) == -1:
        return -math.copysign(math.inf, numerator)
    return math.copysign(math.inf, numerator)


def _compile(
    symbols: Mapping[str, sympy.Basic],
    exprs: Sequence[object],
) -> Callable[..., object]:
    """Compile ``exprs`` to plain arithmetic over keyword sizes."""
    arguments = [sympy.Symbol(name) for name in symbols]
    renamed = dict(zip(symbols.values(), arguments, strict=True))
    return sympy.lambdify(
        arguments,
        [sympy.sympify(expr).xreplace(renamed) for expr in exprs],
        "math",
    )


# An enclosing dispatch mode (a float64 upcast under test) would recount every
# op at its own dtype, and on fake tensors it never returns.
@_disable_current_modes()
def _trace(
    config: Makeable[nn.Module],
    inputs: Sequence[object],
    keywords: Mapping[str, object],
    dtype: torch.dtype | None,
    dynamic: Mapping[str, tuple[int, int]],
    *,
    step: _Step,
) -> _Traced:
    """Count one fake forward and backward of ``config`` on ``inputs``, and ``step``."""
    shape_env = ShapeEnv() if dynamic else None
    # A module may hold a plain tensor attribute that is no parameter or buffer.
    mode = FakeTensorMode(shape_env=shape_env, allow_non_fake_inputs=True)
    sized = {location: name for name, location in dynamic.items()}
    placed = next(
        t for t in tree_leaves((inputs, dict(keywords))) if isinstance(t, Tensor)
    ).device
    # Host inputs are faked on ``cpu:1``, where no host tensor lives, so a tensor
    # the model leaves on the host fails to combine with them, forward and
    # backward, as on an accelerator. ``meta`` would drop CPU autocast, and a
    # fake ``cuda`` cannot differentiate on a host without one.
    device = torch.device("cpu", 1) if placed.type == "cpu" else placed
    moved: dict[int, Tensor] = {}
    fakes: list[object] = []
    with mode:
        for index, tensor in enumerate(inputs):
            if not isinstance(tensor, Tensor) or not any(i == index for i, _ in sized):
                fakes.append(_fake(mode, tensor, device=device, moved=moved))
                continue
            sizes = [
                DimDynamic.DYNAMIC if (index, dim) in sized else DimDynamic.STATIC
                for dim in range(tensor.dim())
            ]
            fake = mode.from_tensor(
                tensor,
                symbolic_context=StatelessSymbolicContext[..., object](
                    dynamic_sizes=sizes,
                ),
                source=LocalSource(f"input{index}"),
            )
            fakes.append(fake.to(device).detach().requires_grad_(tensor.requires_grad))
        named = {
            key: _fake(mode, value, device=device, moved=moved)
            for key, value in keywords.items()
        }
    symbols = {
        name: cast(torch.SymInt, cast(Tensor, fakes[index]).shape[dim]).node.expr
        for name, (index, dim) in dynamic.items()
    }
    autocast = torch.autocast(
        placed.type,
        dtype=resolve_dtype(dtype),
        enabled=dtype is not None,
    )
    # Built on ``meta``: no storage and no initializer arithmetic.
    with torch.device("meta"):
        module = config.make()
    module.train()
    cells: dict[tuple[object, ...], int | torch.SymInt] | None
    active = 0
    held: dict[str, int] = {}
    with (
        mixed_devices(type(module).__qualname__, skip=(__file__,)),
        mode,
        _MadeOn(device),
    ):
        _materialize(module, device=device)
        try:
            cells, active, held = _count(
                lambda: cast(object, module(*fakes, **named)),
                autocast,
                module,
                step,
                inputs=_tensors((fakes, named)),
                device=device,
            )
        except (
            DataDependentOutputException,
            DynamicOutputShapeException,
            GuardOnDataDependentSymNode,
        ):
            cells = None
    sizes_named = set(symbols.values())
    if cells is not None and any(
        value.node.expr.free_symbols - sizes_named
        for value in cells.values()
        if isinstance(value, torch.SymInt)
    ):
        # A symbolic trace gives a value-dependent size its own symbol
        # rather than raising.
        cells = None
    measured = cells is None
    if cells is None:
        # Work that depends on values (routing, ``nonzero``) has no fake
        # count; count this example's real run instead, valid at its sizes only.
        real = config.make().to(placed)
        real.train()
        cells, active, held = _count(
            lambda: cast(object, real(*inputs, **keywords)),
            autocast,
            real,
            step,
            inputs=_tensors((inputs, keywords)),
            device=placed,
        )
        symbols = {name: sympy.Symbol(name) for name in dynamic}
        guards: list[object] = [
            sympy.Eq(symbols[name], cast(Tensor, inputs[index]).shape[dim])
            for name, (index, dim) in dynamic.items()
        ]
    else:
        guards = [guard.expr for guard in shape_env.guards] if shape_env else []
    for key, value in cells.items():
        if "step" in key:
            cells[key] = -(-value // step.shards)
    if step.collectives is not None:
        for key, value in step.collectives(module).cells.items():
            cells[key] = cells.get(key, 0) + value
    if step.rank_memory is not None and held:
        held = dict(step.rank_memory(module, held))
    exprs = [v.node.expr if isinstance(v, torch.SymInt) else v for v in cells.values()]
    return _Traced(
        cells=cells,
        params=sum(p.numel() for p in module.parameters()),
        params_active=active,
        # ``lambdify`` is untyped: integer polynomials evaluate to ints and
        # relations to bools.
        values=cast("Callable[..., Sequence[int]]", _compile(symbols, exprs)),
        guards=cast("Callable[..., Sequence[bool]]", _compile(symbols, guards)),
        measured=measured,
        memory=held,
    )


def _tensors(tree: object) -> list[Tensor]:
    """Every tensor in ``tree``, looking inside dataclasses as well as pytrees."""
    found: list[Tensor] = []
    for leaf in tree_leaves(tree):
        if isinstance(leaf, Tensor):
            found.append(leaf)
        elif is_dataclass(leaf) and not isinstance(leaf, type):
            for item in fields(leaf):
                found.extend(_tensors(cast(object, getattr(leaf, item.name))))
    return found


def _fake(
    mode: FakeTensorMode,
    tree: object,
    *,
    device: torch.device,
    moved: dict[int, Tensor],
) -> object:
    """Re-make every tensor in ``tree``, dataclasses included, as a fake on ``device``."""
    return cast(
        object,
        tree_map(partial(_fake_leaf, mode, device=device, moved=moved), tree),
    )


# ``moved`` maps a source tensor to its fake, so one passed twice (attention's query
# as its key) stays one tensor, as a model checking ``q is k`` needs.
def _fake_leaf(
    mode: FakeTensorMode,
    leaf: object,
    *,
    device: torch.device,
    moved: dict[int, Tensor],
) -> object:
    """Re-make a tensor, or each field of a dataclass, as a fake on ``device``."""
    if isinstance(leaf, Tensor):
        if id(leaf) not in moved:
            fake = mode.from_tensor(leaf, static_shapes=True)
            moved[id(leaf)] = (
                fake.to(device).detach().requires_grad_(leaf.requires_grad)
            )
        return moved[id(leaf)]
    if is_dataclass(leaf) and not isinstance(leaf, type):
        return replace(
            leaf,
            **{
                item.name: _fake(
                    mode,
                    cast(object, getattr(leaf, item.name)),
                    device=device,
                    moved=moved,
                )
                for item in fields(leaf)
                if item.init
            },
        )
    return leaf


# ``to_empty`` runs each module's ``_apply``, so state a module rebuilds when it moves
# (a rotary table) is rebuilt on ``device`` too; it re-makes each sharing of a tensor
# apart, so the sharers are re-tied to the first.
def _materialize(module: nn.Module, *, device: torch.device) -> None:
    """Re-make ``module``'s tensors empty on ``device``, a shared one still shared."""
    sharers: dict[Tensor, list[str]] = {}
    for name, tensor in (
        *module.named_parameters(remove_duplicate=False),
        *module.named_buffers(remove_duplicate=False),
    ):
        sharers.setdefault(tensor, []).append(name)
    module.to_empty(device=device)
    for first, *rest in sharers.values():
        owner, _, leaf = first.rpartition(".")
        kept = cast(object, getattr(module.get_submodule(owner), leaf))
        for name in rest:
            owner, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(owner), leaf, kept)


class _MadeOn(TorchFunctionMode):
    """Make a tensor from data on ``device`` when the call names that device.

    Under fake tensors ``torch.tensor`` and its kin build on the host whatever
    device they name. This builds there, then moves the result outside every
    mode, so the move is counted as no work, as the host build was not.
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device

    @override
    def __torch_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        kwargs = kwargs or {}
        if func not in (
            torch.tensor,
            torch.as_tensor,
            torch.asarray,
            Tensor.new_tensor,
        ):
            return func(*args, **kwargs)
        data = args[1] if func is Tensor.new_tensor else args[0]
        default = cast(Tensor, args[0]).device if func is Tensor.new_tensor else None
        named = kwargs.get("device", default)
        if (
            named is None
            or isinstance(data, Tensor)
            or torch.device(cast(str | torch.device, named)) != self.device
        ):
            return func(*args, **kwargs)
        made = cast(Tensor, func(*args, **{**kwargs, "device": "cpu"}))
        with _disable_current_modes():
            return made.to(self.device)


def _count(
    forward: Callable[[], object],
    autocast: torch.autocast,
    module: nn.Module,
    step: _Step,
    *,
    inputs: Sequence[Tensor],
    device: torch.device,
) -> tuple[dict[tuple[object, ...], int | torch.SymInt], int, dict[str, int]]:
    """Tally a forward under ``autocast``, its backward, and ``step``'s update."""
    optimizer = (
        None
        if step.optimizer is None
        else build_optimizer(step.optimizer.make(), module)
    )
    # A first forward builds what a module caches lazily (fp4's memoized lookup
    # tables), and a first step the optimizer's state, neither of which one
    # training step pays.
    with autocast:
        output = forward()
    if optimizer is not None:
        _backward(output, nullcontext())
        optimizer.step()
        optimizer.zero_grad()
    del output
    # A storage's identity is shared by every view of the parameter.
    owned = {
        StorageWeakRef(p.untyped_storage()): p.numel() for p in module.parameters()
    }
    tallies = [_Tally(phase, owned) for phase in PHASES]
    primal, adjoint, update = tallies
    tracker = MemTracker()
    if step.memory:
        tracker.track_external(module, *inputs, *([optimizer] if optimizer else []))
    with tracker if step.memory else nullcontext():
        with primal, autocast:
            output = forward()
        _backward(output, adjoint)
        if optimizer is not None:
            with update:
                optimizer.step()
    cells: dict[tuple[object, ...], int | torch.SymInt] = {}
    for tally in tallies:
        for key, value in tally.cells.items():
            cells[key] = cells.get(key, 0) + value
    held = (
        {
            category: value
            for label, value in tracker.get_tracker_snapshot("peak")
            .get(device, {})
            .items()
            for name, category in _MEMORY_LABELS.items()
            if label == name
        }
        if step.memory
        else {}
    )
    return cells, sum(owned[key] for key in primal.read), held


# The labels are a ``str`` enum whose hash is its member NAME, so a lookup by the
# label's text misses; each is compared instead.
_MEMORY_LABELS: Final[Mapping[str, str]] = {
    "Parameter": "parameter",
    "Buffer": "buffer",
    "Gradient": "gradient",
    "Optstate": "optimizer",
    "Activation": "activation",
    "Other": "input",
    "Temp": "temporary",
}
"""``MemTracker``'s category labels, by the :data:`MEMORY` category each counts."""


def _backward(output: object, tally: AbstractContextManager[object]) -> None:
    """Backpropagate ones from every output needing a gradient, inside ``tally``."""
    leaves = [t for t in _tensors(output) if t.requires_grad]
    if leaves:
        seeds = [torch.ones_like(t) for t in leaves]
        with tally:
            torch.autograd.backward(leaves, seeds)


class _Tally(TorchDispatchMode):
    """Sum each dispatched op's FLOPs and operand bytes into Cost cells.

    Every tensor an op reads or writes counts at its own dtype. An op with a
    FLOP formula -- torch's registry, which :func:`register_flop_formula`
    extends to custom ops -- is matmul and counts that formula; a reduction
    counts its input's elements; an elementwise op writing floats counts its
    output's elements; a copy counts none. Views, allocations, and
    queries that return no tensor (``prim::device``, ``sym_size``) move
    nothing. ``read`` collects which ``owned`` storages any op read, views
    included, so a parameter no op touches is not active.
    """

    def __init__(self, phase: Phase, owned: Mapping[StorageWeakRef, int]) -> None:
        super().__init__()
        self.phase = phase
        self.owned = owned
        self.cells: dict[tuple[object, ...], int | torch.SymInt] = {}
        self.read: set[StorageWeakRef] = set()

    def _add(self, key: tuple[object, ...], value: int | torch.SymInt) -> None:
        self.cells[key] = self.cells.get(key, 0) + value

    @override
    def __torch_dispatch__(
        self,
        func: OpOverload[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        del types
        kwargs = kwargs or {}
        reference = _REFERENCES.get(func.name().split(".")[0])
        if reference is not None:
            with self:
                return reference(*args, **kwargs)
        out = func(*args, **kwargs)
        name = func.name().split("::")[-1].split(".")[0]
        written = [t for t in tree_leaves(out) if isinstance(t, Tensor)]
        if func.is_view or name in _ALLOCATIONS or not written:
            return out
        read = [t for t in tree_leaves((args, kwargs)) if isinstance(t, Tensor)]
        self.read |= {
            storage
            for t in read
            if (storage := StorageWeakRef(t.untyped_storage())) in self.owned
        }
        packet = func.overloadpacket
        formula = _FLOP_OVERRIDES.get(packet) or flop_registry.get(packet)
        kernel: Kernel = "matmul" if formula else _SILO_OPS.get(name, "elementwise")
        for tensor in (*read, *written):
            self._add(
                ("bytes", self.phase, kernel, tensor.dtype),
                nbytes(tensor.numel(), tensor.dtype),
            )
        floating = [t.dtype for t in (*read, *written) if t.is_floating_point()]
        if not floating:
            return out
        if formula:
            flops = formula(*args, **kwargs, out_val=out)
        elif kernel == "reduction":
            flops = read[0].numel()
        elif kernel == "elementwise":
            flops = written[0].numel()
        else:
            return out
        self._add(("flops", self.phase, kernel, floating[0]), flops)
        return out


def _restore_reference(op: str, reference: Callable[..., object] | None) -> None:
    if reference is None:
        del _REFERENCES[op]
    else:
        _REFERENCES[op] = reference
