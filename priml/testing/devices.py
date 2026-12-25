"""Check device handling without a GPU.

:func:`assert_placed_on_accelerator` runs a model's forward on a fake
accelerator and fails when it mixes devices, as a real one would;
:func:`fake_accelerator` is the context it runs in, for code that is not a
module.
:class:`OnCuda` is a host tensor that only reports CUDA, for code that must
move a CUDA value to the host.
:class:`DeviceOnly` is a parallel strategy that names a device and moves
nothing, for a train step that must place what it makes there while it trains
on the host.
:func:`saved_locations` reads which devices a checkpoint was saved on, for a
test of code that must load one a GPU saved onto the host.
:func:`cpu_cuda_memory` answers ``torch.cuda``'s memory calls from fixed byte
counts, for code that sizes what it allocates by a device's free memory.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, ClassVar, NoReturn, cast, override
from unittest import mock

import operator
import warnings

from configgle import Fig
from torch import Tensor, autograd
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensor,
    FakeTensorMode,
)
from torch.fx.immutable_collections import immutable_dict
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_leaves, tree_map

import pytest
import torch

from priml.cost import location, mixed_devices


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from configgle import Makeable
    from torch import nn
    from torch._ops import OpOverload
    from torch.types import Storage

    import numpy as np


def assert_placed_on_accelerator[I: (Tensor, tuple[Tensor, ...])](
    config: Makeable[nn.Module],
    *,
    build_input: Callable[[], I],
    run: Callable[[nn.Module, I], Tensor] | None = None,
    unchecked: Unchecked | None = None,
) -> None:
    """Run one forward of ``config``'s module on a fake accelerator.

    The module and its inputs are built on the host, for real, then moved:
    ``module.cuda()`` inside a fake-tensor mode turns every parameter,
    every buffer, and whatever a module's own ``_apply`` moves into a tensor
    that carries the accelerator as its device and no data. The forward then
    needs no GPU, and an operation that combines two devices raises as it
    does on a real one. No default device is set, as none is set while
    training runs: one would place every tensor the forward makes without
    naming a device, and hide exactly the fault this looks for.

    A tensor that is not moved is a host tensor: one the forward makes with
    no device or on ``"cpu"``, a plain tensor attribute the module never
    moves, and any tensor ``run`` makes or closes over instead of taking from
    ``build_input``.

    Only the forward runs; autograd asks for a CUDA context. The first call in
    a process imports torch's symbolic-shape stack (about 0.7 s); later calls
    cost about what the build does.

    Args:
      config: Finalized on a copy; the caller's is untouched.
      build_input: Produces the forward input, a tensor or a tuple of them.
        Each is moved to the accelerator, as a train step moves its batch.
      run: Applies the module to the moved input; defaults to
        ``module(*inputs)``.
      unchecked: Names the value read that stops this forward; see
        :func:`assert_forward_placed`.

    Raises:
      MixedDeviceError: The forward combined tensors on different devices.
      UncheckedPlacementError: The forward read tensor values (``.item()``, a
        branch on a tensor, a shape that depends on data), which no fake
        tensor has. Nothing was checked past that point.

    """
    assert_forward_placed(
        config.copy_tree().finalize().make(),
        build_input(),
        run,
        unchecked=unchecked,
    )


def assert_forward_placed[I: (Tensor, tuple[Tensor, ...])](
    module: nn.Module,
    inputs: I,
    run: Callable[[nn.Module, I], Tensor] | None = None,
    *,
    unchecked: Unchecked | None = None,
) -> None:
    """Move a host-built ``module`` and ``inputs`` to a fake accelerator; run one forward.

    The module is left holding fake tensors: discard it afterwards.

    Args:
      module: Built on the host; moved in place.
      inputs: The forward input, a tensor or a tuple of them, on the host.
      run: Applies the module to the moved input; defaults to
        ``module(*inputs)``.
      unchecked: Names the value read that stops this forward. The call then
        passes only when the forward stops at that operation.

    Raises:
      MixedDeviceError: The forward combined tensors on different devices.
      UncheckedPlacementError: The forward read tensor values at an operation
        ``unchecked`` does not name.
      ValueError: ``unchecked`` is given and the forward read no values.

    """
    name = type(module).__qualname__
    try:
        with fake_accelerator(name):
            module.cuda()
            # A cast: no checker narrows the constrained ``I`` per branch or overload.
            moved = cast(I, tree_map(operator.methodcaller("cuda"), inputs))
            if run is None:
                module(*(moved if isinstance(moved, tuple) else (moved,)))
            else:
                run(module, moved)
    except UncheckedPlacementError as error:
        if unchecked is None or error.operation != unchecked.operation:
            raise
        return
    if unchecked is not None:
        raise ValueError(
            f"{name} ran on the fake accelerator without reading values at "
            f"{unchecked.operation} ({unchecked.reason}); remove the waiver.",
        )


@contextmanager
def fake_accelerator(subject: str) -> Generator[torch.device]:
    """Make ``cuda`` a device that holds no data, for the code inside.

    Inside, ``.cuda()``, ``.to("cuda")`` and ``device="cuda"`` give tensors
    that carry the accelerator as their device and nothing else, on any host
    whose torch is built with CUDA, with a GPU or without. Where torch is built
    without it (every macOS build), factories with ``device="cuda"`` still work,
    but ``.cuda()`` and ``.to("cuda")`` are refused by torch's bindings, and the
    calling test skips there: routing them through dispatch would make fake
    ``cuda`` parameters, whose autograd needs CUDA's device guard. Every other
    tensor is a host tensor, and work on host tensors alone runs
    for real, so a module built inside holds real weights and host values can
    be read. Combining the two raises, as on a real accelerator. Call the code
    under test as training calls it, with no default device set.

    A copy of an accelerator tensor to the host holds the accelerator's
    values, so it is fake too, and reading either one's values raises, by
    dispatch (``.item()``, ``bool``) or directly (``.tolist()``,
    ``.numpy()``, ``numpy.asarray``). A copy into an existing host tensor
    raises where it is made, since that tensor cannot become fake.

    Differentiating is refused on every host alike. The autograd engine runs
    each device's work on that device's own thread: with no GPU it refuses a
    ``cuda`` graph, and with one it would not.

    Torch's warning that autocast disables itself without CUDA is silenced
    inside: under pytest it is an error, and it would fail every model that
    autocasts on its input's device type.

    ``torch.cuda.current_device()`` names the accelerator inside, index 0, as
    it names a real one, so code that places on the current device lands on
    it, on every host alike.

    Args:
      subject: What runs inside; it leads the error messages.

    Yields:
      device: The accelerator, to place inputs on.

    Raises:
      MixedDeviceError: An operation combined tensors on different devices.
      UncheckedPlacementError: An operation read tensor values, or the code
        took a gradient (``backward`` or ``autograd.grad``).

    """
    with (
        warnings.catch_warnings(),
        _HostOnlyFakeMode(allow_non_fake_inputs=True),
        _RefuseHostReads(),
        mock.patch.object(autograd, "_engine_run_backward", _refuse_to_differentiate),
        mock.patch.object(torch.cuda, "current_device", _accelerator_index),
    ):
        warnings.filterwarnings("ignore", message="CUDA is not available")
        try:
            with mixed_devices(subject, skip=(__file__,)):
                yield torch.device("cuda")
        except (
            DataDependentOutputException,
            DynamicOutputShapeException,
            _ValueReadError,
        ) as error:
            operation = (
                error.operation
                if isinstance(error, _ValueReadError)
                else error.func.name()
            )
            raise UncheckedPlacementError(
                f"{subject} cannot be checked on a fake accelerator: "
                f"{operation} at {location(error, skip=(__file__,))} reads tensor "
                "values.",
                operation=operation,
            ) from error
        except _DifferentiatedError as error:
            raise UncheckedPlacementError(
                f"{subject} cannot be checked on a fake accelerator: "
                f"torch.autograd at {location(error, skip=(__file__,))} "
                "differentiates, which needs a real device.",
                operation="torch.autograd",
            ) from error
        except RuntimeError as error:
            # Torch's bindings refuse to move to ``cuda`` before any mode sees the call.
            if torch.backends.cuda.is_built() or (
                "PyTorch is not linked with support for cuda devices" not in str(error)
            ):
                raise
            pytest.skip(
                "torch built without CUDA: the fake accelerator needs CUDA's "
                "autograd device guard; runs on Linux",
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class Unchecked:
    """A forward the fake accelerator cannot follow past one operation, and why.

    Two things stop it: an operation that reads tensor values, which no fake
    tensor has, and a gradient taken inside the forward, which the autograd
    engine computes on the real device. The waiver is verified: the forward
    must stop at the named operation, and one that runs to its end fails as
    stale.
    """

    operation: str
    """Where the forward stops: the operation that reads values, as torch
    names it (``aten::nonzero``), or ``torch.autograd`` for a gradient."""

    reason: str
    """What the model needs the values, or the gradient, for."""


@dataclass(frozen=True, slots=True, kw_only=True)
class RealKernel:
    """A forward that launches a real CUDA kernel whenever its input is on CUDA.

    Such a forward is not run on the fake accelerator at all. What it would do
    there depends on the host: with no GPU the launch fails, and with one it
    would start a real kernel on tensors that hold no data. A check whose
    verdict changes with the host is worse than none, so nothing verifies this
    waiver; it is for a branch on ``is_cuda`` into a compiled kernel and
    nothing else.

    Two kinds exist: a model's own branch into a Triton kernel (``fla``'s
    gated delta rule), and torch's ``nn.GRU`` / ``nn.LSTM``, which on a CUDA
    weight flatten their parameters for cuDNN by reading data pointers.
    """

    reason: str
    """Which kernel the forward launches."""


class UncheckedPlacementError(ValueError):
    """A forward read tensor values or took a gradient; a fake accelerator has neither."""

    def __init__(self, message: str, *, operation: str) -> None:
        super().__init__(message)
        self.operation = operation


class OnCuda(Tensor):
    """A host tensor reporting ``cuda:0``, as a GPU-resident one would.

    Ops on it return ``OnCuda`` too, so a value derived from a CUDA input still
    reports CUDA. ``cpu()`` hands back a plain host tensor and ``numpy()``
    refuses unless forced to copy, as both do for CUDA memory. A test wraps its
    input in one to check that code moves a CUDA value to the host where it
    must; nothing runs on a GPU, so device-mismatch errors and kernels are out
    of its reach.
    """

    @property
    @override
    def device(self) -> torch.device:
        return torch.device("cuda", 0)

    @override
    def cpu(self, memory_format: torch.memory_format = torch.preserve_format) -> Tensor:
        return self.as_subclass(Tensor).clone(memory_format=memory_format)

    @override
    def numpy(self, *, force: bool = False) -> np.ndarray:
        if force:
            return self.cpu().numpy()
        raise TypeError(
            "can't convert cuda:0 device type tensor to numpy. Use Tensor.cpu() to "
            "copy the tensor to host memory first.",
        )


class DeviceOnly:
    """A parallel strategy that names a device and leaves the model where it was built.

    A train step reads its device from its strategy and places what it makes
    there. Naming a device this host lacks, or ``meta``, shows where the step
    puts what it makes while the model still trains on the host, for real.
    """

    class Config(Fig["DeviceOnly"]):
        device: torch.device | str = "meta"
        """The device the step is told it runs on."""

    def __init__(self, config: Config) -> None:
        self.device = torch.device(config.device)

    def __call__(self, model: nn.Module) -> nn.Module:
        """Return ``model`` unmoved."""
        return model


def saved_locations(path: Path) -> set[str]:
    """Return the devices a checkpoint's storages were saved on, loading none there.

    A checkpoint names each storage's device (``cuda:0``) and ``torch.load``
    restores it there unless mapped, so this reads the names alone, the same on
    a host with that device or without it.

    Args:
      path: The checkpoint file.

    Returns:
      locations: The saved device names, e.g. ``{"cuda:0"}``.

    """
    locations: set[str] = set()
    torch.load(path, map_location=partial(_recorded, locations), weights_only=True)
    return locations


@dataclass(frozen=True, slots=True, kw_only=True)
class CudaMemory:
    """One CUDA device's memory, in bytes, as ``torch.cuda`` reports it."""

    free: int = 0
    total: int = 0
    peak: int = 0
    """``allocated_bytes.all.peak``."""

    reserved: int = 0
    """``reserved_bytes.all.current``: what the caching allocator holds, used or not."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FakeCudaMemory:
    """``torch.cuda``'s memory calls, each answered from the asked device's memory."""

    memories: Mapping[torch.device, CudaMemory] = field(
        default_factory=dict[torch.device, CudaMemory],
    )
    reset: list[torch.device] = field(default_factory=list[torch.device])
    """The devices whose peak was reset, in order."""

    def mem_get_info(self, device: torch.device) -> tuple[int, int]:
        """Return the device's free and total bytes."""
        memory = self.memories[device]
        return memory.free, memory.total

    def reset_peak_memory_stats(self, device: torch.device) -> None:
        """Record the reset; the peak itself is fixed."""
        self.reset.append(device)

    def memory_stats(self, device: torch.device) -> dict[str, int]:
        """Return the device's peak allocated bytes and its reserved bytes."""
        memory = self.memories[device]
        return {
            "allocated_bytes.all.peak": memory.peak,
            "reserved_bytes.all.current": memory.reserved,
        }


def cpu_cuda_memory(
    monkeypatch: pytest.MonkeyPatch,
    memories: Mapping[torch.device, CudaMemory],
) -> FakeCudaMemory:
    """Answer ``torch.cuda``'s memory calls from ``memories``, by the device asked.

    Args:
      monkeypatch: Undoes the stand-ins when the test ends.
      memories: Each device's memory.

    Returns:
      memory: The stand-in, which lists the devices whose peak was reset.

    """
    memory = FakeCudaMemory(memories=memories)
    monkeypatch.setattr(torch.cuda, "mem_get_info", memory.mem_get_info)
    monkeypatch.setattr(
        torch.cuda,
        "reset_peak_memory_stats",
        memory.reset_peak_memory_stats,
    )
    monkeypatch.setattr(torch.cuda, "memory_stats", memory.memory_stats)
    return memory


class _HostOnlyFakeMode(FakeTensorMode):
    """A fake-tensor mode that never reaches a real device, whatever the host has.

    Torch's own ``avoid_device_init`` is ``not torch.cuda.is_available()``: on
    a host with a GPU it moves one-element constants to the real device and
    reads them back. A forward that branches on such a value would pass there
    and be refused on a host without one, and the test process would open a
    CUDA context. Torch guards only ``_to_copy`` that way, so ``to``, which
    inference mode leaves undecomposed, is decomposed into it here.

    An operation that touches the accelerator neither through an input nor
    through a device it names runs for real: a host tensor holds data on a
    real accelerator, so code may build modules and read values there.

    Torch's fake kernels for indexing, ``clamp`` and ``logaddexp`` accept device
    mixes that ATen refuses on a real accelerator, so the mode checks them before
    dispatch, with ATen's rule and wording. Its ``fill_`` refuses a value on another device, which ATen
    reads from there, so the mode moves the value first.
    """

    @property
    @override
    def avoid_device_init(self) -> bool:
        return True

    @override
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] = immutable_dict(),
    ) -> object:
        aten = torch.ops.aten
        if func.overloadpacket is aten.to:
            with self:
                return cast(object, func.decompose(*args, **kwargs))
        if func in (aten.index.Tensor, aten.index_put.default, aten.index_put_.default):
            _check_index_devices(args, kwargs)
        if func.overloadpacket in (
            aten.clamp,
            aten.clamp_,
            aten.clamp_min,
            aten.clamp_min_,
            aten.clamp_max,
            aten.clamp_max_,
            aten.logaddexp,
            aten.logaddexp2,
        ):
            _check_one_device(args, kwargs)
        if func is aten.fill_.Tensor:
            filled, value = cast(tuple[Tensor, Tensor], tuple(args))
            with self:
                args = (filled, value.to(filled.device))
        if _on_accelerator(args, kwargs):
            out = super().__torch_dispatch__(func, types, args, kwargs)
            _refuse_host_writes(func, args)
            return cast(object, tree_map(self._held_by_accelerator, out))
        return cast(object, func(*args, **kwargs))

    # Torch's copy to the host allocates its destination with a host factory, which runs
    # for real, and copies no data into it, so without this the copy reads back as
    # whatever memory it was given.
    def _held_by_accelerator(self, leaf: object) -> object:
        """Make a host result of accelerator values fake too: its values are unknown."""
        if isinstance(leaf, Tensor) and not isinstance(leaf, FakeTensor):
            return self.from_tensor(leaf)
        return leaf


class _RefuseHostReads(TorchFunctionMode):
    """Refuse the value reads that never reach dispatch, on a fake tensor."""

    _reads: ClassVar[Mapping[Callable[..., object], str]] = {
        Tensor.tolist: "Tensor.tolist",
        Tensor.numpy: "Tensor.numpy",
        Tensor.__array__: "Tensor.__array__",
    }

    @override
    def __torch_function__(
        self,
        func: Callable[..., object],
        types: object,
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        operation = self._reads.get(func)
        if operation is not None and any(
            isinstance(leaf, FakeTensor) for leaf in tree_leaves((args, kwargs))
        ):
            raise _ValueReadError(operation=operation)
        return func(*args, **kwargs)


class _ValueReadError(Exception):
    """The code on the fake accelerator read values that no fake tensor holds."""

    def __init__(self, *, operation: str) -> None:
        super().__init__(operation)
        self.operation = operation


def _on_accelerator(args: Sequence[object], kwargs: Mapping[str, object]) -> bool:
    """Whether an operation takes a fake tensor or names the accelerator."""
    return any(
        isinstance(leaf, FakeTensor)
        or (isinstance(leaf, torch.device) and leaf.type == "cuda")
        for leaf in tree_leaves((args, kwargs))
    )


# Checked after dispatch, which refuses as a mix every host write a real accelerator
# refuses (``add_``, ``add.out``, ``scatter_``, measured on a GPU). What it accepts is
# what a GPU accepts too: ``copy_``, ``index_put_`` and ``fill_.Tensor``, whose
# overload follows the underscore.
# The fake mode returns a fake result and leaves the host tensor as it was, so a later
# read of it would see its old values.
def _refuse_host_writes(func: OpOverload, args: Sequence[object]) -> None:
    """Refuse writing accelerator values into a host tensor, which cannot become fake."""
    if (
        func.name().partition(".")[0].endswith("_")
        and isinstance(args[0], Tensor)
        and not isinstance(args[0], FakeTensor)
    ):
        raise _ValueReadError(operation=func.name())


def _check_index_devices(args: Sequence[object], kwargs: Mapping[str, object]) -> None:
    """Refuse what ATen refuses: a read's index on another accelerator, a write's values."""
    named = {**dict(zip(("self", "indices", "values"), args, strict=False)), **kwargs}
    indexed = cast(Tensor, named["self"])
    if "values" in named:
        values = cast(Tensor, named["values"])
        if values.ndim and values.device != indexed.device:
            raise RuntimeError(
                "Expected all tensors to be on the same device, but found at least "
                f"two devices, {indexed.device} and {values.device}!",
            )
        return
    host = torch.device("cpu")
    for index in cast(list[Tensor | None], named["indices"]):
        if index is not None and index.device not in (host, indexed.device):
            raise RuntimeError(
                "indices should be either on cpu or on the same device as the "
                f"indexed tensor ({indexed.device})",
            )


# Most elementwise operations take a 0-dim host value beside a CUDA tensor. These,
# measured on a GPU, do not.
def _check_one_device(args: Sequence[object], kwargs: Mapping[str, object]) -> None:
    """Refuse operands on two devices, a 0-dim one included."""
    found = {
        str(leaf.device)
        for leaf in tree_leaves((args, kwargs))
        if isinstance(leaf, Tensor)
    }
    if len(found) > 1:
        raise RuntimeError(
            "Expected all tensors to be on the same device, but found at least two "
            f"devices, {' and '.join(sorted(found, reverse=True))}!",
        )


class _DifferentiatedError(Exception):
    """The code on the fake accelerator asked autograd for a gradient."""


def _refuse_to_differentiate(*args: object, **kwargs: object) -> NoReturn:
    del args, kwargs
    raise _DifferentiatedError


def _accelerator_index() -> int:
    return 0


def _recorded(locations: set[str], storage: Storage, location: str) -> Storage:
    locations.add(location)
    return storage
