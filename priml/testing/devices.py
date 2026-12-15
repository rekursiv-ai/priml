"""Check device handling without a GPU.

:func:`assert_placed_on_accelerator` runs a model's forward on a fake
accelerator and fails when it mixes devices, as a real one would;
:func:`fake_accelerator` is the context it runs in, for code that is not a
module.
:class:`OnCuda` is a host tensor that only reports CUDA, for code that must
move a CUDA value to the host.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn, cast, override
from unittest import mock

import operator
import traceback
import warnings

from torch import Tensor, autograd
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorDeviceMismatchError,
    FakeTensorMode,
)
from torch.utils._pytree import tree_map

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from configgle import Makeable
    from torch import nn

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
    that carry the accelerator as their device and nothing else, on any host;
    every other tensor is a host tensor. Combining the two raises, as on a
    real accelerator. Call the code under test as training calls it, with no
    default device set.

    Differentiating is refused on every host alike. The autograd engine runs
    each device's work on that device's own thread: with no GPU it refuses a
    ``cuda`` graph, and with one it would not.

    Torch's warning that autocast disables itself without CUDA is silenced
    inside: under pytest it is an error, and it would fail every model that
    autocasts on its input's device type.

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
        mock.patch.object(autograd, "_engine_run_backward", _refuse_to_differentiate),
    ):
        warnings.filterwarnings("ignore", message="CUDA is not available")
        try:
            yield torch.device("cuda")
        except FakeTensorDeviceMismatchError as error:
            raise MixedDeviceError(
                f"{subject} mixes devices in {error.func.name()} at "
                f"{_location(error)}: {error}",
            ) from error
        except (DataDependentOutputException, DynamicOutputShapeException) as error:
            operation = error.func.name()
            raise UncheckedPlacementError(
                f"{subject} cannot be checked on a fake accelerator: "
                f"{operation} at {_location(error)} reads tensor values.",
                operation=operation,
            ) from error
        except _DifferentiatedError as error:
            raise UncheckedPlacementError(
                f"{subject} cannot be checked on a fake accelerator: "
                f"torch.autograd at {_location(error)} differentiates, which "
                "needs a real device.",
                operation="torch.autograd",
            ) from error
        except RuntimeError as error:
            # Torch's fake convolution raises its mismatch as a plain RuntimeError.
            if str(error).startswith("Expected all tensors to be on the same device"):
                raise MixedDeviceError(
                    f"{subject} mixes devices at {_location(error)}: {error}",
                ) from error
            raise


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


class MixedDeviceError(ValueError):
    """A forward combined tensors that live on different devices."""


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


class _HostOnlyFakeMode(FakeTensorMode):
    """A fake-tensor mode that never reaches a real device, whatever the host has.

    Torch's own ``avoid_device_init`` is ``not torch.cuda.is_available()``: on
    a host with a GPU it moves one-element constants to the real device and
    reads them back. A forward that branches on such a value would pass there
    and be refused on a host without one, and the test process would open a
    CUDA context.
    """

    @property
    @override
    def avoid_device_init(self) -> bool:
        return True


class _DifferentiatedError(Exception):
    """The code on the fake accelerator asked autograd for a gradient."""


def _refuse_to_differentiate(*args: object, **kwargs: object) -> NoReturn:
    del args, kwargs
    raise _DifferentiatedError


def _location(error: BaseException) -> str:
    """Name the innermost frame outside torch and this module: the model line."""
    frame, line = [
        (frame, line)
        for frame, line in traceback.walk_tb(error.__traceback__)
        if not frame.f_code.co_filename.startswith((torch.__path__[0], __file__))
    ][-1]
    return f"{frame.f_code.co_filename}:{line} in {frame.f_code.co_qualname}"
