"""Build Triton kernels in modules that import Triton lazily.

A module whose kernels only run on CUDA imports ``triton`` through
``wrapt.lazy_import``, so it still imports on a host without the Triton wheel
(macOS has none) and pays nothing until a kernel is first built. Triton
compiles a kernel from its SOURCE and resolves ``language.*`` and
``libdevice.*`` through the function's globals, where it would find those lazy
proxies rather than the modules -- and hashing the kernel for its cache walks
those globals, which cannot copy a proxy. :func:`jit_kernel` rebinds the two
names to the real modules first, so a kernel body reads exactly as it would
with eager imports.

:func:`require_power_of_two` checks a launch size when a config sets it,
before the first compile. :func:`registered_once` makes each custom op a
launch is wrapped in exactly once, whichever thread asks first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import import_module
from types import FunctionType
from typing import TYPE_CHECKING, Protocol, cast

import threading

from torch import Tensor

import torch


if TYPE_CHECKING:
    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")


class Kernel(Protocol):
    """A Triton kernel: indexed by its launch grid, then called with its arguments."""

    def __getitem__(self, grid: tuple[int, ...], /) -> Callable[..., object]:
        """Return the launch of ``grid`` programs."""
        ...


def registered_once[**P, R](register: Callable[P, R]) -> Registered[P, R]:
    """Cache ``register``'s result per arguments, making it once across threads.

    A torch custom op is registered by name once per process: two threads that
    both miss a plain cache register it twice, and the first registration's
    library is destroyed under the op the other caches. A rollout's buffers
    make their first launches on threads of their own.

    Args:
      register: Registers the custom ops for its arguments and returns them.

    Returns:
      registered: ``register``, cached, its calls one at a time.

    """
    return Registered(register=register, made={}, lock=threading.Lock())


@dataclass(frozen=True, slots=True, kw_only=True)
class Registered[**P, R]:
    """A registration made once per arguments; see :func:`registered_once`."""

    register: Callable[P, R]
    made: dict[tuple[object, ...], R]
    lock: threading.Lock

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Return the registration for these arguments, making it on the first call."""
        key = (*args, *sorted(kwargs.items()))
        with self.lock:
            if key not in self.made:
                self.made[key] = self.register(*args, **kwargs)
            return self.made[key]

    def cache_clear(self) -> None:
        """Forget every registration, so the next call for its arguments makes it again.

        Registering a torch custom op again destroys the first registration's
        library, so a test that must run ``register`` itself clears the cache
        rather than calling it around the cache: every later call then gets the
        live registration, not the destroyed one.
        """
        with self.lock:
            self.made.clear()


def jit_kernel(
    function: Callable[..., object],
    **helpers: triton.JITFunction[..., object],
) -> triton.JITFunction[..., object]:
    """Return ``triton.jit`` of ``function`` with the Triton modules bound.

    Args:
      function: A kernel body written against ``language`` and ``libdevice``.
      **helpers: Jitted device functions the body calls, by the name it uses;
        Triton resolves a callee through the caller's globals, so a helper
        jitted elsewhere must be bound here under that name.

    Returns:
      kernel: The jitted kernel, launched as ``kernel[grid](...)``, or a
        device function another kernel binds as a helper.

    """
    assert isinstance(function, FunctionType)
    bound = FunctionType(
        function.__code__,
        function.__globals__
        | {
            "language": import_module("triton.language"),
            "libdevice": import_module("triton.language.extra.cuda.libdevice"),
        }
        | helpers,
        function.__name__,
        function.__defaults__,
    )
    bound.__kwdefaults__ = function.__kwdefaults__
    bound.__annotations__ = function.__annotations__
    kernel = triton.jit(bound)
    # Triton launches on the current device and stream: a kernel given tensors on another
    # GPU fails ("Pointer argument cannot be accessed from Triton"). The interpreter
    # (TRITON_INTERPRET) runs on the CPU and keeps its own launch.
    if type(kernel) is triton.JITFunction:
        kernel.__class__ = _on_tensors_device()
    return kernel


def require_power_of_two(**sizes: int) -> None:
    """Refuse a launch size Triton cannot tile: each must be a power of two.

    ``language.arange`` extents and warp counts are powers of two, so a
    config that sets another value fails here, at construction, rather than
    inside the first compile.

    Args:
      **sizes: Each size, by the config field that set it.

    Raises:
      ValueError: A size is not a positive power of two; the message names it.

    """
    for name, size in sizes.items():
        if size <= 0 or size & (size - 1):
            raise ValueError(f"{name} must be a positive power of two, not {size}")


# A subclass, since Python looks ``__getitem__`` up on the class; made on first use, since
# subclassing ``triton.JITFunction`` imports Triton.
@cache
def _on_tensors_device() -> type[triton.JITFunction[..., object]]:
    """``triton.JITFunction``, launched on its first tensor argument's GPU."""
    return cast(
        "type[triton.JITFunction[..., object]]",
        type("OnTensorsDevice", (triton.JITFunction,), {"__getitem__": _launcher}),
    )


def _launcher(
    kernel: triton.JITFunction[..., object],
    grid: tuple[int, ...],
) -> _Launch:
    return _Launch(kernel, grid)


class _Launch:
    """``kernel[grid]``: runs on its first tensor argument's GPU, entered only when not current.

    Args:
      kernel: The jitted kernel.
      grid: Its launch grid.

    """

    # Not a dataclass: a frozen keyword dataclass is made on every launch, at 220 ns more.
    __slots__ = ("grid", "kernel")

    def __init__(
        self,
        kernel: triton.JITFunction[..., object],
        grid: tuple[int, ...],
    ) -> None:
        self.kernel = kernel
        self.grid = grid

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Launch the kernel on ``args`` and ``kwargs``."""
        for value in args:
            if isinstance(value, Tensor):
                break
        else:
            value = next((v for v in kwargs.values() if isinstance(v, Tensor)), None)
        if (
            isinstance(value, Tensor)
            and (index := value.get_device()) >= 0
            and index != torch.cuda.current_device()
        ):
            with torch.cuda.device(index):
                return self.kernel.run(*args, grid=self.grid, warmup=False, **kwargs)
        return self.kernel.run(*args, grid=self.grid, warmup=False, **kwargs)
