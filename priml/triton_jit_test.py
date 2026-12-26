"""Tests of the Triton binding for modules that import Triton lazily."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from importlib import import_module
from types import FunctionType
from typing import TYPE_CHECKING, Protocol, cast, override, runtime_checkable

import threading

import pytest
import torch

from priml.triton_jit import (
    _Launch,
    _on_tensors_device,
    jit_kernel,
    registered_once,
    require_power_of_two,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from triton import language

    import triton
else:
    from wrapt import lazy_import

    language = lazy_import("triton.language")


@runtime_checkable
class _Hashed(Protocol):
    """The cache key Triton hashes a kernel's source and globals into."""

    @property
    def cache_key(self) -> str: ...

    @property
    def fn(self) -> FunctionType: ...


def test_a_bound_kernel_hashes_its_helper_and_the_modules() -> None:
    # The hash walks the kernel's globals, which cannot copy a lazy proxy; the
    # binding is what puts the real modules there.
    pytest.importorskip("triton")
    helper = jit_kernel(_twice_triton)
    kernel = jit_kernel(_double_triton, _twice_triton=helper)
    assert isinstance(kernel, _Hashed)
    assert isinstance(kernel.cache_key, str)
    assert kernel.fn.__name__ == "_double_triton"
    assert kernel.fn.__defaults__ == (8,)
    assert kernel.fn.__annotations__ == _double_triton.__annotations__
    assert kernel.fn.__globals__["language"] is import_module("triton.language")
    assert kernel.fn.__globals__["libdevice"] is import_module(
        "triton.language.extra.cuda.libdevice",
    )
    assert kernel.fn.__globals__["_twice_triton"] is helper

    renamed = FunctionType(
        _double_triton.__code__,
        _double_triton.__globals__,
        "renamed_kernel",
        _double_triton.__defaults__,
    )
    renamed.__annotations__ = _double_triton.__annotations__
    renamed_kernel = jit_kernel(renamed)
    assert isinstance(renamed_kernel, _Hashed)
    assert renamed_kernel.fn.__name__ == "renamed_kernel"


def test_a_bound_kernel_keeps_its_keyword_only_defaults() -> None:
    pytest.importorskip("triton")
    kernel = jit_kernel(_keyword_only_triton)
    assert isinstance(kernel, _Hashed)
    assert kernel.fn.__kwdefaults__ == {"block": 8}


@pytest.mark.gpu_triton
def test_a_bound_kernel_calls_its_helper() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the kernel needs a CUDA device")
    kernel = jit_kernel(_double_triton, _twice_triton=jit_kernel(_twice_triton))
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    kernel[(1,)](values, block=8)
    assert torch.equal(values.cpu(), torch.arange(8, dtype=torch.float32) * 2)


@pytest.mark.gpu_triton
def test_a_kernel_runs_on_its_tensors_device_not_the_current_one() -> None:
    """Triton launches on the current device; a tensor on another one is still served."""
    if torch.cuda.device_count() < 2:
        pytest.skip("the kernel needs two CUDA devices")
    kernel = jit_kernel(_double_triton, _twice_triton=jit_kernel(_twice_triton))
    values = torch.arange(8, dtype=torch.float32, device="cuda:1")
    with torch.cuda.device(0):
        kernel[(1,)](values, block=8)
        assert torch.cuda.current_device() == 0
    assert torch.equal(values.cpu(), torch.arange(8, dtype=torch.float32) * 2)


def test_a_kernel_indexed_by_its_grid_makes_a_launch_of_it() -> None:
    pytest.importorskip("triton")
    # Another file's test may have made the class in this process already, and the
    # coverage floor counts this file's tests alone.
    _on_tensors_device.cache_clear()
    kernel = jit_kernel(_twice_triton)
    launch = kernel[(2, 3)]
    assert isinstance(launch, _Launch)
    assert (launch.kernel, launch.grid) == (kernel, (2, 3))


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [
        ((torch.zeros(1), 3), {"block": 8}),
        ((3,), {"values": torch.zeros(1), "block": 8}),
        ((3,), {"block": 8}),
    ],
    ids=["cpu-tensor", "keyword-tensor", "no-tensor"],
)
def test_a_launch_without_a_gpu_tensor_runs_as_triton_launches(
    monkeypatch: pytest.MonkeyPatch,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    monkeypatch.setattr(torch.cuda, "current_device", _no_device)
    kernel = _Recorded()
    assert _launch(kernel, (4,))(*args, **kwargs) == "ran"
    assert kernel.runs == [(args, (4,), False, kwargs, None)]


@pytest.mark.parametrize(
    ("gpu", "current", "by_keyword", "entered"),
    [(1, 0, False, 1), (0, 1, False, 0), (1, 0, True, 1), (1, 1, False, None)],
    ids=["second-gpu", "first-gpu", "keyword-tensor", "current-gpu"],
)
def test_a_launch_enters_its_tensors_gpu_only_when_another_is_current(
    monkeypatch: pytest.MonkeyPatch,
    gpu: int,
    current: int,
    by_keyword: bool,
    entered: int | None,
) -> None:
    devices = _Devices(current=current)
    monkeypatch.setattr(torch.cuda, "current_device", devices.current_device)
    monkeypatch.setattr(torch.cuda, "device", devices.device)
    kernel = _Recorded(devices)
    values = torch.zeros(1).as_subclass(_OnGpu)
    values.gpu = gpu
    args, kwargs = ((), {"values": values}) if by_keyword else ((values,), {})
    assert _launch(kernel, (4,))(*args, **kwargs) == "ran"
    assert kernel.runs == [(args, (4,), False, kwargs, entered)]
    assert devices.inside is None


def test_a_launch_size_must_be_a_positive_power_of_two() -> None:
    require_power_of_two(block=1, num_warps=4)
    with pytest.raises(ValueError, match=r"num_warps must be a positive power of two"):
        require_power_of_two(block=8, num_warps=3)
    for size in (0, -2, 6):
        with pytest.raises(ValueError, match=f"num_warps .* not {size}"):
            require_power_of_two(block=8, num_warps=size)


def test_a_registration_runs_once_per_arguments_whatever_the_threads() -> None:
    """Threads that ask together get the one registration; other arguments, their own."""
    made: list[str] = []
    registered = registered_once(partial(_register, made, threading.Event()))
    barrier = threading.Barrier(4)
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(_after(barrier, registered), ["a"] * 4))
    assert made == ["a"]
    assert all(result is results[0] for result in results)
    assert registered("b") == ["b"]
    assert registered("a") is results[0]
    assert made == ["a", "b"]


def test_a_cleared_registration_is_made_again_and_served_from_then_on() -> None:
    made: list[str] = []
    crowded = threading.Event()
    crowded.set()
    registered = registered_once(partial(_register, made, crowded))
    first = registered("a")
    registered.cache_clear()
    again = registered("a")
    assert made == ["a", "a"]
    assert again is not first
    assert registered("a") is again


def test_keyword_arguments_reach_the_registration_and_tell_registrations_apart() -> (
    None
):
    made: list[str] = []
    crowded = threading.Event()
    crowded.set()
    registered = registered_once(partial(_register, made, crowded))
    assert registered(name="a") == ["a"]
    assert registered(name="b") == ["b"]
    assert registered(name="a") == ["a"]
    assert made == ["a", "b"]


def _register(made: list[str], crowded: threading.Event, name: str) -> list[str]:
    """Register ``name``; hold the first call until four have entered, or 50 ms pass."""
    made.append(name)
    if len(made) == 4:
        crowded.set()
    crowded.wait(timeout=0.05)
    return [name]


def _after(
    barrier: threading.Barrier,
    registered: Callable[[str], list[str]],
) -> Callable[[str], list[str]]:
    """Return ``registered``, called only once every thread has reached ``barrier``."""
    return partial(_waited, barrier, registered)


def _waited(
    barrier: threading.Barrier,
    registered: Callable[[str], list[str]],
    name: str,
) -> list[str]:
    barrier.wait()
    return registered(name)


class _OnGpu(torch.Tensor):
    """A CPU tensor that reports the GPU ``gpu``, so a launch can be tested without one."""

    gpu: int = 0

    @override
    def get_device(self) -> int:
        return self.gpu


class _Devices:
    """``torch.cuda``'s current device and its ``device`` context, without a GPU."""

    def __init__(self, *, current: int) -> None:
        self.current = current
        self.inside: int | None = None

    def current_device(self) -> int:
        return self.current

    @contextmanager
    def device(self, index: int) -> Generator[None]:
        self.inside = index
        try:
            yield
        finally:
            self.inside = None


class _Recorded:
    """A kernel's ``run``, recording each launch and the device it was entered on."""

    def __init__(self, devices: _Devices | None = None) -> None:
        self.devices = devices
        self.runs: list[tuple[object, ...]] = []

    def run(
        self,
        *args: object,
        grid: tuple[int, ...],
        warmup: bool,
        **kwargs: object,
    ) -> str:
        inside = None if self.devices is None else self.devices.inside
        self.runs.append((args, grid, warmup, kwargs, inside))
        return "ran"


def _launch(kernel: _Recorded, grid: tuple[int, ...]) -> _Launch:
    return _Launch(cast("triton.JITFunction[..., object]", kernel), grid)


def _no_device() -> int:
    raise AssertionError("a launch without a GPU tensor reads no device")


def _twice_triton(x: language.tensor) -> language.tensor:
    return x + x


def _keyword_only_triton(
    values_ptr: language.tensor,
    *,
    block: language.constexpr = 8,
) -> None:
    index = language.arange(0, block)
    language.store(values_ptr + index, index)


def _double_triton(values_ptr: language.tensor, block: language.constexpr = 8) -> None:
    index = language.arange(0, block)
    doubled = _twice_triton(language.load(values_ptr + index))
    language.store(values_ptr + index, doubled)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
