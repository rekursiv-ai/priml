"""Tests of the Triton binding for modules that import Triton lazily."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import import_module
from types import FunctionType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import threading

import pytest
import torch

from priml.triton_jit import jit_kernel, registered_once, require_power_of_two


if TYPE_CHECKING:
    from collections.abc import Callable

    from triton import language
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


@pytest.mark.gpu_triton
def test_a_bound_kernel_calls_its_helper() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the kernel needs a CUDA device")
    kernel = jit_kernel(_double_triton, _twice_triton=jit_kernel(_twice_triton))
    values = torch.arange(8, dtype=torch.float32, device="cuda")
    kernel[(1,)](values, block=8)
    assert torch.equal(values.cpu(), torch.arange(8, dtype=torch.float32) * 2)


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


def _twice_triton(x: language.tensor) -> language.tensor:
    return x + x


def _double_triton(values_ptr: language.tensor, block: language.constexpr = 8) -> None:
    index = language.arange(0, block)
    doubled = _twice_triton(language.load(values_ptr + index))
    language.store(values_ptr + index, doubled)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
