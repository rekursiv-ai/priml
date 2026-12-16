"""Testing utilities."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, override

import math
import sys
import traceback

import pytest


if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path
    from types import ModuleType

    from torch.overrides import TorchFunctionMode

    import torch
else:
    from wrapt import lazy_import

    # Deferred, not `try: import torch`: the repo-root conftest re-exports
    # ``cleanup_cuda`` through ``priml.conftest``, so an eager import here
    # would load torch at collection time for every package in the repo.
    torch = lazy_import("torch")


@pytest.fixture(autouse=True)
def cleanup_cuda(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    """Reclaim CUDA memory symmetrically around each test (no-op on CPU).

    Only acts when torch is already imported: a test that never loaded torch
    has no CUDA cache to reclaim, and importing it here would make torch a
    dependency of every test the autouse scope reaches. Initialization is a
    flag read, so no test probes the driver merely by running.

    Teardown first undoes the test's ``monkeypatch``. ``isolate_user_dirs``
    creates it before this fixture, so it would otherwise unwind only after
    this teardown, and ``synchronize`` reads ``is_initialized`` and
    ``current_device`` through the very module a test fakes: a faked device 2
    was an invalid ordinal on a two-GPU host whose worker held a context.

    Args:
      monkeypatch: The test's own patcher, undone before the teardown reclaim.

    Yields:
      None: Control to the test.

    """
    if _cuda_is_initialized():
        _reclaim_cuda()
    yield
    monkeypatch.undo()
    if _cuda_is_initialized():
        _reclaim_cuda()


@pytest.fixture(scope="session")
def regenerate_golden(pytestconfig: pytest.Config) -> bool:
    """Return whether this run rewrites text goldens (``--regenerate-golden``)."""
    return bool(pytestconfig.getoption("--regenerate-golden"))


@pytest.fixture(scope="session")
def regenerate_b4b(pytestconfig: pytest.Config) -> bool:
    """Return whether this run rewrites tensor goldens (``--regenerate-b4b``)."""
    return bool(pytestconfig.getoption("--regenerate-b4b"))


@contextmanager
def torch_compiler_isolation() -> Generator[None]:
    """Isolate torch.compile process-global state around a block of code.

    Wrap any block whose code calls ``torch.compile``. On exit it resets Dynamo
    and clears Inductor's caches, so nothing downstream reuses the block's
    guards or codegen. Blocks that never import Dynamo skip the reset entirely.

    Yields:
      None: Control returns to the wrapped block.

    """
    try:
        yield
    finally:
        # Skip when the block never compiled: plain ``import torch`` pulls in
        # neither Dynamo nor Inductor, so most tests avoid loading Inductor at
        # all here. An ``if`` rather than an early ``return`` -- a ``return``
        # inside ``finally`` would discard an in-flight exception.
        if "torch._dynamo" in sys.modules:
            from torch._inductor.utils import (  # noqa: PLC0415 -- Test fixtures load optional training dependencies only when requested.
                clear_caches,
            )

            torch._dynamo.reset()  # noqa: SLF001 -- The fixture resets the private runtime state under test.
            clear_caches()


@contextmanager
def single_rank_group(rendezvous: Path) -> Generator[None]:
    """Hold a one-rank gloo process group, enough to build a DTensor on CPU.

    Args:
      rendezvous: A directory the test owns; the group meets in a file there.

    Yields:
      None: Control to the block, with the default group initialized.

    """
    torch.distributed.init_process_group(
        backend="gloo",
        init_method=(rendezvous / "gloo-rendezvous").resolve().as_uri(),
        rank=0,
        world_size=1,
    )
    try:
        yield
    finally:
        torch.distributed.destroy_process_group()


def poison_free_pool(*shapes: tuple[int, ...], blocks: int = 32) -> None:
    """Leave NaN in freed heap blocks that a later ``torch.empty`` may reuse.

    A module that allocates parameters with ``torch.empty`` and defers filling
    them to an external initializer hands its caller whatever the allocator had
    left in that block. A unit test that builds such a module directly then
    passes or fails on what previous tests happened to free, not on the module.
    Poisoning first makes that dependence visible: a parameter the module leaves
    unwritten reads back NaN instead of plausible-looking numbers.

    Best effort by construction -- which block a platform's allocator returns is
    its own business, so a caller must assert that values it *does* define are
    correct, never that unwritten memory is observably poisoned. Filling many
    blocks per shape rather than one keeps this effective on allocators that do
    not reuse most-recently-freed blocks first.

    Args:
      shapes: Every parameter shape the module under test allocates. The
        allocator pools by block size, so a shape that is not poisoned can
        still come back clean.
      blocks: How many blocks to fill and free per shape.

    """
    for shape in shapes:
        # Built and dropped one at a time rather than held in a list: each block
        # has to be freed before the next same-size allocation can receive it.
        for _ in range(blocks):
            block = torch.full(shape, math.nan)
            del block


@pytest.fixture
def placed_factories() -> Callable[[ModuleType], TorchFunctionMode]:
    """Return a mode, per module, failing each tensor factory it calls without a device.

    A factory that names no device builds on the default one: the inputs' own
    on a CPU-only host, so no CPU test sees a factory that forgot them. The
    mode fails a factory call whose caller is ``module`` itself; a factory
    torch's own Python code calls is torch's, not the module's. Opt-in: request
    it by name.

    Returns:
      mode: Called with a module, the mode to enter around the code under test.

    """
    factories = frozenset(
        (
            torch.arange,
            torch.empty,
            torch.eye,
            torch.full,
            torch.ones,
            torch.rand,
            torch.randint,
            torch.randn,
            torch.tensor,
            torch.zeros,
        ),
    )

    class Placed(torch.overrides.TorchFunctionMode):
        def __init__(self, module: ModuleType) -> None:
            super().__init__()
            self.path = module.__file__

        @override
        def __torch_function__(
            self,
            func: Callable[..., object],
            types: object,
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            kwargs = kwargs or {}
            if (
                func in factories
                and traceback.extract_stack(limit=2)[0].filename == self.path
                and kwargs.get("device") is None
            ):
                raise ValueError(f"{func} names no device")
            return func(*args, **kwargs)

    return Placed


def _cuda_is_initialized() -> bool:
    """Report whether a CUDA context exists in this process."""
    return "torch" in sys.modules and torch.cuda.is_initialized()


def _reclaim_cuda() -> None:
    """Synchronize the current device and empty the CUDA cache; callers gate on CUDA."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
