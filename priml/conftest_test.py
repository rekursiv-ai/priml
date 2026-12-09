"""Tests for priml's package fixtures that no test reaches by requesting them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast, override

import pytest

from priml import conftest
from priml.distributed import testing


if TYPE_CHECKING:
    from collections.abc import Generator
    from types import TracebackType

    from priml.distributed.testing import WarmPoolGetter


_LOG: list[str] = []
"""What each ``_Pool`` did, in order; cleared by the test."""


class _Pool:
    """A ``WorkerPool`` stand-in that records being entered and exited."""

    class Config:
        def __init__(self, *, mesh_dims: dict[str, int]) -> None:
            self.mesh_dims = mesh_dims

        def make(self) -> _Pool:
            return _Pool(self.mesh_dims)

    def __init__(self, mesh_dims: dict[str, int]) -> None:
        self.mesh_dims = mesh_dims

    def __enter__(self) -> Self:
        _LOG.append(f"enter {self.mesh_dims}")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        _LOG.append(f"exit {self.mesh_dims}")


def test_warm_pools_keeps_one_pool_live_and_closes_it_for_another_mesh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank of a pool holds torch: two live meshes held 2.1 GiB, one 1.3 GiB."""
    monkeypatch.setattr(testing, "WorkerPool", _Pool)
    _LOG.clear()
    fixture = cast(
        "Generator[WarmPoolGetter]",
        conftest.warm_pools._get_wrapped_function()(),
    )

    get_pool = next(fixture)
    first = get_pool({"dp": 2})
    assert get_pool({"dp": 2}) is first
    assert get_pool({"dp": 1, "tp": 2}) is not first
    assert get_pool({"dp": 2}) is not first
    assert _LOG == [
        "enter {'dp': 2}",
        "exit {'dp': 2}",
        "enter {'dp': 1, 'tp': 2}",
        "exit {'dp': 1, 'tp': 2}",
        "enter {'dp': 2}",
    ]

    with pytest.raises(StopIteration):
        next(fixture)
    assert _LOG[5:] == ["exit {'dp': 2}"]


class _DeadPool(_Pool):
    """A pool whose respawn failed: closing it raised, as ``terminate`` once did."""

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        _LOG.append(f"exit {self.mesh_dims}")
        raise ValueError("Expected self.queue is not None.")


class _DyingFirstPool(_Pool):
    """Makes a ``_DeadPool`` first, then live ``_Pool``s."""

    class Config(_Pool.Config):
        made = 0

        @override
        def make(self) -> _Pool:
            type(self).made += 1
            kind = _DeadPool if type(self).made == 1 else _Pool
            return kind(self.mesh_dims)


def test_warm_pools_drops_a_dead_pool_when_another_mesh_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Closing the last test's dead pool must not fail the next test, or linger."""
    monkeypatch.setattr(testing, "WorkerPool", _DyingFirstPool)
    monkeypatch.setattr(_DyingFirstPool.Config, "made", 0)
    _LOG.clear()
    fixture = cast(
        "Generator[WarmPoolGetter]",
        conftest.warm_pools._get_wrapped_function()(),
    )
    get_pool = next(fixture)
    dead = get_pool({"dp": 2})

    other = get_pool({"dp": 1, "tp": 2})
    again = get_pool({"dp": 2})

    assert type(dead) is _DeadPool
    assert type(other) is _Pool
    assert type(again) is _Pool
    assert _LOG == [
        "enter {'dp': 2}",
        "exit {'dp': 2}",
        "enter {'dp': 1, 'tp': 2}",
        "exit {'dp': 1, 'tp': 2}",
        "enter {'dp': 2}",
    ]
    assert "Expected self.queue is not None." in caplog.text
    with pytest.raises(StopIteration):
        next(fixture)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
