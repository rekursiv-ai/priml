"""Make ``os.fsync`` a no-op for this package's tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import os

import pytest


if TYPE_CHECKING:
    from collections.abc import Iterator


# The archive fsyncs every shard file and its directory, 5-30 ms each on a laptop disk;
# it put 99 of world_model's 108 tests over 100 ms (measured). Session-scoped, so a
# module-scoped fixture, which sets up before any function-scoped one, skips it too.
@pytest.fixture(autouse=True, scope="session")
def _skip_fsync() -> Iterator[None]:
    """Make ``os.fsync`` a no-op: a unit test never crashes the host it syncs for."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "fsync", _no_fsync)
        yield


def _no_fsync(fd: int) -> None:
    del fd
