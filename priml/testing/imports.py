"""Leave the interpreter's import state as a block found it."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, cast

import sys


if TYPE_CHECKING:
    from collections.abc import Generator
    from importlib.machinery import ModuleSpec


@contextmanager
def import_isolation() -> Generator[None]:
    """Restore ``sys.path`` and ``sys.modules`` on exit, even when the block raises.

    For tests whose code under test imports a reference checkout itself: it
    prepends the clone to ``sys.path`` and loads bare names (``model``,
    ``train``, ``src``) that ``monkeypatch`` cannot undo, since it never saw
    them set. Left behind, such a name shadows the next test's import of the
    same name and makes the suite depend on test order.

    A module the block imported is dropped unless it was found where the
    entry-time ``sys.path`` already reached (an installed package, the
    stdlib, this repo) or is built in. Those stay: they are what any later
    import would load anyway, and dropping one forces a native extension
    (triton under ``torch._inductor``) to initialize twice, which aborts the
    process. Modules the block replaced or removed are put back. ``sys.path``
    is restored in place and rebound to the same list.

    Yields:
      None: Control to the block.

    """
    path = sys.path
    entries = list(path)
    modules = dict(sys.modules)
    try:
        yield
    finally:
        roots = tuple(Path(entry).resolve() for entry in entries)
        # Judged before any removal: a namespace package recomputes its
        # locations through its parent, which must still be importable.
        dropped = [
            name
            for name, module in list(sys.modules.items())
            if name not in modules and not _reachable(module, roots)
        ]
        for name in dropped:
            del sys.modules[name]
        sys.modules.update(modules)
        path[:] = entries
        sys.path = path


# ``sys.modules`` may hold what is no module: ``None`` blocks an import, and a test
# may bind any object as a fake.
def _reachable(module: object, roots: tuple[Path, ...]) -> bool:
    """Report whether ``module`` is built in or loaded from beneath ``roots``."""
    spec = cast("ModuleSpec | None", getattr(module, "__spec__", None))
    if spec is None:
        return False
    if spec.origin in {"built-in", "frozen"}:
        return True
    if spec.origin is not None:
        places = [spec.origin]
    elif spec.submodule_search_locations is not None:
        places = list(spec.submodule_search_locations)
    else:
        return False
    return bool(places) and all(
        any(Path(place).resolve().is_relative_to(root) for root in roots)
        for place in places
    )
