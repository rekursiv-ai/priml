from __future__ import annotations

from importlib import machinery
from pathlib import Path

import importlib
import sys
import types

import pytest

from priml.testing.imports import import_isolation


def test_import_isolation_drops_what_the_block_imported_and_prepended(
    tmp_path: Path,
) -> None:
    source = tmp_path / "isolated_bare_name.py"
    source.write_text("")
    path = list(sys.path)
    with import_isolation():
        sys.path.insert(0, str(tmp_path))
        assert importlib.import_module("isolated_bare_name").__file__ == str(source)
    assert "isolated_bare_name" not in sys.modules
    assert sys.path == path


def test_import_isolation_drops_a_namespace_package_inside_a_dropped_parent(
    tmp_path: Path,
) -> None:
    """The parent leaves first, so the child's locations must be read before."""
    (tmp_path / "isolated_parent" / "namespace").mkdir(parents=True)
    (tmp_path / "isolated_parent" / "__init__.py").write_text("")
    (tmp_path / "isolated_parent" / "namespace" / "leaf.py").write_text("")
    with import_isolation():
        sys.path.insert(0, str(tmp_path))
        importlib.import_module("isolated_parent.namespace.leaf")
    assert not [m for m in sys.modules if m.split(".")[0] == "isolated_parent"]


def test_import_isolation_drops_stubs_and_namespace_packages_of_the_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A namespace package spanning an entry-time root and the clone is the clone's."""
    installed, clone = tmp_path / "installed", tmp_path / "clone"
    for root in (installed, clone):
        (root / "isolated_namespace").mkdir(parents=True)
    (clone / "isolated_namespace" / "leaf.py").write_text("")
    monkeypatch.syspath_prepend(str(installed))
    with import_isolation():
        sys.path.insert(0, str(clone))
        importlib.import_module("isolated_namespace.leaf")
        sys.modules["isolated_stub"] = types.ModuleType("isolated_stub")
        stub = types.ModuleType("isolated_spec_stub")
        stub.__spec__ = machinery.ModuleSpec("isolated_spec_stub", None)
        sys.modules["isolated_spec_stub"] = stub
        package = types.ModuleType("isolated_package_stub")
        package.__spec__ = machinery.ModuleSpec(
            "isolated_package_stub",
            None,
            is_package=True,
        )
        sys.modules["isolated_package_stub"] = package
    for name in (
        "isolated_namespace",
        "isolated_namespace.leaf",
        "isolated_stub",
        "isolated_spec_stub",
        "isolated_package_stub",
    ):
        assert name not in sys.modules


def test_import_isolation_keeps_what_the_entry_path_already_reached(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping these would re-initialize native extensions (triton) and abort.

    The working directory sits outside every root, and relative entries are
    gone, so ``built-in`` read as a relative path would reach nothing.
    """
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    monkeypatch.setattr(sys, "path", [p for p in sys.path if Path(p).is_absolute()])
    (tmp_path / "isolated_installed.py").write_text("")
    (tmp_path / "isolated_installed_package").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    builtin = types.ModuleType("isolated_builtin")
    builtin.__spec__ = machinery.ModuleSpec("isolated_builtin", None, origin="built-in")
    kept = ("isolated_installed", "isolated_installed_package", "isolated_builtin")
    # Set then deleted, so the patch's undo deletes what the block keeps.
    for name in kept:
        monkeypatch.setitem(sys.modules, name, builtin)
        monkeypatch.delitem(sys.modules, name)
    with import_isolation():
        installed = importlib.import_module("isolated_installed")
        package = importlib.import_module("isolated_installed_package")
        sys.modules["isolated_builtin"] = builtin
    assert sys.modules["isolated_installed"] is installed
    assert sys.modules["isolated_installed_package"] is package
    assert sys.modules["isolated_builtin"] is builtin


def test_import_isolation_restores_replaced_and_removed_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replaced, removed = types.ModuleType("replaced"), types.ModuleType("removed")
    monkeypatch.setitem(sys.modules, "isolated_replaced", replaced)
    monkeypatch.setitem(sys.modules, "isolated_removed", removed)
    with import_isolation():
        sys.modules["isolated_replaced"] = types.ModuleType("other")
        del sys.modules["isolated_removed"]
    assert sys.modules["isolated_replaced"] is replaced
    assert sys.modules["isolated_removed"] is removed


def _fail_inside_isolation() -> None:
    with import_isolation():
        sys.path.append("isolated-entry")
        sys.modules["isolated_raised"] = types.ModuleType("isolated_raised")
        raise RuntimeError("block failed")


def test_import_isolation_restores_after_the_block_raises() -> None:
    path = list(sys.path)
    with pytest.raises(RuntimeError, match="block failed"):
        _fail_inside_isolation()
    assert "isolated_raised" not in sys.modules
    assert sys.path == path


def test_import_isolation_drops_an_entry_that_is_no_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``None`` blocks an import and a bare object fakes one; neither has a spec."""
    path = list(sys.path)
    with import_isolation():
        sys.path.append("isolated-entry")
        monkeypatch.setitem(sys.modules, "isolated_blocked", None)
        monkeypatch.setitem(sys.modules, "isolated_fake", types.SimpleNamespace())
    assert "isolated_blocked" not in sys.modules
    assert "isolated_fake" not in sys.modules
    assert sys.path == path


def test_import_isolation_keeps_the_path_list_object() -> None:
    """``sys.path`` is restored in place: holders of the list see the restore."""
    path = sys.path
    with import_isolation():
        sys.path = [*path, "isolated-entry"]
    assert sys.path is path
    assert "isolated-entry" not in path


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
