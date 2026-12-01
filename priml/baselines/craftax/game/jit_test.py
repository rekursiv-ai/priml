"""Tests that the Numba rules the port depends on hold, and C's clamps.

One rule cannot be checked by running the game: no power operator in
``game/`` (``x ** 3`` multiplies where C calls ``powf``). It has a test here so
a violation fails before it changes bits. No test here compiles a kernel.
"""

from __future__ import annotations

from importlib import util
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, cast

import ast
import platform
import re
import sys

from llvmlite import ir
from numba.core import config
from numba.core.caching import UserProvidedCacheLocator
from numba.core.registry import cpu_target
from numba.np.numpy_support import from_dtype

import numba.core.types as nbtypes
import numpy as np
import pytest

from priml.baselines.craftax.eager import eager
from priml.baselines.craftax.game import jit as jit_module
from priml.baselines.craftax.game.jit import (
    _Caching,
    _emit_prefetch,
    _popcount_signature,
    _prefetch_signature,
    _trailing_zeros_signature,
    _UserProvidedPackageLocator,
    clampf_numba,
    clampi_numba,
    jit,
    jit_parallel,
    package_digest,
    platform_key,
    source_stamp,
)
from priml.baselines.craftax.game.mobs import spawn_mobs_numba
from priml.baselines.craftax.game.step import step_range_numba
from priml.baselines.craftax.game.testing import ir_builder


if TYPE_CHECKING:
    from collections.abc import Callable

    from numba.core.typing.templates import Signature

_CWD: Final[Path] = Path(__file__).resolve().parent
_PACKAGE: Final = "priml.baselines.craftax"
_KERNEL: Final = re.compile(
    r"^@jit(?:_parallel)?[ \t]*(?:#[^\n]*)?\n(?:@[^\n]*\n)*def (\w+)",
    re.MULTILINE,
)
"""A top-level kernel's name, as :func:`_kernels` finds it without parsing."""

_IMPORT: Final = re.compile(
    r"^from ([\w.]+) import (?:\(([^)]*)\)|(.*))$",
    re.MULTILINE,
)
"""A ``from ... import`` statement's module and the text naming what it imports."""

_CROSS_FILE_TREE: Final = {
    "a.py": (
        "from pkg.jit import jit\n\n\n@jit\ndef inner(x):\n    return x\n\n\n"
        "@jit  # Cached.\ndef helper(x):\n    return inner(x)\n"
    ),
    "b.py": (
        "from pkg.a import helper, inner\nfrom pkg.jit import jit, jit_parallel\n\n\n"
        "@jit_parallel\n@staticmethod\ndef outer(x):\n    return inner(x)\n\n\n"
        "@jit\ndef noted(x):\n    return helper(x)\n\n\n"
        "def plain(x):\n    return inner(x)\n"
    ),
    "c.py": "from pkg.a import inner\n\n\ndef plain(x):\n    return inner(x)\n",
    "game/d.py": (
        "from pkg.a import inner\nfrom pkg.jit import jit\n\n\n"
        "@jit\ndef in_game(x):\n    return inner(x)\n"
    ),
}
"""Kernel files of a package ``pkg``: two calls in ``b`` cross into ``a``."""
_ADD_ONE: Final = (
    "from priml.baselines.craftax.game.jit import jit\n\n\n"
    "@jit\ndef add_one(x: int) -> int:\n    return x + 1\n"
)
"""A kernel module the cache-locator tests write and load from a path."""


class _Twice(Protocol):
    """The module a cache-stamp test writes and loads from a path."""

    twice: Callable[[int], int]


class _AddOne(Protocol):
    """The :data:`_ADD_ONE` module, loaded from a path."""

    add_one: Callable[[int], int]


@jit
def _identity(x: int) -> int:
    return x


@jit_parallel
def _parallel_identity(x: int) -> int:
    return x


def test_the_decorator_pins_the_options_parity_depends_on() -> None:
    options = _identity.targetoptions
    assert options["nogil"] is True
    assert options["fastmath"] is False
    assert options["error_model"] == "numpy"
    assert options["boundscheck"] is False
    assert options.get("parallel", False) is False


def test_the_parallel_decorator_adds_prange_to_the_same_options() -> None:
    options = _parallel_identity.targetoptions
    assert options["parallel"] is True
    assert options["nogil"] is True
    assert options["fastmath"] is False
    assert options["error_model"] == "numpy"
    assert options["boundscheck"] is False


def test_game_kernels_use_no_power_operator() -> None:
    offenders = [
        f"{path.name}:{node.lineno}"
        for path in sorted(_CWD.glob("*.py"))
        # A file without the two characters holds no power node, so only those with
        # them are parsed and walked.
        if not path.name.endswith("_test.py")
        and "**" in path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.Pow)
    ]
    assert not offenders, offenders


def test_the_package_digest_changes_with_any_non_test_source(tmp_path: Path) -> None:
    for name in ("mobs.py", "step.py", "mobs_test.py"):
        (tmp_path / name).write_text(f"# {name}\n")
    before = package_digest(tmp_path)
    (tmp_path / "mobs_test.py").write_text("# edited\n")
    assert package_digest(tmp_path) == before
    (tmp_path / "mobs.py").write_text("# edited\n")
    assert package_digest(tmp_path) != before


def test_the_source_stamp_covers_game_the_kernels_file_and_the_libm(
    tmp_path: Path,
) -> None:
    for name in ("kernels.py", "experiments.py", "case_test.py"):
        (tmp_path / name).write_text(f"# {name}\n")
    kernels = tmp_path / "kernels.py"
    in_test = tmp_path / "case_test.py"
    before = source_stamp(kernels), source_stamp(in_test)
    assert before[0].startswith(f"{package_digest(_CWD)}-")
    assert before[0].endswith(f"-{platform_key()}")
    # A file beside the kernels', which none of them calls, recompiles nothing.
    (tmp_path / "experiments.py").write_text("# edited\n")
    assert (source_stamp(kernels), source_stamp(in_test)) == before
    kernels.write_text("# edited\n")
    assert source_stamp(kernels) != before[0]
    in_test.write_text("# edited\n")
    assert source_stamp(in_test) != before[1]


def test_a_kernel_outside_game_calls_no_kernel_of_another_file_outside_game() -> None:
    """Its stamp covers ``game/`` and its own file, so such a callee could go stale."""
    assert _cross_file_kernel_calls(_CWD.parent, package=_PACKAGE) == []


def test_the_cross_file_check_finds_only_a_kernel_calling_another_files(
    tmp_path: Path,
) -> None:
    # Same-file calls, plain callers, ``game/`` and files without kernels pass.
    for name, text in _CROSS_FILE_TREE.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    assert _cross_file_kernel_calls(tmp_path, package="pkg") == [
        "pkg.b.outer calls pkg.a.inner",
        "pkg.b.noted calls pkg.a.helper",
    ]


def test_every_kernel_is_cached_under_its_source_stamp(tmp_path: Path) -> None:
    # A caller's machine code embeds its callees, so a caller's cache must go
    # stale when any source it may call does, not only its own file.
    module = tmp_path / "twice.py"
    module.write_text(
        "from priml.baselines.craftax.game.jit import jit\n\n\n"
        "@jit\ndef twice(x: int) -> int:\n    return 2 * x\n",
    )
    spec = util.spec_from_file_location("twice", module)
    assert spec is not None
    assert spec.loader is not None
    loaded = util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    twice = cast("_Twice", loaded).twice
    kernels: list[tuple[object, Path]] = [(_identity, _CWD / "jit_test.py")]
    kernels += [(_parallel_identity, _CWD / "jit_test.py")]
    kernels += [(step_range_numba, _CWD / "step.py")]
    kernels += [(spawn_mobs_numba, _CWD / "mobs.py"), (twice, module)]
    for kernel, source in kernels:
        assert isinstance(kernel, _Caching)
        stamp = kernel._cache._impl.locator.get_source_stamp()
        assert stamp == source_stamp(source), source


def test_a_kernel_in_a_read_only_tree_caches_in_the_user_wide_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without NUMBA_CACHE_DIR and with an unwritable __pycache__, Numba's own
    # chain falls back to its user-wide cache; importing the module raised here.
    monkeypatch.setattr(config, "CACHE_DIR", "")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tree = tmp_path / "tree"
    tree.mkdir()
    module = tree / "read_only.py"
    module.write_text(_ADD_ONE)
    tree.chmod(0o555)
    try:
        add_one = _load_add_one(module)
        assert isinstance(add_one, _Caching)
        locator = add_one._cache._impl.locator
        assert Path(locator.get_cache_path()).is_relative_to(tmp_path)
        assert locator.get_source_stamp() == source_stamp(module)
    finally:
        tree.chmod(0o755)


@pytest.mark.parametrize(
    ("libc", "named"),
    [(("glibc", "2.39"), "glibc2.39"), (("", ""), "libsystem")],
)
def test_platform_key_names_the_libc(
    monkeypatch: pytest.MonkeyPatch,
    libc: tuple[str, str],
    named: str,
) -> None:
    # ``libc_ver`` scans the interpreter binary, 30 ms on the Mac, so its answer is
    # given; the uncached key leaves the process's own cached one as it was.
    monkeypatch.setattr(platform, "libc_ver", lambda: libc)
    key = platform_key.__wrapped__()
    assert key == f"{sys.platform}-{platform.machine()}-{named}"


def test_stamping_kernel_files_reads_the_libc_version_at_most_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # platform.libc_ver() scans the interpreter binary (30 ms on the Mac); once
    # per kernel file it cost importing game.step 385 ms.
    calls: list[tuple[object, ...]] = []
    libc_ver = platform.libc_ver

    def counted(*args: object) -> tuple[str, str]:
        calls.append(args)
        return libc_ver()

    monkeypatch.setattr(platform, "libc_ver", counted)
    for name in ("kernels.py", "more_kernels.py"):
        (tmp_path / name).write_text(f"# {name}\n")
        source_stamp(tmp_path / name)
    assert len(calls) <= 1


@eager()
def test_clamps_check_low_before_high_like_c() -> None:
    assert clampi_numba(5, 0, 3) == 3
    assert clampi_numba(-1, 0, 3) == 0
    assert clampi_numba(2, 0, 3) == 2
    # With low > high, C returns low for a value below low, else high.
    assert clampi_numba(1, 4, 2) == 4
    assert clampi_numba(9, 4, 2) == 2
    assert clampf_numba(
        np.float32(1.5),
        np.float32(0.0),
        np.float32(1.0),
    ) == np.float32(1.0)
    assert clampf_numba(
        np.float32(-0.5),
        np.float32(0.0),
        np.float32(1.0),
    ) == np.float32(0.0)
    assert clampf_numba(
        np.float32(0.25),
        np.float32(0.0),
        np.float32(1.0),
    ) == np.float32(0.25)


@pytest.mark.parametrize(
    ("typing", "emitted"),
    [
        (_popcount_signature, 'call i64 @"llvm.ctpop.i64"(i64 %".1")'),
        (_trailing_zeros_signature, 'call i64 @"llvm.cttz.i64"(i64 %".1", i1 0)'),
    ],
    ids=["popcount", "trailing_zeros"],
)
def test_each_bit_count_is_one_llvm_intrinsic_on_a_word(
    typing: Callable[[object, nbtypes.Type], tuple[Signature, Callable[..., ir.Value]]],
    emitted: str,
) -> None:
    signature, emit = typing(None, nbtypes.uint64)
    assert signature == nbtypes.int64(nbtypes.uint64)
    builder, args = ir_builder(ir.IntType(64))
    emit(cpu_target.target_context, builder, signature, args)
    assert emitted in str(builder.module)


def test_a_prefetch_reads_a_records_line_and_types_no_other_argument() -> None:
    record = from_dtype(np.dtype([("x", np.int64)]))
    signature = _prefetch_signature(None, record, nbtypes.intp)
    assert signature == (nbtypes.void(record, nbtypes.intp), _emit_prefetch)
    assert _prefetch_signature(None, nbtypes.int64, nbtypes.intp) is None
    builder, args = ir_builder(ir.IntType(64).as_pointer(), ir.IntType(64))
    _emit_prefetch(cpu_target.target_context, builder, nbtypes.void(), args)
    # A read (0), kept in every level (3), of data (1): ``__builtin_prefetch(p, 0, 3)``.
    prefetched = (
        r'call void @"llvm\.prefetch\.p0"\(i8\* %"\.\d+", i32 0, i32 3, i32 1\)'
    )
    assert re.search(prefetched, str(builder.module))


# A file is parsed only when its ``from ... import`` text names another kernel file's
# kernel: a call to it by name needs that import.
def _cross_file_kernel_calls(root: Path, *, package: str) -> list[str]:
    """Return each call a kernel outside ``game/`` makes to another such file's kernel."""
    texts: dict[str, str] = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if parts[0] != "game" and b"@jit" in (data := path.read_bytes()):
            texts[".".join((package, *parts))] = data.decode()
    kernels = {
        module: set(cast("list[str]", _KERNEL.findall(text)))
        for module, text in texts.items()
    }
    offenders: list[str] = []
    for module, text in texts.items():
        if not any(
            kernels.get(source, set()).intersection(re.findall(r"\w+", one or many))
            for source, many, one in cast(
                "list[tuple[str, str, str]]",
                _IMPORT.findall(text),
            )
        ):
            continue
        tree = ast.parse(text)
        imported = _imported_names(tree)
        foreign = {n for n, source in imported.items() if n in kernels.get(source, ())}
        for kernel in _kernels(tree) if foreign else ():
            offenders += [
                f"{module}.{kernel.name} calls {imported[node.func.id]}.{node.func.id}"
                for node in ast.walk(kernel)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in foreign
            ]
    return offenders


def _kernels(tree: ast.Module) -> list[ast.FunctionDef]:
    """Return a module's top-level functions decorated ``@jit`` or ``@jit_parallel``."""
    return [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(decorator, ast.Name) and decorator.id in {"jit", "jit_parallel"}
            for decorator in node.decorator_list
        )
    ]


def _imported_names(tree: ast.Module) -> dict[str, str]:
    """Map each name a module imports through ``from ... import`` to its module."""
    return {
        alias.asname or alias.name: node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module is not None
        for alias in node.names
    }


def _load_add_one(module: Path) -> Callable[[int], int]:
    """Load the :data:`_ADD_ONE` source written at ``module`` and return its kernel."""
    spec = util.spec_from_file_location(module.stem, module)
    assert spec is not None
    assert spec.loader is not None
    loaded = util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return cast("_AddOne", loaded).add_one


def test_a_kernel_in_a_writable_tree_caches_beside_its_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``NUMBA_CACHE_DIR`` unset, Numba caches in the tree's ``__pycache__``."""
    monkeypatch.setattr(config, "CACHE_DIR", "")
    module = tmp_path / "writable.py"
    module.write_text(_ADD_ONE)
    add_one = _load_add_one(module)
    assert isinstance(add_one, _Caching)
    locator = add_one._cache._impl.locator
    assert Path(locator.get_cache_path()) == tmp_path / "__pycache__"
    assert locator.get_source_stamp() == source_stamp(module)


def test_a_kernel_under_numba_cache_dir_caches_there(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With ``NUMBA_CACHE_DIR`` set, the first locator of Numba's chain holds the cache."""
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "cache"))
    module = tmp_path / "provided.py"
    module.write_text(_ADD_ONE)
    add_one = _load_add_one(module)
    assert isinstance(add_one, _Caching)
    locator = add_one._cache._impl.locator
    assert isinstance(locator, _UserProvidedPackageLocator)
    assert Path(locator.get_cache_path()).is_relative_to(tmp_path / "cache")
    assert locator.get_source_stamp() == source_stamp(module)


def test_a_copy_of_the_checkout_reads_the_kernel_cache_the_checkout_wrote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under ``NUMBA_CACHE_DIR`` a kernel's directory is named by its path in the tree.

    Each mutation-testing snapshot is a copy of the checkout elsewhere; named by
    the absolute path, as Numba names it, every copy recompiled every kernel.
    """
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path / "cache"))
    copy = tmp_path / "snapshot" / _CWD.relative_to(jit_module._ROOT)
    paths = [
        _UserProvidedPackageLocator.get_suitable_cache_subpath(
            str(directory / "step.py"),
        )
        for directory in (_CWD, copy)
    ]
    # The package path, wherever the tree is exported: ``priml.`` in public.
    assert paths[0] == jit_module.__name__.rpartition(".")[0].replace(".", "_")
    monkeypatch.setattr(jit_module, "_ROOT", tmp_path / "snapshot")
    assert (
        _UserProvidedPackageLocator.get_suitable_cache_subpath(str(copy / "step.py"))
        == paths[0]
    )
    outside = tmp_path / "elsewhere" / "kernel.py"
    assert _UserProvidedPackageLocator.get_suitable_cache_subpath(str(outside)) == (
        UserProvidedCacheLocator.get_suitable_cache_subpath(str(outside))
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
