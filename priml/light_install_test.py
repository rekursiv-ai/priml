"""A bare ``pip install priml`` imports every layer but data, testing and baselines.

Each extra (``huggingface``, ``cuda``, ``vision``, ...) holds packages that only
some functions use, and those functions import them when called. A module that
imports one when it is imported would make ``import priml.model`` fail on a bare
install. ``data`` decodes media and reads parquet, so it is the extras' own layer;
each baseline has an extra of its own. ``testing`` is test-only, never imported by
production code, so it may import a test dependency such as triton.
"""

from __future__ import annotations

from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

import sys
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from treekle import from_plain

from priml.lib.testing.import_graph import Counted, import_graph


if TYPE_CHECKING:
    from collections.abc import Iterable


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_core_modules_import_no_package_of_an_extra() -> None:
    # The monorepo and the export name this package differently.
    base = __name__.rpartition(".")[0]
    blocked = _extra_import_names()
    modules = _core_modules(base)
    assert {f"{base}.model.transformer.qwen3", f"{base}.train.train_loop"} <= set(
        modules,
    )

    graph = import_graph(
        modules,
        path=[str(_CWD.parents[base.count(".")]), *sys.path],
        follow=lambda name: name.startswith((f"{base}.", "loop.")),
        counted=Counted.IMPORT_TIME,
    )

    reached = {
        module: sorted(name for name in names if name in blocked)
        for module, names in graph.items()
    }
    reached = {module: names for module, names in reached.items() if names}
    assert not reached, "a core module imports an extra's package:\n" + "\n".join(
        f"{module} imports {', '.join(names)}"
        for module, names in sorted(reached.items())
    )


def test_extra_import_names_cover_each_extra() -> None:
    """Packages whose import name differs from their distribution's are found."""
    blocked = _extra_import_names()
    assert {"PIL", "turbojpeg", "transformers", "wandb"} <= blocked
    assert not {"torch", "numpy"} & blocked


@cache
def _extra_import_names() -> frozenset[str]:
    """Return the top-level import name of each package only an extra installs."""
    project = _project()
    # The export adds an extra per torch build (``cu126``, ...) that repeats torch.
    return frozenset(
        _requirement_import_names(
            text
            for extra in project["optional-dependencies"].values()
            for text in extra
        )
        - _requirement_import_names(project["dependencies"]),
    )


def _project() -> _Project:
    """Return the public metadata's requirements and extras."""
    # The monorepo keeps them in the export's pyproject delta; the exported package
    # has the rendered pyproject.toml at its root instead.
    for candidate in (
        _CWD / ".export" / "pyproject.delta.toml",
        _CWD.parent / "pyproject.toml",
    ):
        if candidate.is_file():
            return from_plain(tomllib.loads(candidate.read_text()), _Pyproject)[
                "project"
            ]
    raise FileNotFoundError("no pyproject.toml or pyproject.delta.toml found")


def _requirement_import_names(requirements: Iterable[str]) -> set[str]:
    """Return the top-level import names of the packages ``requirements`` name."""
    return {
        name for text in requirements for name in _import_names(Requirement(text).name)
    }


def _import_names(requirement: str) -> set[str]:
    """Return the top-level names the installed distribution ``requirement`` provides."""
    try:
        installed = distribution(requirement)
    except PackageNotFoundError:
        # A sibling package the monorepo holds as source is not installed.
        return {canonicalize_name(requirement).replace("-", "_")}
    declared = installed.read_text("top_level.txt")
    if declared is not None:
        return set(declared.split())
    # A wheel without ``top_level.txt`` lists its files; a top-level package is a
    # directory, a top-level module a ``.py`` file.
    tops = {
        file.parts[0].removesuffix(".py")
        for file in installed.files or ()
        if file.suffix == ".py" or len(file.parts) > 1
    }
    return {top for top in tops if top.isidentifier()}


def _core_modules(base: str) -> list[str]:
    """Return the dotted name of every module a bare install imports, tests excluded."""
    modules: list[str] = []
    for path in sorted(_CWD.rglob("*.py")):
        parts = path.relative_to(_CWD).with_suffix("").parts
        if (
            parts[0] in {"baselines", "data", "testing"}
            or path.stem in {"conftest", "__main__"}
            or path.stem.endswith("_test")
            # A script beside the package, not a module of it.
            or not all(
                (_CWD.joinpath(*parts[:depth]) / "__init__.py").is_file()
                for depth in range(1, len(parts))
            )
        ):
            continue
        name = parts[:-1] if path.stem == "__init__" else parts
        modules.append(".".join((base, *name)))
    return modules


_Project = TypedDict(
    "_Project",
    {"dependencies": list[str], "optional-dependencies": dict[str, list[str]]},
)


class _Pyproject(TypedDict):
    project: _Project


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
