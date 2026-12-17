"""The flags that make a pytest run rewrite goldens instead of asserting them.

Two flags, registered by priml's ``conftest.py`` (which the monorepo root's
calls, so every suite sees them); the ``regenerate_golden`` and
``regenerate_b4b`` fixtures read them:

- ``--regenerate-golden``: text goldens (config pprints, rendered text).
- ``--regenerate-b4b``: bit-for-bit tensor goldens.

Flags, not environment variables: pytest rejects a misspelled flag, and a flag
cannot linger in a shell to silently rewrite every later run's goldens.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import pytest


__all__ = ["add_options", "b4b", "golden"]


def golden(config: pytest.Config) -> bool:
    """Return whether this run rewrites text goldens (``--regenerate-golden``).

    Args:
      config: The run's pytest config.

    Returns:
      rewrite: The flag's value.

    """
    return bool(config.getoption("--regenerate-golden"))


def b4b(config: pytest.Config) -> bool:
    """Return whether this run rewrites tensor goldens (``--regenerate-b4b``).

    Args:
      config: The run's pytest config.

    Returns:
      rewrite: The flag's value.

    """
    return bool(config.getoption("--regenerate-b4b"))


def add_options(parser: pytest.Parser) -> None:
    """Register ``--regenerate-golden`` and ``--regenerate-b4b``, once per parser.

    Both the monorepo's root conftest and priml's call this: priml's so the
    export ships the flags, the root's so suites outside priml see them. A run
    of priml tests loads both, and pytest refuses a second ``addoption``.

    Args:
      parser: The pytest option parser.

    """
    group = parser.getgroup("regenerate", "golden regeneration")
    if group.options:
        return
    group.addoption(
        "--regenerate-golden",
        action="store_true",
        default=False,
        help="Rewrite text goldens instead of asserting against them.",
    )
    group.addoption(
        "--regenerate-b4b",
        action="store_true",
        default=False,
        help="Rewrite bit-for-bit tensor goldens instead of asserting against them.",
    )
