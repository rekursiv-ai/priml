"""How a capture runs each step of the reference's side and the port's.

Every MLS-Bench capture takes its runner of steps as an argument: production
runs each step itself with :class:`RunSides`, and a test scripts the steps it
keeps out of the run (``testing.ScriptedSides``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol


if TYPE_CHECKING:
    from collections.abc import Callable


class CaptureSides(Protocol):
    """Runs each step of a capture that runs the reference or the port."""

    def __call__[**P, T](
        self,
        step: Callable[P, T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        """Run ``step`` on the arguments."""
        raise NotImplementedError


class RunSides:
    """Runs each step itself, as a real capture does."""

    def __call__[**P, T](
        self,
        step: Callable[P, T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        """Run ``step`` on the arguments."""
        return step(*args, **kwargs)
