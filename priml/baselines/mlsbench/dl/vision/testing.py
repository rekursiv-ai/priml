"""A scripted stand-in for the sides of every MLS-Bench task's capture."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, cast

import contextlib
import inspect
import io

from priml.baselines.mlsbench.dl.vision.sides import RunSides


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torch import Tensor, nn

    import torch

    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")


type Call = tuple[tuple[object, ...], dict[str, object]]
"""One call's positional and keyword arguments."""


class ScriptedSides:
    """Runs a capture's steps as scripted: each stand-in in place of its step.

    A step with no stand-in runs itself, so a test scripts only the runs it
    keeps out of the capture. A stand-in may accept any call, so the call is
    held to the step's own signature, and a runner handed on must be this one.

    Args:
      stand_ins: Each scripted step to the callable run in its place, on the
        same arguments.

    """

    def __init__(
        self,
        stand_ins: Mapping[Callable[..., object], Callable[..., object]],
    ) -> None:
        self.stand_ins = stand_ins

    def __call__[**P, T](
        self,
        step: Callable[P, T],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        """Run ``step``'s stand-in, or ``step`` when it has none.

        Raises:
          TypeError: A scripted step is called as its own signature refuses.
          ValueError: A step is handed another runner than this one; holds both.

        """
        runner = kwargs.get("sides", self)
        if runner is not self:
            raise ValueError(step, runner)
        stand_in = self.stand_ins.get(step)
        if stand_in is None:
            return step(*args, **kwargs)
        inspect.signature(step).bind(*args, **kwargs)
        return cast(T, stand_in(*args, **kwargs))

    def replacing(
        self,
        stand_ins: Mapping[Callable[..., object], Callable[..., object]],
    ) -> ScriptedSides:
        """Return these sides with ``stand_ins`` added, each replacing its step's."""
        return ScriptedSides({**self.stand_ins, **stand_ins})


class Returning[T]:
    """A stand-in that gives ``value`` whatever it is called with, noting each call."""

    def __init__(self, value: T) -> None:
        self.value = value
        self.calls: list[Call] = []

    def __call__(self, *args: object, **kwargs: object) -> T:
        """Note the arguments and return the value."""
        self.calls.append((args, kwargs))
        return self.value


class Recording[**P, T]:
    """A stand-in that runs ``step``, noting each call."""

    def __init__(self, step: Callable[P, T]) -> None:
        self.step = step
        self.calls: list[Call] = []

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> T:
        """Note the arguments and run the step on them."""
        self.calls.append((tuple(args), dict(kwargs)))
        return self.step(*args, **kwargs)


class EpochSpy:
    """A stand-in that runs a script's ``train_epoch``, noting what each epoch trains with.

    Args:
      train_epoch: The script's, called as ``(model, loader, criterion,
        optimizer, device)``.

    """

    def __init__(self, train_epoch: Callable[..., tuple[float, float]]) -> None:
        self.train_epoch = train_epoch
        self.rates: list[float] = []
        self.devices: list[torch.device] = []

    def __call__(
        self,
        model: nn.Module,
        loader: object,
        criterion: object,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> tuple[float, float]:
        """Note the optimizer's rate and the device, then train."""
        self.rates.append(cast(float, optimizer.param_groups[0]["lr"]))
        self.devices.append(device)
        return self.train_epoch(model, loader, criterion, optimizer, device)


class CaptureMain(Protocol):
    """A capture script's ``main``."""

    def __call__(
        self,
        argv: Sequence[str] | None = None,
        *,
        sides: CaptureSides,
    ) -> int:
        """Capture and compare; return the process exit code."""
        raise NotImplementedError


def help_text(main: CaptureMain) -> str:
    """Return what ``main --help`` prints before it exits."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.suppress(SystemExit):
        main(["--help"], sides=RunSides())
    return out.getvalue()


class Keyed:
    """A stand-in for a record: one value, keyed by ``name`` and the arguments."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __call__(self, *args: object) -> dict[str, Tensor]:
        """Return ``{"<name>/<arg>/...": zeros}``."""
        return {"/".join([self.name, *map(str, args)]): torch.zeros(2)}
