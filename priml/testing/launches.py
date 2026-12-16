"""Watch a kernel module's launches without a GPU.

:class:`RecordingKernel` stands in for a jitted Triton kernel: indexing it by a
grid and calling it records both and runs nothing, so a test reads what each
launch was handed. :class:`DispatchLog` names every op dispatched inside it,
so a test sees which custom op a call reached, fake tensors included.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

from torch.utils._python_dispatch import TorchDispatchMode


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from torch._ops import OpOverload


class RecordingKernel:
    """A kernel that records its grids and its calls, and runs nothing."""

    def __init__(self) -> None:
        self.grids: list[tuple[int, ...]] = []
        """Each launch's grid, in launch order."""

        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        """Each launch's positional and keyword arguments, in launch order."""

    def __getitem__(self, grid: tuple[int, ...], /) -> Callable[..., object]:
        """Record ``grid``; return the launch, which records its arguments."""
        self.grids.append(grid)
        return self._record

    def _record(self, *args: object, **kwargs: object) -> None:
        self.calls.append((args, kwargs))


class DispatchLog(TorchDispatchMode):
    """Record every op dispatched inside, by name with its keywords, then run it."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, dict[str, object]]] = []
        """Each op's qualified name (``namespace::op``) and its keyword
        arguments, in dispatch order."""

    @property
    def names(self) -> list[str]:
        """Each op's qualified name, in dispatch order."""
        return [name for name, _ in self.calls]

    @override
    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: Sequence[type],
        args: Sequence[object] = (),
        kwargs: Mapping[str, object] | None = None,
    ) -> object:
        keywords = dict(kwargs or {})
        self.calls.append((func.name(), keywords))
        return cast(object, func(*args, **keywords))
