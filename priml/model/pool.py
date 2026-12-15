"""Native average pooling with declared spatial geometry."""

from __future__ import annotations

from dataclasses import KW_ONLY
from typing import Self, override

from configgle import Fig
from torch import Tensor, nn

from priml.model.custom_types import infer_same_width, validate_same_width


__all__ = ["AvgPool2d"]


class AvgPool2d(nn.AvgPool2d):
    """Apply native window averaging with clipped geometry."""

    class Config(Fig["AvgPool2d"], kw_only=False):
        channels_in: int = -1
        """Number of input planes."""

        channels_out: int = -1
        """Number of output planes, preserved by pooling."""

        _: KW_ONLY

        kernel_size: int | tuple[int, int] = 2
        """Spatial averaging window."""

        stride: int | tuple[int, int] | None = None
        """Window step; None uses the kernel extent."""

        padding: int | tuple[int, int] = 0
        """Implicit zero padding on both sides of each spatial axis."""

        ceil_mode: bool = False
        """Include a partial final window beginning inside the input."""

        count_include_pad: bool = True
        """Include implicit padding in the average divisor."""

        divisor_override: int | None = None
        """Explicit divisor instead of each window's element count."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

        def output_grid(self, input_grid: tuple[int, ...]) -> tuple[int, ...]:
            """Return the two spatial extents, including Torch's ceil correction.

            Args:
              input_grid: Input height and width.

            Returns:
              output: Output height and width.

            Raises:
              ValueError: The grid does not have two spatial axes.

            """
            if len(input_grid) != 2:
                raise ValueError("Average pooling requires two spatial axes.")
            return tuple(
                _output_count(
                    size,
                    taps=taps,
                    step=step,
                    pad=pad,
                    ceil_mode=self.ceil_mode,
                )
                for size, taps, step, pad in zip(
                    input_grid,
                    _pair(self.kernel_size),
                    _pair(self.stride or self.kernel_size),
                    _pair(self.padding),
                    strict=True,
                )
            )

    def __init__(self, config: Config) -> None:
        validate_same_width(config)
        super().__init__(
            kernel_size=config.kernel_size,
            stride=config.stride,
            padding=config.padding,
            ceil_mode=config.ceil_mode,
            count_include_pad=config.count_include_pad,
            divisor_override=config.divisor_override,
        )

    def reset_parameters(self) -> None:
        """Retain the stateless averaging operation."""

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


def _pair(value: int | tuple[int, ...]) -> tuple[int, ...]:
    return (value, value) if isinstance(value, int) else value


def _output_count(size: int, *, taps: int, step: int, pad: int, ceil_mode: bool) -> int:
    """Return torch's pooled extent of one axis, including its ceil correction."""
    count = (size + 2 * pad - taps + (step - 1 if ceil_mode else 0)) // step + 1
    # Torch drops a ceil window that would start in the right padding.
    if ceil_mode and (count - 1) * step >= size + pad:
        count -= 1
    return count
