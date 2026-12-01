"""Frequency domain utilities for signal processing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import functools
import math

from torch import Tensor, fft

import torch

from priml.memory import convert_to_tensor


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.math.custom_types import Tensorable, TensorableFn


def dct1d(x: Tensorable, *, normalize: bool = False) -> Tensor:
    """DCT type-II over the last dimension.

    Args:
      x: Input signal (tensor or array-like).
      normalize: If True, apply orthonormal scaling; if False, unnormalized
        (default).

    Returns:
      coefficients: DCT-II of the signal (same shape as x).



    References:
      https://github.com/zh217/torch-dct/blob/master/torch_dct/_dct.py
        via https://github.com/AaltoML/generative-inverse-heat-dissipation/blob/main/model_code/torch_dct.py
        License: ``LICENSES/torch-dct``, ``LICENSES/generative-inverse-heat-dissipation``.

    """
    x = convert_to_tensor(x)
    if not x.dtype.is_floating_point:
        raise TypeError("DCT requires a floating-point input.")
    shape = x.shape
    n = shape[-1]
    x = x.contiguous().view(-1, n)

    reordered = torch.cat([x[:, ::2], x[:, 1::2].flip([1])], dim=1)

    k = -torch.arange(n, dtype=x.dtype, device=x.device)[None, :] * math.pi / (2 * n)
    y = (fft.fft(reordered) * torch.polar(torch.ones_like(k), k)).real

    if normalize:
        y[:, 0] /= n**0.5 * 2
        y[:, 1:] /= (n / 2) ** 0.5 * 2

    return (2 * y.view(*shape)).to(x.dtype)


def idct1d(x: Tensorable, *, normalize: bool = False) -> Tensor:
    """Inverse DCT type-II (DCT type-III) over the last dimension.

    Satisfies idct1d(dct1d(x)) == x.

    Args:
      x: DCT-II coefficients (tensor or array-like).
      normalize: If True, apply orthonormal scaling (must match dct1d call);
        if False, unnormalized (default).

    Returns:
      signal: Reconstructed signal (same shape as x).



    References:
      https://github.com/zh217/torch-dct/blob/master/torch_dct/_dct.py
        via https://github.com/AaltoML/generative-inverse-heat-dissipation/blob/main/model_code/torch_dct.py
        License: ``LICENSES/torch-dct``, ``LICENSES/generative-inverse-heat-dissipation``.

    """
    x = convert_to_tensor(x)
    if not x.dtype.is_floating_point:
        raise TypeError("DCT requires a floating-point input.")
    shape = x.shape
    n = shape[-1]

    c = x.contiguous().view(-1, n) / 2

    if normalize:
        c[:, 0] *= n**0.5 * 2
        c[:, 1:] *= (n / 2) ** 0.5 * 2

    k = torch.arange(n, dtype=x.dtype, device=x.device)[None, :] * math.pi / (2 * n)
    phase = torch.polar(torch.ones_like(k), k)

    q = (
        torch.complex(
            c,
            torch.cat([torch.zeros_like(c[:, :1]), -c.flip([1])[:, :-1]], dim=1),
        )
        * phase
    )

    # ``irfft`` needs a contiguous complex input; q.contiguous() is bit-identical
    # to re-wrapping q.real/q.imag and reads more directly.
    y = fft.irfft(q.contiguous(), n=q.shape[1])
    z = y.new_zeros(y.shape)
    z[:, ::2] = y[:, : n - (n // 2)]
    z[:, 1::2] = y.flip([1])[:, : n // 2]

    return z.view(*shape).to(x.dtype)


def dctnd(
    x: Tensorable,
    *,
    axis: int | Sequence[int] | None = None,
    normalize: bool = False,
) -> Tensor:
    """DCT type-II on arbitrary axes.

    Args:
      x: Input signal.
      axis: Axes along which to compute the DCT.
      normalize: Use orthonormal basis (matches scipy.fft.dct(norm="ortho")).

    Returns:
      coefficients: DCT-II of the signal along specified axes.

    """
    return _dctnd(x, axis=axis, dct_fn=functools.partial(dct1d, normalize=normalize))


def idctnd(
    x: Tensorable,
    *,
    axis: int | Sequence[int] | None = None,
    normalize: bool = False,
) -> Tensor:
    """Inverse DCT type-II on arbitrary axes.

    Args:
      x: Input coefficients.
      axis: Axes along which to compute the inverse DCT.
      normalize: Use orthonormal basis (matches scipy.fft.idct(norm="ortho")).

    Returns:
      signal: Reconstructed signal along specified axes.

    """
    return _dctnd(x, axis=axis, dct_fn=functools.partial(idct1d, normalize=normalize))


# --- Private implementation ---


def _dctnd(
    x: Tensorable,
    *,
    axis: int | Sequence[int] | None = None,
    dct_fn: TensorableFn,
) -> Tensor:
    x = convert_to_tensor(x)
    axes = _normalize_axes(x.ndim, axis)
    y = x
    for a in axes:
        y = torch.moveaxis(y, a, -1)
        s = y.shape
        y = dct_fn(y.reshape(-1, s[-1]))
        y = y.reshape(s)
        y = torch.moveaxis(y, -1, a)
    return y


def _normalize_axes(ndim: int, axis: int | Sequence[int] | None) -> list[int]:
    if axis is None:
        return list(range(ndim))
    requested = [axis] if isinstance(axis, int) else axis
    if any(a < -ndim or a >= ndim for a in requested):
        raise IndexError(f"DCT axis {axis!r} is out of range for rank {ndim}.")
    axes = sorted(a % ndim for a in requested)
    if len(axes) != len(set(axes)):
        raise ValueError(
            f"Duplicate axes after normalization: axis={axis!r} maps to {axes} "
            f"for a rank-{ndim} tensor.",
        )
    return axes
