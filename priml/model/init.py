"""Initialization utilities."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Final, Protocol, cast

import inspect
import math

from torch import Tensor, nn

import torch

from priml.model.custom_types import DepthIndex, flatten_depth_index


class DepthAwareInit(Protocol):
    """An initializer that also consumes the block's depth index."""

    def __call__(self, t: Tensor, /, *, depth_index: DepthIndex = ...) -> object:
        """Apply to the input."""
        ...


InitFn = Callable[[Tensor], object] | DepthAwareInit


def call_init(fn: InitFn, t: Tensor, **kwargs: DepthIndex) -> None:
    """Call init fn, passing kwargs only if the fn accepts them.

    A tensor narrower than fp32 gets fn's fp32 draw, rounded to its dtype once.
    A meta tensor gets no call: it holds no values, and ``materialize_meta`` runs
    every init again on the real device. Torch draws a meta tensor through its
    Python reference kernels, which made a meta build ~5x a CPU one.

    Args:
      fn: torch.nn.init function or compatible callable.
      t: Tensor to initialize in-place.
      **kwargs: Depth-index keywords for depth-aware scaling.

    """
    if t.is_meta:
        return
    try:
        sig = inspect.signature(fn)
        accepts_kwargs = any(
            parameter.kind is parameter.VAR_KEYWORD
            for parameter in sig.parameters.values()
        )
        if not accepts_kwargs:
            supported = {
                name
                for name, parameter in sig.parameters.items()
                if parameter.kind
                in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
            }
            kwargs = {
                name: value for name, value in kwargs.items() if name in supported
            }
    except (ValueError, TypeError):
        kwargs = {}
    # Only real floats narrower than fp32 (bf16, fp16, fp8) widen: integers,
    # bools and complex keep the direct call. Drawn in its own dtype, a bf16
    # tensor gets torch's CPU uniform from 8 random bits (256 values per tensor;
    # fp16 keeps 11) and a normal whose Box-Muller runs in bf16 and stops near
    # 3.3 sigma; fp8 has no CPU draws at all. The fp32 draw takes the same
    # generator steps, so later draws do not shift.
    if t.is_floating_point() and torch.finfo(t.dtype).bits < 32:
        wide = t.detach().to(torch.float32)
        fn(wide, **kwargs)
        with torch.no_grad():
            t.copy_(wide)
        return
    fn(t, **kwargs)


def kaiming_uniform(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """Kaiming uniform, scaled by 1/sqrt(depth_index).

    Args:
      w: W.
      depth_index: Depth index.

    """
    nn.init.kaiming_uniform_(w, a=5**0.5)
    _depth_index_scale(w, depth_index)


def kaiming_normal(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """Kaiming normal, scaled by 1/sqrt(depth_index).

    Args:
      w: W.
      depth_index: Depth index.

    """
    nn.init.kaiming_normal_(w, a=5**0.5)
    _depth_index_scale(w, depth_index)


def xavier_uniform(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """Xavier uniform, scaled by 1/sqrt(depth_index).

    Args:
      w: W.
      depth_index: Depth index.

    """
    nn.init.xavier_uniform_(w)
    _depth_index_scale(w, depth_index)


def xavier_normal(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """Xavier normal, scaled by 1/sqrt(depth_index).

    Args:
      w: W.
      depth_index: Depth index.

    """
    nn.init.xavier_normal_(w)
    _depth_index_scale(w, depth_index)


def normal(w: Tensor, *, std: float = 0.02, depth_index: DepthIndex = ()) -> None:
    """Initialize normal, scaled by 1/sqrt(depth_index)."""
    nn.init.normal_(w, std=std)
    _depth_index_scale(w, depth_index)


def fill_truncated_normal(
    w: Tensor,
    *,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> Tensor:
    """Fill ``w`` from a zero-mean normal truncated to ``[a, b]``, by the inverse CDF.

    ``torch.nn.init.trunc_normal_`` drew this way through torch 2.11. By 2.14 it
    rejection-samples, so one seed gives different weights, and every record
    minted from a source implementation and every ``exp000`` stops reproducing.
    Call this rather than torch's.

    Args:
      w: Tensor to fill in place.
      std: Standard deviation before truncation.
      a: Lower bound, in absolute units as in torch.
      b: Upper bound, in absolute units as in torch.

    Returns:
      w: The filled tensor.

    """
    sqrt2 = cast(float, 2.0**0.5)
    lower = (1.0 + math.erf(a / std / sqrt2)) / 2.0
    upper = (1.0 + math.erf(b / std / sqrt2)) / 2.0
    with torch.no_grad():
        w.uniform_(2 * lower - 1, 2 * upper - 1)
        w.erfinv_()
        w.mul_(std * sqrt2)
        w.clamp_(min=a, max=b)
    return w


def truncated_normal(
    w: Tensor,
    *,
    std: float = 0.02,
    depth_index: DepthIndex = (),
    lower: float = -2.0,
    upper: float = 2.0,
    variance_correction: bool = False,
) -> None:
    """Initialize truncated normal, scaled by 1/sqrt(depth_index).

    Args:
      w: Tensor to initialize in place.
      std: Standard deviation. The pre-truncation parameter by default; the
        realized value when ``variance_correction`` is set.
      depth_index: Block depth_index index; >0 divides by sqrt(depth_index + 1).
      lower: Lower truncation bound in units of ``std``.
      upper: Upper truncation bound in units of ``std``.
      variance_correction: Divide by the truncated distribution's own standard
        deviation so the realized value matches ``std``. Truncation removes
        tail mass, so the uncorrected default realizes about 0.88x the request
        at the default bounds. Matches the JAX/flax default initializer, which
        reference ports depend on for bit-parity.

    References:
      https://github.com/jax-ml/jax/blob/main/jax/_src/nn/initializers.py
        ``jax.nn.initializers.variance_scaling`` (truncated distribution).
        License: ``LICENSES/JAX``.

    """
    if variance_correction:
        if std == 0:
            nn.init.zeros_(w)
            return
        sqrt2 = cast(float, 2.0**0.5)
        z = (math.erf(upper / sqrt2) - math.erf(lower / sqrt2)) / 2.0
        inv_sqrt_2pi = 1.0 / cast(float, (2.0 * math.pi) ** 0.5)
        pdf_u = inv_sqrt_2pi * math.exp(-0.5 * upper * upper)
        pdf_l = inv_sqrt_2pi * math.exp(-0.5 * lower * lower)
        # Std of N(0,1) truncated to [lower, upper].
        ratio = (pdf_u - pdf_l) / z
        std /= float(
            cast(
                float,
                (1.0 - (upper * pdf_u - lower * pdf_l) / z - ratio * ratio) ** 0.5,
            ),
        )
    fill_truncated_normal(w, std=std, a=lower * std, b=upper * std)
    _depth_index_scale(w, depth_index)


def fan_in_truncated_normal(
    w: Tensor,
    *,
    variance_correction: bool = False,
    absolute_bounds: bool = False,
    depth_index: DepthIndex = (),
) -> None:
    """Initialize truncated normal at ``std = 1/sqrt(fan_in)``, fan-in the last axis.

    Depth-independent: ``depth_index`` is accepted for the :data:`InitFn`
    protocol and discarded.

    Args:
      w: Tensor to initialize in place.
      variance_correction: As in :func:`truncated_normal`.
      absolute_bounds: Truncate at +-2 absolute, as ``nn.init.trunc_normal_``'s
        defaults do, instead of at +-2 std. At any real width the absolute
        bounds lie far in the tails, so the draw is nearly untruncated.
      depth_index: Ignored.

    """
    del depth_index
    std = cast(float, w.shape[-1] ** -0.5)
    bound = 2.0 / std if absolute_bounds else 2.0
    truncated_normal(
        w,
        std=std,
        lower=-bound,
        upper=bound,
        variance_correction=variance_correction,
    )


# One shared object per form: ``partial`` compares by identity, so a config
# holding an inline ``partial(...)`` would never equal its own rebuild.
corrected_fan_in_normal: Final = partial(
    fan_in_truncated_normal,
    variance_correction=True,
)
"""Truncated normal at realized std ``1/sqrt(fan_in)``."""

scaled_normal: Final = partial(fan_in_truncated_normal, absolute_bounds=True)
"""``nn.init.trunc_normal_`` at std ``1/sqrt(fan_in)``, clipped at +-2 absolute."""

unit_normal: Final = partial(truncated_normal, std=1.0)
"""Truncated normal at std 1, clipped at 2 std."""

corrected_unit_normal: Final = partial(
    truncated_normal,
    std=1.0,
    variance_correction=True,
)
"""Truncated normal at realized std 1."""


def unit_fan_in_uniform(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """Uniform on ``+-sqrt(3 / fan_in)``, realizing a ``1/sqrt(fan_in)`` std.

    Depth-independent, unlike every other initializer here: ``depth_index`` is
    accepted for the :data:`InitFn` protocol and discarded.

    Args:
      w: Tensor to initialize in place.
      depth_index: Ignored.

    """
    del depth_index
    bound = cast(float, 3**0.5 * w.shape[-1] ** -0.5)
    nn.init.uniform_(w, -bound, bound)


def mup_output(w: Tensor, *, depth_index: DepthIndex = ()) -> None:
    """MuP output projection init: 1/fan_in, scaled by 1/sqrt(depth_index).

    Args:
      w: W.
      depth_index: Depth index.

    """
    fan_in = w.shape[1] if w.ndim >= 2 else w.shape[0]
    nn.init.normal_(w, std=1 / fan_in)
    _depth_index_scale(w, depth_index)


def log_uniform(w: Tensor, *, low: float, high: float) -> None:
    """Fill ``w`` with the log of a uniform draw from ``[low, high)``."""
    # A uniform draw can be exactly zero, whose log is -inf.
    with torch.no_grad():
        draw = torch.empty_like(w).uniform_(low, high)
        w.copy_(draw.clamp_(min=torch.finfo(draw.dtype).tiny).log_())


def _depth_index_scale(w: Tensor, depth_index: DepthIndex) -> None:
    flattened = flatten_depth_index(depth_index)
    if flattened == -1:
        return
    w.data /= (flattened + 1) ** 0.5
