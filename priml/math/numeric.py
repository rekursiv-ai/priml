"""Numerically stable math functions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast, overload

import math

from torch import Tensor

import torch

from priml.math.basic import broadcast_sequences, ceil_div, reduction_dims
from priml.memory import convert_to_tensor


if TYPE_CHECKING:
    from collections.abc import Sequence

    from priml.math.custom_types import Tensorable


def log_arctan_exp(x: Tensorable) -> Tensor:
    """Numerically stable log(arctan(exp(x))).

    Args:
      x: Input tensor or array-like.

    Returns:
      result: log(arctan(exp(x))).


    Derivation:
      Uses two branches, both only computing exp of non-positive
      arguments:

        x >= 0: log(pi/2) + log1p(-2/pi * arctan(exp(-x)))
        x <  0: x + log(arctan(z) / z),  z = exp(-|x|)

    """
    x = convert_to_tensor(x)
    # Not ``-x.abs()``, whose gradient at 0 is 0 where the ``x >= 0`` branch needs -1.
    z = torch.exp(torch.where(x < 0, x, -x)).clamp(min=torch.finfo(x.dtype).tiny)
    atan_z = torch.arctan(z)
    return torch.where(
        x < 0,
        x + torch.log(atan_z / z),
        math.log(math.pi / 2) + torch.log1p((-2 / math.pi) * atan_z),
    )


def log_tan_exp(x: Tensorable) -> Tensor:
    """Numerically stable log(tan(exp(x))) for x < log(pi/2).

    Args:
      x: Input, required to be below log(pi/2). Unchecked; larger values
        return NaN.

    Returns:
      result: log(tan(exp(x))).

    Derivation:
      Since tan(z)/z >= 1 for z in (0, pi/2), this is simply
      x + log(tan(z)/z) -- a non-negative correction to x with
      no cancellation.

    """
    x = convert_to_tensor(x)
    z = torch.exp(x.clamp(min=math.log(torch.finfo(x.dtype).tiny)))
    return x + torch.log(torch.tan(z) / z)


def log1mexp(x: Tensorable) -> Tensor:
    """log(1 - exp(x)) for x < 0.

    Args:
      x: Input, required to be non-positive (no absolute value is taken).
        Unchecked; positive values return NaN.

    Adapted from tensorflow_probability:
      tensorflow_probability/python/math/generic.py::log1mexp


    Returns:
      result: log(1 - exp(x)) computed stably via branch selection.

    References:
      Machler (2012), "Accurately computing log(1 - exp(-|a|))"
      https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf

    """
    x = convert_to_tensor(x)
    # Near zero ``exp`` rounds to 1, where ``log1p``'s slope is infinite and ``where``
    # would turn it into a NaN gradient. The clamp, anywhere in (log 0.5, 0), prevents
    # that without touching a point that selects ``log1p``. ``0.0 -``, not a negation,
    # keeps the zero positive at x = 0, so the slope there is -inf.
    return torch.where(
        x > math.log(0.5),  # pragma: no mutate -- At equality both formulas agree.
        torch.log(0.0 - torch.expm1(x)),
        torch.log1p(-torch.exp(x.clamp(max=-0.5))),
    )


@overload
def logsubexp(
    x: Tensorable,
    y: Tensorable,
    *,
    return_sign: Literal[True],
) -> tuple[Tensor, Tensor]: ...
@overload
def logsubexp(
    x: Tensorable,
    y: Tensorable,
    *,
    return_sign: Literal[False] = ...,
) -> Tensor: ...
def logsubexp(
    x: Tensorable,
    y: Tensorable,
    *,
    return_sign: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Numerically stable ``log(exp(max(x,y)) - exp(min(x,y)))``.

    Adapted from tensorflow_probability:
      tensorflow_probability/python/math/generic.py::log_sub_exp

    Args:
      x: Float tensor broadcastable with *y*.
      y: Float tensor broadcastable with *x*.
      return_sign: If True, also return a +/-1 tensor indicating
        ``sign(exp(x) - exp(y))``. Required when x < y is possible,
        since log-space cannot represent negatives.

    Returns:
      result: The log absolute difference.
      sign: (only if *return_sign*) +1 where x >= y, -1 otherwise.

    """
    x, y = convert_to_tensor(x, y)
    # Not ``maximum`` and ``minimum``, which halve a tie's gradient between x and y:
    # the infinite slopes there would cancel to NaN.
    swap = x < y
    hi = torch.where(swap, y, x)
    lo = torch.where(swap, x, y)
    # IEEE 754 indicates lo-hi<=0. Unclamped, two -inf inputs would give -inf - -inf,
    # a NaN, where log(0 - 0) is -inf.
    result = hi + log1mexp(lo - hi.clamp(min=torch.finfo(hi.dtype).min))
    if return_sign:
        return result, torch.where(swap, -1, 1)
    return result


def softcap(x: Tensorable, cap: Tensorable = 1.0) -> Tensor:
    """Soft capping: tanh(x/cap) * cap.

    Args:
      x: Value to squash.
      cap: Bound, required to be finite and positive. Unchecked; zero or
        infinity return NaN.

    Returns:
      result: Capped value in [-cap, cap].

    References:
      https://arxiv.org/abs/1611.09940
        De Brébisson & Vincent 2016, "An Exploration of Softmax Alternatives."
      https://storage.googleapis.com/deepmind-media/gemma/gemma-2-report.pdf
        Gemma Team 2024, "Gemma 2: Improving Open Language Models."

    """
    orig_dtype = torch.as_tensor(x).dtype
    compute_dtype = torch.promote_types(orig_dtype, torch.float32)
    x, cap = convert_to_tensor(x, cap, dtype=compute_dtype)
    capped = torch.tanh(x / cap) * cap
    # Only a float input gets its dtype back. Capping is real-valued -- tanh(1)
    # is 0.7616 -- so restoring an integer dtype would floor every capped value
    # to zero and return all zeros for a function documented to return values
    # in [-cap, cap].
    if not orig_dtype.is_floating_point:
        return capped
    return capped.to(orig_dtype)


def logerfc(x: Tensorable) -> Tensor:
    """log(erfc(x)), numerically stable for large positive x.

    For x >= 0, erfc(x) underflows; we use erfcx to avoid this:
      log(erfc(x)) = log(erfcx(x)) - x².

    Args:
      x: Input tensor or array-like.

    Returns:
      result: log(erfc(x)) computed stably via complementary error function.

    References:
      tfp.math.logerfc

    """
    x = convert_to_tensor(x)
    negative = x < 0
    # Double-where: each branch must see an operand inside its own safe domain
    # so the unselected branch cannot inject a NaN gradient. The erfcx branch
    # underflows for x < 0, and erfc(x) underflows for x >= 0, so feed each a
    # masked input pinned to its safe side.
    safe_neg = torch.where(negative, x, -1.0)
    safe_pos = torch.where(negative, 1.0, x)
    return torch.where(
        negative,
        torch.log(torch.erfc(safe_neg)),
        torch.special.erfcx(safe_pos).log() - safe_pos * safe_pos,
    )


def log_cosh(x: Tensorable) -> Tensor:
    """Numerically stable ``log(cosh(x))``.

    Overflow-free for large ``|x|`` and exact at ``x == 0``; the gradient is
    ``tanh(x)``, finite for every finite real ``x``. Returns NaN only when
    ``x`` is NaN, and ``+inf`` for ``x = +-inf``.

    Derivation::

        cosh(x) = (e^x + e^-x) / 2 = e^|x| (1 + e^-2|x|) / 2
        log cosh(x) = |x| + log(1 + e^-2|x|) - log 2
                    = |x| + softplus(-2|x|) - log 2

    Note::

        d/dx log_cosh(x) = tanh(x) = 2 sigmoid(2 x) - 1
        integral sigmoid(x) dx = log(1 + e^x) = softplus(x)

    ``softplus`` is stable for every ``|x|``, so the single closed form needs
    no Taylor branch, no crossover constant, and no ``torch.where`` (whose
    unselected branch would otherwise inject NaN gradients).

    Args:
      x: Real input, any shape and float dtype.

    Returns:
      result: ``log(cosh(x))``, broadcast to the shape of ``x``.

    """
    ax = convert_to_tensor(x).abs()
    return ax + torch.nn.functional.softplus(-2 * ax) - math.log(2)


def softplus_inverse(x: Tensorable) -> Tensor:
    """Inverse of softplus: y such that softplus(y) = x.

    Uses log(expm1(x)) = x + log(-expm1(-x)) for stability,
    with asymptotic branches for extreme values.

    Args:
      x: Input tensor. The domain is x > 0 (softplus has range (0, inf));
        x <= 0 returns log(x), i.e. -inf at 0 and NaN below it.


    Returns:
      result: log(expm1(x)) for the inverse of softplus.

    References:
      tfp.math.softplus_inverse

    """
    x = convert_to_tensor(x)
    threshold = math.log(torch.finfo(x.dtype).eps) + 2
    is_small = x < math.exp(threshold)
    is_large = x > -threshold
    safe = torch.where(is_small | is_large, 1.0, x)
    y = safe + torch.log(-torch.expm1(-safe))
    return torch.where(is_small, x.log(), torch.where(is_large, x, y))


def log1psquare(x: Tensorable) -> Tensor:
    """log(1 + x²), numerically stable for large |x|.

    For large |x| (where x² overflows), uses 2*log(|x|).

    Args:
      x: Input tensor or array-like.

    Returns:
      result: log(1 + x²) stable for all magnitudes.

    References:
      tfp.math.log1psquare

    """
    x = convert_to_tensor(x)
    threshold = cast(float, torch.finfo(x.dtype).eps ** -0.5)
    is_large = x.abs() > threshold
    return torch.where(
        is_large,
        2 * torch.where(is_large, x.abs(), 1.0).log(),
        torch.log1p(x * x),
    )


def logmeanexp(
    x: Tensorable,
    dim: int | Sequence[int] | None = -1,
    keepdim: bool = False,
) -> Tensor:
    """Log-mean-exp: logsumexp(x, dim) - log(size(dim)).

    Computes log(mean(exp(x))) in a numerically stable way. ``dim=None``
    flattens the input before reducing all its elements.

    Args:
      x: Input tensor.
      dim: Dimension(s) to reduce, or None for every dimension.
      keepdim: Whether to keep the reduced dimension.

    Returns:
      result: log(mean(exp(x), dim)).

    """
    x = convert_to_tensor(x)
    dim_ = reduction_dims(dim, ndim=x.ndim)
    n = math.prod(x.shape[d] for d in dim_)
    if n == 0:
        # Reducing over nothing sums to zero, so every entry is log(0). Built
        # directly because the value is a constant: ``math.log(n)`` raises on
        # the empty case, and running the reduction to obtain it would launch
        # a kernel to compute something already known.
        shape = [
            1 if i in dim_ else s
            for i, s in enumerate(x.shape)
            if keepdim or i not in dim_
        ]
        return torch.full(shape, -math.inf, dtype=x.dtype, device=x.device)
    return torch.logsumexp(x, dim=dim_, keepdim=keepdim) - math.log(n)


def shifted_geometric_mean(
    x: Tensorable,
    dim: int | Sequence[int] | None = None,
    keepdim: bool = False,
    *,
    shift: float = 1.0,
) -> Tensor:
    """Shifted geometric mean: ``exp(mean(log(x + shift), dim)) - shift``.

    The geometric mean of ``x + shift``, minus the shift. A plain geometric
    mean (``shift=0``) is zero whenever any element is zero; a positive shift
    keeps a single zero from annihilating the aggregate. ``shift=1`` is the
    Williams mean of ecology and parasitology (log-transformed counts with
    zeros), the geometric mean return of finance, and the aggregate the
    Crafter benchmark uses over per-achievement success rates; it routes
    through ``log1p``/``expm1``, which stay exact in the small-``x`` regime
    where ``log(1 + x)`` and ``exp(y) - 1`` cancel.

    Args:
      x: Input tensor; every element is ``> -shift``.
      dim: Dimension(s) to reduce. None reduces every element.
      keepdim: Whether to keep the reduced dimension.
      shift: Constant added before the log and removed after.

    Returns:
      result: ``exp(mean(log(x + shift), dim)) - shift``.

    References:
      https://doi.org/10.1111/j.1744-7348.1937.tb05042.x
        Williams 1937. The use of logarithms in the interpretation of certain
        entomological problems. (The ``shift=1`` case: the "Williams mean".)
      https://arxiv.org/abs/1806.06403
        de la Cruz & Kreft 2018. Geometric mean extension for data sets with
        zeros. (The general shift, and how to choose it.)

    """
    x = convert_to_tensor(x)
    dim_ = reduction_dims(dim, ndim=x.ndim)
    # `shift` is a Python float, so Dynamo specializes on it and this stays one
    # graph; a tensor-valued shift would make the branch a graph break.
    if shift == 1.0:
        return torch.expm1(torch.log1p(x).mean(dim=dim_, keepdim=keepdim))
    return torch.exp(torch.log(x + shift).mean(dim=dim_, keepdim=keepdim)) - shift


def mesh_arange(
    end: int | Sequence[int],
    *,
    start: int | Sequence[int] = 0,
    step: int | Sequence[int] = 1,
    dtype: torch.dtype = torch.long,
    device: torch.device | str | None = None,
) -> Tensor:
    """N-D meshgrid of arange's, flattened to ``[prod(sizes), N]``.

    Args:
      end: Upper bounds for each dimension (exclusive).
      start: Lower bounds (default 0).
      step: Step sizes (default 1).
      dtype: Output dtype.
      device: Output device.

    Returns:
      result: Tensor of shape [prod(sizes), N] with all grid coordinates.

    """
    start_, end_, step_ = broadcast_sequences(start, end, step)
    grid = torch.meshgrid(
        *[
            torch.arange(s, e, st, dtype=dtype, device=device)
            for s, e, st in zip(start_, end_, step_, strict=True)
        ],
        indexing="ij",
    )
    return torch.stack(grid, dim=-1).reshape(-1, len(end_))


def matrix_signum_via_newtonschulz(
    x: Tensor,
    coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
    steps: int = 5,
    eps: float = 1e-7,
    reference_numerics: bool = False,
) -> Tensor:
    """Newton-Schulz iteration for the matrix sign function (orthogonal factor).

    Computes an approximation to U V^T from the SVD X = U Σ V^T using
    a quintic polynomial iteration. The coefficients are chosen to
    maximize convergence slope at zero.

    Expects 3D input [batch, rows, cols]. If rows > cols, the matrix
    is transposed internally for efficiency.

    Args:
      x: Input tensor of shape [batch, rows, cols].
      coefficients: Quintic iteration coefficients (a, b, c).
      steps: Number of Newton-Schulz iterations.
      eps: Norm clamping epsilon.
      reference_numerics: Use REG's unfused operation order when true.

    Returns:
      result: Approximate orthogonal factor, same shape as input.

    References:
      Bernstein & Wan 2024, "Old Optimizer, New Norm."
      Keller Jordan, Muon optimizer.
      https://docs.modula.systems/algorithms/newton-schulz/

    """
    a, b, c = coefficients
    orig_dtype = x.dtype
    x = x.bfloat16()
    if reference_numerics:
        # The REG Muon implementation transposes and adds eps before running
        # the unfused quintic polynomial. Keep that arithmetic for exp000.
        transpose = x.shape[-2] > x.shape[-1]
        if transpose:
            x = x.mT
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
        for _ in range(steps):
            gram = x @ x.mT
            correction = b * gram + c * gram @ gram
            x = a * x + correction @ x
        if transpose:
            x = x.mT
        return x.to(orig_dtype)
    original_shape = x.shape
    x = x.reshape(-1, *x.shape[-2:])
    x = x / x.norm(dim=[-2, -1], keepdim=True).clamp(min=eps)
    if transpose := x.shape[-2] > x.shape[-1]:
        x = x.transpose(-2, -1)
    for _ in range(steps):
        gram = x @ x.transpose(-1, -2)
        correction = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, correction, x, beta=a, alpha=1)
    if transpose:
        x = x.transpose(-1, -2)
    return x.reshape(original_shape).to(orig_dtype)


def matrix_signum_via_coefficients(
    x: Tensor,
    *,
    coefficients: Sequence[tuple[float, float, float]],
    steps: int,
    eps: float,
    compute_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Apply a per-iteration Newton-Schulz coefficient schedule to one matrix.

    Unlike :func:`matrix_signum_via_newtonschulz`, this form preserves the
    chosen matrix dtype and uses separate ``addmm`` operations for each
    polynomial update. The schedule's last triple is reused when ``steps``
    exceeds its length.

    Args:
      x: Rank-2 matrix.
      coefficients: Nonempty ``(a, b, c)`` polynomial schedule.
      steps: Number of iterations to run.
      eps: Minimum divisor for the Frobenius norm.
      compute_dtype: Arithmetic dtype for normalization and iterations.

    Returns:
      result: Matrix sign approximation, restored to ``x.dtype``.

    Raises:
      ValueError: The matrix rank, schedule, step count, or epsilon is invalid.

    """
    if x.ndim != 2:
        raise ValueError(f"Expected a rank-2 matrix, got shape {tuple(x.shape)}.")
    if not coefficients:
        raise ValueError("At least one coefficient triple is required.")
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}.")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be finite and positive, got {eps}.")

    matrix = x.to(compute_dtype)
    transpose = matrix.size(-2) > matrix.size(-1)
    if transpose:
        matrix = matrix.mT
    matrix = matrix / matrix.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    for index in range(steps):
        a, b, c = coefficients[min(index, len(coefficients) - 1)]
        gram = matrix @ matrix.mT
        polynomial = torch.addmm(gram, gram, gram, alpha=c, beta=b)
        matrix = torch.addmm(matrix, polynomial, matrix, alpha=1.0, beta=a)
    if transpose:
        matrix = matrix.mT
    return matrix.to(x.dtype)


def log_cumsum_exp(x: Tensorable, dim: int = -1) -> Tensor:
    """Numerically stable cumulative logsumexp along a dimension.

    Computes log(cumsum(exp(x))) without overflow/underflow by
    subtracting a running maximum.

    Args:
      x: Input tensor.
      dim: Dimension along which to accumulate.

    Returns:
      result: log(cumsum(exp(x), dim)).

    References:
      tfp.math.log_cumsum_exp

    """
    x = convert_to_tensor(x)
    return torch.logcumsumexp(x, dim=dim)


def fixed_pairwise_sum(values: Tensor) -> Tensor:
    """Reduce the final axis using the same adjacent-pair tree on every host.

    Args:
      values: Nonempty final axis of terms in the required summation order.

    Returns:
      result: Sum with an unchanged odd tail appended at each tree level.

    """
    while values.shape[-1] > 1:
        end = 2 * (values.shape[-1] // 2)
        pairs = values[..., :end:2] + values[..., 1:end:2]
        values = (
            torch.cat((pairs, values[..., -1:]), dim=-1)
            if end != values.shape[-1]
            else pairs
        )
    return values[..., 0]


def kahan_sum(x: Tensorable, dim: int | None = None, keepdim: bool = False) -> Tensor:
    """Compensated summation (Kahan–Babuška–Neumaier) for FP accuracy.

    Reduces rounding error when summing many terms; useful for gradient
    accumulation and loss aggregation over large batches.

    Uses the Neumaier improvement over plain Kahan summation. Kahan (1965)
    carries the rounding error of ``running_total + term`` in a single
    compensation accumulator; Babuška (1969) studied the same scheme; both lose
    precision when an individual ``term`` is larger in magnitude than the
    running total (the lost low-order bits are then those of ``running_total``,
    not of ``term``). Neumaier (1974) fixes this by selecting which operand's
    low bits to recover per term, via the ``|total| >= |term|`` branch below.
    The classic example ``[1, 1e100, 1, -1e100]`` (true sum 2) returns 0 under
    plain Kahan but 2 under Neumaier.

    Neumaier (a.k.a. Kahan–Babuška–Neumaier, KBN) is chosen because it is
    strictly more accurate than plain Kahan at no extra per-term cost. A
    second-order variant (Klein 2006) carries a compensation-of-the-
    compensation and is more accurate still in adversarial cases, but it adds a
    second accumulator and arithmetic per term, so it is intentionally NOT used
    here; switch to it only if profiling shows KBN's residual error matters.

    Args:
      x: Input tensor.
      dim: Dimension to reduce. None reduces all elements.
      keepdim: Whether to keep the reduced dimension.

    Returns:
      result: Compensated sum.

    References:
      Kahan 1965, "Pracniques: further remarks on reducing truncation errors."
      Babuška 1969, "Numerical stability in mathematical analysis."
      Neumaier 1974, "Rundungsfehleranalyse einiger Verfahren zur Summation
      endlicher Summen." (the KBN variant implemented here).
      Klein 2006, "A generalized Kahan–Babuška-Summation-Algorithm."
      (second-order; more accurate but costlier -- not used.)

    """
    x = convert_to_tensor(x)
    reduce_all = dim is None
    orig_ndim = x.ndim
    if reduce_all:
        x = x.reshape(-1)
        dim = 0
    # Move target dim to front for iteration.
    x = x.moveaxis(dim, 0)
    n = x.shape[0]
    # Blocked rather than one Python step per element: the recurrence is
    # sequential WITHIN a block, but blocks are independent, so ``blocks``
    # of them run as one vectorized step. That trades n iterations for
    # ``block_len + blocks`` (~2*sqrt(n)) -- measured 26,578x slower than
    # ``.sum()`` at n=10_000 before, against a docstring offering this for
    # "large batches".
    blocks = math.isqrt(n) if n > 1 else 1
    block_len = ceil_div(n, blocks)
    if n < block_len * blocks:
        # Zero pads the final short block. A zero term leaves both the total
        # and the compensation untouched, so it cannot perturb the result.
        x = torch.cat([x, x.new_zeros(block_len * blocks - n, *x.shape[1:])])
    # ``[blocks, block_len, ...]`` keeps each block's elements CONTIGUOUS, so
    # the per-block order matches the sequential form; the leading axis is
    # then the one the vectorized step runs across.
    x = x.reshape(blocks, block_len, *x.shape[1:]).moveaxis(1, 0)
    total = x.new_zeros(x.shape[1:])
    compensation = torch.zeros_like(total)
    for i in range(block_len):
        total, compensation = _kbn_step(total, compensation, x[i])
    # Fold the per-block partials, compensations included, the same way.
    block_totals, block_compensations = total, compensation
    total = torch.zeros_like(block_totals[0])
    compensation = torch.zeros_like(block_totals[0])
    for i in range(blocks):
        total, compensation = _kbn_step(total, compensation, block_totals[i])
        compensation = compensation + block_compensations[i]
    total = total + compensation
    if keepdim:
        # When reducing all dims, restore the full original rank as size-1 dims.
        total = total.reshape((1,) * orig_ndim) if reduce_all else total.unsqueeze(dim)
    return total


def smoothstep(x: Tensorable) -> Tensor:
    """Hermite C¹ smoothstep: 3x² - 2x³, clamped to [0, 1].

    Has zero first derivative at x=0 and x=1.

    Args:
      x: Input tensor (values outside [0, 1] are clamped).

    Returns:
      result: Smoothly interpolated values in [0, 1].

    References:
      https://en.wikipedia.org/wiki/Smoothstep

    """
    x = convert_to_tensor(x)
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smoothstep_inverse(y: Tensorable) -> Tensor:
    """Inverse of smoothstep via Newton's method.

    Finds x such that 3x² - 2x³ = y for y in [0, 1].

    Args:
      y: Input tensor with values in [0, 1].

    Returns:
      result: Inverse-mapped values in [0, 1].

    References:
      https://en.wikipedia.org/wiki/Smoothstep

    """
    y = convert_to_tensor(y)
    # Newton's method: f(x) = 3x² - 2x³ - y, f'(x) = 6x(1-x).
    x = y.clone()
    for _ in range(12):
        f = x * x * (3.0 - 2.0 * x) - y
        df = 6.0 * x * (1.0 - x)
        # Floor scaled to the dtype, not a fixed 1e-12: that literal is below
        # float16's smallest normal, so it rounded to zero and the boundary
        # division it guards returned NaN at both y=0 and y=1.
        x = x - f / df.clamp(min=torch.finfo(df.dtype).tiny)
        # Keeps the promised [0, 1]: a y one rounding step outside it otherwise
        # diverges to +-inf.
        x = torch.clamp(x, 0.0, 1.0)
    return x


def smootherstep(x: Tensorable) -> Tensor:
    """Perlin's C² smootherstep: 6x⁵ - 15x⁴ + 10x³, clamped to [0, 1].

    A smooth interpolant that has zero first and second derivatives at
    x=0 and x=1. Useful for noise schedules and smooth transitions.

    Args:
      x: Input tensor (values outside [0, 1] are clamped).

    Returns:
      result: Smoothly interpolated values in [0, 1].

    References:
      Perlin 2002, "Improving Noise."
      tfp.math.smootherstep

    """
    x = convert_to_tensor(x)
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def soft_threshold(x: Tensorable, threshold: Tensorable) -> Tensor:
    """Soft thresholding (proximal operator for L1 regularization).

    Computes sign(x) * max(|x| - threshold, 0). Used as the proximal
    operator in ISTA/FISTA and for sparse training.

    Args:
      x: Input tensor.
      threshold: Threshold, required to be non-negative. Unchecked; a
        negative one expands magnitudes instead of shrinking them.

    Returns:
      result: Soft-thresholded tensor.

    References:
      tfp.math.soft_threshold

    """
    x, threshold = convert_to_tensor(x, threshold)
    return torch.sign(x) * torch.relu(torch.abs(x) - threshold)


def sqrt1pm1(x: Tensorable) -> Tensor:
    """Numerically stable sqrt(1 + x) - 1 for small x.

    For small |x|, direct computation suffers catastrophic cancellation.
    Uses the identity sqrt(1+x)-1 = x / (sqrt(1+x)+1).

    Args:
      x: Input tensor. The domain is x >= -1; at x = -1 the result is -1,
        and x < -1 (outside the domain) yields -1 from ``safe_sqrt`` rather
        than NaN.

    Returns:
      result: sqrt(1 + x) - 1.

    References:
      tfp.math.sqrt1pm1

    """
    x = convert_to_tensor(x)
    positive_infinity = x == math.inf
    below_domain = x < -1
    safe_x = torch.where(positive_infinity | below_domain, 0.0, x)
    root = safe_sqrt(1.0 + safe_x)
    result = safe_x / (root + 1.0)
    return torch.where(positive_infinity, x, torch.where(below_domain, -1.0, result))


def log_modulus(x: Tensorable) -> Tensor:
    """Log-modulus: sign(x) log1p(|x|).

    Maps R to R, log-like in both tails and linear through the origin with
    slope 1.

    Args:
      x: Input tensor.

    Returns:
      result: sign(x) log1p(|x|).

    References:
      John and Draper (1980). An Alternative Family of Transformations.
      Journal of the Royal Statistical Society C, 29(2), 190-197.
      https://doi.org/10.2307/2986305

    """
    x = convert_to_tensor(x)
    one = torch.ones_like(x)
    sign = torch.where(x < 0, -one, one)
    return sign * torch.log1p(sign * x)


def softsign(x: Tensorable) -> Tensor:
    """Softsign: x / (1 + |x|).

    Maps R to (-1, 1). Smoother saturation than tanh with lighter tails.

    Args:
      x: Input tensor.

    Returns:
      result: x / (1 + |x|).

    """
    x = convert_to_tensor(x)
    return x / (1.0 + torch.abs(x))


def softsign_inverse(y: Tensorable) -> Tensor:
    """Inverse softsign: y / (1 - |y|).

    Maps (-1, 1) to R. Inverse of softsign.

    Args:
      y: Input tensor with values in (-1, 1).

    Returns:
      result: y / (1 - |y|).

    """
    y = convert_to_tensor(y)
    return y / (1.0 - torch.abs(y))


def power_transform(x: Tensorable, power: float) -> Tensor:
    """Box-Cox-like power transform: (1 + x * c)^(1/c).

    Generalizes exp (power → 0) and linear (power = 1).
    Domain: x >= -1/power when power > 0.

    Args:
      x: Input tensor.
      power: Power parameter c. When 0, returns exp(x).

    Returns:
      result: (1 + x * power) ** (1 / power), or exp(x) if power == 0.

    References:
      Box & Cox 1964, "An Analysis of Transformations."
      tfp.bijectors.PowerTransform

    """
    x = convert_to_tensor(x)
    if power == 0:
        return torch.exp(x)
    # Domain is 1 + x*power > 0; safe_pow returns 0 outside it without
    # producing NaN values or NaN gradients (matches tfp.PowerTransform).
    return safe_pow(1.0 + x * power, 1.0 / power)


def power_transform_inverse(y: Tensorable, power: float) -> Tensor:
    """Inverse Box-Cox power transform: (y^c - 1) / c.

    Args:
      y: Input tensor (must be positive).
      power: Power parameter c. When 0, returns log(y).

    Returns:
      result: (y ** power - 1) / power, or log(y) if power == 0.

    """
    y = convert_to_tensor(y)
    if power == 0:
        return torch.log(y)
    return (torch.pow(y, power) - 1.0) / power


def softmax_centered(x: Tensorable, dim: int = -1) -> Tensor:
    """Bijective softmax via zero-pivot augmentation.

    Appends a zero coordinate, then applies softmax. This gives a
    bijection from R^n to the (n+1)-simplex.

    Args:
      x: Input tensor of shape (..., n).
      dim: Dimension along which to apply softmax.

    Returns:
      result: Tensor of shape (..., n+1) on the probability simplex.

    References:
      tfp.bijectors.SoftmaxCentered

    """
    x = convert_to_tensor(x)
    # Append a zero pivot along the target dimension.
    zero = torch.zeros_like(x.select(dim, 0).unsqueeze(dim))
    augmented = torch.cat([x, zero], dim=dim)
    return torch.softmax(augmented, dim=dim)


def softmax_centered_inverse(y: Tensorable, dim: int = -1) -> Tensor:
    """Inverse of softmax_centered: log-ratio against last coordinate.

    Args:
      y: Tensor on the (n+1)-simplex, shape (..., n+1).
      dim: Dimension along which softmax was applied.

    Returns:
      result: Tensor of shape (..., n).

    """
    y = convert_to_tensor(y)
    # Split off the pivot (last element along dim).
    log_y = torch.log(y)
    pivot = log_y.select(dim, -1).unsqueeze(dim)
    # Drop the pivot coordinate and subtract it from the rest.
    return log_y.narrow(dim, 0, y.shape[dim] - 1) - pivot


def sinh_arcsinh(
    x: Tensorable,
    skewness: Tensorable = 0.0,
    tailweight: Tensorable = 1.0,
) -> Tensor:
    """Sinh-arcsinh transform for controlling skewness and tail weight.

    Computes sinh((arcsinh(x) + skewness) * tailweight).

    When skewness=0 and tailweight=1, this is the identity.
    tailweight > 1 produces heavier tails; tailweight < 1 produces lighter.
    skewness != 0 introduces asymmetry.

    Args:
      x: Input tensor.
      skewness: Skewness parameter (0 = symmetric).
      tailweight: Tail weight (1 = unchanged), required to be positive.
        Unchecked; zero collapses every input to zero and is not invertible.

    Returns:
      result: Transformed tensor.

    References:
      Jones & Pewsey 2009, "Sinh-arcsinh distributions."
      tfp.bijectors.SinhArcsinh

    """
    x, skewness, tailweight = convert_to_tensor(x, skewness, tailweight)
    return torch.sinh((torch.arcsinh(x) + skewness) * tailweight)


def sinh_arcsinh_inverse(
    y: Tensorable,
    skewness: Tensorable = 0.0,
    tailweight: Tensorable = 1.0,
) -> Tensor:
    """Inverse sinh-arcsinh: sinh(arcsinh(y) / tailweight - skewness).

    Args:
      y: Input tensor.
      skewness: Skewness parameter.
      tailweight: Tail weight, required to be positive. Unchecked; zero is
        not invertible.

    Returns:
      result: Inverse-transformed tensor.

    """
    y, skewness, tailweight = convert_to_tensor(y, skewness, tailweight)
    return torch.sinh(torch.arcsinh(y) / tailweight - skewness)


def custom_grad(*, actual: Tensor, phantom: Tensor) -> Tensor:
    """Return actual in forward, phantom in backward (STE pattern).

    Adapted from ``tfp.math.custom_grad`` (tensorflow/probability).

    Args:
      actual: Output in forward pass.
      phantom: Gradient path in backward pass.

    Returns:
      result: actual.detach() + (phantom - phantom.detach()).

    """
    # Parenthesized to ensure exact cancellation under floating-point arithmetic.
    return actual.detach() + (phantom - phantom.detach())


def ste_round(x: Tensorable, scale: Tensorable = 1.0) -> Tensor:
    """Round with straight-through estimator gradient.

    In the forward pass, returns ``round(x * scale) / scale``.
    In the backward pass, gradients pass through as if this were
    the identity function.

    Args:
      x: Input tensor or array-like.
      scale: Quantization divisor; default 1.0 rounds to integers.

    Returns:
      result: Rounded output with identity gradient.

    References:
      Bengio et al. 2013, "Estimating or Propagating Gradients Through
        Stochastic Neurons for Conditional Computation."

    """
    x, scale = convert_to_tensor(x, scale)
    return custom_grad(actual=torch.round(x * scale) / scale, phantom=x)


def ste_clamp(
    input: Tensorable,
    min: Tensorable | None = None,
    max: Tensorable | None = None,
) -> Tensor:
    """Clamp with straight-through estimator gradient.

    In the forward pass, returns ``clamp(input, min, max)``.
    In the backward pass, gradients pass through as if this were
    the identity function.

    Args:
      input: Input tensor or array-like.
      min: Minimum boundary, or None for unbounded below.
      max: Maximum boundary, or None for unbounded above.

    Returns:
      result: Clamped output with identity gradient.

    References:
      Bengio et al. 2013, "Estimating or Propagating Gradients Through
        Stochastic Neurons for Conditional Computation."

    """
    input = convert_to_tensor(input)
    lo = None if min is None else convert_to_tensor(min)
    hi = None if max is None else convert_to_tensor(max)
    return custom_grad(actual=torch.clamp(input, lo, hi), phantom=input)


def safe_log(input: Tensorable) -> Tensor:
    """Logarithm that returns -inf instead of NaN for non-positive inputs.

    Uses the double-where trick to avoid NaN gradients.
    Adapted from tensorflow/probability.

    Args:
      input: Input tensor or array-like, any sign.

    Returns:
      result: log(input) where input > 0, -inf for non-positive input, NaN
        where the input was already NaN.


    References:
      https://github.com/tensorflow/probability/blob/main/discussion/where-nan.pdf

    """
    input = convert_to_tensor(input)
    valid = input > 0
    # Masked entries read 1 (``True``): any positive operand gives the same
    # values and gradients, but ``False``, a 0, puts NaN in the backward pass,
    # which anomaly detection reports.
    x = torch.where(valid, input, True)
    # NaN is not "non-positive", so it must not be rewritten to -inf: that
    # turns an upstream error into a plausible value far from where it began.
    fallback = torch.where(input.isnan(), math.nan, -math.inf)
    return torch.where(valid, torch.log(x), fallback)


def safe_xlogy(input: Tensorable, other: Tensorable) -> Tensor:
    """X log(y) that returns 0 instead of NaN when x == 0.

    Adapted from tensorflow/probability.

    Args:
      input: Multiplicand; 0 triggers the 0*-inf = 0 special case.
      other: Argument to logarithm.

    Returns:
      result: x * log(y), with 0 where x == 0.

    """
    input, other = convert_to_tensor(input, other)
    safe_other = torch.where((input == 0.0) & ~other.isnan(), 1.0, other)
    return torch.xlogy(input, safe_other)


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """Normalize with epsilon inside the Euclidean norm's square root.

    Args:
      x: Input tensor.
      dim: Dimension reduced to compute each norm.
      eps: Value added to the sum of squares.

    Returns:
      normalized: Tensor shaped like ``x``.

    """
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def safe_sqrt(input: Tensorable) -> Tensor:
    """Square root that returns 0 instead of NaN for non-positive inputs.

    Uses the double-where trick to avoid NaN gradients.
    Adapted from tensorflow/probability.

    Args:
      input: Input tensor or array-like, any sign.

    Returns:
      result: sqrt(input) where input > 0, 0 for non-positive input, NaN where
        the input was already NaN.


    References:
      https://github.com/tensorflow/probability/blob/main/discussion/where-nan.pdf

    """
    input = convert_to_tensor(input)
    valid = input > 0
    # Moved OFF the boundary rather than clamped to it: d/dx sqrt(x) is
    # infinite at 0, and ``where`` multiplies that by zero to give a NaN
    # gradient. This is what ``safe_rsqrt`` already does. ``True`` is a 1, as
    # in ``safe_log``.
    x = torch.where(valid, input, True)
    fallback = torch.where(input.isnan(), math.nan, 0.0)
    return torch.where(valid, torch.sqrt(x), fallback)


def safe_rsqrt(input: Tensorable) -> Tensor:
    """Reciprocal square root with finite gradients on the non-positive domain.

    Uses the double-where trick to avoid NaN gradients. Conventions:

    - ``input > 0``: ordinary ``rsqrt(input)``.
    - ``input == 0``: ``+inf`` (the mathematical limit of ``1 / sqrt(x)`` as
      ``x -> 0+``).
    - ``input < 0``: ``0`` (the safe fallback where ``rsqrt`` is undefined).

    The forward value at ``input == 0`` is ``+inf``, but the gradient stays
    finite (the double-where keeps the autograd branch on a clamped operand).

    Args:
      input: Input tensor or array-like, any sign.

    Returns:
      result: ``rsqrt(input)`` for ``input > 0``; ``+inf`` at ``0``; ``0`` for
        negative input.


    References:
      https://github.com/tensorflow/probability/blob/main/discussion/where-nan.pdf

    """
    input = convert_to_tensor(input)
    valid = input > 0
    # ``True`` is a 1, as in ``safe_log``.
    x = torch.where(valid, input, True)
    fallback = torch.where(input == 0, math.inf, 0.0)
    fallback = torch.where(input.isnan(), math.nan, fallback)
    return torch.where(valid, torch.rsqrt(x), fallback)


def safe_pow(base: Tensorable, exponent: Tensorable) -> Tensor:
    """Power function that avoids NaN for non-positive bases with fractional exponents.

    Uses the double-where trick to avoid NaN gradients. Conventions:

    - ``base > 0``: ordinary ``base ** exponent``.
    - ``base == 0, exponent == 0``: ``1`` (the standard ``0 ** 0 == 1``
      convention shared by IEEE-754 ``pow``, NumPy, and ``torch.pow``).
    - ``base == 0, exponent != 0`` or ``base < 0``: ``0`` (the safe fallback
      for the non-positive domain where a real fractional power is undefined).
    - NaN in either argument: NaN, so a NaN introduced upstream surfaces
      rather than being laundered into the fallback.

    Args:
      base: Base tensor or array-like, any sign.
      exponent: Exponent tensor or array-like.

    Returns:
      result: ``base ** exponent`` on the positive domain; ``1`` for ``0 ** 0``;
        ``0`` elsewhere; NaN where either argument is NaN.


    References:
      https://github.com/tensorflow/probability/blob/main/discussion/where-nan.pdf

    """
    base, exponent = convert_to_tensor(base, exponent)
    valid = base > 0
    x = torch.where(valid, base, 1.0)
    # NaN fails ``base > 0``, so without this it took the non-positive branch
    # and came back 0.0 -- a NaN that entered upstream vanishing into a
    # finite-looking number, which the sibling safe helpers refuse to do.
    nan = base.isnan() | exponent.isnan()
    fallback = torch.where(
        nan,
        float("nan"),
        torch.where((base == 0) & (exponent == 0), 1.0, 0.0),
    )
    return torch.where(valid, torch.pow(x, exponent), fallback)


def _kbn_step(
    total: Tensor,
    compensation: Tensor,
    term: Tensor,
) -> tuple[Tensor, Tensor]:
    """One Kahan-Babuska-Neumaier accumulation of ``term`` into ``total``."""
    t = total + term
    # Recover the low-order bits of whichever operand is larger: when the
    # running total dominates, ``(total - t) + term`` captures term's lost
    # bits; otherwise ``(term - t) + total`` captures total's lost bits.
    total_dominates = total.abs() >= term.abs()
    return t, compensation + torch.where(
        total_dominates,
        (total - t) + term,
        (term - t) + total,
    )
