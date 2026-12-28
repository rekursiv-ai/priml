"""FusedMuon's update stages as Triton kernels over bf16 parameters.

:class:`MuonLaunches` launches one kernel for the clip and Nesterov step, one per matrix
for its normalization, and one for the aspect scale, the master update and the cast. The
stage functions of :mod:`priml.optimizers.fused_muon` are the torch reference.

References:
  https://github.com/PufferAI/PufferLib
    Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``muon_step`` in ``src/algo.cu``, pin
    ``6ffa5b10``.

"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from torch import Tensor

import torch

from priml.triton_jit import jit_kernel


if TYPE_CHECKING:
    from triton import language

    import triton
else:
    from wrapt import lazy_import

    triton = lazy_import("triton")
    language = lazy_import("triton.language")


@dataclass(frozen=True, slots=True, kw_only=True)
class MuonLaunches:
    """One launch per update stage, with an optimizer class's arithmetic."""

    helpers: dict[str, Callable[..., object]]
    """Device functions the kernels call, by name, in place of this module's
    own (``_reciprocal_triton``); empty for Triton's standard arithmetic."""

    launch_options: dict[str, bool]
    """Keywords every launch adds to Triton's defaults."""

    def nesterov(
        self,
        gradient: Tensor,
        buffer: Tensor,
        *,
        coefficient: Tensor,
        momentum: float,
    ) -> Tensor:
        """Do what ``fused_muon.nesterov`` does in one launch (bf16 gradient, CUDA).

        Args:
          gradient: One parameter's gradient, contiguous.
          buffer: Its fp32 momentum, updated in place.
          coefficient: The global clip, a 0-dim fp32 tensor.
          momentum: The momentum coefficient, an fp32 value.

        Returns:
          update: The clipped Nesterov gradient, bf16.

        """
        update = torch.empty_like(gradient)
        count = gradient.numel()
        block = 1024
        _kernels(**self.helpers).nesterov[(-(-count // block),)](
            gradient,
            buffer,
            update,
            coefficient,
            momentum,
            count,
            block=block,
            num_warps=4,
            **self.launch_options,
        )
        return update

    def normalize(self, matrix: Tensor, *, norm: Tensor, eps: float) -> Tensor:
        """Do what ``fused_muon.normalize`` does in one launch (bf16 matrix, CUDA).

        Args:
          matrix: The Newton-Schulz input, contiguous.
          norm: Its L2 norm, a 0-dim fp32 tensor.
          eps: The norm's floor.

        Returns:
          normalized: The same shape, bf16.

        """
        normalized = torch.empty_like(matrix)
        count = matrix.numel()
        block = 1024
        _kernels(**self.helpers).normalize[(-(-count // block),)](
            matrix,
            normalized,
            norm,
            eps,
            count,
            block=block,
            num_warps=4,
            **self.launch_options,
        )
        return normalized

    def apply(
        self,
        parameter: Tensor,
        master: Tensor,
        update: Tensor,
        *,
        lr: Tensor | float,
        scale: float,
    ) -> None:
        """Do what ``fused_muon.apply_update`` does in one launch (bf16, CUDA, tensor lr).

        Args:
          parameter: Written with the new master, bf16.
          master: The fp32 master, updated in place.
          update: The Newton-Schulz result, or the Nesterov update of a vector.
          lr: The step size, a 0-dim fp32 tensor.
          scale: A matrix's aspect scale; 1 for a vector.

        Raises:
          TypeError: ``lr`` is a Python float.

        """
        if not isinstance(lr, Tensor):
            raise TypeError("the fused update reads its rate from a device tensor")
        count = update.numel()
        block = 1024
        _kernels(**self.helpers).apply[(-(-count // block),)](
            update,
            master,
            parameter,
            lr,
            scale,
            count,
            scaled=scale != 1.0,
            block=block,
            num_warps=4,
            **self.launch_options,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Kernels:
    nesterov: triton.JITFunction[..., object]
    normalize: triton.JITFunction[..., object]
    apply: triton.JITFunction[..., object]


@lru_cache(maxsize=2)
def _kernels(**helpers: Callable[..., object]) -> _Kernels:
    """Jit the kernels once per helper set, on first use; importing needs no Triton."""
    reciprocal = helpers.get("_reciprocal_triton", _reciprocal_triton)
    return _Kernels(
        nesterov=jit_kernel(_nesterov_triton),
        normalize=jit_kernel(
            _normalize_triton,
            _reciprocal_triton=jit_kernel(reciprocal),
        ),
        apply=jit_kernel(_apply_triton),
    )


# Each value is rounded where ``fused_muon.nesterov`` rounds it; the products inside the
# ``fma`` calls are separately rounded multiplies under any launch options.
def _nesterov_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    gradient_ptr: language.tensor,
    buffer_ptr: language.tensor,
    update_ptr: language.tensor,
    coefficient_ptr: language.tensor,
    momentum: float,
    count: int,
    block: language.constexpr,
) -> None:
    """Momentum, then update, each ``fma(g, clip, mu * m)``."""
    index = language.program_id(0) * block + language.arange(0, block)
    live = index < count
    clip = language.load(coefficient_ptr)
    value = language.load(gradient_ptr + index, mask=live, other=0.0).to(
        language.float32,
    )
    buffer = language.load(buffer_ptr + index, mask=live, other=0.0)
    buffer = language.fma(value, clip, buffer * momentum)
    language.store(buffer_ptr + index, buffer, mask=live)
    update = language.fma(value, clip, buffer * momentum)
    language.store(update_ptr + index, update.to(language.bfloat16), mask=live)


def _normalize_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    matrix_ptr: language.tensor,
    output_ptr: language.tensor,
    norm_ptr: language.tensor,
    eps: float,
    count: int,
    block: language.constexpr,
) -> None:
    """``x * (1 / max(norm, eps))``, rounded to bf16."""
    index = language.program_id(0) * block + language.arange(0, block)
    live = index < count
    inverse = _reciprocal_triton(language.maximum(language.load(norm_ptr), eps))
    value = language.load(matrix_ptr + index, mask=live, other=0.0).to(language.float32)
    language.store(
        output_ptr + index,
        (value * inverse).to(language.bfloat16),
        mask=live,
    )


def _apply_triton(  # noqa: PLR0917 -- The signature is the kernel's positional ABI.
    update_ptr: language.tensor,
    master_ptr: language.tensor,
    parameter_ptr: language.tensor,
    lr_ptr: language.tensor,
    scale: float,
    count: int,
    scaled: language.constexpr,
    block: language.constexpr,
) -> None:
    """Scale the update, step the master and round it into the bf16 parameter."""
    index = language.program_id(0) * block + language.arange(0, block)
    live = index < count
    update = language.load(update_ptr + index, mask=live, other=0.0).to(
        language.float32,
    )
    if scaled:
        update = (update * scale).to(language.bfloat16).to(language.float32)
    master = language.load(master_ptr + index, mask=live, other=0.0)
    master -= update * language.load(lr_ptr)
    language.store(master_ptr + index, master, mask=live)
    language.store(parameter_ptr + index, master.to(language.bfloat16), mask=live)


# :attr:`FusedMuon.helpers` replaces this by name: a subclass holding another
# implementation's bits divides with the IEEE ``div_rn`` instead.
def _reciprocal_triton(x: language.tensor) -> language.tensor:
    """Return ``1 / x`` with Triton's default fp32 division."""
    return 1.0 / x
