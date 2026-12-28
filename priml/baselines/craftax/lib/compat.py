"""PufferLib's kernel arithmetic, swapped into the kernel classes for exp000.

priml's kernels and the sampler compile with Triton's defaults and use its
standard math: ``exp``, ``log``, ``sigmoid``, ``/``, ``a + w * (b - a)``, a
sum's own reduction order, and a multiply contracted into the add that
follows. PufferLib's CUDA kernels, compiled by nvcc with ``--fmad=false``,
round differently, so each class here is a kernel class with PufferLib's
arithmetic in place of the default. exp000 selects them, which keeps its run
bit for bit PufferLib's; a run from its own init has no reason to.

- :class:`ExactScan`: the sigmoid with the precise ``expf`` and ``div_rn``,
  ``lerp`` as one fma on either branch, and the highway output's ``s * h``
  fused into its add.
- :class:`ExactPPO`: ``__logf`` as ``lg2.approx`` with its ln 2 scaling fused
  into the logsumexp's add, and the loss terms summed over a halving tree of
  each block's 256 rows, then over the blocks in order.
- :class:`ExactPhiloxSampler`: the logsumexp as :class:`ExactPPO`'s, and the
  inverse CDF adding the precise ``expf`` as nvcc inlined it, its last
  multiply fused into the running sum.
- :class:`ExactMuon`: every norm over one fixed reduction tree
  (:func:`sum_squares`), and ``div_rn`` in the normalization.

The device functions are :mod:`~priml.baselines.craftax.lib.exact_kernel`'s, and
every class launches its kernels with its ``LAUNCH_OPTIONS``.

References:
    https://github.com/PufferAI/PufferLib
        Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``src/algo.cu`` and ``src/pufferl.cu``,
        pin ``6ffa5b10``.

"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, ClassVar, override

from configgle import Makes, Makes2

from priml.baselines.craftax.lib.exact_kernel import (
    LAUNCH_OPTIONS,
    accumulate_expf_triton,
    add_log_fma_triton,
    halving_block_sums_triton,
    highway_fma_triton,
    lerp_fma_triton,
    ordered_sum_cuda,
    reciprocal_rn_triton,
    sigmoid_rn_triton,
    sum_squares_cuda,
)
from priml.baselines.craftax.sample_kernel import PhiloxSampler
from priml.loss.policy_gradient_kernel import TritonPPO
from priml.model.min_gru_kernel import TritonScan
from priml.optimizers.fused_muon import FusedMuon
from priml.triton_jit import registered_once


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    import torch
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")


class ExactScan(TritonScan):
    """TritonScan with the arithmetic of PufferLib's per-element scan kernels.

    PufferLib's ``_row`` kernels, which it selects at small shapes, fuse the
    highway the other way and are not transcribed.
    """

    class Config(Makes["ExactScan"], TritonScan.Config):
        """Launch geometry; the arithmetic is PufferLib's."""

    helpers: ClassVar[dict[str, Callable[..., object]]] = {
        "_sigmoid_triton": sigmoid_rn_triton,
        "_lerp_triton": lerp_fma_triton,
        "_highway_triton": highway_fma_triton,
    }
    launch_options: ClassVar[dict[str, bool]] = LAUNCH_OPTIONS


class ExactPPO(TritonPPO):
    """TritonPPO with the arithmetic and the loss reduction of PufferLib's kernels."""

    class Config(Makes2["ExactPPO"], TritonPPO.Config):
        """The coefficients; the arithmetic is PufferLib's."""

    helpers: ClassVar[dict[str, Callable[..., object]]] = {
        "add_log_triton": add_log_fma_triton,
        "_store_block_sums_triton": halving_block_sums_triton,
    }
    launch_options: ClassVar[dict[str, bool]] = LAUNCH_OPTIONS

    @override
    def sum_blocks(self, partials: Tensor) -> Tensor:
        """Add the per-block sums in block order, as ``ppo_loss_reduce`` does.

        Args:
          partials: ``[blocks, 8]`` fp32.

        Returns:
          losses: ``[8]`` fp32.

        """
        return ordered_sum_cuda(partials)


class ExactPhiloxSampler(PhiloxSampler):
    """PhiloxSampler with the arithmetic of PufferLib's ``sample_logits``."""

    class Config(Makes2["ExactPhiloxSampler"], PhiloxSampler.Config):
        """The stream seed and the launch geometry; the arithmetic is PufferLib's."""

    helpers: ClassVar[dict[str, Callable[..., object]]] = {
        "add_log_triton": add_log_fma_triton,
        "_accumulate_exp_triton": accumulate_expf_triton,
    }
    launch_options: ClassVar[dict[str, bool]] = LAUNCH_OPTIONS


class ExactMuon(FusedMuon):
    """FusedMuon with the reduction order and the arithmetic of PufferLib's ``muon_step``.

    Every norm is :func:`sum_squares`'s fixed tree over the tensors
    concatenated in order, then an IEEE square root, so the order the
    parameters arrive in is part of the result. The normalization divides with
    ``div_rn``.
    """

    class Config(Makes["Callable[..., ExactMuon]"], FusedMuon.Config):
        """FusedMuon's hyperparameters; the arithmetic is PufferLib's."""

        @override
        def make(self) -> Callable[..., ExactMuon]:
            """Return a constructor awaiting the parameters to optimize."""
            constructor = super().make()
            assert isinstance(constructor, partial)
            return partial(ExactMuon, **constructor.keywords)

    helpers: ClassVar[dict[str, Callable[..., object]]] = {
        "_reciprocal_triton": reciprocal_rn_triton,
    }
    launch_options: ClassVar[dict[str, bool]] = LAUNCH_OPTIONS

    @override
    def norm(self, tensors: Sequence[Tensor]) -> Tensor:
        """Return the norm over :func:`sum_squares`'s tree of the concatenation.

        Args:
          tensors: Any shapes and float dtypes, on one device, in the order
            the tree reads them.

        Returns:
          norm: A 0-dim fp32 tensor on their device.

        """
        values = (
            tensors[0]
            if len(tensors) == 1
            else torch.cat([tensor.reshape(-1) for tensor in tensors])
        )
        return sum_squares(values).sqrt()


def sum_squares(values: Tensor) -> Tensor:
    """Sum the squares of a flat vector in a fixed reduction tree.

    Block ``b`` of at most 256, lane ``t`` of 256, accumulates the elements
    ``b * 256 + t + k * stride`` for ``k = 0, 1, ...`` in order as an fma
    chain; each block's 256 partials then halve down to one, and the block
    totals, padded with zeros to 256, halve down to the sum.

    On CUDA this is two Triton launches of that shape. Elsewhere the same tree
    runs as torch ops, one ``addcmul_`` per grid stride, which is the reference
    the kernels are held to. Torch's dispatcher picks between them: both are one
    custom op's kernels.

    Args:
      values: Any shape and float dtype; read flat, in fp32.

    Returns:
      total: A 0-dim fp32 tensor.

    """
    return _sum_squares_op()(values)


@registered_once
def _sum_squares_op() -> Callable[[Tensor], Tensor]:
    """Register the tree as a custom op: the kernels on CUDA, torch on the host."""
    op = torch.library.custom_op(
        "priml_craftax::sum_squares",
        sum_squares_cuda,
        mutates_args=(),
        schema="(Tensor values) -> Tensor",
    )
    op.register_kernel("cpu", _sum_squares_torch)
    op.register_fake(_sum_squares_fake)
    return op


def _sum_squares_torch(values: Tensor) -> Tensor:
    """Run the tree as torch ops, one ``addcmul_`` per grid stride."""
    values = values.reshape(-1).float()
    blocks = min((values.numel() + 255) // 256, 256)
    stride = blocks * 256
    padding = -values.numel() % stride
    stripes = torch.cat((values, values.new_zeros(padding))).reshape(-1, blocks, 256)
    partials = values.new_zeros((blocks, 256))
    for stripe in stripes.unbind():
        partials.addcmul_(stripe, stripe)
    for width in (128, 64, 32, 16, 8, 4, 2, 1):
        partials = partials[:, :width] + partials[:, width : 2 * width]
    totals = torch.cat((partials[:, 0], values.new_zeros(256 - blocks)))
    for width in (128, 64, 32, 16, 8, 4, 2, 1):
        totals = totals[:width] + totals[width : 2 * width]
    return totals[0]


def _sum_squares_fake(values: Tensor) -> Tensor:
    """Allocate the 0-dim fp32 total."""
    return values.new_empty((), dtype=torch.float32)
