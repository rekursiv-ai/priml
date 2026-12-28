"""Sparse matrix-vector products in CSR form, deterministic on every device.

Each row's products are summed in a fixed order, never by atomics, so repeated products
return the same bits. On the CPU a segmented reduction does this. On CUDA,
:mod:`~priml.baselines.convextok.spmv_kernel` plans the rows once and sums them.
"""

from __future__ import annotations

from torch import Tensor

import torch

from priml.baselines.convextok.spmv_kernel import csr_plan, run_plan


class CsrMatrix:
    """A CSR matrix whose product with a vector is deterministic and, on CUDA, fast.

    Attributes:
      crow_indices: Row start offsets, length rows + 1.
      col_indices: Column of each stored entry.
      values: Value of each stored entry.

    """

    def __init__(
        self,
        crow_indices: Tensor,
        col_indices: Tensor,
        values: Tensor,
    ) -> None:
        self.crow_indices = crow_indices.to(torch.int64)
        self.col_indices = col_indices
        self.values = values
        self.num_rows = len(crow_indices) - 1
        self._plan = csr_plan(self.crow_indices) if values.is_cuda else None

    def __matmul__(self, vector: Tensor) -> Tensor:
        """Multiply by ``vector``, one entry per column; return one entry per row."""
        if self._plan is None:
            return torch.segment_reduce(
                self.values * vector[self.col_indices],
                "sum",
                offsets=self.crow_indices,
            )
        out = torch.empty(self.num_rows, dtype=vector.dtype, device=vector.device)
        run_plan(self._plan, self.col_indices, self.values, vector, out)
        return out
