"""Grid convolution frame encoder: a cheap drop-in for the slot transformer.

The board slots are the observation's 9 x 11 grid, row-major, as the packed
observation holds its cells (``replay.token_frame_numba``). Each of a few ConvNeXt-style
blocks runs a depthwise spatial convolution, a per-cell RMSNorm whose scale and
shift come from the aux slots (FiLM), and a per-cell SwiGLU, as a residual. The
aux slots pass through one shared per-slot SwiGLU, and their mean conditions
the board's blocks. ``memory`` is the final-normed cell and aux outputs, laid
out as the slots, the local decoder's cross-attention input as the slot
encoder's; ``pooled`` is multi-head attention pooling with a learned query over
that memory, normed.
"""

from collections.abc import Mapping
from functools import partial
from typing import cast, override

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.init import InitFn, call_init


class GridConvEncoder(nn.Module):
    """Grid convolution over the board, per-slot MLP over the aux, attention pooling."""

    class Config(Fig["GridConvEncoder"]):
        """Two 7 x 7 blocks at width 512: 0.257 GFLOP of forward matmuls per frame."""

        channels_in: int = 512
        """Width of the slots, the memory and the pooled vector."""

        num_slots: int = -1
        """Slots per frame (-1 until the world model pushes its schema's)."""

        rows: int = 9
        """Board rows; the first ``rows x columns`` slots are cells, row-major."""

        columns: int = 11
        """Board columns."""

        num_blocks: int = 2
        """Convolution blocks over the board."""

        kernel_size: int = 7
        """Depthwise kernel size, odd; zero padding keeps the grid's shape."""

        channels_hidden: int = 320
        """Hidden width of every SwiGLU."""

        num_heads: int = 8
        """Heads of the attention pooling."""

        eps: float = 1e-6
        """RMSNorm epsilon, the world model's."""

        init_weight: InitFn = partial(nn.init.normal_, std=0.02)
        """Init of the slot embeddings, kernels, matrices and pooling query."""

    def __init__(self, config: Config) -> None:
        cells = config.rows * config.columns
        if config.num_slots <= cells:
            msg = (
                f"num_slots={config.num_slots} must exceed rows x columns={cells}: "
                "the aux slots follow the cells."
            )
            raise ValueError(msg)
        if config.kernel_size % 2 == 0:
            raise ValueError(f"kernel_size={config.kernel_size} must be odd.")
        if config.channels_in % config.num_heads:
            raise ValueError("channels_in must be a multiple of num_heads.")
        super().__init__()
        width, hidden = config.channels_in, config.channels_hidden
        self.rows, self.columns = config.rows, config.columns
        self.num_heads, self.eps = config.num_heads, config.eps
        self.slot_embedding = nn.Parameter(torch.empty(config.num_slots, width))
        self.aux = _mlp(width, hidden)
        self.film = nn.Parameter(torch.empty(config.num_blocks * 2 * width, width))
        self.blocks = nn.ModuleList(
            _mlp(width, hidden, kernel_size=config.kernel_size)
            for _ in range(config.num_blocks)
        )
        self.final = nn.Parameter(torch.empty(width))
        self.query = nn.Parameter(torch.empty(width))
        self.pooled_norm = nn.Parameter(torch.empty(width))
        self._init_weight = config.init_weight
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place; FiLM starts as the identity."""
        for name, parameter in self.named_parameters():
            if name.endswith("norm") or name == "final":
                nn.init.ones_(parameter)
            elif name == "film":
                nn.init.zeros_(parameter)
            else:
                call_init(self._init_weight, parameter)

    @override
    def forward(self, slots: Tensor) -> tuple[Tensor, Tensor]:
        """Encode frames.

        Args:
          slots: Embedded frame slots ``[..., num_slots, C]``.

        Returns:
          pooled: The attention-pooled, normed memory, ``[..., C]``.
          memory: The per-slot outputs, ``[..., num_slots, C]``.

        """
        return grid_encode(
            dict(self.named_parameters()),
            slots,
            rows=self.rows,
            columns=self.columns,
            heads=self.num_heads,
            eps=self.eps,
        )


def grid_encode(
    params: Mapping[str, Tensor],
    slots: Tensor,
    *,
    rows: int,
    columns: int,
    heads: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Return ``GridConvEncoder``'s pooled vector and memory of embedded slots.

    Block count and kernel size are read from the parameters' shapes.

    Args:
      params: ``GridConvEncoder.named_parameters()`` by name.
      slots: Embedded frame slots ``[..., S, C]``; the first ``rows x columns``
        are the board's cells, row-major.
      rows: Board rows.
      columns: Board columns.
      heads: Attention-pooling heads.
      eps: RMSNorm epsilon.

    Returns:
      pooled: ``[..., C]``.
      memory: ``[..., S, C]``.

    """
    width, cells = slots.shape[-1], rows * columns
    lead = slots.shape[:-2]
    x = (slots + params["slot_embedding"]).reshape(-1, *slots.shape[-2:])
    aux = x[:, cells:]
    aux = aux + _swiglu(_norm(aux, params["aux.norm"], eps), params, "aux")
    blocks = len(params["film"]) // (2 * width)
    film = functional.linear(aux.mean(-2), params["film"])
    scale, shift = film.unflatten(-1, (blocks, 2, 1, 1, width)).unbind(2)
    board = x[:, :cells].unflatten(1, (rows, columns))
    for index in range(blocks):
        kernel = params[f"blocks.{index}.depthwise"]
        h = functional.conv2d(
            board.permute(0, 3, 1, 2),
            kernel,
            padding=kernel.shape[-1] // 2,
            groups=width,
        ).permute(0, 2, 3, 1)
        h = _norm(h, params[f"blocks.{index}.norm"], eps)
        h = h * (1 + scale[:, index]) + shift[:, index]
        board = board + _swiglu(h, params, f"blocks.{index}")
    memory = _norm(torch.cat([board.flatten(1, 2), aux], dim=1), params["final"], eps)
    keys = memory.unflatten(-1, (heads, -1))
    query = params["query"].unflatten(-1, (heads, -1))
    weights = torch.einsum("nshd,hd->nhs", keys, query) * cast(
        float,
        keys.shape[-1] ** -0.5,
    )
    pooled = torch.einsum("nhs,nshd->nhd", weights.softmax(-1), keys).flatten(-2)
    pooled = _norm(pooled, params["pooled_norm"], eps)
    return pooled.reshape(*lead, width), memory.reshape(*lead, -1, width)


def _mlp(width: int, hidden: int, *, kernel_size: int = 0) -> nn.ParameterDict:
    """Return a norm and SwiGLU's weights, with a depthwise kernel when sized."""
    weights = {
        "norm": nn.Parameter(torch.empty(width)),
        "up": nn.Parameter(torch.empty(2 * hidden, width)),
        "down": nn.Parameter(torch.empty(width, hidden)),
    }
    if kernel_size:
        shape = (width, 1, kernel_size, kernel_size)
        weights["depthwise"] = nn.Parameter(torch.empty(shape))
    return nn.ParameterDict(weights)


def _norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Return an affine RMSNorm over the last dimension."""
    return functional.rms_norm(x, (x.shape[-1],), weight, eps)


def _swiglu(x: Tensor, params: Mapping[str, Tensor], prefix: str) -> Tensor:
    """Return the bias-free SwiGLU stored under ``prefix``."""
    gate, up = functional.linear(x, params[f"{prefix}.up"]).chunk(2, dim=-1)
    return functional.linear(functional.silu(gate) * up, params[f"{prefix}.down"])
