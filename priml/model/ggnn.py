"""Gated graph neural network: typed edge messages, ordered scatter and shared GRU.

References:
    https://arxiv.org/abs/1511.05493
        Li et al. Gated Graph Sequence Neural Networks.

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Self, cast, override

from configgle import Fig
from torch import Tensor, nn

import torch

from priml.model.init import InitFn, call_init
from priml.model.linear import Linear


@dataclass(frozen=True, slots=True, kw_only=True)
class GraphBatch:
    """Carry ordered directed edges and the node counts of disjoint graphs."""

    source: Tensor
    destination: Tensor
    edge_type: Tensor
    node_counts: Tensor
    edge_type_counts: tuple[int, ...]
    """Edges of each type, indexed by type and summing to the edge count.

    Held on the host so the network groups edges by type without reading
    ``edge_type`` back from the device. Producers count where the types are
    already on the host, or fold the count into a read they already make.
    """

    def average(self, features: Tensor) -> Tensor:
        """Average each graph's node states, returning zero for an empty graph.

        Args:
          features: Concatenated node states in graph order.

        Returns:
          pooled: One feature row per graph, including empty graph segments.

        """
        segment = torch.repeat_interleave(self.node_counts, output_size=len(features))
        summed = features.new_zeros((self.node_counts.numel(), *features.shape[1:]))
        summed.index_add_(0, segment, features)
        counts = self.node_counts.clamp(min=1)
        return summed / counts.view(-1, *([1] * (features.ndim - 1)))


def count_edge_types(edge_type: Tensor) -> tuple[int, ...]:
    """Count the edges of each type, for ``GraphBatch.edge_type_counts``.

    Args:
      edge_type: Non-negative edge types on the host; on a device this reads back.

    Returns:
      counts: Edges of each type, indexed by type, through the largest present.

    """
    return tuple(cast(Sequence[int], torch.bincount(edge_type).tolist()))


class RecurrentCell(nn.GRUCell):
    """Expose torch's exact GRUCell through a Priml configuration leaf."""

    class Config(Fig["RecurrentCell"]):
        channels_in: int = -1
        """Aggregated message width."""

        channels_out: int = -1
        """Recurrent node-state width."""

        _: KW_ONLY

        bias: bool = True
        """Include both input and recurrent gate offsets."""

    def __init__(self, config: Config) -> None:
        super().__init__(config.channels_in, config.channels_out, bias=config.bias)


class GGNN(nn.Module):
    """Apply edge-specific affine maps, ordered scatter sums and shared GRU gates."""

    class Config(Fig["GGNN"]):
        channels_hidden: int = 128
        """Node-state and message width."""

        num_layers: int = 4
        """Recurrent message-passing steps sharing all parameters."""

        num_edge_types: int = 1
        """Typed edge maps, each with its own affine weights."""

        edge: Linear.Config = field(default_factory=lambda: Linear.Config(bias=True))
        """Affine geometry and first initialization of each edge map."""

        cell: RecurrentCell.Config = field(default_factory=RecurrentCell.Config)
        """Torch GRU gates and their initialization."""

        init_edge: InitFn | None = None
        """Second edge-weight initialization, drawn after the cell is redrawn.

        None resets each edge map by its own initializers. Otherwise each weight
        is drawn by this function and each bias is zeroed.
        """

        @override
        def finalize(self) -> Self:
            self.edge.channels_in = self.edge.channels_out = self.channels_hidden
            self.cell.channels_in = self.cell.channels_out = self.channels_hidden
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.linears = nn.ModuleList(
            [config.edge.make() for _ in range(config.num_edge_types)],
        )
        self.gru = config.cell.make()
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Redraw the cell, then the edge maps, in registration order."""
        self.gru.reset_parameters()
        init_edge = self.config.init_edge
        for linear in self.linears:
            if init_edge is None:
                linear.reset_parameters()
                continue
            call_init(init_edge, linear.weight)
            if linear.bias is not None:
                nn.init.zeros_(linear.bias)

    @override
    def forward(self, topology: GraphBatch, features: Tensor) -> Tensor:
        """Update every node from its ordered incoming typed-edge messages.

        Args:
          topology: Directed edges in their original encounter order.
          features: Node features, zero-padded to the recurrent width when needed.

        Returns:
          states: Final recurrent node states for every graph in the batch.

        """
        state = torch.cat(
            [
                features,
                features.new_zeros(
                    (len(features), self.config.channels_hidden - features.shape[-1]),
                ),
            ],
            dim=-1,
        )
        by_type = torch.argsort(topology.edge_type, stable=True).split(
            list(topology.edge_type_counts),
        )
        groups = [
            (linear, edges)
            for linear, edges in zip(self.linears, by_type, strict=False)
            if edges.numel() > 0
        ]
        for _ in range(self.config.num_layers):
            messages = state.new_zeros(
                (topology.source.numel(), self.config.channels_hidden),
            )
            for linear, edges in groups:
                messages[edges] = linear(state[topology.source[edges]])
            aggregate = state.new_zeros(state.shape).index_add_(
                0,
                topology.destination,
                messages,
            )
            state = self.gru(aggregate, state)
        return state
