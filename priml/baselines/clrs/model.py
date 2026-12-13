"""The CLRS encode-process-decode network, ported from Haiku to torch.

A port of google-deepmind/clrs ``clrs/_src/nets.py`` (``Net``),
``encoders.py``, ``decoders.py``, and the PGN family of ``processors.py`` at
commit 67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs), in plain torch: ``nn.Linear``
initialized as Haiku's ``Linear`` is, and ``nn.LayerNorm``.

Each step encodes the inputs and the current hints into node, edge, and graph
features; the processor updates every node's hidden state by message passing;
decoders read hints and outputs back off the hidden states. The first step
encodes the true first hint; each later step encodes the previous step's
decoded hints, soft (softmax, sigmoid), as the reference feeds them back.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final, cast, override

from configgle import Fig
from torch import Tensor, nn

import numpy as np
import torch

from priml.baselines.clrs.specs import Location, Type
from priml.cost import Cost, elementwise_cost, matmul_cost, reduction_cost


if TYPE_CHECKING:
    from priml.baselines.clrs.probing import DataPoint


BIG_NUMBER: Final = 1e6
"""The reference's stand-in for infinity in a masked max (``BIG_NUMBER``)."""


def haiku_linear(
    channels_in: int,
    channels_out: int,
    *,
    stddev: float | None = None,
    bias: float = 0.0,
) -> nn.Linear:
    """Return an ``nn.Linear`` initialized by Haiku ``Linear``'s recipe.

    Weights are normal, scale ``stddev`` (``1 / sqrt(channels_in)`` when
    ``None``), truncated at two scales either side; the bias is ``bias``.

    Args:
      channels_in: Input width.
      channels_out: Output width.
      stddev: The weights' scale; ``None`` is Haiku's default.
      bias: The bias's value.

    Returns:
      layer: The layer.

    """
    layer = nn.Linear(channels_in, channels_out)
    scale = channels_in**-0.5 if stddev is None else stddev
    nn.init.trunc_normal_(layer.weight, std=scale, a=-2 * scale, b=2 * scale)
    nn.init.constant_(cast(nn.Parameter, layer.bias), bias)
    return layer


@dataclass(frozen=True, slots=True, kw_only=True)
class Probe:
    """One probe of a batch, as a tensor (a ``DataPoint`` in torch)."""

    name: str
    location: Location
    type_: Type
    data: Tensor


def probe(point: DataPoint) -> Probe:
    """Return a NumPy ``DataPoint`` as a :class:`Probe`, floats in the default dtype.

    The reference's arrays enter JAX the same way: float64 becomes float32.

    Args:
      point: The NumPy probe.

    Returns:
      probe: The same probe, its data a tensor.

    """
    data = torch.from_numpy(np.ascontiguousarray(point.data))
    if data.is_floating_point():
        data = data.to(torch.get_default_dtype())
    return Probe(name=point.name, location=point.location, type_=point.type_, data=data)


def one_hot(x: Tensor, num_classes: int) -> Tensor:
    """Return the one-hot of each index in ``x`` (stored as any dtype), as floats."""
    return nn.functional.one_hot(x.long(), num_classes).to(torch.get_default_dtype())


def log_sinkhorn(
    x: Tensor,
    *,
    steps: int,
    temperature: float,
    noise: Tensor | None = None,
) -> Tensor:
    """Apply the Sinkhorn operator in log space, diagonal zeroed (``log_sinkhorn``).

    Args:
      x: ``[..., N, N]`` logits.
      steps: Row-then-column normalizations.
      temperature: Divides the logits.
      noise: ``[..., N, N]`` U[0, 1) draws for Gumbel noise, or ``None``.

    Returns:
      log: The logarithm of a doubly stochastic matrix.

    """
    if noise is not None:
        x = x + -torch.log(-torch.log(noise + 1e-12) + 1e-12)
    x = x / temperature
    x = x - 1e6 * torch.eye(x.shape[-1], device=x.device)
    for _ in range(steps):
        x = torch.log_softmax(x, dim=-1)
        x = torch.log_softmax(x, dim=-2)
    return x


class Processor(nn.Module):
    """A message-passing step: node features, edges, graph, hidden in; new hidden out."""

    inf_bias: bool = False
    """Decoders mask node pointers off the graph (PGN-mask processors)."""

    inf_bias_edge: bool = False
    """Decoders mask edge masks off the graph (PGN-mask processors)."""

    edge_channels: int = 0
    """Width of the edge messages returned; 0 when it returns none."""

    @override
    def forward(
        self,
        node_fts: Tensor,
        edge_fts: Tensor,
        graph_fts: Tensor,
        adj_mat: Tensor,
        hidden: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        """Return the new hidden state and the edge messages, if any.

        Args:
          node_fts: ``[B, N, H]`` encoded node features.
          edge_fts: ``[B, N, N, H]`` encoded edge features.
          graph_fts: ``[B, H]`` encoded graph features.
          adj_mat: ``[B, N, N]`` the encoded adjacency.
          hidden: ``[B, N, H]`` the previous hidden state.

        Returns:
          hidden: ``[B, N, H]``.
          edges: ``[B, N, N, edge_channels]``, or ``None``.

        """
        raise NotImplementedError


def full_adjacency(adj_mat: Tensor) -> Tensor:
    """MPNN's graph: every pair connected (``jnp.ones_like``)."""
    return torch.ones_like(adj_mat)


def given_adjacency(adj_mat: Tensor) -> Tensor:
    """PGN's graph: the adjacency the inputs and hints encode."""
    return adj_mat


class Pgn(Processor):
    """Pointer graph networks and their MPNN, gated, and triplet variants (``PGN``)."""

    class Config(Fig["Pgn"]):
        """Width, the graph messages pass over, triplets, gating, and normalization."""

        channels: int = 128
        """Hidden width (``out_size``); the message width too (``mid_size``)."""

        adjacency: Callable[[Tensor], Tensor] = full_adjacency
        """The graph messages pass over: all pairs (MPNN) or the encoded one (PGN)."""

        masked: bool = False
        """Decoders mask pointers and edge masks off the graph (``PGNMask``)."""

        use_ln: bool = True
        """Layer-normalize the new hidden state (``use_ln``)."""

        nb_triplet_fts: int = 8
        """Triplet message width; 0 computes no triplets (``use_triplets``)."""

        gated: bool = True
        """Gate the update against the old hidden state (``gated``)."""

        def cost(
            self,
            *,
            batch_size: int,
            nb_nodes: int,
            edge_grad: bool,
            graph_grad: bool,
            triplet_grad: bool,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Cost one message-passing step and its adjoint.

            Args:
              batch_size: Graphs in the invocation.
              nb_nodes: Nodes per graph.
              edge_grad: The edge features need a gradient (an encoder made them).
              graph_grad: The graph features need a gradient.
              triplet_grad: The triplet messages are read downstream, so their
                layers run backward too; otherwise forward only.
              dtype: Activation dtype.
              **kwargs: Unconsumed bus messages.

            Returns:
              cost: Every linear's matmuls; the norm's and the gate's elementwise work.

            """
            del kwargs
            c, t = self.channels, self.nb_triplet_fts
            nodes = batch_size * nb_nodes
            edges = nodes * nb_nodes

            linear = partial(linear_cost, dtype=dtype)
            total = (
                linear(2 * c, c, nodes, grad=True).tile(3, copies=3)  # m_1, m_2, o1.
                + linear(c, c, edges, grad=edge_grad)  # m_e.
                + linear(c, c, batch_size, grad=graph_grad)  # m_g.
                + linear(c, c, edges, grad=True).tile(2, copies=2)  # `mlp`.
                + linear(c, c, nodes, grad=True)  # o2.
                # Messages: four broadcast adds, two ReLUs, the masked max.
                + elementwise_cost(
                    primal=6 * edges * c,
                    adjoint=4 * edges * c,
                    channels=c,
                    rows=edges,
                    dtype=dtype,
                )
                + reduction_cost(
                    input_elements=edges * c,
                    output_groups=nodes * c,
                    dtype=dtype,
                )
            )
            if t:
                layers = (
                    linear(2 * c, t, nodes, grad=True).tile(3, copies=3)
                    + linear(c, t, edges, grad=edge_grad).tile(3, copies=3)
                    + linear(c, t, batch_size, grad=graph_grad)
                    + linear(t, c, edges, grad=True)  # o3.
                )
                if not triplet_grad:
                    layers = layers.only("primal") + Cost(
                        params=layers.params,
                        params_active=layers.params_active,
                    )
                total += (
                    layers
                    + elementwise_cost(
                        primal=6 * edges * nb_nodes * t,
                        adjoint=6 * edges * nb_nodes * t * int(triplet_grad),
                        channels=t,
                        rows=edges * nb_nodes,
                        dtype=dtype,
                    )
                    + reduction_cost(
                        input_elements=edges * nb_nodes * t,
                        output_groups=edges * t,
                        dtype=dtype,
                    )
                )
            if self.use_ln:
                total += elementwise_cost(
                    primal=8 * nodes * c,
                    adjoint=12 * nodes * c,
                    channels=c,
                    params=2 * c,
                    rows=nodes,
                    dtype=dtype,
                )
            if self.gated:
                total += (
                    linear(2 * c, c, nodes, grad=True)
                    + linear(c, c, nodes, grad=True).tile(2, copies=2)
                    + elementwise_cost(
                        primal=6 * nodes * c,
                        adjoint=8 * nodes * c,
                        channels=c,
                        rows=nodes,
                        dtype=dtype,
                    )
                )
            return total

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.adjacency = config.adjacency
        self.inf_bias = self.inf_bias_edge = config.masked
        c = config.channels
        z = 2 * c
        self.m_1, self.m_2, self.m_e, self.m_g = (
            haiku_linear(z, c),
            haiku_linear(z, c),
            haiku_linear(c, c),
            haiku_linear(c, c),
        )
        self.o1 = haiku_linear(z, c)
        self.o2 = haiku_linear(c, c)
        t = config.nb_triplet_fts
        self.triplets = (
            nn.ModuleList(
                [haiku_linear(z, t) for _ in range(3)]
                + [haiku_linear(c, t) for _ in range(3)]
                + [haiku_linear(c, t)],
            )
            if t
            else None
        )
        self.o3 = haiku_linear(t, c) if t else None
        self.edge_channels = c if t else 0
        self.mlp = nn.ModuleList([haiku_linear(c, c), haiku_linear(c, c)])
        self.ln = nn.LayerNorm(c) if config.use_ln else None
        self.gates = (
            nn.ModuleList(
                [haiku_linear(z, c), haiku_linear(c, c), haiku_linear(c, c, bias=-3.0)],
            )
            if config.gated
            else None
        )

    @override
    def forward(
        self,
        node_fts: Tensor,
        edge_fts: Tensor,
        graph_fts: Tensor,
        adj_mat: Tensor,
        hidden: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        adj_mat = self.adjacency(adj_mat)
        z = torch.cat([node_fts, hidden], dim=-1)
        msg_1 = self.m_1(z)
        msg_2 = self.m_2(z)
        msg_e = self.m_e(edge_fts)
        msg_g = self.m_g(graph_fts)
        tri_msgs = None
        if self.triplets is not None and self.o3 is not None:
            triplets = _triplet_msgs(self.triplets, z, edge_fts, graph_fts)
            tri_msgs = torch.relu(self.o3(triplets.amax(dim=1)))
        msgs = msg_1[:, None] + msg_2[:, :, None] + msg_e + msg_g[:, None, None]
        msgs = self.mlp[1](torch.relu(self.mlp[0](torch.relu(msgs))))
        maxarg = torch.where(adj_mat[..., None] != 0, msgs, -BIG_NUMBER)
        msgs = maxarg.amax(dim=1)
        h_1 = self.o1(z)
        h_2 = self.o2(msgs)
        ret = torch.relu(h_1 + h_2)
        if self.ln is not None:
            ret = self.ln(ret)
        if self.gates is not None:
            gate1, gate2, gate3 = self.gates
            gate = torch.sigmoid(gate3(torch.relu(gate1(z) + gate2(msgs))))
            ret = ret * gate + hidden * (1 - gate)
        return ret, tri_msgs


def linear_cost(
    width_in: int,
    width_out: int,
    rows: int,
    *,
    grad: bool,
    dtype: torch.dtype | None,
) -> Cost:
    """Cost one biased linear over ``rows`` rows, as :func:`haiku_linear` builds it.

    Args:
      width_in: Input width.
      width_out: Output width.
      rows: Rows the layer is applied to.
      grad: Its input needs a gradient, so the adjoint has an input matmul.
      dtype: Activation dtype.

    Returns:
      cost: Its matmuls, bias, and parameters.

    """
    return matmul_cost(
        channels_in=width_in,
        channels_out=width_out,
        bias=True,
        rows=rows,
        dtype=dtype,
        input_grad=grad,
    )


def _triplet_msgs(
    layers: nn.ModuleList[nn.Linear],
    z: Tensor,
    edge_fts: Tensor,
    graph_fts: Tensor,
) -> Tensor:
    """Triplet messages, ``[B, N, N, N, H]`` (``get_triplet_msgs``)."""
    t_1, t_2, t_3, t_e_1, t_e_2, t_e_3, t_g = layers
    return (
        t_1(z)[:, :, None, None]
        + t_2(z)[:, None, :, None]
        + t_3(z)[:, None, None, :]
        + t_e_1(edge_fts)[:, :, :, None]
        + t_e_2(edge_fts)[:, :, None, :]
        + t_e_3(edge_fts)[:, None, :, :]
        + t_g(graph_fts)[:, None, None, None]
    )
