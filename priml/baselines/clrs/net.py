"""The CLRS network: encoders, a processor, decoders, unrolled over the hints.

A port of google-deepmind/clrs ``clrs/_src/nets.py`` (``Net``, unchunked),
``encoders.py``, and ``decoders.py`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). Soft hint re-prediction only (their
``hint_repred_mode='soft'``), no LSTM; ``model.py`` holds the layers. No
CLRS-30 spec has a graph pointer, so their encoder and decoder paths are not
ported.

Every random draw is torch's ``rand`` where theirs is a ``jax.random`` draw,
each where theirs is: the teacher-forcing coin per later step and example
(``bernoulli(p) == uniform < p``), dropout's keep mask, and permutation
decoders' Gumbel noise in training.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import field, replace
from functools import partial
from types import MappingProxyType
from typing import Final, Self, override

from configgle import Fig, Makeable
from torch import Tensor, nn

import torch

from priml.baselines.clrs.model import (
    Pgn,
    Probe,
    Processor,
    haiku_linear,
    linear_cost,
    log_sinkhorn,
    one_hot,
)
from priml.baselines.clrs.specs import SPECS, Location, Spec, Stage, Type
from priml.cost import Cost, cost


SINKHORN_HINT_STEPS: Final = 25
"""Sinkhorn steps when decoded permutation hints are fed back."""

SINKHORN_DECODER_STEPS: Final = 10
"""Sinkhorn steps inside a permutation decoder."""

SINKHORN_TEMPERATURE: Final = 0.1
"""Every Sinkhorn's temperature."""

_POINTERS: Final = (Type.POINTER, Type.PERMUTATION_POINTER)


class ClrsNet(nn.Module):
    """Encode, process, decode, step by step (``Net``)."""

    class Config(Fig["ClrsNet"]):
        """Spec, width, processor, and the hint and noise settings of ``run.py``."""

        spec: Spec = SPECS["bfs"]
        """The task's spec after the data's preprocessing."""

        categories: Mapping[str, int] = field(
            default_factory=lambda: MappingProxyType({}),
        )
        """Classes of each categorical probe."""

        hidden_dim: int = 128
        """Width of every hidden feature (``--hidden_size``)."""

        processor: Makeable[Processor] = field(default_factory=Pgn.Config)
        """The message-passing step (``--processor_type``)."""

        encode_hints: bool = True
        """Hints are inputs too (``--hint_mode encoded_decoded``)."""

        decode_hints: bool = True
        """Hints are predicted (``encoded_decoded`` or ``decoded_only``)."""

        stddev_scalar_hint: float | None = None
        """Scale of scalar-hint encoders' weights; ``None`` is
        ``1 / sqrt(hidden_dim)`` (``--encoder_init xavier_on_scalars``)."""

        hint_teacher_forcing: float = 0.0
        """Chance an example is fed its true hint (``--hint_teacher_forcing``)."""

        dropout: float = 0.0
        """Dropout on the processed hidden state, training only (``--dropout_prob``)."""

        nb_msg_passing_steps: int = 1
        """Processor steps per hint (``--nb_msg_passing_steps``)."""

        @override
        def finalize(self) -> Self:
            # ``processor_factory(hidden_dim)``: the processor's width is the network's.
            if isinstance(self.processor, Pgn.Config):
                self.processor.channels = self.hidden_dim
            return super().finalize()

        def cost(
            self,
            *,
            batch_size: int,
            nb_nodes: int,
            steps: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Cost one training forward over ``steps`` hint steps, and its adjoint.

            Each step encodes every input and hint, runs the processor, and
            decodes every output and hint. Hints from the second step on are the
            decoded ones, so their encoders also pass a gradient back, unless
            every hint is teacher-forced or none is decoded.

            Args:
              batch_size: Graphs in the batch.
              nb_nodes: Nodes per graph.
              steps: Processor steps: hint steps less one, at least one.
              dtype: Activation dtype.
              **kwargs: Forwarded to the processor.

            Returns:
              cost: Every linear's matmuls and the processor's own cost.

            """
            h = self.hidden_dim
            nodes = batch_size * nb_nodes
            rows = {
                Location.NODE: nodes,
                Location.EDGE: nodes * nb_nodes,
                Location.GRAPH: batch_size,
            }
            fed_back = self.decode_hints and self.hint_teacher_forcing < 1.0

            linear = partial(linear_cost, dtype=dtype)
            encoded = [
                (name, stage, loc, t)
                for name, (stage, loc, t) in self.spec.items()
                if stage == Stage.INPUT or (stage == Stage.HINT and self.encode_hints)
            ]
            edge_grad = any(
                loc == Location.EDGE or (loc == Location.NODE and t in _POINTERS)
                for _, _, loc, t in encoded
            )
            graph_grad = any(loc == Location.GRAPH for _, _, loc, _ in encoded)
            processor = self.processor
            triplets = (
                isinstance(processor, Pgn.Config) and processor.nb_triplet_fts > 0
            )
            edge_width = 2 * h if triplets else h
            # Only pointer and edge decoders read the processor's edge messages.
            triplet_grad = any(
                loc == Location.EDGE or (loc == Location.NODE and t in _POINTERS)
                for stage, loc, t in self.spec.values()
                if stage == Stage.OUTPUT or (stage == Stage.HINT and self.decode_hints)
            )
            total = Cost()
            for step in range(steps):
                for name, stage, loc, t in encoded:
                    width = self.categories.get(name, 1)
                    grad = stage == Stage.HINT and fed_back and step > 0
                    if loc == Location.EDGE and t == Type.POINTER:
                        # One-hot over targets: one row per (i, j, target).
                        layer = linear(width, h, rows[loc] * nb_nodes, grad=grad)
                        total += layer.tile(2, copies=2 if step == 0 else 0)
                    elif loc == Location.NODE and t in _POINTERS:
                        total += linear(width, h, rows[Location.EDGE], grad=grad).tile(
                            1,
                            copies=int(step == 0),
                        )
                    else:
                        total += linear(width, h, rows[loc], grad=grad).tile(
                            1,
                            copies=int(step == 0),
                        )
                total += cost(
                    processor,
                    batch_size=batch_size,
                    nb_nodes=nb_nodes,
                    edge_grad=edge_grad,
                    graph_grad=graph_grad,
                    triplet_grad=triplet_grad,
                    dtype=dtype,
                    **kwargs,
                ).tile(self.nb_msg_passing_steps, copies=int(step == 0))
                for name, (stage, loc, t) in self.spec.items():
                    if stage == Stage.INPUT or (
                        stage == Stage.HINT and not self.decode_hints
                    ):
                        continue
                    width = self.categories.get(name, 1)
                    total += _decoder_cost(
                        linear,
                        (loc, t),
                        (h, edge_width, width),
                        (rows, nb_nodes),
                        edges_grad=triplets or edge_grad,
                        graph_grad=graph_grad,
                    ).tile(1, copies=int(step == 0))
            return total

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.spec = config.spec
        self.categories = config.categories
        self.hidden_dim = h = config.hidden_dim
        self.encode_hints = config.encode_hints
        self.decode_hints = config.decode_hints
        self.hint_teacher_forcing = config.hint_teacher_forcing
        self.dropout = config.dropout
        self.nb_msg_passing_steps = config.nb_msg_passing_steps
        scalar_hint = (
            h**-0.5 if config.stddev_scalar_hint is None else config.stddev_scalar_hint
        )
        self.processor = config.processor.make()
        edge_width = h + self.processor.edge_channels
        encoders: dict[str, nn.ModuleList[nn.Linear]] = {}
        decoders: dict[str, nn.ModuleList[nn.Linear]] = {}
        for name, (stage, loc, t) in config.spec.items():
            if stage == Stage.INPUT or (stage == Stage.HINT and config.encode_hints):
                stddev = (
                    scalar_hint if stage == Stage.HINT and t == Type.SCALAR else None
                )
                width = self.categories.get(name, 1)
                count = 2 if loc == Location.EDGE and t == Type.POINTER else 1
                encoders[name] = nn.ModuleList(
                    [haiku_linear(width, h, stddev=stddev) for _ in range(count)],
                )
            if stage == Stage.OUTPUT or (stage == Stage.HINT and config.decode_hints):
                decoders[name] = _decoder(
                    loc,
                    t,
                    (h, edge_width),
                    self.categories.get(name, 1),
                )
        self.encoders = nn.ModuleDict(encoders)
        self.decoders = nn.ModuleDict(decoders)
        self.encoder_layers = encoders
        """Each encoded probe's linears, typed (the modules ``encoders`` holds)."""
        self.decoder_layers = decoders
        """Each decoded probe's linears, typed (the modules ``decoders`` holds)."""

    @override
    def forward(
        self,
        inputs: tuple[Probe, ...],
        hints: tuple[Probe, ...],
        lengths: Tensor,
        *,
        repred: bool,
    ) -> tuple[dict[str, Tensor], list[dict[str, Tensor]]]:
        """Run every step; return the outputs and each later step's decoded hints.

        Args:
          inputs: The batch's inputs.
          hints: Its hints, ``[T, B, ...]``.
          lengths: Each trajectory's hint count, ``[B]``.
          repred: Feed back predicted hints from the second step (evaluation);
            otherwise each example's true hint with ``hint_teacher_forcing``.

        Returns:
          outputs: Each output's prediction, frozen at the trajectory's end.
          hint_preds: Each step's hint predictions, one dict per step.

        """
        batch_size, nb_nodes = _dimensions(inputs)
        steps = max(1, hints[0].data.shape[0] - 1)
        hidden = torch.zeros((batch_size, nb_nodes, self.hidden_dim))
        outputs: dict[str, Tensor] = {}
        hint_preds: list[dict[str, Tensor]] = []
        for i in range(steps):
            cur_hint = self._hints_in(hints, i, hint_preds, repred=repred)
            hidden, candidates, decoded = self._one_step(
                inputs,
                cur_hint,
                hidden,
                repred=repred,
            )
            if i == 0:
                outputs = candidates
            else:
                outputs = {
                    name: _not_done(lengths, i, value) * value
                    + (1.0 - _not_done(lengths, i, value)) * outputs[name]
                    for name, value in candidates.items()
                }
            hint_preds.append(decoded)
        return outputs, hint_preds

    def _hints_in(
        self,
        hints: tuple[Probe, ...],
        i: int,
        hint_preds: list[dict[str, Tensor]],
        *,
        repred: bool,
    ) -> tuple[Probe, ...]:
        """Step ``i``'s hints: true at the first step, then decoded or teacher-forced."""
        true = tuple(replace(hint, data=hint.data[i]) for hint in hints)
        if not self.decode_hints or i == 0:
            return true
        decoded = postprocess(self.spec, hint_preds[-1], steps=SINKHORN_HINT_STEPS)
        if repred:
            return tuple(decoded[name] for name in decoded)
        if self.hint_teacher_forcing >= 1.0:
            return true
        force = torch.rand(true[0].data.shape[0]) < self.hint_teacher_forcing
        chosen: list[Probe] = []
        for hint in true:
            data, t = hint.data, self.spec[hint.name][2]
            if t == Type.POINTER:
                data, t = (
                    one_hot(data, decoded[hint.name].data.shape[-1]),
                    Type.SOFT_POINTER,
                )
            mask = force.reshape(force.shape + (1,) * (data.dim() - 1))
            chosen.append(
                replace(
                    hint,
                    type_=t,
                    data=torch.where(mask, data, decoded[hint.name].data),
                ),
            )
        return tuple(chosen)

    def _one_step(
        self,
        inputs: tuple[Probe, ...],
        hints: tuple[Probe, ...],
        hidden: Tensor,
        *,
        repred: bool,
    ) -> tuple[Tensor, dict[str, Tensor], dict[str, Tensor]]:
        """Encode, process, and decode once (``_one_step_pred``)."""
        batch_size, nb_nodes = hidden.shape[0], hidden.shape[1]
        h = self.hidden_dim
        node_fts = torch.zeros((batch_size, nb_nodes, h))
        edge_fts = torch.zeros((batch_size, nb_nodes, nb_nodes, h))
        graph_fts = torch.zeros((batch_size, h))
        adj_mat = torch.eye(nb_nodes).expand(batch_size, nb_nodes, nb_nodes)
        for dp in (*inputs, *hints) if self.encode_hints else inputs:
            dp = _preprocess(dp, nb_nodes)  # noqa: PLW2901 -- The reference rebinds it.
            encoders = self.encoder_layers[dp.name]
            adj_mat = _accum_adj_mat(dp, adj_mat)
            edge_fts = _accum_edge_fts(encoders, dp, edge_fts)
            node_fts = _accum_node_fts(encoders, dp, node_fts)
            graph_fts = _accum_graph_fts(encoders, dp, graph_fts)
        nxt_hidden, nxt_edge = hidden, None
        for _ in range(self.nb_msg_passing_steps):
            nxt_hidden, nxt_edge = self.processor(
                node_fts,
                edge_fts,
                graph_fts,
                adj_mat,
                nxt_hidden,
            )
        if not repred and self.dropout:
            keep = torch.rand(nxt_hidden.shape) < 1.0 - self.dropout
            nxt_hidden = torch.where(keep, nxt_hidden / (1.0 - self.dropout), 0)
        h_t = torch.cat([node_fts, hidden, nxt_hidden], dim=-1)
        e_t = edge_fts if nxt_edge is None else torch.cat([edge_fts, nxt_edge], dim=-1)
        outputs: dict[str, Tensor] = {}
        hint_preds: dict[str, Tensor] = {}
        for name, decoder in self.decoder_layers.items():
            stage, loc, t = self.spec[name]
            if loc == Location.NODE:
                pred = self._decode_node(decoder, t, (h_t, e_t, adj_mat), repred=repred)
            elif loc == Location.EDGE:
                pred = self._decode_edge(decoder, t, (h_t, e_t, adj_mat))
            else:
                pred = _decode_graph(decoder, h_t, graph_fts)
            (outputs if stage == Stage.OUTPUT else hint_preds)[name] = pred
        return nxt_hidden, outputs, hint_preds

    def _decode_node(
        self,
        decoder: nn.ModuleList[nn.Linear],
        t: Type,
        features: tuple[Tensor, Tensor, Tensor],
        *,
        repred: bool,
    ) -> Tensor:
        """Decode a node probe (``_decode_node_fts``)."""
        h_t, edge_fts, adj_mat = features
        if t not in _POINTERS:
            # A categorical's 2+ classes stay; every other probe's one width goes.
            return decoder[0](h_t).squeeze(-1)
        p_1 = decoder[0](h_t)
        p_2 = decoder[1](h_t)
        p_3 = decoder[2](edge_fts)
        p_e = p_2[..., None, :] + p_3
        p_m = torch.maximum(p_1[..., None, :], p_e.permute(0, 2, 1, 3))
        preds = decoder[3](p_m).squeeze(-1)
        if self.processor.inf_bias:
            per_batch_min = preds.amin(dim=tuple(range(1, preds.dim())), keepdim=True)
            preds = torch.where(
                adj_mat > 0.5,
                preds,
                torch.minimum(torch.tensor(-1.0), per_batch_min - 1.0),
            )
        if t == Type.PERMUTATION_POINTER:
            noise = None if repred else torch.rand(preds.shape)
            preds = log_sinkhorn(
                preds,
                steps=SINKHORN_DECODER_STEPS,
                temperature=SINKHORN_TEMPERATURE,
                noise=noise,
            )
        return preds

    def _decode_edge(
        self,
        decoder: nn.ModuleList[nn.Linear],
        t: Type,
        features: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        """Decode an edge probe (``_decode_edge_fts``)."""
        h_t, edge_fts, adj_mat = features
        pred = (
            decoder[0](h_t)[..., None, :]
            + decoder[1](h_t)[..., None, :, :]
            + decoder[2](edge_fts)
        )
        if t == Type.POINTER:
            p_m = torch.maximum(pred[..., None, :], decoder[3](h_t)[:, None, None])
            preds = decoder[4](p_m).squeeze(-1)
        else:
            preds = pred.squeeze(-1)
        if self.processor.inf_bias_edge and t in (Type.MASK, Type.MASK_ONE):
            per_batch_min = preds.amin(dim=tuple(range(1, preds.dim())), keepdim=True)
            preds = torch.where(
                adj_mat > 0.5,
                preds,
                torch.minimum(torch.tensor(-1.0), per_batch_min - 1.0),
            )
        return preds


def postprocess(
    spec: Spec,
    preds: Mapping[str, Tensor],
    *,
    steps: int,
    hard: bool = False,
) -> dict[str, Probe]:
    """Turn decoder logits into probes, soft or hard (``decoders.postprocess``).

    Args:
      spec: The task's spec.
      preds: Each probe's logits.
      steps: Sinkhorn steps of a permutation pointer.
      hard: Argmax and threshold, as scoring does; otherwise softmax and
        sigmoid, as hints are fed back, pointers becoming soft pointers.

    Returns:
      probes: Each probe, postprocessed.

    """
    result: dict[str, Probe] = {}
    for name, logits in preds.items():
        _, loc, t = spec[name]
        new_t, data = t, logits
        if t == Type.MASK:
            data = (logits > 0.0).to(logits.dtype) if hard else torch.sigmoid(logits)
        elif t in (Type.MASK_ONE, Type.CATEGORICAL):
            data = (
                one_hot(logits.argmax(-1), logits.shape[-1])
                if hard
                else torch.softmax(logits, dim=-1)
            )
        elif t == Type.POINTER:
            if hard:
                data = logits.argmax(-1).to(logits.dtype)
            else:
                data, new_t = torch.softmax(logits, dim=-1), Type.SOFT_POINTER
        elif t == Type.PERMUTATION_POINTER:
            # Only outputs are permutations, so only ever hardened.
            soft = torch.exp(
                log_sinkhorn(logits, steps=steps, temperature=SINKHORN_TEMPERATURE),
            )
            data = one_hot(soft.argmax(-1), soft.shape[-1])
        result[name] = Probe(name=name, location=loc, type_=new_t, data=data)
    return result


def _decoder(
    loc: Location,
    t: Type,
    widths: tuple[int, int],
    width: int,
) -> nn.ModuleList[nn.Linear]:
    """Build a probe's decoder layers (``construct_decoders``)."""
    h, e = widths
    if loc == Location.NODE:
        sizes = [h, h, h, 1] if t in _POINTERS else [width]
        ins = [3 * h, 3 * h, e, h] if t in _POINTERS else [3 * h]
    elif loc == Location.EDGE:
        sizes = [h, h, h, h, 1] if t == Type.POINTER else [width] * 3
        ins = [3 * h, 3 * h, e, 3 * h, h] if t == Type.POINTER else [3 * h, 3 * h, e]
    else:
        sizes, ins = [width] * 2, [3 * h, h]
    return nn.ModuleList([haiku_linear(i, o) for i, o in zip(ins, sizes, strict=True)])


def _decoder_cost(
    linear: Callable[..., Cost],
    probe: tuple[Location, Type],
    widths: tuple[int, int, int],
    geometry: tuple[Mapping[Location, int], int],
    *,
    edges_grad: bool,
    graph_grad: bool,
) -> Cost:
    """Cost one probe's decoder, as :func:`_decoder` builds it and ``_one_step`` runs it."""
    loc, t = probe
    h, e, width = widths
    rows, nb_nodes = geometry
    nodes, edges = rows[Location.NODE], rows[Location.EDGE]
    if loc == Location.NODE and t in _POINTERS:
        return (
            linear(3 * h, h, nodes, grad=True).tile(2, copies=2)
            + linear(e, h, edges, grad=edges_grad)
            + linear(h, 1, edges, grad=True)
        )
    if loc == Location.NODE:
        return linear(3 * h, width, nodes, grad=True)
    if loc == Location.EDGE and t == Type.POINTER:
        return (
            linear(3 * h, h, nodes, grad=True).tile(3, copies=3)
            + linear(e, h, edges, grad=edges_grad)
            + linear(h, 1, edges * nb_nodes, grad=True)
        )
    if loc == Location.EDGE:
        return linear(3 * h, width, nodes, grad=True).tile(2, copies=2) + linear(
            e,
            width,
            edges,
            grad=edges_grad,
        )
    return linear(3 * h, width, rows[Location.GRAPH], grad=True) + linear(
        h,
        width,
        rows[Location.GRAPH],
        grad=graph_grad,
    )


def _dimensions(inputs: tuple[Probe, ...]) -> tuple[int, int]:
    """Return ``(batch_size, nb_nodes)`` from the first node or edge input."""
    first = next(p for p in inputs if p.location in (Location.NODE, Location.EDGE))
    return first.data.shape[0], first.data.shape[1]


def _not_done(lengths: Tensor, i: int, tensor: Tensor) -> Tensor:
    """``lengths > i + 1`` as ``tensor``'s dtype, with trailing axes to broadcast against it."""
    is_not_done = (lengths > i + 1).to(tensor.dtype)
    return is_not_done.reshape(is_not_done.shape + (1,) * (tensor.dim() - 1))


def _preprocess(dp: Probe, nb_nodes: int) -> Probe:
    """Expand a pointer to its one-hot; cast the rest to float32 (``encoders.preprocess``)."""
    if dp.type_ == Type.POINTER:
        return replace(dp, data=one_hot(dp.data, nb_nodes))
    new_t = Type.POINTER if dp.type_ == Type.SOFT_POINTER else dp.type_
    return replace(dp, type_=new_t, data=dp.data.to(torch.float32))


def _accum_adj_mat(dp: Probe, adj_mat: Tensor) -> Tensor:
    """Add a pointer's or an edge mask's links to the adjacency (``accum_adj_mat``)."""
    if dp.location == Location.NODE and dp.type_ in _POINTERS:
        adj_mat = adj_mat + ((dp.data + dp.data.transpose(1, 2)) > 0.5)
    elif dp.location == Location.EDGE and dp.type_ == Type.MASK:
        adj_mat = adj_mat + ((dp.data + dp.data.transpose(1, 2)) > 0.0)
    return (adj_mat > 0.0).to(torch.float32)


def _encode(encoders: nn.ModuleList[nn.Linear], dp: Probe) -> Tensor:
    """Encode a probe; a categorical's last axis is its classes (``_encode_inputs``)."""
    return encoders[0](dp.data if dp.type_ == Type.CATEGORICAL else dp.data[..., None])


def _accum_edge_fts(
    encoders: nn.ModuleList[nn.Linear],
    dp: Probe,
    edge_fts: Tensor,
) -> Tensor:
    """Add a node pointer's or an edge probe's encoding (``accum_edge_fts``)."""
    if dp.location == Location.NODE and dp.type_ in _POINTERS:
        return edge_fts + _encode(encoders, dp)
    if dp.location == Location.EDGE:
        encoding = _encode(encoders, dp)
        if dp.type_ == Type.POINTER:
            encoding_2 = encoders[1](dp.data[..., None])
            return edge_fts + (encoding.mean(dim=1) + encoding_2.mean(dim=2))
        return edge_fts + encoding
    return edge_fts


def _accum_node_fts(
    encoders: nn.ModuleList[nn.Linear],
    dp: Probe,
    node_fts: Tensor,
) -> Tensor:
    """Add a node probe's or a graph pointer's encoding (``accum_node_fts``)."""
    if dp.location == Location.NODE and dp.type_ not in _POINTERS:
        return node_fts + _encode(encoders, dp)
    return node_fts


def _accum_graph_fts(
    encoders: nn.ModuleList[nn.Linear],
    dp: Probe,
    graph_fts: Tensor,
) -> Tensor:
    """Add a graph probe's encoding (``accum_graph_fts``)."""
    if dp.location == Location.GRAPH:
        return graph_fts + _encode(encoders, dp)
    return graph_fts


def _decode_graph(
    decoder: nn.ModuleList[nn.Linear],
    h_t: Tensor,
    graph_fts: Tensor,
) -> Tensor:
    """Decode a graph probe (``_decode_graph_fts``); a categorical's 2+ classes stay."""
    gr_emb = h_t.amax(dim=-2)
    return (decoder[0](gr_emb) + decoder[1](graph_fts)).squeeze(-1)
