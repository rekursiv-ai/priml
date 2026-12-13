"""Tests for the CLRS layers, and the bit-for-bit lock on exp000's initialization."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast

from torch import Tensor, nn

import numpy as np
import pytest
import torch

from priml.baselines.clrs import experiments
from priml.baselines.clrs.model import (
    BIG_NUMBER,
    Pgn,
    Processor,
    _triplet_msgs,
    full_adjacency,
    given_adjacency,
    haiku_linear,
    linear_cost,
    log_sinkhorn,
    one_hot,
    probe,
)
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.specs import Location, Type
from priml.cost import Cost, cost, elementwise_cost, reduction_cost
from priml.math.probability import weyl_rand, weyl_randn
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.cost import assert_cost_matches_torch
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


if TYPE_CHECKING:
    from collections.abc import Callable


_CWD: Final[Path] = Path(__file__).resolve().parent


def _initialized(*, nudge: bool = False) -> dict[str, Tensor]:
    """exp000's network at smoke size, initialized from a fixed seed."""
    with host_agnostic_numerics():
        torch.manual_seed(0)
        net = experiments.exp_smoke().copy_tree().finalize().step.model.make()
        state: dict[str, Tensor] = {
            n: p.detach().clone() for n, p in net.named_parameters()
        }
    # Outside the float64 upcast, so the step is one float32 ULP.
    if nudge:
        first = next(iter(state))
        flat = state[first].view(-1)
        flat[0] = torch.nextafter(flat[0], torch.tensor(float("inf")))
    return state


def test_initialization_matches_the_golden() -> None:
    assert_tensor_golden(_CWD / "testdata" / "model.pt", _initialized())


def test_the_initialization_golden_detects_a_weight_one_ulp_off() -> None:
    with expect_golden_mismatch("mismatches"):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", _initialized(nudge=True))


@pytest.mark.parametrize(("stddev", "scale"), [(None, 0.25), (0.5, 0.5)])
def test_haiku_linear_draws_truncated_normal_weights_at_the_recipes_scale(
    stddev: float | None,
    scale: float,
) -> None:
    torch.manual_seed(0)
    linear = haiku_linear(16, 300, stddev=stddev, bias=-3.0)
    weight = linear.weight
    assert weight.shape == (300, 16)
    # Truncated at two scales either side; a truncated normal's sd is 0.88 scale.
    assert bool(weight.abs().le(2 * scale).all())
    assert bool(weight.abs().gt(1.9 * scale).any())
    assert abs(weight.std().item() / scale - 0.88) < 0.02
    assert linear.bias is not None
    assert torch.equal(linear.bias, torch.full((300,), -3.0))


def test_probe_keeps_integers_and_casts_floats_to_the_default_dtype() -> None:
    point = DataPoint(
        name="pi",
        location=Location.NODE,
        type_=Type.POINTER,
        data=np.arange(6, dtype=np.int64).reshape(2, 3)[:, ::-1],
    )
    converted = probe(point)
    assert (converted.name, converted.location, converted.type_) == (
        "pi",
        Location.NODE,
        Type.POINTER,
    )
    assert torch.equal(converted.data, torch.tensor([[2, 1, 0], [5, 4, 3]]))
    floats = probe(
        DataPoint(
            name="x",
            location=Location.NODE,
            type_=Type.SCALAR,
            data=np.ones((2, 3)),
        ),
    )
    assert floats.data.dtype == torch.float32


def test_one_hot_marks_each_class_as_floats() -> None:
    # Four classes, none of them index 3: the width comes from num_classes.
    hot = one_hot(torch.tensor([[2.0, 0.0], [1.0, 2.0]]), 4)
    assert hot.dtype == torch.float32
    assert torch.equal(
        hot,
        torch.tensor(
            [
                [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            ],
        ),
    )


def test_log_sinkhorn_without_steps_scales_and_masks_the_diagonal() -> None:
    x = weyl_randn(2, 3, 3)
    result = log_sinkhorn(x, steps=0, temperature=0.5)
    assert torch.equal(result, x / 0.5 - 1e6 * torch.eye(3))


def test_log_sinkhorn_adds_gumbel_noise_from_its_uniforms() -> None:
    # Uniforms 0 and 1 meet both epsilons: log(0 + 1e-12) and log(-log(1) + 1e-12).
    noise = torch.tensor([[[0.0, 1.0, 0.5], [0.25, 0.0, 1.0], [0.75, 0.5, 0.0]]])
    x = torch.zeros(1, 3, 3)
    result = log_sinkhorn(x, steps=0, temperature=1.0, noise=noise)
    gumbel = -torch.log(-torch.log(noise + 1e-12) + 1e-12)
    assert torch.equal(result, gumbel - 1e6 * torch.eye(3))
    assert bool(result.isfinite().all())


def test_log_sinkhorn_masks_the_diagonal_on_the_logits_device_and_batch_axes() -> None:
    # Leading axes of 2 and 4 over square 3 x 3 logits (log_sinkhorn: [..., N, N]).
    x = weyl_randn(2, 4, 3, 3)
    assert torch.equal(
        log_sinkhorn(x, steps=0, temperature=1.0),
        x - 1e6 * torch.eye(3),
    )
    # The mask is made where the logits live, not on the default device.
    on_meta = log_sinkhorn(x.to("meta"), steps=1, temperature=1.0)
    assert on_meta.device.type == "meta"


def test_log_sinkhorn_normalizes_rows_first() -> None:
    x = weyl_randn(2, 3, 3)
    once = log_sinkhorn(x, steps=1, temperature=1.0)
    masked = x - 1e6 * torch.eye(3)
    rows = torch.log_softmax(masked, dim=-1)
    assert torch.equal(once, torch.log_softmax(rows, dim=-2))


def test_triplet_messages_place_each_term_on_its_axes() -> None:
    node, edge, graph, _ = _features()
    layers: torch.nn.ModuleList[torch.nn.Linear] = torch.nn.ModuleList(
        [haiku_linear(4, 5) for _ in range(7)],
    )
    initial = [layer.weight.detach().clone() for layer in layers]
    expanded: list[Callable[[Tensor], Tensor]] = [
        lambda t: t[:, :, None, None],
        lambda t: t[:, None, :, None],
        lambda t: t[:, None, None, :],
        lambda t: t[:, :, :, None],
        lambda t: t[:, :, None, :],
        lambda t: t[:, None, :, :],
        lambda t: t[:, None, None, None],
    ]
    inputs = [node, node, node, edge, edge, edge, graph]
    for k, (expand, x) in enumerate(zip(expanded, inputs, strict=True)):
        # Only layer k is nonzero, so the messages are its term, broadcast.
        with torch.no_grad():
            for j, layer in enumerate(layers):
                layer.weight.copy_(initial[j] * float(j == k))
                nn.init.zeros_(cast(nn.Parameter, layer.bias))
        # Three node axes: _triplet_msgs crosses every (i, j, k) node triple.
        term = expand(layers[k](x)).expand(2, 3, 3, 3, 5)
        assert torch.equal(_triplet_msgs(layers, node, edge, graph), term)


@pytest.mark.parametrize("noise", [None, weyl_rand(2, 3, 3)])
def test_log_sinkhorn_is_doubly_stochastic_off_the_diagonal(
    noise: Tensor | None,
) -> None:
    result = log_sinkhorn(weyl_randn(2, 3, 3), steps=100, temperature=1.0, noise=noise)
    probabilities = result.exp()
    ones = torch.ones(2, 3)
    torch.testing.assert_close(probabilities.sum(-1), ones)
    torch.testing.assert_close(probabilities.sum(-2), ones)
    assert bool(probabilities.diagonal(dim1=-2, dim2=-1).lt(1e-6).all())


def test_noise_changes_log_sinkhorn() -> None:
    x = weyl_randn(2, 3, 3)
    plain = log_sinkhorn(x, steps=1, temperature=0.1)
    noisy = log_sinkhorn(x, steps=1, temperature=0.1, noise=weyl_rand(2, 3, 3))
    assert not torch.equal(plain, noisy)


def test_processor_defaults_mask_nothing() -> None:
    assert (Processor.inf_bias, Processor.inf_bias_edge, Processor.edge_channels) == (
        False,
        False,
        0,
    )


def test_adjacencies() -> None:
    # Two graphs of three nodes: an adjacency is nodes x nodes (Pgn.forward).
    adj = (weyl_randn(2, 3, 3) > 0).to(torch.float32)
    assert bool(adj.eq(0).any())
    # Nodes x nodes again: full_adjacency connects every ordered pair.
    assert torch.equal(full_adjacency(adj), torch.ones(2, 3, 3))
    assert given_adjacency(adj) is adj


def _pgn(**fields: object) -> Pgn:
    config = Pgn.Config()
    config.channels = 4
    config.update(SimpleNamespace(**fields))
    return config.make()


def _features() -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return node ``[2, 3, 4]``, edge ``[2, 3, 3, 4]``, graph ``[2, 4]``, hidden ``[2, 3, 4]``."""
    return (
        weyl_randn(2, 3, 4, salt=1),
        weyl_randn(2, 3, 3, 4, salt=2),
        weyl_randn(2, 4, salt=3),
        weyl_randn(2, 3, 4, salt=4),
    )


def test_triplet_gmpnn_returns_hidden_and_edge_messages() -> None:
    pgn = _pgn(nb_triplet_fts=5)
    node, edge, graph, hidden = _features()
    # Nodes x nodes: Pgn.forward's adjacency.
    out, triplets = pgn(node, edge, graph, torch.zeros(2, 3, 3), hidden)
    assert out.shape == (2, 3, 4)
    assert triplets is not None
    assert triplets.shape == (2, 3, 3, 4)
    assert pgn.edge_channels == 4
    assert not pgn.inf_bias


def test_plain_mpnn_has_no_triplets_norm_or_gate() -> None:
    pgn = _pgn(nb_triplet_fts=0, use_ln=False, gated=False, masked=True)
    assert (pgn.triplets, pgn.o3, pgn.ln, pgn.gates) == (None, None, None, None)
    assert pgn.edge_channels == 0
    assert pgn.inf_bias
    assert pgn.inf_bias_edge
    node, edge, graph, hidden = _features()
    # Nodes x nodes: Pgn.forward's adjacency.
    out, triplets = pgn(node, edge, graph, torch.zeros(2, 3, 3), hidden)
    assert triplets is None
    expected = torch.relu(
        pgn.o1(torch.cat([node, hidden], -1))
        + pgn.o2(
            pgn.mlp[1](
                torch.relu(
                    pgn.mlp[0](
                        torch.relu(
                            pgn.m_1(torch.cat([node, hidden], -1))[:, None]
                            + pgn.m_2(torch.cat([node, hidden], -1))[:, :, None]
                            + pgn.m_e(edge)
                            + pgn.m_g(graph)[:, None, None],
                        ),
                    ),
                ),
            ).amax(1),
        ),
    )
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    ("fields", "graph_grad", "triplet_grad"),
    [
        ({"nb_triplet_fts": 5}, True, True),
        ({"nb_triplet_fts": 5}, False, True),
        ({"nb_triplet_fts": 5}, True, False),
        ({"nb_triplet_fts": 0, "use_ln": False, "gated": False}, True, True),
    ],
)
def test_pgn_cost_matches_torch(
    fields: dict[str, object],
    *,
    graph_grad: bool,
    triplet_grad: bool,
) -> None:
    config = Pgn.Config()
    config.channels = 4
    config.update(SimpleNamespace(**fields))

    def build_input() -> tuple[Tensor, ...]:
        node, edge, graph, hidden = _features()
        # Nodes x nodes: Pgn.forward's adjacency.
        adj = torch.ones(2, 3, 3)
        for x in (node, edge, hidden):
            x.requires_grad_(True)
        graph.requires_grad_(graph_grad)
        return node, edge, graph, adj, hidden

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        out, triplets = cast(Pgn, module)(*inputs)
        if triplets is None or not triplet_grad:
            return out.sum()
        return out.sum() + triplets.sum()

    analytical = assert_cost_matches_torch(
        config,
        build_input=build_input,
        run=run,
        batch_size=2,
        nb_nodes=3,
        edge_grad=True,
        graph_grad=graph_grad,
        triplet_grad=triplet_grad,
        dtype=None,
    )
    assert analytical["flops", "elementwise"].sum() > 0


@pytest.mark.parametrize(
    ("fields", "flags"),
    [
        ({"nb_triplet_fts": 5}, (True, True, True)),
        ({"nb_triplet_fts": 5}, (False, False, False)),
        ({"nb_triplet_fts": 0, "use_ln": False, "gated": False}, (True, False, True)),
    ],
)
def test_pgn_cost_is_the_sum_of_its_layers_and_maps(
    fields: dict[str, object],
    flags: tuple[bool, bool, bool],
) -> None:
    # Two graphs of three nodes, width 4, triplets of 5 (Pgn.forward's shapes).
    config = Pgn.Config()
    config.channels = 4
    config.update(SimpleNamespace(**fields))
    edge_grad, graph_grad, triplet_grad = flags
    nodes, edges, triples = 2 * 3, 2 * 3 * 3, 2 * 3 * 3 * 3

    def layer(width_in: int, width_out: int, rows: int, grad: bool = True) -> Cost:
        return linear_cost(width_in, width_out, rows, grad=grad, dtype=None)

    parts = [
        layer(8, 4, nodes).tile(3, copies=3),  # m_1, m_2, o1.
        layer(4, 4, edges, edge_grad),  # m_e.
        layer(4, 4, 2, graph_grad),  # m_g.
        layer(4, 4, edges).tile(2, copies=2),  # `mlp`.
        layer(4, 4, nodes),  # o2.
        elementwise_cost(primal=6 * 18 * 4, adjoint=4 * 18 * 4, channels=4, rows=18),
        reduction_cost(input_elements=18 * 4, output_groups=6 * 4),
    ]
    if config.nb_triplet_fts:
        layers = (
            layer(8, 5, nodes).tile(3, copies=3)
            + layer(4, 5, edges, edge_grad).tile(3, copies=3)
            + layer(4, 5, 2, graph_grad)
            + layer(5, 4, edges)
        )
        if not triplet_grad:
            layers = layers.only("primal") + Cost(
                params=layers.params,
                params_active=layers.params,
            )
        parts += [
            layers,
            elementwise_cost(
                primal=6 * triples * 5,
                adjoint=6 * triples * 5 * triplet_grad,
                channels=5,
                rows=triples,
            ),
            reduction_cost(input_elements=triples * 5, output_groups=edges * 5),
        ]
    if config.use_ln:
        parts.append(
            elementwise_cost(
                primal=8 * 6 * 4,
                adjoint=12 * 6 * 4,
                channels=4,
                params=2 * 4,
                rows=6,
            ),
        )
    if config.gated:
        parts += [
            layer(8, 4, nodes),
            layer(4, 4, nodes).tile(2, copies=2),
            elementwise_cost(primal=6 * 6 * 4, adjoint=8 * 6 * 4, channels=4, rows=6),
        ]
    priced = cost(
        config,
        batch_size=2,
        nb_nodes=3,
        edge_grad=edge_grad,
        graph_grad=graph_grad,
        triplet_grad=triplet_grad,
        dtype=None,
    )
    assert priced == sum(parts, start=Cost())


def test_pgn_cost_is_priced_at_its_dtype() -> None:
    config = Pgn.Config()
    config.channels = 4
    config.nb_triplet_fts = 5
    bus: dict[str, object] = {
        "batch_size": 2,
        "nb_nodes": 3,
        "edge_grad": False,
        "graph_grad": False,
        "triplet_grad": False,
    }
    single = cost(config, dtype=torch.float32, **bus)
    double = cost(config, dtype=torch.float64, **bus)
    # Every cell, matmul, norm, gate, and reduction alike, moves twice the bytes.
    assert double["bytes", torch.float64].sum() == 2 * single["bytes"].sum()
    assert double["bytes", torch.float32].sum() == 0
    assert double["flops", torch.float64].sum() == single["flops"].sum()


def test_given_adjacency_masks_messages_from_non_neighbours() -> None:
    pgn = _pgn(adjacency=given_adjacency, nb_triplet_fts=0, use_ln=False, gated=False)
    node, edge, graph, hidden = _features()
    # Nodes x nodes: Pgn.forward's adjacency.
    lonely = torch.zeros(2, 3, 3)
    out, _ = pgn(node, edge, graph, lonely, hidden)
    z = torch.cat([node, hidden], -1)
    expected = torch.relu(pgn.o1(z) + pgn.o2(torch.full((2, 3, 4), -BIG_NUMBER)))
    assert torch.equal(out, expected)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
