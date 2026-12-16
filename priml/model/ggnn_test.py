"""Check the gated graph network against a per-edge loop reference and torch cost."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Final, cast

import re

from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.model.ggnn import GGNN, GraphBatch, RecurrentCell, count_edge_types
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import assert_forward_placed, fake_accelerator
from priml.testing.golden import assert_tensor_golden, rng_fingerprint


_CWD: Final[Path] = Path(__file__).resolve().parent
HIDDEN: Final = 5
INPUT: Final = 3
EDGE_TYPES: Final = 4


def tiny_graph() -> GGNN.Config:
    config = GGNN.Config()
    config.channels_hidden = HIDDEN
    config.num_layers = 2
    config.num_edge_types = EDGE_TYPES
    return config


def topology() -> GraphBatch:
    """Three disconnected graphs with ordered directed edges of every type."""
    edge_type = torch.arange(10).remainder(EDGE_TYPES)
    return GraphBatch(
        source=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 5]),
        destination=torch.tensor([1, 0, 3, 4, 2, 6, 7, 8, 5, 7]),
        edge_type=edge_type,
        node_counts=torch.tensor([2, 3, 4]),
        edge_type_counts=count_edge_types(edge_type),
    )


def retyped(graph: GraphBatch, edge_type: Tensor) -> GraphBatch:
    """Replace the edge types and their host counts together."""
    return replace(
        graph,
        edge_type=edge_type,
        edge_type_counts=count_edge_types(edge_type),
    )


def features() -> Tensor:
    return torch.arange(9 * INPUT, dtype=torch.float32).reshape(9, INPUT) / 27


def reference(model: GGNN, graph: GraphBatch, values: Tensor) -> Tensor:
    """Run the recurrence one edge at a time, in the order the edges are given."""
    state = torch.cat([values, values.new_zeros(len(values), HIDDEN - INPUT)], dim=-1)
    for _ in range(model.config.num_layers):
        aggregate = torch.zeros_like(state)
        for source, destination, kind in zip(
            cast(Sequence[int], graph.source.tolist()),
            cast(Sequence[int], graph.destination.tolist()),
            cast(Sequence[int], graph.edge_type.tolist()),
            strict=True,
        ):
            aggregate[destination] += model.linears[kind](state[source])
        state = model.gru(aggregate, state)
    return state


def test_defaults_size_every_child_from_one_hidden_width() -> None:
    config = GGNN.Config().finalize()
    assert (config.channels_hidden, config.num_layers, config.num_edge_types) == (
        128,
        4,
        1,
    )
    assert config.init_edge is None
    assert config.edge.channels_in == config.edge.channels_out == 128
    assert config.cell.channels_in == config.cell.channels_out == 128
    assert config.edge.bias
    assert config.cell.bias


def test_forward_matches_a_per_edge_reference_for_every_edge_layout() -> None:
    torch.manual_seed(0)
    model = tiny_graph().make()
    model.eval()
    empty = torch.zeros(0, dtype=torch.long)
    for graph in (
        topology(),
        retyped(topology(), topology().edge_type.remainder(3)),
        replace(retyped(topology(), empty), source=empty, destination=empty),
    ):
        assert torch.allclose(
            model(graph, features()),
            reference(model, graph, features()),
            atol=1e-6,
        )


def test_forward_carries_gradients_to_every_parameter() -> None:
    model = tiny_graph().make()
    model(topology(), features()).square().sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_forward_zero_pads_narrow_features_to_the_hidden_width() -> None:
    model = tiny_graph().make()
    wide = torch.cat([features(), torch.zeros(9, HIDDEN - INPUT)], dim=-1)
    assert torch.equal(model(topology(), features()), model(topology(), wide))


def test_state_dict_layout_is_stable() -> None:
    names = list(tiny_graph().make().state_dict())
    assert names[:2] == ["linears.0.weight", "linears.0.bias"]
    assert {re.sub(r"\.\d+\.", ".N.", name) for name in names} == {
        "linears.N.weight",
        "linears.N.bias",
        "gru.weight_ih",
        "gru.weight_hh",
        "gru.bias_ih",
        "gru.bias_hh",
    }
    assert len(names) == 2 * EDGE_TYPES + 4


def test_a_second_edge_initializer_redraws_weights_and_zeroes_biases() -> None:
    config = tiny_graph()
    config.init_edge = partial(nn.init.normal_, std=3.0)
    torch.manual_seed(0)
    model = config.make()
    first = [linear.weight.clone() for linear in model.linears]
    assert all(1.0 < weight.std() < 6.0 for weight in first)
    state: dict[str, Tensor] = dict(model.state_dict())
    assert all(
        state[f"linears.{index}.bias"].count_nonzero() == 0
        for index in range(EDGE_TYPES)
    )
    torch.manual_seed(0)
    model.reset_parameters()
    assert all(
        not torch.equal(before, linear.weight)
        for before, linear in zip(first, model.linears, strict=True)
    )
    plain = tiny_graph().make()
    assert all(0.0 < linear.weight.std() < 1.0 for linear in plain.linears)


def test_a_second_edge_initializer_zeroes_a_bias_its_own_draw_left_nonzero() -> None:
    config = tiny_graph()
    config.edge.init_bias = None
    drawn: dict[str, Tensor] = dict(config.make().state_dict())
    config.init_edge = partial(nn.init.normal_, std=3.0)
    zeroed: dict[str, Tensor] = dict(config.make().state_dict())
    for index in range(EDGE_TYPES):
        assert drawn[f"linears.{index}.bias"].count_nonzero() > 0
        assert zeroed[f"linears.{index}.bias"].count_nonzero() == 0


def test_construction_builds_the_children_then_resets_the_cell_and_edge_maps() -> None:
    config = tiny_graph().finalize()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        model = config.make()
        torch.manual_seed(2)
        linears = [config.edge.make() for _ in range(EDGE_TYPES)]
        cell = config.cell.make()
        cell.reset_parameters()
        for linear in linears:
            linear.reset_parameters()
    expected = {
        **{
            f"linears.{index}.{name}": value
            for index, linear in enumerate(linears)
            for name, value in linear.state_dict().items()
        },
        **{f"gru.{name}": value for name, value in cell.state_dict().items()},
    }
    assert all(
        torch.equal(expected[name], value) for name, value in model.state_dict().items()
    )


def test_initialization_draws_match_the_recorded_state_and_generator_position() -> None:
    config = tiny_graph()
    config.init_edge = partial(nn.init.xavier_normal_, gain=2**0.5)
    with host_agnostic_numerics():
        torch.manual_seed(0)
        model = config.make()
        state: dict[str, Tensor] = dict(model.state_dict())
        record = {**state, "rng": rng_fingerprint()}
    assert_tensor_golden(_CWD / "testdata" / "ggnn_init.pt", record)


def test_pooling_averages_each_graph_and_returns_zero_for_an_empty_one() -> None:
    # A one-node graph divides by exactly one, so its pool is its node state.
    graph = replace(topology(), node_counts=torch.tensor([0, 2, 3, 4]))
    values = torch.arange(9 * 4, dtype=torch.float32).reshape(9, 4)
    pooled = graph.average(values)
    assert pooled.shape == (4, 4)
    assert pooled[0].count_nonzero() == 0
    assert torch.equal(pooled[1], values[:2].mean(0))
    assert torch.equal(pooled[2], values[2:5].mean(0))
    assert torch.equal(pooled[3], values[5:].mean(0))
    single = replace(topology(), node_counts=torch.tensor([1, 8]))
    assert torch.equal(single.average(values)[0], values[0])
    stacked = graph.average(torch.ones(9, 5, 2))
    assert stacked.shape == (4, 5, 2)
    assert torch.equal(stacked[3], torch.ones(5, 2))


def test_pooling_rounds_counts_in_the_feature_dtype() -> None:
    graph = replace(topology(), node_counts=torch.tensor([257, 2, 3]))
    # BF16 first loses integer resolution at 257, so the count is cast before dividing.
    values = torch.zeros(257 + 2 + 3, 4, dtype=torch.bfloat16)
    values[[0, 257, 257 + 2]] = 1
    expected = torch.tensor(
        [[1 / 256] * 4, [1 / 2] * 4, [1 / 3] * 4],
        dtype=torch.bfloat16,
    )
    assert torch.equal(graph.average(values), expected)


def test_pooling_reads_no_device_values() -> None:
    """Sizing the node-to-graph index from the counts would sync the device."""
    graph, values = topology(), features()
    with fake_accelerator("GraphBatch.average") as device:
        graph = replace(graph, node_counts=graph.node_counts.to(device))
        pooled = graph.average(values.to(device))
    assert pooled.device.type == device.type
    assert pooled.shape == (3, INPUT)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("input_requires_grad", [False, True])
@pytest.mark.parametrize("state_requires_grad", [False, True])
def test_cell_traces_and_places_its_forward(
    bias: bool,
    input_requires_grad: bool,
    state_requires_grad: bool,
) -> None:
    config = RecurrentCell.Config()
    config.channels_in = 5
    config.channels_out = 7
    config.bias = bias
    inputs = (
        torch.randn(6, 5, requires_grad=input_requires_grad),
        torch.randn(6, 7, requires_grad=state_requires_grad),
    )
    module = config.make()
    assert cost(config, *inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


@pytest.mark.parametrize(
    ("edge_counts", "steps"),
    [((2, 3, 4, 5), 2), ((2, 3, 0, 0), 2), ((0, 0, 0, 0), 2), ((2, 3, 4, 5), 0)],
)
def test_message_forward_traces_and_places_up_to_its_edge_grouping(
    edge_counts: tuple[int, ...],
    steps: int,
) -> None:
    config = tiny_graph()
    config.num_layers = steps
    source = torch.arange(sum(edge_counts)).remainder(6)
    graph = GraphBatch(
        source=source,
        destination=(source + 1).remainder(6),
        edge_type=torch.repeat_interleave(torch.arange(4), torch.tensor(edge_counts)),
        node_counts=torch.tensor([2, 4]),
        edge_type_counts=edge_counts,
    )
    values = torch.randn(6, 5, requires_grad=True)
    module = config.make()
    traced = cost(config, keywords={"topology": graph, "features": values})
    assert traced.params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(
        module,
        (values, graph.source, graph.destination, graph.edge_type, graph.node_counts),
        lambda module, moved: cast(Tensor, module(_moved(graph, moved[1:]), moved[0])),
    )


def test_edge_type_counts_count_every_type_through_the_largest_present() -> None:
    assert count_edge_types(torch.tensor([3, 1, 1, 3, 3])) == (0, 2, 0, 3)
    assert count_edge_types(torch.zeros(0, dtype=torch.long)) == ()


def _moved(graph: GraphBatch, tensors: tuple[Tensor, ...]) -> GraphBatch:
    """Rebuild ``graph`` around its tensors after a move, keeping the host counts."""
    source, destination, edge_type, node_counts = tensors
    return replace(
        graph,
        source=source,
        destination=destination,
        edge_type=edge_type,
        node_counts=node_counts,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
