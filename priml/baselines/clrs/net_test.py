"""Tests for the CLRS network: every probe type through encoders and decoders."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, cast, override
from unittest import mock

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 -- torch's own idiom.

from priml.baselines.clrs.data import TASKS, Clrs, as_batch, processed_spec
from priml.baselines.clrs.model import Pgn, Probe, Processor, given_adjacency
from priml.baselines.clrs.net import ClrsNet, _accum_adj_mat, _decoder, postprocess
from priml.baselines.clrs.samplers import (
    build_sampler,
    process_permutations,
    process_pred_as_input,
)
from priml.baselines.clrs.specs import CATEGORIES, SPECS, Location, Spec, Stage, Type
from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import assert_forward_placed, fake_accelerator
from priml.testing.golden import (
    assert_tensor_golden_part,
    expect_golden_mismatch,
    joined,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.clrs.samplers import Feedback


_CWD: Final[Path] = Path(__file__).resolve().parent
HIDDEN: Final = 5
BATCH: Final = 2

COVER: Final = (
    "bfs",
    "bridges",
    "lcs_length",
    "heapsort",
    "floyd_warshall",
    "articulation_points",
    "binary_search",
    "dag_shortest_paths",
    "segments_intersect",
)
"""Together these use every (stage, location, type) a CLRS-30 spec holds."""


def _feedback(name: str, *, length: int = 3) -> Feedback:
    sampler = build_sampler(name, -1, seed=0, length=length, track_max_steps=False)
    feedback = sampler.next(BATCH)
    if TASKS[name].pred_as_input:
        feedback = process_pred_as_input(feedback)
    return process_permutations(feedback)


def _config(name: str, **fields: object) -> ClrsNet.Config:
    config = ClrsNet.Config()
    data = Clrs.Config()
    data.task = TASKS[name]
    config.spec = processed_spec(data)
    config.categories = CATEGORIES.get(name, {})
    config.hidden_dim = HIDDEN
    config.update(SimpleNamespace(**fields))
    return config


def _net(name: str, **fields: object) -> ClrsNet:
    torch.manual_seed(0)
    return _config(name, **fields).make()


@pytest.fixture
def inputs_only() -> ClrsNet.Config:
    """Return a node, an edge, and a graph input: a further probe moves no flag."""
    config = ClrsNet.Config()
    config.spec = MappingProxyType(
        {
            "pos": (Stage.INPUT, Location.NODE, Type.SCALAR),
            "A": (Stage.INPUT, Location.EDGE, Type.SCALAR),
            "g": (Stage.INPUT, Location.GRAPH, Type.SCALAR),
        },
    )
    config.hidden_dim = 5
    processor = Pgn.Config()
    processor.nb_triplet_fts = 0
    processor.use_ln = processor.gated = False
    config.processor = processor
    return config.finalize()


def test_the_traced_kinds_are_every_kind_a_shipped_spec_holds() -> None:
    shipped: set[tuple[str, str, str]] = set()
    for task in TASKS.values():
        data = Clrs.Config()
        data.task = task
        shipped |= {
            (str(stage), str(loc), str(t))
            for stage, loc, t in processed_spec(data).values()
        }
    assert shipped == {
        ("input", "node", "scalar"),
        ("input", "node", "mask"),
        ("input", "node", "mask_one"),
        ("input", "node", "categorical"),
        ("input", "node", "pointer"),
        ("input", "edge", "scalar"),
        ("input", "edge", "mask"),
        ("input", "graph", "scalar"),
        ("hint", "node", "scalar"),
        ("hint", "node", "mask"),
        ("hint", "node", "mask_one"),
        ("hint", "node", "categorical"),
        ("hint", "node", "pointer"),
        ("hint", "edge", "scalar"),
        ("hint", "edge", "mask"),
        ("hint", "edge", "categorical"),
        ("hint", "edge", "pointer"),
        ("hint", "graph", "scalar"),
        ("hint", "graph", "mask"),
        ("hint", "graph", "categorical"),
        ("output", "node", "mask"),
        ("output", "node", "mask_one"),
        ("output", "node", "pointer"),
        ("output", "node", "permutation_pointer"),
        ("output", "edge", "mask"),
        ("output", "edge", "categorical"),
        ("output", "edge", "pointer"),
        ("output", "graph", "mask"),
    }


def _probe_arguments(
    spec: Spec,
    device: torch.device,
) -> tuple[tuple[Probe, ...], tuple[Probe, ...], Tensor]:
    """Two graphs of three nodes; a hint holds four time steps, so three run."""
    probes: dict[Stage, list[Probe]] = {Stage.INPUT: [], Stage.HINT: []}
    for name, (stage, loc, t) in spec.items():
        if stage == Stage.OUTPUT:
            continue
        cells = {Location.NODE: (2, 3), Location.EDGE: (2, 3, 3), Location.GRAPH: (2,)}[
            loc
        ]
        shape = (4, *cells) if stage == Stage.HINT else cells
        if t == Type.CATEGORICAL:
            ones = torch.ones(shape, dtype=torch.long, device=device)
            data = F.one_hot(ones, 4).float()
        elif t == Type.MASK_ONE:
            first = torch.zeros(shape[:-1], dtype=torch.long, device=device)
            data = F.one_hot(first, shape[-1]).float()
        elif t == Type.POINTER:
            data = torch.ones(shape, device=device)
        else:
            data = torch.full(shape, 0.5, device=device)
        probes[stage].append(Probe(name=name, location=loc, type_=t, data=data))
    return (
        tuple(probes[Stage.INPUT]),
        tuple(probes[Stage.HINT]),
        torch.tensor([4, 3], device=device),
    )


def _run_probes(module: nn.Module, stand_in: Tensor) -> Tensor:
    """Run :func:`_probe_arguments` where ``stand_in`` lives; sum every prediction."""
    assert isinstance(module, ClrsNet)
    device = stand_in.device
    outputs, hint_preds = module(*_probe_arguments(module.spec, device), repred=False)
    return sum(
        (value.sum() for step in (outputs, *hint_preds) for value in step.values()),
        start=torch.zeros((), device=device),
    )


@pytest.mark.parametrize(
    "probe",
    [
        (Stage.INPUT, Location.NODE, Type.SCALAR),
        (Stage.INPUT, Location.NODE, Type.MASK),
        (Stage.INPUT, Location.NODE, Type.MASK_ONE),
        (Stage.INPUT, Location.NODE, Type.CATEGORICAL),
        (Stage.INPUT, Location.NODE, Type.POINTER),
        (Stage.INPUT, Location.EDGE, Type.SCALAR),
        (Stage.INPUT, Location.EDGE, Type.MASK),
        (Stage.INPUT, Location.GRAPH, Type.SCALAR),
        (Stage.HINT, Location.NODE, Type.SCALAR),
        (Stage.HINT, Location.NODE, Type.MASK),
        (Stage.HINT, Location.NODE, Type.MASK_ONE),
        (Stage.HINT, Location.NODE, Type.CATEGORICAL),
        (Stage.HINT, Location.NODE, Type.POINTER),
        (Stage.HINT, Location.EDGE, Type.SCALAR),
        (Stage.HINT, Location.EDGE, Type.MASK),
        (Stage.HINT, Location.EDGE, Type.CATEGORICAL),
        (Stage.HINT, Location.EDGE, Type.POINTER),
        (Stage.HINT, Location.GRAPH, Type.SCALAR),
        (Stage.HINT, Location.GRAPH, Type.MASK),
        (Stage.HINT, Location.GRAPH, Type.CATEGORICAL),
        (Stage.OUTPUT, Location.NODE, Type.MASK),
        (Stage.OUTPUT, Location.NODE, Type.MASK_ONE),
        (Stage.OUTPUT, Location.NODE, Type.POINTER),
        (Stage.OUTPUT, Location.NODE, Type.PERMUTATION_POINTER),
        (Stage.OUTPUT, Location.EDGE, Type.MASK),
        (Stage.OUTPUT, Location.EDGE, Type.CATEGORICAL),
        (Stage.OUTPUT, Location.EDGE, Type.POINTER),
        (Stage.OUTPUT, Location.GRAPH, Type.MASK),
    ],
)
@pytest.mark.parametrize("forcing", [0.0, 1.0])
def test_traces_on_meta_and_keeps_its_devices(
    inputs_only: ClrsNet.Config,
    probe: tuple[Stage, Location, Type],
    forcing: float,
) -> None:
    """``ClrsNet.forward`` reads its step count from the first hint, so one is added."""
    clock = (
        {}
        if probe[0] == Stage.HINT
        else {"t": (Stage.HINT, Location.GRAPH, Type.SCALAR)}
    )
    inputs_only.spec = MappingProxyType({**inputs_only.spec, "x": probe, **clock})
    inputs_only.categories = {"x": 4} if probe[2] == Type.CATEGORICAL else {}
    inputs_only.hint_teacher_forcing = forcing
    model = inputs_only.make()
    traced = cost(
        inputs_only,
        *_probe_arguments(inputs_only.spec, torch.device("cpu")),
        keywords={"repred": False},
    )
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, torch.zeros(()), _run_probes)


def test_traces_on_meta_with_edge_messages_read_by_a_pointer(
    inputs_only: ClrsNet.Config,
) -> None:
    """A triplet processor's edge messages reach the pointer's decoder."""
    inputs_only.spec = MappingProxyType(
        {**inputs_only.spec, "x": (Stage.HINT, Location.NODE, Type.POINTER)},
    )
    assert isinstance(inputs_only.processor, Pgn.Config)
    inputs_only.processor.nb_triplet_fts = 2
    model = inputs_only.make()
    traced = cost(
        inputs_only,
        *_probe_arguments(inputs_only.spec, torch.device("cpu")),
        keywords={"repred": False},
    )
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, torch.zeros(()), _run_probes)


def _run(
    net: ClrsNet,
    feedback: Feedback,
    *,
    repred: bool,
) -> tuple[dict[str, Tensor], list[dict[str, Tensor]]]:
    batch = as_batch(feedback)
    return net(batch["inputs"], batch["hints"], batch["lengths"], repred=repred)


def test_the_cover_set_holds_every_probe_kind() -> None:
    def kinds(names: tuple[str, ...] | list[str]) -> set[tuple[Stage, Location, Type]]:
        found: set[tuple[Stage, Location, Type]] = set()
        for name in names:
            data = Clrs.Config()
            data.task = TASKS[name]
            found |= set(processed_spec(data).values())
        return found

    assert kinds(COVER) == kinds(list(SPECS))


@pytest.mark.parametrize("name", COVER)
@pytest.mark.parametrize("repred", [False, True])
def test_every_output_and_hint_is_decoded(name: str, *, repred: bool) -> None:
    net = _net(name)
    feedback = _feedback(name)
    outputs, hint_preds = _run(net, feedback, repred=repred)
    assert set(outputs) == {p.name for p in feedback.outputs}
    for point in feedback.outputs:
        # A pointer's logits add a target axis; every other output's match its data.
        nodes = point.data.shape[-1]
        expected = (
            (*point.data.shape, nodes)
            if point.type_ == Type.POINTER
            else point.data.shape
        )
        assert outputs[point.name].shape == expected, point.name
    steps = feedback.features.hints[0].data.shape[0]
    assert len(hint_preds) == max(1, steps - 1)
    assert set(hint_preds[0]) == {h.name for h in feedback.features.hints}


def _decoded(net: ClrsNet, feedback: Feedback, *, repred: bool) -> dict[str, Tensor]:
    """Record the outputs and the last step's hints; earlier hints feed both."""
    with host_agnostic_numerics():
        torch.manual_seed(1)
        outputs, hint_preds = _run(net, feedback, repred=repred)
    return {
        "outputs": joined(outputs[k].float() for k in sorted(outputs)),
        "hints": joined(hint_preds[-1][k].float() for k in sorted(hint_preds[-1])),
    }


# Masked: messages only along the adjacency the probes give, and decoded pointers and
# edge masks pushed below every logit off it.
def _training_net(name: str, *, masked: bool = False) -> ClrsNet:
    """Dropout and half teacher forcing, so a training forward draws both."""
    processor = Pgn.Config()
    if masked:
        processor.masked = True
        processor.adjacency = given_adjacency
    with host_agnostic_numerics():
        return _net(name, dropout=0.5, hint_teacher_forcing=0.5, processor=processor)


@pytest.mark.parametrize("name", COVER)
@pytest.mark.parametrize("mode", ["train", "eval", "masked"])
def test_forwards_match_the_golden(name: str, mode: str) -> None:
    prefix = f"{name}/{mode}/"
    net = _training_net(name, masked=mode == "masked")
    record = _decoded(net, _feedback(name), repred=mode == "eval")
    assert_tensor_golden_part(
        _CWD / "testdata" / "net.pt",
        prefix,
        {prefix + key: value for key, value in record.items()},
    )


def test_the_forward_golden_detects_a_changed_processor_weight() -> None:
    net = _training_net("bfs")
    with torch.no_grad():
        next(net.processor.parameters()).view(-1)[0] += 1e-3
    record = _decoded(net, _feedback("bfs"), repred=True)
    with expect_golden_mismatch("bfs/eval/outputs"):
        assert_tensor_golden_part(
            _CWD / "testdata" / "net.pt",
            "bfs/eval/",
            {"bfs/eval/" + key: value for key, value in record.items()},
        )


def _hint_free_outputs(net: ClrsNet, feedback: Feedback) -> dict[str, Tensor]:
    """Run ``net`` with every hint decoder scrambled; outputs change iff decoded hints are fed back."""
    with torch.no_grad():
        for name, decoder in net.decoder_layers.items():
            if net.spec[name][0] == Stage.HINT:
                for layer in decoder:
                    layer.weight.mul_(-3.0)
    outputs, _ = _run(net, feedback, repred=False)
    return outputs


def test_full_teacher_forcing_feeds_back_only_true_hints() -> None:
    feedback = _feedback("bfs", length=4)
    forced = _run(_net("bfs", hint_teacher_forcing=1.0), feedback, repred=False)[0]
    scrambled = _hint_free_outputs(_net("bfs", hint_teacher_forcing=1.0), feedback)
    for name, value in forced.items():
        assert torch.equal(value, scrambled[name])
    # Full forcing flips no coin: torch's generator is where it started.
    net = _net("bfs", hint_teacher_forcing=1.0)
    torch.manual_seed(5)
    _run(net, feedback, repred=False)
    after = torch.rand(2)
    torch.manual_seed(5)
    assert torch.equal(after, torch.rand(2))
    unforced = _run(_net("bfs"), feedback, repred=False)[0]
    assert not torch.equal(
        unforced["pi"],
        _hint_free_outputs(_net("bfs"), feedback)["pi"],
    )


def test_partial_teacher_forcing_picks_each_example_whole() -> None:
    feedback = _feedback("bfs", length=4)
    assert feedback.features.hints[0].data.shape[0] == 3  # One fed-back step.
    torch.manual_seed(7)
    force = torch.rand(BATCH) < 0.5
    assert force.tolist() == [False, True]
    net = _net("bfs", hint_teacher_forcing=0.5)
    torch.manual_seed(7)
    mixed = _run(net, feedback, repred=False)[0]["pi"]
    forced = _run(_net("bfs", hint_teacher_forcing=1.0), feedback, repred=False)[0][
        "pi"
    ]
    free = _run(_net("bfs"), feedback, repred=False)[0]["pi"]
    assert torch.equal(mixed[0], free[0])
    assert torch.equal(mixed[1], forced[1])
    assert not torch.equal(forced, free)


def test_dropout_acts_in_training_only() -> None:
    feedback = _feedback("bfs")
    plain = _run(_net("bfs"), feedback, repred=False)[0]["pi"]
    dropped = _net("bfs", dropout=0.5)
    assert not torch.equal(_run(dropped, feedback, repred=False)[0]["pi"], plain)
    evaluated = _run(dropped, feedback, repred=True)[0]["pi"]
    assert torch.equal(evaluated, _run(_net("bfs"), feedback, repred=True)[0]["pi"])


def test_hints_can_be_neither_encoded_nor_decoded() -> None:
    net = _net("bfs", encode_hints=False, decode_hints=False)
    assert set(net.encoders) == {"pos", "s", "A", "adj"}
    assert set(net.decoders) == {"pi"}
    outputs, hint_preds = _run(net, _feedback("bfs"), repred=False)
    assert set(outputs) == {"pi"}
    assert all(preds == {} for preds in hint_preds)


def test_more_message_passing_steps_change_the_outputs() -> None:
    feedback = _feedback("bfs")
    once = _run(_net("bfs"), feedback, repred=True)[0]["pi"]
    twice = _run(_net("bfs", nb_msg_passing_steps=2), feedback, repred=True)[0]["pi"]
    assert not torch.equal(once, twice)


@pytest.mark.parametrize(("name", "output"), [("bfs", "pi"), ("bridges", "is_bridge")])
def test_masked_processors_push_off_graph_logits_below_the_rest(
    name: str,
    output: str,
) -> None:
    # True hints at every step, so masking changes nothing fed back.
    feedback = _feedback(name, length=4)
    plain = _run(_net(name, hint_teacher_forcing=1.0), feedback, repred=False)[0][
        output
    ]
    processor = Pgn.Config()
    processor.masked = True
    net = _net(name, processor=processor, hint_teacher_forcing=1.0)
    masked = _run(net, feedback, repred=False)[0][output]
    floor = plain.flatten(1).amin(1).reshape(-1, *([1] * (plain.dim() - 1)))
    replaced = masked != plain
    assert bool(replaced.any())
    assert bool((masked < floor)[replaced].all())


@pytest.mark.parametrize(("stddev", "scale"), [(None, 0.1), (0.5, 0.5)])
def test_scalar_hints_encode_at_their_own_scale(
    stddev: float | None,
    scale: float,
) -> None:
    # Bellman-Ford's ``d`` is a scalar hint; 100 wide, so the default is 0.1.
    assert SPECS["bellman_ford"]["d"] == (Stage.HINT, Location.NODE, Type.SCALAR)
    net = _net("bellman_ford", hidden_dim=100, stddev_scalar_hint=stddev)
    (layer,) = net.encoder_layers["d"]
    assert bool(layer.weight.abs().le(2 * scale).all())
    assert bool(layer.weight.abs().gt(1.5 * scale).any())


def _spec(t: Type) -> Spec:
    return MappingProxyType({"p": (Stage.OUTPUT, Location.NODE, t)})


def test_postprocess_soft_and_hard() -> None:
    logits = weyl_randn(BATCH, 3, 3)
    soft = postprocess(_spec(Type.POINTER), {"p": logits}, steps=1)["p"]
    assert soft.type_ == Type.SOFT_POINTER
    torch.testing.assert_close(soft.data, torch.softmax(logits, -1))
    hard = postprocess(_spec(Type.POINTER), {"p": logits}, steps=1, hard=True)["p"]
    assert (hard.type_, hard.data.dtype) == (Type.POINTER, torch.float32)
    assert torch.equal(hard.data, logits.argmax(-1).to(torch.float32))
    mask = postprocess(_spec(Type.MASK), {"p": logits}, steps=1)["p"].data
    torch.testing.assert_close(mask, torch.sigmoid(logits))
    # A zero logit is not positive.
    edges = torch.tensor([[-1.0, 0.0, 0.5, 2.0]])
    hard_mask = postprocess(_spec(Type.MASK), {"p": edges}, steps=1, hard=True)["p"]
    assert hard_mask.data.dtype == torch.float32
    assert torch.equal(hard_mask.data, torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    classes = weyl_randn(BATCH, 3, 4)
    for t in (Type.MASK_ONE, Type.CATEGORICAL):
        one = postprocess(_spec(t), {"p": classes}, steps=1, hard=True)["p"].data
        assert torch.equal(one, F.one_hot(classes.argmax(-1), 4).to(torch.float32))
        torch.testing.assert_close(
            postprocess(_spec(t), {"p": classes}, steps=1)["p"].data,
            torch.softmax(classes, -1),
        )
    scalar = postprocess(_spec(Type.SCALAR), {"p": logits}, steps=1)["p"]
    assert scalar.data is logits


def test_postprocess_hardens_a_permutation_to_one_hot_rows() -> None:
    logits = torch.tensor([[[0.0, 5.0, 0.0], [0.0, 0.0, 5.0], [5.0, 0.0, 0.0]]])
    perm = postprocess(_spec(Type.PERMUTATION_POINTER), {"p": logits}, steps=10)["p"]
    assert perm.data.tolist() == [[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]]


class _Still(Processor):
    """A processor with no parameters: the new hidden state is the old."""

    class Config(Fig["_Still"]):
        """Nothing to configure."""

        width: int = 0
        """Unused; a processor's config needs a field."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        del config
        self.adjacencies: list[Tensor] = []
        """Each adjacency it was handed."""

    @override
    def forward(
        self,
        node_fts: Tensor,
        edge_fts: Tensor,
        graph_fts: Tensor,
        adj_mat: Tensor,
        hidden: Tensor,
    ) -> tuple[Tensor, Tensor | None]:
        del node_fts, edge_fts, graph_fts
        self.adjacencies.append(adj_mat)
        return hidden, None


def test_a_parameterless_processor_leaves_only_encoders_and_decoders() -> None:
    net = _net("bfs", processor=_Still.Config())
    names = [n for n, _ in net.named_parameters()]
    assert names
    assert all(n.startswith(("encoders.", "decoders.")) for n in names)
    outputs, _ = _run(net, _feedback("bfs"), repred=True)
    assert outputs["pi"].shape == (BATCH, 3, 3)


def test_without_links_each_graph_is_its_self_loops() -> None:
    # Segments: no pointer, no edge mask, so nothing adds a link.
    net = _net("segments_intersect", processor=_Still.Config())
    feedback = _feedback("segments_intersect")
    _run(net, feedback, repred=True)
    nodes = feedback.features.inputs[0].data.shape[1]
    processor = cast(_Still, net.processor)
    assert processor.adjacencies
    for adj in processor.adjacencies:
        # Nodes x nodes per graph: _one_step's adjacency.
        assert torch.equal(adj, torch.eye(nodes).expand(BATCH, nodes, nodes))


def test_adjacency_links_hard_and_soft_pointers_and_edge_masks_as_floats() -> None:
    # Two graphs of three nodes: an adjacency is nodes x nodes (_accum_adj_mat).
    eye = torch.eye(3).expand(2, 3, 3)
    # A soft pointer 0 -> 1 at 0.25 each way sums to 0.5: not above it, no link.
    soft = torch.zeros(2, 3, 3)
    soft[:, 0, 1] = soft[:, 1, 0] = 0.25
    soft[:, 1, 2] = 0.3
    soft[:, 2, 1] = 0.25
    pointer = Probe(name="p", location=Location.NODE, type_=Type.POINTER, data=soft)
    linked = _accum_adj_mat(pointer, eye)
    assert linked.dtype == torch.float32
    expected = torch.eye(3)
    expected[1, 2] = expected[2, 1] = 1.0
    # Nodes x nodes per graph: _accum_adj_mat's adjacency.
    assert torch.equal(linked, expected.expand(2, 3, 3))
    edges = Probe(name="e", location=Location.EDGE, type_=Type.MASK, data=soft)
    assert torch.equal(_accum_adj_mat(edges, eye), (soft + soft.mT > 0) + eye)
    scalar = Probe(name="s", location=Location.NODE, type_=Type.SCALAR, data=soft)
    assert _accum_adj_mat(scalar, eye > 0).dtype == torch.float32


@pytest.mark.parametrize(
    ("loc", "t"),
    [(Location.NODE, Type.POINTER), (Location.EDGE, Type.MASK)],
)
def test_masked_decoders_fill_off_graph_below_minus_one(loc: Location, t: Type) -> None:
    processor = Pgn.Config()
    processor.masked = True
    net = _net("bfs", processor=processor)
    # Hidden 5, edge features 4: every logit is the last layer's bias, 2.
    decoder = _decoder(loc, t, (HIDDEN, 4), 1)
    with torch.no_grad():
        for layer in decoder:
            layer.weight.zero_()
            cast(nn.Parameter, layer.bias).zero_()
        cast(nn.Parameter, decoder[-1].bias).fill_(2.0)
    h_t = weyl_randn(BATCH, 3, 3 * HIDDEN)
    # Nodes x nodes: the adjacency and edge features the decoders read.
    e_t = weyl_randn(BATCH, 3, 3, 4)
    adj = torch.eye(3).expand(BATCH, 3, 3)
    features = (h_t, e_t, adj)
    preds = (
        net._decode_node(decoder, t, features, repred=True)
        if loc == Location.NODE
        else net._decode_edge(decoder, t, features)
    )
    # Every logit is positive, so the fill is -1, not the batch minimum less 1.
    assert torch.equal(preds, torch.where(adj > 0.5, 2.0, -1.0))


def _pinned(value: float) -> Callable[..., Tensor]:
    """``torch.rand`` replaced by one value of each asked shape."""

    def rand(*size: object, **kwargs: object) -> Tensor:
        dims: tuple[object, ...] = size
        if len(size) == 1 and isinstance(size[0], torch.Size):
            dims = tuple(size[0])
        shape = tuple(n for n in dims if isinstance(n, int))
        assert len(shape) == len(dims)
        device = kwargs.get("device")
        assert device is None or isinstance(device, torch.device)
        return torch.full_like(torch.empty(*shape, device=device), value)

    return rand


@pytest.mark.parametrize("name", COVER)
@pytest.mark.parametrize("repred", [False, True])
def test_every_tensor_is_made_where_the_inputs_live(name: str, *, repred: bool) -> None:
    """Dropout and teacher forcing are on, so the forward draws both."""
    net = _net(name, dropout=0.5, hint_teacher_forcing=0.5)
    batch = as_batch(_feedback(name))
    with fake_accelerator("ClrsNet") as device:
        net.to(device)
        inputs, hints = (
            tuple(replace(p, data=p.data.to(device)) for p in batch[key])
            for key in ("inputs", "hints")
        )
        lengths = batch["lengths"].to(device)
        outputs, hint_preds = net(inputs, hints, lengths, repred=repred)
    assert all(v.device.type == "cuda" for v in outputs.values())
    assert all(v.device.type == "cuda" for step in hint_preds for v in step.values())


@pytest.mark.parametrize("fields", [{"hint_teacher_forcing": 0.5}, {"dropout": 0.5}])
def test_a_draw_at_the_threshold_neither_forces_nor_keeps(
    fields: dict[str, object],
) -> None:
    # The reference's coin is ``uniform < p``: a draw of exactly p is false,
    # as every draw above it is.
    feedback = _feedback("bfs", length=4)
    results: list[Tensor] = []
    for value in (0.5, 0.75):
        with mock.patch.object(torch, "rand", _pinned(value)):
            results.append(_run(_net("bfs", **fields), feedback, repred=False)[0]["pi"])
    assert torch.equal(results[0], results[1])
    with mock.patch.object(torch, "rand", _pinned(0.25)):
        below = _run(_net("bfs", **fields), feedback, repred=False)[0]["pi"]
    assert not torch.equal(below, results[0])


def test_no_hint_is_a_permutation_so_hint_decoding_never_runs_sinkhorn() -> None:
    for name in SPECS:
        data = Clrs.Config()
        data.task = TASKS[name]
        hints = [t for s, _, t in processed_spec(data).values() if s == Stage.HINT]
        assert Type.PERMUTATION_POINTER not in hints, name


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
