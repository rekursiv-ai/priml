"""Tests for the CLRS output and hint losses against closed forms."""

from __future__ import annotations

from typing import Final

from torch import Tensor

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 -- torch's own idiom.

from priml.baselines.clrs.data import as_batch
from priml.baselines.clrs.losses import ClrsLoss, hint_loss, output_loss
from priml.baselines.clrs.model import Probe
from priml.baselines.clrs.samplers import build_sampler
from priml.baselines.clrs.specs import Location, Type
from priml.math.probability import weyl_randn
from priml.testing.devices import fake_accelerator


BATCH: Final = 2
NODES: Final = 3
STEPS: Final = 4


def _probe(t: Type, data: Tensor) -> Probe:
    return Probe(name="p", location=Location.NODE, type_=t, data=data)


def test_mask_output_is_masked_binary_cross_entropy() -> None:
    truth = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
    pred = weyl_randn(BATCH, NODES)
    mask = (truth != -1).to(torch.float32)
    expected = (
        F.binary_cross_entropy_with_logits(
            pred,
            truth.clamp_min(0).to(torch.float32),
            reduction="none",
        )
        * mask
    ).sum() / mask.sum()
    loss = output_loss(_probe(Type.MASK, truth), pred, NODES)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)


def test_a_mask_stored_as_integers_scores_as_its_floats() -> None:
    truth = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])
    pred = weyl_randn(BATCH, NODES)
    expected = output_loss(_probe(Type.MASK, truth), pred, NODES)
    integers = output_loss(_probe(Type.MASK, truth.long()), pred, NODES)
    assert torch.equal(integers, expected)
    hint = truth.expand(STEPS, -1, -1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES))
    assert torch.equal(
        hint_loss(_probe(Type.MASK, hint.long()), preds, LENGTHS, NODES, eps=1e-12),
        hint_loss(_probe(Type.MASK, hint), preds, LENGTHS, NODES, eps=1e-12),
    )


@pytest.mark.parametrize("t", [Type.MASK_ONE, Type.CATEGORICAL])
def test_one_hot_outputs_are_cross_entropy_over_positives(t: Type) -> None:
    truth = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    pred = weyl_randn(BATCH, NODES)
    expected = F.cross_entropy(pred, torch.tensor([1, 2]))
    torch.testing.assert_close(output_loss(_probe(t, truth), pred, NODES), expected)


def test_categorical_node_outputs_take_the_softmax_over_classes() -> None:
    truth = F.one_hot(torch.tensor([[0, 3, 1], [2, 2, 0]]), 4).to(torch.float32)
    pred = weyl_randn(BATCH, NODES, 4)
    expected = F.cross_entropy(
        pred.reshape(-1, 4),
        truth.reshape(-1, 4),
        reduction="sum",
    )
    torch.testing.assert_close(
        output_loss(_probe(Type.CATEGORICAL, truth), pred, NODES),
        expected / (BATCH * NODES),
    )


def test_masked_classes_are_not_scored() -> None:
    truth = torch.tensor([[0.0, 1.0, 0.0], [-1.0, -1.0, -1.0]])
    pred = weyl_randn(BATCH, NODES)
    expected = F.cross_entropy(pred[:1], torch.tensor([1]))
    torch.testing.assert_close(
        output_loss(_probe(Type.MASK_ONE, truth), pred, NODES),
        expected,
    )


def test_pointer_output_is_cross_entropy_per_node() -> None:
    truth = torch.tensor([[0, 0, 1], [2, 0, 2]])
    pred = weyl_randn(BATCH, NODES, NODES)
    expected = F.cross_entropy(
        pred.reshape(-1, NODES),
        truth.reshape(-1),
        reduction="none",
    ).mean()
    assert torch.equal(output_loss(_probe(Type.POINTER, truth), pred, NODES), expected)


def test_permutation_output_is_the_negative_log_likelihood_of_its_rows() -> None:
    """Each row's one-hot target, two rows sharing a column: the rows are read."""
    targets = torch.tensor([1, 1, 0])
    truth = F.one_hot(targets, NODES).to(torch.float32).expand(BATCH, NODES, NODES)
    pred = weyl_randn(BATCH, NODES, NODES)
    expected = -pred[:, torch.arange(NODES), targets].mean()
    assert torch.equal(
        output_loss(_probe(Type.PERMUTATION_POINTER, truth), pred, NODES),
        expected,
    )


def _not_done(lengths: Tensor) -> Tensor:
    """Return ``[STEPS - 1, BATCH]``: step ``i`` counts for trajectories longer than ``i + 1``."""
    return (lengths > torch.arange(STEPS - 1)[:, None] + 1).to(torch.float32)


LENGTHS: Final = torch.tensor([4, 2])


def test_scalar_hint_is_squared_error_over_live_steps() -> None:
    truth = weyl_randn(STEPS, BATCH, NODES, salt=1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES, salt=2))
    live = _not_done(LENGTHS)[..., None].expand(-1, -1, NODES)
    expected = (((torch.stack(preds) - truth[1:]) ** 2) * live).sum() / live.sum()
    torch.testing.assert_close(
        hint_loss(_probe(Type.SCALAR, truth), preds, LENGTHS, NODES, eps=1e-12),
        expected,
    )


def test_mask_hint_skips_masked_entries_and_ended_steps() -> None:
    truth = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]]).expand(STEPS, -1, -1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES))
    live = _not_done(LENGTHS)[..., None] * (truth[1:] != -1)
    bce = F.binary_cross_entropy_with_logits(
        torch.stack(preds),
        truth[1:].clamp_min(0),
        reduction="none",
    )
    torch.testing.assert_close(
        hint_loss(_probe(Type.MASK, truth), preds, LENGTHS, NODES, eps=1e-12),
        (bce * live).sum() / live.sum(),
    )


def test_one_hot_hints_are_cross_entropy_over_live_steps() -> None:
    truth = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).expand(STEPS, -1, -1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES))
    ce = -(truth[1:] * torch.log_softmax(torch.stack(preds), -1)).sum(-1)
    live = _not_done(LENGTHS)
    expected = (ce * live).sum() / live.sum()
    for t in (Type.MASK_ONE, Type.CATEGORICAL):
        torch.testing.assert_close(
            hint_loss(_probe(t, truth), preds, LENGTHS, NODES, eps=1e-12),
            expected,
        )


def test_categorical_hint_skips_rows_without_a_positive_class() -> None:
    truth = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]).expand(STEPS, -1, -1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES))
    ce = -(truth[1:] * torch.log_softmax(torch.stack(preds), -1)).sum(-1)
    live = _not_done(LENGTHS) * torch.tensor([1.0, 0.0])
    torch.testing.assert_close(
        hint_loss(_probe(Type.CATEGORICAL, truth), preds, LENGTHS, NODES, eps=1e-12),
        (ce * live).sum() / live.sum(),
    )


def test_pointer_hint_is_cross_entropy_per_node() -> None:
    truth = torch.tensor([[0, 0, 1], [2, 0, 2]]).expand(STEPS, -1, -1)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES, NODES))
    ce = F.cross_entropy(
        torch.stack(preds).reshape(-1, NODES),
        truth[1:].reshape(-1),
        reduction="none",
    ).reshape(STEPS - 1, BATCH, NODES)
    live = _not_done(LENGTHS)[..., None].expand(-1, -1, NODES)
    assert torch.equal(
        hint_loss(_probe(Type.POINTER, truth), preds, LENGTHS, NODES, eps=1e-12),
        (ce * live).sum() / live.sum(),
    )


def test_the_clrs_loss_sums_every_output_then_every_hint_from_zero() -> None:
    """BFS's pointer output, then its two hints, added to 0.0 one at a time."""
    feedback = build_sampler("bfs", -1, seed=0, length=3, track_max_steps=False).next(2)
    batch = as_batch(feedback)
    steps = batch["hints"][0].data.shape[0] - 1
    pi = weyl_randn(2, 3, 3, salt=1)
    hint_preds = [
        {
            "pi_h": weyl_randn(2, 3, 3, salt=2 + i),
            "reach_h": weyl_randn(2, 3, salt=9 + i),
        }
        for i in range(steps)
    ]
    assert ClrsLoss.Config().eps == 1e-12
    loss = ClrsLoss.Config(eps=0.5).make()(
        ({"pi": pi}, hint_preds),
        hints=batch["hints"],
        lengths=batch["lengths"],
        outputs=batch["outputs"],
        nb_nodes=3,
    )
    (truth,) = batch["outputs"]
    expected = 0.0 + output_loss(truth, pi, 3)
    for hint in batch["hints"]:
        preds = [step[hint.name] for step in hint_preds]
        expected = expected + hint_loss(hint, preds, batch["lengths"], 3, eps=0.5)
    assert torch.equal(loss["loss"], expected)
    alone = ClrsLoss.Config().make()(
        ({"pi": pi}, hint_preds),
        hints=(),
        lengths=batch["lengths"],
        outputs=batch["outputs"],
        nb_nodes=3,
    )
    assert torch.equal(alone["loss"], 0.0 + output_loss(truth, pi, 3))


def test_a_hint_loss_is_computed_where_its_tensors_live() -> None:
    with fake_accelerator("hint_loss") as device:
        truth = weyl_randn(STEPS, BATCH, NODES).to(device)
        preds = list(weyl_randn(STEPS - 1, BATCH, NODES).to(device))
        loss = hint_loss(
            _probe(Type.SCALAR, truth),
            preds,
            LENGTHS.to(device),
            NODES,
            eps=1e-12,
        )
    assert loss.device.type == "cuda"


def test_a_hint_with_no_live_step_costs_nothing() -> None:
    truth = weyl_randn(STEPS, BATCH, NODES)
    preds = list(weyl_randn(STEPS - 1, BATCH, NODES, salt=1))
    loss = hint_loss(
        _probe(Type.SCALAR, truth),
        preds,
        torch.tensor([1, 1]),
        NODES,
        eps=1e-12,
    )
    assert loss.item() == 0.0
    # The floor turns the empty mask's 0 / 0 into 0; without it the loss is NaN.
    lengths = torch.tensor([1, 1])
    assert hint_loss(_probe(Type.SCALAR, truth), preds, lengths, NODES, eps=0.0).isnan()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
