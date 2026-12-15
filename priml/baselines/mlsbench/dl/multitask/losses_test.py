"""Tests for the loss combinations, against their closed forms."""

from __future__ import annotations

import math

from torch import Tensor, nn

import pytest
import torch

from priml.baselines.mlsbench.dl.multitask.losses import (
    DynamicWeightAverage,
    PCGrad,
    SumLoss,
    UncertaintyLoss,
    graph_leaves,
)
from priml.testing.devices import Unchecked, assert_forward_placed


def test_sum_adds_the_two_losses() -> None:
    loss = SumLoss.Config().make()(torch.tensor(1.5), torch.tensor(0.25), 0, 3)
    assert loss.item() == 1.75


def test_uncertainty_weights_by_precision_and_penalizes_log_variance() -> None:
    module = UncertaintyLoss.Config().make()
    assert [n for n, _ in module.named_parameters()] == ["log_vars"]
    with torch.no_grad():
        module.log_vars.copy_(torch.tensor([0.0, math.log(2.0)]))
    loss = module(torch.tensor(3.0), torch.tensor(4.0), 0, 3)
    assert loss.item() == pytest.approx(3.0 + 4.0 / 2 + math.log(2.0))
    loss.backward()
    assert module.log_vars.grad is not None
    assert module.log_vars.grad.tolist() == pytest.approx([1 - 3.0, 1 - 2.0])


def test_dwa_weights_equally_in_the_first_epoch_and_by_loss_ratio_after() -> None:
    module = DynamicWeightAverage.Config().make()
    first = module(torch.tensor(2.0), torch.tensor(4.0), 0, 3)
    assert first.item() == 6.0
    fine, coarse = torch.tensor(1.0), torch.tensor(4.0)
    second = module(fine, coarse, 1, 3)
    ratios = torch.tensor([1.0 / 2.0, 4.0 / 4.0]) / 2.0
    weights = 2 * torch.softmax(ratios, dim=0)
    assert second.item() == pytest.approx(
        (weights * torch.tensor([1.0, 4.0])).sum().item(),
    )
    assert module.prev_losses is not None
    assert module.prev_losses.tolist() == [1.0, 4.0]
    restored = DynamicWeightAverage.Config().make()
    restored.load_state_dict(module.state_dict())
    assert restored.prev_losses is not None
    assert restored.prev_losses.tolist() == [1.0, 4.0]


def test_dwa_resets_to_equal_weights_whenever_the_epoch_is_zero() -> None:
    module = DynamicWeightAverage.Config().make()
    _ = module(torch.tensor(2.0), torch.tensor(4.0), 0, 3)
    assert module(torch.tensor(1.0), torch.tensor(1.0), 0, 3).item() == 2.0


def test_dwa_moves_a_restored_history_to_the_losses_device() -> None:
    dwa = DynamicWeightAverage.Config().make()
    dwa.set_extra_state(torch.tensor([1.0, 2.0]))
    meta = torch.device("meta")
    loss = dwa(torch.tensor(1.0, device=meta), torch.tensor(2.0, device=meta), 1, 3)
    assert loss.device == meta


def test_dwa_refuses_a_restored_history_that_is_not_a_tensor() -> None:
    dwa = DynamicWeightAverage.Config().make()
    with pytest.raises(ValueError, match="state is None or isinstance"):
        dwa.set_extra_state([1.0, 2.0])
    assert dwa.prev_losses is None


def test_pcgrad_leaves_agreeing_gradients_summed() -> None:
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    module = PCGrad.Config().make()
    module(((w - 3) ** 2).sum(), (w**2).sum() * 0 + w.sum() * -1, 0, 3).backward()
    assert w.grad is not None
    assert w.grad.tolist() == [-4.0 - 1.0, -2.0 - 1.0]


def test_pcgrad_projects_conflicting_gradients_off_each_other() -> None:
    w = torch.tensor([1.0, 0.0], requires_grad=True)
    module = PCGrad.Config().make()
    # Gradients (1, 1) and (-1, 0): the dot product is -1.
    module((w[0] + w[1]) * 1, -w[0], 0, 3).backward()
    g0, g1 = torch.tensor([1.0, 1.0]), torch.tensor([-1.0, 0.0])
    p0 = g0 - (-1 / (1 + module.eps)) * g1
    p1 = g1 - (-1 / (2 + module.eps)) * g0
    assert w.grad is not None
    assert torch.equal(w.grad, p0 + p1)


def test_pcgrad_differentiates_both_losses_through_a_shared_graph() -> None:
    """Both losses read ``h``; their gradients ``2 w`` and ``4 w`` agree and sum."""
    w = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    h = w * w
    PCGrad.Config().make()(h.sum(), (h * 2).sum(), 0, 3).backward()
    assert w.grad is not None
    assert torch.equal(w.grad, 6 * w.detach())


def test_graph_leaves_keeps_walking_past_a_node_already_seen() -> None:
    """The product ``h * q`` lists ``h``, seen through the first term, before ``q``."""
    w = torch.tensor([1.0, 2.0], requires_grad=True)
    q = torch.tensor([3.0, 4.0], requires_grad=True)
    h = w * 2
    leaves = graph_leaves((h * 3).sum() + (h * q).sum())
    assert len(leaves) == 2
    assert leaves[0] is w
    assert leaves[1] is q


def test_graph_leaves_finds_every_leaf_of_a_long_chain() -> None:
    """A long walk frees no node wrapper early, so no address names two nodes."""
    weights = [torch.tensor([1.0, 2.0], requires_grad=True) for _ in range(64)]
    x = torch.ones(2)
    for weight in weights:
        x = torch.tanh(x * weight) + weight
    leaves = graph_leaves(x.sum())
    assert sorted(id(leaf) for leaf in leaves) == sorted(id(w) for w in weights)


def test_pcgrad_keeps_the_leaves_of_its_first_call() -> None:
    a = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(2.0, requires_grad=True)
    module = PCGrad.Config().make()
    module(a * 2, a * 3, 0, 3).backward()
    module(a * b, b, 0, 3).backward()
    assert module.shared == [a]
    assert b.grad is None


def test_pcgrad_sums_losses_that_reach_no_leaf() -> None:
    module = PCGrad.Config().make()
    x = torch.tensor(2.0, requires_grad=True)
    loss = module(torch.tensor(1.0) * 1, x * 3, 0, 3)
    assert loss.item() == 1.0 + 6.0
    assert module.shared == []


def test_graph_leaves_finds_every_parameter_once_in_walk_order() -> None:
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 4))
    x = torch.randn(5, 2)
    h = net(x)
    loss = (h + net(x)).sum()
    leaves = graph_leaves(loss)
    assert sorted(id(p) for p in leaves) == sorted(id(p) for p in net.parameters())
    assert leaves[0] is net[2].bias


@pytest.mark.parametrize(
    "config",
    [SumLoss.Config(), UncertaintyLoss.Config(), DynamicWeightAverage.Config()],
    ids=["sum", "uncertainty", "dwa"],
)
def test_each_scalar_combination_makes_its_tensors_on_the_losses_device(
    config: SumLoss.Config | UncertaintyLoss.Config | DynamicWeightAverage.Config,
) -> None:
    """The step is one after the first epoch.

    ``DynamicWeightAverage`` weights by its history only then, so it is given
    one first.
    """

    def run_loss(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, SumLoss | UncertaintyLoss | DynamicWeightAverage)
        if isinstance(module, DynamicWeightAverage):
            module.set_extra_state(torch.stack(inputs).detach() + 1)
        return module(inputs[0], inputs[1], 1, 3)

    assert_forward_placed(
        config.make(),
        (torch.tensor(2.0, requires_grad=True), torch.tensor(4.0, requires_grad=True)),
        run_loss,
    )


def test_pcgrad_makes_its_tensors_on_the_losses_device() -> None:
    def conflicting_losses(module: nn.Module, w: Tensor) -> Tensor:
        assert isinstance(module, PCGrad)
        return module((w * w).sum(), -w.sum(), 1, 3)

    assert_forward_placed(
        PCGrad.Config().make(),
        torch.full((3,), 2.0, dtype=torch.float64, requires_grad=True),
        conflicting_losses,
        unchecked=Unchecked(
            operation="torch.autograd",
            reason="PCGrad takes each task's gradient inside its forward.",
        ),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
