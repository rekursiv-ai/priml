"""Tests for the unlearning methods.

Each test pins one behavior a method's reference states in its arithmetic: what
it reads from the forget batch, how its teachers are made, and when its phases
run. ``reference_test.py`` checks every method's numbers against the scripts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final
from unittest import mock

import pytest
import torch

from priml.baselines.mlsbench.tl.machine_unlearning.methods import (
    BadTeacher,
    NegativeGradient,
    RetainFinetune,
    Scrub,
    reinitialize,
)


if TYPE_CHECKING:
    from configgle import Makeable

    from priml.baselines.mlsbench.tl.machine_unlearning.methods import UnlearningMethod


CLASSES: Final = 3

FEATURES: Final = 4


def tiny() -> tuple[torch.nn.Linear, torch.optim.Optimizer]:
    """Return a seeded linear classifier and its Adam optimizer."""
    torch.manual_seed(0)
    model = torch.nn.Linear(FEATURES, CLASSES)
    return model, torch.optim.Adam(model.parameters(), lr=0.001)


def batches() -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """Return a retained batch of two and a forget batch of five."""
    generator = torch.Generator().manual_seed(1)
    retain = (torch.randn(2, FEATURES, generator=generator), torch.tensor([1, 2]))
    forget = (torch.randn(5, FEATURES, generator=generator), torch.zeros(5).long())
    return retain, forget


def test_retain_finetune_ignores_the_forget_batch() -> None:
    retain, forget = batches()
    losses: list[torch.Tensor] = []
    for other in (forget, (forget[0] * 3, forget[1] + 1)):
        model, optimizer = tiny()
        method = RetainFinetune.Config().make()
        losses.append(
            method.unlearn_step(model, retain, other, optimizer, step=0, epoch=0),
        )
    assert torch.equal(losses[0], losses[1])
    model, _ = tiny()
    expected = torch.nn.functional.cross_entropy(model.forward(retain[0]), retain[1])
    assert torch.equal(losses[0], expected.detach())


def test_negative_gradient_subtracts_the_weighted_forget_loss() -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    with torch.no_grad():
        ce = torch.nn.functional.cross_entropy
        expected = ce(model.forward(retain[0]), retain[1]) - 0.5 * ce(
            model.forward(forget[0]),
            forget[1],
        )
    loss = (
        NegativeGradient.Config()
        .make()
        .unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    )
    assert torch.equal(loss, expected)


def test_reinitialize_resets_norms_and_redraws_every_weight() -> None:
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(2, 4, (3, 5)),
        torch.nn.BatchNorm2d(4),
        torch.nn.Linear(4, CLASSES),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(7.0)
    torch.manual_seed(1)
    reinitialize(model)
    conv, norm, linear = model
    assert isinstance(conv, torch.nn.Conv2d)
    assert isinstance(norm, torch.nn.BatchNorm2d)
    assert isinstance(linear, torch.nn.Linear)
    torch.manual_seed(1)
    draws = torch.randn(4, 2, 3, 5), torch.randn(CLASSES, 4)
    fan_out, fan_in = 4 * 3 * 5, 4
    torch.testing.assert_close(conv.weight, draws[0] * (2 / fan_out) ** 0.5)
    torch.testing.assert_close(linear.weight, draws[1] * (2 / fan_in) ** 0.5)
    assert (torch.as_tensor(conv.bias) == 7).all()
    assert torch.equal(norm.weight, torch.ones(4))
    assert torch.equal(norm.bias, torch.zeros(4))
    assert torch.equal(torch.as_tensor(linear.bias), torch.zeros(CLASSES))


def test_bad_teacher_freezes_a_copy_and_a_redrawn_copy_on_its_first_step() -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    method = BadTeacher.Config().make()
    method.unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    competent, incompetent = method.competent, method.incompetent
    assert competent is not None
    assert incompetent is not None
    for key, value in competent.state_dict().items():
        assert torch.equal(value, before[key])
    assert not torch.equal(incompetent.state_dict()["weight"], before["weight"])
    for teacher in (competent, incompetent):
        assert not teacher.training
        assert not any(p.requires_grad for p in teacher.parameters())
    method.unlearn_step(model, retain, forget, optimizer, step=1, epoch=0)
    assert method.competent is competent


def zeroed(model: torch.nn.Module) -> None:
    """Zero every parameter, so the network predicts the uniform distribution."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()


def test_bad_teacher_distills_retained_from_the_original_forget_from_the_random() -> (
    None
):
    retain, forget = batches()
    model, optimizer = tiny()
    with torch.no_grad():
        student = model.forward(torch.cat([retain[0], forget[0]]))
    is_forget = torch.tensor([0.0] * 2 + [1.0] * 5).view(-1, 1)
    uniform = torch.softmax(torch.zeros(7, CLASSES), dim=1)
    target = is_forget * uniform + (1.0 - is_forget) * torch.softmax(student, dim=1)
    expected = torch.nn.functional.kl_div(
        torch.log_softmax(student, dim=1),
        target,
        reduction="batchmean",
    )
    config = BadTeacher.Config()
    config.reinit = zeroed
    loss = config.make().unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    assert torch.equal(loss, expected)
    assert loss > 0.01


def doubled(model: torch.nn.Module) -> None:
    """Double every parameter, so a linear network doubles its logits."""
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(2)


def test_bad_teacher_divides_every_networks_logits_by_the_temperature() -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    with torch.no_grad():
        student = model.forward(torch.cat([retain[0], forget[0]])) / 2
    target = torch.softmax(torch.cat([student[:2], 2 * student[2:]]), dim=1)
    config = BadTeacher.Config()
    config.reinit = doubled
    config.temperature = 2.0
    loss = config.make().unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    torch.testing.assert_close(
        loss,
        torch.nn.functional.kl_div(
            torch.log_softmax(student, dim=1),
            target,
            reduction="batchmean",
        ),
    )
    assert loss > 0.001


@pytest.mark.parametrize(
    "config",
    [
        RetainFinetune.Config(),
        NegativeGradient.Config(),
        BadTeacher.Config(),
        Scrub.Config(),
    ],
    ids=["retain_finetune", "negative_gradient", "bad_teacher", "scrub"],
)
def test_every_method_stays_on_its_batches_device(
    config: Makeable[UnlearningMethod],
) -> None:
    model = torch.nn.Linear(FEATURES, CLASSES, device="meta")
    optimizer = torch.optim.Adam(model.parameters())
    retain, forget = (
        (media.to("meta"), label.to("meta")) for media, label in batches()
    )
    method = config.make()
    loss = method.unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    assert loss.device.type == "meta"


@pytest.mark.parametrize(("epoch", "updates"), [(0, 2), (1, 2), (2, 1)])
def test_scrub_runs_its_max_step_only_in_the_first_two_epochs(
    epoch: int,
    updates: int,
) -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    method = Scrub.Config().make()
    counter = mock.Mock()
    optimizer.register_step_post_hook(counter)
    method.unlearn_step(model, retain, forget, optimizer, step=0, epoch=epoch)
    assert counter.call_count == updates


def test_scrub_min_loss_is_gamma_times_cross_entropy_without_the_kl() -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    with torch.no_grad():
        ce = torch.nn.functional.cross_entropy(model.forward(retain[0]), retain[1])
    config = Scrub.Config()
    config.alpha = 0.0
    loss = config.make().unlearn_step(model, retain, forget, optimizer, step=0, epoch=2)
    assert torch.equal(loss, 0.99 * ce)


def distillation(
    student: torch.Tensor,
    teacher: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Return the squared temperature times the mean KL of the softened softmaxes."""
    p = torch.softmax(teacher / temperature, dim=1)
    q = torch.softmax(student / temperature, dim=1)
    return temperature**2 * (p * (p / q).log()).sum(dim=1).mean()


def test_scrub_min_loss_adds_alpha_times_the_softened_kl_to_its_teacher() -> None:
    retain, forget = batches()
    model, optimizer = tiny()
    config = Scrub.Config()
    config.alpha, config.gamma, config.temperature = 0.25, 0.5, 2.0
    method = config.make()
    teacher = method.teacher = torch.nn.Linear(FEATURES, CLASSES)
    with torch.no_grad():
        student = model.forward(retain[0])
        kl = distillation(student, teacher.forward(retain[0]), temperature=2.0)
        ce = torch.nn.functional.cross_entropy(student, retain[1])
    assert kl > 0.01
    loss = method.unlearn_step(model, retain, forget, optimizer, step=0, epoch=2)
    torch.testing.assert_close(loss, 0.5 * ce + 0.25 * kl)


def test_scrub_max_step_pushes_the_forget_batch_away_from_the_teacher() -> None:
    retain, forget = batches()
    model, _ = tiny()
    config = Scrub.Config()
    config.alpha = config.gamma = 0.0
    method = config.make()
    teacher = method.teacher = torch.nn.Linear(FEATURES, CLASSES)
    target = teacher.forward(forget[0])
    before = distillation(model.forward(forget[0]), target, temperature=4.0)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    method.unlearn_step(model, retain, forget, optimizer, step=0, epoch=0)
    after = distillation(model.forward(forget[0]), target, temperature=4.0)
    assert after > before


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
