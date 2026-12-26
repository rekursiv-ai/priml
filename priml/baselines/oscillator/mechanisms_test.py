"""Check force behavior and independent coefficient draws."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.oscillator.forces import WeightedForce
from priml.baselines.oscillator.mechanisms import (
    CoupledDrag,
    SaturatingForce,
    SineForce,
    SystemFamily,
)


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize(
    "factory",
    [SaturatingForce.Config, SineForce.Config, CoupledDrag.Config],
)
def test_extra_forces_preserve_shape_and_reverse_with_the_state(
    factory: Callable[
        [],
        SaturatingForce.Config | SineForce.Config | CoupledDrag.Config,
    ],
) -> None:
    cfg = factory()
    term = cfg.make()
    position = torch.tensor([-1.3, 0.0, 0.7], dtype=torch.float64)
    velocity = torch.tensor([0.4, -0.2, -0.8], dtype=torch.float64)
    actual = term(position, velocity=velocity)
    assert actual.shape == position.shape
    assert actual.dtype == position.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(term(-position, velocity=-velocity), -actual)
    assert term.name
    cfg.scale = 2.0
    assert not torch.equal(cfg.make()(position, velocity=velocity), actual)
    cfg.scale = 0.0
    with pytest.raises(ValueError, match="scale"):
        cfg.make()


def test_extra_forces_follow_their_closed_forms() -> None:
    position = torch.tensor([-1.3, 0.0, 0.7], dtype=torch.float64)
    velocity = torch.tensor([0.4, -0.2, -0.8], dtype=torch.float64)
    spring = SaturatingForce.Config(axis=0, scale=2.0).make()
    friction = SaturatingForce.Config(axis=1, scale=2.0).make()
    sine = SineForce.Config(scale=2.0).make()
    drag = CoupledDrag.Config(scale=2.0).make()
    for term, expected in (
        (spring, -2 * torch.tanh(position / 2)),
        (friction, -2 * torch.tanh(velocity / 2)),
        (sine, -2 * torch.sin(position / 2)),
        (drag, -(position**2) * velocity / (1 + position**2 / 4)),
    ):
        torch.testing.assert_close(term(position, velocity=velocity), expected)


@pytest.mark.parametrize("scale", [-1.0, float("inf"), float("nan")])
@pytest.mark.parametrize(
    "factory",
    [SaturatingForce.Config, SineForce.Config, CoupledDrag.Config],
)
def test_force_scales_must_be_finite_and_positive(
    factory: Callable[
        [],
        SaturatingForce.Config | SineForce.Config | CoupledDrag.Config,
    ],
    scale: float,
) -> None:
    cfg = factory()
    cfg.scale = scale
    with pytest.raises(ValueError, match="scale"):
        cfg.make()


def test_drag_cannot_add_mechanical_energy_and_saturation_is_bounded() -> None:
    position = torch.tensor([-9.0, 0.0, 7.0])
    velocity = torch.tensor([0.4, -0.2, -0.8])
    assert (
        CoupledDrag.Config().make()(position, velocity=velocity) * velocity <= 0
    ).all()
    cfg = SaturatingForce.Config()
    cfg.axis = 1
    force = cfg.make()(position, velocity=velocity)
    assert (force * velocity <= 0).all()
    assert force.abs().max() <= cfg.scale
    cfg.axis = 3
    with pytest.raises(ValueError, match="channel"):
        cfg.make()


def test_system_draws_are_repeatable_and_leave_prototypes_and_rng_untouched() -> None:
    cfg = SystemFamily.Config()
    cfg.reference.cubic = 0.4
    cfg.reference.corrections = [
        WeightedForce.Config(term=CoupledDrag.Config(), coefficient=0.5),
    ]
    before = cfg.copy_tree()
    state = torch.random.get_rng_state()
    family = cfg.make()
    first, second = family.draw(0), family.draw(1)
    assert first == family.draw(0)
    assert first != second
    assert first.stiffness == second.stiffness == cfg.reference.stiffness
    assert first.cubic != second.cubic
    assert cfg == before
    assert torch.equal(torch.random.get_rng_state(), state)
    for index in (-1, cfg.instances):
        with pytest.raises(ValueError, match="index"):
            family.draw(index)


def test_system_draws_scale_each_coefficient_within_the_declared_range() -> None:
    cfg = SystemFamily.Config(seed=0, instances=32, coefficient_scale=(0.5, 1.5))
    cfg.reference.cubic = 2.0
    cfg.reference.corrections = [
        WeightedForce.Config(term=SineForce.Config(), coefficient=4.0),
        WeightedForce.Config(term=CoupledDrag.Config(), coefficient=8.0),
    ]
    family = cfg.make()
    scales = torch.tensor(
        [
            (
                system.cubic / 2,
                system.corrections[0].coefficient / 4,
                system.corrections[1].coefficient / 8,
            )
            for system in map(family.draw, range(32))
        ],
    )
    assert scales.min() >= 0.5
    assert scales.max() <= 1.5
    assert (scales.min(dim=0).values < 0.75).all()
    assert (scales.max(dim=0).values > 1.25).all()
    assert (scales[:, 0] != scales[:, 1]).all()
    assert (scales[:, 1] != scales[:, 2]).all()


def test_a_system_depends_only_on_its_seed_plus_its_index() -> None:
    cfg = SystemFamily.Config(seed=0, instances=6)
    cfg.reference.cubic = 2.0
    sixth = cfg.make().draw(5)
    cfg.seed = 5
    assert cfg.make().draw(0) == sixth


def test_a_fixed_multiplier_scales_every_coefficient_exactly() -> None:
    cfg = SystemFamily.Config(instances=1, coefficient_scale=(2.0, 2.0))
    cfg.reference.cubic = 0.5
    cfg.reference.corrections = [WeightedForce.Config(coefficient=0.25)]
    system = cfg.make().draw(0)
    assert (system.cubic, system.corrections[0].coefficient) == (1.0, 0.5)


@pytest.mark.parametrize(
    "bad",
    ["name", "count", "seed", "bounds", "finite", "infinite", "zero"],
)
def test_invalid_family_settings_are_rejected(bad: str) -> None:
    cfg = SystemFamily.Config()
    if bad == "name":
        cfg.name = ""
    elif bad == "count":
        cfg.instances = 0
    elif bad == "seed":
        cfg.seed = -1
    elif bad == "bounds":
        cfg.coefficient_scale = (2.0, 1.0)
    elif bad == "infinite":
        cfg.coefficient_scale = (1.0, float("inf"))
    elif bad == "zero":
        cfg.coefficient_scale = (0.0, 1.0)
    else:
        cfg.coefficient_scale = (1.0, float("nan"))
    with pytest.raises(ValueError, match=r"Families|Coefficient"):
        cfg.make()


def test_system_families_require_raw_templates() -> None:
    cfg = SystemFamily.Config()
    cfg.reference.finalize()
    with pytest.raises(ValueError, match="unfinalized"):
        cfg.make()
    cfg = SystemFamily.Config()
    term = SineForce.Config()
    cfg.reference.corrections = [WeightedForce.Config(term=term)]
    term.finalize()
    with pytest.raises(ValueError, match="unfinalized"):
        cfg.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
