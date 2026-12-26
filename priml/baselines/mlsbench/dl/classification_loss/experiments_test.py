"""Tests for the ``cv-classification-loss`` experiment chain.

``exp000`` is pinned by value and by its golden. Each fork is checked as a
DELTA, exactly which fields differ from its parent, which keeps "one change per
experiment" a property of the code rather than a claim in a docstring.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import inspect

from configgle import PartialConfig

import pytest

from priml.baselines.mlsbench.dl.classification_loss import experiments
from priml.baselines.mlsbench.dl.classification_loss.experiments import (
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp005,
    exp006,
    exp007,
    exp008,
    exp009,
    exp010,
    exp011,
)
from priml.baselines.mlsbench.dl.classification_loss.losses import (
    focal,
    label_smoothing,
    poly,
)
from priml.baselines.mlsbench.dl.vision import (
    experiments as vision_experiments,
    settings,
)
from priml.baselines.mlsbench.dl.vision.experiments_test import (
    changed_fields,
    shrink,
    write_dataset,
)
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from priml.baselines.mlsbench.dl.vision.experiments import VisionTrainLoop
    from priml.loss.custom_types import LossOutput
    from priml.testing.experiments import ExperimentFactory

ALL_EXPERIMENTS: Final[list[ExperimentFactory[VisionTrainLoop]]] = [
    exp000,
    exp001,
    exp002,
    exp003,
    exp004,
    exp005,
    exp006,
    exp007,
    exp008,
    exp009,
    exp010,
    exp011,
]

FORKS: Final[dict[str, tuple[ExperimentFactory[VisionTrainLoop], ...]]] = {
    "exp000": (exp001, exp002, exp003, exp004, exp008),
    "exp004": (exp005, exp006, exp007),
    "exp008": (exp009, exp010, exp011),
}
"""Each parent's direct forks, so every first line names its parent."""

LOSSES: Final[list[PartialConfig[LossOutput]]] = [
    PartialConfig(label_smoothing, smoothing=0.1),
    PartialConfig(focal, gamma=2.0),
    PartialConfig(poly, epsilon=2.0),
]
"""The losses of each parent's baseline forks, in order."""


def test_exp000_is_the_vision_recipe() -> None:
    assert changed_fields(vision_experiments.exp000(), exp000()) == {"study_name"}


@pytest.mark.parametrize(
    "factory",
    ALL_EXPERIMENTS,
    ids=[f.__name__ for f in ALL_EXPERIMENTS],
)
def test_experiment_trains_at_minimum_size(
    factory: ExperimentFactory[VisionTrainLoop],
    tmp_path: Path,
) -> None:
    # Ten labels fit every setting's head: Fashion-MNIST's has ten classes.
    write_dataset(tmp_path, classes=10)
    loop = shrink(factory(), directory=tmp_path).make()
    loop.train()
    assert loop.step.global_step == 2
    # The launcher derives the output directory from this field; a mismatch
    # silently writes one run over another.
    assert factory().experiment_name == factory.__name__


@pytest.mark.parametrize(
    ("parent", "factory", "loss"),
    [
        (parent, factory, loss)
        for parent, forks in (
            (exp000, (exp001, exp002, exp003)),
            (exp004, (exp005, exp006, exp007)),
            (exp008, (exp009, exp010, exp011)),
        )
        for factory, loss in zip(forks, LOSSES, strict=True)
    ],
    ids=[f"exp{n:03d}" for n in (1, 2, 3, 5, 6, 7, 9, 10, 11)],
)
def test_a_fork_changes_only_the_loss(
    parent: ExperimentFactory[VisionTrainLoop],
    factory: ExperimentFactory[VisionTrainLoop],
    loss: PartialConfig[LossOutput],
) -> None:
    fork = factory()
    assert fork.step.loss == loss
    fork.step.loss = parent().step.loss
    assert changed_fields(parent(), fork) == {"experiment_name"}


@pytest.mark.parametrize(
    ("factory", "switch"),
    [(exp004, settings.vgg16bn_cifar100), (exp008, settings.mobilenetv2_fmnist)],
    ids=["exp004", "exp008"],
)
def test_a_setting_fork_changes_only_the_network_and_the_dataset(
    factory: ExperimentFactory[VisionTrainLoop],
    switch: Callable[[VisionTrainLoop], VisionTrainLoop],
) -> None:
    changed = changed_fields(exp000(), factory())
    assert changed == changed_fields(exp000(), switch(exp000())) | {"experiment_name"}
    assert all(
        path == "experiment_name" or path.startswith(("step.model", "dataset."))
        for path in changed
    )
    assert factory().step.loss == exp000().step.loss


def test_forks_do_not_mutate_their_parent() -> None:
    for parent, forks in ((exp000, (exp003, exp004)), (exp004, (exp007,))):
        baseline = parent()
        before = baseline.pformat(finalize=False, hide_default_values=False)
        for fork in forks:
            fork()
        assert baseline.pformat(finalize=False, hide_default_values=False) == before


def test_each_fork_names_its_parent_in_the_first_line() -> None:
    for parent, children in FORKS.items():
        for child in children:
            assert parent in (inspect.getdoc(child) or "").splitlines()[0], (
                child.__name__
            )


@pytest.mark.parametrize(
    "factory",
    ALL_EXPERIMENTS,
    ids=[f.__name__ for f in ALL_EXPERIMENTS],
)
def test_every_experiment_states_its_hypothesis_sources_and_pending_results(
    factory: ExperimentFactory[VisionTrainLoop],
) -> None:
    doc = inspect.getdoc(factory) or ""
    assert "Hypothesis:" in doc
    assert "References:" in doc
    assert "80cf5c5cc8f70fb1b09f185e59ebf5eca04f610c" in doc
    assert doc.rstrip().endswith("Results:\n  TBD.")
    assert factory.__name__ in (inspect.getdoc(experiments) or "")


def test_exp000_matches_its_golden_config(regenerate_golden: bool) -> None:
    """Pin the WHOLE finalized ``exp000``: the control every fork is measured against."""
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="exp000",
        config=exp000(),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
