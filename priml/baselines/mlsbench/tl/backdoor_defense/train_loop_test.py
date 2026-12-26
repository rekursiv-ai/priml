"""Tests for the victim-filter-retrain loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from priml.baselines.mlsbench.dl.vision.experiments_test import shrink, write_dataset
from priml.baselines.mlsbench.tl.backdoor_defense import train_loop
from priml.baselines.mlsbench.tl.backdoor_defense.experiments import exp000
from priml.baselines.mlsbench.tl.backdoor_defense.poison import PoisonedData
from priml.baselines.mlsbench.tl.backdoor_defense.triggers import TriggerFn, blend
from priml.train.checkpointer import Checkpointer


if TYPE_CHECKING:
    from pathlib import Path


def test_the_retrained_network_trains_on_the_kept_images_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_dataset(tmp_path, classes=10)
    cfg = shrink(exp000(), directory=tmp_path)
    cfg.dataset.poison_fraction = 0.25
    seen: list[torch.Tensor] = []
    keep = PoisonedData.keep

    def recording(self: PoisonedData, indices: torch.Tensor) -> None:
        seen.append(indices)
        keep(self, indices)

    monkeypatch.setattr(PoisonedData, "keep", recording)
    loop = cfg.make()
    assert loop.filtered is None
    assert loop.report is None
    loop.train()
    assert loop.filtered is not None
    (kept,) = seen
    assert torch.equal(kept, torch.from_numpy(loop.filtered.kept))
    assert not torch.isin(kept, torch.from_numpy(loop.filtered.removed)).any()
    assert loop.report is not None
    assert loop.report.poison_recall == loop.filtered.poison_recall


def test_the_attack_is_measured_with_the_backdoor_that_was_planted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_dataset(tmp_path, classes=10)
    cfg = shrink(exp000(), directory=tmp_path)
    cfg.dataset.poison_fraction = 0.25
    cfg.dataset.trigger = blend
    cfg.dataset.target_class = 1
    monkeypatch.setattr(train_loop, "attack_success_rate", input_rate)
    loop = cfg.make()
    loop.train()
    assert loop.report is not None
    test_split = cfg.dataset.make()
    assert loop.report.asr == input_rate(
        None,
        test_split.eval_media,
        test_split.eval_label,
        trigger=blend,
        target_class=1,
        mean=torch.tensor(cfg.dataset.mean),
        std=torch.tensor(cfg.dataset.std),
    )


def input_rate(
    model: object,
    media: torch.Tensor,
    label: torch.Tensor,
    *,
    trigger: TriggerFn,
    target_class: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    **_options: object,
) -> float:
    """Stand in for the attack success rate: the triggered images summed by label."""
    del model
    images = (media / 255 - mean[:, None, None]) / std[:, None, None]
    sums = trigger(images, mean=mean, std=std).flatten(1).sum(dim=1)
    return (sums * (label - target_class)).sum().item()


def test_a_checkpointer_would_resume_the_retraining_so_it_is_refused(
    tmp_path: Path,
) -> None:
    write_dataset(tmp_path, classes=10)
    cfg = shrink(exp000(), directory=tmp_path)
    cfg.checkpointer = Checkpointer.Config()
    with pytest.raises(
        ValueError,
        match=r"^BackdoorTrainLoop needs checkpointer=None\.$",
    ):
        cfg.make()


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
