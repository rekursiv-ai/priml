from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import logging

from torch import Tensor
from torch.nn import functional
from treekle import json_loads

import pytest
import torch

from priml.baselines.sudoku import puzzle_data, verifier_fit
from priml.baselines.sudoku.testing import (
    FilledDenoisingVerifier,
    Harness,
    replay,
    write_dataset,
)
from priml.baselines.sudoku.verifier import SudokuVerifier, row_column_positions
from priml.baselines.sudoku.verifier_fit import DenoisingLoss, VerifierFit, VerifierLoss
from priml.testing.bfb import portable_half_precision
from priml.testing.golden import assert_tensor_golden
from priml.train.grad_clip import GlobalNormClip


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable


def test_verifier_fit_needs_a_positive_step_budget() -> None:
    with pytest.raises(ValueError, match="max_steps"):
        VerifierFit.Config(max_steps=0).make()


def _record_denoising_fit(h: Harness) -> dict[str, Tensor]:
    h.harvest(h.generator("gen_a", seed=0))
    model = FilledDenoisingVerifier.Config()
    model.channels_hidden = 4
    model.num_layers = 1
    model.heads = 2
    model.attention_mask = None
    model.position_index = row_column_positions
    state = cast(
        "dict[str, dict[str, dict[str, Tensor]]]",
        torch.load(
            h.verifier(seed=0, model=model, loss=DenoisingLoss.Config()),
            weights_only=True,
        ),
    )
    return {
        f"model/{name}": value.detach().clone()
        for name, value in state["step"]["model"].items()
    }


def test_denoising_loss_adds_masked_cross_entropy_on_correct_cells() -> None:
    label = torch.tensor([1.0, 0.0])
    cell_label = torch.zeros(2, 81)
    cell_label[1, 3] = 1.0
    cell_mask = torch.ones(2, 81)
    plain = torch.linspace(-1, 1, 2 * 82).reshape(2, 82)
    base = VerifierLoss.Config().make()(
        plain,
        label=label,
        cell_label=cell_label,
        cell_mask=cell_mask,
    )
    config = DenoisingLoss.Config()
    config.denoise_weight = 0.5
    loss = config.make()
    unchanged = loss(plain, label=label, cell_label=cell_label, cell_mask=cell_mask)
    assert torch.equal(unchanged, base)
    target = torch.full((2, 81), -1.0)
    target[0, :2] = 4.0
    target[1, 3] = 4.0
    block = torch.cat([plain, torch.zeros(2, 81 * 9), target], dim=-1)
    total = loss(block, label=label, cell_label=cell_label, cell_mask=cell_mask)
    uniform = torch.log(torch.tensor(9.0))
    assert torch.equal(total, base + torch.stack([0.5 * uniform, torch.tensor(0.0)]))


def test_verifier_loss_weights_only_wrong_grids_and_averages_masked_cells() -> None:
    loss = VerifierLoss.Config(cell_weight=0.5, negative_weight=3.0).make()
    cell_mask = torch.zeros(3, 81)
    cell_mask[0] = 1.0
    cell_mask[1, 7] = 1.0
    per_sample = loss(
        torch.zeros(3, 82),
        label=torch.tensor([1.0, 0.0, 0.5]),
        cell_label=torch.zeros(3, 81),
        cell_mask=cell_mask,
    )
    log2 = torch.log(torch.tensor(2.0))
    torch.testing.assert_close(per_sample, torch.tensor([1.5, 3.5, 3.0]) * log2)


def test_the_verifier_loss_is_a_weighted_logistic_loss() -> None:
    generator = torch.Generator().manual_seed(0)
    output = torch.randn(3, 82, generator=generator)
    cell_label = (torch.rand(3, 81, generator=generator) < 0.3).float()
    cell_mask = (torch.rand(3, 81, generator=generator) < 0.5).float()
    loss = VerifierLoss.Config(cell_weight=0.25, negative_weight=3.0).make()(
        output,
        label=torch.tensor([1.0, 0.0, 0.0]),
        cell_label=cell_label,
        cell_mask=cell_mask,
    )
    grid = functional.softplus(torch.tensor([-1.0, 1.0, 1.0]) * output[:, 0])
    signed = (1 - 2 * cell_label) * output[:, 1:]
    cells = (functional.softplus(signed) * cell_mask).sum(dim=1) / cell_mask.sum(dim=1)
    expected = torch.tensor([1.0, 3.0, 3.0]) * grid + 0.25 * cells
    torch.testing.assert_close(loss, expected)


def test_the_denoising_loss_adds_the_mean_over_targeted_correct_cells() -> None:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 81, 9, generator=generator)
    target = torch.randint(-1, 9, (3, 81), generator=generator)
    cell_label = (torch.rand(3, 81, generator=generator) < 0.3).float()
    base = torch.randn(3, 82, generator=generator)
    labels = {
        "label": torch.tensor([1.0, 0.0, 0.0]),
        "cell_label": cell_label,
        "cell_mask": torch.ones(3, 81),
    }
    loss = DenoisingLoss.Config(denoise_weight=0.5).make()(
        torch.cat([base, logits.flatten(1), target.float()], dim=1),
        **labels,
    )
    picked = logits.log_softmax(dim=-1).gather(2, target.clamp(min=0)[..., None])[
        ...,
        0,
    ]
    counted = (target >= 0) & (cell_label == 0)
    denoise = -(picked * counted).sum(dim=1) / counted.sum(dim=1)
    plain = VerifierLoss.Config().make()(base, **labels)
    torch.testing.assert_close(loss, plain + 0.5 * denoise)


_RECORDERS: Final[dict[str, Callable[[Harness], dict[str, Tensor]]]] = {
    "denoising_fit": _record_denoising_fit,
}


@pytest.mark.parametrize("case", _RECORDERS)
def test_golden_replays_bit_for_bit(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    regenerate_b4b: bool,
) -> None:
    """The runner reproduces the frozen evaluation with zero mismatches."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    puzzle_data.dihedral_indices.cache_clear()
    actual = replay(_RECORDERS[case], tmp_path, train=False)
    assert_tensor_golden(
        _CWD / "testdata" / f"{case}.pt",
        actual,
        regenerate=regenerate_b4b,
    )


def test_verifier_fit_builds_its_clip_and_rejects_a_negative_ceiling() -> None:
    config = VerifierFit.Config()
    clip = config.clip = GlobalNormClip.Config()
    clip.max_norm = -1.0
    with pytest.raises(ValueError, match="max_norm must be nonnegative"):
        config.make()


def _stored_fit(scratch: Path) -> VerifierFit.Config:
    """Return the harness's three-step fit over its stored harvest."""
    write_dataset(scratch / "data")
    h = Harness(scratch, train=False)
    h.harvest(h.generator("gen_a", seed=0))
    return h.verifier_fit(seed=0)


def test_a_fit_lends_its_device_and_base_only_to_an_unset_dataset(
    tmp_path: Path,
) -> None:
    config = VerifierFit.Config(base_dir=tmp_path, device="cpu")
    dataset = config.copy_tree().finalize().dataset
    assert dataset.device == "cpu"
    assert dataset.working_dir == tmp_path / "datasets/sudoku-extreme"
    config.dataset.device = "meta"
    config.dataset.base_dir = tmp_path / "other"
    dataset = config.finalize().dataset
    assert dataset.device == "meta"
    assert dataset.working_dir == tmp_path / "other/datasets/sudoku-extreme"


def test_a_member_s_seed_alone_decides_its_initial_weights(tmp_path: Path) -> None:
    config = _stored_fit(tmp_path)
    config.model = SudokuVerifier.Config(channels_hidden=4, num_layers=1, heads=2)
    weights: list[Tensor] = []
    for seed in (0, 0, 1):
        config.seed = seed
        weights.append(config.make().model.cell_head.weight.detach())
        torch.rand(3)
    assert torch.equal(weights[0], weights[1])
    assert not torch.equal(weights[0], weights[2])


def test_the_learning_rate_anneals_from_its_peak_to_its_floor(tmp_path: Path) -> None:
    config = _stored_fit(tmp_path)
    config.max_steps = 2
    config.learning_rate = 0.5
    config.learning_rate_min = 0.1
    fit = config.make()
    batch = next(iter(fit.dataset.train_dataloader()))
    rates = [fit.scheduler.get_last_lr()[0]]
    for _ in range(2):
        fit._train_step(batch)
        rates.append(fit.scheduler.get_last_lr()[0])
    assert rates == pytest.approx([0.5, 0.3, 0.1])


@portable_half_precision()
def test_a_fit_step_under_autocast_updates_the_weights(tmp_path: Path) -> None:
    """The bf16 forward feeds an fp32 loss and moves every trained matrix."""
    config = _stored_fit(tmp_path)
    config.dtype_autocast = torch.bfloat16
    fit = config.make()
    model = fit.model
    before = model.candidate_embedding.weight.detach().clone()
    loss = fit._train_step(next(iter(fit.dataset.train_dataloader())))
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(model.candidate_embedding.weight, before)
    assert all(p.grad is None for p in model.parameters())


def test_a_fit_runs_its_steps_across_epochs_and_reports_the_ends(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fit = _stored_fit(tmp_path).make()
    with caplog.at_level(logging.INFO, logger=verifier_fit.__name__):
        assert fit.run() == fit.checkpoint_path
    assert [path.name for path in fit.checkpoint_path.parent.iterdir()] == [
        "step_00000003.pt",
    ]
    metrics = json_loads((fit.run_dir / "metrics.json").read_text(), dict[str, float])
    assert metrics["step"] == 3
    state = cast(
        "dict[str, dict[str, object]]",
        torch.load(fit.checkpoint_path, weights_only=True),
    )
    assert state["step"]["global_step"] == 3
    assert caplog.messages == [
        (
            f"verifier fit verifier_s0: 3 steps, loss "
            f"{metrics['train/loss_first']:.4f} -> {metrics['train/loss']:.4f}, "
            f"checkpoint {fit.checkpoint_path}"
        ),
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
