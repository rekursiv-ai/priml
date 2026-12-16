from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import Mock, call

import logging

from torch import Tensor
from treekle import json_loads

import pytest
import torch

from priml.baselines.sudoku import puzzle_data, verifier_fit
from priml.baselines.sudoku.testing import FilledDenoisingVerifier, Harness, replay
from priml.baselines.sudoku.verifier import SudokuVerifier, row_column_positions
from priml.baselines.sudoku.verifier_fit import DenoisingLoss, VerifierFit, VerifierLoss
from priml.testing.bfb import portable_half_precision
from priml.testing.golden import assert_tensor_golden


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.sudoku.verifier_data import VerifierData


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


_RECORDERS: Final[dict[str, Callable[[Harness], dict[str, Tensor]]]] = {
    "denoising_fit": _record_denoising_fit,
}


@pytest.mark.parametrize("case", _RECORDERS)
def test_golden_replays_bit_for_bit(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner reproduces the frozen evaluation with zero mismatches."""
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "torchinductor"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    puzzle_data.dihedral_indices.cache_clear()
    actual = replay(_RECORDERS[case], tmp_path, train=False)
    assert_tensor_golden(_CWD / "testdata" / f"{case}.pt", actual)


def test_verifier_fit_needs_a_positive_clip_norm() -> None:
    with pytest.raises(ValueError, match="gradient_clip_norm"):
        VerifierFit.Config(gradient_clip_norm=0.0).make()


@portable_half_precision()
def test_a_fit_step_under_autocast_updates_the_weights() -> None:
    """The bf16 forward feeds an fp32 loss and moves every trained matrix."""
    torch.manual_seed(0)
    fit = object.__new__(VerifierFit)
    fit.config = VerifierFit.Config(dtype_autocast=torch.bfloat16)
    fit.device = torch.device("cpu")
    fit.model = SudokuVerifier.Config(channels_hidden=4, num_layers=1, heads=2).make()
    fit.loss = VerifierLoss.Config().make()
    fit.optimizer = torch.optim.AdamW(fit.model.parameters(), lr=1e-2)
    fit.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(fit.optimizer, T_max=2)
    before = fit.model.candidate_embedding.weight.detach().clone()
    candidate = torch.randint(2, 11, (3, 81))
    loss = fit._train_step(
        {
            "puzzle": torch.ones(3, 81, dtype=torch.long),
            "candidate": candidate,
            "label": torch.tensor([1.0, 0.0, 0.0]),
            "cell_label": (candidate % 2).float(),
            "cell_mask": torch.ones(3, 81),
        },
    )
    assert torch.isfinite(torch.tensor(loss))
    assert not torch.equal(fit.model.candidate_embedding.weight, before)
    assert all(p.grad is None for p in fit.model.parameters())


class _Batches:
    """A dataset whose every epoch is two batches."""

    def train_dataloader(self) -> list[dict[str, Tensor]]:
        return [{}, {}]


def test_a_fit_runs_its_steps_across_epochs_and_reports_the_ends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    update, close = Mock(), Mock()
    bar = Mock(return_value=SimpleNamespace(update=update, close=close))
    save = Mock(wraps=torch.save)
    monkeypatch.setattr(verifier_fit, "tqdm", bar)
    monkeypatch.setattr(torch, "save", save)
    fit = object.__new__(VerifierFit)
    fit.config = VerifierFit.Config(max_steps=3, experiment_name="fit")
    fit.model = SudokuVerifier.Config(channels_hidden=4, num_layers=1, heads=2).make()
    fit.dataset = cast("VerifierData", _Batches())
    fit.run_dir = tmp_path
    fit.checkpoint_path = tmp_path / "checkpoints" / "step.pt"
    fit.checkpoint_path.parent.mkdir()
    losses = iter([5.0, 4.0, 3.0])

    def train_step(batch: dict[str, Tensor]) -> float:
        del batch
        return next(losses)

    monkeypatch.setattr(fit, "_train_step", train_step)

    with caplog.at_level(logging.INFO, logger=verifier_fit.__name__):
        assert fit.run() == fit.checkpoint_path

    assert bar.call_args.kwargs == {"total": 3, "desc": "fit", "unit": "step"}
    assert update.call_args_list == [call(1)] * 3
    close.assert_called_once_with()
    assert save.call_args.args[1] == tmp_path / "checkpoints" / "step.pt.tmp"
    assert sorted(path.name for path in fit.checkpoint_path.parent.iterdir()) == [
        "step.pt",
    ]
    metrics = json_loads((tmp_path / "metrics.json").read_text(), dict[str, float])
    assert metrics == {"step": 3, "train/loss_first": 5.0, "train/loss": 3.0}
    state = cast(
        "dict[str, dict[str, object]]",
        torch.load(fit.checkpoint_path, weights_only=True),
    )
    assert state["step"]["global_step"] == 3
    assert caplog.messages == [
        (
            f"verifier fit fit: 3 steps, loss 5.0000 -> 3.0000, checkpoint "
            f"{fit.checkpoint_path}"
        ),
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
