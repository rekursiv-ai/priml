from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import logging

from torch import Tensor
from torch._inductor import config as inductor_config
from treekle import json_loads

import pytest
import torch

from priml.baselines.sudoku import puzzle_data
from priml.baselines.sudoku.agreement_lock import (
    AgreementLockEval,
    Member,
    modal_grid_predictions,
    nine_view_members,
)
from priml.baselines.sudoku.runner import open_npz
from priml.baselines.sudoku.search_dump import learned_hps_output_width
from priml.baselines.sudoku.testing import Harness, metric_tensors, replay
from priml.baselines.sudoku.views import NINE_VIEWS
from priml.testing.golden import assert_tensor_golden, read_tensors


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.sudoku.puzzle_data import PuzzleDataset


def test_agreement_lock_needs_two_members_with_checkpoints() -> None:
    with pytest.raises(ValueError, match="at least two"):
        AgreementLockEval.Config(
            experiment_name="x",
            members=(Member("x", NINE_VIEWS[0]),),
        ).make()
    with pytest.raises(ValueError, match="needs a checkpoint"):
        AgreementLockEval.Config(experiment_name="x").make()


def test_agreement_lock_needs_a_name_and_a_positive_population() -> None:
    members = (Member("a.pt", NINE_VIEWS[0]), Member("a.pt", NINE_VIEWS[1]))
    with pytest.raises(ValueError, match="experiment_name is required"):
        AgreementLockEval.Config(members=members).make()
    with pytest.raises(ValueError, match="evaluation_count must be positive"):
        AgreementLockEval.Config(
            experiment_name="x",
            members=members,
            evaluation_count=0,
        ).make()


@pytest.mark.parametrize("emulate", [True, False])
def test_building_an_agreement_lock_sets_inductors_cast_flag(emulate: bool) -> None:
    cfg = AgreementLockEval.Config()
    cfg.experiment_name = "x"
    cfg.members = nine_view_members("/runs/g.pt")[:2]
    cfg.evaluation_count = 1
    cfg.runtime.device = "cpu"
    cfg.emulate_precision_casts = emulate
    with inductor_config.patch(emulate_precision_casts=not emulate):
        cfg.make()
        assert inductor_config.emulate_precision_casts is emulate


_SUBSET: Final = (1, 5, 7, 9)
"""Global test indices of the targeted union run."""

_LABELS: Final = {
    0: [6, 6, 6, 6],
    1: [7, 7, 8, 8],
    5: [2, 3, 4, 5],
    7: [9, 9, 9, 9],
    9: [4, 5, 6, 8],
}
"""Solution of each global index (a 4-cell toy grid)."""

_MEMBER_GRIDS: Final = (
    {**_LABELS, 7: [3, 4, 5, 6], 9: [4, 5, 6, 7]},
    {**_LABELS, 9: [4, 5, 6, 7]},
    _LABELS,
)
"""Each member's grid per global index: the pair disagrees on 7 only."""


class _FakeSearch:
    """A ``search_pass`` replaying ``_MEMBER_GRIDS`` over the requested puzzles."""

    def __init__(self, *, skewed_member: int = -1) -> None:
        self.skewed_member = skewed_member
        self.requested: list[tuple[int, tuple[int, ...]]] = []

    def __call__(self, **kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        dataset = cast("PuzzleDataset", kwargs["dataset"])
        indices = dataset.config.eval_instance_indices
        count = dataset.config.eval_num_instances
        assert (count is None) is bool(indices)
        indices = indices or tuple(range(count or 0))
        member = int(str(kwargs["label"]).split()[1])
        self.requested.append((member, indices))
        assert kwargs["view"] == NINE_VIEWS[member]
        assert kwargs["device"] == torch.device("cpu")
        assert kwargs["deadline_seconds"] == 60.0
        grids = torch.tensor([_MEMBER_GRIDS[member][i] for i in indices])
        rows = torch.zeros(len(indices), learned_hps_output_width(4))
        rows[:, -4:] = grids
        media = torch.ones(len(indices), 4, dtype=torch.int64)
        media += int(member == self.skewed_member)
        labels = torch.tensor([_LABELS[i] for i in indices])
        return rows, media, labels


def _subset_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    search: _FakeSearch,
) -> AgreementLockEval:
    def eval_model(config: object, path: Path, device: torch.device) -> object:
        del config
        assert (path, device) == (tmp_path / "gen.pt", torch.device("cpu"))
        return object()

    module = "priml.baselines.sudoku.agreement_lock"
    monkeypatch.setattr(f"{module}.eval_model", eval_model)
    monkeypatch.setattr(f"{module}.search_pass", search)
    cfg = AgreementLockEval.Config()
    cfg.experiment_name = "lock"
    cfg.base_dir = tmp_path
    cfg.runtime.device = "cpu"
    cfg.eval_instance_indices = _SUBSET
    cfg.dataset.eval_num_instances = 8
    cfg.max_member_eval_seconds = 60.0
    cfg.members = (
        Member("gen.pt", NINE_VIEWS[0], "first"),
        *(Member("gen.pt", view) for view in NINE_VIEWS[1:3]),
    )
    return cfg.make()


def test_agreement_lock_locks_the_pair_and_ladders_survivors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The pair locks 1, 5 and 9; only global index 7 reaches the third member."""
    search = _FakeSearch()
    lock = _subset_lock(tmp_path, monkeypatch, search)
    with caplog.at_level(logging.INFO):
        metrics = lock.run("--passthrough")
    assert "--passthrough" in caplog.text
    assert search.requested == [(0, _SUBSET), (1, _SUBSET), (2, (7,))]
    written = tmp_path / "runs" / "lock" / "dumps" / "agreement_lock_metrics.json"
    assert json_loads(written.read_text()) == metrics
    seconds = [float(metrics.pop(f"eval/member_{index}_seconds")) for index in range(3)]
    assert all(0.0 <= value < 3_600.0 for value in seconds)
    assert metrics.pop("eval/total_seconds") == pytest.approx(sum(seconds))
    assert metrics == {
        "eval/exact_accuracy": 3 / 4,
        "eval/n_correct": 3,
        "eval/n_puzzles": 4,
        "eval/cell_accuracy": 15 / 16,
        "eval/locked_count": 3,
        "eval/wrong_locks": 1,
        "eval/disagreement_count": 1,
        "eval/mean_passes": (2 * 3 + 3 * 1) / 4,
        "eval/algorithmic_decision_calls": 0,
        "eval/selection": "first_pair_agreement_lock_else_modal",
        "eval/member_0_name": "first",
        "eval/member_0_exact_accuracy": 2 / 4,
        "eval/member_1_name": NINE_VIEWS[1].name,
        "eval/member_1_exact_accuracy": 3 / 4,
        "eval/member_2_name": NINE_VIEWS[2].name,
        "eval/member_2_exact_accuracy": 1.0,
    }
    dump_path = tmp_path / "runs" / "lock" / "dumps" / "agreement_lock_dump.npz"
    with open_npz(dump_path) as dump:
        final = torch.from_numpy(dump["final_grids"]).long()
        labels = torch.from_numpy(dump["labels"])
        locked = torch.from_numpy(dump["locked"])
        survivors = torch.from_numpy(dump["survivors"])
    assert labels.tolist() == [_LABELS[i] for i in _SUBSET]
    assert locked.tolist() == [True, True, False, True]
    assert torch.equal(final, torch.tensor([_MEMBER_GRIDS[1][i] for i in _SUBSET]))
    assert torch.equal(survivors, torch.tensor([2]))


def test_agreement_lock_without_indices_evaluates_the_counted_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search = _FakeSearch()
    lock = _subset_lock(tmp_path, monkeypatch, search)
    lock.config.eval_instance_indices = ()
    lock.config.evaluation_count = 2
    metrics = lock.run()
    assert search.requested == [(0, (0, 1)), (1, (0, 1))]
    assert (metrics["eval/n_correct"], metrics["eval/mean_passes"]) == (2, 2.0)


@pytest.mark.parametrize(
    ("skewed_member", "message"),
    [(1, "first-pair member passes"), (2, "ladder member pass")],
)
def test_agreement_lock_refuses_misaligned_member_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skewed_member: int,
    message: str,
) -> None:
    lock = _subset_lock(tmp_path, monkeypatch, _FakeSearch(skewed_member=skewed_member))
    with pytest.raises(RuntimeError, match=message):
        lock.run()


def test_modal_grid_of_each_puzzle_is_its_majoritys() -> None:
    selected, winner, support = modal_grid_predictions(
        torch.tensor([[[2, 3], [4, 4]], [[5, 6], [4, 4]], [[5, 6], [7, 8]]]),
    )
    assert selected.tolist() == [[5, 6], [4, 4]]
    assert (winner.tolist(), support.tolist()) == ([1, 0], [2, 2])


def test_modal_grid_of_a_lone_member_is_its_own() -> None:
    grids = torch.tensor([[[2, 3], [4, 4]]])
    selected, winner, support = modal_grid_predictions(grids)
    assert torch.equal(selected, grids[0])
    assert (winner.tolist(), support.tolist()) == ([0, 0], [1, 1])


def test_modal_grid_breaks_ties_to_the_first_member() -> None:
    grid = torch.arange(2 * 81).reshape(2, 81) % 9 + 2
    assert modal_grid_predictions(torch.stack((grid[:2], grid[:2].flip(0), grid[:2])))[
        1
    ].tolist() == [0, 0]
    with pytest.raises(ValueError, match=r"\[members, puzzles, cells\]"):
        modal_grid_predictions(torch.zeros(2, 81))
    with pytest.raises(ValueError, match=r"\[members, puzzles, cells\]"):
        modal_grid_predictions(torch.zeros(0, 2, 81))


def _record_lock(h: Harness) -> dict[str, Tensor]:
    # Reference outputs require the source-trained weights, not reminted fixtures.
    h.fixtures = read_tensors(_CWD / "testdata" / "search_inputs.pt")
    gen_a = h.generator("gen_a", seed=0)
    gen_b = h.generator("gen_b", seed=1)
    cfg = AgreementLockEval.Config()
    cfg.experiment_name = "lock"
    cfg.base_dir = h.scratch
    cfg.runtime.device = "cpu"
    cfg.model = h.model()
    cfg.dataset.working_dir = h.data
    cfg.dataset.batch_size = 2
    cfg.search = h.search()
    cfg.evaluation_count = 2
    cfg.members = (
        Member(gen_a, NINE_VIEWS[0]),
        Member(gen_b, NINE_VIEWS[0], name="gen_b"),
        Member(gen_a, NINE_VIEWS[1]),
    )
    return {**metric_tensors(cfg.make().run()), **h.dumps("lock")}


_RECORDERS: Final[dict[str, Callable[[Harness], dict[str, Tensor]]]] = {
    "agreement_lock": _record_lock,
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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
