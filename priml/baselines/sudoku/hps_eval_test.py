from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import logging

from torch import Tensor
from torch._inductor import config as inductor_config
from treekle import json_loads

import pytest
import torch

from priml.baselines.sudoku import latent_recursion, puzzle_data
from priml.baselines.sudoku.hps_eval import HpsEval, search_pass
from priml.baselines.sudoku.puzzle_data import PuzzleDataset
from priml.baselines.sudoku.search import HpsSearch, SearchResult
from priml.baselines.sudoku.search_dump import learned_hps_output_width
from priml.baselines.sudoku.testing import (
    Harness,
    metric_tensors,
    replay,
    write_dataset,
)
from priml.baselines.sudoku.views import NINE_VIEWS
from priml.testing.golden import assert_tensor_golden, read_tensors
from priml.train.train_loop import EvalTimeLimitError


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def test_hps_eval_requires_a_name_and_a_checkpoint() -> None:
    with pytest.raises(ValueError, match="experiment_name"):
        HpsEval.Config().make()
    with pytest.raises(ValueError, match="checkpoint_path is required"):
        HpsEval.Config(experiment_name="x").make()


def test_hps_eval_requires_a_positive_population() -> None:
    with pytest.raises(ValueError, match="evaluation_count must be positive"):
        HpsEval.Config(
            experiment_name="x",
            checkpoint_path="g.pt",
            evaluation_count=0,
        ).make()


@pytest.mark.parametrize("emulate", [True, False])
def test_building_an_hps_eval_sets_inductors_cast_flag(emulate: bool) -> None:
    cfg = HpsEval.Config()
    cfg.experiment_name = "x"
    cfg.checkpoint_path = "/runs/g.pt"
    cfg.evaluation_count = 1
    cfg.runtime.device = "cpu"
    cfg.emulate_precision_casts = emulate
    with inductor_config.patch(emulate_precision_casts=not emulate):
        cfg.make()
        assert inductor_config.emulate_precision_casts is emulate


def test_hps_eval_logs_and_ignores_launcher_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Passthrough args are logged; the canonical pass publishes its metrics."""
    cfg = HpsEval.Config()
    cfg.checkpoint_path = "/runs/generator.pt"
    cfg.experiment_name = "hps"
    cfg.base_dir = tmp_path
    cfg.runtime.device = "cpu"
    cfg.evaluation_count = 2
    seen: dict[str, object] = {}

    def search_pass(**kwargs: object) -> tuple[Tensor, Tensor, Tensor]:
        seen.update(kwargs)
        labels = torch.full((2, 81), 2, dtype=torch.int64)
        rows = torch.zeros(2, learned_hps_output_width(81))
        rows[:, -81:] = 2
        return rows, labels, labels

    def eval_model(*args: object) -> object:
        seen["eval_model"] = args
        return object()

    monkeypatch.setattr("priml.baselines.sudoku.hps_eval.eval_model", eval_model)
    monkeypatch.setattr("priml.baselines.sudoku.hps_eval.search_pass", search_pass)
    hps = cfg.make()
    with caplog.at_level(logging.INFO):
        metrics = hps.run("--extra")
    assert "Ignoring launcher passthrough args: ('--extra',)." in caplog.messages
    dataset = cast("PuzzleDataset", seen["dataset"])
    assert dataset.config.eval_num_instances == 2
    assert seen["eval_model"] == (
        hps.config.model,
        tmp_path / "runs" / "generator.pt",
        torch.device("cpu"),
    )
    assert seen["device"] == torch.device("cpu")
    assert seen["label"] == "HpsEval"
    assert seen["join_solution_visited"] is True
    assert seen["view"] == NINE_VIEWS[0]
    assert metrics["eval/exact_accuracy"] == 1.0
    assert 0.0 <= metrics["eval/total_seconds"] < 60.0
    written = json_loads(
        (tmp_path / "runs" / "hps" / "dumps" / "hps_eval_metrics.json").read_text(),
        dict[str, float],
    )
    assert written == metrics


def _search_dataset(tmp_path: Path) -> PuzzleDataset:
    return PuzzleDataset.Config(
        working_dir=write_dataset(tmp_path / "data"),
        batch_size=2,
        device="cpu",
    ).make()


def _unreachable_search(*args: object, **kwargs: object) -> SearchResult:
    del args, kwargs
    raise AssertionError("search must not run")


def test_search_pass_stops_at_its_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "priml.baselines.sudoku.hps_eval.run_search",
        _unreachable_search,
    )
    with pytest.raises(EvalTimeLimitError, match="probe exceeded its eval budget"):
        search_pass(
            model=cast("latent_recursion.LatentRecursion", object()),
            dataset=_search_dataset(tmp_path),
            view=NINE_VIEWS[0],
            search=HpsSearch.Config(),
            device=torch.device("cpu"),
            deadline_seconds=-1.0,
            label="probe",
        )


def test_search_pass_skips_padding_and_rejects_an_empty_split(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-padding batch searches nothing, so no rows is an error."""
    dataset = _search_dataset(tmp_path)
    loader = list(dataset.eval_dataloader())

    def padding_only() -> list[dict[str, object]]:
        return [{**batch, "valid_count": 0} for batch in loader]

    monkeypatch.setattr(dataset, "eval_dataloader", padding_only)
    monkeypatch.setattr(
        "priml.baselines.sudoku.hps_eval.run_search",
        _unreachable_search,
    )
    with pytest.raises(ValueError, match="probe found no valid eval rows"):
        search_pass(
            model=cast("latent_recursion.LatentRecursion", object()),
            dataset=dataset,
            view=NINE_VIEWS[0],
            search=HpsSearch.Config(),
            device=torch.device("cpu"),
            deadline_seconds=float("inf"),
            label="probe",
        )


def _record_hps(h: Harness) -> dict[str, Tensor]:
    # Reference outputs require the source-trained weights, not reminted fixtures.
    h.fixtures = read_tensors(_CWD / "testdata" / "search_inputs.pt")
    checkpoint = h.generator("gen_a", seed=0)
    cfg = HpsEval.Config()
    cfg.experiment_name = "hps"
    cfg.base_dir = h.scratch
    cfg.runtime.device = "cpu"
    cfg.checkpoint_path = checkpoint
    cfg.model = h.model()
    cfg.dataset.working_dir = h.data
    cfg.dataset.batch_size = 2
    cfg.search = h.search()
    cfg.evaluation_count = 2
    # A three-step generator's halt logits sit near its -5 init, far below the
    # recipe's 7.875. A probe pass that accepts every root reads them; the
    # thresholds are then placed among them -- the root one at the median, the
    # node one a quartile lower -- so the golden records root accepts, search
    # accepts, and search failures at any model size.
    probe = cfg.copy_tree()
    probe.experiment_name = "hps_probe"
    probe.search.acceptance_threshold = -1e9
    probe.make().run()
    roots = h.dumps("hps_probe")["dumps/hps_eval_predictions.npz/rows/scores"][:, 0]
    cfg.search.root_acceptance_threshold = float(roots.double().quantile(0.5))
    cfg.search.acceptance_threshold = float(roots.double().quantile(0.25))
    return {**metric_tensors(cfg.make().run()), **h.dumps("hps")}


def test_hps_eval_rejects_a_population_short_of_evaluation_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 2-puzzle split clips ``evaluation_count=3``; the run must not publish."""
    cfg = HpsEval.Config()
    cfg.checkpoint_path = "/runs/generator.pt"
    cfg.experiment_name = "hps"
    cfg.base_dir = tmp_path
    cfg.runtime.device = "cpu"
    cfg.dataset.working_dir = write_dataset(tmp_path / "data")
    cfg.evaluation_count = 3

    def search_pass(**_: object) -> tuple[Tensor, Tensor, Tensor]:
        labels = torch.full((2, 81), 2, dtype=torch.int64)
        return torch.zeros(2, learned_hps_output_width(81)), labels, labels

    def eval_model(*_: object) -> object:
        return object()

    monkeypatch.setattr("priml.baselines.sudoku.hps_eval.eval_model", eval_model)
    monkeypatch.setattr("priml.baselines.sudoku.hps_eval.search_pass", search_pass)
    with pytest.raises(
        RuntimeError,
        match=r"^HpsEval evaluated 2 puzzles.*population is 3",
    ):
        cfg.make().run()
    assert not (tmp_path / "runs" / "hps" / "dumps").exists()


def test_search_pass_joins_solution_visited_in_view_space(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An oracle solving the shifted puzzle emits the shifted solution."""
    view = NINE_VIEWS[1]
    assert view.name == "shift1"
    dataset = _search_dataset(tmp_path)
    (loaded,) = dataset.eval_dataloader()
    batches = [{**loaded, "valid_count": 0}, loaded]
    monkeypatch.setattr(dataset, "eval_dataloader", lambda: batches)

    def oracle(
        model: object,
        batch: Mapping[str, object],
        search: object,
    ) -> SearchResult:
        del model, search
        label = cast("Tensor", batch["label"])
        assert torch.equal(cast("Tensor", batch["media"]), view.apply(loaded["media"]))
        rows = label.shape[0]
        return SearchResult(
            accepted=torch.zeros(rows, dtype=torch.bool),
            root_predictions=view.apply(label),
            final_predictions=view.apply(label),
            scores=torch.zeros(rows),
            root_scores=torch.zeros(rows),
            nodes=torch.zeros(rows, dtype=torch.int64),
            depth=torch.full((rows,), -1),
            scored=torch.ones(rows, dtype=torch.bool),
            visited_predictions=[],
            visited_puzzles=[],
        )

    monkeypatch.setattr("priml.baselines.sudoku.hps_eval.run_search", oracle)
    run = partial(
        search_pass,
        model=cast("latent_recursion.LatentRecursion", object()),
        dataset=dataset,
        view=view,
        search=HpsSearch.Config(),
        device=torch.device("cpu"),
        deadline_seconds=float("inf"),
        label="probe",
    )
    rows, media, labels = run(join_solution_visited=True)
    assert rows[:, 5].tolist() == [1.0, 1.0]
    solution = loaded["label"].long()
    assert torch.equal(rows[:, 7:].long(), torch.cat([solution, solution], dim=-1))
    assert (media.dtype, labels.dtype) == (torch.int64, torch.int64)
    assert torch.equal(media, loaded["media"].long())
    assert torch.equal(labels, solution)
    unjoined, _, _ = run()
    assert unjoined[:, 5].tolist() == [0.0, 0.0]


def test_search_pass_moves_each_batch_to_its_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "priml.baselines.sudoku.hps_eval.run_search",
        _require_meta_batch,
    )
    with pytest.raises(_SearchReachedError):
        search_pass(
            model=cast("latent_recursion.LatentRecursion", object()),
            dataset=_search_dataset(tmp_path),
            view=NINE_VIEWS[0],
            search=HpsSearch.Config(),
            device=torch.device("meta"),
            deadline_seconds=float("inf"),
            label="probe",
        )


def _require_meta_batch(
    model: object,
    batch: Mapping[str, object],
    search: object,
) -> SearchResult:
    del model, search
    assert cast("Tensor", batch["media"]).device.type == "meta"
    assert cast("Tensor", batch["label"]).device.type == "meta"
    raise _SearchReachedError


class _SearchReachedError(Exception):
    """Raised by a stub search, so a test stops once the batch reaches it."""


_RECORDERS: Final[dict[str, Callable[[Harness], dict[str, Tensor]]]] = {
    "hps": _record_hps,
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
