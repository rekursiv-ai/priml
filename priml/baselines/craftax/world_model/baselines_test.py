"""Check the trivial validation baselines a trained world model must beat."""

import math

from treekle import from_plain

import pytest
import torch

from priml.baselines.craftax.world_model.baselines import report, tally
from priml.baselines.craftax.world_model.batch import PackedBatch, Segment, pack_windows
from priml.baselines.craftax.world_model.model import WorldModelLogits
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.testing import tiny_model


CELLS = 99
"""Cells of a Craftax frame, each of which a next frame scores."""


def test_copying_the_current_frame_scores_the_cells_it_repeats() -> None:
    segment, batch = _batch()
    counts = tally(tiny_model(craftax_schema()), batch)
    assert int(counts["cells"]) == 3 * CELLS
    copied = (segment.cells[1:] == segment.cells[:-1]).all(-1).sum()
    assert int(counts["copy_correct"]) == int(copied) >= CELLS


def test_a_model_that_predicts_the_next_frame_scores_every_cell() -> None:
    model = tiny_model(craftax_schema())
    _, batch = _batch()
    with torch.no_grad():
        logits = model.logits(batch)
    local = torch.full_like(logits.local, -30.0)
    prefix = len(model.schema.prefix_ranges)
    target = batch.cells[batch.job_next.clamp(min=0).long()].long()
    ids = target + model.cell_offsets
    cells = local[:, prefix : prefix + model.schema.cell_slots]
    cells.scatter_(-1, ids, 30.0)
    perfect = WorldModelLogits(action=logits.action, local=local)
    counts = tally(model, batch, logits=perfect)
    assert int(counts["model_correct"]) == int(counts["cells"]) == 3 * CELLS
    visibility = [f.name for f in model.schema.cell_fields].index("visibility")
    cells.scatter_(-1, ids[..., visibility : visibility + 1], -60.0)
    missed = tally(model, batch, logits=perfect)
    assert int(missed["model_correct"]) == 0


def test_report_sets_model_nll_beside_the_targets_own_frequencies() -> None:
    model = tiny_model(craftax_schema())
    _, batch = _batch()
    result = report([tally(model, batch), tally(model, batch)])
    empirical = from_plain(result["empirical_nll"], dict[str, float])
    entropy = -(2 / 3 * math.log(2 / 3) + 1 / 3 * math.log(1 / 3))
    assert from_plain(empirical["action"], float) == pytest.approx(entropy)
    assert from_plain(empirical["reward"], float) == pytest.approx(entropy)
    assert from_plain(empirical["done"], float) == 0.0
    nll = from_plain(result["model_nll"], dict[str, float])
    assert set(nll) == {"action", "reward", "done", "board", "hud"}
    assert from_plain(nll["action"], float) > 0
    accuracy = from_plain(result["cell_accuracy"], dict[str, float])
    assert set(accuracy) == {"model", "copy"}
    assert from_plain(result["beats"], dict[str, bool]) == {
        "action": False,
        "reward": False,
        "done": False,
        "cells": False,
    }


def test_report_averages_one_tally_over_its_targets() -> None:
    result = report([_counts(model_correct=6)])
    assert result["model_nll"] == {"action": 2 / 4, "reward": 15 / 5, "done": 0.0}
    assert result["empirical_nll"] == pytest.approx(
        {
            "action": -(1 / 4 * math.log(1 / 4) + 3 / 4 * math.log(3 / 4)),
            "reward": -(4 / 5 * math.log(4 / 5) + 1 / 5 * math.log(1 / 5)),
            "done": 0.0,
        },
    )
    assert result["cell_accuracy"] == {"model": 6 / 8, "copy": 2 / 8}
    assert result["targets"] == {"action": 4, "reward": 5, "done": 6}


@pytest.mark.parametrize(("model_correct", "beaten"), [(2, False), (6, True)])
def test_a_tie_with_a_baseline_does_not_beat_it(
    model_correct: int,
    beaten: bool,
) -> None:
    assert report([_counts(model_correct=model_correct)])["beats"] == {
        "action": True,
        "reward": False,
        "done": False,
        "cells": beaten,
    }


def _counts(*, model_correct: int) -> dict[str, torch.Tensor]:
    """Return a tally whose done NLL ties its baseline's; copying gets 2 of 8 cells."""
    return {
        "nll/action": torch.tensor(2.0),
        "count/action": torch.tensor(4),
        "nll/reward": torch.tensor(15.0),
        "count/reward": torch.tensor(5),
        "nll/done": torch.tensor(0.0),
        "count/done": torch.tensor(6),
        "action": torch.tensor([1, 0, 3]),
        "reward": torch.tensor([4, 1]),
        "done": torch.tensor([6, 0]),
        "cells": torch.tensor(8),
        "model_correct": torch.tensor(model_correct),
        "copy_correct": torch.tensor(2),
    }


def _batch() -> tuple[Segment, PackedBatch]:
    """One window: a start job and three act jobs; frame 2 copies frame 1."""
    schema = craftax_schema()
    generator = torch.Generator().manual_seed(3)
    cells = torch.stack(
        [
            torch.randint(0, field.valid, (4, CELLS), generator=generator)
            for field in schema.cell_fields
        ],
        dim=-1,
    ).to(torch.uint8)
    cells[2] = cells[1]
    aux = torch.stack(
        [
            torch.randint(low - 155, high - 154, (4,), generator=generator)
            for low, high in schema.scalar_ranges
        ],
        dim=-1,
    ).to(torch.int16)
    segment = Segment(
        cells=cells,
        aux=aux,
        actions=torch.tensor([4, 4, 7], dtype=torch.uint8),
        reward=torch.tensor([0, 1, 0], dtype=torch.int16),
        done=torch.zeros(3, dtype=torch.bool),
        starts_episode=True,
    )
    return segment, pack_windows([[segment]], t_g=8, s_max=1)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
