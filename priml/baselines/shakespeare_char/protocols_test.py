from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from priml.baselines.shakespeare_char import experiments, protocols
from priml.baselines.shakespeare_char.data import RandomWindows, StridedWindows


if TYPE_CHECKING:
    from priml.baselines.shakespeare_char.experiments import NanoGptLoop
    from priml.testing.experiments import ExperimentFactory


LADDER = (
    experiments.exp000,
    experiments.exp001,
    experiments.exp002,
    experiments.exp003,
    experiments.exp004,
)
HEAD = (
    protocols.exp000,
    protocols.exp001,
    protocols.exp002,
    protocols.exp003,
    protocols.exp004,
)


def _changed(before: NanoGptLoop.Config, after: NanoGptLoop.Config) -> set[str]:
    """Return the changed field paths, without the run directories a name moves."""
    _, *rows = before.udiff(after, mode="fields", finalize=False).splitlines()
    return {
        path
        for row in rows
        if row.strip() and not (path := row.split()[0]).endswith("dir")
    }


@pytest.mark.parametrize(("head", "tail"), list(zip(HEAD, LADDER, strict=True)))
def test_a_head_twin_moves_only_the_split_and_its_study(
    head: ExperimentFactory[NanoGptLoop.Config],
    tail: ExperimentFactory[NanoGptLoop.Config],
) -> None:
    after = head()
    assert after.experiment_name == tail().experiment_name == head.__name__
    assert after.study_name == "shakespeare_char_head"
    assert after.dataset.splits == [("val", 0.1), ("train", 0.9)]
    assert {p.split("[")[0] for p in _changed(tail(), after)} == {
        "study_name",
        "dataset.splits",
    }


@pytest.mark.parametrize(
    ("scored", "source"),
    list(
        zip(
            (
                protocols.exp005,
                protocols.exp006,
                protocols.exp007,
                protocols.exp008,
                protocols.exp009,
                protocols.exp010,
                protocols.exp011,
                protocols.exp012,
                protocols.exp013,
                protocols.exp014,
            ),
            LADDER + HEAD,
            strict=True,
        ),
    ),
)
def test_a_strided_fork_scores_its_source_s_validation_strided_and_trains_nothing(
    scored: ExperimentFactory[NanoGptLoop.Config],
    source: ExperimentFactory[NanoGptLoop.Config],
) -> None:
    after = scored()
    assert after.eval_only
    assert after.study_name == source().study_name
    assert after.dataset.splits == source().dataset.splits
    val = after.dataset.scorers["val"]
    assert isinstance(val, StridedWindows.Config)
    assert (val.context, val.stride, val.batch_size) == (-1, -1, -1)
    assert isinstance(after.dataset.scorers["train"], RandomWindows.Config)
    assert {p.split(".")[0] for p in _changed(source(), after)} == {
        "eval_only",
        "dataset",
    }
    assert all(
        p.startswith("dataset.scorers") for p in _changed(source(), after) if "." in p
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
