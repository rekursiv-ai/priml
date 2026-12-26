"""Tests for the CLRS data: generator order, streams, passes, and the staged test set."""

from __future__ import annotations

from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final

import numpy as np
import pytest

from priml.baselines.clrs import data as data_module
from priml.baselines.clrs.data import TASKS, Clrs, Task, as_batch, processed_spec
from priml.baselines.clrs.model import Probe
from priml.baselines.clrs.samplers_test import render_batch
from priml.baselines.clrs.specs import SPECS, Stage, Type
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from pathlib import Path


TEST_SAMPLES: Final = 3


def _config(**fields: object) -> Clrs.Config:
    config = Clrs.Config()
    config.train_lengths = [2, 3]
    config.val_length = 3
    config.batch_size = 4
    config.eval_batch_size = 5
    config.max_steps_samples = 3
    config.update(SimpleNamespace(**fields))
    return config


def _data(**fields: object) -> Clrs:
    return _config(**fields).make()


def test_the_key_seed_is_the_generators_first_draw() -> None:
    data = _data(seed=3)
    assert data.key_seed == np.random.RandomState(3).randint(2**32)


def test_training_cycles_through_the_lengths() -> None:
    data = _data()
    nodes = [data.next_train().features.inputs[0].data.shape for _ in range(3)]
    assert nodes == [(4, 2), (4, 3), (4, 2)]
    batch = next(data.train_dataloader())
    assert data.train_steps == 4
    assert set(batch) == {"inputs", "hints", "lengths", "outputs"}


def test_a_validation_pass_reads_at_least_the_split_in_whole_batches() -> None:
    data = _data()
    assert data.val_samples == 64
    sizes = [b.outputs[0].data.shape[0] for b in data.eval_dataloader("val")]
    assert sizes == [5] * 13


def test_an_unknown_split_is_refused() -> None:
    with pytest.raises(ValueError, match="not 'Test'"):
        next(_data().eval_dataloader("Test"))


def test_generators_differ_by_seed_and_repeat_by_seed() -> None:
    first, again, other = _data(), _data(), _data(seed=0)
    a, b, c = (d.next_train().features.inputs for d in (first, again, other))
    assert all(np.array_equal(x.data, y.data) for x, y in zip(a, b, strict=True))
    assert not all(np.array_equal(x.data, y.data) for x, y in zip(a, c, strict=True))


def test_positions_are_redrawn_only_when_asked() -> None:
    pos = _data(random_pos=False).next_train().features.inputs[0]
    assert pos.name == "pos"
    assert pos.data.tolist() == [[0.0, 0.5]] * 4
    drawn = _data().next_train().features.inputs[0].data
    assert drawn.tolist() != [[0.0, 0.5]] * 4
    assert bool(np.all(np.diff(drawn, axis=1) > 0))


def test_string_matchers_train_on_five_quarters_of_the_longest_length() -> None:
    # The rule keys on the task's flag; BFS carrying it keeps the test small.
    data = _data(task=Task(name="bfs", haystack=True), train_lengths=[2, 4])
    assert len(data.train_streams) == 1
    assert data.next_train().features.inputs[0].data.shape == (4, 5)
    assert data.sampler_kwargs["length_needle"] == -8


def test_sparse_graphs_halve_the_edge_rates_and_needles_can_be_left_out() -> None:
    data = _data(task=TASKS["bridges"], length_needle=0)
    rates = data.sampler_kwargs["p"]
    assert isinstance(rates, tuple)
    assert rates[0] == pytest.approx(0.05)
    assert rates[-1] == pytest.approx(0.45)
    assert "length_needle" not in data.sampler_kwargs


def test_processed_spec_follows_the_flags() -> None:
    config = _config(task=TASKS["insertion_sort"])
    spec = processed_spec(config)
    assert spec["pred"] == (Stage.OUTPUT, spec["pred"][1], Type.PERMUTATION_POINTER)
    assert "pred_mask" in spec
    config.enforce_permutations = False
    assert processed_spec(config) is SPECS["insertion_sort"]
    search = _config(task=TASKS["binary_search"])
    assert processed_spec(search)["pred"][0] == Stage.INPUT
    search.enforce_pred_as_input = False
    assert "pred_h" in processed_spec(search)


def test_batches_follow_the_preprocessing_flags() -> None:
    sort = _data(task=TASKS["insertion_sort"], enforce_permutations=False)
    assert [p.type_ for p in sort.next_train().outputs] == [Type.SHOULD_BE_PERMUTATION]
    search = _data(task=TASKS["activity_selector"], enforce_pred_as_input=False)
    assert "pred_h" in [h.name for h in search.next_train().features.hints]
    moved = _data(task=TASKS["activity_selector"]).next_train().features
    assert "pred" in [p.name for p in moved.inputs]


def test_as_batch_converts_probes_and_lengths() -> None:
    feedback = _data().next_train()
    batch = as_batch(feedback)
    assert all(isinstance(p, Probe) for p in batch["inputs"])
    assert np.array_equal(batch["lengths"].numpy(), feedback.features.lengths)


def _stage(path: Path, records: dict[str, np.ndarray]) -> None:
    np.savez(path / "bfs_test.npz", allow_pickle=False, **records)


def _records() -> dict[str, np.ndarray]:
    """Three 2-node BFS trajectories of two hint steps, in the staged layout."""
    n, steps = 2, 2
    rows = np.arange(TEST_SAMPLES, dtype=np.float64)
    return {
        "input_pos": np.tile(np.array([0.0, 0.5]), (TEST_SAMPLES, 1)),
        "input_s": np.tile(np.array([1.0, 0.0]), (TEST_SAMPLES, 1)),
        "input_A": np.ones((TEST_SAMPLES, n, n)) * rows[:, None, None],
        "input_adj": np.ones((TEST_SAMPLES, n, n)),
        "hint_pi_h": np.zeros((TEST_SAMPLES, steps, n)),
        "hint_reach_h": np.ones((TEST_SAMPLES, steps, n)),
        "output_pi": np.zeros((TEST_SAMPLES, n)),
        "lengths": np.full(TEST_SAMPLES, steps, dtype=np.float64),
    }


def test_the_test_set_is_read_in_file_order_and_repeats(tmp_path: Path) -> None:
    _stage(tmp_path, _records())
    data = _data(working_dir=tmp_path, eval_batch_size=2)
    batches = list(data.eval_dataloader("test"))
    assert [b.outputs[0].data.shape[0] for b in batches] == [2, 1]
    first = batches[0]
    assert [p.name for p in first.features.inputs] == ["A", "adj", "pos", "s"]
    assert first.features.inputs[0].data[:, 0, 0].tolist() == [0.0, 1.0]
    assert first.features.hints[0].data.shape == (2, 2, 2)
    again = next(data.eval_dataloader("test"))
    assert again.features.inputs[0].data[:, 0, 0].tolist() == [0.0, 1.0]
    assert data.test is not None
    assert data.test[1] == TEST_SAMPLES


def test_a_missing_test_set_names_the_staging_script(tmp_path: Path) -> None:
    data = _data(working_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="prepare_data"):
        next(data.eval_dataloader("test"))


def test_a_staged_probe_of_the_wrong_stage_is_refused(tmp_path: Path) -> None:
    records = _records()
    records["hint_pos"] = records.pop("input_pos")
    _stage(tmp_path, records)
    with pytest.raises(ValueError, match="hint_pos names pos, a input probe"):
        next(_data(working_dir=tmp_path).eval_dataloader("test"))


@pytest.mark.parametrize(
    ("task", "lengths", "val_length"),
    [("bfs", [2, 3], 3), ("bridges", [2, 3], 3), ("naive_string_matcher", [6, 8], 10)],
)
def test_batches_match_the_golden(
    task: str,
    lengths: list[int],
    val_length: int,
    monkeypatch: pytest.MonkeyPatch,
    regenerate_golden: bool,
) -> None:
    """Pin the dummy batch, three training batches, and a validation batch.

    ``scripts/clrs_parity.py data`` proved every batch equal to the
    reference's at run.py's sizes; this golden pins the same code at a small
    one, for a plain, a sparse, and a string task (whose needle needs room).
    The string task's 64-fold validation set is drawn once, 64 times smaller:
    the multiplier has its own test.
    """
    monkeypatch.setattr(
        data_module,
        "NUM_SAMPLES_MULTIPLIER",
        MappingProxyType[str, int]({}),
    )
    needle = 0 if TASKS[task].haystack else -8
    data = _data(
        task=TASKS[task],
        train_lengths=lengths,
        val_length=val_length,
        length_needle=needle,
    )
    lines = render_batch("dummy", data.dummy_batch)
    for step in range(3):
        lines += render_batch(f"train {step}", data.next_train())
    lines += render_batch("val", next(data.eval_dataloader()))
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name=f"batches_{task}",
        rendered="\n".join(lines),
    )


def test_the_test_set_matches_the_golden(
    tmp_path: Path,
    regenerate_golden: bool,
) -> None:
    records = _records()
    # Hints [3 trajectories, 2 steps, 4 nodes]: a swapped axis changes the shape.
    records["hint_pi_h"] = np.arange(TEST_SAMPLES * 2 * 4.0).reshape(TEST_SAMPLES, 2, 4)
    records["hint_reach_h"] = records["hint_pi_h"] % 2
    _stage(tmp_path, records)
    data = _data(working_dir=tmp_path, eval_batch_size=2)
    lines: list[str] = []
    for index, batch in enumerate(data.eval_dataloader("test")):
        lines += render_batch(f"test {index}", batch)
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="batches_test",
        rendered="\n".join(lines),
    )


def test_validation_scales_by_the_tasks_sample_multiplier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        data_module,
        "NUM_SAMPLES_MULTIPLIER",
        MappingProxyType({"bfs": 3}),
    )
    assert _data().val_samples == 32 * 2 * 3


def test_the_test_set_refuses_pickled_arrays(tmp_path: Path) -> None:
    records: dict[str, np.ndarray] = {"lengths": np.array([object()], dtype=object)}
    np.savez(tmp_path / "bfs_test.npz", allow_pickle=True, **records)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        next(_data(working_dir=tmp_path).eval_dataloader("test"))


def test_the_state_is_the_pass_timer() -> None:
    data = _data()
    state = data.state_dict()
    assert set(state) == {"timer_epoch"}
    data.load_state_dict(state)
    assert data.state_dict() == state


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
