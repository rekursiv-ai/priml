"""Check dream evaluation: graphed-order rollouts, features, comparisons, and outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict, cast
from unittest import mock

import base64
import dataclasses
import hashlib
import inspect
import itertools
import json
import math
import re
import statistics
import sys
import time

from treekle import PlainTree, from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.accelerator import cuda_calls_on
from priml.baselines.craftax.world_model.archive import (
    Episode,
    EpisodeSummary,
    ManifestLine,
    Receipt,
    Span,
    write_shard,
)
from priml.baselines.craftax.world_model.batch import Segment
from priml.baselines.craftax.world_model.dream import Rollout, dream
from priml.baselines.craftax.world_model.engine import (
    Control,
    Decision,
    Engine,
    GraphedStep,
    Outcome,
    Prefix,
    StartResult,
)
from priml.baselines.craftax.world_model.experiments import WorldModelLoop, exp_smoke
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import dream_eval
from priml.baselines.craftax.world_model.scripts.engine_checks import segment_prefix
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.testing import (
    ScriptedCuda,
    random_segment,
    small_schema,
    tiny_model,
)
from priml.baselines.craftax.world_model.viewer.bundle import Manifest
from priml.baselines.craftax.world_model.viewer.exact import read_manifest


if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from priml.baselines.craftax.world_model.model import WorldModel


HORIZONS = (2, 4)

_COMPARED_HEAD: dict[str, PlainTree] = {
    "episodes": {"real": 4, "dream": 8},
    "decisions": {"real": 4.0, "dream": 8.0},
    "horizons": [1],
    "distinguishable": [],
}
"""What the real ``compare`` answered in the pre-death bundle test, its statistics left out."""


def aux_frame(**values: int) -> torch.Tensor:
    """Return one frame's aux values: attributes 1, facing down, the rest 0 unless given."""
    merged = {
        "dexterity": 1,
        "strength": 1,
        "intelligence": 1,
        "facing_down": 1,
        "health": 180,
        "food": 9,
        "drink": 9,
        "energy": 9,
    } | values
    names = craftax_schema().scalar_names
    return torch.tensor([merged.get(name, 0) for name in names], dtype=torch.int16)


def board(seed: int) -> torch.Tensor:
    """Return a visible 99-cell board with random blocks and no mobs."""
    generator = torch.Generator().manual_seed(seed)
    cells = torch.zeros(99, 8, dtype=torch.uint8)
    cells[:, 0] = torch.randint(2, 30, (99,), generator=generator).to(torch.uint8)
    cells[:, 1] = 1
    cells[:, 2] = 1
    return cells


def shifted_left(cells: torch.Tensor, *, seed: int) -> torch.Tensor:
    """Return the view after a move left: every column moves one to the right."""
    grid = cells.view(9, 11, 8).clone()
    grid[:, 1:] = cells.view(9, 11, 8)[:, :-1]
    grid[:, 0] = board(seed).view(9, 11, 8)[:, 0]
    return grid.view(99, 8)


def played_segment(*, terminal: bool) -> Segment:
    """Return four decisions: collect wood, descend, craft a pickaxe, move left.

    The move is consistent with the board; with ``terminal`` the last decision
    dies, otherwise the frame after it exists.
    """
    first = board(0)
    frames = [first, first, board(1), board(1)]
    frames.append(shifted_left(frames[-1], seed=2))
    aux = [
        aux_frame(),
        aux_frame(wood=1),
        aux_frame(wood=1, floor=1, xp=1),
        aux_frame(wood=0, pickaxe=1, floor=1, xp=1),
        aux_frame(pickaxe=1, floor=1, xp=1, facing_down=0, facing_left=1),
    ]
    decisions = 4
    kept = decisions if terminal else decisions + 1
    return Segment(
        cells=torch.stack(frames[:kept]),
        aux=torch.stack(aux[:kept]),
        actions=torch.tensor([5, 18, 11, 1], dtype=torch.uint8),
        reward=torch.tensor([1, 2, 1, -1 if terminal else 0], dtype=torch.int16),
        done=torch.tensor([False, False, False, terminal]),
        starts_episode=True,
    )


def check(features: dream_eval.Features, name: str) -> tuple[int, int]:
    """Return a validity check's violations and opportunities."""
    row = features.checks[dream_eval.CHECKS.index(name)]
    return int(row[0]), int(row[1])


def test_rollout_in_graphed_order_equals_dream() -> None:
    schema = small_schema()
    model = tiny_model(schema, global_layers=2)
    prefixes = [segment_prefix(random_segment(schema, 3, seed=1)), None]
    actions = torch.tensor([[1, 2, 3], [3, 2, 1]])
    runs: list[Rollout] = []
    with torch.inference_mode():
        for use_dream in (True, False):
            engine = Engine(
                model,
                rows=2,
                t_max=8,
                generator=torch.Generator().manual_seed(4),
            )
            if use_dream:
                runs.append(
                    dream(engine, decisions=3, prefixes=prefixes, actions=actions),
                )
            else:
                runs.append(
                    dream_eval.rollout(
                        engine,
                        engine.step,
                        decisions=3,
                        prefixes=prefixes,
                        actions=actions,
                    ),
                )
    for field in dataclasses.fields(Rollout):
        expected, actual = (
            cast("torch.Tensor", getattr(run, field.name)) for run in runs
        )
        assert torch.equal(expected, actual), field.name


def test_rollout_from_new_worlds_equals_dream() -> None:
    model = tiny_model(small_schema())
    with torch.inference_mode():
        engines = [
            Engine(model, rows=2, t_max=16, generator=torch.Generator().manual_seed(2))
            for _ in range(2)
        ]
        runs = [
            dream(engines[0], decisions=4),
            dream_eval.rollout(engines[1], engines[1].step, decisions=4),
        ]
    assert bool(runs[0].done.any())
    for field in dataclasses.fields(Rollout):
        expected, actual = (
            cast("torch.Tensor", getattr(run, field.name)) for run in runs
        )
        assert torch.equal(expected, actual), field.name


def test_rollout_samples_actions_given_as_negative() -> None:
    model = tiny_model(small_schema())
    runs: list[Rollout] = []
    with torch.inference_mode():
        for actions in (None, torch.tensor([[-1] * 4, [5] * 4])):
            engine = Engine(
                model,
                rows=2,
                t_max=16,
                generator=torch.Generator().manual_seed(9),
            )
            runs.append(
                dream_eval.rollout(engine, engine.step, decisions=4, actions=actions),
            )
    free, mixed = runs
    assert mixed.action[1].tolist() == [5] * 4
    assert torch.equal(mixed.action[0], free.action[0])
    assert torch.equal(mixed.cells[0], free.cells[0])


def test_teacher_forces_every_act_job_of_its_rows() -> None:
    schema = small_schema()
    model = tiny_model(schema)
    real = random_segment(schema, 4, seed=3)
    teacher = dream_eval.Teacher(
        rows=torch.tensor([True, False]),
        outcome=Outcome(
            reward=real.reward[None].expand(2, -1),
            done=real.done[None].expand(2, -1),
            cells=real.cells[None, 1:].expand(2, -1, -1, -1),
            aux=real.aux[None, 1:].expand(2, -1, -1),
        ),
    )
    actions = torch.stack([real.actions.long(), torch.full((4,), -1)])
    # A prefix of no decisions after ``start`` shows the real first frame.
    prefix = Prefix(
        cells=real.cells[None, :1],
        aux=real.aux[None, :1],
        actions=real.actions[None, :0],
        starts_episode=True,
    )
    with torch.inference_mode():
        engine = Engine(
            model,
            rows=2,
            t_max=16,
            generator=torch.Generator().manual_seed(1),
        )
        result = dream_eval.rollout(
            engine,
            engine.step,
            decisions=4,
            prefixes=[prefix, None],
            actions=actions,
            teacher=teacher,
        )
    assert torch.equal(result.cells[0], real.cells)
    assert torch.equal(result.aux[0], real.aux)
    assert torch.equal(result.reward[0], real.reward)
    assert torch.equal(result.action[0], real.actions)
    logp = torch.cat(
        [result.action_logp[0], result.reward_logp[0], result.frame_logp[0].flatten()],
    )
    assert bool(torch.isfinite(logp).all())
    assert bool((result.frame_logp[0, 1:] < 0).all())
    assert not torch.equal(result.cells[1, 1:], real.cells[1:])


def test_episode_features_of_a_played_death() -> None:
    features = dream_eval.episode_features(
        played_segment(terminal=True),
        horizons=HORIZONS,
    )
    assert features.length == 4
    assert features.died
    assert features.floor_first[:3].tolist() == [0, 1, -1]
    assert features.returns.tolist() == [3.0, 3.0]
    assert int(features.actions.sum()) == 4
    assert int(features.actions[1, 11]) == 1
    events = dict(zip(dream_eval.EVENTS, features.events.tolist(), strict=True))
    assert events["collect_wood"] == 0
    assert events["wood_pickaxe"] == 2
    assert events["gain_xp"] == 1
    assert events["take_damage"] == -1
    assert check(features, "move_inconsistent") == (0, 0)
    for name in (
        "floor_change_without_ladder",
        "xp_without_descend",
        "pickaxe_without_craft",
        "material_without_do",
    ):
        assert check(features, name) == (0, 1), name
    assert check(features, "illegal_action")[1] == 4
    assert int(features.aux[dream_eval.FIELDS.index("wood")].sum()) == 4


def test_episode_features_check_moves_and_hud_rules() -> None:
    censored = played_segment(terminal=False)
    features = dream_eval.episode_features(censored, horizons=HORIZONS)
    assert not features.died
    assert features.length == 4
    assert check(features, "move_inconsistent") == (0, 1)
    assert check(features, "facing_wrong") == (0, 1)
    broken = dataclasses.replace(
        censored,
        cells=torch.cat([censored.cells[:-1], board(7)[None]]),
        actions=torch.tensor([0, 0, 11, 1], dtype=torch.uint8),
    )
    features = dream_eval.episode_features(broken, horizons=HORIZONS)
    assert check(features, "move_inconsistent") == (1, 1)
    assert check(features, "floor_change_without_ladder") == (1, 1)
    assert check(features, "xp_without_descend") == (1, 1)
    assert check(features, "inventory_change_on_move")[0] == 1


def test_episode_features_flag_invalid_cells_and_values_over_their_maximum() -> None:
    segment = played_segment(terminal=False)
    cells = segment.cells.clone()
    cells[3, 10] = torch.tensor([0, 0, 0, 0, 3, 0, 0, 0])
    aux = segment.aux.clone()
    aux[2, dream_eval.FIELDS.index("health")] = 200
    features = dream_eval.episode_features(
        dataclasses.replace(segment, cells=cells, aux=aux),
        horizons=HORIZONS,
    )
    assert check(features, "invalid_frame") == (1, 5)
    assert check(features, "over_maximum") == (1, 5)


def test_compare_finds_nothing_between_equal_samples() -> None:
    real = [
        dream_eval.episode_features(played_segment(terminal=True), horizons=HORIZONS),
    ] * 6
    result = dream_eval.compare(
        real,
        real,
        horizons=HORIZONS,
        resamples=64,
        permutations=64,
        seed=0,
    )
    died = from_plain(
        from_plain(result["died_by"], dict[str, object])["4"],
        dict[str, object],
    )
    assert not died["distinguishable"]
    actions = from_plain(
        from_plain(result["actions"], dict[str, object])["all"],
        dict[str, object],
    )
    assert from_plain(actions["tv"], float) == 0.0
    assert from_plain(result["distinguishable"], list[str]) == []


def test_compare_separates_deaths_from_survivals() -> None:
    real, dream_side = (
        [dream_eval.episode_features(played_segment(terminal=t), horizons=HORIZONS)] * 8
        for t in (False, True)
    )
    result = dream_eval.compare(
        real,
        dream_side,
        horizons=HORIZONS,
        resamples=64,
        permutations=64,
        seed=0,
    )
    died = from_plain(
        from_plain(result["died_by"], dict[str, object])["4"],
        dict[str, object],
    )
    assert (
        from_plain(from_plain(died["real"], dict[str, object])["value"], float) == 0.0
    )
    assert (
        from_plain(from_plain(died["dream"], dict[str, object])["value"], float) == 1.0
    )
    assert died["distinguishable"]
    assert "died_by/4" in from_plain(result["distinguishable"], list[str])


def test_permutation_tv_detects_a_shifted_distribution() -> None:
    real = torch.tensor([[9.0, 1.0]] * 10)
    same = dream_eval.permutation_tv(
        real,
        real,
        permutations=200,
        generator=torch.Generator().manual_seed(0),
    )
    other = dream_eval.permutation_tv(
        real,
        torch.tensor([[1.0, 9.0]] * 10),
        permutations=200,
        generator=torch.Generator().manual_seed(0),
    )
    assert same["tv"] == 0.0
    assert from_plain(same["p_value"], float) == 1.0
    assert from_plain(other["tv"], float) == pytest.approx(0.8)
    assert from_plain(other["p_value"], float) < 0.05


def test_ratio_interval_pools_units_and_brackets_the_ratio() -> None:
    entry, draws = dream_eval.ratio_interval(
        torch.tensor([1.0, 3.0, 2.0, 6.0]),
        torch.tensor([10.0, 10.0, 10.0, 10.0]),
        resamples=256,
        generator=torch.Generator().manual_seed(0),
    )
    assert entry["value"] == pytest.approx(0.3)
    low, high = from_plain(entry["low"], float), from_plain(entry["high"], float)
    assert 0.1 <= low < 0.3 < high <= 0.6
    assert draws.shape == (256,)
    empty, _ = dream_eval.ratio_interval(
        torch.zeros(2),
        torch.zeros(2),
        resamples=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert empty["value"] is None


def test_compare_ratio_takes_the_second_sample_minus_the_first() -> None:
    generator = torch.Generator().manual_seed(0)
    entry = dream_eval.compare_ratio(
        torch.tensor([1.0, 2.0, 1.0]),
        torch.full((3,), 10.0),
        torch.tensor([3.0, 3.0]),
        torch.full((2,), 10.0),
        resamples=64,
        generator=generator,
    )
    assert from_plain(entry["real"], dict[str, object])["value"] == pytest.approx(
        4 / 30,
    )
    assert from_plain(entry["dream"], dict[str, object])["value"] == pytest.approx(0.3)
    diff = from_plain(entry["diff"], dict[str, object])
    assert diff["value"] == pytest.approx(0.3 - 4 / 30)
    assert diff["low"] == pytest.approx(0.3 - 0.2)
    assert diff["high"] == pytest.approx(0.2)
    empty = dream_eval.compare_ratio(
        torch.ones(1),
        torch.zeros(1),
        torch.ones(1),
        torch.ones(1),
        resamples=4,
        generator=generator,
    )
    assert empty["diff"] is None
    assert empty["p_value"] is None


@pytest.mark.parametrize("resamples", [1, 2, 64])
def test_compare_ratio_p_value_is_the_normal_tail_of_the_resampled_difference(
    resamples: int,
) -> None:
    # Float64 sums, as the expected difference below is computed.
    wide = torch.float64
    real = (
        torch.tensor([1.0, 2.0, 1.0], dtype=wide),
        torch.full((3,), 10.0, dtype=wide),
    )
    dream = (torch.tensor([1.0, 2.0], dtype=wide), torch.full((2,), 10.0, dtype=wide))
    drawn = torch.Generator().manual_seed(0)
    _, real_draws = dream_eval.ratio_interval(
        *real,
        resamples=resamples,
        generator=drawn,
    )
    _, dream_draws = dream_eval.ratio_interval(
        *dream,
        resamples=resamples,
        generator=drawn,
    )
    entry = dream_eval.compare_ratio(
        *real,
        *dream,
        resamples=resamples,
        generator=torch.Generator().manual_seed(0),
    )
    spread = float((dream_draws - real_draws).std()) if resamples > 1 else 0.0
    value = 0.15 - 4 / 30
    expected = math.erfc(value / (spread * 2**0.5)) if spread else 0.0
    assert entry["p_value"] == pytest.approx(expected, rel=1e-12, abs=0)
    assert 0 < expected < 1 or resamples == 1


def test_compare_ratio_tells_equal_samples_and_counts_a_sample_of_one() -> None:
    real = (torch.tensor([1.0, 2.0, 1.0]), torch.full((3,), 10.0))
    same = dream_eval.compare_ratio(
        *real,
        *real,
        resamples=8,
        generator=torch.Generator().manual_seed(0),
    )
    assert same["p_value"] == 1.0
    single = dream_eval.compare_ratio(
        torch.tensor([0.5]),
        torch.tensor([1.0]),
        torch.tensor([0.25]),
        torch.tensor([1.0]),
        resamples=4,
        generator=torch.Generator().manual_seed(0),
    )
    assert from_plain(single["diff"], dict[str, object])["value"] == -0.25


def test_sampling_engine_steps_eagerly_where_the_device_graphs_nothing() -> None:
    model = tiny_model(small_schema())
    engine, step = dream_eval.sampling_engine(
        model,
        rows=2,
        t_max=16,
        seed=3,
        graphing=cuda_calls_on,
    )
    assert engine.rows == 2
    assert engine.t_max == 16
    assert engine.generator.initial_seed() == 3
    assert step == engine.step


def test_sampling_engine_steps_eagerly_from_a_generator_on_its_models_device() -> None:
    """A meta model's generator is asked of the meta device, which has none."""
    model = tiny_model(small_schema()).to("meta")
    with pytest.raises(RuntimeError, match="META device type not an accelerator"):
        dream_eval.sampling_engine(
            model,
            rows=2,
            t_max=16,
            seed=3,
            graphing=partial(_record_device, [], None),
        )


def test_sampling_engine_graphs_on_its_devices_seeded_default_generator() -> None:
    """Where the device graphs, the engine samples from its default generator, seeded."""
    model = tiny_model(small_schema())
    cuda = ScriptedCuda(generator=torch.Generator().manual_seed(99))
    asked: list[torch.device] = []
    engine, step = dream_eval.sampling_engine(
        model,
        rows=2,
        t_max=16,
        seed=3,
        graphing=partial(_record_device, asked, cuda.calls()),
    )
    assert asked == [model.start.device]
    # Once to seed it, once by ``GraphedStep``, which refuses any other.
    assert cuda.devices == [model.start.device] * 2
    assert engine.generator is cuda.generator
    assert engine.generator.initial_seed() == 3
    assert isinstance(step, GraphedStep)
    assert [graph.captures for graph in cuda.graphs] == [1, 1, 1]


def _record_device[T](asked: list[torch.device], calls: T, device: torch.device) -> T:
    """Return ``calls`` for any device; record which one was asked for."""
    asked.append(device)
    return calls


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")
def test_sampling_engine_seeds_its_models_device_not_the_current_one() -> None:
    assert torch.cuda.current_device() == 0
    model = tiny_model(small_schema()).to("cuda:1")
    generator = torch.cuda.default_generators[model.start.device.index or 0]
    generator.manual_seed(99)
    engine, _ = dream_eval.sampling_engine(
        model,
        rows=2,
        t_max=16,
        seed=3,
        graphing=cuda_calls_on,
    )
    assert engine.generator is generator
    assert generator.initial_seed() == 3


@pytest.mark.parametrize(
    ("rows", "prefix", "message"),
    [
        (5, 2, "rows / 2 = 2.5 windows; arm 3's validation episodes give 2 of 2 + 3"),
        (4, 20, "rows / 2 = 2 windows; arm 3's validation episodes give 0 of 20 + 3"),
    ],
)
def test_evaluate_refuses_too_few_windows_before_generating(
    tmp_path: Path,
    rows: int,
    prefix: int,
    message: str,
) -> None:
    _write_val_archive(tmp_path / "archive")
    output = tmp_path / "dreams"
    with pytest.raises(
        ValueError,
        match=re.escape(f"Continuations need {message} decisions."),
    ):
        dream_eval.evaluate(
            tiny_model(craftax_schema()),
            archive=tmp_path / "archive",
            output=output,
            rows=rows,
            t_max=16,
            decisions=4,
            prefix=prefix,
            continuation=3,
            horizons=HORIZONS,
            seed=0,
            resamples=16,
            permutations=16,
        )
    assert not output.exists()


def test_first_finds_each_columns_first_true_row_or_none() -> None:
    mask = torch.tensor([[False, True, False], [True, True, False]])
    assert dream_eval._first(mask).tolist() == [1, 0, -1]
    assert dream_eval._first(torch.zeros(0, 3, dtype=torch.bool)).tolist() == [-1] * 3


def test_free_summary_counts_first_episodes_that_ended_without_a_death() -> None:
    done = torch.tensor([[False, True, False], [False, False, False]])
    free = Rollout(
        cells=torch.zeros(2, 4, 99, 8, dtype=torch.uint8),
        aux=torch.zeros(2, 4, 51, dtype=torch.int16),
        # Frame 0 starts each row's episode; a done starts the next frame's.
        starts=torch.cat([torch.ones(2, 1, dtype=torch.bool), done], dim=1),
        frame_logp=torch.zeros(2, 4, 150),
        invalid=torch.zeros(2, 4, 99, dtype=torch.bool),
        action=torch.zeros(2, 3, dtype=torch.uint8),
        reward=torch.zeros(2, 3, dtype=torch.int16),
        done=done,
        action_logp=torch.zeros(2, 3),
        reward_logp=torch.zeros(2, 3),
        done_logp=torch.zeros(2, 3),
    )
    summary = dream_eval._free_summary(free)
    assert summary["deaths"] == 0
    assert summary["first_episode_ended"] == 1


def test_free_choices_are_the_typical_longest_deepest_and_dying_episodes() -> None:
    features = [
        _features(5, floors=1),
        _features(9, reward=5.0),
        _features(20, reward=1.0),
        _features(20, reward=3.0),
        _features(10, floors=3),
        _features(11, floors=3),
        _features(3, died=True),
        _features(6, died=True),
        _features(12, died=True),
    ]
    chosen = {"typical": 4, "longest": 3, "deepest_floor": 5}
    assert dream_eval._free_choices(features) == {**chosen, "death": 7}
    assert dream_eval._free_choices(features[:6]) == chosen


def test_holm_marks_the_tests_its_step_down_puts_below_alpha() -> None:
    tests: list[tuple[str, dict[str, PlainTree]]] = [
        ("a", {"p_value": 0.04}),
        ("b", {"p_value": 1 / 64}),
        ("c", {"p_value": None}),
        ("d", {"p_value": 0.025}),
    ]
    assert dream_eval._holm(tests, alpha=0.05) == ["b"]
    marks = [(e.get("p_holm"), e.get("distinguishable")) for _, e in tests]
    assert marks == [(0.05, False), (0.046875, True), (None, None), (0.05, False)]


def _features(
    length: int,
    *,
    floors: int = 2,
    reward: float = 0.0,
    died: bool = False,
) -> dream_eval.Features:
    """Return the features of an episode of ``length`` decisions over its first ``floors``."""
    floor_first = torch.full((9,), -1, dtype=torch.long)
    floor_first[:floors] = torch.arange(floors)
    empty = torch.zeros(0)
    return dream_eval.Features(
        length=length,
        died=died,
        reward=reward,
        floor_first=floor_first,
        returns=empty,
        actions=empty,
        aux=empty,
        events=empty,
        checks=empty,
        health_delta=empty,
    )


def test_main_samples_in_float32_off_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"")
    dtypes: list[torch.dtype] = []

    def evaluate(model: WorldModel, **kwargs: object) -> dict[str, PlainTree]:
        del kwargs
        dtypes.append(model.start.dtype)
        return {"comparison": {"distinguishable": []}}

    monkeypatch.setattr(dream_eval, "load_world_model", tiny_trained)
    monkeypatch.setattr(dream_eval, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *("dream_eval.py", str(checkpoint), "--archive", str(tmp_path)),
            *("--output", str(tmp_path / "out"), "--device", "cpu"),
        ],
    )
    assert dream_eval.main() == 0
    assert dtypes == [torch.float32]


def test_main_records_the_checkpoints_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"weights" * 3)
    seen: list[Mapping[str, PlainTree]] = []

    def evaluate(model: WorldModel, **kwargs: object) -> dict[str, PlainTree]:
        del model
        provenance = kwargs["provenance"]
        assert isinstance(provenance, Mapping)
        seen.append(cast("Mapping[str, PlainTree]", provenance))
        return {"comparison": {"distinguishable": []}}

    monkeypatch.setattr(dream_eval, "load_world_model", tiny_trained)
    monkeypatch.setattr(dream_eval, "evaluate", evaluate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *("dream_eval.py", str(checkpoint), "--archive", str(tmp_path)),
            *("--output", str(tmp_path / "out"), "--device", "cpu"),
        ],
    )
    assert dream_eval.main() == 0
    (provenance,) = seen
    digest = hashlib.sha256(b"weights" * 3).hexdigest()
    assert provenance["checkpoint_sha256"] == digest


@pytest.mark.parametrize(
    ("decisions", "prefixes", "match"),
    [(0, 0, "decisions=0 must be positive"), (2, 1, "Got 1 prefixes for 2 rows")],
)
def test_rollout_refuses_no_decisions_and_a_prefix_per_row_short(
    decisions: int,
    prefixes: int,
    match: str,
) -> None:
    schema = small_schema()
    engine = Engine(
        tiny_model(schema),
        rows=2,
        t_max=8,
        generator=torch.Generator().manual_seed(0),
    )
    with pytest.raises(ValueError, match=match):
        dream_eval.rollout(
            engine,
            engine.step,
            decisions=decisions,
            prefixes=[segment_prefix(random_segment(schema, 2, seed=0))] * prefixes,
        )


@pytest.fixture(scope="module")
def evaluation_inputs(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[WorldModel, Path]:
    """Share immutable validation episodes and evaluation weights across output checks."""
    archive = tmp_path_factory.mktemp("dream-evaluation") / "archive"
    _write_val_archive(archive, lengths=(5, 6, 7, 8))
    return tiny_model(craftax_schema()), archive


def test_evaluate_bundles_a_pre_death_continuation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    without_decoding(monkeypatch, dream_eval)
    # The free-running comparison's statistics (91 KB here) feed no bundle, and the
    # comparison has its own tests: a stand-in takes the same call and answers its head.
    monkeypatch.setattr(dream_eval, "compare", _compared_head)
    model, archive = evaluation_inputs
    stats = dream_eval.evaluate(
        model,
        archive=archive,
        output=tmp_path / "dreams",
        rows=8,
        t_max=8,
        decisions=1,
        prefix=2,
        continuation=1,
        horizons=(1,),
        seed=0,
        resamples=4,
        permutations=2,
    )
    bundles = from_plain(stats["bundles"], list[dict[str, object]])
    (death,) = [b for b in bundles if b["name"] == "continuation-recorded_pre_death"]
    continuation = from_plain(stats["continuation"], dict[str, object])
    windows = from_plain(continuation["windows"], list[dict[str, object]])
    assert next(w["kind"] for w in windows) == "pre_death"
    model_actions = from_plain(continuation["model_actions"], dict[str, object])
    assert model_actions["checkpoints"] == [1]
    assert death["window"] == windows[0]["name"]
    assert death["row"] == len(windows)
    path = from_plain(death["path"], str)
    manifest = json_loads((Path(path) / "manifest.json").read_text(), dict[str, object])
    assert manifest["provenance"] == (
        "World model, open-loop from a held-out validation prefix; "
        "recorded actions forced."
    )
    assert stats["comparison"] == _COMPARED_HEAD


def test_divergence_finds_the_first_differing_frame() -> None:
    real = played_segment(terminal=False)
    cells = real.cells.clone()
    cells[3, 5, 0] += 1
    dreamed = dataclasses.replace(real, cells=cells)
    result = dream_eval.divergence(
        [dreamed, real],
        [real, real],
        checkpoints=(1, 3),
        resamples=32,
        seed=0,
    )
    first = from_plain(result["first_divergence"], dict[str, object])
    assert from_plain(first["frame"], list[object]) == [3, None]
    exact = from_plain(result["frame_exact"], dict[str, object])
    assert from_plain(from_plain(exact["1"], dict[str, object])["value"], float) == 1.0
    assert from_plain(from_plain(exact["3"], dict[str, object])["value"], float) == 0.5
    reward = from_plain(result["reward"], dict[str, object])
    assert from_plain(reward["compared"], int) == 8
    agreement = from_plain(reward["agreement"], dict[str, object])
    assert from_plain(agreement["value"], float) == 1.0
    assert from_plain(first["board"], list[object]) == [3, None]
    assert from_plain(first["hud"], list[object]) == [None, None]
    fields = from_plain(result["board_field_mismatch"], dict[str, object])
    at_three = from_plain(fields["3"], list[float])
    assert at_three[0] == pytest.approx(0.5 / 99)
    assert at_three[1:] == [0.0] * 7


def test_divergence_counts_every_frame_after_an_early_end_as_differing() -> None:
    real = played_segment(terminal=False)
    ended = Segment(
        cells=real.cells[:2],
        aux=real.aux[:2],
        actions=real.actions[:2],
        reward=torch.tensor([1, -1], dtype=torch.int16),
        done=torch.tensor([False, True]),
        starts_episode=True,
    )
    result = dream_eval.divergence(
        [ended, real],
        [real, real],
        checkpoints=(1, 3),
        resamples=32,
        seed=0,
    )
    for name in ("board_mismatch", "hud_mismatch"):
        table = from_plain(result[name], dict[str, object])
        at_one, at_three = (from_plain(table[k], dict[str, object]) for k in ("1", "3"))
        assert at_three["n"] == 2, name
        assert from_plain(at_one["value"], float) == 0.0, name
        assert from_plain(at_three["value"], float) == 0.5, name
    assert from_plain(result["ended"], dict[str, object]) == {"1": 0, "3": 1}
    per_pair = from_plain(result["per_pair"], dict[str, object])
    board = from_plain(per_pair["board_mismatch"], dict[str, object])
    assert from_plain(board["1"], list[float]) == [0.0, 0.0]
    assert from_plain(board["3"], list[float]) == [1.0, 0.0]
    exact = from_plain(per_pair["frame_exact"], dict[str, object])
    assert from_plain(exact["3"], list[float]) == [0.0, 1.0]
    first = from_plain(result["first_divergence"], dict[str, object])
    assert from_plain(first["frame"], list[object]) == [2, None]
    fields = from_plain(result["board_field_mismatch"], dict[str, object])
    assert from_plain(fields["3"], list[float]) == [0.5] * 8


def test_divergence_counts_an_end_only_at_steps_the_real_continuation_holds() -> None:
    real = played_segment(terminal=False)
    short = Segment(
        cells=real.cells[:2],
        aux=real.aux[:2],
        actions=real.actions[:2],
        reward=torch.tensor([1, -1], dtype=torch.int16),
        done=torch.tensor([False, True]),
        starts_episode=True,
    )
    shorter = Segment(
        cells=real.cells[:1],
        aux=real.aux[:1],
        actions=real.actions[:1],
        reward=torch.tensor([-1], dtype=torch.int16),
        done=torch.tensor([True]),
        starts_episode=True,
    )
    result = dream_eval.divergence(
        [shorter, real],
        [short, real],
        checkpoints=(1, 3),
        resamples=32,
        seed=0,
    )
    assert from_plain(result["ended"], dict[str, object]) == {"1": 1, "3": 0}
    board = from_plain(result["board_mismatch"], dict[str, object])
    assert from_plain(board["1"], dict[str, object])["n"] == 2
    assert from_plain(board["3"], dict[str, object])["n"] == 1
    per_pair = from_plain(
        from_plain(result["per_pair"], dict[str, object])["board_mismatch"],
        dict[str, object],
    )
    assert from_plain(per_pair["3"], list[object]) == [None, 0.0]


def test_teacher_nll_counts_each_real_decision_once() -> None:
    real = played_segment(terminal=True)
    frames = len(real.cells) + 1
    # One rollout row, for the one real segment ``teacher_nll`` scores it against.
    rollout = Rollout(
        cells=torch.zeros(1, frames, 99, 8, dtype=torch.uint8),
        aux=torch.zeros(1, frames, 51, dtype=torch.int16),
        starts=torch.tensor([[False, False, False, False, True]]),
        frame_logp=torch.full((1, frames, 150), -0.01),
        invalid=torch.zeros(1, frames, 99, dtype=torch.bool),
        action=real.actions[None],
        reward=real.reward[None],
        done=real.done[None],
        action_logp=torch.full((1, 4), -1.0),
        reward_logp=torch.full((1, 4), -0.5),
        done_logp=torch.full((1, 4), -0.25),
    )
    result = dream_eval.teacher_nll(rollout, [real], resamples=16, seed=0)
    nats = from_plain(result["nats_per_decision"], dict[str, object])
    expected = (4 * 1.75 + 3 * 1.5) / 4
    assert from_plain(nats["value"], float) == pytest.approx(expected)
    assert from_plain(result["decisions"], int) == 4


def test_truncate_keeps_the_frame_after_a_decision_that_did_not_end() -> None:
    episode = _episode(played_segment(terminal=True))
    cut = dream_eval.truncate(episode, decisions=2)
    assert len(cut.actions) == 2
    assert torch.equal(cut.cells, episode.cells[:3])
    whole = dream_eval.truncate(episode, decisions=10)
    assert len(whole.actions) == len(whole.cells) == 4
    assert bool(whole.done[-1])


@pytest.mark.parametrize("origin", [b"", b"branch state"])
def test_a_cut_at_decision_0_starts_an_episode_only_from_its_worlds_reset(
    origin: bytes,
) -> None:
    """A branch begins mid-episode: its decision 0 continues, as training reads it."""
    segment = played_segment(terminal=True)
    episode = dataclasses.replace(_episode(segment), origin=origin)
    leading = dream_eval.truncate(episode, decisions=2)
    assert leading.starts_episode == (not origin)
    assert torch.equal(leading.actions, segment.actions[:2])
    cut = dream_eval.window(
        episode,
        anchor=0,
        prefix=2,
        decisions=5,
        kind="k",
        name="e",
    )
    assert cut.prefix.starts_episode == (not origin)
    assert torch.equal(cut.prefix.actions[0], segment.actions[:2])
    assert torch.equal(cut.real.actions, segment.actions[2:])


def test_window_cuts_a_prefix_and_its_real_continuation() -> None:
    episode = _episode(played_segment(terminal=True))
    cut = dream_eval.window(
        episode,
        anchor=1,
        prefix=1,
        decisions=5,
        kind="k",
        name="e",
    )
    assert cut.name == "e@1"
    assert not cut.prefix.starts_episode
    assert torch.equal(cut.prefix.cells[0], episode.cells[1:3])
    assert torch.equal(cut.prefix.actions[0], episode.actions[1:2])
    assert torch.equal(cut.real.cells, episode.cells[2:])
    assert cut.real.actions.tolist() == [11, 1]
    assert cut.real.done.tolist() == [False, True]


def test_choose_windows_places_deaths_inside_the_continuation(tmp_path: Path) -> None:
    _write_val_archive(tmp_path)
    sources = dream_eval.val_sources(tmp_path, arm=3)
    windows = dream_eval.choose_windows(
        sources,
        count=4,
        prefix=2,
        decisions=4,
        generator=torch.Generator().manual_seed(0),
    )
    kinds = [w.kind for w in windows]
    assert kinds == ["pre_death", "uniform", "uniform", "uniform"]
    death = windows[0]
    assert bool(death.real.done[-1])
    assert int(death.real.reward[-1]) == -1
    assert len(death.real.actions) <= 4
    for w in windows[1:]:
        assert len(w.real.actions) == 4
        assert len(w.real.cells) == 5
        assert not bool(w.real.done.any())
    assert len({w.name.split("@")[0] for w in windows}) == 4
    lengths = {
        len(
            dream_eval.choose_windows(
                sources,
                count=4,
                prefix=2,
                decisions=4,
                generator=torch.Generator().manual_seed(seed),
            )[0].real.actions,
        )
        for seed in range(24)
    }
    assert lengths == {1, 2, 3, 4}


def test_episode_record_holds_every_frame_it_keeps() -> None:
    segment = played_segment(terminal=False)
    record = dream_eval.episode_record(
        segment,
        name="demo",
        source="model",
        max_frames=4,
    )
    assert record["name"] == "demo"
    frames = from_plain(record["frame_index"], list[int])
    assert frames == [0, 1, 3, 4]
    assert len(from_plain(record["aux"], list[object])) == 4
    assert from_plain(record["action"], list[int]) == [5, 18, 11, 1]


def test_evaluate_writes_statistics_episodes_and_bundles(
    tmp_path: Path,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    model, archive = evaluation_inputs
    output = tmp_path / "new" / "dreams"
    clock = time.monotonic()
    stats = dream_eval.evaluate(
        model,
        archive=archive,
        output=output,
        rows=6,
        t_max=8,
        decisions=2,
        prefix=2,
        continuation=2,
        horizons=(1,),
        seed=0,
        resamples=2,
        permutations=2,
        provenance={"checkpoint": "ck"},
    )
    elapsed = time.monotonic() - clock
    assert (output / "stats.json").read_text() == json.dumps(stats, indent=1) + "\n"
    assert list(stats) == [
        *("schema", "provenance", "free_running", "real_episodes", "comparison"),
        *("continuation", "bundles", "episodes_file"),
    ]
    assert stats["schema"] == "craftax-dream-eval/v1"
    assert stats["episodes_file"] == "episodes.json"
    assert stats["real_episodes"] == [
        f"val/arm3/w0/shard-000000#{i}" for i in (0, 1, 3, 2)
    ]
    provenance = from_plain(stats["provenance"], dict[str, object])
    seconds = from_plain(provenance.pop("seconds"), dict[str, float])
    assert list(seconds) == ["free_running", "continuations"]
    assert all(0 < s < elapsed for s in seconds.values())
    assert provenance == {
        "checkpoint": "ck",
        "archive": str(archive),
        "arm": 3,
        "seed": 0,
        "rows": 6,
        "t_max": 8,
        "temperature": 1.0,
        "graphed": False,
        "decisions_per_second": {
            "free_running": 6 * 2 / seconds["free_running"],
            "continuations": 2 * 6 * 2 / seconds["continuations"],
        },
    }
    continued = from_plain(stats["continuation"], dict[str, object])
    assert list(continued) == [
        *("windows", "prefix", "decisions", "model_actions", "real_actions"),
        *("real_actions_resample", "real_actions_sample_to_sample", "teacher_forced"),
    ]
    assert continued["windows"] == [
        {
            "name": f"val/arm3/w0/shard-000000#{i}@{i}",
            "kind": "uniform",
            "real_decisions": 2,
        }
        for i in (3, 1, 0)
    ]
    assert (continued["prefix"], continued["decisions"]) == (2, 2)
    measured = {
        name: from_plain(continued[name], dict[str, object])
        for name in (
            "model_actions",
            "real_actions",
            "real_actions_resample",
            "real_actions_sample_to_sample",
        )
    }
    assert all(m["checkpoints"] == [1] for m in measured.values())
    assert {
        name: from_plain(
            from_plain(m["actions"], dict[str, object])["agreement"],
            dict[str, object],
        )["value"]
        for name, m in measured.items()
    } == {
        "model_actions": 0.0,
        "real_actions": 1.0,
        "real_actions_resample": 1.0,
        "real_actions_sample_to_sample": 1.0,
    }
    resampled = from_plain(
        measured["real_actions_resample"]["frame_exact"],
        dict[str, dict[str, object]],
    )
    assert resampled["1"]["value"] == 0.0
    teacher = from_plain(continued["teacher_forced"], dict[str, object])
    assert (teacher["rows"], teacher["decisions"]) == (3, 6)
    episodes = json_loads((output / "episodes.json").read_text(), dict[str, object])
    shown = from_plain(episodes["episodes"], list[dict[str, object]])
    assert [(e["name"], e["source"]) for e in shown] == [
        ("free-typical", "model"),
        ("free-longest", "model"),
        ("free-deepest_floor", "model"),
        ("continuation-recorded_median", "model"),
        ("continuation-recorded_median-real", "real"),
        ("continuation-recorded_longest", "model"),
        ("continuation-recorded_longest-real", "real"),
        ("continuation-model_actions", "model"),
        ("free-random-5", "model"),
        ("free-random-1", "model"),
    ]
    bundles = from_plain(stats["bundles"], list[dict[str, object]])
    for bundle in bundles:
        path = Path(from_plain(bundle["path"], str))
        assert path.parent == output / "bundles"
        manifest = json_loads((path / "manifest.json").read_text(), dict[str, object])
        assert from_plain(manifest["provenance"], str).startswith("ck, "), bundle


def test_evaluate_measures_divergence_at_its_checkpoints_and_keeps_1200_frames() -> (
    None
):
    """The report's checkpoints and frame budget; a tiny run reaches only the first."""
    assert dream_eval.CHECKPOINTS == (1, 8, 32, 128, 256, 512, 1024)
    parameter = inspect.signature(dream_eval.evaluate).parameters["max_frames"]
    default = cast(int, parameter.default)
    assert default == dream_eval.MAX_FRAMES == 1_200


def test_main_rejects_an_existing_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dream_eval.py",
            str(tmp_path / "ckpt.pt"),
            "--archive",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(FileExistsError):
        dream_eval.main()


def test_vocabularies_name_the_games_actions_blocks_and_items() -> None:
    actions = dream_eval.ACTION_NAMES
    assert len(actions) == 43
    assert actions[:6] == ("noop", "left", "right", "up", "down", "do")
    assert (actions[18], actions[19], actions[42]) == (
        "descend",
        "ascend",
        "enchant_bow",
    )
    blocks = dream_eval.BLOCK_NAMES
    assert len(blocks) == 37
    assert (blocks[2], blocks[36]) == ("grass", "necromancer_vulnerable")
    assert dream_eval.ITEM_NAMES == (
        "unseen",
        "none",
        "torch",
        "ladder_down",
        "ladder_up",
        "ladder_down_blocked",
    )


@pytest.mark.parametrize("action", range(6))
def test_only_a_move_left_fits_a_view_that_shifted_left(action: int) -> None:
    segment = dataclasses.replace(
        played_segment(terminal=False),
        actions=torch.tensor([5, 18, 11, action], dtype=torch.uint8),
    )
    features = dream_eval.episode_features(segment, horizons=HORIZONS)
    expected = (int(action in {2, 3, 4}), int(action in {1, 2, 3, 4}))
    assert check(features, "facing_wrong") == expected
    assert check(features, "move_inconsistent") == expected


@pytest.mark.parametrize(
    ("rule", "field", "change", "allowed"),
    [
        ("xp_without_descend", "xp", 1, {18}),
        ("pickaxe_without_craft", "pickaxe", 1, {5, 11, 12, 13, 20}),
        ("sword_without_craft", "sword", 1, {5, 14, 15, 16, 21}),
        ("armour_without_craft", "armour_3", 1, {22, 23}),
        ("attribute_without_level_up", "dexterity", 1, {39}),
        ("attribute_without_level_up", "strength", 1, {40}),
        ("attribute_without_level_up", "intelligence", 1, {41}),
        ("spell_without_book", "learned_fireball", 1, {35}),
        ("spell_without_book", "learned_iceball", 1, {35}),
        ("potion_without_drink", "potion_red", -1, {29}),
        ("potion_without_drink", "potion_yellow", -1, {34}),
        ("material_without_do", "wood", 1, {5}),
        ("material_without_do", "sapling", 1, {5}),
    ],
)
def test_a_hud_rule_allows_its_change_to_its_actions_alone(
    rule: str,
    field: str,
    change: int,
    allowed: set[int],
) -> None:
    frames = [aux_frame(**{field: 2}), aux_frame(**{field: 2 + change})]
    refused = set(range(43)) - allowed
    assert check(_repeated(frames, actions=allowed), rule) == (0, len(allowed))
    assert check(_repeated(frames, actions=refused), rule) == (len(refused),) * 2


def test_a_ladder_changes_the_floor_either_way() -> None:
    frames = [aux_frame(floor=0), aux_frame(floor=1)]
    rule = "floor_change_without_ladder"
    assert check(_repeated(frames, actions={18, 19}), rule) == (0, 3)
    assert check(_repeated(frames, actions={5, 20}), rule) == (3, 3)


@pytest.mark.parametrize(
    ("field", "changed"),
    [("wood", 1), ("potion_yellow", 1), ("health", 0)],
)
def test_a_move_changes_no_inventory(field: str, changed: int) -> None:
    frames = [aux_frame(**{field: 2}), aux_frame(**{field: 1})]
    rule = "inventory_change_on_move"
    for action in range(5):
        found = check(_repeated(frames, actions={action}), rule)
        assert found == (changed, 1), action
    assert check(_repeated(frames, actions={5}), rule) == (0, 0)


def _repeated(frames: list[torch.Tensor], *, actions: set[int]) -> dream_eval.Features:
    """Return the features of ``frames`` in turn, each action taken there and back."""
    still = _still_segment(frames * len(actions))
    taken = torch.tensor(sorted(actions), dtype=torch.uint8).repeat_interleave(2)
    segment = dataclasses.replace(still, actions=taken[: len(still.actions)])
    return dream_eval.episode_features(segment, horizons=(1,))


@pytest.mark.parametrize(
    ("moved", "row", "column"),
    [(1, 0, -1), (2, 0, 1), (3, -1, 0), (4, 1, 0)],
)
def test_a_move_shifts_the_view_one_tile_its_own_way(
    moved: int,
    row: int,
    column: int,
) -> None:
    generator = torch.Generator().manual_seed(0)
    world = torch.ones(11, 13, 8, dtype=torch.uint8)
    world[..., 0] = torch.randint(2, 30, (11, 13), generator=generator)
    before, after = (
        world[1 + r : 10 + r, 1 + c : 12 + c].reshape(99, 8)
        for r, c in ((0, 0), (row, column))
    )
    unlit = before.clone()
    unlit[40:60] = 0
    for action in (1, 2, 3, 4):
        for view, fits in ((after, action == moved), (before, True), (unlit, True)):
            segment = dataclasses.replace(
                _still_segment([aux_frame()] * 2),
                cells=torch.stack([before, view]),
                actions=torch.tensor([action], dtype=torch.uint8),
            )
            features = dream_eval.episode_features(segment, horizons=(1,))
            assert check(features, "move_inconsistent") == (int(not fits), 1)


def test_a_meter_is_over_its_maximum_only_past_what_the_attributes_allow() -> None:
    within: list[dict[str, int]] = [
        {"health": 180, "food": 9, "drink": 9, "energy": 9, "mana": 9},
        {"health": 260, "strength": 5},
        {"food": 17, "drink": 17, "energy": 17, "dexterity": 5},
        {"mana": 21, "intelligence": 5},
    ]
    over: list[dict[str, int]] = [
        {"health": 181},
        {"health": 260, "strength": 4},
        *({need: 10} for need in ("food", "drink", "energy")),
        {"energy": 16, "dexterity": 4},
        {"mana": 10},
        {"mana": 19, "intelligence": 4},
    ]
    for values, violations in ((within, 0), (over, len(over)), (within + over, 8)):
        frames = len(values)
        segment = _still_segment([aux_frame(**v) for v in values])
        features = dream_eval.episode_features(segment, horizons=(1,))
        assert check(features, "over_maximum") == (violations, frames)


def test_invalid_frames_count_once_however_many_cells_they_hold() -> None:
    segment = played_segment(terminal=False)
    cells = segment.cells.clone()
    impossible = torch.tensor([0, 0, 0, 0, 3, 0, 0, 0])
    cells[3, 10:12] = cells[1, 5] = impossible
    features = dream_eval.episode_features(
        dataclasses.replace(segment, cells=cells),
        horizons=(1,),
    )
    assert check(features, "invalid_frame") == (2, 5)
    assert check(features, "invalid_cell") == (3, 5 * 99)


@pytest.mark.parametrize(
    ("reward", "done", "counted"),
    [(0, True, (1, 1)), (-1, True, (0, 1)), (0, False, (0, 0))],
)
def test_a_terminal_without_a_death_is_counted(
    reward: int,
    done: bool,
    counted: tuple[int, int],
) -> None:
    segment = _still_segment([aux_frame(), aux_frame()], actions=1)
    ending = dataclasses.replace(
        segment,
        reward=torch.tensor([reward], dtype=torch.int16),
        done=torch.tensor([done]),
    )
    features = dream_eval.episode_features(ending, horizons=(1,))
    assert check(features, "terminal_without_death") == counted
    assert features.died == (done and reward == -1)


def test_a_segment_without_decisions_or_a_last_frame_still_measures() -> None:
    empty = _still_segment([aux_frame()], actions=0)
    features = dream_eval.episode_features(empty, horizons=(1, 2))
    assert (features.length, features.died, features.reward) == (0, False, 0.0)
    assert features.returns.tolist() == [0.0, 0.0]
    assert check(features, "terminal_without_death") == (0, 0)
    cut = _still_segment([aux_frame(), aux_frame(wood=1)], actions=2)
    features = dream_eval.episode_features(cut, horizons=(1,))
    assert check(features, "material_without_do") == (1, 1)
    assert int(features.health_delta.sum()) == 1


def test_descending_off_a_ladder_is_the_one_illegal_action() -> None:
    segment = played_segment(terminal=False)
    features = dream_eval.episode_features(segment, horizons=(1,))
    assert check(features, "illegal_action") == (1, 4)


@pytest.mark.parametrize(
    ("field", "before", "after", "events"),
    [
        *(
            (material, 1, 2, {f"collect_{material}"})
            for material in ("wood", "stone", "coal", "iron", "diamond")
        ),
        *((gem, 1, 2, {f"collect_{gem}"}) for gem in ("sapphire", "ruby", "sapling")),
        ("wood", 2, 1, set[str]()),
        ("food", 8, 9, {"eat"}),
        ("drink", 8, 9, {"drink"}),
        ("health", 180, 179, {"take_damage"}),
        ("health", 170, 180, set[str]()),
        ("arrows", 1, 2, {"gain_arrows"}),
        ("arrows", 2, 1, {"shoot_arrow"}),
        ("torches", 1, 2, {"gain_torches"}),
        ("torches", 2, 1, {"place_torch"}),
        ("potion_red", 1, 0, {"drink_potion"}),
        ("potion_yellow", 1, 0, {"drink_potion"}),
        ("potion_yellow", 0, 1, set[str]()),
        ("books", 1, 0, {"read_book"}),
        ("books", 0, 1, set[str]()),
        ("sleeping", 0, 1, {"sleep"}),
        ("xp", 0, 1, {"gain_xp"}),
        ("bow", 0, 1, {"find_bow"}),
        ("pickaxe", 0, 1, {"wood_pickaxe"}),
        ("pickaxe", 0, 2, {"wood_pickaxe", "stone_pickaxe"}),
        ("sword", 0, 3, {"wood_sword", "stone_sword", "iron_sword"}),
        ("sword", 0, 4, {"wood_sword", "stone_sword", "iron_sword", "diamond_sword"}),
        ("armour_3", 0, 1, {"iron_armour"}),
        ("armour_0", 0, 2, {"iron_armour", "diamond_armour"}),
        ("sword_enchantment", 0, 1, {"enchant_sword"}),
        ("bow_enchantment", 0, 1, {"enchant_bow"}),
        ("armour_enchantment_2", 0, 1, {"enchant_armour"}),
        ("learned_fireball", 0, 1, {"learn_fireball"}),
        ("learned_iceball", 0, 1, {"learn_iceball"}),
        ("dexterity", 1, 2, {"level_up_dexterity"}),
        ("strength", 1, 2, {"level_up_strength"}),
        ("intelligence", 1, 2, {"level_up_intelligence"}),
    ],
)
def test_an_event_shows_at_the_decision_whose_change_makes_it(
    field: str,
    before: int,
    after: int,
    events: set[str],
) -> None:
    frames = [aux_frame(**{field: v}) for v in (before, before, after, after)]
    features = dream_eval.episode_features(_still_segment(frames), horizons=(1,))
    shown = dict(zip(dream_eval.EVENTS, features.events.tolist(), strict=True))
    assert shown == {name: 1 if name in events else -1 for name in dream_eval.EVENTS}


def test_a_state_held_from_the_first_frame_shows_at_decision_0() -> None:
    frames = [aux_frame(xp=1), aux_frame(xp=1), aux_frame(xp=1, bow=1)]
    features = dream_eval.episode_features(_still_segment(frames), horizons=(1,))
    shown = dict(zip(dream_eval.EVENTS, features.events.tolist(), strict=True))
    assert (shown["gain_xp"], shown["find_bow"]) == (0, 1)


def _still_segment(frames: list[torch.Tensor], *, actions: int = -1) -> Segment:
    """Return noops over one board whose HUD shows ``frames``, never ending."""
    decisions = len(frames) - 1 if actions < 0 else actions
    return Segment(
        cells=board(0).expand(len(frames), -1, -1).clone(),
        aux=torch.stack(frames),
        actions=torch.zeros(decisions, dtype=torch.uint8),
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=torch.zeros(decisions, dtype=torch.bool),
        starts_episode=True,
    )


def test_compare_spreads_actions_over_the_floors_both_sides_visit() -> None:
    result = _compared([[0, 0, 3], [0, 4, 4]], [[0, 3, 3], [0, 0, 5]])
    actions = cast(dict[str, object], result["actions"])
    floors = cast(dict[str, dict[str, object]], actions["floors"])
    assert {name: entry["count"] for name, entry in floors.items()} == {
        "floor0": {"real": 3.0, "dream": 3.0},
        "floor3": {"real": 1.0, "dream": 2.0},
    }


def test_compare_reports_each_statistic_at_every_horizon() -> None:
    result = _compared([[0, 0, 3]] * 2, [[0, 1, 3]] * 2)
    reached = cast(dict[str, dict[str, object]], result["reach_by"])
    events = cast(dict[str, dict[str, object]], result["events"])
    assert list(reached) == [f"floor{k}" for k in range(1, 9)]
    assert list(events) == list(dream_eval.EVENTS)
    assert {tuple(at) for at in (*reached.values(), *events.values())} == {("1", "2")}


def test_compare_lists_what_only_dreams_do() -> None:
    quiet = [aux_frame()] * 4
    busy = [
        aux_frame(),
        aux_frame(wood=1, health=160),
        aux_frame(wood=1, health=165, floor=1),
        aux_frame(wood=1, health=165, floor=1),
    ]
    result = _compared_frames([quiet] * 24, [busy] * 24)
    delta = cast(dict[str, object], result["health_delta"])
    assert delta["dream_only_deltas"] == {"-20": 24.0, "5": 24.0}
    aux = cast(dict[str, dict[str, object]], result["aux"])
    assert aux["dexterity"]["values"] == [1, 5]
    spread = cast(dict[str, object], aux["dexterity"]["distribution"])
    assert spread["real"] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert _sides(aux["wood"]["mean"]) == (0.0, 3 / 4)
    checks = cast(dict[str, object], result["checks"])
    assert _sides(checks["over_maximum"]) == (0.0, 0.0)
    distinguishable = cast(list[str], result["distinguishable"])
    assert set(distinguishable) >= {
        *("reach_by/floor1/2", "aux/wood/mean", "aux/wood", "health_delta"),
        "events/collect_wood/1",
    }
    assert cast(int, result["tests"]) > len(distinguishable)


@pytest.mark.parametrize(
    ("frame", "rates"),
    [(1, (1.0, 1.0)), (2, (0.0, 1.0)), (3, (0.0, 0.0)), (4, (0.0, 0.0))],
)
def test_an_event_counts_at_the_horizons_after_its_decision(
    frame: int,
    rates: tuple[float, float],
) -> None:
    side = [[aux_frame(wood=int(t >= frame)) for t in range(4)]] * 2
    result = _compared_frames(side, side)
    events = cast(dict[str, dict[str, object]], result["events"])
    wood = events["collect_wood"]
    assert [_sides(wood[h]) for h in ("1", "2")] == [(rate, rate) for rate in rates]


def _sides(entry: object) -> tuple[object, object]:
    """Return a comparison's estimates, real then dreamed."""
    sides = cast(dict[str, dict[str, object]], entry)
    return sides["real"]["value"], sides["dream"]["value"]


def _compared(
    real: Sequence[Sequence[int]],
    dream: Sequence[Sequence[int]],
) -> dict[str, PlainTree]:
    """Compare noop episodes given by the floor of each decision."""
    real_side, dream_side = (
        [[aux_frame(floor=floor) for floor in [*floors, 0]] for floors in side]
        for side in (real, dream)
    )
    return _compared_frames(real_side, dream_side)


def _compared_frames(
    real: Sequence[list[torch.Tensor]],
    dream: Sequence[list[torch.Tensor]],
) -> dict[str, PlainTree]:
    """Compare noop episodes given by the HUD of each frame."""
    real_side, dream_side = (
        [
            dream_eval.episode_features(_still_segment(frames), horizons=(1, 2))
            for frames in side
        ]
        for side in (real, dream)
    )
    return dream_eval.compare(
        real_side,
        dream_side,
        horizons=(1, 2),
        resamples=3,
        permutations=3,
        seed=0,
    )


def test_the_seed_alone_fixes_a_comparison() -> None:
    results: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        results.append(_compared([[0, 0, 3], [0, 4, 4]], [[0, 3, 3], [0, 0, 5]]))
    assert results[0] == results[1]


def test_the_relabeled_null_is_the_average_over_every_split() -> None:
    counts = torch.tensor([[3.0, 0.0], [1.0, 2.0], [0.0, 4.0], [2.0, 2.0]])
    entry = dream_eval.permutation_tv(
        counts[:2],
        counts[2:],
        permutations=4_000,
        generator=torch.Generator().manual_seed(0),
    )
    splits = [
        (counts[list(chosen)].sum(0), counts[list({0, 1, 2, 3} - {*chosen})].sum(0))
        for chosen in itertools.combinations(range(4), 2)
    ]
    distances = [float((a / a.sum() - b / b.sum()).abs().sum() / 2) for a, b in splits]
    mean, std = statistics.fmean(distances), statistics.pstdev(distances)
    assert entry["tv"] == pytest.approx(distances[0])
    assert entry["null_mean"] == pytest.approx(mean, rel=0.05)
    assert entry["null_std"] == pytest.approx(std, rel=0.05)
    share = sum(d >= distances[0] - 1e-9 for d in distances) / 6
    assert entry["p_permutation"] == pytest.approx(share, rel=0.1)
    null = statistics.NormalDist(
        cast(float, entry["null_mean"]),
        cast(float, entry["null_std"]),
    )
    assert entry["p_value"] == pytest.approx(1 - null.cdf(distances[0]))


def test_equal_counts_are_no_further_apart_than_any_relabeling() -> None:
    alike = torch.tensor([[3.0, 1.0]] * 3)
    same = dream_eval.permutation_tv(
        alike,
        alike,
        permutations=20,
        generator=torch.Generator().manual_seed(0),
    )
    assert (same["p_permutation"], same["p_value"]) == (1.0, 1.0)


def test_a_distance_no_relabeling_reaches_counts_the_given_labels_once() -> None:
    apart = dream_eval.permutation_tv(
        torch.tensor([[1.0, 0.0]] * 20),
        torch.tensor([[0.0, 1.0]] * 20),
        permutations=20,
        generator=torch.Generator().manual_seed(0),
    )
    assert apart["p_permutation"] == pytest.approx(1 / 21)


def test_a_null_without_spread_is_judged_by_its_mean() -> None:
    entries = [
        dream_eval.permutation_tv(
            torch.tensor([[1.0, 0.0]] * 2),
            torch.tensor([[0.0, 1.0]] * 2),
            permutations=2,
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in range(32)
    ]
    judged = {(e["null_mean"], e["p_value"]) for e in entries if e["null_std"] == 0}
    assert [e["tv"] for e in entries] == [1.0] * 32
    assert judged == {(0.0, 0.0), (1.0, 1.0)}


def test_a_ratio_of_nothing_counted_has_no_estimate() -> None:
    entry, draws = dream_eval.ratio_interval(
        torch.zeros(2),
        torch.zeros(2),
        resamples=3,
        generator=torch.Generator().manual_seed(0),
    )
    assert entry == {
        "value": None,
        "low": None,
        "high": None,
        "n": 2,
        "numerator": 0.0,
        "denominator": 0.0,
    }
    assert draws.isnan().tolist() == [True] * 3


def test_divergence_reads_each_checkpoint_the_pair_reaches() -> None:
    real = played_segment(terminal=False)
    aux, cells = real.aux.clone(), real.cells.clone()
    aux[1, dream_eval.FIELDS.index("food")] += 1
    cells[1, 7, 3] += 1
    other = dataclasses.replace(
        real,
        aux=aux,
        cells=cells,
        actions=real.actions.flip(0),
    )
    result = dream_eval.divergence(
        [other, real, real, real],
        [real] * 4,
        checkpoints=(1, 4, 9),
        resamples=4,
        seed=0,
    )
    pairs = cast(dict[str, dict[str, list[float | None]]], result["per_pair"])
    assert pairs["no_divergence"] == {
        "1": [0.0, 1.0, 1.0, 1.0],
        "4": [0.0, 1.0, 1.0, 1.0],
        "9": [None] * 4,
    }
    assert pairs["frame_exact"]["4"] == [1.0] * 4
    assert pairs["board_mismatch"]["1"] == [pytest.approx(1 / 99), 0.0, 0.0, 0.0]
    food = [0.25 * (name == "food") for name in dream_eval.FIELDS]
    assert result["hud_field_mismatch"] == {"1": food, "4": [0.0] * 51, "9": None}
    boards = cast(dict[str, object], result["board_field_mismatch"])
    assert (boards["4"], boards["9"]) == ([0.0] * 8, None)
    actions = cast(dict[str, object], result["actions"])
    assert actions["first_disagreement"] == [1, None, None, None]


def test_divergence_matches_rewards_by_decision() -> None:
    whole = played_segment(terminal=False)
    real, dream = (
        dataclasses.replace(whole, reward=torch.tensor(reward, dtype=torch.int16))
        for reward in ([1, 1, 2, 0], [1, 0, 2, 1])
    )
    result = dream_eval.divergence(
        [dream, real],
        [real, real],
        checkpoints=(1,),
        resamples=4,
        seed=0,
    )
    reward = cast(dict[str, object], result["reward"])
    agreement = cast(dict[str, object], reward.pop("agreement"))
    assert agreement["value"] == pytest.approx((2 + 4) / 8)
    assert reward == {
        "compared": 4 + 4,
        "nonzero_dream": 3 + 3,
        "nonzero_real": 3 + 3,
        "matched_nonzero": 2 + 3,
        "precision": pytest.approx(5 / 6),
        "recall": pytest.approx(5 / 6),
    }


def test_divergence_needs_a_real_continuation_for_each_dreamed_one() -> None:
    real = played_segment(terminal=False)
    with pytest.raises(ValueError, match="longer"):
        dream_eval.divergence(
            [real],
            [real, real],
            checkpoints=(1,),
            resamples=2,
            seed=0,
        )


def test_the_seed_fixes_a_divergences_intervals() -> None:
    real = played_segment(terminal=False)
    other = dataclasses.replace(
        real,
        cells=real.cells.flip(0),
        actions=real.actions.flip(0),
        reward=real.reward.flip(0),
    )
    results: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        results.append(
            dream_eval.divergence(
                [other, real, real],
                [real] * 3,
                checkpoints=(1,),
                resamples=3,
                seed=0,
            ),
        )
    assert results[0] == results[1]


def test_divergence_places_each_terminal_beside_the_others() -> None:
    whole, died = played_segment(terminal=False), played_segment(terminal=True)
    early = Segment(
        cells=whole.cells[:1],
        aux=whole.aux[:1],
        actions=whole.actions[:1],
        reward=torch.tensor([-1], dtype=torch.int16),
        done=torch.tensor([True]),
        starts_episode=True,
    )
    later = dataclasses.replace(
        early,
        cells=whole.cells[:2],
        aux=whole.aux[:2],
        actions=whole.actions[:2],
        reward=torch.tensor([0, -1], dtype=torch.int16),
        done=torch.tensor([False, True]),
    )
    cut = dataclasses.replace(early, done=torch.tensor([False]))
    result = dream_eval.divergence(
        [died, early, early, whole, died, later, cut],
        [died, early, whole, early, whole, cut, later],
        checkpoints=(1,),
        resamples=2,
        seed=0,
    )
    assert result["done"] == {
        "dream_terminals": 5,
        "real_terminals": 4,
        "same_decision": 2,
        "dream_only": 2,
        "real_only": 1,
    }


def test_teacher_nll_reports_bits_per_byte_of_the_canonical_record() -> None:
    free = dreamed(*_stand_in(rows=2), decisions=6)
    starts = free.starts.clone()
    starts[:, 4] = True
    unscored = 100.0 * (torch.arange(7) > 4)
    rollout = dataclasses.replace(
        free,
        starts=starts,
        frame_logp=(-0.01 - unscored)[None, :, None].expand_as(free.frame_logp),
        action_logp=(-1.0 - unscored[1:]).expand(2, 6),
        reward_logp=(-0.5 - unscored[1:]).expand(2, 6),
        done_logp=(-0.25 - unscored[1:]).expand(2, 6),
    )
    real = [played_segment(terminal=True)] * 2
    result = dream_eval.teacher_nll(rollout, real, resamples=2, seed=0)
    assert (result["rows"], result["decisions"], result["frames"]) == (2, 2 * 4, 2 * 3)
    nats = {"action": 8.0, "reward": 4.0, "done": 2.0, "board": 5.94, "hud": 3.06}
    size = {"action": 8, "reward": 8 * 2, "done": 8, "board": 6 * 792, "hud": 6 * 102}
    bits = math.log(2)
    total = sum(nats.values()) / (bits * sum(size.values()))
    assert result["bpb"] == pytest.approx(total, rel=1e-5)
    modalities = cast(dict[str, dict[str, float]], result["modalities"])
    for name, entry in modalities.items():
        assert entry == pytest.approx(
            {
                "nats_per_decision": nats[name] / 8,
                "bpb": nats[name] / (bits * size[name]),
            },
            rel=1e-5,
        )


def test_the_seed_fixes_the_teacher_forced_interval() -> None:
    real = [played_segment(terminal=True)] * 3
    varied = -torch.arange(3.0)[:, None].expand(3, 4)
    free = dreamed(*_stand_in(rows=3), decisions=4)
    rollout = dataclasses.replace(free, action_logp=varied)
    results: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        results.append(dream_eval.teacher_nll(rollout, real, resamples=3, seed=0))
    assert results[0] == results[1]


def test_row_episodes_keep_a_frame_only_after_a_decision_that_did_not_end() -> None:
    engine, step = _stand_in(rows=2)
    free = dreamed(engine, step, decisions=3)
    starts = free.starts.clone()
    starts[1, 0], starts[1, 1] = False, True
    done = free.done.clone()
    done[1, 1] = True
    first, second = dream_eval.row_episodes(
        dataclasses.replace(free, starts=starts, done=done),
    )
    assert (len(first.actions), len(first.cells), len(first.aux)) == (3, 4, 4)
    assert (len(second.actions), len(second.cells), len(second.aux)) == (2, 2, 2)
    assert (first.starts_episode, second.starts_episode) == (True, False)


def test_an_episode_record_describes_a_whole_segment() -> None:
    segment = played_segment(terminal=False)
    wide = dataclasses.replace(segment, cells=segment.cells.long())
    record = dream_eval.episode_record(wide, name="demo", source="model", max_frames=9)
    cells = cast(list[str], record.pop("cells"))
    decoded = [list(base64.b64decode(frame)) for frame in cells]
    assert decoded == segment.cells.flatten(1).tolist()
    assert record == {
        "name": "demo",
        "source": "model",
        "starts_episode": True,
        "frames": 5,
        "decisions": 4,
        "frame_index": [0, 1, 2, 3, 4],
        "aux": segment.aux.tolist(),
        "action": [5, 18, 11, 1],
        "reward": [1, 2, 1, 0],
        "done": [False] * 4,
    }


@pytest.mark.parametrize(
    ("max_frames", "kept"),
    [(1, [0]), (3, [0, 1, 4]), (5, [0, 1, 2, 3, 4]), (8, [0, 1, 2, 3, 4])],
)
def test_an_episode_record_keeps_both_ends_each_frame_once(
    max_frames: int,
    kept: list[int],
) -> None:
    record = dream_eval.episode_record(
        played_segment(terminal=False),
        name="demo",
        source="real",
        max_frames=max_frames,
    )
    assert record["frame_index"] == kept


def test_a_death_falls_anywhere_from_a_sixteenth_into_the_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    windows = [
        _chosen(
            monkeypatch,
            [(10, {"death": 1})],
            count=4,
            prefix=2,
            decisions=32,
            seed=seed,
        )
        for seed in range(40)
    ]
    assert all([w.kind for w in chosen] == ["pre_death"] for chosen in windows)
    assert all(bool(w.real.done[-1]) for (w,) in windows)
    assert not any(w.real.starts_episode for (w,) in windows)
    assert {len(w.real.actions) for (w,) in windows} == set(range(3, 9))


@pytest.mark.parametrize(
    ("length", "summary"),
    [(3, {"death": 1}), (18, {"death": 0}), (18, {}), (1, {"death": 1})],
)
def test_an_episode_too_short_for_its_window_is_not_chosen(
    monkeypatch: pytest.MonkeyPatch,
    length: int,
    summary: dict[str, object],
) -> None:
    chosen = _chosen(monkeypatch, [(length, summary)], count=4, prefix=2, decisions=16)
    assert chosen == []


def test_a_quarter_of_the_windows_end_in_a_death(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episodes: list[tuple[int, dict[str, object]]]
    episodes = [(12, {"death": i % 2}) for i in range(24)]
    chosen = _chosen(monkeypatch, episodes, count=8, prefix=2, decisions=4)
    assert [w.kind for w in chosen] == ["pre_death"] * 2 + ["uniform"] * 6


def test_the_generator_alone_chooses_the_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episodes: list[tuple[int, dict[str, object]]]
    episodes = [(40, {"death": i % 2}) for i in range(24)]
    names: list[list[str]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        chosen = _chosen(monkeypatch, episodes, count=8, prefix=2, decisions=16)
        names.append([w.name for w in chosen])
    assert names[0] == names[1]


def _chosen(
    monkeypatch: pytest.MonkeyPatch,
    episodes: Sequence[tuple[int, dict[str, object]]],
    *,
    count: int,
    prefix: int,
    decisions: int,
    seed: int = 0,
) -> list[dream_eval.Window]:
    """Choose windows of episodes given as (decisions, summary), none on disk."""
    line = ManifestLine(
        shard="shard-000000",
        episodes=len(episodes),
        decisions=0,
        sha256={},
        provenance={},
    )
    span = Span(offset=0, size=0, crc32=0)
    sources = [
        dream_eval.Source(
            directory=Path("val/arm3/w0"),
            line=line,
            index=index,
            summary=EpisodeSummary(
                receipt=_source_episode(length).receipt,
                decisions=length,
                bin=span,
                frames=span,
                summary=summary,
            ),
        )
        for index, (length, summary) in enumerate(episodes)
    ]

    def read_source(source: dream_eval.Source) -> Episode:
        return _source_episode(source.summary.decisions)

    monkeypatch.setattr(dream_eval, "read_source", read_source)
    return dream_eval.choose_windows(
        sources,
        count=count,
        prefix=prefix,
        decisions=decisions,
        generator=torch.Generator().manual_seed(seed),
    )


@cache
def _source_episode(decisions: int) -> Episode:
    """Return a terminal episode of blank frames; no test edits it."""
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    return _episode(
        Segment(
            cells=torch.zeros(decisions, 99, 8, dtype=torch.uint8),
            aux=torch.ones(decisions, 51, dtype=torch.int16),
            actions=torch.zeros(decisions, dtype=torch.uint8),
            reward=torch.zeros(decisions, dtype=torch.int16),
            done=done,
            starts_episode=True,
        ),
    )


def test_evaluate_continues_under_the_recorded_actions_and_teaches_the_real_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    run = _evaluated(tmp_path, monkeypatch, inputs=evaluation_inputs)
    full, short = (w.real for w in run.windows)
    recorded = [full.actions.tolist(), [*short.actions.tolist(), 0, 0]]
    prefixes = [w.prefix for w in run.windows] * 2
    _, first, second = run.calls
    assert first["prefixes"] == second["prefixes"] == prefixes
    forced = cast("torch.Tensor", first["actions"])
    assert bool((forced[:2] < 0).all())
    assert forced[2:].tolist() == recorded
    assert cast("torch.Tensor", second["actions"]).tolist() == recorded * 2
    teacher = second["teacher"]
    assert isinstance(teacher, dream_eval.Teacher)
    assert teacher.rows.tolist() == [True, True, False, False]
    outcome = teacher.outcome
    assert torch.equal(outcome.cells[0], full.cells[1:5])
    assert torch.equal(outcome.aux[1], short.aux[[1, 1, 1, 1]])
    assert outcome.reward[1].tolist() == [*short.reward.tolist(), 0, 0]
    assert outcome.done[1].tolist() == [False, True, False, False]


def test_evaluate_counts_the_free_rollouts_ends_deaths_and_invalid_frames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    stats = _evaluated(tmp_path, monkeypatch, inputs=evaluation_inputs).stats
    summary = cast(dict[str, object], stats["free_running"])
    del summary["max_floor"]
    assert summary == {
        "rows": 4,
        "decisions": 4,
        "episodes_started": 4,
        "episodes_ended": 3,
        "deaths": 1,
        "first_episode_ended": 2,
        "invalid_frame_rate": pytest.approx(1 / 20),
    }


def test_evaluate_bundles_the_continuation_that_diverged_last(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    run = _evaluated(tmp_path, monkeypatch, inputs=evaluation_inputs)
    full, short = run.windows
    bundles = cast(list[dict[str, object]], run.stats["bundles"])
    shown = {str(bundle["name"]): bundle for bundle in bundles}
    for name, row, window, mark in (
        ("continuation-recorded_median", 2, full, "forced"),
        ("continuation-recorded_longest", 2, full, "forced"),
        ("continuation-model_actions", 0, full, "model"),
        ("continuation-recorded_pre_death", 3, short, "forced"),
    ):
        entry = shown[name]
        assert (entry["row"], entry["window"]) == (row, window.name), name
        assert entry["reference"] is True, name
        text = (Path(str(entry["path"])) / "manifest.json").read_text()
        manifest = read_manifest(text, Manifest)
        assert manifest.reference_frames == len(window.real.cells), name
        assert manifest.annotations.action_marks == [mark] * 4, name
    assert shown["free-typical"]["reference"] is False


def test_evaluate_writes_each_continuation_beside_its_real_episode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    evaluation_inputs: tuple[WorldModel, Path],
) -> None:
    run = _evaluated(tmp_path, monkeypatch, inputs=evaluation_inputs)
    text = (tmp_path / "dreams" / "episodes.json").read_text()
    document = json_loads(text, _Document)
    schema = craftax_schema()
    assert document["aux_fields"] == list(schema.scalar_names)
    assert document["action_names"] == list(dream_eval.ACTION_NAMES)
    assert document["cell_fields"] == [
        {"name": field.name, "valid": field.valid} for field in schema.cell_fields
    ]
    actions = {record["name"]: record["action"] for record in document["episodes"]}
    full, short = (w.real.actions.tolist() for w in run.windows)
    assert actions["continuation-recorded_median"] == full
    assert actions["continuation-recorded_median-real"] == full
    assert actions["continuation-recorded_pre_death-real"] == short
    assert actions["continuation-model_actions"] == [0] * 4


class _Record(TypedDict):
    """An episode of ``episodes.json``, as far as the tests read it."""

    name: str
    action: list[int]


class _Document(TypedDict):
    """``episodes.json``, as far as the tests read it."""

    aux_fields: list[str]
    action_names: list[str]
    cell_fields: list[dict[str, object]]
    episodes: list[_Record]


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Evaluation:
    """An evaluation of two chosen windows on stand-in rollouts."""

    stats: dict[str, PlainTree]
    windows: list[dream_eval.Window]
    calls: list[dict[str, object]]


def _evaluated(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    inputs: tuple[WorldModel, Path],
) -> _Evaluation:
    """Evaluate four rows of four decisions, window 0's recorded row never diverging."""
    episode = _episode(random_segment(craftax_schema(), 9, seed=0, terminal=True))
    windows = [
        dream_eval.window(
            episode,
            anchor=anchor,
            prefix=2,
            decisions=4,
            kind=kind,
            name="e",
        )
        for anchor, kind in ((0, "uniform"), (5, "pre_death"))
    ]
    rollout = mock.Mock(side_effect=_rollouts(windows))
    compare = mock.Mock(return_value=_COMPARED_HEAD)
    monkeypatch.setattr(dream_eval, "sampling_engine", stand_in_engine)
    monkeypatch.setattr(dream_eval, "rollout", rollout)
    monkeypatch.setattr(dream_eval, "compare", compare)
    monkeypatch.setattr(dream_eval, "choose_windows", mock.Mock(return_value=windows))
    model, archive = inputs
    stats = dream_eval.evaluate(
        model,
        archive=archive,
        output=root / "dreams",
        rows=4,
        t_max=8,
        decisions=4,
        prefix=2,
        continuation=4,
        horizons=(1,),
        seed=0,
        resamples=2,
        permutations=2,
    )
    calls = [cast("dict[str, object]", call.kwargs) for call in rollout.call_args_list]
    return _Evaluation(stats=stats, windows=windows, calls=calls)


def _rollouts(windows: Sequence[dream_eval.Window]) -> list[Rollout]:
    """Return a free rollout with a death and two ends, and two continuations."""
    engine, step = _stand_in(rows=4)
    free = dreamed(engine, step, decisions=4)
    done, reward, invalid = (
        torch.zeros_like(part) for part in (free.done, free.reward, free.invalid)
    )
    done[0, [1, 3]] = done[1, 2] = True
    reward[0, 1] = reward[2, 0] = -1
    invalid[1, 2, 5:8] = True
    actions = torch.zeros_like(free.done, dtype=torch.long)
    for row, window in enumerate(windows, start=2):
        actions[row, : len(window.real.actions)] = window.real.actions.long()
    prefixes = [w.prefix for w in windows] * 2
    first = dreamed(engine, step, decisions=4, prefixes=prefixes, actions=actions)
    first.cells[2] = windows[0].real.cells
    first.aux[2] = windows[0].real.aux
    ended = dataclasses.replace(free, done=done, reward=reward, invalid=invalid)
    return [ended, first, first]


def _stand_in(*, rows: int) -> tuple[Engine, dream_eval.Step]:
    """Return a stand-in engine of ``rows`` and its step."""
    return stand_in_engine(
        tiny_model(small_schema()),
        rows=rows,
        t_max=8,
        seed=0,
        graphing=cuda_calls_on,
    )


@pytest.mark.parametrize(
    "flags",
    [
        ("--archive", "a"),
        ("--output", "o"),
        ("--archive", "a", "--output", "o", "--dtype", "int8"),
    ],
)
def test_main_needs_an_archive_an_output_and_a_float_dtype(
    monkeypatch: pytest.MonkeyPatch,
    flags: tuple[str, ...],
) -> None:
    monkeypatch.setattr(sys, "argv", ["dream_eval.py", "step.pt", *flags])
    with pytest.raises(SystemExit):
        dream_eval.main()


def test_main_passes_its_flags_to_the_evaluation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load = mock.Mock(return_value=tiny_trained("exp", tmp_path))
    evaluate = mock.Mock(return_value={"comparison": {"distinguishable": []}})
    monkeypatch.setattr(dream_eval, "load_world_model", load)
    monkeypatch.setattr(dream_eval, "evaluate", evaluate)
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"weights")
    numbers = {"rows": 5, "decisions": 6, "prefix": 7, "continuation": 8, "seed": 9}
    numbers |= {"resamples": 10, "permutations": 11, "arm": 2}
    argv = ["dream_eval.py", str(checkpoint), "--archive", "a", "--device", "cpu"]
    argv += ["--output", str(tmp_path / "out"), "--horizons", "3", "4"]
    argv += [f"--{name}={value}" for name, value in numbers.items()]
    monkeypatch.setattr(sys, "argv", [*argv, "--experiment", "e", "--override", "a=1"])
    assert dream_eval.main() == 0
    load.assert_called_once_with("e", checkpoint, overrides=["a=1"])
    given = cast("dict[str, object]", evaluate.call_args.kwargs)
    assert (given["archive"], given["output"]) == (Path("a"), tmp_path / "out")
    assert given["horizons"] == [3, 4]
    provenance = cast(dict[str, object], given["provenance"])
    assert provenance["checkpoint"] == str(checkpoint)
    assert 0 <= cast(float, provenance["load_seconds"]) < 60
    assert {name: given[name] for name in numbers} == numbers


def test_help_shows_what_the_program_does() -> None:
    text = help_text(dream_eval.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


@pytest.mark.parametrize(
    ("flags", "device", "dtype", "t_max"),
    [
        (("--device", "cuda"), "cuda", torch.bfloat16, 32),
        (("--device", "cuda", "--dtype", "float32"), "cuda", torch.float32, 32),
        (("--device", "cpu", "--t-max", "64"), "cpu", torch.float32, 64),
        (("--device", "cpu", "--dtype", "bfloat16"), "cpu", torch.bfloat16, 32),
    ],
)
def test_main_places_the_model_as_its_flags_say(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    flags: tuple[str, ...],
    device: str,
    dtype: torch.dtype,
    t_max: int,
) -> None:
    model, evaluated = _Placed(), list[object]()
    config = SimpleNamespace(dataset=SimpleNamespace(t_g=32))

    def load_world_model(*args: object, **settings: object) -> tuple[object, object]:
        del args, settings
        return model, config

    def evaluate(given: object, **settings: object) -> dict[str, PlainTree]:
        evaluated.extend([given, settings["t_max"]])
        return {"comparison": {"distinguishable": []}}

    monkeypatch.setattr(dream_eval, "load_world_model", load_world_model)
    monkeypatch.setattr(dream_eval, "evaluate", evaluate)
    monkeypatch.setattr(torch.cuda, "get_device_name", "name of {}".format)
    checkpoint = tmp_path / "ckpt.pt"
    checkpoint.write_bytes(b"weights")
    argv = ["dream_eval.py", str(checkpoint), "--archive", str(tmp_path)]
    argv += ["--output", str(tmp_path / "out"), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    assert dream_eval.main() == 0
    assert model.placed == [(torch.device(device), dtype)]
    assert evaluated == [model, t_max]


class _Placed:
    """Stand in for a loaded model: note where, and in what, it is asked to run."""

    def __init__(self) -> None:
        self.placed: list[tuple[torch.device, torch.dtype]] = []

    def to(self, *, device: torch.device, dtype: torch.dtype) -> _Placed:
        self.placed.append((device, dtype))
        return self


def without_decoding(monkeypatch: pytest.MonkeyPatch, module: ModuleType) -> None:
    """Stand in for a script's sampling engine and its rollouts: no model decodes.

    The rollouts have the tests above; a test of what a script makes of them
    reads :func:`dreamed`'s frames.
    """
    monkeypatch.setattr(module, "sampling_engine", stand_in_engine)
    monkeypatch.setattr(module, "rollout", dreamed)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Engine:
    """Stand in for an ``Engine``: :func:`dreamed` reads its rows alone."""

    rows: int


def stand_in_engine(
    model: WorldModel,
    *,
    rows: int,
    t_max: int,
    seed: int,
    graphing: Callable[[torch.device], object],
) -> tuple[Engine, dream_eval.Step]:
    """Stand in for ``sampling_engine``: an engine of ``rows`` that decodes nothing.

    Args:
      model: Not decoded.
      rows: The engine's rows.
      t_max: Not used.
      seed: Not used.
      graphing: Not used.

    Returns:
      engine: Its rows, all :func:`dreamed` reads.
      step: A step never taken.

    """
    del model, t_max, seed, graphing
    return cast("Engine", _Engine(rows=rows)), _undecoded


def _undecoded(control: Control) -> tuple[StartResult, Decision]:
    """Stand in for an engine's step, which :func:`dreamed` never takes."""
    raise AssertionError(f"The stand-in engine decodes nothing: {control}.")


def dreamed(
    engine: Engine,
    step: dream_eval.Step,
    *,
    decisions: int,
    prefixes: Sequence[Prefix | None] = (),
    actions: torch.Tensor | None = None,
    teacher: dream_eval.Teacher | None = None,
) -> Rollout:
    """Stand in for ``rollout``: each row random valid frames, its forced actions taken.

    A prefixed row's frame 0 is its prefix's last frame, and a taught row's
    next frames and outcomes are its teacher's, as a rollout's are; a sampled
    action is a noop, and no other row ends.

    Args:
      engine: Its rows.
      step: The stand-in engine's own, never taken.
      decisions: Decisions per row.
      prefixes: One entry per row, or empty: every row a new world.
      actions: Actions to force, negative where sampled; None samples all.
      teacher: Rows whose outcomes are forced.

    Returns:
      rollout: Random valid frames of the Craftax schema, logp 0.

    """
    assert step is _undecoded
    rows = engine.rows
    assert len(prefixes) in {0, rows}
    base_cells, base_aux = _dream_frames(rows, decisions)
    cells, aux = base_cells.clone(), base_aux.clone()
    reward = torch.zeros(rows, decisions, dtype=torch.int16)
    done = torch.zeros(rows, decisions, dtype=torch.bool)
    starts = torch.zeros(rows, decisions + 1, dtype=torch.bool)
    for row in range(rows):
        prefix = prefixes[row] if prefixes else None
        starts[row, 0] = prefix is None
        if prefix is not None:
            cells[row, 0] = prefix.cells[0, -1]
            aux[row, 0] = prefix.aux[0, -1]
        if teacher is not None and bool(teacher.rows[row]):
            outcome = teacher.outcome
            cells[row, 1:] = outcome.cells[row]
            aux[row, 1:] = outcome.aux[row]
            reward[row] = outcome.reward[row]
            done[row] = outcome.done[row]
    taken = torch.zeros(rows, decisions) if actions is None else actions.clamp(min=0)
    zeros = torch.zeros(rows, decisions)
    return Rollout(
        cells=cells,
        aux=aux,
        starts=starts,
        frame_logp=torch.zeros(rows, decisions + 1, craftax_schema().frame_slots),
        invalid=torch.zeros(rows, decisions + 1, cells.shape[2], dtype=torch.bool),
        action=taken.to(torch.uint8),
        reward=reward,
        done=done,
        action_logp=zeros,
        reward_logp=zeros,
        done_logp=zeros,
    )


@cache
def _dream_frames(rows: int, decisions: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reuse seeded stand-in frames; each rollout edits only its own clones."""
    played = [random_segment(craftax_schema(), decisions, seed=r) for r in range(rows)]
    return (
        torch.stack([segment.cells for segment in played]),
        torch.stack([segment.aux for segment in played]),
    )


def _episode(segment: Segment) -> Episode:
    """Return an archived episode of a complete segment."""
    return Episode(
        receipt=Receipt(
            world_seed=0,
            sampling_seed=1,
            initial_state_hash=2,
            arm=3,
            split=1,
        ),
        actions=segment.actions,
        hashes=torch.zeros(1, dtype=torch.int64),
        cells=segment.cells,
        aux=segment.aux,
        reward=segment.reward,
        done=segment.done,
        summary={"death": 1, "achievements": []},
    )


def tiny_trained(
    experiment: str,
    checkpoint: Path,
    *,
    overrides: Sequence[str] = (),
) -> tuple[WorldModel, WorldModelLoop.Config]:
    """Stand in for ``load_world_model``: a tiny model and the smoke experiment."""
    del experiment, checkpoint, overrides
    return tiny_model(small_schema()), exp_smoke()


def _write_val_archive(root: Path, *, lengths: Sequence[int] = (9, 12, 10, 14)) -> None:
    """Publish arm-3 validation episodes, alternating deaths and survivals."""
    directory = root / "val" / "arm3" / "w0"
    directory.mkdir(parents=True)
    episodes: list[Episode] = []
    for index, decisions in enumerate(lengths):
        segment = random_segment(craftax_schema(), decisions, seed=index, terminal=True)
        aux = segment.aux.clone()
        aux[:, dream_eval.FIELDS.index("floor")] = (
            torch.arange(decisions) * 8 // decisions
        )
        died = index % 2 == 0
        reward = segment.reward.clone().clamp(min=0)
        reward[-1] = -1 if died else 0
        episodes.append(
            Episode(
                receipt=Receipt(
                    world_seed=index,
                    sampling_seed=1,
                    initial_state_hash=2,
                    arm=3,
                    split=1,
                ),
                actions=segment.actions,
                hashes=torch.zeros(1, dtype=torch.int64),
                cells=segment.cells,
                aux=aux,
                reward=reward,
                done=segment.done,
                summary={"death": int(died), "achievements": []},
            ),
        )
    write_shard(directory, index=0, episodes=episodes, provenance={})


def _compared_head(
    real: Sequence[dream_eval.Features],
    dream: Sequence[dream_eval.Features],
    *,
    horizons: Sequence[int],
    resamples: int,
    permutations: int,
    seed: int,
) -> dict[str, PlainTree]:
    """Stand in for ``dream_eval.compare``, called as the real one was in that test."""
    assert (len(real), len(dream), list(horizons)) == (4, 8, [1])
    assert (resamples, permutations, seed) == (4, 2, 0)
    return _COMPARED_HEAD


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
