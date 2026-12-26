"""Check the engine checks, each on a tiny model of the cut schema, and the script.

The checks pass on any correct engine whatever its schema; the cut schema
decodes 7 slots a frame where Craftax's decodes 150.
"""

from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, cast, override
from unittest import mock

import copy
import dataclasses
import itertools
import math
import sys

from scipy import stats
from torch import Tensor
from treekle import PlainTree, from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.archive import (
    Episode,
    ManifestLine,
    Receipt,
    write_corpus,
    write_shard,
)
from priml.baselines.craftax.world_model.capture.seeds import TRAIN, VALIDATION
from priml.baselines.craftax.world_model.engine import (
    Control,
    Decision,
    Engine,
    JobResult,
    Prefix,
    StartResult,
)
from priml.baselines.craftax.world_model.model import WorldModel
from priml.baselines.craftax.world_model.scripts import engine_checks
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.session import Stream
from priml.baselines.craftax.world_model.testing import (
    random_segment,
    small_schema,
    tiny_model,
)


@pytest.fixture(scope="module")
def checked() -> engine_checks.Checked:
    """Return a tiny model of the cut schema in its three forms, and two decisions."""
    model = tiny_model(small_schema())
    return engine_checks.Checked(
        sdpa=model,
        trained=copy.deepcopy(model),
        sampler=copy.deepcopy(model).to(dtype=torch.bfloat16),
        autocast=nullcontext(),
        segment=random_segment(small_schema(), 2, seed=3),
        t_max=32,
    )


def test_the_engine_scores_a_segment_as_the_training_forward_does(
    checked: engine_checks.Checked,
) -> None:
    results = engine_checks.check_teacher_forced(checked, tolerance=2e-3)
    fp32 = from_plain(results["1_teacher_forced_fp32"], dict[str, object])
    assert fp32["jobs"] == 3
    assert fp32["passed"] is True
    bf16 = from_plain(
        results["1_teacher_forced_bf16_vs_training_numerics"],
        dict[str, object],
    )
    assert from_plain(bf16["max_abs_slot_logp_diff"], float) >= 0


def test_a_prefilled_row_decides_as_a_row_that_stepped_there(
    checked: engine_checks.Checked,
) -> None:
    results = engine_checks.check_prefill(checked, tolerance=2e-3)
    entry = from_plain(
        results["2_prefill_then_step_equals_step_only_fp32"],
        dict[str, object],
    )
    assert entry["free_decisions_identical_tokens"] == "8/8"
    assert entry["passed"] is True


def test_a_reset_row_samples_anew_and_leaves_the_other_row_exact(
    checked: engine_checks.Checked,
) -> None:
    results = engine_checks.check_reset(checked.sampler, t_max=checked.t_max)
    entry = from_plain(results["3_reset_one_row_leaves_others_bf16"], dict[str, object])
    assert entry["passed"] is True


def test_gumbel_max_draws_follow_the_action_heads_softmax(
    checked: engine_checks.Checked,
) -> None:
    results = engine_checks.check_gumbel(
        checked.sampler,
        segment=checked.segment,
        t_max=checked.t_max,
        draws=2_000,
    )
    entry = from_plain(
        results["4_gumbel_max_matches_softmax_action_head"],
        dict[str, object],
    )
    chi, degrees = from_plain(entry["chi_square"], float), entry["degrees_of_freedom"]
    assert entry["p_value"] == stats.chi2.sf(chi, from_plain(degrees, int))
    assert entry["passed"] is True


def test_a_seed_repeats_its_tokens_and_a_session_reloads_as_saved(
    checked: engine_checks.Checked,
) -> None:
    # The float32 model: the check is the same in any dtype, and on the CPU it takes
    # 1.8x as long in bfloat16 (measured). The reset and Gumbel checks run bfloat16.
    results = engine_checks.check_seed_and_session(checked.sdpa, t_max=checked.t_max)
    entry = from_plain(results["5_fixed_seed_and_session_reload"], dict[str, object])
    assert entry["passed"] is True


@pytest.mark.parametrize(
    ("slot", "action", "passed"),
    [(0.5, 0.5, True), (0.75, 0.0, False), (0.0, 0.75, False)],
)
def test_teacher_forcing_passes_up_to_its_tolerance_in_slots_and_actions(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    slot: float,
    action: float,
    passed: bool,
) -> None:
    trained = torch.tensor([[0.0, 0.0, -9.0], [-1.0, -2.0, -3.0], [-1.0, -1.0, -1.0]])
    actions = torch.tensor([-1.0, -2.0])
    scored = mock.Mock(return_value=(trained, actions))
    engine = trained + torch.tensor([[0.0], [0.0], [slot]])
    decoded = mock.Mock(return_value=(engine, actions - torch.tensor([action, 0.0])))
    monkeypatch.setattr(engine_checks, "training_logp", scored)
    monkeypatch.setattr(engine_checks, "engine_logp", decoded)
    results = engine_checks.check_teacher_forced(checked, tolerance=0.5)
    assert results["1_teacher_forced_fp32"] == {
        "max_abs_slot_logp_diff": slot,
        "mean_abs_slot_logp_diff": pytest.approx(slot / 3),
        "max_abs_action_logp_diff": action,
        "jobs": 3,
        "tolerance": 0.5,
        "passed": passed,
    }
    bf16 = cast(dict[str, float], results["1_teacher_forced_bf16_vs_training_numerics"])
    assert bf16["max_abs_slot_logp_diff"] == slot
    assert bf16["max_abs_action_logp_diff"] == action
    training = bf16["mean_total_logp_per_decision_training"]
    assert training == pytest.approx((-6 - 3) / 2)
    decoding = bf16["mean_total_logp_per_decision_engine"]
    assert decoding == pytest.approx((-6 - 3 + 3 * slot) / 2)


@pytest.mark.parametrize(
    ("slot", "action", "passed"),
    [(0.5, 0.5, True), (math.inf, 0.0, False), (0.0, math.inf, False)],
)
def test_teacher_forcing_fails_an_infinite_difference_at_any_tolerance(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    slot: float,
    action: float,
    passed: bool,
) -> None:
    trained, engine = torch.zeros(2, 3), torch.zeros(2, 3)
    engine[1, 2] = -slot
    actions = mock.Mock(return_value=(trained, torch.zeros(1)))
    decoded = mock.Mock(return_value=(engine, torch.tensor([-action])))
    monkeypatch.setattr(engine_checks, "training_logp", actions)
    monkeypatch.setattr(engine_checks, "engine_logp", decoded)
    results = engine_checks.check_teacher_forced(checked, tolerance=math.inf)
    entry = cast(dict[str, object], results["1_teacher_forced_fp32"])
    assert entry["passed"] is passed


def test_a_segment_of_several_blocks_scores_every_decision(
    checked: engine_checks.Checked,
) -> None:
    segment = random_segment(small_schema(), 128, seed=4)
    slots, action = engine_checks.training_logp(
        checked.sdpa,
        segment,
        context=nullcontext(),
    )
    assert (len(slots), len(action)) == (129, 128)


def test_a_prefill_passes_at_a_tolerance_of_its_largest_difference(
    checked: engine_checks.Checked,
) -> None:
    entry = _prefill_entry(checked, tolerance=1.0)
    difference = cast(float, entry["max_abs_logp_diff"])
    assert _prefill_entry(checked, tolerance=difference)["passed"] is True


def test_a_prefill_of_a_single_decision_passes(checked: engine_checks.Checked) -> None:
    segment = random_segment(small_schema(), 1, seed=3)
    entry = _prefill_entry(
        dataclasses.replace(checked, segment=segment),
        tolerance=2e-3,
    )
    assert entry["passed"] is True


def test_a_prefill_of_a_model_that_decides_nan_fails(
    checked: engine_checks.Checked,
) -> None:
    broken = copy.deepcopy(checked.sdpa)
    for parameter in broken.parameters():
        torch.nn.init.constant_(parameter, float("nan"))
    entry = _prefill_entry(dataclasses.replace(checked, sdpa=broken), tolerance=1.0)
    assert math.isnan(cast(float, entry["max_abs_logp_diff"]))
    assert entry["passed"] is False


@pytest.mark.parametrize(("off", "passed"), [(0.5, True), (math.inf, False)])
def test_a_prefill_fails_an_infinite_difference_at_any_tolerance(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    off: float,
    passed: bool,
) -> None:
    monkeypatch.setattr(_OffOncePrefilled, "off", off)
    monkeypatch.setattr(engine_checks, "Engine", _OffOncePrefilled)
    entry = _prefill_entry(checked, tolerance=math.inf)
    assert entry["max_abs_logp_diff"] == pytest.approx(off, abs=1e-3)
    assert entry["passed"] is passed


@pytest.mark.parametrize("moved", ["action", "tokens"])
def test_a_prefill_that_decides_another_action_or_job_fails(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    moved: str,
) -> None:
    monkeypatch.setattr(_OffOncePrefilled, moved, 1)
    monkeypatch.setattr(engine_checks, "Engine", _OffOncePrefilled)
    entry = _prefill_entry(checked, tolerance=1.0)
    assert entry["free_decisions_identical_tokens"] == "0/8"
    assert entry["passed"] is False


class _OffOncePrefilled(Engine):
    """Stand in for ``Engine``: its decisions are off once it is prefilled.

    Their log-probabilities are ``off`` too low, and their actions and tokens
    ``action`` and ``tokens`` too high.
    """

    off: ClassVar[float] = 0.0
    action: ClassVar[int] = 0
    tokens: ClassVar[int] = 0
    prefilled = False

    @override
    def prefill(self, rows: Tensor, prefix: Prefix) -> None:
        """Prefill, and note it."""
        super().prefill(rows, prefix)
        self.prefilled = True

    @override
    def decide(self, control: Control) -> Decision:
        """Decide; move the decision if prefilled."""
        decision = super().decide(control)
        if not self.prefilled:
            return decision
        return dataclasses.replace(
            decision,
            action=decision.action + self.action,
            job=JobResult(
                tokens=decision.job.tokens + self.tokens,
                logp=decision.job.logp - self.off,
            ),
        )


@pytest.mark.parametrize(
    ("lost", "agrees"),
    [
        ("last frame", (True, False)),
        ("decision", (False, True)),
        ("past", (True, True)),
    ],
)
def test_a_prefill_of_another_history_fails(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    lost: str,
    agrees: tuple[bool, bool],
) -> None:
    prefix = engine_checks.segment_prefix(checked.segment)
    other = {
        "last frame": dataclasses.replace(prefix, cells=prefix.cells.flip(1)),
        "decision": dataclasses.replace(
            prefix,
            cells=prefix.cells[:, 1:],
            aux=prefix.aux[:, 1:],
            actions=prefix.actions[:, 1:],
        ),
        "past": dataclasses.replace(prefix, actions=prefix.actions.flip(1)),
    }
    monkeypatch.setattr(
        engine_checks,
        "segment_prefix",
        mock.Mock(return_value=other[lost]),
    )
    entry = _prefill_entry(checked, tolerance=1e-6)
    assert (entry["length_equal"], entry["frame_equal"]) == agrees
    assert entry["passed"] is False


def _prefill_entry(
    checked: engine_checks.Checked,
    *,
    tolerance: float,
) -> dict[str, object]:
    """Return the prefill check's entry."""
    results = engine_checks.check_prefill(checked, tolerance=tolerance)
    entry = results["2_prefill_then_step_equals_step_only_fp32"]
    return cast(dict[str, object], entry)


@pytest.mark.parametrize(
    ("change", "entry"),
    [
        ({}, {"row1_identical": True, "row0_changed": True, "reset_row_started": True}),
        ({"action": 2}, {"row1_identical": False}),
        ({"tokens": 2}, {"row1_identical": False}),
        ({"logp": 2}, {"row1_identical": False}),
        ({"logp0": 0}, {"row0_changed": False}),
        ({"started": 0}, {"reset_row_started": False}),
    ],
    ids=["right", "action", "tokens", "logp", "row0_unmoved", "not_started"],
)
def test_a_reset_check_fails_for_each_way_a_reset_can_go_wrong(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, int],
    entry: dict[str, bool],
) -> None:
    engines: list[_ScriptedEngine] = []

    def engine(model: WorldModel, **settings: object) -> _ScriptedEngine:
        del model, settings
        engines.append(_ScriptedEngine(change if engines else None))
        return engines[-1]

    monkeypatch.setattr(engine_checks, "Engine", engine)
    monkeypatch.setattr(engine_checks, "no_done", _no_control)
    results = engine_checks.check_reset(checked.sampler, t_max=32)
    whole = {"row1_identical": True, "row0_changed": True, "reset_row_started": True}
    assert results["3_reset_one_row_leaves_others_bf16"] == {
        **whole,
        **entry,
        "passed": all((whole | entry).values()),
    }
    assert [e.resets for e in engines] == [[], [(1, [True, False])]]


class _ScriptedEngine:
    """Decide two rows by script: every row, step and part of a decision apart.

    Given a ``change``, row 0 starts again at step 1 and samples otherwise from
    then on, as after a reset, but for the change: ``action``, ``tokens`` or
    ``logp`` adds its value to row 1's at the last step, ``logp0`` is what row
    0's log-probability moves by, and ``started`` whether row 0 starts.
    """

    def __init__(self, change: dict[str, int] | None) -> None:
        self.change = change
        self.steps = 0
        self.resets: list[tuple[int, list[object]]] = []

    def step(self, control: object) -> tuple[StartResult, Decision]:
        """Return the step's script."""
        del control
        base = 100 * self.steps + torch.tensor([0, 10])
        action, tokens, logp = base + 1, base[:, None] + 2, base[:, None] + 3.0
        started = torch.tensor([self.steps == 0] * 2)
        if self.change is not None and self.steps:
            started[0] = self.steps == 1 and bool(self.change.get("started", 1))
            logp[0] += self.change.get("logp0", 1)
        if self.change is not None and self.steps == 2:
            action[1] += self.change.get("action", 0)
            tokens[1] += self.change.get("tokens", 0)
            logp[1] += self.change.get("logp", 0)
        self.steps += 1
        job = JobResult(tokens=tokens, logp=logp)
        return (
            StartResult(started=started, job=job),
            Decision(action=action, action_logp=torch.zeros(2), job=job),
        )

    def reset(self, rows: Tensor) -> None:
        """Note the reset and the steps before it."""
        self.resets.append((self.steps, rows.tolist()))


def _no_control(engine: object) -> object:
    """Stand in for ``no_done``: the scripted engine reads no control."""
    return engine


@pytest.mark.parametrize(
    ("counts", "terms"),
    [
        ((60, 34, 5, 1), (0.0, 0.0, 0.5**2 / 5.5, 0.5**2 / 0.5)),
        ((58, 36, 6, 0), (2**2 / 60, 2**2 / 34, 0.5**2 / 5.5, 0.5**2 / 0.5)),
        ((20, 40, 30, 10), (40**2 / 60, 6**2 / 34, 24.5**2 / 5.5, 9.5**2 / 0.5)),
    ],
    ids=["near", "last_action_never_drawn", "far"],
)
def test_the_gumbel_check_is_pearsons_chi_square_of_the_draws(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    counts: tuple[int, ...],
    terms: tuple[float, ...],
) -> None:
    """100 draws expected 60, 34, 5.5 and 0.5 times: the last alone is the rare bin."""
    head = torch.tensor([0.6, 0.34, 0.055, 0.005])

    def action_logits(engine: Engine) -> Tensor:
        del engine
        return head.log()[None]

    def drawn(logits: Tensor, *, generator: torch.Generator) -> Tensor:
        del generator
        assert logits.shape == (100, 4)
        return torch.repeat_interleave(torch.arange(4), torch.tensor(counts))

    monkeypatch.setattr(engine_checks, "gumbel_max", drawn)
    monkeypatch.setattr(Engine, "action_logits", action_logits)
    results = engine_checks.check_gumbel(
        checked.sampler,
        segment=checked.segment,
        t_max=32,
        draws=100,
    )
    chi = sum(terms)
    p = float(stats.chi2.sf(chi, 3))
    assert results["4_gumbel_max_matches_softmax_action_head"] == {
        "chi_square": pytest.approx(chi, rel=1e-5),
        "degrees_of_freedom": 3,
        "p_value": pytest.approx(p, rel=1e-4),
        "draws": 100,
        "entropy_nats": pytest.approx(-float((head * head.log()).sum())),
        "passed": p > 0.001,
    }


@pytest.mark.parametrize(
    ("logits", "counts", "passed"),
    [
        ((0.0, 0.0, -1_000.0), (50, 50, 0), True),
        ((0.0, 0.0, -1_000.0), (50, 49, 1), False),
        ((0.0, 0.0, -math.inf), (50, 49, 1), False),
        # The third action shares the rare bin, which then expects 0.9 draws.
        ((0.0, 0.0, -4.0, -1_000.0), (50, 50, 0, 0), True),
        ((0.0, 0.0, -4.0, -1_000.0), (50, 49, 0, 1), False),
    ],
)
def test_the_gumbel_check_fails_a_draw_of_an_action_of_probability_zero(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    logits: tuple[float, ...],
    counts: tuple[int, ...],
    passed: bool,
) -> None:
    head = mock.Mock(return_value=torch.tensor([logits]))
    draws = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    monkeypatch.setattr(engine_checks, "gumbel_max", mock.Mock(return_value=draws))
    monkeypatch.setattr(Engine, "action_logits", head)
    results = engine_checks.check_gumbel(
        checked.sampler,
        segment=checked.segment,
        t_max=32,
        draws=100,
    )
    entry = results["4_gumbel_max_matches_softmax_action_head"]
    assert cast(dict[str, object], entry)["passed"] is passed


def test_the_gumbel_check_repeats_whatever_the_global_seed(
    checked: engine_checks.Checked,
) -> None:
    results: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        results.append(
            engine_checks.check_gumbel(
                checked.sampler,
                segment=checked.segment,
                t_max=32,
                draws=200,
            ),
        )
    assert results[0] == results[1]


@pytest.mark.parametrize("broken", ["seed", "session"])
def test_an_unseeded_engine_or_a_lossy_session_file_fails(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    broken: str,
) -> None:
    if broken == "seed":
        seeds = itertools.count()

        def engine(
            model: WorldModel,
            *,
            rows: int,
            t_max: int,
            generator: torch.Generator,
        ) -> Engine:
            generator.manual_seed(next(seeds))
            return Engine(model, rows=rows, t_max=t_max, generator=generator)

        monkeypatch.setattr(engine_checks, "Engine", engine)
    else:

        def load(path: Path) -> Stream:
            stream = loaded(path)
            return dataclasses.replace(stream, reward=stream.reward + 1)

        loaded = Stream.load
        monkeypatch.setattr(Stream, "load", load)
    results = engine_checks.check_seed_and_session(checked.sdpa, t_max=32)
    assert results["5_fixed_seed_and_session_reload"] == {
        "same_seed_identical": broken != "seed",
        "session_reload_identical": broken != "session",
        "session_decisions": 5,
        "passed": False,
    }


def test_a_forced_control_starts_unrewarded_and_ends_on_the_last_frame(
    checked: engine_checks.Checked,
) -> None:
    segment = random_segment(small_schema(), 2, seed=3, terminal=True)
    engine = Engine(checked.sdpa, rows=2, t_max=8, generator=torch.Generator())
    control = engine_checks.forced_control(engine, segment, 1)
    start = engine.outcome(control.start_tokens)
    assert (start.reward.tolist(), start.done.tolist()) == ([0, 0], [False, False])
    assert torch.equal(start.cells[1], segment.cells[0].long())
    job = engine.outcome(control.job_tokens)
    assert job.done.tolist() == [True, True]
    assert job.reward.tolist() == [int(segment.reward[1])] * 2
    assert torch.equal(job.cells[0], segment.cells[1].long())


@pytest.mark.parametrize(
    ("check", "generators"),
    [("forced", 2), ("prefill", 2), ("reset", 2), ("gumbel", 2), ("session", 3)],
)
def test_a_check_asks_for_its_generators_on_the_models_device(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    check: str,
    generators: int,
) -> None:
    model, segment = checked.sampler, checked.segment
    checks = {
        "forced": partial(engine_checks.check_teacher_forced, checked, tolerance=1.0),
        "prefill": partial(engine_checks.check_prefill, checked, tolerance=1.0),
        "reset": partial(engine_checks.check_reset, model, t_max=32),
        "gumbel": partial(
            engine_checks.check_gumbel,
            model,
            segment=segment,
            t_max=32,
            draws=9,
        ),
        "session": partial(engine_checks.check_seed_and_session, model, t_max=32),
    }
    asked: list[object] = []

    def generator(device: torch.device | None = None) -> torch.Generator:
        asked.append(device)
        return torch.Generator("cpu")

    stand_in = SimpleNamespace(**(vars(torch) | {"Generator": generator}))
    monkeypatch.setattr(engine_checks, "torch", stand_in)
    checks[check]()
    assert asked == [checked.sdpa.start.device] * generators


@pytest.mark.parametrize("failing", [None, "3_reset", "5_seed"])
def test_run_checks_runs_the_five_in_order_and_passes_if_each_does(
    checked: engine_checks.Checked,
    monkeypatch: pytest.MonkeyPatch,
    failing: str | None,
) -> None:
    ran: list[tuple[str, object]] = []

    def check(name: str, model: object, **settings: object) -> dict[str, PlainTree]:
        ran.append((name, model))
        assert settings in (
            {"tolerance": 2e-3},
            {"t_max": 32},
            {"segment": checked.segment, "t_max": 32, "draws": 9},
        )
        return {name: {"passed": name != failing}, f"{name}_numerics": {"diff": 0.5}}

    for name, attribute in (
        ("1_teacher", "check_teacher_forced"),
        ("2_prefill", "check_prefill"),
        ("3_reset", "check_reset"),
        ("4_gumbel", "check_gumbel"),
        ("5_seed", "check_seed_and_session"),
    ):
        monkeypatch.setattr(engine_checks, attribute, partial(check, name))
    results = engine_checks.run_checks(checked, tolerance=2e-3, draws=9)
    assert ran == [
        ("1_teacher", checked),
        ("2_prefill", checked),
        ("3_reset", checked.sampler),
        ("4_gumbel", checked.sampler),
        ("5_seed", checked.sampler),
    ]
    assert list(results)[-1] == "all_passed"
    assert len(results) == 2 * 5 + 1
    assert results["all_passed"] is (failing is None)


def test_main_runs_the_checks_on_the_runs_models_and_the_corpus_segment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tiny_model(small_schema())
    config = SimpleNamespace(
        dataset=SimpleNamespace(t_g=32),
        step=SimpleNamespace(dtype_autocast=None),
    )
    loads_of: list[tuple[str, Path, list[str]]] = []

    def load_world_model(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: list[str],
    ) -> tuple[WorldModel, object]:
        loads_of.append((experiment, checkpoint, overrides))
        return model, config

    def load_trained(
        experiment: str,
        checkpoint: Path,
        *,
        overrides: list[str],
        device: torch.device,
    ) -> tuple[WorldModel, object]:
        assert device == torch.device("cpu")
        loads_of.append((experiment, checkpoint, overrides))
        return model, config

    ran: list[tuple[engine_checks.Checked, float, int]] = []

    def run_checks(
        given: engine_checks.Checked,
        *,
        tolerance: float,
        draws: int,
    ) -> dict[str, PlainTree]:
        ran.append((given, tolerance, draws))
        return {"1_teacher_forced_fp32": {"passed": True}, "all_passed": True}

    monkeypatch.setattr(engine_checks, "load_world_model", load_world_model)
    monkeypatch.setattr(engine_checks, "load_trained", load_trained)
    monkeypatch.setattr(engine_checks, "run_checks", run_checks)
    output = tmp_path / "new" / "out" / "checks.json"
    checkpoint, corpus = tmp_path / "step.pt", _corpus(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "engine_checks.py",
            *(str(checkpoint), str(corpus), str(output)),
            *("--experiment", "experiments.exp_smoke", "--override", "a=1"),
            *("--decisions", "4", "--draws", "200", "--device", "cpu"),
        ],
    )
    assert engine_checks.main() == 0
    assert loads_of == [("experiments.exp_smoke", checkpoint, ["a=1"])] * 2
    ((given, tolerance, draws),) = ran
    assert (tolerance, draws, given.t_max) == (2e-3, 200, 32)
    assert given.sdpa is given.trained is model
    assert given.sampler is not model
    assert next(given.sampler.parameters()).dtype == torch.bfloat16
    assert next(model.parameters()).dtype == torch.float32
    assert given.segment.actions.tolist() == [8] * 4
    assert isinstance(given.autocast, nullcontext)
    results = json_loads(output.read_text(), dict[str, object])
    assert list(results.items()) == [
        ("checkpoint", str(checkpoint)),
        ("corpus", str(corpus)),
        ("decisions", 4),
        ("1_teacher_forced_fp32", {"passed": True}),
        ("all_passed", True),
    ]
    assert engine_checks.main() == 0, "a rerun replaces its report"


def test_help_shows_what_the_program_does() -> None:
    text = help_text(engine_checks.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


@pytest.mark.parametrize("origin", [b"", b"branch state"])
def test_the_segment_is_the_first_long_enough_validation_episode(
    tmp_path: Path,
    origin: bytes,
) -> None:
    corpus = _corpus(tmp_path, origin=origin)
    segment = engine_checks.real_segment(corpus, decisions=7)
    assert len(segment.actions) == len(segment.reward) == len(segment.done) == 7
    assert len(segment.cells) == len(segment.aux) == 8
    assert int(segment.actions[0]) == 8
    assert segment.starts_episode == (not origin)
    longest = engine_checks.real_segment(corpus, decisions=8)
    assert len(longest.actions) == 8
    with pytest.raises(ValueError, match="long enough"):
        engine_checks.real_segment(corpus, decisions=10)


def _corpus(root: Path, *, origin: bytes = b"") -> Path:
    """Publish one long training episode, then validation episodes from ``origin``."""
    entries: list[tuple[Path, ManifestLine]] = []
    for split, seeds in ((TRAIN, [10]), (VALIDATION, [3, 8, 9])):
        directory = root / ("train" if split == TRAIN else "val") / "arm3" / "w0"
        directory.mkdir(parents=True)
        episodes = [
            _episode(
                2 + seed,
                split=split,
                world_seed=seed,
                origin=origin if split == VALIDATION else b"",
            )
            for seed in seeds
        ]
        line = write_shard(directory, index=0, episodes=episodes, provenance={})
        entries.append((directory, line))
    path = root / "corpora" / "test.json"
    write_corpus(path, entries=entries)
    return path


def _episode(decisions: int, *, split: int, world_seed: int, origin: bytes) -> Episode:
    """Return a terminal episode of constant frames, its actions the seed."""
    done = torch.zeros(decisions, dtype=torch.bool)
    done[-1] = True
    return Episode(
        receipt=Receipt(
            world_seed=world_seed,
            sampling_seed=0,
            initial_state_hash=0,
            arm=3,
            split=split,
        ),
        actions=torch.full((decisions,), world_seed, dtype=torch.uint8),
        hashes=torch.zeros(decisions // 256 + 1, dtype=torch.int64),
        cells=torch.zeros(decisions, 99, 8, dtype=torch.uint8),
        aux=torch.ones(decisions, 51, dtype=torch.int16),
        reward=torch.zeros(decisions, dtype=torch.int16),
        done=done,
        summary={},
        origin=origin,
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
