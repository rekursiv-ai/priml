"""Check the feature gates script on the CPU: its history, reference, graph and report.

The script's CUDA calls run through ``CpuTorch``, a stand-in for its ``torch``
whose graphs re-run the captured engine call on replay, so every graphed step
is the eager step it captured.
"""

from __future__ import annotations

from functools import partial, partialmethod
from typing import TYPE_CHECKING, Final, cast
from unittest import mock

import copy
import itertools
import math
import sys

from configgle import PartialConfig
from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model import feature
from priml.baselines.craftax.world_model.codec import decode
from priml.baselines.craftax.world_model.feature import (
    FeatureEngine,
    MaskedCacheAttention,
    Sliding,
    WorldModelFeature,
)
from priml.baselines.craftax.world_model.feature_test import (
    HOOK,
    KEEP,
    T_MAX,
    _drive,
    _Flash4Interface,
    _frames,
    _make_source,
    _sliding_config,
    _two_layer_model,
)
from priml.baselines.craftax.world_model.scripts import feature_gates
from priml.baselines.craftax.world_model.scripts.engine_checks_test import _corpus
from priml.baselines.craftax.world_model.scripts.feature_gates import (
    GraphedStep,
    HeldHistory,
    Span,
    attention_gap,
    compare,
    reference_features,
    run_steps,
    time_step,
    validation_prefixes,
)
from priml.baselines.craftax.world_model.scripts.testing import (
    Clock,
    CpuTorch,
    FakeCuda,
    help_text,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from torch import Tensor

    from priml.baselines.craftax.world_model.model import WorldModel


def test_held_history_opens_a_span_per_episode_window_reprefill_and_resume() -> None:
    history = HeldHistory(2, t_max=8, keep=2)
    for t in range(3):
        history.hook(t, steps=1)
        history.step(t, resets=[1] if t == 2 else [], windows=[0] if t == 1 else [])
    assert [(s.row, s.first, s.starts_episode, s.steps) for s in history.spans] == [
        (0, 0, True, [0]),
        (1, 0, True, [0, 1]),
        (0, 1, False, [1, 2]),
        (1, 2, True, [2]),
    ]
    assert history._length == [3, 2]
    history.hook(3, steps=4)
    assert [(s.row, s.first) for s in history.spans[4:]] == [(0, 1), (1, 1)]
    assert history._length == [3, 3]
    history.resume(1, 9, first=5, anchored=True)
    assert history.spans[-1] == Span(row=1, first=5, starts_episode=True, steps=[])
    assert history._length[1] == 2 * 4 - 1 + 1


def test_eager_steps_match_the_reference_of_the_held_history(
    source: WorldModelFeature,
) -> None:
    rows, steps = 2, 10
    cells, aux, actions = _frames(rows, steps)
    engine = source.make_engine(rows=rows, device=torch.device("cpu"))
    history = HeldHistory(rows, t_max=T_MAX, keep=KEEP)
    got = run_steps(
        engine,
        engine,
        obs=decode(cells, aux),
        actions=actions,
        resets={5: [0]},
        windows={3: [1]},
        hook=HOOK,
        history=history,
    )
    assert [(s.row, s.first, s.starts_episode) for s in history.spans] == [
        (0, 0, True),
        (1, 0, True),
        (1, 3, False),
        (0, 5, True),
        (1, 8 - KEEP, False),
    ]
    want = reference_features(
        source.model,
        layers=2,
        cells=cells,
        aux=aux,
        actions=actions,
        spans=history.spans,
    )
    torch.testing.assert_close(got, want, rtol=0, atol=2e-6)
    row_zero = [s for s in history.spans if s.row == 0]
    partial_want = reference_features(
        source.model,
        layers=2,
        cells=cells,
        aux=aux,
        actions=actions,
        spans=row_zero,
    )
    assert bool(partial_want[1].isnan().all())
    torch.testing.assert_close(partial_want[0], want[0], rtol=0, atol=2e-6)
    tapped_lower = reference_features(
        source.model,
        layers=1,
        cells=cells,
        aux=aux,
        actions=actions,
        spans=row_zero,
    )
    assert not torch.allclose(tapped_lower[0], want[0])


def test_a_graphed_step_replays_the_eager_step_exactly(
    source: WorldModelFeature,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install(monkeypatch)
    rows, steps = 3, 10
    cells, aux, actions = _frames(rows, steps)
    runs: list[Tensor] = []
    for graphed in (False, True):
        engine = source.make_engine(rows=rows, device=torch.device("cpu"))
        runs.append(
            run_steps(
                GraphedStep(engine, rows=rows) if graphed else engine,
                engine,
                obs=decode(cells, aux),
                actions=actions,
                resets={5: [0], 9: [1]},
                hook=HOOK,
                history=HeldHistory(rows, t_max=T_MAX, keep=KEEP),
            ),
        )
    assert torch.equal(runs[0], runs[1])
    assert fake.cuda.replays == steps
    assert len(fake.cuda.graphs) == 1


def test_a_graphed_step_captures_each_new_plan_on_first_replay(
    monkeypatch: pytest.MonkeyPatch,
    source: WorldModelFeature,
) -> None:
    fake = _install(monkeypatch)
    config = _sliding_config()
    config.weights = PartialConfig(copy.deepcopy, x=source.model)
    sliding = config.history
    assert isinstance(sliding, Sliding.Config)
    sliding.fallback_rows = 1
    source = config.make()
    rows, steps = 4, 9
    cells, aux, actions = _frames(rows, steps)
    obs = decode(cells, aux)
    starts: list[dict[int, bool]] = [
        {},
        {2: True},
        {2: True, 4: True},
        {2: True, 4: False},
    ]
    runs: list[Tensor] = []
    graphed: GraphedStep | None = None
    for wrap in (False, True):
        engine = source.make_engine(rows=rows, device=torch.device("cpu"))
        step = GraphedStep(engine, rows=rows) if wrap else engine
        got, _, _ = _drive(
            step,
            engine,
            obs=obs,
            actions=actions,
            starts=starts,
            hook=2,
        )
        runs.append(got)
        if isinstance(step, GraphedStep):
            graphed = step
    assert torch.equal(runs[0], runs[1])
    assert graphed is not None
    assert sorted(graphed.graphs) == [0, 1, 2, 4]
    assert len(fake.cuda.graphs) == 4


def test_a_capture_warms_up_and_records_on_one_side_stream_ordered_with_main(
    source: WorldModelFeature,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install(monkeypatch)
    engine = source.make_engine(rows=2, device=torch.device("cpu"))
    GraphedStep(engine, rows=2)
    assert [call for call, _ in itertools.groupby(fake.cuda.calls)] == [
        "side 0 waits main",
        "step on side 0",
        "main waits side 0",
        "capture on side 0",
        "main waits side 0",
    ]


def test_compare_reports_rms_max_cosine_and_argmax_agreement() -> None:
    want = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    got = torch.tensor([[3.0, 0.0], [8.0, 6.0]])
    head = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    stats = compare(got, want, head)
    assert stats == {
        "rel_rms": pytest.approx(cast(float, (68 / 25) ** 0.5)),
        "max_abs": 8.0,
        "min_cos": pytest.approx(0.6),
        "argmax_agree": 0.5,
        "points": 2.0,
    }
    same = compare(want, want, head)
    assert (same["rel_rms"], same["min_cos"], same["argmax_agree"]) == (0, 1, 1)


def test_the_prefixes_are_the_first_long_enough_validation_episodes(
    tmp_path: Path,
) -> None:
    corpus = _corpus(tmp_path)
    cells, aux, actions = validation_prefixes(corpus, rows=2, decisions=9)
    assert actions.tolist() == [[8] * 9, [9] * 9]
    assert cells.shape == (2, 9, 99, 8)
    assert aux.shape == (2, 9, 51)
    (_, _, longer) = validation_prefixes(corpus, rows=1, decisions=10)
    assert longer.tolist() == [[9] * 10]
    with pytest.raises(ValueError, match="fewer than 3 episodes over 9"):
        validation_prefixes(corpus, rows=3, decisions=9)


def test_attention_gap_measures_a_kernel_against_masked_sdpa_per_layer() -> None:
    source = _make_source(layers=2, dtype=torch.bfloat16)
    engine = source.make_engine(rows=2, device=torch.device("cpu"))
    cells, aux, actions = _frames(2, 3)
    run_steps(
        engine,
        engine,
        obs=decode(cells, aux),
        actions=actions,
        resets={},
        hook=0,
        history=HeldHistory(2, t_max=T_MAX, keep=KEEP),
    )
    masked = attention_gap(engine, attention=MaskedCacheAttention.Config().make())
    assert masked["kernel_vs_sdpa"] == 0
    assert masked["kernel_vs_fp32"] == masked["sdpa_vs_fp32"] > 0
    assert masked["max_out"] > 0
    zero = attention_gap(engine, attention=_zero_attention)
    assert zero["kernel_vs_sdpa"] == masked["max_out"]
    assert zero["kernel_vs_fp32"] > zero["sdpa_vs_fp32"]
    # A kernel wrong in the first layer alone: the maximum over layers keeps it.
    first_wrong = attention_gap(engine, attention=_FirstLayerZero())
    assert first_wrong["kernel_vs_sdpa"] > 0


def test_attention_gap_keeps_a_kernels_nan(source: WorldModelFeature) -> None:
    engine = source.make_engine(rows=2, device=torch.device("cpu"))
    gap = attention_gap(engine, attention=_nan_attention)
    assert math.isnan(gap["kernel_vs_sdpa"])
    assert math.isnan(gap["kernel_vs_fp32"])
    assert gap["sdpa_vs_fp32"] >= 0


def test_attention_gap_asks_two_queries_a_row_even_of_an_empty_cache(
    source: WorldModelFeature,
) -> None:
    engine = source.make_engine(rows=3, device=torch.device("cpu"))
    asked: list[tuple[tuple[int, ...], Tensor]] = []

    def attention(q: Tensor, keys: Tensor, values: Tensor, seqused: Tensor) -> Tensor:
        del keys, values
        asked.append((tuple(q.shape), seqused))
        return torch.zeros_like(q)

    attention_gap(engine, attention=attention)
    assert [shape[:3] for shape, _ in asked] == [(3, 2, engine.heads)] * 2
    for _, seqused in asked:
        assert seqused.dtype == torch.int32
        assert seqused.tolist() == [2, 2, 2]


@pytest.mark.parametrize(("rows", "refilled"), [(2, 1), (5, 2)])
def test_time_step_divides_the_replays_and_shares_the_reprefill(
    source: WorldModelFeature,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    refilled: int,
) -> None:
    fake = _install(monkeypatch)
    monkeypatch.setattr(feature_gates, "time", Clock(itertools.count(7.0, 0.5)))
    reprefills: list[int] = []
    original = FeatureEngine._reprefill
    monkeypatch.setattr(
        FeatureEngine,
        "_reprefill",
        partialmethod(_counted_reprefill, original, reprefills),
    )
    frame = decode(*(part[0, 0] for part in _frames(1, 1)[:2]))
    timing = time_step(source, rows=rows, frame=frame)
    assert timing == {
        "rows": rows,
        "fill_before": 3 * T_MAX // 4,
        "step_ms": 0.25,
        "reprefill_rows": refilled,
        "reprefill_ms": 500.0,
        "reprefill_share_of_a_block": 500 / (500 + HOOK * 0.25),
    }
    assert fake.cuda.replays == 1 + 32
    assert reprefills == [refilled] * 2


def test_main_refuses_an_unknown_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    argv = ["feature_gates.py", "c.pt", "corpus.json", "gates.json"]
    monkeypatch.setattr(sys, "argv", [*argv, "--attention", "none"])
    with pytest.raises(SystemExit):
        feature_gates.main()


def test_help_shows_what_the_program_does() -> None:
    text = help_text(feature_gates.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


@pytest.mark.parametrize("after", [1, 2])
@pytest.mark.parametrize("attention", ["fa4", "masked"])
def test_main_writes_every_gate_and_exits_as_they_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attention: str,
    after: int,
) -> None:
    fake = _install(monkeypatch)
    asked = mock.Mock(wraps=fake.device)
    monkeypatch.setattr(fake, "device", asked)
    monkeypatch.setitem(
        sys.modules,
        "flash_attn.cute.interface",
        _Flash4Interface(returns_tuple=False),
    )
    loads: list[tuple[str, Path, list[str]]] = []
    for module in (feature, feature_gates):
        monkeypatch.setattr(module, "load_world_model", partial(_load, loads))
    # The timing has its own test; here only that main times the right engine.
    timed = _stub_timing(monkeypatch)
    checkpoint, output = tmp_path / "step.pt", tmp_path / "new" / "out" / "gates.json"
    corpus = _corpus(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "feature_gates.py",
            *(str(checkpoint), str(corpus), str(output)),
            *("--experiment", "exp.smoke", "--override", "a=1"),
            *("--episodes", "1", "--decisions", str(8 + after), "--replicate", "2"),
            *("--hook", str(HOOK), "--t-max", str(T_MAX), "--layers", "2"),
            *("--attention", attention, "--timing-rows", "3", "--compile"),
        ],
    )
    status = feature_gates.main()
    asked.assert_called_once_with("cuda")
    assert loads == [("exp.smoke", checkpoint, ["a=1"])] * 2
    assert fake.compiled == [
        {"fullgraph": True, "dynamic": False, "mode": "max-autotune-no-cudagraphs"},
    ] * len(fake.compiled)
    assert fake.compiled
    report = json_loads(output.read_text(), dict[str, object])
    assert (report["checkpoint"], report["corpus"]) == (str(checkpoint), str(corpus))
    assert report["rows"] == 2
    assert f"keep={T_MAX // 4}" in str(report["engine"])
    assert report["reprefill_step"] == 2 * HOOK
    g2a = from_plain(report["g2a"], dict[str, dict[str, float]])
    assert list(g2a) == ["all", "before_reprefill", "after_reprefill"]
    assert g2a["all"]["points"] == 2 * (8 + after)
    assert g2a["before_reprefill"]["points"] == 2 * 8
    assert g2a["after_reprefill"]["points"] == 2 * after
    assert g2a["all"]["argmax_agree"] == 1
    g2c = from_plain(report["g2c"], dict[str, float])
    assert (g2c["kernel_vs_sdpa"] == 0) is (attention == "masked")
    assert timed == [3]
    assert from_plain(report["timing"], dict[str, float]) == _TIMING
    gates = from_plain(report["gates"], dict[str, bool])
    summary = g2a["all"]
    assert gates == {
        "g2a": summary["rel_rms"] <= 0.012
        and summary["min_cos"] >= 0.9998
        and summary["argmax_agree"] >= 0.995,
        "g2c": g2c["kernel_vs_fp32"] <= g2c["sdpa_vs_fp32"],
    }
    assert status == (0 if all(gates.values()) else 1)
    assert ("Flash4CacheAttention" in str(report["engine"])) is (attention == "fa4")


def test_main_exits_1_when_a_gate_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(monkeypatch)
    loads: list[tuple[str, Path, list[str]]] = []
    for module in (feature, feature_gates):
        monkeypatch.setattr(module, "load_world_model", partial(_load, loads))
    monkeypatch.setattr(feature_gates, "attention_gap", _failing_gap)
    _stub_timing(monkeypatch)
    output = tmp_path / "gates.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "feature_gates.py",
            *(str(tmp_path / "step.pt"), str(_corpus(tmp_path)), str(output)),
            *("--episodes", "1", "--decisions", "6", "--hook", str(HOOK)),
            *("--t-max", str(T_MAX), "--layers", "1", "--attention", "masked"),
            *("--timing-rows", "2"),
        ],
    )
    assert feature_gates.main() == 1
    report = json_loads(output.read_text(), dict[str, object])
    assert report["reprefill_step"] == 0
    g2a = from_plain(report["g2a"], dict[str, dict[str, float]])
    assert list(g2a) == ["all", "before_reprefill"]
    assert g2a["before_reprefill"] == g2a["all"]
    assert g2a["all"]["points"] == 6
    assert g2a["all"]["rel_rms"] < 0.02, "engine and reference tap the same block"
    assert from_plain(report["gates"], dict[str, bool])["g2c"] is False


@pytest.mark.parametrize(
    ("missed", "passed"),
    [
        ({}, True),
        ({"rel_rms": 0.0121}, False),
        ({"min_cos": 0.9997}, False),
        ({"argmax_agree": 0.994}, False),
    ],
)
def test_g2a_passes_at_its_bounds_and_fails_past_any_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    missed: dict[str, float],
    passed: bool,
) -> None:
    _install(monkeypatch)
    loads: list[tuple[str, Path, list[str]]] = []
    for module in (feature, feature_gates):
        monkeypatch.setattr(module, "load_world_model", partial(_load, loads))
    bounds = {"rel_rms": 0.012, "min_cos": 0.9998, "argmax_agree": 0.995}

    def measured(got: Tensor, want: Tensor, head: Tensor) -> dict[str, float]:
        del got, want, head
        return bounds | missed

    monkeypatch.setattr(feature_gates, "compare", measured)
    _stub_timing(monkeypatch)
    output = tmp_path / "gates.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "feature_gates.py",
            *(str(tmp_path / "step.pt"), str(_corpus(tmp_path)), str(output)),
            *("--episodes", "1", "--decisions", "2", "--hook", str(HOOK)),
            *("--t-max", str(T_MAX), "--layers", "1", "--attention", "masked"),
        ],
    )
    assert feature_gates.main() == int(not passed)
    report = json_loads(output.read_text(), dict[str, object])
    assert report["gates"] == {"g2a": passed, "g2c": True}


@pytest.fixture(scope="module")
def source() -> WorldModelFeature:
    """Return a float32 CPU source tapping both blocks of the smoke model."""
    return _make_source(layers=2)


def _install(monkeypatch: pytest.MonkeyPatch) -> CpuTorch:
    """Swap the script's ``torch`` for a ``CpuTorch``, recording engine calls."""
    fake = CpuTorch()
    monkeypatch.setattr(feature_gates, "torch", fake)
    monkeypatch.setattr(
        FeatureEngine,
        "__call__",
        partialmethod(_recorded_call, cuda=fake.cuda, original=FeatureEngine.__call__),
    )
    return fake


def _recorded_call(
    engine: FeatureEngine,
    observation: Tensor,
    terminals: Tensor,
    previous_action: Tensor,
    *,
    cuda: FakeCuda,
    original: Callable[[FeatureEngine, Tensor, Tensor, Tensor], Tensor],
) -> Tensor:
    """Run the engine's step, noting its stream; a capture keeps it as the graph's body."""
    call = partial(original, engine, observation, terminals, previous_action)
    kind = "step"
    if cuda.capturing is not None:
        kind = "capture"
        cuda.capturing.body = call
    cuda.calls.append(f"{kind} on {cuda.current_stream().name}")
    return call()


def _counted_reprefill(
    engine: FeatureEngine,
    original: Callable[[FeatureEngine, Tensor], None],
    counts: list[int],
    rows: Tensor,
) -> None:
    """Note how many rows re-prefill, then re-prefill them."""
    counts.append(len(rows))
    original(engine, rows)


_TIMING: Final = {"rows": 3.0, "step_ms": 0.25}
"""What :func:`_stub_timing`'s ``time_step`` reports."""


def _stub_timing(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace ``time_step``; return the rows of each engine it is asked to time."""
    rows_timed: list[int] = []

    def timed(
        source: WorldModelFeature,
        *,
        rows: int,
        frame: Tensor,
    ) -> dict[str, float]:
        assert source.hook_interval == HOOK
        assert frame.ndim == 1
        rows_timed.append(rows)
        return dict(_TIMING)

    monkeypatch.setattr(feature_gates, "time_step", timed)
    return rows_timed


def _zero_attention(q: Tensor, keys: Tensor, values: Tensor, seqused: Tensor) -> Tensor:
    """Attend to nothing: zeros shaped like ``q``."""
    del keys, values, seqused
    return torch.zeros_like(q)


def _nan_attention(q: Tensor, keys: Tensor, values: Tensor, seqused: Tensor) -> Tensor:
    """Attend as a broken kernel: NaN shaped like ``q``."""
    del keys, values, seqused
    return torch.full_like(q, torch.nan)


class _FirstLayerZero:
    """Attend to nothing at the first call, a layer's, then as masked SDPA does."""

    def __init__(self) -> None:
        self.calls = 0
        self.masked = MaskedCacheAttention.Config().make()

    def __call__(
        self,
        q: Tensor,
        keys: Tensor,
        values: Tensor,
        seqused: Tensor,
    ) -> Tensor:
        """Return zeros on the first call, masked SDPA after."""
        self.calls += 1
        if self.calls == 1:
            return torch.zeros_like(q)
        return self.masked(q, keys, values, seqused)


def _failing_gap(engine: FeatureEngine, *, attention: object) -> dict[str, float]:
    """Return a gap whose kernel is further from float32 than SDPA."""
    del engine, attention
    return {
        "kernel_vs_sdpa": 1.0,
        "max_out": 1.0,
        "kernel_vs_fp32": 2.0,
        "sdpa_vs_fp32": 1.0,
    }


def _load(
    loads: list[tuple[str, Path, list[str]]],
    experiment: str,
    checkpoint: Path,
    *,
    overrides: Sequence[str],
) -> tuple[WorldModel, None]:
    """Stand in for ``load_world_model``: the smoke model, freshly copied."""
    loads.append((experiment, checkpoint, list(overrides)))
    return copy.deepcopy(_two_layer_model()), None


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
