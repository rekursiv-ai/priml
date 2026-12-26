"""Check fidelity report comparisons: paired spans and windows, dream rates, seeds."""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, cast

import functools
import json
import re
import sys

from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.craftax.world_model.metric import MODALITIES
from priml.baselines.craftax.world_model.schema import craftax_schema
from priml.baselines.craftax.world_model.scripts import fidelity, fidelity_compare
from priml.baselines.craftax.world_model.scripts.dream_eval_test import without_decoding
from priml.baselines.craftax.world_model.scripts.fidelity_test import validation_corpus
from priml.baselines.craftax.world_model.scripts.testing import help_text
from priml.baselines.craftax.world_model.testing import tiny_model


if TYPE_CHECKING:
    from treekle import PlainTree


TARGETS = (2, 4)
"""Target decisions of the two spans of every report."""


def test_compare_pairs_spans_and_pools_their_targets() -> None:
    base = _report("base")
    other = _report("other", action=(0.5, 1.5), rest=(1.0, 1.25))
    result = _compare(base, [other])
    action = _entry(result, "teacher_forced", "action", "other")
    assert action["value"] == pytest.approx((-1.0 + 2.0) / 6)
    assert action["n"] == 2
    assert action["lower"] == 1
    board = _entry(result, "teacher_forced", "board", "other")
    assert board["value"] == pytest.approx(1.0 / 6)
    assert board["lower"] == 0
    total = _entry(result, "teacher_forced", "total", "other")
    assert total["value"] == pytest.approx((1.0 + 1.0 * (len(MODALITIES) - 1)) / 6)
    assert (result["base"], result["others"]) == ("base", ["other"])
    scored = cast(dict[str, dict[str, object]], result["teacher_forced"])
    assert list(scored["action"]) == ["other"]


def test_compare_keeps_a_difference_below_single_precision() -> None:
    other = _report(
        "other",
        action=(1.0 + 1e-9, 1.0 + 1e-9),
        board={"1": [0.2 + 1e-9, 0.4 + 1e-9], "8": [0.5, None]},
    )
    result = _compare(_report("base"), [other])
    action = _entry(result, "teacher_forced", "action", "other")
    assert action["value"] == pytest.approx(1e-9, rel=1e-5)
    board = _entry(result, "continuations", "board_mismatch", "1", "other")
    assert board["value"] == pytest.approx(1e-9, rel=1e-5)


def test_the_seed_fixes_every_interval() -> None:
    others = [
        _report(tag, action=action, over_maximum=(5.0, 7.0))
        for tag, action in (("s0", (0.5, 1.5)), ("s1", (1.0, 0.25)))
    ]
    results: list[dict[str, PlainTree]] = []
    for ambient in (1, 2):
        torch.manual_seed(ambient)
        results.append(
            fidelity_compare.compare(_report("base"), others, resamples=3, seed=0),
        )
    assert results[0] == results[1]


def test_compare_pairs_windows_the_reference_holds() -> None:
    base = _report("base")
    other = _report("other", board={"1": [0.1, 0.4], "8": [0.3, None]})
    result = _compare(base, [other])
    one = _entry(result, "continuations", "board_mismatch", "1", "other")
    assert one["value"] == pytest.approx(-0.05)
    assert one["n"] == 2
    assert one["lower"] == 1
    eight = _entry(result, "continuations", "board_mismatch", "8", "other")
    assert eight["value"] == pytest.approx(-0.2)
    assert eight["n"] == 1
    still = _entry(result, "model_minus_frozen", "other", "board_mismatch", "1")
    assert still["value"] == pytest.approx((-0.2 + 0.1) / 2)
    assert still["n"] == 2


def test_compare_differences_dream_rates_per_thousand_decisions() -> None:
    base = _report("base")
    other = _report("other", over_maximum=(5.0, 7.0))
    result = _compare(base, [other])
    over = _entry(result, "dreams", "over_maximum", "other")
    assert over["base"] == pytest.approx(2.0)
    assert over["other"] == pytest.approx(6.0)
    assert over["value"] == pytest.approx(4.0)
    assert over["low"] <= 4.0 <= over["high"]
    deaths = _entry(result, "dreams", "deaths", "other")
    assert (deaths["value"], deaths["p_value"]) == (0.0, 1.0)
    counted = cast(dict[str, dict[str, object]], result["dreams"])
    assert list(counted["deaths"]) == ["other"]


def test_compare_averages_seeds_and_scores_them_against_seed_noise() -> None:
    base = _report("base", nll=8.0)
    seeds = [
        _report("s0", action=(0.5, 1.0), over_maximum=(5.0, 7.0), nll=7.0),
        _report("s1", action=(1.0, 0.5), nll=7.2),
    ]
    result = _compare(base, seeds)
    mean = _entry(result, "teacher_forced", "action", "mean")
    assert mean["value"] == pytest.approx((-0.5 - 1.0) / 6)
    assert mean["n"] == 2
    pooled = _entry(result, "dreams", "over_maximum", "mean")
    assert pooled["value"] == pytest.approx(2.0)
    assert pooled["other"] == pytest.approx(4.0)
    nll = _entry(result, "seeds", "nll/nats_per_decision")
    assert nll["delta"] == pytest.approx(-0.9)
    assert nll["z"] == pytest.approx(-0.9 / cast(float, (0.02 * 1.5) ** 0.5))
    seeds = result["seeds"]
    assert isinstance(seeds, Mapping)
    assert "continuation/ended/1" not in seeds


def test_compare_rejects_reports_scored_on_different_data() -> None:
    base = _report("base")
    with pytest.raises(ValueError, match="spans"):
        _compare(base, [_report("other", first=1)])
    with pytest.raises(ValueError, match="settings"):
        _compare(base, [_report("other", seed=1)])
    ended = _report("other", board={"1": [0.1, None], "8": [0.3, None]})
    with pytest.raises(ValueError, match="windows"):
        _compare(base, [ended])
    with pytest.raises(ValueError, match="spans"):
        _compare(base, [_report("other", worker=1)])
    with pytest.raises(ValueError, match="windows"):
        _compare(base, [_report("other", windows=("a@0", "c@7"))])


def test_compare_finds_no_difference_between_copies_of_a_measured_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_decoding(monkeypatch, fidelity)
    corpus = validation_corpus(tmp_path, lengths=(9, 12), deaths=True)
    measured = fidelity.measure(
        tiny_model(craftax_schema()),
        sources=fidelity.validation_sources(corpus),
        t_g=16,
        s_max=4,
        settings=fidelity.Settings(
            spans=1,
            targets=3,
            rows=1,
            decisions=4,
            real_episodes=1,
            prefix=2,
            continuation=3,
            resamples=4,
        ),
        precision=nullcontext(),
    )
    base: dict[str, PlainTree] = {**measured, "provenance": {"tag": "a"}}
    copy: dict[str, PlainTree] = {**measured, "provenance": {"tag": "b"}}
    result = _compare(base, [copy])
    for name in (*MODALITIES, "total"):
        assert _entry(result, "teacher_forced", name, "b")["value"] == 0.0, name
    board = _entry(result, "continuations", "board_mismatch", "1", "b")
    assert board["value"] == 0.0
    assert _entry(result, "dreams", "invalid_frame", "b")["value"] == 0.0
    json.dumps(result)


def test_main_prints_and_writes_the_comparison(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths: list[str] = []
    for tag, action in (("base", (1.0, 1.0)), ("other", (0.5, 1.5))):
        path = tmp_path / f"{tag}.json"
        path.write_text(json.dumps(_report(tag, action=action)))
        paths.append(str(path))
    output = tmp_path / "new" / "out" / "compare.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["fidelity_compare.py", *paths, "--output", str(output), "--resamples", "8"],
    )
    assert fidelity_compare.main() == 0
    written = json_loads(output.read_text(), dict[str, object])
    action = _entry(written, "teacher_forced", "action", "other")
    assert action["value"] == pytest.approx(1 / 6)
    value, low, high = (f"{action[key]:+.4g}" for key in ("value", "low", "high"))
    printed = capsys.readouterr().out
    assert re.search(
        rf"^teacher_forced/action/other +{re.escape(f'{value} [{low}, {high}]')}",
        printed,
        flags=re.MULTILINE,
    )
    with pytest.raises(FileExistsError, match=re.escape(str(output))):
        fidelity_compare.main()


def test_main_writes_beside_another_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for tag, nll in (("base", 8.0), ("s0", 7.0), ("s1", 7.5)):
        (tmp_path / tag).write_text(json.dumps(_report(tag, nll=nll)))
    monkeypatch.chdir(tmp_path)
    argv = ["fidelity_compare.py", "base", "s0", "s1", "--resamples", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    assert fidelity_compare.main() == 0
    table = capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*argv, "--output", "compare.json"])
    assert fidelity_compare.main() == 0
    written = json_loads(Path("compare.json").read_text(), _Written)
    scored = [f" z {entry['z']:+.2f}" for entry in written["seeds"].values()]
    assert all(score in table for score in scored)


class _Seeds(TypedDict):
    """A number's row over seeds, as far as the tests read it."""

    z: float


class _Written(TypedDict):
    """The written comparison, as far as the tests read it."""

    seeds: dict[str, _Seeds]


def test_help_shows_what_the_program_does() -> None:
    text = help_text(fidelity_compare.main)
    assert "\nExamples:\n" in text
    assert "exec uv" not in text


_compare = functools.partial(fidelity_compare.compare, resamples=64, seed=0)


# Per span, ``action`` scores its nats per decision and every other modality ``rest``'s;
# the spans start at decisions ``first`` and ``first + 10`` of ``worker``'s episodes.
def _report(
    tag: str,
    *,
    action: Sequence[float] = (1.0, 1.0),
    rest: Sequence[float] = (1.0, 1.0),
    board: Mapping[str, Sequence[float | None]] | None = None,
    frozen: Mapping[str, Sequence[float | None]] | None = None,
    over_maximum: Sequence[float] = (1.0, 3.0),
    nll: float = 8.0,
    seed: int = 0,
    first: int = 0,
    worker: int = 0,
    windows: tuple[str, str] = ("a@0", "b@7"),
) -> dict[str, object]:
    """Return a fidelity report of two spans, two windows, and two dream rows."""
    board = board or {"1": [0.2, 0.4], "8": [0.5, None]}
    frozen = frozen or {"1": [0.3, 0.3], "8": [0.6, None]}
    spans: list[PlainTree] = [
        {
            "episode": f"val/arm3/w{worker}/shard-000000#{i}",
            "start": first + 10 * i,
            "targets": targets,
            "nats_per_decision": a + r * (len(MODALITIES) - 1),
            "modalities": {m: a if m == "action" else r for m in MODALITIES},
        }
        for i, (targets, a, r) in enumerate(zip(TARGETS, action, rest, strict=True))
    ]
    return {
        "provenance": {"tag": tag},
        "settings": {"seed": seed, "rows": 2, "decisions": 1_000},
        "summary": {"nll/nats_per_decision": nll, "continuation/ended/1": None},
        "teacher_forced": {"per_span": spans},
        "dreams": {
            "decisions": 1_000,
            "per_row": {"over_maximum": list(over_maximum), "deaths": [0.0, 1.0]},
        },
        "continuations": {
            "windows": [{"name": name} for name in windows],
            "model": {"per_pair": {"board_mismatch": {**board}}},
            "frozen": {"per_pair": {"board_mismatch": {**frozen}}},
        },
    }


def _entry(result: Mapping[str, object], *path: str) -> dict[str, float]:
    """Return the comparison entry at a path of nested objects."""
    node: object = result
    for key in path:
        node = from_plain(node, Mapping[str, object])[key]
    return from_plain(node, dict[str, float])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
