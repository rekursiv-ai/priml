"""Tests for the ``security-poison-robust-learning`` capture, against a stand-in clone.

The stand-in's network, pipelines and three of its losses differ from the real
driver's, so a capture of it must name those, and not the label flip, the
evaluations, the optimizer or the pristine loss it shares with the port.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast
from unittest import mock

import types

import pytest
import torch

from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.sides import RunSides
from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Recording,
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.tl.poison_robust_learning import reference, upstream
from priml.baselines.mlsbench.tl.poison_robust_learning.scripts import capture_reference
from priml.baselines.mlsbench.tl.poison_robust_learning.upstream_test import (
    DATA,
    scripts,
)
from priml.testing.golden import mismatches, read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.mlsbench.tl.poison_robust_learning.experiments import (
        PoisonTrainLoop,
    )


RECIPE: Final = upstream.Trace(epochs=[0])
"""A stand-in run of ``main`` at the recipe's arguments."""


def recipe_or_initial(
    script: object,
    argv: list[str],
    *,
    stop: bool = False,
    **kwargs: object,
) -> upstream.Trace:
    """Stand in for ``main``: the recipe's run, or a setting's stopped one."""
    del script, argv, kwargs
    return upstream.Trace(draws=torch.arange(2)) if stop else RECIPE


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    variants = {
        name: cast(upstream.Script, types.SimpleNamespace(name=name))
        for name in ("pristine", "bootstrap")
    }
    zero = {"w": torch.zeros(2)}
    sides = ScriptedSides(
        {
            upstream.variants: Returning(variants),
            upstream.trace_main: recipe_or_initial,
            upstream.upstream_lockstep: Returning(
                ({"lockstep/x/loss": torch.zeros(2)}, [zero, zero]),
            ),
            capture_reference.upstream_record: Returning({"loss/x": torch.zeros(2)}),
            vision_upstream.tiny_setting_record: Returning(
                {"settings/x/train": torch.ones(2)},
            ),
            capture_reference.compare_initial: Returning(["initial: differs"]),
            reference.port_record: Returning({"loss/x": torch.ones(2)}),
            reference.lockstep_record: stand_in_lockstep,
            capture_reference.compare_pristine_run: Returning(["pixels: differ"]),
            capture_reference.upstream_sites: Returning({"a": 1}),
            capture_reference.port_sites: Returning({"b": 2}),
        },
    )
    captured = capture_reference.capture(tmp_path / "clone", tmp_path, sides=sides)
    assert set(captured.record) == {"loss/x", "lockstep/x/loss", "settings/x/train"}
    assert captured.sites == {"reference": {"a": 1}, "port": {"b": 2}}
    unreached = vision_capture_reference.check_sites(
        {"a": 1},
        {"b": 2},
        required=(capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT),
    )
    assert unreached
    assert captured.report == [
        *capture_reference.compare_recipe(RECIPE),
        *["initial: differs"] * len(reference.SETTINGS),
        *(f"missing {key}" for key in ("lockstep/x/loss", "settings/x/train")),
        "loss/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in variants
            for step in (1, 2)
        ),
        "pixels: differ",
        *unreached,
    ]


def stand_in_lockstep(
    name: str,
    directory: Path,
    *,
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Return a two-update run whose states are all ones."""
    del directory
    states += [{"w": torch.ones(2)}] * 2
    return {f"lockstep/{name}/loss": torch.ones(2)}


def test_the_captured_record_comes_from_the_clones_own_variants() -> None:
    captured = capture_reference.capture(
        Path("clone"),
        Path("scratch"),
        sides=echoing_sides(),
    )
    pristine, bootstrap = _variants(Path("clone"), Path("scratch")).values()
    assert set(captured.record) == {
        f"recipe/{pristine} resnet20-cifar10, 7 images",
        f"loss/{pristine}",
        f"loss/{bootstrap}",
        f"settings/{pristine}/resnet20/exp000",
        f"settings/{pristine}/vgg16bn/exp005",
        f"settings/{pristine}/mobilenetv2/exp010",
        f"lockstep/pristine/{pristine}",
        f"lockstep/bootstrap/{bootstrap}",
    }
    assert captured.sites == {"reference": {pristine: 1}, "port": {"scratch": 1}}


def test_the_captured_report_compares_each_setting_and_the_ports_own_runs() -> None:
    sides = echoing_sides()
    report = capture_reference.capture(
        Path("clone"),
        Path("scratch"),
        sides=sides,
    ).report
    pristine, _ = _variants(Path("clone"), Path("scratch")).values()
    assert [line for line in report if line.startswith("initial/")] == [
        f"initial/exp000/exp000: {pristine} resnet20-cifar10, 50000 images, stopped",
        f"initial/exp005/exp005: {pristine} vgg16bn-cifar100, 50000 images, stopped",
        f"initial/exp010/exp010: {pristine} mobilenetv2-fmnist, 60000 images, stopped",
    ]
    assert f"pixels of {pristine} via scratch" in report
    assert "unexpected port/scratch" in report
    assert not [line for line in report if line.startswith("lockstep/")]


def echoing_sides() -> ScriptedSides:
    """Return sides whose every step names its inputs in what it returns."""
    return ScriptedSides(
        {
            upstream.variants: _variants,
            upstream.trace_main: _traced,
            upstream.upstream_lockstep: _echoed_lockstep,
            capture_reference.upstream_record: _recorded,
            vision_upstream.tiny_setting_record: Keyed("settings"),
            capture_reference.compare_initial: _compared,
            reference.port_record: Keyed("port"),
            reference.lockstep_record: _states_in_scratch,
            capture_reference.compare_pristine_run: _pixels,
            capture_reference.upstream_sites: _drawn_once,
            capture_reference.port_sites: _drawn_once,
        },
    )


def _variants(root: Path, scratch: Path) -> dict[str, str]:
    return {n: f"{n} of {root} via {scratch}" for n in ("pristine", "bootstrap")}


def _traced(
    script: str,
    argv: list[str],
    *,
    split: tuple[torch.Tensor, torch.Tensor],
    stop: bool = False,
    **kwargs: object,
) -> upstream.Trace:
    del kwargs
    _, arch, _, dataset, *_ = argv
    ending = ", stopped" if stop else ""
    images = len(split[0])
    return upstream.Trace(printed=f"{script} {arch}-{dataset}, {images} images{ending}")


def _echoed_lockstep(script: str, name: str) -> vision_upstream.Lockstep:
    return {f"lockstep/{name}/{script}": torch.zeros(1)}, [{"w": torch.zeros(1)}] * 2


def _recorded(
    scripts: dict[str, str],
    recipe: upstream.Trace,
) -> dict[str, torch.Tensor]:
    keys = [f"recipe/{recipe.printed}", *(f"loss/{s}" for s in scripts.values())]
    return {key: torch.zeros(1) for key in keys}


def _compared(
    trace: upstream.Trace,
    *,
    key: str,
    factory: Callable[[], PoisonTrainLoop],
) -> list[str]:
    return [f"initial/{key}/{factory().experiment_name}: {trace.printed}"]


def _pixels(script: str, scratch: Path, *, sides: object) -> list[str]:
    del sides
    return [f"pixels of {script} via {scratch}"]


def _drawn_once(source: object) -> dict[str, int]:
    return {str(source): 1}


def _states_in_scratch(
    name: str,
    directory: Path,
    *,
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Match the driver's zero states only when run in the scratch directory."""
    value = 0.0 if directory == Path("scratch") else 1.0
    states += [{"w": torch.tensor([value])}] * 2
    return {name: torch.zeros(1)}


@pytest.fixture(name="stand_in")
def fixture_stand_in(tmp_path: Path) -> dict[str, upstream.Script]:
    """Import every variant of the stand-in driver, its loaders worker-free."""
    return scripts(tmp_path)


def test_the_upstream_record_holds_every_fixed_input_quantity(
    stand_in: dict[str, upstream.Script],
) -> None:
    recipe = upstream.Trace(
        rates=[0.1, 0.05],
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.3),
    )
    record = capture_reference.upstream_record(stand_in, recipe)
    flip = reference.flip_record()
    assert mismatches({k: record[k] for k in flip}, flip) == []
    assert torch.equal(record["flip/items"], flip["flip/labels"])
    assert (
        mismatches(
            {k: record[k] for k in ("evaluate/test_acc", "evaluate/poison_fit")},
            reference.evaluate_record(),
        )
        == []
    )
    assert record["recipe/lr"].tolist() == [0.1, 0.05]
    assert record["recipe/optimizer"].tolist() == [0.3] * len(
        vision_reference.HYPERPARAMETERS,
    )
    assert {k for k in record if k.startswith("loss/")} == {
        f"loss/{name}/{case}/{kind}"
        for name in stand_in
        for case in reference.loss_cases()
        for kind in ("value", "grad")
    }


def test_the_upstream_record_tells_every_loss_the_first_epoch(
    stand_in: dict[str, upstream.Script],
) -> None:
    recipe = upstream.Trace(
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.0),
    )
    record = capture_reference.upstream_record(stand_in, recipe)
    for quantity in ("value", "grad"):
        torch.testing.assert_close(
            record[f"loss/generalized_ce/fixed/{quantity}"],
            record[f"loss/pristine/fixed/{quantity}"] * 2,
        )


def test_both_upstream_evaluations_score_on_the_cpu(
    stand_in: dict[str, upstream.Script],
) -> None:
    script = stand_in["pristine"]
    accuracy = Recording(script.evaluate_test_acc)
    fit = Recording(script.evaluate_poison_fit)
    with (
        mock.patch.object(script, "evaluate_test_acc", accuracy),
        mock.patch.object(script, "evaluate_poison_fit", fit),
    ):
        capture_reference.upstream_evaluations(script)
    assert [args[2] for args, _ in accuracy.calls + fit.calls] == [
        torch.device("cpu"),
    ] * 2


def loader_kwargs(*, shuffle: bool, workers: int, batch: int) -> dict[str, object]:
    """Return the keyword arguments a recorded loader was built with."""
    return {"shuffle": shuffle, "num_workers": workers, "batch_size": batch}


def test_a_recipe_run_like_the_ports_reports_nothing() -> None:
    trace = upstream.Trace(
        epochs=list(range(reference.EPOCHS)),
        t_max=reference.EPOCHS,
        loaders=[
            loader_kwargs(shuffle=shuffle, workers=4, batch=128)
            for shuffle in (True, False, False)
        ],
    )
    assert capture_reference.compare_recipe(trace) == []


def test_every_way_a_recipe_run_can_differ_is_named() -> None:
    trace = upstream.Trace(
        epochs=[0],
        t_max=3,
        loaders=[loader_kwargs(shuffle=True, workers=2, batch=64)],
    )
    report = capture_reference.compare_recipe(trace)
    assert report == [
        "recipe: the loss was told other epochs",
        "recipe: the schedule's horizon is 3",
        "recipe: loaders shuffle as [True]",
        "recipe: loaders run [2] workers",
        "recipe: loaders batch {64}",
    ]


def test_the_initial_run_compares_the_flip_and_the_state(
    stand_in: dict[str, upstream.Script],
) -> None:
    setting, factory = reference.SETTINGS["exp000"]
    trace = upstream.trace_main(
        stand_in["pristine"],
        upstream.recipe_argv(setting),
        build=upstream.full_model,
        split=(torch.zeros(20, 3, 2, 4, dtype=torch.uint8), torch.arange(20) * 7 % 10),
        serial=True,
        stop=True,
    )
    report = capture_reference.compare_initial(trace, key="exp000", factory=factory)
    ours = len(vision_reference.full_step(factory).model.state_dict())
    assert report == [f"settings/exp000/state: state: {ours} tensors against 4"]


def test_the_pristine_run_compares_pixels_and_generators(
    stand_in: dict[str, upstream.Script],
    tmp_path: Path,
) -> None:
    report = capture_reference.compare_pristine_run(
        stand_in["pristine"],
        tmp_path,
        sides=RunSides(),
    )
    assert report
    assert all(line.startswith("evaluate/media/") for line in report)


def test_a_pristine_run_that_never_finished_is_refused(
    stand_in: dict[str, upstream.Script],
    tmp_path: Path,
) -> None:
    sides = ScriptedSides({upstream.trace_main: Returning(upstream.Trace())})
    with pytest.raises(ValueError, match="recorded no generator states"):
        capture_reference.compare_pristine_run(
            stand_in["pristine"],
            tmp_path,
            sides=sides,
        )


def test_a_pristine_run_that_draws_from_python_and_numpy_is_named(
    stand_in: dict[str, upstream.Script],
    tmp_path: Path,
) -> None:
    seeded = upstream.seeded_generator_states()
    moved = upstream.Generators(python=(0,), numpy=("MT19937", b"", 0, 0, 0.0))
    sides = ScriptedSides({upstream.seeded_generator_states: Returning(moved)})
    report = capture_reference.compare_pristine_run(
        stand_in["pristine"],
        tmp_path,
        sides=sides,
    )
    assert report[-2:] == [
        "generators: python random was drawn from",
        "generators: numpy random was drawn from",
    ]
    assert seeded != moved


def test_both_sides_count_their_draws_over_one_lockstep_run(
    stand_in: dict[str, upstream.Script],
    tmp_path: Path,
) -> None:
    theirs = capture_reference.upstream_sites(stand_in["pristine"])
    ours = capture_reference.port_sites(tmp_path)
    assert theirs["randperm@poison/run_poison_robust.py:__init__"] == 1
    assert ours["randperm@poison_robust_learning/data.py:flipped_labels"] == 1
    required = (capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT)
    assert vision_capture_reference.check_sites(theirs, ours, required=required) == []


def test_the_port_lockstep_run_hands_back_each_update(tmp_path: Path) -> None:
    states: list[dict[str, torch.Tensor]] = []
    record = capture_reference.PortLockstep(tmp_path, sides=RunSides())(
        "bootstrap",
        states=states,
    )
    assert len(states) == len(record["lockstep/bootstrap/loss"]) == 2
    key = "lockstep/bootstrap/loss"
    assert torch.equal(record[key], read_tensors(DATA / "reference.pt")[key])


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    record = {"x": torch.zeros(2)}
    sites = {"port": {"a@b.py:c": 2}}
    captured = vision_reference.Captured(record=record, sites=sites, report=[])
    stand_in = Returning(captured)
    sides = ScriptedSides({capture_reference.capture: stand_in})
    root, out = tmp_path / "root", tmp_path / "out"
    argv = ["--root", str(root), "--out", str(out)]
    assert capture_reference.main(argv, sides=sides) == 0
    [((given, scratch), keywords)] = stand_in.calls
    assert "capture-reference-" in str(scratch)
    assert (given, keywords) == (root, {"sides": sides})
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert (out / "reference_sites.txt").read_text() == "port a@b.py:c 2\n"


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
