"""Tests for the ``security-membership-inference-defense`` capture's glue and checks."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import torch

from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Recording,
    Returning,
    ScriptedSides,
    help_text,
)
from priml.baselines.mlsbench.tl.membership_inference_defense import reference, upstream
from priml.baselines.mlsbench.tl.membership_inference_defense.scripts import (
    capture_reference,
)
from priml.baselines.mlsbench.tl.membership_inference_defense.upstream_test import (
    DATA,
    scripts,
)
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.mlsbench.tl.membership_inference_defense.experiments import (
        MembershipTrainLoop,
    )


def scored_lockstep(script: object, name: str) -> vision_upstream.Lockstep:
    """Stand in for the driver's lockstep: apart member and nonmember scores."""
    del script
    return (
        {
            f"lockstep/{name}/scores/member": torch.tensor([0.25]),
            f"lockstep/{name}/scores/nonmember": torch.tensor([0.5]),
        },
        [{"w": torch.zeros(1)}] * reference.LOCKSTEP_EPOCHS,
    )


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    """Every run is a stand-in; the runs themselves are tested elsewhere."""
    variants = {"pristine": object(), "relaxloss": object()}
    # The attack's sets share a score, which ``shared_scores`` must name.
    attack = {
        "attack/scores/member": torch.tensor([0.25, 0.5]),
        "attack/scores/nonmember": torch.tensor([0.5]),
    }
    lockstep = {
        key: value
        for name in variants
        for key, value in scored_lockstep(object(), name)[0].items()
    }
    sides = ScriptedSides(
        {
            upstream.variants: Returning(variants),
            upstream.trace_main: Returning(upstream.Trace()),
            upstream.initial_main: Returning((upstream.Trace(), None)),
            upstream.upstream_lockstep: scored_lockstep,
            capture_reference.upstream_record: Returning(
                {"defense/x": torch.zeros(2), **attack},
            ),
            capture_reference.compare_initial: Returning(["initial: differs"]),
            capture_reference.upstream_pipelines: Returning(
                {"pipeline/x": torch.zeros(2)},
            ),
            capture_reference.upstream_sites: Returning({"a": 1}),
            capture_reference.port_sites: Returning({"b": 2}),
            vision_upstream.tiny_setting_record: Returning(
                {"settings/x/train": torch.zeros(2)},
            ),
            reference.pipeline_record: Returning({"pipeline/x": torch.ones(2)}),
            reference.port_record: Returning(
                {"defense/x": torch.ones(2), **attack, **lockstep},
            ),
            reference.lockstep_record: _states_of_zeros,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert set(captured.record) == {"defense/x", "settings/x/train", *attack, *lockstep}
    assert captured.sites == {"reference": {"a": 1}, "port": {"b": 2}}
    unreached = vision_capture_reference.check_sites(
        {"a": 1},
        {"b": 2},
        required=(capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT),
    )
    assert unreached
    assert captured.report == [
        *capture_reference.compare_recipe(upstream.Trace()),
        *["initial: differs"] * len(reference.SETTINGS),
        "pipeline/x: 2/2 differ",
        "missing settings/x/train",
        "defense/x: 2/2 differ",
        *unreached,
        (
            "attack/scores/member: 1 scores also in attack/scores/nonmember; "
            "their order is the host's"
        ),
    ]


def test_the_captured_record_comes_from_the_clones_own_variants() -> None:
    captured = capture_reference.capture(
        Path("clone"),
        Path("scratch"),
        sides=echoing_sides(),
    )
    pristine, relaxloss = _variants(Path("clone"), Path("scratch")).values()
    assert set(captured.record) == {
        "attack/scores/member",
        "attack/scores/nonmember",
        f"recipe/{pristine} resnet20-cifar10",
        f"defense/{pristine}",
        f"defense/{relaxloss}",
        f"settings/{pristine}/resnet20/exp000",
        f"settings/{pristine}/vgg16bn/exp005",
        f"settings/{pristine}/mobilenetv2/exp010",
        "lockstep/pristine/scores/member",
        "lockstep/pristine/scores/nonmember",
        f"lockstep/pristine/{pristine}",
        "lockstep/relaxloss/scores/member",
        "lockstep/relaxloss/scores/nonmember",
        f"lockstep/relaxloss/{relaxloss}",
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
        f"initial/exp000/exp000: {pristine} resnet20-cifar10, 50000 images",
        f"initial/exp005/exp005: {pristine} vgg16bn-cifar100, 50000 images",
        f"initial/exp010/exp010: {pristine} mobilenetv2-fmnist, 50000 images",
    ]
    assert f"missing pipeline/{pristine}" in report
    assert "unexpected port/scratch" in report
    assert not [line for line in report if line.startswith("lockstep/")]


def echoing_sides() -> ScriptedSides:
    """Return sides whose every step names its inputs in what it returns."""
    return ScriptedSides(
        {
            upstream.variants: _variants,
            upstream.trace_main: _traced,
            upstream.initial_main: _initial,
            upstream.upstream_lockstep: _echoed_lockstep,
            capture_reference.upstream_record: _recorded,
            capture_reference.compare_initial: _compared,
            capture_reference.upstream_pipelines: Keyed("pipeline"),
            capture_reference.upstream_sites: _drawn_once,
            capture_reference.port_sites: _drawn_once,
            vision_upstream.tiny_setting_record: Keyed("settings"),
            reference.pipeline_record: Returning(dict[str, torch.Tensor]()),
            reference.port_record: Keyed("port"),
            reference.lockstep_record: _states_in_scratch,
        },
    )


def _variants(root: Path, scratch: Path) -> dict[str, str]:
    return {n: f"{n} of {root} via {scratch}" for n in ("pristine", "relaxloss")}


def _traced(script: str, argv: list[str], **kwargs: object) -> upstream.Trace:
    del kwargs
    _, arch, _, dataset, *_ = argv
    return upstream.Trace(printed=f"{script} {arch}-{dataset}")


def _initial(
    script: str,
    setting: str,
    *,
    count: int,
    build: object,
) -> tuple[upstream.Trace, None]:
    del build
    return upstream.Trace(printed=f"{script} {setting}, {count} images"), None


def _echoed_lockstep(script: str, name: str) -> vision_upstream.Lockstep:
    record, states = scored_lockstep(script, name)
    return record | {f"lockstep/{name}/{script}": torch.zeros(1)}, states


def _recorded(
    scripts: dict[str, str],
    recipe: upstream.Trace,
) -> dict[str, torch.Tensor]:
    return {
        "attack/scores/member": torch.tensor([0.25]),
        "attack/scores/nonmember": torch.tensor([0.5]),
        f"recipe/{recipe.printed}": torch.zeros(1),
        **{f"defense/{script}": torch.zeros(1) for script in scripts.values()},
    }


def _compared(
    trace: upstream.Trace,
    *,
    key: str,
    factory: Callable[[], MembershipTrainLoop],
) -> list[str]:
    return [f"initial/{key}/{factory().experiment_name}: {trace.printed}"]


def _drawn_once(source: object) -> dict[str, int]:
    return {str(source): 1}


def _states_in_scratch(
    name: str,
    directory: Path,
    *,
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Match the driver's zero states only for its own variant, run in scratch."""
    asked = name in {"pristine", "relaxloss"} and directory == Path("scratch")
    value = 0.0 if asked else 1.0
    states.extend(
        {"w": torch.tensor([value])} for _ in range(reference.LOCKSTEP_EPOCHS)
    )
    return {name: torch.zeros(1)}


def test_the_recipe_check_names_each_way_main_could_differ() -> None:
    trace = upstream.Trace()
    trace.epochs = list(range(reference.EPOCHS))
    trace.loaders = [
        {"shuffle": shuffle, "batch_size": 128}
        for shuffle in (True, False, False, False)
    ]
    assert capture_reference.compare_recipe(trace) == []
    trace.epochs = [*trace.epochs[1:], 0]
    trace.loaders[1] = {"shuffle": True, "batch_size": 64}
    epochs, shuffles, sizes = capture_reference.compare_recipe(trace)
    assert epochs == "recipe: the defense was told other epochs"
    assert shuffles == "recipe: loaders shuffle as [True, True, False, False]"
    assert sizes.startswith("recipe: loaders batch {")


def test_the_upstream_record_holds_every_fixed_input_key_the_golden_does(
    tmp_path: Path,
) -> None:
    variants = scripts(tmp_path)
    # The recipe's trace is tested in ``upstream_test``; its 300 epochs are slow.
    recipe = upstream.Trace(
        rates=[0.1] * reference.EPOCHS,
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.0),
        subsets=[[0, 1], [0, 1], [2, 3]],
    )
    record = capture_reference.upstream_record(variants, recipe)
    stored = read_tensors(DATA / "reference.pt")
    fixed = {
        k
        for k in stored
        if not k.startswith(("lockstep/", "settings/", "draws/", "network/"))
    }
    assert set(record) == fixed
    pipelines = capture_reference.upstream_pipelines(variants["pristine"])
    assert set(pipelines) == set(reference.pipeline_record())


def test_the_upstream_record_copies_the_recipes_trace(tmp_path: Path) -> None:
    recipe = upstream.Trace(
        rates=[0.1, 0.01],
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.3),
        subsets=[[0, 1], [0, 1], [2, 3]],
    )
    script = scripts(tmp_path)["pristine"]
    record = capture_reference.upstream_record({"pristine": script}, recipe)
    assert record["recipe/lr"].tolist() == [0.1, 0.01]
    assert set(record["recipe/optimizer"].tolist()) == {0.3}
    assert record[f"split/{vision_reference.LOADER_IMAGES}/member"].tolist() == [0, 1]
    assert record[f"split/{vision_reference.LOADER_IMAGES}/nonmember"].tolist() == [
        2,
        3,
    ]


def test_the_upstream_record_tells_each_defense_its_epoch(tmp_path: Path) -> None:
    variants = scripts(tmp_path)
    recipe = upstream.Trace(
        settings=dict.fromkeys(vision_reference.HYPERPARAMETERS, 0.0),
        subsets=[[0], [0], [1]],
    )
    record = capture_reference.upstream_record(
        {name: variants[name] for name in ("pristine", "confidence_penalty")},
        recipe,
    )
    for quantity in ("value", "grad"):
        plain = record[f"defense/pristine/low/0/{quantity}"]
        for epoch in (0, 1):
            torch.testing.assert_close(
                record[f"defense/confidence_penalty/low/{epoch}/{quantity}"],
                plain * (epoch + 2),
            )


def test_only_the_augmenting_upstream_pipeline_changes_the_images(
    tmp_path: Path,
) -> None:
    script = scripts(tmp_path)["pristine"]
    record = capture_reference.upstream_pipelines(script)
    test = record["pipeline/cifar10/test"]
    assert torch.equal(record["pipeline/cifar10/train"], test)
    assert not torch.equal(record["pipeline/cifar10/augment"], test)


def test_the_upstream_attack_scores_each_split_with_the_drivers_functions(
    tmp_path: Path,
) -> None:
    script = scripts(tmp_path)["pristine"]
    scoring = Recording(script.confidence_scores)
    with (
        mock.patch.object(script, "confidence_scores", scoring),
        mock.patch.object(script, "auc_from_scores", Returning(0.3)),
    ):
        record = capture_reference.upstream_attack(script)
    for split, (logits, _) in reference.attack_logits().items():
        torch.testing.assert_close(
            record[f"attack/scores/{split}"],
            logits.softmax(1).amax(1),
        )
    assert record["attack/accuracy"].dtype == torch.float64
    assert record["attack/accuracy"].shape == (3,)
    assert record["attack/auc"].item() == 0.3
    assert [args[2] for args, _ in scoring.calls] == [torch.device("cpu")] * 3


def test_compare_initial_names_a_split_or_network_that_differs(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    key = next(iter(reference.SETTINGS))
    setting, factory = reference.SETTINGS[key]
    trace, _ = upstream.initial_main(
        script,
        setting,
        count=capture_reference.TRAINING_IMAGES,
        build=upstream.full_model,
    )
    report = capture_reference.compare_initial(trace, key=key, factory=factory)
    assert not [line for line in report if line.startswith("split/")]
    assert report
    assert all(line.startswith(f"settings/{key}/state: ") for line in report)


def test_each_sides_draws_are_counted_over_one_lockstep(tmp_path: Path) -> None:
    script = scripts(tmp_path)["pristine"]
    theirs = capture_reference.upstream_sites(script)
    ours = capture_reference.port_sites(tmp_path)
    required = (capture_reference.REQUIRED_UPSTREAM, capture_reference.REQUIRED_PORT)
    assert vision_capture_reference.check_sites(theirs, ours, required=required) == []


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


def _states_of_zeros(
    name: str,
    directory: Path,
    *,
    states: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Stand in for a port lockstep run: one zero state per update."""
    del name, directory
    states.extend({"w": torch.zeros(1)} for _ in range(reference.LOCKSTEP_EPOCHS))
    return {}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
