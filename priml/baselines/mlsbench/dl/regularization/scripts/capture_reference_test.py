"""Tests for the ``dl-regularization`` capture, against a stand-in clone.

The stand-in's network differs from ResNet-56, its launch script passes another
rate and momentum, and its baselines' regularizers are not the real ones, so a
capture of it must name those and nothing it shares with the port.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final

from torch import Tensor

import torch

from priml.baselines.mlsbench.dl.regularization import reference, upstream
from priml.baselines.mlsbench.dl.regularization.scripts import capture_reference
from priml.baselines.mlsbench.dl.vision import (
    reference as vision_reference,
    upstream as vision_upstream,
)
from priml.baselines.mlsbench.dl.vision.scripts import (
    capture_reference as vision_capture_reference,
)
from priml.baselines.mlsbench.dl.vision.scripts.capture_reference_test import (
    Pooled,
    after_writing,
    built_network,
    decoded_batches,
    edited_scripts,
    named_scripts,
    network_differs,
    port_losses,
    port_updates,
    reference_passes,
    run_main,
    script_record,
    script_updates,
    setting_differs,
    setting_passes,
    signature,
    task_settings,
    wired,
    write_script,
)
from priml.baselines.mlsbench.dl.vision.testing import (
    Returning,
    ScriptedSides,
    help_text,
)
from priml.testing.golden import read_tensors


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides


SETTINGS: Final = tuple(reference.SETTING_REGULARIZERS)

FMNIST: Final = "mobilenetv2-fmnist"
"""The one setting whose dataset, and so whose loaders, are not ``exp000``'s."""


def stand_in_lockstep(
    name: str,
    *,
    states: list[dict[str, Tensor]],
) -> dict[str, Tensor]:
    """Stand in for a port lockstep: a one-tensor state per update, a loss."""
    states += [{"w": torch.ones(2)} for _ in range(vision_reference.STEPS)]
    return {f"{name}/loss": torch.ones(2)}


def zero_lockstep(
    script: object,
    name: str,
    trace: object,
    *,
    arch: str = "",
    prefix: str = "",
) -> vision_upstream.Lockstep:
    """Stand in for a script's lockstep: a zero state per update, a loss."""
    del script, name, trace, arch
    states = [{"w": torch.zeros(2)} for _ in range(vision_reference.STEPS)]
    return {f"{prefix}loss": torch.zeros(2)}, states


def launch_argv(root: Path, launch: Path = upstream.SETTING) -> list[str]:
    """Stand in for a launch script of the clone: its name and its epochs."""
    (root / "script.py").read_bytes()
    return [launch.stem, "--epochs", "200"]


def launch_trace(
    script: str,
    argv: list[str],
    *,
    classes: int = 100,
) -> vision_upstream.MainTrace:
    """Stand in for tracing ``main``: a rate ``port_updates`` has at the short horizon."""
    trace = wired(classes)
    trace.state = {"w": signature(script)}
    trace.settings = {"lr": 0.5 * int(argv[-1]) / vision_reference.EPOCHS}
    return trace


def scripted_sides() -> ScriptedSides:
    """Return sides whose every run is a stand-in, each script named by its variant."""
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.pristine_raises: Returning(False),
            upstream.variants: Returning({n: n for n in reference.REGULARIZERS}),
            upstream.setting_argv: Returning(["--epochs", "200"]),
            upstream.trace_setting: Returning(vision_upstream.MainTrace()),
            upstream.upstream_lockstep: zero_lockstep,
            upstream.upstream_regularizers: Returning("terms"),
            upstream.upstream_record: Returning({"regularizer/x": torch.zeros(2)}),
            reference.setting_batch_size: Returning(torch.ones(2)),
            vision_upstream.upstream_batches: Returning(([[batch]], [[batch]])),
            vision_capture_reference.compare_full_size: Returning(
                ["state: 1 tensors against 2"],
            ),
            reference.port_record: Returning(
                {"regularizer/x": torch.ones(2), "setting/batch_size": torch.ones(2)},
            ),
            reference.lockstep_record: stand_in_lockstep,
            vision_reference.loader_batches: Returning(([[moved]], [[batch]])),
            capture_reference.capture_settings: Returning(
                ({"settings/x": torch.zeros(2)}, ["setting differs"]),
            ),
        },
    )


def test_capture_assembles_both_sides_into_one_report(tmp_path: Path) -> None:
    captured = capture_reference.capture(tmp_path, tmp_path, sides=scripted_sides())
    assert captured.sites == {}
    assert captured.record.keys() == {
        "regularizer/x",
        "setting/batch_size",
        "settings/x",
    }
    assert captured.report == [
        "pristine: does not raise",
        "main: loss configuration differs",
        "state: 1 tensors against 2",
        "regularizer/x: 2/2 differ",
        *(
            f"lockstep/{name}/{step}: w: 2/2 differ"
            for name in reference.REGULARIZERS
            for step in range(1, vision_reference.STEPS + 1)
        ),
        "loader/train/0: 0/media: 2/2 differ",
        "setting differs",
    ]


def test_a_pristine_regularizer_that_raises_is_not_reported(tmp_path: Path) -> None:
    sides = scripted_sides().replacing({upstream.pristine_raises: Returning(True)})
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert "pristine: does not raise" not in captured.report


def script_exists(root: Path) -> bool:
    """Stand in for running the clone's unedited script: it raises if it is there."""
    return (root / "script.py").exists()


def regularizer_terms(scripts: Mapping[str, object]) -> dict[str, Tensor]:
    """Stand in for the scripts' regularizers: one value of each script."""
    return {f"layer/{name}": signature(str(s)) for name, s in scripts.items()}


def launch_record(
    trace: vision_upstream.MainTrace,
    regularizers: dict[str, Tensor],
    lockstep: Mapping[str, vision_upstream.Lockstep],
) -> dict[str, Tensor]:
    """Stand in for the scripts' record, whose draws are the pristine trace's."""
    return regularizers | script_record({}, {"zero": trace}, lockstep)


def launch_batch_size(argv: list[str]) -> Tensor:
    """Stand in for a launch's batch size: two numbers that tell its script."""
    return signature(argv[0])


def scripted_settings(
    root: Path,
    scripts: Mapping[str, object],
    scratch: Path,
    *,
    sides: CaptureSides,
) -> tuple[dict[str, Tensor], list[str]]:
    """Stand in for ``capture_settings``: every fork's network and the loaders."""
    sides(launch_argv, root)
    settings = reference.SETTING_REGULARIZERS
    return task_settings(scripts, settings, scratch, pristine="zero", sides=sides)


def test_a_capture_of_scripts_equal_to_the_port_reports_nothing(tmp_path: Path) -> None:
    names, loaders = reference.REGULARIZERS, reference_passes("zero")
    port = regularizer_terms(named_scripts(names)) | port_losses(names)
    port["draws/zero"] = signature("zero")
    port["setting/batch_size"] = signature(upstream.SETTING.stem)
    sides = ScriptedSides(
        {
            upstream.pristine_raises: script_exists,
            upstream.variants: partial(edited_scripts, names=names),
            upstream.setting_argv: launch_argv,
            upstream.trace_setting: launch_trace,
            upstream.upstream_lockstep: script_updates,
            upstream.upstream_regularizers: regularizer_terms,
            upstream.upstream_record: launch_record,
            reference.setting_batch_size: launch_batch_size,
            vision_upstream.upstream_batches: reference_passes,
            vision_capture_reference.compare_full_size: partial(
                network_differs,
                port="zero",
            ),
            reference.port_record: Returning(port),
            reference.lockstep_record: port_updates,
            vision_reference.loader_batches: partial(after_writing, value=loaders),
            capture_reference.capture_settings: scripted_settings,
        },
    )
    captured = capture_reference.capture(write_script(tmp_path), tmp_path, sides=sides)
    assert captured.report == []
    assert torch.equal(captured.record["settings/loader"], loaders[0][0][0]["label"])


def setting_value(*args: object) -> dict[str, Tensor]:
    """Stand in for a setting's run: one value under the setting among ``args``."""
    [setting] = [arg for arg in args if isinstance(arg, str) and arg in SETTINGS]
    return {f"settings/{setting}/value": torch.zeros(2)}


def filled_layer(fill: float) -> torch.nn.Module:
    """Return a bias-free layer of six weights, each ``fill``."""
    layer = torch.nn.Linear(2, 3, bias=False)
    torch.nn.init.constant_(layer.weight, fill)
    return layer


def setting_sides() -> ScriptedSides:
    """Return sides for the other settings, whose every comparison differs."""
    batch = {"media": torch.zeros(2), "label": torch.arange(2)}
    held_out = {"media": torch.zeros(2), "label": torch.arange(2)}
    moved = {"media": torch.ones(2), "label": torch.arange(2)}
    return ScriptedSides(
        {
            upstream.setting_argv: Returning(["--epochs", "200"]),
            upstream.trace_setting: Returning(wired(10)),
            upstream.upstream_setting_recipe: setting_value,
            vision_upstream.tiny_setting_record: setting_value,
            vision_capture_reference.compare_setting: Returning(["network differs"]),
            upstream.tiny_network: Returning(filled_layer(0.0)),
            reference.tiny_network: Returning(filled_layer(1.0)),
            upstream.upstream_setting_regularizers: setting_value,
            upstream.upstream_lockstep: zero_lockstep,
            vision_upstream.upstream_batches: Returning(([[batch]], [[held_out]])),
            vision_reference.decode_batches: Returning({"loader/x": torch.zeros(2)}),
            vision_reference.setting_batches: Returning(([[batch]], [[moved]])),
            reference.settings_record: Returning(dict[str, Tensor]()),
            vision_reference.task_settings_record: Returning(dict[str, Tensor]()),
            reference.setting_lockstep_record: stand_in_lockstep,
        },
    )


def test_capture_settings_records_and_reports_every_setting(tmp_path: Path) -> None:
    names = list(reference.REGULARIZERS)
    record, report = capture_reference.capture_settings(
        tmp_path,
        named_scripts(names),
        tmp_path,
        sides=setting_sides(),
    )
    values = [f"{n}/value" for n in names] + [f"lockstep/{n}/loss" for n in names]
    assert record.keys() == {
        f"settings/{FMNIST}/loader/x",
        *(f"settings/{s}/{key}" for s in SETTINGS for key in ("value", *values)),
    }
    vgg = "vgg16bn-cifar100"
    assert report == [
        f"settings/{vgg}/main: loss configuration differs",
        *(["network differs"] * len(names)),
        f"settings/{vgg}/tiny/weight: 6/6 differ",
        *(["network differs"] * len(names)),
        f"settings/{FMNIST}/tiny/weight: 6/6 differ",
        f"settings/{FMNIST}/loader/test/0: 0/media: 2/2 differ",
        *(f"missing {key}" for key in sorted(record)),
        *(
            f"lockstep/{s}/{name}/{step}: w: 2/2 differ"
            for s in SETTINGS
            for name in names
            for step in range(1, vision_reference.STEPS + 1)
        ),
    ]


def test_a_loss_told_the_wrong_epochs_is_reported_at_every_setting(
    tmp_path: Path,
) -> None:
    unwired = Returning(vision_upstream.MainTrace())
    _, report = capture_reference.capture_settings(
        tmp_path,
        named_scripts(reference.REGULARIZERS),
        tmp_path,
        sides=setting_sides().replacing({upstream.trace_setting: unwired}),
    )
    fault = "main: loss configuration differs"
    assert [line for line in report if line.endswith(fault)] == [
        f"settings/{setting}/{fault}" for setting in SETTINGS
    ]


def test_capture_joins_the_record_and_report_of_its_own_settings_run(
    tmp_path: Path,
) -> None:
    settings, report = capture_reference.capture_settings(
        tmp_path,
        named_scripts(reference.REGULARIZERS),
        tmp_path,
        sides=setting_sides(),
    )
    sides = scripted_sides().replacing(
        {
            **setting_sides().stand_ins,
            capture_reference.capture_settings: capture_reference.capture_settings,
        },
    )
    captured = capture_reference.capture(tmp_path, tmp_path, sides=sides)
    assert settings.keys() < captured.record.keys()
    assert captured.report[-len(report) :] == report


def setting_recipe(
    trace: vision_upstream.MainTrace,
    setting: str,
    argv: list[str],
) -> dict[str, Tensor]:
    """Stand in for a setting's recipe: the traced script's, and the launch's."""
    return {
        f"settings/{setting}/optimizer": trace.state["w"],
        f"settings/{setting}/batch_size": launch_batch_size(argv),
    }


def tiny_forward(script: object, arch: str, key: str) -> dict[str, Tensor]:
    """Stand in for running the script's shallowest network of ``arch``."""
    return {f"settings/{key}/draws": built_network(script, arch).arch}


def port_network(setting: str) -> Pooled:
    """Stand in for the port's shallowest network: the pristine script's."""
    return built_network("zero", vision_reference.SETTINGS[setting].arch)


def setting_terms(
    scripts: Mapping[str, object],
    setting: str,
    model: Pooled,
) -> dict[str, Tensor]:
    """Stand in for the scripts' regularizers on a setting's network."""
    return {
        f"settings/{setting}/{name}/value": signature(str(script)) * model.arch
        for name, script in scripts.items()
    }


def port_settings() -> dict[str, Tensor]:
    """Return what the port records at each setting of scripts equal to it."""
    names = named_scripts(reference.REGULARIZERS)
    record = port_losses(f"{s}/{name}" for s in SETTINGS for name in names)
    for setting in SETTINGS:
        launch = upstream.SETTING_SCRIPTS[setting].stem
        record[f"settings/{setting}/optimizer"] = signature("zero")
        record[f"settings/{setting}/batch_size"] = signature(launch)
        record |= setting_terms(names, setting, port_network(setting))
    return record


def port_forwards(
    experiments: Mapping[str, Iterable[str]],
    scratch: Path,
) -> dict[str, Tensor]:
    """Stand in for the port's forwards, one per variant, and Fashion-MNIST loader."""
    record: dict[str, Tensor] = {
        f"settings/{setting}/{name}/draws": port_network(setting).arch
        for setting, names in experiments.items()
        for name in names
    }
    spec = vision_reference.SETTINGS[FMNIST]
    decoded = decoded_batches(
        reference_passes("zero", dataset=spec.dataset)[0],
        config=spec.experiment().dataset,
        source=spec.split()[0],
    )
    record |= {f"settings/{FMNIST}/{key}": value for key, value in decoded.items()}
    return after_writing(scratch, value=record)


def test_settings_equal_to_the_ports_report_only_the_scripted_networks(
    tmp_path: Path,
) -> None:
    _, report = capture_reference.capture_settings(
        write_script(tmp_path),
        named_scripts(reference.REGULARIZERS),
        tmp_path,
        sides=ScriptedSides(
            {
                upstream.setting_argv: launch_argv,
                upstream.trace_setting: launch_trace,
                upstream.upstream_setting_recipe: setting_recipe,
                vision_upstream.tiny_setting_record: tiny_forward,
                vision_capture_reference.compare_setting: setting_differs,
                upstream.tiny_network: built_network,
                reference.tiny_network: port_network,
                upstream.upstream_setting_regularizers: setting_terms,
                upstream.upstream_lockstep: script_updates,
                vision_upstream.upstream_batches: reference_passes,
                vision_reference.decode_batches: decoded_batches,
                vision_reference.setting_batches: partial(
                    setting_passes,
                    pristine="zero",
                ),
                reference.settings_record: port_settings,
                vision_reference.task_settings_record: port_forwards,
                reference.setting_lockstep_record: port_updates,
            },
        ),
    )
    vgg, fmnist = "settings/vgg16bn-cifar100", "settings/mobilenetv2-fmnist"
    assert report == [
        f"{vgg}/zero: 100 classes against exp004 on cifar100",
        f"{vgg}/dropblock: 100 classes against exp005 on cifar100",
        f"{vgg}/confidence_penalty: 100 classes against exp006 on cifar100",
        f"{vgg}/orthogonal_reg: 100 classes against exp007 on cifar100",
        f"{fmnist}/zero: 10 classes against exp008 on fmnist",
        f"{fmnist}/dropblock: 10 classes against exp009 on fmnist",
        f"{fmnist}/confidence_penalty: 10 classes against exp010 on fmnist",
        f"{fmnist}/orthogonal_reg: 10 classes against exp011 on fmnist",
    ]


def test_the_batch_size_is_the_settings_for_both_loaders() -> None:
    argv = ["script.py", "--batch-size", "128", "--lr", "0.1"]
    assert torch.equal(reference.setting_batch_size(argv), reference.port_batch_size())


def test_the_goldens_hold_every_value_but_the_settings_parameter_gradients(
    tmp_path: Path,
) -> None:
    record = {
        "x/parameters_grad": torch.arange(3),
        "settings/s/x": torch.arange(2),
        "settings/s/x/parameters_grad": torch.arange(4),
    }
    capture_reference.write_goldens(
        tmp_path,
        vision_reference.Captured(record=record, sites={}, report=[]),
    )
    assert read_tensors(tmp_path / "reference.pt").keys() == {"x/parameters_grad"}
    assert read_tensors(tmp_path / "reference_settings.pt").keys() == {"settings/s/x"}


def test_a_settings_golden_left_without_values_is_still_written(tmp_path: Path) -> None:
    record = {"x": torch.zeros(2), "settings/x/parameters_grad": torch.ones(2)}
    capture_reference.write_goldens(
        tmp_path,
        vision_reference.Captured(record=record, sites={}, report=[]),
    )
    assert read_tensors(tmp_path / "reference.pt").keys() == {"x"}
    assert read_tensors(tmp_path / "reference_settings.pt").keys() == set()


def test_main_captures_the_root_it_is_given_and_writes_the_goldens(
    tmp_path: Path,
) -> None:
    keys = ["x", "settings/x", "settings/x/parameters_grad"]
    record = dict.fromkeys(keys, torch.zeros(2))
    out = run_main(
        capture_reference.main,
        capture_reference.capture,
        vision_reference.Captured(record=record, sites={}, report=[]),
        directory=tmp_path,
    )
    assert read_tensors(out / "reference.pt").keys() == {"x"}
    assert read_tensors(out / "reference_settings.pt").keys() == {"settings/x"}


def test_help_describes_this_capture() -> None:
    summary = (capture_reference.__doc__ or "").splitlines()[2]
    assert summary in help_text(capture_reference.main)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
