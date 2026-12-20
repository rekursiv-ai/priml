"""Tests for writing a train step's policy as a Hugging Face checkpoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from torch import Tensor
from treekle import json_loads

import pytest
import torch

from priml import hub
from priml.train import hf_export
from priml.train.custom_types import ExportsHFState
from priml.train.hf_export import HfExport


if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(slots=True, kw_only=True)
class _Step:
    """A step as the export reads it, recording each gather."""

    hf_source: Path | str | None
    gathers: int = 0
    state: dict[str, Tensor] = field(
        default_factory=lambda: {
            "model.embed_tokens.weight": torch.arange(6.0).reshape(2, 3),
            "model.norm.weight": torch.full((3,), 0.5),
        },
    )

    def hf_config(self) -> dict[str, object]:
        return {"model_type": "toy", "hidden_size": 3}

    def hf_state_dict(self) -> dict[str, Tensor]:
        self.gathers += 1
        return self.state


@dataclass(slots=True, kw_only=True)
class _Loop:
    """A checkpointable loop as the export reads it: its train step."""

    step: object

    def state_dict(self) -> dict[str, object]:
        return {}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        del state_dict


class _Stepless:
    """A checkpointable target with no train step to export."""

    def state_dict(self) -> dict[str, object]:
        return {}

    def load_state_dict(self, state_dict: Mapping[str, object]) -> None:
        del state_dict


def test_the_fake_step_is_what_the_export_reads(tmp_path: Path) -> None:
    assert isinstance(_Step(hf_source=tmp_path), ExportsHFState)


def test_exports_every_nth_update_as_checkpoint_n(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=2)
    assert export.maybe_save(_Loop(step=step), 1) is False
    assert not (tmp_path / "export").exists()
    assert export.maybe_save(_Loop(step=step), 2) is True
    written = tmp_path / "export" / "checkpoint-2"
    config = json_loads((written / "config.json").read_text(), dict[str, object])
    assert config == step.hf_config()
    _, state = hub.load_hf_checkpoint(written, dtype=None)
    assert state.keys() == step.state.keys()
    for name, value in step.state.items():
        assert torch.equal(state[name], value), name
    # The source holds two of the three names asked for; README is never asked for.
    assert (written / "tokenizer.json").read_text() == "tokenizer.json"
    assert (written / "generation_config.json").read_text() == "generation_config.json"
    assert not (written / "vocab.json").exists()
    assert not (written / "README.md").exists()


def test_without_a_period_only_save_writes_into_the_working_dir(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=None)
    export.maybe_save(_Loop(step=step), 10)
    assert step.gathers == 0
    export.save(_Loop(step=step), 10)
    assert step.gathers == 1
    assert (tmp_path / "export" / "config.json").is_file()
    assert not (tmp_path / "export" / "checkpoint-10").exists()


def test_save_writes_the_last_update_off_the_period(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=2)
    export.save(_Loop(step=step), 3)
    assert (tmp_path / "export" / "checkpoint-3" / "config.json").is_file()
    assert not (tmp_path / "export" / "config.json").exists()


def test_a_period_of_one_exports_every_update(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=1)
    export.maybe_save(_Loop(step=step), 1)
    export.maybe_save(_Loop(step=step), 2)
    assert step.gathers == 2
    assert (tmp_path / "export" / "checkpoint-1" / "config.json").is_file()
    assert (tmp_path / "export" / "checkpoint-2" / "config.json").is_file()


def test_save_skips_the_update_maybe_save_wrote(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=2)
    export.maybe_save(_Loop(step=step), 2)
    export.save(_Loop(step=step), 2)
    assert step.gathers == 1


def test_save_writes_each_update_once(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=2)
    export.save(_Loop(step=step), 3)
    export.save(_Loop(step=step), 3)
    assert step.gathers == 1


def test_as_a_checkpointer_it_never_resumes_or_saves_on_eval(tmp_path: Path) -> None:
    step = _Step(hf_source=_source(tmp_path))
    export = _export(tmp_path, every=1)
    assert export.load(_Loop(step=step), max_steps=10) is False
    assert export.on_eval(_Loop(step=step), 1, {"loss": 0.5}) is False
    assert export.available_steps() == []
    export.close()
    assert step.gathers == 0
    assert not (tmp_path / "export").exists()


def test_refuses_a_target_without_a_train_step(tmp_path: Path) -> None:
    export = _export(tmp_path, every=2)
    message = (
        r"^HfExport exports a training loop's train step; got _Stepless, which "
        r"has none\.$"
    )
    with pytest.raises(TypeError, match=message):
        export.maybe_save(_Stepless(), 1)
    with pytest.raises(TypeError, match=message):
        export.save(_Stepless(), 1)


@pytest.mark.parametrize("update", [1, 2])
def test_refuses_a_step_without_hf_state_on_and_off_the_period(
    tmp_path: Path,
    update: int,
) -> None:
    export = _export(tmp_path, every=2)
    message = (
        r"^HfExport writes a train step implementing ExportsHFState; got object\.$"
    )
    with pytest.raises(TypeError, match=message):
        export.maybe_save(_Loop(step=object()), update)
    with pytest.raises(TypeError, match=message):
        export.save(_Loop(step=object()), update)


def test_every_rank_gathers_and_only_rank_zero_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hf_export, "is_rank_zero", lambda: False)
    step = _Step(hf_source=_source(tmp_path))
    _export(tmp_path, every=None).save(_Loop(step=step), 1)
    assert step.gathers == 1
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("source", [None, ""])
def test_refuses_a_step_without_a_source_checkpoint(
    tmp_path: Path,
    source: str | None,
) -> None:
    with pytest.raises(
        ValueError,
        match=(
            r"^An export carries its source checkpoint's config and tokenizer; the "
            r"step names no source checkpoint\.$"
        ),
    ):
        _export(tmp_path, every=None).save(_Loop(step=_Step(hf_source=source)), 1)


def test_working_dir_resolves_beneath_the_owners_directory() -> None:
    config = HfExport.Config()
    config.base_dir = "/opt/scratch/runs/study/exp000"
    final = config.copy_tree().finalize()
    assert Path(final.working_dir) == Path("/opt/scratch/runs/study/exp000/export")


@pytest.mark.parametrize("every", [0, -1])
def test_refuses_a_period_below_one(*, every: int) -> None:
    config = HfExport.Config()
    config.update(SimpleNamespace(every=every))
    with pytest.raises(
        ValueError,
        match=rf"^every must be positive or None, got {every}\.$",
    ):
        config.make()


def _export(tmp_path: Path, *, every: int | None) -> HfExport:
    config = HfExport.Config()
    config.every = every
    config.auxiliary_files = ["tokenizer.json", "vocab.json", "generation_config.json"]
    config.working_dir = tmp_path / "export"
    return config.make()


def _source(tmp_path: Path) -> Path:
    """Return a local checkpoint holding a config, two tokenizer files and a README."""
    source = tmp_path / "source"
    source.mkdir()
    for name in (
        "config.json",
        "tokenizer.json",
        "generation_config.json",
        "README.md",
    ):
        (source / name).write_text(name)
    return source


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
