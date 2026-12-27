"""Tests for the scripted capture sides."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import sys

import pytest
import torch

from priml.baselines.mlsbench.dl.vision.sides import RunSides
from priml.baselines.mlsbench.dl.vision.testing import (
    EpochSpy,
    Keyed,
    Recording,
    Returning,
    ScriptedSides,
    help_text,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from priml.baselines.mlsbench.dl.vision.sides import CaptureSides


def doubled(value: int, *, times: int = 2) -> int:
    """Return ``value`` times ``times``."""
    return value * times


def negated(value: int, *, times: int = 2) -> int:
    """Return ``-value`` times ``times``."""
    return -value * times


def test_a_scripted_step_runs_its_stand_in_on_the_same_arguments() -> None:
    sides = ScriptedSides({doubled: negated})
    assert sides(doubled, 3, times=5) == -15


def test_a_step_without_a_stand_in_runs_itself() -> None:
    sides = ScriptedSides({negated: Returning(0)})
    assert sides(doubled, 3, times=5) == 15


def test_a_scripted_step_is_called_only_as_its_own_signature_allows() -> None:
    sides = ScriptedSides({doubled: Returning(0)})
    untyped = cast("Callable[..., int]", doubled)
    with pytest.raises(TypeError):
        sides(untyped)
    with pytest.raises(TypeError):
        sides(untyped, 3, factor=2)


def relayed(value: int, *, sides: CaptureSides) -> int:
    """Double ``value`` through ``sides``."""
    return sides(doubled, value)


@pytest.mark.parametrize(
    "stand_ins",
    [{}, {relayed: relayed}],
    ids=["real", "scripted"],
)
def test_a_step_is_handed_the_very_runner_that_runs_it(
    stand_ins: dict[Callable[..., object], Callable[..., object]],
) -> None:
    sides = ScriptedSides({doubled: negated, **stand_ins})
    assert sides(relayed, 3, sides=sides) == -6
    for other in (RunSides(), sides.replacing({}), None):
        with pytest.raises(ValueError, match="relayed") as refused:
            sides(relayed, 3, sides=cast("CaptureSides", other))
        assert refused.value.args == (relayed, other)


def test_replacing_adds_stand_ins_and_overrides_a_steps_own() -> None:
    sides = ScriptedSides({doubled: Returning(1)}).replacing(
        {doubled: negated, negated: Returning(2)},
    )
    assert sides(doubled, 3) == -6
    assert sides(negated, 3) == 2


def test_a_returning_stand_in_gives_its_value_whatever_it_is_asked() -> None:
    stand_in = Returning(7)
    sides = ScriptedSides({doubled: stand_in})
    assert sides(doubled, 3) == sides(doubled, 4, times=9) == 7
    assert stand_in.calls == [((3,), {}), ((4,), {"times": 9})]


def test_a_recording_stand_in_runs_its_step_and_notes_each_call() -> None:
    stand_in = Recording(negated)
    sides = ScriptedSides({doubled: stand_in})
    assert sides(doubled, 3) == -6
    assert sides(doubled, 4, times=5) == -20
    assert stand_in.calls == [((3,), {}), ((4,), {"times": 5})]


def test_an_epoch_spy_trains_and_notes_each_epochs_rate_and_device() -> None:
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    epoch = Returning((1.0, 2.0))
    spy = EpochSpy(epoch)
    device = torch.device("cpu")
    assert spy(model, "batch", "criterion", optimizer, device) == (1.0, 2.0)
    optimizer.param_groups[0]["lr"] = 0.25
    spy(model, "batch", "criterion", optimizer, device)
    assert (spy.rates, spy.devices) == ([0.5, 0.25], [device] * 2)
    assert epoch.calls == [((model, "batch", "criterion", optimizer, device), {})] * 2


def printing_main(argv: Sequence[str] | None = None, *, sides: CaptureSides) -> int:
    """Stand in for a capture's ``main``: write the arguments out, then exit."""
    sys.stdout.write(f"{argv} {type(sides).__name__}\n")
    raise SystemExit(0)


def test_help_text_is_what_main_prints_for_help() -> None:
    assert help_text(printing_main) == "['--help'] RunSides\n"


def test_a_keyed_stand_in_names_its_record_by_its_name_and_arguments() -> None:
    record = Keyed("network")("exp000", 2)
    assert record.keys() == {"network/exp000/2"}
    assert Keyed("metric")().keys() == {"metric"}


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
