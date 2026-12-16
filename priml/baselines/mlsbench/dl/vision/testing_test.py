"""Tests for the scripted capture sides."""

from __future__ import annotations

from typing import TYPE_CHECKING

import sys

from priml.baselines.mlsbench.dl.vision.testing import (
    Keyed,
    Recording,
    Returning,
    ScriptedSides,
    help_text,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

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
