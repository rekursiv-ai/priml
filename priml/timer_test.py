"""Tests for the checkpointable step timer.

The class is small, but what it measures is the number a run STOPS on, so
each case pins one property a caller would otherwise have to take on faith:
what a block charges, what survives a resume, and what deliberately does not.
"""

from __future__ import annotations

import re

from treekle import ReadError

import pytest

from priml.timer import CheckpointableStepTimer


def test_a_block_is_counted_and_charged(monkeypatch: pytest.MonkeyPatch) -> None:
    readings = iter((10.0, 10.5))
    monkeypatch.setattr("priml.timer.time.perf_counter", lambda: next(readings))
    timer = CheckpointableStepTimer()
    with timer:
        pass
    assert timer.global_count == 1
    assert timer.local_count == 1
    assert timer.global_sec == 0.5
    assert timer.local_sec == timer.global_sec


def test_blocks_accumulate() -> None:
    timer = CheckpointableStepTimer()
    for _ in range(3):
        with timer:
            pass
    assert timer.global_count == 3
    assert timer.local_count == 3


def test_each_block_accumulates_its_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = iter((10.0, 12.0, 20.0, 23.0))
    monkeypatch.setattr("priml.timer.time.perf_counter", lambda: next(readings))
    timer = CheckpointableStepTimer()

    with timer:
        pass
    with timer:
        pass

    assert timer.global_sec == 5.0
    assert timer.local_sec == 5.0


def test_a_call_that_raised_is_still_counted() -> None:
    """It happened, and hiding it would misreport the very step being debugged."""
    timer = CheckpointableStepTimer()
    with pytest.raises(ValueError, match="boom"), timer:
        raise ValueError("boom")
    assert timer.global_count == 1


def test_a_nested_block_is_refused_rather_than_double_counted() -> None:
    """One timer measures one activity, so re-entering it is a wiring error.

    Silently allowed, the inner block would be charged twice and counted
    twice -- and the number that misreports is the budget the run stops on.
    """
    timer = CheckpointableStepTimer()
    with (
        timer,
        pytest.raises(
            RuntimeError,
            match=re.escape(
                "this timer is already running; a nested block would be counted "
                "twice. Use a separate timer for the inner work.",
            ),
        ),
        timer,
    ):
        pass


def test_exiting_a_closed_timer_reports_its_invalid_state() -> None:
    timer = CheckpointableStepTimer()

    with pytest.raises(
        ValueError,
        match=re.escape("This timer was exited without being entered."),
    ) as error:
        timer.__exit__(None, None, None)

    assert str(error.value) == "This timer was exited without being entered."


def test_a_timer_is_saved_closed() -> None:
    """Its start is a reading from THIS process's clock, so it cannot travel."""
    timer = CheckpointableStepTimer()
    with timer:
        pass
    assert set(timer.state_dict()) == {"global_count", "global_sec"}


def test_a_resume_keeps_the_lifetime_totals_and_restarts_the_session_ones() -> None:
    """The pair separates this job's work from the whole run's.

    A warmup exclusion or a first-step branch reads the local pair; a schedule
    and a stop condition read the global one. Seconds especially cannot carry:
    they come from a monotonic clock whose origin is this process's own, so a
    figure restored from another one measures nothing.
    """
    source = CheckpointableStepTimer(
        global_count=5,
        local_count=5,
        global_sec=12.5,
        local_sec=12.5,
    )

    target = CheckpointableStepTimer()
    target.load_state_dict(source.state_dict())
    assert target.global_count == 5
    assert target.global_sec == pytest.approx(12.5)
    assert target.local_count == 0
    assert target.local_sec == 0.0


def test_a_restored_timer_keeps_counting_from_the_lifetime_total() -> None:
    """Resuming must extend the run's count, not restart it."""
    source = CheckpointableStepTimer(global_count=5, global_sec=12.5)
    target = CheckpointableStepTimer()
    target.load_state_dict(source.state_dict())
    with target:
        pass
    assert target.global_count == 6
    assert target.local_count == 1


@pytest.mark.parametrize(
    ("key", "invalid"),
    [
        ("global_count", "bad"),
        ("global_sec", "bad"),
        ("global_count", "3"),
        ("global_sec", "2.0"),
        ("global_count", 3.5),
        ("global_count", True),
        ("global_count", None),
    ],
)
def test_resume_rejects_invalid_persisted_totals(key: str, invalid: object) -> None:
    state: dict[str, object] = {"global_count": 1, "global_sec": 2.0}
    state[key] = invalid

    with pytest.raises(ReadError):
        CheckpointableStepTimer().load_state_dict(state)


def test_resume_keeps_an_integral_seconds_total_as_written() -> None:
    timer = CheckpointableStepTimer()
    timer.load_state_dict({"global_count": 1, "global_sec": 2})
    assert (timer.global_sec, type(timer.global_sec)) == (2, int)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
