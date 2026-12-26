from __future__ import annotations

from contextlib import nullcontext
from dataclasses import field
from pathlib import Path
from typing import ClassVar, Self, override
from unittest.mock import Mock

import itertools
import logging
import os
import signal
import sys
import threading
import time
import weakref

from configgle import Fig, InlineConfig, Makeable

import pytest
import torch

from priml import launch
from priml.launch import _derive_study_name, _graceful_sigterm, main


@pytest.fixture(autouse=True)
def keep_caplog_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub ``main``'s ``setup_logging``, which replaces the root handlers.

    It drops caplog's, and installs one on this test's captured ``sys.stdout``
    that outlives the test: every later record in the worker then fails to write.
    """

    def keep_handlers(level: str = "INFO") -> None:
        del level

    monkeypatch.setattr(launch, "setup_logging", keep_handlers)


class MockJob:
    """Mock job for testing launch functionality."""

    class Config(Fig["MockJob"]):
        value: int = 42

    def __init__(self, config: Config):
        self.value = config.value
        self.run_called = False
        self.run_args: tuple[str, ...] = ()

    def run(self, *args: str) -> None:
        self.run_called = True
        self.run_args = args


class ChildJob:
    """Nested job used to exercise depth in override traversal."""

    class Config(Fig["ChildJob"]):
        lr: float = 1e-3
        steps: int = 10

    def __init__(self, config: Config):
        self.lr = config.lr
        self.steps = config.steps

    def run(self, *args: str) -> None:
        del args


class NestedJob:
    """Job whose config nests another Fig, for depth-override tests."""

    class Config(Fig["NestedJob"]):
        name: str = ""
        enabled: bool = False
        child: ChildJob.Config = field(default_factory=ChildJob.Config)

    def __init__(self, config: Config):
        self.config = config

    def run(self, *args: str) -> None:
        del args


# Non-callable variable for testing.
NonCallableConfig = 42


def non_configurable_returner() -> int:
    """Return a non-Makeable from a callable."""
    return 42


class NotAJob:
    """Not a JobProtocol - missing run method."""

    def __init__(self) -> None:
        pass


class NotAJobConfig(Fig["NotAJob"]):
    """Config that returns NotAJob."""

    @override
    def make(self) -> NotAJob:
        return NotAJob()


def non_job_returner() -> Makeable[NotAJob]:
    """Return a config that creates NotAJob."""
    return NotAJobConfig()


def mock_experiment() -> Makeable[MockJob]:
    """Mock experiment function that returns a Makeable."""
    return MockJob.Config()


def test_main_is_record_decorated() -> None:
    """main() must be @record-wrapped so a crashing rank writes error.json.

    ``torch.distributed.elastic.multiprocessing.errors.record`` wraps the
    target via ``functools.wraps`` and exposes the original through
    ``__wrapped__``; per-rank tracebacks then land in ``error.json`` and
    torchrun prints a root-cause summary.
    """
    assert hasattr(main, "__wrapped__"), "main() is not @record-decorated"
    assert main.__wrapped__.__module__ == "priml.launch"


def test_main_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test successful execution of main()."""
    # Set up command line arguments.
    test_args = ["prog", "priml.launch_test.mock_experiment", "--extra", "arg"]
    monkeypatch.setattr(sys, "argv", test_args)

    # Run main.
    main()

    # Verify that the job was created and run
    # We can't easily verify the exact job instance, but we can verify no errors.


def test_main_module_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test error when module cannot be imported."""
    test_args = ["prog", "nonexistent.module.function"]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(ImportError, match="Cannot import module"):
        main()


def test_main_function_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test error when function doesn't exist in module."""
    test_args = ["prog", "priml.launch_test.nonexistent_function"]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(AttributeError, match="has no attribute"):
        main()


def test_main_not_callable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test error when target is not callable."""
    # Create a module-level variable that's not callable.
    test_args = ["prog", "priml.launch_test.NonCallableConfig"]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(TypeError, match="is not callable"):
        main()


def test_main_not_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test error when callable doesn't return Makeable."""
    test_args = ["prog", "priml.launch_test.non_configurable_returner"]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(TypeError, match="not a config"):
        main()


def test_main_not_job_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test error when setup doesn't return JobProtocol."""
    test_args = ["prog", "priml.launch_test.non_job_returner"]
    monkeypatch.setattr(sys, "argv", test_args)

    with pytest.raises(TypeError, match="not a JobProtocol"):
        main()


def test_main_with_unparsed_args(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that unparsed arguments are passed to job.run()."""
    test_args = ["prog", "priml.launch_test.mock_experiment", "--foo", "bar", "--baz"]
    monkeypatch.setattr(sys, "argv", test_args)
    seen: list[tuple[str, ...]] = []

    def run(self: MockJob, *args: str) -> None:
        del self
        seen.append(args)

    monkeypatch.setattr(MockJob, "run", run)

    assert main() == 0
    assert seen == [("--foo", "bar", "--baz")]


_captured_name: list[str] = []


class _CapturingJob:
    """Job that records its config name when run, for the override test."""

    class Config(Fig["_CapturingJob"]):
        name: str = ""
        child: ChildJob.Config = field(default_factory=ChildJob.Config)

    def __init__(self, config: Config):
        self.config = config

    def run(self, *args: str) -> None:
        del args
        _captured_name.append(self.config.name)


def capturing_experiment() -> Makeable[_CapturingJob]:
    """Experiment returning a config that records its resolved name."""
    return _CapturingJob.Config()


_captured_run_dirs: list[str] = []


class _LaunchableJob:
    """Launchable job that records the working directory visible to its payload."""

    class Config(Fig["_LaunchableJob"]):
        study_name: str = ""
        experiment_name: str = ""
        base_dir: Path | str | None = Path("/scratch")
        working_dir: Path | str = "/runs/{study_name}/{experiment_name}"
        doc: str = ""

        @override
        def finalize(self) -> Self:
            working_dir = Path(
                str(self.working_dir).format(
                    study_name=self.study_name,
                    experiment_name=self.experiment_name,
                ),
            )
            if self.base_dir is None:
                self.working_dir = working_dir
            else:
                self.working_dir = Path(self.base_dir) / str(working_dir).lstrip("/")
            return super().finalize()

    def __init__(self, config: Config) -> None:
        _captured_run_dirs.append(str(config.working_dir))

    def run(self, *args: str) -> None:
        del args


def launchable_experiment() -> Makeable[_LaunchableJob]:
    """Experiment whose local run directory is derived by the launcher."""
    return _LaunchableJob.Config()


def test_main_override_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--override name=...`` sets the config name and suppresses auto-derive."""
    _captured_name.clear()
    test_args = [
        "prog",
        "priml.launch_test.capturing_experiment",
        "--override",
        "name=custom_run",
        "--override",
        "child.steps=5",
    ]
    monkeypatch.setattr(sys, "argv", test_args)
    main()
    assert _captured_name == ["custom_run"]


def test_main_derives_local_working_dir_without_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _captured_run_dirs.clear()
    monkeypatch.setenv("LOOP_RUN_DIR", "/wrong/run")
    monkeypatch.setenv("LOOP_SCRATCH_DIR", "/wrong/scratch")
    before = {key: os.environ[key] for key in ("LOOP_RUN_DIR", "LOOP_SCRATCH_DIR")}
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "priml.launch_test.launchable_experiment"],
    )

    main()

    assert _captured_run_dirs == ["/scratch/runs/launchable_experiment"]
    assert {key: os.environ[key] for key in before} == before


class _StampedJob:
    """Launchable job recording the identity and docstring the launcher stamped."""

    class Config(Fig["_StampedJob"]):
        study_name: str = ""
        experiment_name: str = ""
        doc: str = ""

    def __init__(self, config: Config) -> None:
        _captured_identity.append(
            (config.study_name, config.experiment_name, config.doc),
        )

    def run(self, *args: str) -> None:
        del args


_captured_identity: list[tuple[str, str, str]] = []


def stamped_experiment() -> Makeable[_StampedJob]:
    return _StampedJob.Config()


def documented_experiment() -> Makeable[_StampedJob]:
    """Hypothesis: the docstring lands on ``doc``."""
    config = _StampedJob.Config()
    config.study_name = "explicit/"
    config.doc = "already set"
    return config


def test_main_stamps_identity_and_doc_only_when_unset(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _captured_identity.clear()
    monkeypatch.setattr(sys, "argv", ["prog", "priml.launch_test.stamped_experiment"])
    with caplog.at_level("INFO", logger="priml.launch"):
        main()
    assert _captured_identity == [("", "stamped_experiment", "")]
    assert "no docstring" in caplog.text

    _captured_identity.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "priml.launch_test.documented_experiment"],
    )
    with caplog.at_level("INFO", logger="priml.launch"):
        main()
    assert _captured_identity == [("explicit/", "documented_experiment", "already set")]
    assert "Hypothesis: the docstring lands" in caplog.text


@pytest.mark.parametrize(
    ("module_name", "expected"),
    [
        ("pkg.experimental.vision.diffusion.experiments", "vision/diffusion/"),
        ("pkg.experimental.experiments", ""),
        ("pkg.baselines.cifar10.experiments", ""),
        ("pkg.experimental.vision.configs", ""),
    ],
)
def test_derive_study_name_reads_the_experimental_path(
    module_name: str,
    expected: str,
) -> None:
    assert _derive_study_name(module_name) == expected


def inline_experiment() -> Makeable[MockJob]:
    """Return a non-Fig ``Makeable``, which has no ``pformat`` for the launcher."""
    return InlineConfig(MockJob, MockJob.Config())


def test_main_logs_the_repr_of_a_config_without_pformat(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "priml.launch_test.inline_experiment"])
    with caplog.at_level("INFO", logger="priml.launch"):
        main()
    assert "InlineConfig(" in caplog.text
    assert "MockJob.Config(value=42))" in caplog.text


class BareMakeable:
    """A ``Makeable`` that is not a ``Fig``, so it has no ``pformat``."""

    _finalized = False
    is_finalized = False
    parent_class = MockJob

    def make(self) -> MockJob:
        return MockJob(MockJob.Config())

    def finalize(self) -> Self:
        return self

    def copy_tree(self, visited: dict[int, object] | None = None) -> Self:
        del visited
        return self

    def finalized(self) -> Self:
        return self

    def update(
        self,
        source: object = None,
        /,
        *,
        skip_missing: bool = False,
        **kwargs: object,
    ) -> Self:
        del source, skip_missing, kwargs
        return self

    @override
    def __repr__(self) -> str:
        return "BareMakeable()"


def bare_experiment() -> BareMakeable:
    """Return a non-Fig ``Makeable``."""
    return BareMakeable()


def test_main_logs_the_repr_of_a_non_fig_config(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "priml.launch_test.bare_experiment"])
    with caplog.at_level("INFO", logger="priml.launch"):
        main()
    assert (
        "experiment config priml.launch_test.bare_experiment:\nBareMakeable()"
        in caplog.text
    )


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, False, "fake-gpu"), (False, True, "mps"), (False, False, "cpu")],
)
def test_log_hardware_names_the_device_it_finds(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    cuda: bool,
    mps: bool,
    expected: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake-gpu")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    with caplog.at_level("INFO", logger="priml.launch"):
        launch._log_hardware()
    assert f"| {expected} |" in caplog.text


class _Held:
    """What an update keeps alive: here only a cycle, which only a collection frees."""

    def __init__(self) -> None:
        self.cycle: _Held | None = self


class _HoldingJob:
    """Job that ends while its frame and itself hold what pins host memory."""

    held: ClassVar[list[weakref.ref[_Held]]] = []
    """The objects made, seen from outside."""

    class Config(Fig["_HoldingJob"]):
        ending: str = "normal"

    def __init__(self, config: Config) -> None:
        self.ending = config.ending
        self.own = _Held()
        self.held[:] = [weakref.ref(self.own)]

    def run(self, *args: str) -> None:
        del args
        update = _Held()
        self.held.append(weakref.ref(update))
        if self.ending == "error":
            raise ValueError("The update failed.")
        if self.ending == "sigterm":
            signal.raise_signal(signal.SIGTERM)


def holding_experiment() -> Makeable[_HoldingJob]:
    """Experiment whose job holds memory as it ends."""
    return _HoldingJob.Config()


@pytest.fixture
def card_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for a card; record each call, and how much of a job still lives."""
    calls: list[str] = []

    def empty() -> None:
        alive = sum(ref() is not None for ref in _HoldingJob.held)
        calls.append(f"empty with {alive} held")

    # Each look at the clock is 2.5 s after the last.
    monkeypatch.setattr(time, "perf_counter", itertools.count(100, 2.5).__next__)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("synchronize"))
    # A build without CUDA lacks it.
    monkeypatch.setattr(torch._C, "_host_emptyCache", empty, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "host_memory_stats",
        lambda: {"allocated_bytes.peak": 1.75e9, "allocated_bytes.current": 0.75e9},
    )
    return calls


@pytest.mark.parametrize(
    ("ending", "raised"),
    [("normal", None), ("error", ValueError), ("sigterm", KeyboardInterrupt)],
)
def test_main_releases_pinned_memory_however_the_job_ends(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    card_calls: list[str],
    ending: str,
    raised: type[BaseException] | None,
) -> None:
    """Nothing of the job lives once the cache is emptied: it would keep its blocks."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "priml.launch_test.holding_experiment",
            "--override",
            f"ending={ending}",
        ],
    )

    with (
        caplog.at_level("INFO", logger="priml.launch"),
        nullcontext() if raised is None else pytest.raises(raised),
    ):
        main()

    assert len(_HoldingJob.held) == 2
    # A block whose copy the card has yet to make isn't free: first wait, then empty.
    assert card_calls == ["synchronize", "empty with 0 held"]
    said = "Released pinned memory in 2.5 s: 1.8 GB at most, 0.8 GB left."
    assert ("priml.launch", logging.INFO, said) in caplog.record_tuples


def test_main_reports_the_job_s_error_when_the_card_fails_too(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    card_calls: list[str],
) -> None:
    def fail() -> None:
        raise RuntimeError("CUDA error: device-side assert triggered")

    monkeypatch.setattr(torch.cuda, "synchronize", fail)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "priml.launch_test.holding_experiment", "--override", "ending=error"],
    )

    with (
        caplog.at_level("WARNING", logger="priml.launch"),
        pytest.raises(ValueError, match="The update failed"),
    ):
        main()

    said = "Pinned memory is left to the driver, which frees it slowly."
    assert ("priml.launch", logging.WARNING, said) in caplog.record_tuples
    assert "device-side assert" in caplog.text
    assert not card_calls


def test_main_leaves_a_process_without_cuda_alone(
    monkeypatch: pytest.MonkeyPatch,
    card_calls: list[str],
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(sys, "argv", ["prog", "priml.launch_test.holding_experiment"])

    main()

    assert not card_calls


def _signal_as_an_object_dies() -> None:
    """Get SIGTERM in a weakref's callback, then go on working."""
    dying = _Held()
    dying.cycle = None
    ref = weakref.ref(dying, lambda _: signal.raise_signal(signal.SIGTERM))
    del dying
    assert ref() is None
    threading.Event().wait(5)


def test_graceful_sigterm_raises_again_where_python_dropped_the_first() -> None:
    """A weakref's callback can't raise, and torch.compile runs many of them."""
    with pytest.raises(KeyboardInterrupt), _graceful_sigterm():
        _signal_as_an_object_dies()


def test_graceful_sigterm_leaves_other_dropped_errors_to_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(ref: object) -> None:
        del ref
        raise ValueError("The callback failed.")

    dropped: list[BaseException | None] = []

    def hook(unraisable: sys.UnraisableHookArgs) -> None:
        dropped.append(unraisable.exc_value)

    monkeypatch.setattr(sys, "unraisablehook", hook)
    dying = _Held()
    dying.cycle = None
    ref = weakref.ref(dying, fail)

    with _graceful_sigterm():
        del dying

    assert ref() is None
    assert [str(error) for error in dropped] == ["The callback failed."]


def _signal_twice(cleaned_up: list[bool]) -> None:
    """Get a second SIGTERM while cleaning up after the first."""
    try:
        signal.raise_signal(signal.SIGTERM)
    finally:
        signal.raise_signal(signal.SIGTERM)
        cleaned_up.append(True)


def test_graceful_sigterm_ignores_the_second_signal() -> None:
    """Slurm signals each process, and torchrun its ranks once more."""
    cleaned_up: list[bool] = []

    with pytest.raises(KeyboardInterrupt), _graceful_sigterm():
        _signal_twice(cleaned_up)

    assert cleaned_up


@pytest.mark.parametrize(
    ("flags", "level"),
    [
        ([], "INFO"),
        (["--loglevel", "DEBUG"], "DEBUG"),
        (["--loglevel", "INFO"], "INFO"),
        (["--loglevel", "WARNING"], "WARNING"),
        (["--loglevel", "ERROR"], "ERROR"),
        (["--loglevel", "CRITICAL"], "CRITICAL"),
    ],
)
def test_main_logs_at_the_level_asked(
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    level: str,
) -> None:
    setup = Mock()
    monkeypatch.setattr(launch, "setup_logging", setup)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "priml.launch_test.mock_experiment", *flags],
    )
    main()
    setup.assert_called_once_with(level=level)


def test_main_refuses_an_unknown_logging_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", "any.experiment", "--loglevel", "LOUD"])
    with pytest.raises(SystemExit):
        main()


def test_graceful_sigterm_raises_keyboardinterrupt_then_restores() -> None:
    """SIGTERM inside the context raises so the job's cleanup ``finally`` runs.

    A hard SIGTERM would skip cleanup (and drop buffered tracker state); the
    context converts it to ``KeyboardInterrupt``. The prior handler is restored
    on exit so repeated launches are unaffected.
    """
    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(KeyboardInterrupt), _graceful_sigterm():
            # The installed handler raises KeyboardInterrupt synchronously.
            signal.raise_signal(signal.SIGTERM)
        # Handler restored to whatever was installed before the context.
        assert signal.getsignal(signal.SIGTERM) is previous
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
