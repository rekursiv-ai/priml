"""Cold-time, durable publication, exception and real-alarm budget contracts."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn, override

import json
import math
import os
import platform
import select
import signal
import stat
import time

from configgle import Fig, PartialConfig
from torch import Tensor, nn
from treekle import from_plain, json_dumps, json_loads

import pytest
import torch

from priml.data.dummy import DummyDataset
from priml.runtime import SingleProcess
from priml.train.budget import BudgetedRun, WallBudget, provenance
from priml.train.parallelism import NoParallel
from priml.train.train_loop import TrainLoop
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from types import FrameType

    from priml.custom_types import CheckpointableProtocol
    from priml.loss.custom_types import LossOutput


class Clock:
    """Advance only at explicit workload or publication boundaries."""

    def __init__(self) -> None:
        self.now: float = 40

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def alarm_scope() -> Generator[None]:
    """Restore the process alarm even when a deliberately broken test fails."""
    previous = signal.getsignal(signal.SIGALRM)
    timer, interval = signal.getitimer(signal.ITIMER_REAL)
    before = time.perf_counter()
    signal.setitimer(signal.ITIMER_REAL, 0)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        signal.setitimer(
            signal.ITIMER_REAL,
            max(1e-6, timer - (time.perf_counter() - before)) if timer else 0,
            interval,
        )


def test_config_is_printable_serializable_and_does_no_io(tmp_path: Path) -> None:
    config = WallBudget.Config()
    config.receipt_path = tmp_path / "literal-{experiment_name}.json"
    restored = json_loads(json_dumps(config), WallBudget.Config, allow_imports=True)
    assert restored == config
    assert restored.clock is time.perf_counter
    assert "reserve_evaluation_sec" in config.pformat(hide_default_values=False)
    assert list(tmp_path.iterdir()) == []


def test_provenance_records_the_host_and_installed_versions() -> None:
    record = provenance(packages=["pytest", "torch"])
    assert record["platform"] == platform.platform()
    assert record["python"] == platform.python_version()
    assert record["accelerator"]
    assert record["dependencies"] == {
        "pytest": metadata.version("pytest"),
        "torch": metadata.version("torch"),
    }
    with pytest.raises(metadata.PackageNotFoundError):
        provenance(packages=["not-an-installed-distribution"])


@pytest.mark.parametrize("available", [False, True])
def test_provenance_names_the_accelerator_a_run_used(
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Fake GPU")
    accelerator = provenance(packages=[])["accelerator"]
    assert accelerator == ("Fake GPU" if available else "cpu")


@pytest.mark.parametrize("seconds", [0, -1, -math.inf, math.nan])
def test_reject_invalid_seconds(seconds: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        WallBudget.Config(seconds=seconds).make()


@pytest.mark.parametrize("reserve", [-1, math.inf, math.nan, 10, 11])
def test_reject_invalid_reserve(reserve: float) -> None:
    with pytest.raises(ValueError, match="reserve"):
        WallBudget.Config(seconds=10, reserve_evaluation_sec=reserve).make()


def test_cold_preparation_is_charged_before_entry(tmp_path: Path) -> None:
    clock = Clock()
    runtime = WallBudget.Config(
        seconds=10,
        reserve_evaluation_sec=2,
        clock=clock,
        receipt_path=tmp_path / "receipt.json",
    ).make()
    clock.now += 3
    with runtime as entered:
        assert entered is runtime
        assert runtime.started == 40
        assert runtime.elapsed == 3
        assert runtime.remaining == 7
        assert runtime.training_seconds() == 5
        runtime.metadata.update(score=0.75, qualified=False, rows=["a", "b"])
        clock.now += 2
    record = json_loads((tmp_path / "receipt.json").read_text(), dict[str, object])
    assert record == {
        "status": "complete",
        "budget_seconds": 10,
        "elapsed_seconds": 5,
        "metadata": {"score": 0.75, "qualified": False, "rows": ["a", "b"]},
    }
    assert sorted(path.name for path in tmp_path.iterdir()) == ["receipt.json"]


def test_infinite_allowance_and_optional_receipt() -> None:
    clock = Clock()
    runtime = WallBudget.Config(clock=clock).make()
    clock.now += 1e10
    with runtime:
        assert runtime.remaining == math.inf
        assert runtime.training_seconds() == math.inf
        runtime.check()


def test_training_reserve_and_inclusive_deadline() -> None:
    clock = Clock()
    runtime = WallBudget.Config(
        seconds=10,
        reserve_evaluation_sec=2,
        clock=clock,
    ).make()
    clock.now += 7.5
    assert runtime.training_seconds() == 0.5
    clock.now += 0.5
    with pytest.raises(TimeoutError, match="training"):
        runtime.training_seconds()
    clock.now += 2
    runtime.check()
    clock.now += 0.25
    assert runtime.remaining == -0.25
    with pytest.raises(TimeoutError, match="exceeded"):
        runtime.check()


def test_expired_work_persists_failure(tmp_path: Path) -> None:
    clock = Clock()
    runtime = WallBudget.Config(
        seconds=2,
        clock=clock,
        receipt_path=tmp_path / "receipt.json",
    ).make()
    with pytest.raises(TimeoutError), runtime:
        clock.now += 3
    record = json_loads((tmp_path / "receipt.json").read_text(), dict[str, object])
    assert record["status"] == "failed"
    assert record["elapsed_seconds"] == 3
    assert "TimeoutError" in str(record["error"])


@pytest.mark.parametrize("publication", ["replace", "fsync"])
def test_publication_and_durable_seal_are_charged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication: str,
) -> None:
    clock = Clock()
    path = tmp_path / "receipt.json"
    replace = os.replace
    fsync = os.fsync

    def slow_replace(source: str | Path, destination: str | Path) -> None:
        assert Path(source).parent == Path(destination).parent
        replace(source, destination)
        clock.now += 3

    def slow_fsync(fd: int) -> None:
        fsync(fd)
        clock.now += 3

    monkeypatch.setattr(
        os,
        publication,
        slow_replace if publication == "replace" else slow_fsync,
    )
    runtime = WallBudget.Config(seconds=2, clock=clock, receipt_path=path).make()
    with pytest.raises(TimeoutError), runtime:
        pass
    record = json_loads(path.read_text(), dict[str, object])
    assert record["status"] == "failed"
    assert from_plain(record["elapsed_seconds"], float) >= 3
    assert "TimeoutError" in str(record["error"])
    assert sorted(item.name for item in tmp_path.iterdir()) == ["receipt.json"]


@pytest.mark.parametrize("error", [ValueError("workload"), KeyboardInterrupt()])
def test_workload_exception_identity_survives_expiry(
    tmp_path: Path,
    error: BaseException,
) -> None:
    clock = Clock()
    runtime = WallBudget.Config(
        seconds=2,
        clock=clock,
        receipt_path=tmp_path / "receipt.json",
    ).make()
    clock.now += 3
    with pytest.raises(type(error)) as caught, runtime:
        raise error
    assert caught.value is error
    record = json_loads((tmp_path / "receipt.json").read_text(), dict[str, object])
    assert record["status"] == "failed"
    assert record["error"] == f"{type(error).__name__}: {error}"


def test_receipt_failure_preserves_workload_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ValueError("workload")

    def unavailable(source: str | Path, destination: str | Path) -> None:
        del source, destination
        raise OSError("publication unavailable")

    monkeypatch.setattr(os, "replace", unavailable)
    runtime = WallBudget.Config(receipt_path=tmp_path / "receipt.json").make()
    with pytest.raises(ValueError, match="workload") as caught, runtime:
        raise error
    assert caught.value is error
    [note] = error.__notes__
    assert "publication unavailable" in note
    assert list(tmp_path.iterdir()) == []


def test_failed_rewrite_removes_expired_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Clock()
    original_replace = os.replace
    calls = 0

    def unavailable_rewrite(source: str | Path, destination: str | Path) -> None:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise OSError("failure receipt unavailable")
        original_replace(source, destination)
        clock.now += 3

    monkeypatch.setattr(os, "replace", unavailable_rewrite)
    runtime = WallBudget.Config(
        seconds=2,
        clock=clock,
        receipt_path=tmp_path / "receipt.json",
    ).make()
    with pytest.raises(TimeoutError) as caught, runtime:
        pass
    assert any("failure receipt unavailable" in note for note in caught.value.__notes__)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("alarm_scope")
def test_interruptible_deadline_interrupts_blocking_work(tmp_path: Path) -> None:
    runtime = WallBudget.Config(
        seconds=0.005,
        receipt_path=tmp_path / "receipt.json",
    ).make()
    before = signal.getsignal(signal.SIGALRM)
    exceeded = pytest.raises(TimeoutError, match="budget exceeded")
    with exceeded, runtime, runtime.interruptible():
        assert signal.getitimer(signal.ITIMER_REAL)[0] <= 0.005
        _pause_until_signalled()
    assert signal.getsignal(signal.SIGALRM) is before
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert (
        json_loads((tmp_path / "receipt.json").read_text(), dict[str, object])["status"]
        == "failed"
    )


@pytest.mark.usefixtures("alarm_scope")
@pytest.mark.parametrize("fail", [False, True])
def test_interruptible_restores_caller_handler_and_elapsed_timer(fail: bool) -> None:
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    signal.setitimer(signal.ITIMER_REAL, 10, 2)
    runtime = WallBudget.Config(seconds=5).make()
    try:
        with runtime.interruptible():
            assert signal.getitimer(signal.ITIMER_REAL)[0] <= 5
            _workload(fail)
    except LookupError:
        assert fail
    assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    assert 9 < delay < 10
    assert interval == 2


@pytest.mark.usefixtures("alarm_scope")
def test_earlier_caller_alarm_runs_with_original_frame_then_budget_still_expires() -> (
    None
):
    calls: list[tuple[int, FrameType | None]] = []

    def caller(signum: int, frame: FrameType | None) -> None:
        calls.append((signum, frame))

    signal.signal(signal.SIGALRM, caller)
    runtime = WallBudget.Config(seconds=0.025).make()
    signal.setitimer(signal.ITIMER_REAL, 0.003, 0.004)
    with pytest.raises(TimeoutError), runtime.interruptible():
        _pause_until_signalled()
    assert len(calls) >= 2
    assert all(
        signum == signal.SIGALRM and frame is not None for signum, frame in calls
    )
    assert signal.getsignal(signal.SIGALRM) is caller
    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    assert 0 < delay <= 0.004
    assert interval == 0.004


@pytest.mark.usefixtures("alarm_scope")
def test_infinite_interruptible_context_leaves_caller_alarm_untouched() -> None:
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    signal.setitimer(signal.ITIMER_REAL, 10, 2)
    with WallBudget.Config().make().interruptible():
        assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
        delay, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 9 < delay <= 10
        assert interval == 2


def test_receipt_is_literal_and_file_then_directory_are_durable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    original = os.fsync

    def observed_fsync(fd: int) -> None:
        events.append("directory" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file")
        original(fd)

    monkeypatch.setattr(os, "fsync", observed_fsync)
    path = tmp_path / "nested" / "deeper" / "{literal}.json"
    with WallBudget.Config(receipt_path=path).make():
        pass
    assert events == ["file", "directory"]
    record = json_loads(path.read_text(), dict[str, object])
    assert record["budget_seconds"] == math.inf
    assert record["status"] == "complete"


def test_accounting_context_is_single_use() -> None:
    runtime = WallBudget.Config().make()
    with (
        runtime,
        pytest.raises(
            RuntimeError,
            match=r"^A WallBudget context can only be entered once\.$",
        ),
        runtime,
    ):
        pass
    with (
        pytest.raises(
            RuntimeError,
            match=r"^A WallBudget context can only be entered once\.$",
        ),
        runtime,
    ):
        pass


@pytest.mark.usefixtures("alarm_scope")
def test_expired_interruptible_entry_preserves_existing_alarm() -> None:
    clock = Clock()
    runtime = WallBudget.Config(seconds=2, clock=clock).make()
    clock.now += 3
    signal.signal(signal.SIGALRM, signal.SIG_IGN)
    signal.setitimer(signal.ITIMER_REAL, 10, 2)
    with pytest.raises(TimeoutError), runtime.interruptible():
        pass
    assert signal.getsignal(signal.SIGALRM) == signal.SIG_IGN
    delay, interval = signal.getitimer(signal.ITIMER_REAL)
    assert 9 < delay <= 10
    assert interval == 2


def test_receipt_path_failure_does_not_replace_workload_error(tmp_path: Path) -> None:
    runtime = WallBudget.Config(receipt_path=tmp_path / ".." / "invalid.json").make()
    error = ValueError("workload")
    with pytest.raises(ValueError, match="workload") as caught, runtime:
        raise error
    assert caught.value is error
    assert any("publication failed" in note for note in error.__notes__)
    assert any("invalidation failed" in note for note in error.__notes__)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("alarm_scope")
def test_earlier_default_alarm_keeps_default_signal_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[int] = []

    def terminate(signum: int) -> None:
        observed.append(signum)
        assert signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
        raise LookupError("caller default action")

    monkeypatch.setattr(signal, "raise_signal", terminate)
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    runtime = WallBudget.Config(seconds=1).make()
    signal.setitimer(signal.ITIMER_REAL, 0.003)
    with (
        pytest.raises(LookupError, match="caller default action"),
        runtime.interruptible(),
    ):
        _pause_until_signalled()
    assert observed == [signal.SIGALRM]
    assert signal.getsignal(signal.SIGALRM) == signal.SIG_DFL
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)


def _workload(fail: bool) -> None:
    if fail:
        raise LookupError("body")


class _Model(nn.Module):
    class Config(Fig["_Model"], make_with_kwargs=True):
        in_features: int = 2
        out_features: int = 3

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    @override
    def forward(self, media: Tensor, **_kwargs: object) -> Tensor:
        return self.linear(media)


def _cross_entropy(output: Tensor, *, label: Tensor, **_kwargs: object) -> LossOutput:
    return {"loss": nn.functional.cross_entropy(output, label, reduction="none")}


class _Export:
    """A checkpointer recording what the run left for an end-of-run export."""

    class Config(Fig["_Export"]): ...

    def __init__(self, config: Config) -> None:
        del config

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        del target, step
        return False

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        loop = target
        assert isinstance(loop, TrainLoop)
        assert isinstance(loop.step, TrainStep)
        seen = {
            "max_time": loop.max_time,
            "horizon": loop.step.config.train_budget_sec,
            "steps": step,
        }
        (Path(loop.working_dir) / "seen.json").write_text(json.dumps(seen))

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        del target, step, metrics
        return False

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        del target, max_steps, guard
        return False

    def available_steps(self) -> list[int]:
        return []

    def close(self) -> None:
        pass


class _Preparation:
    """A cache that exists once its marker file does."""

    class Config(Fig["_Preparation"]):
        marker: Path = Path()

    def __init__(self, config: Config) -> None:
        self.marker = config.marker

    def cache_ready(self) -> bool:
        return self.marker.exists()

    def run(self) -> None:
        self.marker.touch()


def _one_update(step: TrainStep) -> int:
    del step
    return 1


def _json(path: Path) -> dict[str, object]:
    return json_loads(path.read_text(), dict[str, object])


def _run_config(
    tmp_path: Path,
    *,
    train_budget_sec: float = math.inf,
) -> BudgetedRun.Config:
    step = TrainStep.Config()
    step.model = _Model.Config()
    step.optimizer = PartialConfig(torch.optim.SGD, lr=0.1)
    step.loss = PartialConfig(_cross_entropy)
    step.parallelism = NoParallel.Config(device="cpu")
    step.compile = None
    step.train_budget_sec = train_budget_sec
    config = BudgetedRun.Config()
    config.loop.step = step
    config.loop.dataset = DummyDataset.Config(
        input_shape=(2,),
        num_classes=3,
        num_samples=4,
        batch_size=2,
        device="cpu",
    )
    config.loop.runtime = SingleProcess.Config(device="cpu")
    config.loop.checkpointer = None
    config.loop.base_dir = tmp_path
    config.loop.working_dir = "run"
    config.loop.max_steps = 3
    config.loop.num_steps_eval = 0
    config.loop.eval_every_epoch = False
    config.budget.seconds = 100
    config.budget.clock = Clock()
    return config


@pytest.mark.usefixtures("alarm_scope")
def test_budgeted_run_trains_exports_and_seals_the_receipt(tmp_path: Path) -> None:
    config = _run_config(tmp_path, train_budget_sec=90)
    config.loop.checkpointer = _Export.Config()
    config.budget.reserve_evaluation_sec = 40

    resolved = config.copy_tree().finalize()
    assert resolved.budget.receipt_path == tmp_path / "run" / "budget.json"

    config.make().run()

    receipt = _json(tmp_path / "run" / "budget.json")
    assert receipt["status"] == "complete"
    assert receipt["metadata"] == {"completed": True, "steps": 3}
    assert (tmp_path / "run" / "config.txt").read_text() == (
        resolved.pformat(hide_default_values=False) + "\n"
    )
    seen = _json(tmp_path / "run" / "seen.json")
    assert seen == {"max_time": 60, "horizon": 60, "steps": 3}


@pytest.mark.usefixtures("alarm_scope")
def test_budgeted_run_creates_a_nested_run_directory(tmp_path: Path) -> None:
    config = _run_config(tmp_path)
    config.loop.working_dir = "study/run"
    config.make().run()
    assert _json(tmp_path / "study" / "run" / "budget.json")["status"] == "complete"


def test_budgeted_run_refuses_to_write_over_a_protected_input(tmp_path: Path) -> None:
    config = _run_config(tmp_path)
    config.protected = [tmp_path / "run"]
    with pytest.raises(ValueError, match="protected input"):
        config.make().run()
    assert not (tmp_path / "run").exists()


@pytest.mark.usefixtures("alarm_scope")
def test_a_failed_preparation_seals_a_receipt_with_no_steps(tmp_path: Path) -> None:
    config = _run_config(tmp_path)
    preparation = config.preparation = _Preparation.Config()
    # The marker's directory does not exist, so building the cache fails.
    preparation.marker = tmp_path / "missing" / "cache"
    with pytest.raises(FileNotFoundError):
        config.make().run()
    receipt = _json(tmp_path / "run" / "budget.json")
    assert receipt["status"] == "failed"
    assert receipt["metadata"] == {
        "completed": False,
        "steps": 0,
        "cache_reused": False,
    }


@pytest.mark.usefixtures("alarm_scope")
def test_budgeted_run_adds_no_seconds_horizon_the_recipe_did_not_declare(
    tmp_path: Path,
) -> None:
    config = _run_config(tmp_path)
    config.loop.checkpointer = _Export.Config()

    config.make().run()

    seen = _json(tmp_path / "run" / "seen.json")
    assert seen["max_time"] == 100
    assert seen["horizon"] == math.inf


@pytest.mark.usefixtures("alarm_scope")
@pytest.mark.parametrize("ready", [True, False])
def test_budgeted_run_charges_a_preparation_that_is_not_ready(
    tmp_path: Path,
    ready: bool,
) -> None:
    marker = tmp_path / "cache"
    if ready:
        marker.touch()
    config = _run_config(tmp_path)
    preparation = config.preparation = _Preparation.Config()
    preparation.marker = marker

    config.make().run()

    receipt = _json(tmp_path / "run" / "budget.json")
    assert receipt["metadata"] == {"completed": True, "steps": 3, "cache_reused": ready}
    assert marker.exists()


@pytest.mark.usefixtures("alarm_scope")
def test_budgeted_run_refuses_to_resume_an_earlier_training_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _run_config(tmp_path)
    # A step restored from a checkpoint arrives with updates already counted.
    monkeypatch.setattr(TrainStep, "global_step", property(_one_update))

    with pytest.raises(ValueError, match="cannot resume an earlier training budget"):
        config.make().run()

    receipt = _json(tmp_path / "run" / "budget.json")
    assert receipt["status"] == "failed"


@pytest.mark.usefixtures("alarm_scope")
def test_budgeted_run_fails_its_receipt_when_no_update_ran(tmp_path: Path) -> None:
    config = _run_config(tmp_path)
    config.loop.max_steps = 0

    with pytest.raises(TimeoutError, match="no time for a training update"):
        config.make().run()

    receipt = _json(tmp_path / "run" / "budget.json")
    assert receipt["status"] == "failed"
    assert receipt["metadata"] == {"completed": False, "steps": 0}


def _pause_until_signalled() -> NoReturn:
    """Block until a signal handler raises; a handler that returns is waited past."""
    # Not ``signal.pause``: a signal landing just before it blocks leaves its handler
    # pending, and the one-shot timer the handler would re-arm never fires again, so
    # the test hangs. The wakeup fd records every signal, so a poll cannot miss one.
    read, write = os.pipe()
    os.set_blocking(write, False)
    previous = signal.set_wakeup_fd(write)
    poller = select.poll()
    poller.register(read, select.POLLIN)
    try:
        while True:
            poller.poll()
            os.read(read, 64)
    finally:
        signal.set_wakeup_fd(previous)
        os.close(read)
        os.close(write)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
