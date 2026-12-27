"""Tests for the step's accelerators: the host's, and CUDA's on a scripted ``torch.cuda``."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import ctypes

import numba
import numpy as np
import pytest
import torch

from priml.baselines.craftax import accelerator as accelerator_module
from priml.baselines.craftax.accelerator import (
    CudaAccelerator,
    CudaCalls,
    HostAccelerator,
    accelerator,
    cuda_calls_on,
)


if TYPE_CHECKING:
    from priml.baselines.craftax.accelerator import Launcher, LauncherCompiler


def test_the_device_chooses_the_accelerator() -> None:
    host = accelerator(torch.device("cpu"))
    assert isinstance(host, HostAccelerator)
    assert host.device == torch.device("cpu")
    cuda = accelerator(torch.device("cuda", 1))
    assert isinstance(cuda, CudaAccelerator)
    assert cuda.device == torch.device("cuda", 1)
    calls = cast(
        "CudaCalls[torch.cuda.Stream, torch.cuda.CUDAGraph, tuple[int, int]]",
        cuda.cuda,
    )
    driver = calls.driver
    assert (driver.func, driver.args) == (ctypes.CDLL, ("libcuda.so.1",))
    assert calls.default_generator is accelerator_module._default_generator
    assert calls == CudaCalls(
        device=torch.cuda.device,
        default_generator=calls.default_generator,
        new_stream=torch.cuda.Stream,
        new_graph=torch.cuda.CUDAGraph,
        graph=torch.cuda.graph,
        new_pool=torch.cuda.graph_pool_handle,
        graph_pool=torch.cuda.CUDAGraph.pool,
        stream=torch.cuda.stream,
        current_stream=torch.cuda.current_stream,
        synchronize=torch.cuda.synchronize,
        driver=driver,
        compile_launcher=numba.cfunc,
    )


def test_a_cuda_device_has_torch_cudas_calls_and_the_host_none() -> None:
    calls = cuda_calls_on(torch.device("cuda", 1))
    assert calls is not None
    assert calls.new_graph is torch.cuda.CUDAGraph
    assert calls.default_generator is accelerator_module._default_generator
    assert cuda_calls_on(torch.device("cpu")) is None


def test_the_default_generator_is_the_cuda_devices_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each device its own, the first where no index is named, none past the last."""
    generators = (torch.Generator(), torch.Generator())
    monkeypatch.setattr(torch.cuda, "default_generators", generators)
    default_generator = accelerator_module._default_generator
    assert default_generator(torch.device("cuda")) is generators[0]
    for index, generator in enumerate(generators):
        assert default_generator(torch.device("cuda", index)) is generator
    with pytest.raises(IndexError):
        default_generator(torch.device("cuda", len(generators)))


def test_the_default_generator_is_torchs_own_for_each_device_of_this_host() -> None:
    """As many as torch lists here, none on a host without CUDA; reads them only."""
    generators = torch.cuda.default_generators
    default_generator = accelerator_module._default_generator
    for index, generator in enumerate(generators):
        assert default_generator(torch.device("cuda", index)) is generator
    with pytest.raises(IndexError):
        default_generator(torch.device("cuda", len(generators)))


def test_the_host_waits_for_nothing_captures_nothing_and_has_no_lanes() -> None:
    host = HostAccelerator(torch.device("cpu"))
    assert not host.captures
    host.synchronize()
    host.synchronize_stream()
    host.follow_device()
    host.release_graphs()
    with host.stream():
        ran = True
    assert ran
    assert host.lane() is None
    with pytest.raises(RuntimeError, match="captures no graphs"):
        host.capture(_unreachable)


def test_a_lane_is_a_stream_at_the_devices_highest_priority() -> None:
    cuda = _ScriptedCuda()
    device = torch.device("cuda", 1)
    lane = CudaAccelerator(device, cuda=cuda.calls()).lane()
    assert cuda.events == ["stream 0 on cuda:1 at 0", "stream 1 on cuda:1 at -5"]
    assert lane.handle == cuda.streams[1].cuda_stream
    with lane.enter():
        cuda.events.append("work")
    lane.synchronize()
    lane.follow_device()
    lane.lead_device()
    assert cuda.events[2:] == [
        "enter stream 1",
        "work",
        "exit stream 1",
        "synchronize stream 1",
        "stream 2 on cuda:1 at 0",
        "stream 1 waits stream 2",
        "stream 3 on cuda:1 at 0",
        "stream 3 waits stream 1",
    ]


def test_a_lanes_later_captures_share_the_pool_of_the_graph_they_name() -> None:
    cuda = _ScriptedCuda()
    lane = CudaAccelerator(torch.device("cuda"), cuda=cuda.calls()).lane()
    cuda.events.clear()
    ran: list[str] = []
    first = lane.capture(partial(ran.append, "first"), pool_of=None)
    second = lane.capture(partial(ran.append, "second"), pool_of=first)
    second.replay()
    assert ran == ["first", "second"]
    assert (first.handle, second.handle) == (0x9000, 0x9001)
    assert cuda.events == [
        "graph 0",
        "capture graph 0 in pool None on stream 1 thread_local",
        "graph 1",
        "capture graph 1 in pool ('pool', 0) on stream 1 thread_local",
        "replay graph 1",
    ]


def test_a_lanes_launcher_launches_the_graph_then_waits_for_its_stream() -> None:
    """The driver's two entry points, bound through ctypes, then compiled.

    The compile is the identity here, so the launch runs as Python, calling the
    scripted driver's callbacks as libcuda's would be.
    """
    cuda = _ScriptedCuda()
    driver = _FakeDriver(cuda)
    calls = replace(
        cuda.calls(),
        driver=partial(_loaded, driver),
        compile_launcher=_python_cfunc,
    )
    lane = CudaAccelerator(torch.device("cuda"), cuda=calls).lane()
    graph = lane.capture(_nothing, pool_of=None)
    launch = lane.launcher()
    assert lane.launcher() is launch
    cuda.events.clear()
    assert launch(np.uint64(graph.handle), np.uint64(lane.handle)) == 0
    assert cuda.events == ["replay graph 0", "synchronize stream 1"]
    driver.status = 7
    assert launch(np.uint64(graph.handle), np.uint64(lane.handle)) == 7
    assert cuda.events == ["replay graph 0", "synchronize stream 1"]


def test_cuda_waits_on_its_device_and_its_own_stream() -> None:
    cuda = _ScriptedCuda()
    device = torch.device("cuda", 1)
    accelerated = CudaAccelerator(device, cuda=cuda.calls())
    assert accelerated.captures
    assert cuda.events == []
    accelerated.synchronize()
    with accelerated.stream():
        cuda.events.append("work")
    accelerated.synchronize_stream()
    accelerated.follow_device()
    assert accelerated.learner_stream is cuda.streams[0]
    assert cuda.events == [
        "synchronize cuda:1",
        "stream 0 on cuda:1 at 0",
        "enter stream 0",
        "work",
        "exit stream 0",
        "synchronize stream 0",
        "stream 1 on cuda:1 at 0",
        "stream 0 waits stream 1",
    ]


def test_cuda_captures_into_one_pool_until_released() -> None:
    cuda = _ScriptedCuda()
    accelerated = CudaAccelerator(torch.device("cuda"), cuda=cuda.calls())
    outputs = [torch.zeros(2), torch.ones(3)]
    first = accelerated.capture(lambda: outputs[0])
    second = accelerated.capture(lambda: outputs[1])
    accelerated.release_graphs()
    third = accelerated.capture(lambda: outputs[0])
    assert second.replay() is outputs[1]
    assert first.replay() is outputs[0]
    assert third.replay() is outputs[0]
    assert cuda.events == [
        "pool 0",
        "graph 0",
        "stream 0 on cuda at 0",
        "capture graph 0 in pool 0 on stream 0 thread_local",
        "graph 1",
        "capture graph 1 in pool 0 on stream 0 thread_local",
        "pool 1",
        "graph 2",
        "capture graph 2 in pool 1 on stream 0 thread_local",
        "replay graph 1",
        "replay graph 0",
        "replay graph 2",
    ]


def _unreachable() -> None:
    """Fail: a run the host must not make."""
    raise AssertionError("the host ran a capture")


def _nothing() -> None:
    """Capture no work."""


def _unloaded() -> ctypes.CDLL:
    """Fail: a test that launches nothing loads no driver."""
    raise AssertionError("the driver was loaded")


def _loaded(driver: _FakeDriver) -> ctypes.CDLL:
    return driver


def _python_cfunc(signature: str) -> LauncherCompiler:
    """Stand in for ``numba.cfunc``: leave the launch to run as Python."""
    assert signature == "int32(uint64, uint64)"
    return _as_is


def _as_is(launch: Launcher) -> Launcher:
    return launch


class _FakeDriver(ctypes.CDLL):
    """libcuda's two entry points, as ctypes callbacks over the scripted streams."""

    def __init__(self, cuda: _ScriptedCuda) -> None:
        super().__init__(None)
        self.cuda = cuda
        self.status = 0
        launch = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64)
        synchronize = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
        self.cuGraphLaunch = launch(self._launch)
        self.cuStreamSynchronize = synchronize(self._synchronize)

    def _launch(self, graph_exec: int, stream: int) -> int:
        if self.status:
            return self.status
        assert any(owned.cuda_stream == stream for owned in self.cuda.streams)
        self.cuda.graphs[graph_exec - 0x9000].replay()
        return 0

    def _synchronize(self, stream: int) -> int:
        (owner,) = (owned for owned in self.cuda.streams if owned.cuda_stream == stream)
        owner.synchronize()
        return 0


class _Stream:
    """A scripted stream: it names itself in the shared events."""

    def __init__(self, events: list[str], index: int) -> None:
        self.events = events
        self.index = index
        self.cuda_stream = 0x5000 + index

    def synchronize(self) -> None:
        self.events.append(f"synchronize stream {self.index}")

    def wait_stream(self, stream: _Stream) -> None:
        self.events.append(f"stream {self.index} waits stream {stream.index}")

    def priority_range(self) -> tuple[int, int]:
        return (0, -5)


class _Graph:
    """A scripted graph: its replay names it in the shared events."""

    def __init__(self, events: list[str], index: int) -> None:
        self.events = events
        self.index = index

    def replay(self) -> None:
        self.events.append(f"replay graph {self.index}")

    def raw_cuda_graph_exec(self) -> int:
        return 0x9000 + self.index


class _Context:
    """A scripted ``torch.cuda`` context: entering and leaving name it in the events."""

    def __init__(self, events: list[str], *, enter: str, leave: str = "") -> None:
        self.events = events
        self.enter = enter
        self.leave = leave

    def __enter__(self) -> None:
        self.events.append(self.enter)

    def __exit__(self, *args: object) -> None:
        if self.leave:
            self.events.append(self.leave)


class _ScriptedCuda:
    """``torch.cuda``'s calls on the host, recorded in one event list."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.streams: list[_Stream] = []
        self.graphs: list[_Graph] = []
        self.pools = 0
        self.generator = torch.Generator()

    def calls(self) -> CudaCalls[_Stream, _Graph, object]:
        return CudaCalls(
            device=self.device,
            default_generator=self.default_generator,
            new_stream=self.new_stream,
            new_graph=self.new_graph,
            graph=self.graph,
            new_pool=self.new_pool,
            graph_pool=self.graph_pool,
            stream=self.stream,
            current_stream=self.current_stream,
            synchronize=self.synchronize,
            driver=partial(_unloaded),
            compile_launcher=_python_cfunc,
        )

    def new_stream(self, device: torch.device, priority: int) -> _Stream:
        self.streams.append(_Stream(self.events, len(self.streams)))
        self.events.append(f"stream {self.streams[-1].index} on {device} at {priority}")
        return self.streams[-1]

    def current_stream(self, device: torch.device) -> _Stream:
        return self.new_stream(device, 0)

    def device(self, device: torch.device) -> _Context:
        return _Context(self.events, enter=f"enter {device}", leave=f"exit {device}")

    def default_generator(self, device: torch.device) -> torch.Generator:
        del device
        return self.generator

    def graph_pool(self, graph: _Graph) -> object:
        return ("pool", graph.index)

    def new_graph(self) -> _Graph:
        self.graphs.append(_Graph(self.events, len(self.graphs)))
        self.events.append(f"graph {self.graphs[-1].index}")
        return self.graphs[-1]

    def graph(
        self,
        graph: _Graph,
        pool: object,
        stream: _Stream | None,
        mode: str,
    ) -> _Context:
        assert stream is not None
        return _Context(
            self.events,
            enter=f"capture graph {graph.index} in pool {pool} on stream "
            f"{stream.index} {mode}",
        )

    def new_pool(self) -> int:
        self.pools += 1
        self.events.append(f"pool {self.pools - 1}")
        return self.pools - 1

    def stream(self, stream: _Stream) -> _Context:
        return _Context(
            self.events,
            enter=f"enter stream {stream.index}",
            leave=f"exit stream {stream.index}",
        )

    def synchronize(self, device: torch.device) -> None:
        self.events.append(f"synchronize {device}")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
