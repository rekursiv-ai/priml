"""Tests for the world-model scripts' shared test support."""

from __future__ import annotations

from functools import partial

import argparse
import itertools

import pytest
import torch

from priml.baselines.craftax.world_model.scripts.testing import (
    Clock,
    CpuTorch,
    FakeCuda,
    help_text,
)


def test_a_graph_replays_the_call_captured_into_it() -> None:
    cuda = FakeCuda()
    assert cuda.capturing is None
    calls: list[int] = []
    graph = cuda.CUDAGraph()
    stream = cuda.Stream()
    with cuda.graph(graph, stream=stream):
        assert cuda.capturing is graph
        graph.body = partial(calls.append, 7)
    assert cuda.capturing is None
    graph.replay()
    graph.replay()
    assert calls == [7, 7]
    assert cuda.replays == 2
    assert cuda.graphs == [graph]


def test_a_graph_replays_only_once_captured_even_of_no_call() -> None:
    cuda = FakeCuda()
    graph = cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="before its capture"):
        graph.replay()
    with cuda.graph(graph):
        pass
    graph.replay()
    assert cuda.replays == 1


def test_events_time_a_quarter_millisecond_per_replay_between_them() -> None:
    cuda = FakeCuda()
    graph = cuda.CUDAGraph()
    with cuda.graph(graph):
        pass
    begin, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    graph.replay()
    begin.record()
    for _ in range(4):
        graph.replay()
    end.record()
    assert begin.elapsed_time(end) == 1.0
    assert end.elapsed_time(begin) == -1.0


def test_events_are_timed_only_if_both_were_recorded_with_timing_on() -> None:
    cuda = FakeCuda()
    timed, unrecorded = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    untimed = cuda.Event()
    timed.record()
    untimed.record()
    for begin, end in ((timed, unrecorded), (unrecorded, timed)):
        with pytest.raises(ValueError, match="must be recorded"):
            begin.elapsed_time(end)
    for begin, end in ((timed, untimed), (untimed, timed)):
        with pytest.raises(ValueError, match="enable_timing"):
            begin.elapsed_time(end)


def test_a_stream_is_current_inside_its_block_and_its_waits_are_noted() -> None:
    cuda = FakeCuda()
    main, first, second = cuda.current_stream(), cuda.Stream(), cuda.Stream()
    with cuda.stream(first):
        assert cuda.current_stream() is first
        with cuda.stream(None):
            assert cuda.current_stream() is first
    assert cuda.current_stream() is main
    second.wait_stream(main)
    main.wait_stream(first)
    assert cuda.calls == ["side 1 waits main", "main waits side 0"]


def test_a_capture_runs_on_its_stream_or_on_a_default_side_stream() -> None:
    cuda = FakeCuda()
    main, side = cuda.current_stream(), cuda.Stream()
    with cuda.graph(cuda.CUDAGraph(), stream=side):
        assert cuda.current_stream() is side
    with cuda.graph(cuda.CUDAGraph(), stream=None):
        assert cuda.current_stream() not in {main, side}
    assert cuda.current_stream() is main


def test_the_allocator_reports_fixed_sizes_and_records_each_call() -> None:
    cuda = FakeCuda()
    device = torch.device("cpu")
    cuda.synchronize()
    assert cuda.memory_allocated(device) == 3 << 30
    cuda.reset_peak_memory_stats(device)
    cuda.synchronize(device)
    assert cuda.max_memory_allocated(device) == 5 << 30
    assert cuda.max_memory_reserved(device) == 6 << 30
    assert cuda.get_device_name(device) == "Fake H200"
    assert cuda.calls == [
        "synchronize",
        "memory_allocated",
        "reset_peak_memory_stats",
        "synchronize",
    ]
    with pytest.raises(ValueError, match="not meta"):
        cuda.synchronize(torch.device("meta"))


def test_cpu_torch_maps_cuda_to_the_cpu_and_records_compiles() -> None:
    fake = CpuTorch()
    assert fake.device("cuda") == torch.device("cpu")
    for other in ("meta", "mps"):
        assert fake.device(other) == torch.device(other)
    assert fake.compile(sum, fullgraph=True) is sum
    assert fake.compiled == [{"fullgraph": True}]
    assert torch.equal(
        fake.zeros(2, dtype=fake.int16),
        torch.zeros(2, dtype=torch.int16),
    )
    assert isinstance(fake.cuda, FakeCuda)


def test_cpu_torch_preserves_seeded_random_streams() -> None:
    fake = CpuTorch()
    generator = fake.Generator(device=fake.device("cuda")).manual_seed(7)
    reference = torch.Generator(device="cpu").manual_seed(7)

    for _ in range(2):
        assert torch.equal(
            fake.rand(2, 3, generator=generator),
            torch.rand(2, 3, generator=reference),
        )


def test_the_clock_reads_its_readings_in_order() -> None:
    clock = Clock([0.0, 1.5])
    assert [clock.perf_counter(), clock.perf_counter()] == [0.0, 1.5]
    ticking = Clock(itertools.count(0.0, 0.5))
    assert [ticking.perf_counter() for _ in range(3)] == [0.0, 0.5, 1.0]


def test_the_help_of_a_script_is_what_its_parser_prints() -> None:
    assert "Count rows." in help_text(_count_rows)


def _count_rows() -> int:
    """Stand in for a script's ``main``."""
    argparse.ArgumentParser(description="Count rows.").parse_args()
    raise AssertionError("--help must end the program.")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
