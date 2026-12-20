"""Tests for the sampler benchmark script."""

from __future__ import annotations

from pathlib import Path
from subprocess import CompletedProcess
from typing import TypedDict, cast
from unittest.mock import Mock

import json
import random
import statistics
import subprocess
import sys

from treekle import json_loads

import pytest
import torch

from priml import hub
from priml.inference.paged_transformer_sampler import PagedTransformerSampler
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import Sdpa
from priml.model.transformer.qwen3 import Qwen3, remap_hf_state_dict
from priml.model.transformer.qwen3_test import hf_config, synth_hf_state_dict
from priml.scripts.nanovllm import bench_sampler


class _Row(TypedDict):
    seqs: int
    tokens: list[int]
    priml_seconds: list[float]
    nanovllm_seconds: list[float]


class _Report(TypedDict):
    device: str
    rows: list[_Row]


def test_the_first_repeat_is_nano_vllm_bench_s_requests() -> None:
    """bench.py seeds the global generator, then draws prompts, then budgets."""
    random.seed(0)
    prompts = [
        [random.randint(0, 10_000) for _ in range(random.randint(100, 1024))]  # noqa: S311 -- nano-vllm's own draws.
        for _ in range(3)
    ]
    budgets = [random.randint(100, 1024) for _ in range(3)]  # noqa: S311 -- As above.
    expected = {"prompts": prompts, "budgets": budgets}
    assert bench_sampler._workload(3, seed=0) == expected


def test_each_repeat_draws_prompts_no_earlier_repeat_sent() -> None:
    """A repeated prompt would hit nano-vllm's prefix cache and skip its prefill."""
    repeats = bench_sampler._repeats(3, repeats=4)
    assert repeats[0] == bench_sampler._workload(3, seed=0)
    prompts = [tuple(prompt) for point in repeats for prompt in point["prompts"]]
    assert len(set(prompts)) == len(prompts) == 4 * 3


def test_nano_vllm_gets_the_spec_and_reports_each_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = [{"seqs": 2, "seconds": [0.5, 0.25]}, {"seqs": 3, "seconds": [1.0, 2.0]}]
    run = Mock(
        return_value=CompletedProcess(
            args=[],
            returncode=0,
            stdout="\n".join(json.dumps(line) for line in lines),
        ),
    )
    monkeypatch.setattr(subprocess, "run", run)
    points = [
        bench_sampler._repeats(2, repeats=2),
        bench_sampler._repeats(3, repeats=2),
    ]
    seconds = bench_sampler._nanovllm(Path("/nano/python"), "Qwen/x", points)
    assert seconds == {2: [0.5, 0.25], 3: [1.0, 2.0]}
    assert run.call_args.args[0] == ["/nano/python", "-c", bench_sampler.NANOVLLM]
    spec = json_loads(cast(str, run.call_args.kwargs["input"]), dict[str, object])
    assert spec == {
        "model": "Qwen/x",
        "max_model_len": bench_sampler.MAX_MODEL_LEN,
        "temperature": bench_sampler.TEMPERATURE,
        "points": points,
    }


def test_qwen3_loads_the_checkpoint_with_the_given_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_dict = hf_config(num_hidden_layers=1)
    config = Qwen3.Config.from_hf(config_dict).finalize()
    hf_sd = synth_hf_state_dict(config)
    load = Mock(return_value=(config_dict, hf_sd))
    monkeypatch.setattr(hub, "load_hf_checkpoint", load)
    snapshot = Mock(return_value="/snapshots/x")
    monkeypatch.setattr(bench_sampler, "snapshot_download", snapshot)
    compile_ = Mock(side_effect=_uncompiled)
    monkeypatch.setattr(torch, "compile", compile_)
    model = bench_sampler._qwen3("Qwen/x", kernel=Sdpa.Config(), device="cpu")
    # Read from the local snapshot, as nano-vllm reads it: a repo id loads through
    # transformers, building a model only to copy its tensors.
    snapshot.assert_called_once_with("Qwen/x")
    load.assert_called_once_with("/snapshots/x", dtype=torch.bfloat16)
    # One layer: its add-and-norm, attention and feed-forward pieces, once for all sizes.
    assert [c.kwargs for c in compile_.call_args_list] == [{"dynamic": True}] * 3
    kernels = [m.attn_kernel for m in model.modules() if isinstance(m, Attention)]
    assert kernels
    assert all(isinstance(kernel, Sdpa) for kernel in kernels)
    assert not model.training
    for name, tensor in remap_hf_state_dict(hf_sd, config).items():
        assert torch.equal(model.state_dict()[name], tensor.bfloat16())
    placed = bench_sampler._qwen3("Qwen/x", kernel=Sdpa.Config(), device="meta")
    assert {p.device.type for p in placed.parameters()} == {"meta"}


def test_the_sampler_times_every_repeat_of_every_point_after_one_warm_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    sampler = Mock(spec=PagedTransformerSampler)
    model = Mock(spec=Qwen3)
    points = [
        bench_sampler._repeats(2, repeats=3),
        bench_sampler._repeats(1, repeats=3),
    ]
    seconds = bench_sampler._priml(model, sampler, points)
    assert [len(seconds[2]), len(seconds[1])] == [3, 3]
    assert all(value >= 0 for values in seconds.values() for value in values)
    budgets = [call.kwargs["max_new_tokens"] for call in sampler.call_args_list]
    assert budgets == [1, *(point["budgets"] for group in points for point in group)]
    assert synchronize.call_count == 2 * 6


def test_a_rate_needs_a_time_for_every_repeat() -> None:
    """A repeat left untimed would drop silently and move the median."""
    assert bench_sampler._median_rate([10, 30, 20], [1.0, 2.0, 4.0]) == 10.0
    with pytest.raises(ValueError, match="shorter"):
        bench_sampler._median_rate([10, 30, 20], [1.0, 2.0])


def test_main_prints_each_point_s_median_rate_and_writes_every_timing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    output = tmp_path / "bench.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--seqs",
            "2",
            "3",
            "--repeats",
            "3",
            "--nano-python",
            "/nano",
            "--output",
            str(output),
        ],
    )
    monkeypatch.setattr(bench_sampler, "_qwen3", Mock())
    nano = {2: [2.0, 4.0, 3.0], 3: [1.0, 1.0, 1.0]}
    ours = {2: [1.0, 1.0, 2.0], 3: [2.0, 2.0, 2.0]}
    monkeypatch.setattr(bench_sampler, "_nanovllm", Mock(return_value=nano))
    monkeypatch.setattr(bench_sampler, "_priml", Mock(return_value=ours))
    monkeypatch.setattr(torch.cuda, "get_device_name", Mock(return_value="GPU"))
    assert bench_sampler.main() == 0
    tokens = {
        n: [sum(point["budgets"]) for point in bench_sampler._repeats(n, repeats=3)]
        for n in (2, 3)
    }
    rates = {
        engine: {
            n: statistics.median(
                t / s for t, s in zip(tokens[n], times[n], strict=True)
            )
            for n in (2, 3)
        }
        for engine, times in (("priml", ours), ("nano", nano))
    }
    lines = capsys.readouterr().out.splitlines()
    for line, n in zip(lines[1:], (2, 3), strict=True):
        assert line.split() == [
            str(n),
            f"{rates['priml'][n]:.0f}",
            f"{rates['nano'][n]:.0f}",
            f"{rates['priml'][n] / rates['nano'][n]:.3f}",
        ]
    report = json_loads(output.read_text(), _Report)
    assert report["device"] == "GPU"
    assert [row["seqs"] for row in report["rows"]] == [2, 3]
    assert [row["tokens"] for row in report["rows"]] == [tokens[2], tokens[3]]
    assert [row["priml_seconds"] for row in report["rows"]] == [ours[2], ours[3]]
    assert [row["nanovllm_seconds"] for row in report["rows"]] == [nano[2], nano[3]]


def test_main_skips_nano_vllm_without_its_interpreter(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["bench", "--seqs", "2", "--repeats", "1"])
    monkeypatch.setattr(bench_sampler, "_qwen3", Mock())
    nano = Mock()
    monkeypatch.setattr(bench_sampler, "_nanovllm", nano)
    monkeypatch.setattr(bench_sampler, "_priml", Mock(return_value={2: [1.0]}))
    assert bench_sampler.main() == 0
    tokens = sum(bench_sampler._workload(2, seed=0)["budgets"])
    row = capsys.readouterr().out.splitlines()[1].split()
    assert row == ["2", str(tokens)]
    nano.assert_not_called()


def _uncompiled(function: object, **kwargs: object) -> object:
    """Stand in for ``torch.compile``: hand the function back as it is."""
    del kwargs
    return function


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
