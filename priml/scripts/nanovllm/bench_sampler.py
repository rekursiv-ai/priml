#!/bin/sh
# ruff: noqa: EXE003, D300, D205 -- Polyglot shell/Python script.
# fmt: off
'''' 2>/dev/null #
exec uv --quiet --project "$(dirname "$0")" run --frozen --no-sync python3 -P "$0" "$@"
Benchmark PagedTransformerSampler against nano-vllm on one GPU.

Each point samples N prompts of 100 to 1024 random token ids, each continued by
100 to 1024 tokens at temperature 0.6 with no stop token: the workload of
nano-vllm's bench.py. Repeat r draws its requests from seed r, so the first
repeat at N=256 is that benchmark request for request, and no repeat sends a
prompt an earlier one sent: nano-vllm caches prompt prefixes, and a repeated
prompt would skip its prefill. Both engines take the same requests and run
their defaults: 90% of the device, 16,384 prompt tokens a step and 4,096 tokens a
sequence for both; nano-vllm has 256-token pages and decodes at most 512
sequences at once, with graphs to 512, and the sampler 64-token pages and 1,024
sequences, with graphs to 1,024.
Throughput is generated tokens over wall time; the table reports the median
repeat's. nano-vllm runs first, in its own interpreter, and exits before the
sampler loads, so neither holds memory the other needs.

Examples:
  bench_sampler.py --nano-python /opt/scratch/runs/nanovllm/.venv/bin/python
  bench_sampler.py --seqs 1 256 --repeats 3

'''
# fmt: on

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast

import argparse
import json
import random
import statistics
import subprocess
import time

from treekle import json_loads

import torch

from priml import hub
from priml.compile import compile_pieces
from priml.inference.paged_transformer_sampler import PagedTransformerSampler
from priml.model.attention.attention import Attention
from priml.model.attention.kernel import Sdpa
from priml.model.swiglu import SwiGLU
from priml.model.transformer.block import TransformerBlock
from priml.model.transformer.qwen3 import Qwen3
from priml.paths import validated_output_path


if TYPE_CHECKING:
    from configgle import Makeable

    from priml.model.custom_types import AttentionKernel


TEMPERATURE: Final = 0.6
"""nano-vllm bench.py's sampling temperature."""

MAX_MODEL_LEN: Final = 4_096
"""nano-vllm bench.py's ``max_model_len``."""

NANOVLLM: Final = """
import json, sys, time
from huggingface_hub import snapshot_download
from nanovllm import LLM, SamplingParams
spec = json.load(sys.stdin)
llm = LLM(snapshot_download(spec["model"]), enforce_eager=False, max_model_len=spec["max_model_len"])
llm.generate(["Benchmark: "], SamplingParams())
for repeats in spec["points"]:
    seconds = []
    for point in repeats:
        params = [
            SamplingParams(temperature=spec["temperature"], ignore_eos=True, max_tokens=n)
            for n in point["budgets"]
        ]
        start = time.perf_counter()
        llm.generate(point["prompts"], params, use_tqdm=False)
        seconds.append(time.perf_counter() - start)
    print(json.dumps({"seqs": len(repeats[0]["prompts"]), "seconds": seconds}), flush=True)
"""
"""nano-vllm's side, run by its own interpreter: its imports need flash-attn 2 and
torch 2.8, which this environment does not hold."""


def main() -> int:
    """Time both engines on every point and print the table.

    Returns:
      code: The process exit code.

    """
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n", 2)[2] if __doc__ else None,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args())
    output = None if flags.output is None else validated_output_path(flags.output)
    points = [
        _repeats(
            seqs,
            repeats=flags.repeats,
            prompt_tokens=flags.prompt_tokens,
            spread=flags.spread,
            new_tokens=flags.new_tokens,
        )
        for seqs in flags.seqs
    ]
    longest = max(
        len(prompt) + budget
        for repeats in points
        for point in repeats
        for prompt, budget in zip(point["prompts"], point["budgets"], strict=True)
    )
    max_model_len = max(MAX_MODEL_LEN, longest)
    nano = (
        {}
        if flags.nano_python is None
        else _nanovllm(
            flags.nano_python,
            model=flags.model,
            points=points,
            max_model_len=max_model_len,
        )
    )
    config = PagedTransformerSampler.Config()
    config.temperature = TEMPERATURE
    config.max_model_len = max_model_len
    config.max_num_batched_tokens = max(config.max_num_batched_tokens, max_model_len)
    ours = _priml(
        _qwen3(flags.model, kernel=Sdpa.Config(), device="cuda"),
        config.make(),
        points,
    )
    rows: list[dict[str, object]] = []
    print(f"{'seqs':>6} {'priml tok/s':>12} {'nano tok/s':>11} {'ratio':>6}")
    for repeats in points:
        seqs = len(repeats[0]["prompts"])
        tokens = [sum(point["budgets"]) for point in repeats]
        priml = _median_rate(tokens, ours[seqs])
        nano_rate = _median_rate(tokens, nano[seqs]) if seqs in nano else None
        ratio = "" if nano_rate is None else f"{priml / nano_rate:6.3f}"
        nano_text = "" if nano_rate is None else f"{nano_rate:11.0f}"
        print(f"{seqs:>6} {priml:>12.0f} {nano_text:>11} {ratio:>6}")
        rows.append(
            {
                "seqs": seqs,
                "tokens": tokens,
                "priml_seconds": ours[seqs],
                "nanovllm_seconds": nano.get(seqs, []),
            },
        )
    if output is not None:
        output.write_text(
            json.dumps({"device": torch.cuda.get_device_name(), "rows": rows}),
        )
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    model: str
    seqs: list[int]
    repeats: int
    nano_python: Path | None
    output: Path | None
    prompt_tokens: int
    spread: bool
    new_tokens: int


class _Point(TypedDict):
    prompts: list[list[int]]
    budgets: list[int]


class _NanoRow(TypedDict):
    seqs: int
    seconds: list[float]


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B", help="HF repo id.")
    parser.add_argument(
        "--seqs",
        type=int,
        nargs="+",
        default=[1, 8, 32, 64, 128, 256, 512, 1024],
        help="Sequences per point.",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Timed runs per point.")
    parser.add_argument(
        "--nano-python",
        type=Path,
        default=None,
        help="Interpreter of an environment with nano-vllm; omit to skip it.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON of every timing, under /opt/scratch/artifacts.",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=0,
        help="Tokens of each prompt; 0 draws 100 to 1,024, as nano-vllm's bench does.",
    )
    parser.add_argument(
        "--spread",
        action="store_true",
        help="Draw each prompt's length from half to 1.5 times --prompt-tokens.",
    )
    parser.add_argument(
        "--new-tokens",
        type=int,
        default=0,
        help="Tokens of each continuation; 0 draws 100 to 1,024.",
    )


def _repeats(
    seqs: int,
    *,
    repeats: int,
    prompt_tokens: int,
    spread: bool,
    new_tokens: int,
) -> list[_Point]:
    """Draw each repeat's requests from its own seed."""
    return [
        _workload(
            seqs,
            seed=seed,
            prompt_tokens=prompt_tokens,
            spread=spread,
            new_tokens=new_tokens,
        )
        for seed in range(repeats)
    ]


# Without the flags, nano-vllm bench.py's draws, in its order.
def _workload(
    seqs: int,
    *,
    seed: int,
    prompt_tokens: int,
    spread: bool,
    new_tokens: int,
) -> _Point:
    """Draw the requests: prompts first, then their budgets."""
    draw = random.Random(seed)  # noqa: S311 -- nano-vllm's draws, not a secret.
    low, high = 100, 1024
    if prompt_tokens:
        low, high = (
            (round(prompt_tokens / 2), round(prompt_tokens * 3 / 2))
            if spread
            else (prompt_tokens, prompt_tokens)
        )
    prompts = [
        [draw.randint(0, 10_000) for _ in range(draw.randint(low, high))]
        for _ in range(seqs)
    ]
    return {
        "prompts": prompts,
        "budgets": [new_tokens or draw.randint(100, 1024) for _ in range(seqs)],
    }


def _median_rate(tokens: list[int], seconds: list[float]) -> float:
    """Return the median repeat's generated tokens per second."""
    return statistics.median(t / s for t, s in zip(tokens, seconds, strict=True))


def _nanovllm(
    python: Path,
    *,
    model: str,
    points: list[list[_Point]],
    max_model_len: int,
) -> dict[int, list[float]]:
    """Time nano-vllm in its own interpreter; return each repeat's seconds."""
    spec = {
        "model": model,
        "max_model_len": max_model_len,
        "temperature": TEMPERATURE,
        "points": points,
    }
    done = subprocess.run(  # noqa: S603 -- The interpreter is the caller's own flag.
        [str(python), "-c", NANOVLLM],
        input=json.dumps(spec),
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [json_loads(line, _NanoRow) for line in done.stdout.splitlines()]
    return {row["seqs"]: row["seconds"] for row in rows}


def _priml(
    model: Qwen3,
    sampler: PagedTransformerSampler,
    points: list[list[_Point]],
) -> dict[int, list[float]]:
    """Time the sampler on each repeat after one warm request; return its seconds."""
    sampler(model, [torch.tensor([0])], max_new_tokens=1)
    seconds: dict[int, list[float]] = {}
    for repeats in points:
        times = seconds[len(repeats[0]["prompts"])] = list[float]()
        for point in repeats:
            prompts = [torch.tensor(prompt) for prompt in point["prompts"]]
            torch.cuda.synchronize()
            start = time.perf_counter()
            sampler(model, prompts, max_new_tokens=point["budgets"])
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
    return seconds


def _qwen3(name: str, *, kernel: Makeable[AttentionKernel], device: str) -> Qwen3:
    """Load Qwen3 in bfloat16, every attention reading pages through ``kernel``."""
    hf_config, hf_sd = hub.load_hf_checkpoint(name)
    config = Qwen3.Config.from_hf(hf_config)
    block = config.block
    assert isinstance(block, TransformerBlock.Config)
    assert isinstance(block.attn, Attention.Config)
    block.attn.attn_kernel = kernel
    assert isinstance(block.ffn, SwiGLU.Config)
    # Matmuls stay on cuBLAS, as nano-vllm's do.
    block.compiler = block.attn.compiler = block.ffn.compiler = compile_pieces
    model = Qwen3.from_checkpoint(config, hf_sd)
    return model.to(device=device, dtype=torch.bfloat16).eval()


if __name__ == "__main__":
    raise SystemExit(main())
# vim: ft=python
