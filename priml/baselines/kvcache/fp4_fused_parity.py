"""Record exp003's fused fp4 kernel compiled for SM80; run explicitly with pytest.

Triton compiles for a named target without a GPU, but the first compile in a
process costs most of a second, so the tile matrix runs here, by hand, with
``pytest -m '' -n 0`` and this file. Each tile's launch metadata is a text
golden; ``--regenerate-golden`` records it anew. ``fp4_attention_kernel_test`` owns it,
checking the recorded tiles are the ones the module launches, and keeps the
interpreted kernel's numbers.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Protocol, cast

import inspect

import pytest
import torch

from priml.baselines.kvcache.fp4_attention_kernel import (
    _compiled_fp4_attention,
    _fp4_attention_forward_triton,
)
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from collections.abc import Callable


def test_supported_tiles_compile_for_sm80_as_recorded(regenerate_golden: bool) -> None:
    """Compile each supported tile for SM80; its launch metadata must not change.

    The metadata is what a launch reads: the kernel's name, warps, CTAs,
    pipeline stages and shared memory, and the stages Triton emitted.

    Args:
      regenerate_golden: Rewrite the metadata golden instead of asserting it.

    """
    pytest.importorskip("triton")
    lines = [
        f"channels={channels} block_l={block_l} {_metadata(channels, block_l)}"
        for channels in (16, 64)
        for block_l in (16, 128)
    ]
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="fp4_sm80_tiles",
        rendered="\n".join(lines),
    )


def _metadata(channels: int, block_l: int) -> str:
    """Compile one tile for SM80 and render its launch metadata."""
    compiler = cast("_TritonCompiler", import_module("triton.compiler.compiler"))
    target_factory = cast("_CudaBackend", import_module("triton.backends.compiler"))
    constants = {
        "heads": 3,
        "seq": 5,
        "channels": channels,
        "block_l": block_l,
        "block_s": 16,
        "causal": True,
        "logit_scale": channels**-0.5,
        "value_limit": torch.finfo(torch.bfloat16).max,
    }
    pointer_types = {
        "q_ptr": "*bf16",
        "k_ptr": "*u8",
        "v_ptr": "*u8",
        "ks_ptr": "*fp32",
        "vs_ptr": "*fp32",
        "out_ptr": "*fp32",
        "table_ptr": "*bf16",
    }
    signature = {
        name: pointer_types.get(name, "i32")
        for name in inspect.signature(_fp4_attention_forward_triton).parameters
        if name not in constants
    }
    source = compiler.ASTSource(_compiled_fp4_attention(), signature, constants)
    compiled = compiler.compile(
        source,
        target=target_factory.GPUTarget("cuda", 80, 32),
        options={"enable_fp_fusion": True},
    )
    metadata = compiled.metadata
    return (
        f"name={metadata.name} num_warps={metadata.num_warps} "
        f"num_ctas={metadata.num_ctas} num_stages={metadata.num_stages} "
        f"shared={metadata.shared} asm={','.join(sorted(compiled.asm))}"
    )


class _KernelMetadata(Protocol):
    name: str
    num_warps: int
    num_ctas: int
    num_stages: int
    shared: int


class _CompiledKernel(Protocol):
    metadata: _KernelMetadata
    asm: dict[str, object]


class _TritonCompiler(Protocol):
    ASTSource: Callable[[object, dict[str, str], dict[str, int | float | bool]], object]

    def compile(
        self,
        source: object,
        *,
        target: object,
        options: dict[str, bool],
    ) -> _CompiledKernel: ...


class _CudaBackend(Protocol):
    GPUTarget: Callable[[str, int, int], object]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
