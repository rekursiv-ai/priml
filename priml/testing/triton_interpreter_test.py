"""Tests for running Triton kernels through Triton's CPU interpreter."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools
import importlib
import os
import sys

from triton import language
from triton.runtime import (
    interpreter as triton_runtime_interpreter,
    jit as triton_jit,
)

import pytest
import torch
import triton

from priml.testing import triton_interpreter as triton_interpreter_module
from priml.testing.triton_interpreter import (
    _is_submodule,
    _normalize_bare_constexpr,
    triton_interpreter,
)


if TYPE_CHECKING:
    from types import ModuleType


def test_a_kernel_runs_on_the_cpu_and_leaves_triton_as_it_was() -> None:
    before = {name: dict(vars(module)) for name, module in _language_modules()}
    tensor_before = dict(vars(language.tensor))
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    rewritten = triton_runtime_interpreter.InterpretedFunction.rewritten_fn
    for _ in range(2):
        with triton_interpreter():
            assert os.environ["TRITON_INTERPRET"] == "1"
            assert not triton_runtime_interpreter.InterpretedFunction.rewritten_fn
            triton.jit(_sum_kernel)[(1,)](values, total, 6, block=8)
        assert triton_runtime_interpreter.InterpretedFunction.rewritten_fn is rewritten
    assert total.tolist() == [15.0]
    assert "TRITON_INTERPRET" not in os.environ
    after = {name: dict(vars(module)) for name, module in _language_modules()}
    assert _changed(before, after) == []
    assert (
        _changed({"tensor": tensor_before}, {"tensor": dict(vars(language.tensor))})
        == []
    )


def test_a_submodule_imported_inside_stays_bound_to_its_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = sys.modules["triton.language.extra"]
    monkeypatch.delattr(extra, "libdevice", raising=False)
    monkeypatch.delitem(sys.modules, "triton.language.extra.libdevice", raising=False)
    with triton_interpreter():
        importlib.import_module("triton.language.extra.libdevice")
    bound = cast("dict[str, object]", vars(extra))
    assert bound["libdevice"] is sys.modules["triton.language.extra.libdevice"]


def test_the_caller_interpret_setting_is_restored_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRITON_INTERPRET", "0")
    with triton_interpreter():
        assert os.environ["TRITON_INTERPRET"] == "1"
    assert os.environ["TRITON_INTERPRET"] == "0"


def test_a_module_bound_inside_that_is_no_submodule_is_dropped() -> None:
    standard = sys.modules["triton.language.standard"]
    with triton_interpreter():
        vars(standard)["leaked"] = os
    assert "leaked" not in vars(standard)


def test_the_named_caches_are_cleared_on_entry_and_on_exit() -> None:
    calls: list[int] = []

    @functools.cache
    def kernel() -> int:
        calls.append(len(calls))
        return len(calls)

    kernel()
    with triton_interpreter(kernel):
        kernel()
    kernel()
    assert calls == [0, 1, 2]


def test_an_interpreted_scalar_bounds_a_runtime_loop() -> None:
    values = torch.arange(6, dtype=torch.float32)
    out = torch.zeros(1)
    with triton_interpreter():
        triton.jit(_loop_kernel)[(1,)](values, out, torch.tensor([3]))
    assert out.tolist() == [3.0]


def test_a_failure_while_patching_undoes_what_was_already_patched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    normalize = triton_jit._normalize_ty
    monkeypatch.setattr(triton_interpreter_module, "_jit_library", _fail)
    with pytest.raises(RuntimeError, match="patching"), triton_interpreter():
        pass
    assert triton_jit._normalize_ty is normalize
    assert "TRITON_INTERPRET" not in os.environ


def test_every_language_submodule_is_loaded_before_the_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extra = sys.modules["triton.language.extra"]
    monkeypatch.delattr(extra, "libdevice", raising=False)
    monkeypatch.delitem(sys.modules, "triton.language.extra.libdevice", raising=False)
    with triton_interpreter():
        assert "triton.language.extra.libdevice" in sys.modules


def test_the_runtime_hooks_are_restored_like_any_other_attribute() -> None:
    owners = (
        triton_jit,
        triton_runtime_interpreter,
        language,
        language.tensor,
        language.dtype,
    )
    names = tuple(f"_test_leaked_{index}" for index in range(len(owners)))
    with triton_interpreter():
        for owner, name in zip(owners, names, strict=True):
            setattr(owner, name, 1)
    for owner, name in zip(owners, names, strict=True):
        assert name not in vars(owner)


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        ("'language.constexpr'", "constexpr"),
        ("language.constexpr", "constexpr"),
        ("'tensor'", "tensor"),
        ("'XX'", "XX"),
        (5, 5),
    ],
)
def test_a_postponed_constexpr_annotation_reads_as_bare(
    annotation: object,
    expected: object,
) -> None:
    assert _normalize_bare_constexpr(annotation, normalize=repr) == repr(expected)


@pytest.fixture(autouse=True)
def _no_interpret_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)


def _sum_kernel(
    values_ptr: language.tensor,
    total_ptr: language.tensor,
    count: int,
    block: language.constexpr,
) -> None:
    idx = language.arange(0, block)
    values = language.load(values_ptr + idx, mask=idx < count, other=0.0)
    language.store(total_ptr, language.sum(values, axis=0))


def _masked_kernel(values_ptr: language.tensor, block: language.constexpr) -> None:
    index = language.arange(0, block)
    mask = (index >= 2) & (index < block - 1)
    value = language.load(values_ptr + index, mask=mask, other=0)
    language.store(values_ptr + index, value + index, mask=mask)


def test_comparison_masks_keep_their_boolean_handle_and_restore_the_builder() -> None:
    original = triton_runtime_interpreter.InterpreterBuilder.binary_op
    values = torch.arange(8, dtype=torch.int32)
    with triton_interpreter():
        triton.jit(_masked_kernel)[(1,)](values, block=8)
        assert torch.equal(values, torch.tensor([0, 1, 4, 6, 8, 10, 12, 7]))
    assert triton_runtime_interpreter.InterpreterBuilder.binary_op is original


@pytest.mark.parametrize(
    ("dtype", "out_dtype"),
    [
        (torch.bfloat16, torch.float32),
        (torch.float16, torch.float32),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
    ids=["bf16", "fp16", "fp16-into-fp16", "fp32"],
)
def test_a_dot_of_16_bit_floats_accumulates_their_values_in_float32(
    dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> None:
    """The interpreter stores bfloat16 as raw bits; the product must read values."""
    original = triton_runtime_interpreter.InterpreterBuilder.create_dot
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(16, 32, generator=generator).to(dtype)
    b = torch.randn(32, 64, generator=generator).to(dtype)
    out = torch.empty(16, 64, dtype=out_dtype)
    with triton_interpreter():
        triton.jit(_dot_kernel)[(1,)](
            a,
            b,
            out,
            rows=16,
            inner=32,
            columns=64,
            out_half=out_dtype == torch.float16,
        )
    assert triton_runtime_interpreter.InterpreterBuilder.create_dot is original
    torch.testing.assert_close(out, (a.float() @ b.float()).to(out_dtype))


def test_a_float32_to_bfloat16_cast_rounds_to_nearest_even_and_leaves_others_alone() -> (
    None
):
    """The interpreter truncates; the GPU and torch round, so the bits must match torch's."""
    values = torch.randn(64, generator=torch.Generator().manual_seed(0))
    rounded = torch.empty(64, dtype=torch.bfloat16)
    widened = torch.empty(64, dtype=torch.float64)
    with triton_interpreter():
        triton.jit(_cast_kernel)[(1,)](values, rounded, widened, block=64)
    assert torch.equal(rounded, values.to(torch.bfloat16))
    assert torch.equal(widened, values.double())


def _cast_kernel(
    values_ptr: language.tensor,
    rounded_ptr: language.tensor,
    widened_ptr: language.tensor,
    block: language.constexpr,
) -> None:
    index = language.arange(0, block)
    value = language.load(values_ptr + index)
    language.store(rounded_ptr + index, value.to(language.bfloat16))
    language.store(widened_ptr + index, value.to(language.float64))


def _dot_kernel(
    a_ptr: language.tensor,
    b_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    rows: language.constexpr,
    inner: language.constexpr,
    columns: language.constexpr,
    out_half: language.constexpr,
) -> None:
    r = language.arange(0, rows)
    k = language.arange(0, inner)
    c = language.arange(0, columns)
    a = language.load(a_ptr + r[:, None] * inner + k[None, :])
    b = language.load(b_ptr + k[:, None] * columns + c[None, :])
    if out_half:
        product = language.dot(a, b, out_dtype=language.float16)
    else:
        product = language.dot(a, b)
    language.store(out_ptr + r[:, None] * columns + c[None, :], product)


def _loop_kernel(
    values_ptr: language.tensor,
    out_ptr: language.tensor,
    stop_ptr: language.tensor,
) -> None:
    acc = language.load(values_ptr) * 0.0
    for index in range(language.load(stop_ptr)):
        acc += language.load(values_ptr + index)
    language.store(out_ptr, acc)


def _fail() -> None:
    raise RuntimeError("patching")


def _language_modules() -> list[tuple[str, ModuleType]]:
    return [
        (name, module)
        for name, module in sorted(sys.modules.items())
        if name.startswith("triton.language")
    ]


def _changed(
    before: dict[str, dict[str, object]],
    after: dict[str, dict[str, object]],
) -> list[str]:
    # A submodule imported on first use stays bound, as an import outside would.
    return [
        f"{name}.{key}"
        for name, old in before.items()
        for key in sorted(old.keys() | after[name].keys())
        if key != "__annotations_cache__"
        and old.get(key) is not after[name].get(key)
        and not (
            key not in old and _is_submodule(after[name][key], of=sys.modules[name])
        )
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
