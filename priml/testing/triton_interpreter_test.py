"""Tests for running Triton kernels through Triton's CPU interpreter."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import functools
import importlib
import os
import sys

from triton import language
from triton.language import math as language_math
from triton.language.extra.cuda import libdevice
from triton.runtime import (
    autotuner as triton_autotuner,
    interpreter as triton_runtime_interpreter,
    jit as triton_jit,
)

import pytest
import torch
import triton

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


def test_a_failure_inside_the_block_undoes_every_patch() -> None:
    normalize = triton_jit._normalize_ty
    run = triton_runtime_interpreter.InterpretedFunction.run
    with pytest.raises(RuntimeError, match="inside"), triton_interpreter():
        _fail()
    assert triton_jit._normalize_ty is normalize
    assert triton_runtime_interpreter.InterpretedFunction.run is run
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


def test_a_constexpr_element_of_a_tuple_argument_stays_a_value() -> None:
    original = triton_runtime_interpreter.InterpretedFunction.run
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    with triton_interpreter():
        triton.jit(_tuple_sum_kernel)[(1,)]((values, total), (6, 8))
    assert total.tolist() == [15.0]
    assert triton_runtime_interpreter.InterpretedFunction.run is original


def test_an_autotuner_runs_its_first_config_untimed_and_benchmarks_again_after() -> (
    None
):
    do_bench = triton_autotuner.Autotuner.do_bench
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    with triton_interpreter():
        triton.autotune(
            configs=[triton.Config({"block": block}) for block in (8, 2)],
            key=["count"],
        )(triton.jit(_sum_kernel))[(1,)](values, total, 6)
    # A block of 2 would sum only the first two values.
    assert total.tolist() == [15.0]
    assert triton_autotuner.Autotuner.do_bench is do_bench


def test_a_libdevice_function_with_a_math_twin_interprets() -> None:
    values = torch.tensor([0.25, 4.0, 16.0, 1.0])
    roots = torch.empty(4)
    with triton_interpreter():
        triton.jit(_rsqrt_kernel)[(1,)](values, roots, block=4)
    torch.testing.assert_close(roots, values.rsqrt())


def test_a_fast_libdevice_function_interprets_as_its_exact_twin() -> None:
    """``fast_log2f`` is ``log2`` approximated on the GPU; the CPU computes it exactly."""
    values = torch.tensor([0.25, 4.0, 3.0, 1.0])
    logs = torch.empty(4)
    with triton_interpreter():
        triton.jit(_fast_log2_kernel)[(1,)](values, logs, block=4)
    torch.testing.assert_close(logs, values.log2())


def test_float2ll_rn_rounds_to_the_nearest_int64_ties_to_even() -> None:
    values = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, 3.75, -3.25, 2.0**40])
    rounded = torch.empty(8, dtype=torch.int64)
    with triton_interpreter():
        triton.jit(_float2ll_kernel)[(1,)](values, rounded, block=8)
    assert rounded.tolist() == [0, 2, 2, 0, -2, 4, -3, 2**40]


def test_expm1_keeps_a_small_argument() -> None:
    values = torch.tensor([1e-8, -0.5, 0.0, 2.0])
    grown = torch.empty(4)
    with triton_interpreter():
        triton.jit(_expm1_kernel)[(1,)](values, grown, block=4)
    torch.testing.assert_close(grown, values.expm1(), rtol=1.3e-6, atol=0)


def test_a_warmup_launches_nothing() -> None:
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    with triton_interpreter():
        triton.jit(_sum_kernel).warmup(values, total, 6, block=8, grid=(1,))
    assert total.tolist() == [0.0]


def test_every_element_of_a_variadic_constexpr_tuple_stays_a_value() -> None:
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    with triton_interpreter():
        triton.jit(_variadic_sum_kernel)[(1,)](values, total, 6, (8, 1, 0))
    assert total.tolist() == [15.0]


def test_a_tuple_passed_by_name_keeps_its_constexpr_elements() -> None:
    values = torch.arange(6, dtype=torch.float32)
    total = torch.zeros(1)
    with triton_interpreter():
        triton.jit(_tuple_sum_kernel)[(1,)](pointers=(values, total), sizes=(6, 8))
    assert total.tolist() == [15.0]


def test_a_tuple_must_have_as_many_elements_as_its_annotation() -> None:
    values = torch.arange(6, dtype=torch.float32)
    with triton_interpreter(), pytest.raises(ValueError, match="shorter"):
        triton.jit(_tuple_sum_kernel)[(1,)]((values, torch.zeros(1)), (6, 8, 2))


def test_a_launch_runs_the_kernels_pre_run_hooks() -> None:
    seen: list[object] = []
    values = torch.arange(6, dtype=torch.float32)
    with triton_interpreter():
        kernel = triton_runtime_interpreter.InterpretedFunction(_sum_kernel)
        kernel.pre_run_hooks.append(functools.partial(_note_block, seen))
        kernel[(1,)](values, torch.zeros(1), 6, block=8)
    assert seen == [8]


def _note_block(seen: list[object], *args: object, block: object) -> None:
    del args
    seen.append(block)


def test_a_dot_adds_its_accumulator() -> None:
    # The kernel dots square tiles of ``size``, and Triton wants 16 or more a side.
    a, b, out = torch.randn(3, 16, 16).unbind()
    expected = a @ b + out
    with triton_interpreter():
        triton.jit(_accumulating_dot_kernel)[(1,)](a, b, out, size=16)
    torch.testing.assert_close(out, expected)


def test_a_dot_of_int8_sums_in_int32() -> None:
    # The kernel dots square tiles of ``size``, and Triton wants 16 or more a side.
    a = torch.full((16, 16), 100, dtype=torch.int8)
    out = torch.ones_like(a, dtype=torch.int32)
    with triton_interpreter():
        triton.jit(_accumulating_dot_kernel)[(1,)](a, a, out, size=16)
    assert torch.equal(out, torch.full_like(out, 16 * 100 * 100 + 1))


def test_a_libdevice_function_without_a_math_twin_is_left_as_it_was() -> None:
    before = dict(cast("dict[str, object]", vars(libdevice)))
    math_names = set(vars(language_math))
    with triton_interpreter():
        inside = dict(cast("dict[str, object]", vars(libdevice)))
    replaced = {name for name in before if inside[name] is not before[name]}
    exact = {name for name in replaced if not name.startswith("fast_")}
    assert "erf" in exact
    assert exact - math_names == {"expm1", "float2ll_rn"}


def _accumulating_dot_kernel(
    a_ptr: language.tensor,
    b_ptr: language.tensor,
    out_ptr: language.tensor,
    *,
    size: language.constexpr,
) -> None:
    index = language.arange(0, size)
    tile = index[:, None] * size + index[None, :]
    a, b = language.load(a_ptr + tile), language.load(b_ptr + tile)
    language.store(out_ptr + tile, language.dot(a, b, language.load(out_ptr + tile)))


def _variadic_sum_kernel(
    values_ptr: language.tensor,
    total_ptr: language.tensor,
    count: int,
    blocks: tuple[language.constexpr, ...],
) -> None:
    idx = language.arange(0, blocks[0]) * blocks[1] + blocks[2]
    values = language.load(values_ptr + idx, mask=idx < count, other=0.0)
    language.store(total_ptr, language.sum(values, axis=0))


def _tuple_sum_kernel(
    pointers: tuple[language.tensor, language.tensor],
    sizes: tuple[int, language.constexpr],
) -> None:
    values_ptr, total_ptr = pointers
    count = sizes[0]
    block: language.constexpr = sizes[1]
    idx = language.arange(0, block)
    values = language.load(values_ptr + idx, mask=idx < count, other=0.0)
    language.store(total_ptr, language.sum(values, axis=0))


def _rsqrt_kernel(
    values_ptr: language.tensor,
    roots_ptr: language.tensor,
    block: language.constexpr,
) -> None:
    index = language.arange(0, block)
    language.store(
        roots_ptr + index,
        libdevice.rsqrt(language.load(values_ptr + index)),
    )


def _fast_log2_kernel(
    values_ptr: language.tensor,
    logs_ptr: language.tensor,
    block: language.constexpr,
) -> None:
    index = language.arange(0, block)
    language.store(
        logs_ptr + index,
        libdevice.fast_log2f(language.load(values_ptr + index)),
    )


def _expm1_kernel(
    values_ptr: language.tensor,
    grown_ptr: language.tensor,
    block: language.constexpr,
) -> None:
    offsets = language.arange(0, block)
    values = language.load(values_ptr + offsets)
    language.store(grown_ptr + offsets, libdevice.expm1(values))


def _float2ll_kernel(
    values_ptr: language.tensor,
    rounded_ptr: language.tensor,
    block: language.constexpr,
) -> None:
    index = language.arange(0, block)
    language.store(
        rounded_ptr + index,
        libdevice.float2ll_rn(language.load(values_ptr + index)),
    )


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
    raise RuntimeError("inside")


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
