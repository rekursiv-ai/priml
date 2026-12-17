"""Tests for priml.cost."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Final, Self, assert_type, cast, override

import math

from configgle import Fig, Makes, PartialConfig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensorDeviceMismatchError, FakeTensorMode
from torch.nn import functional
from torch.utils.checkpoint import checkpoint
from torch.utils.flop_counter import register_flop_formula

import pytest
import torch

from priml.cost import (
    MEASURES,
    MEMORY,
    Collective,
    Cost,
    Index,
    MixedDeviceError,
    Report,
    _column_order,
    _div,
    _grid,
    _kind,
    _si,
    cost,
    duration,
    intensity,
    location,
    mixed_devices,
    nbytes,
    occupancy,
    peak,
    register_reference,
    resolve_dtype,
    ring_bytes,
    utilization,
)
from priml.model.linear import Linear
from priml.optimizers.composite import CompositeOptimizer
from priml.testing.bfb import host_agnostic_numerics
from priml.train.parallelism import ManualDataParallel, NoParallel


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from configgle import Makeable

    from priml.train.custom_types import ParallelStrategyProtocol


# -- Cost ------------------------------------------------------------------


BF: Final = torch.bfloat16
F32: Final = torch.float32
I64: Final = torch.int64


def _t() -> Cost:
    return Cost(
        cells={
            ("flops", "primal", "matmul", BF): 60,
            ("flops", "primal", "elementwise", F32): 4,
            ("flops", "adjoint", "matmul", BF): 120,
            ("bytes", "adjoint", "selection", I64): 2,
        },
        params=5,
    )


def test_full_key_reads_an_integer_and_a_missing_cell_is_zero() -> None:
    t = _t()
    assert t["flops", "primal", "matmul", BF] == 60
    assert t["flops", "primal", "sort", F32] == 0


@pytest.mark.parametrize("value", [1.5, True, -1])
def test_cost_rejects_invalid_cells(value: object) -> None:
    expected = (
        f"cell must be nonnegative; got {value}."
        if value == -1
        else f"cell must be an integer; got {value!r}."
    )
    with pytest.raises((TypeError, ValueError)) as exc_info:
        Cost(cells={("flops", "primal", "matmul", BF): cast(int, value)})
    assert str(exc_info.value) == expected


@pytest.mark.parametrize("field", ["params", "params_active", "bytes_state"])
@pytest.mark.parametrize("value", [1.5, True, -1])
def test_cost_rejects_invalid_owned_counts(field: str, value: object) -> None:
    expected = (
        f"{field} must be nonnegative; got {value}."
        if value == -1
        else f"{field} must be an integer; got {value!r}."
    )
    with pytest.raises((TypeError, ValueError)) as exc_info:
        (
            Cost(params=cast(int, value))
            if field == "params"
            else Cost(params_active=cast(int, value))
            if field == "params_active"
            else Cost(bytes_state=cast(int, value))
        )
    assert str(exc_info.value) == expected


def test_partial_keys_slice_and_drop_the_fixed_leading_axes() -> None:
    t = _t()
    assert t["flops", "primal"].cells == {("matmul", BF): 60, ("elementwise", F32): 4}
    assert t["flops", "adjoint", "matmul"].cells == {(BF,): 120}
    assert t["flops"].params == 0


def test_axes_are_named_by_their_values_in_any_order() -> None:
    t = _t()
    assert t["flops", "matmul"].cells == {("primal", BF): 60, ("adjoint", BF): 120}
    assert t[I64].cells == {("bytes", "adjoint", "selection"): 2}
    assert t[F32].sum() == 4


def test_an_unknown_axis_value_is_rejected_by_name() -> None:
    with pytest.raises(KeyError, match="'gemm' is not a measure"):
        _ = _t()["gemm"]


def test_an_empty_table_still_rejects_an_unknown_axis_value() -> None:
    with pytest.raises(KeyError, match="'gemm' is not a measure"):
        _ = Cost()["gemm"]
    with pytest.raises(KeyError, match="'gemm' is not a measure"):
        _ = Report()["gemm"]


def test_an_empty_table_answers_by_the_axes_it_was_asked() -> None:
    assert Cost()["flops", "primal", "matmul", BF] == 0
    assert Cost()["flops", "primal"] == Cost()
    assert Report()["primal", "matmul", BF] == 0.0
    assert Report()["primal"] == Report()


def test_a_slice_keeps_its_axes_whether_or_not_it_holds_cells() -> None:
    t = _t()
    # The int64 slice holds a cell; the float16 one holds none.
    for table in (t[I64], t[torch.float16]):
        assert table.axes == ("measure", "phase", "kernel")
        assert table["bytes", "adjoint"].axes == ("kernel",)
        with pytest.raises(KeyError, match="names no axis of a 3-axis table"):
            _ = table[BF]


def test_empty_sub_table_transforms_preserve_removed_axes() -> None:
    table = Cost()[BF]
    for transformed in (table.only("primal"), table.relabel("adjoint"), table.tile(2)):
        assert transformed["flops"].sum() == 0
        with pytest.raises(KeyError):
            _ = transformed[BF]


def test_empty_report_slice_rejects_the_removed_axis() -> None:
    report = Report()["primal"]
    assert report["matmul"].sum() == 0.0
    with pytest.raises(KeyError):
        _ = report["primal"]


def test_a_sub_table_is_read_by_its_sum_not_by_naming_every_axis() -> None:
    t = _t()
    assert t["bytes", "adjoint", "selection", I64] == 2
    for table in (t[I64], t[torch.float16]):
        with pytest.raises(KeyError, match=r"\.sum\(\)") as exc_info:
            _ = table["bytes", "adjoint", "selection"]
        assert exc_info.value.args == (
            (
                "('bytes', 'adjoint', 'selection') names every axis of a sub-table; "
                "read its count with .sum()."
            ),
        )
    assert t[I64]["bytes", "adjoint"].sum() == 2
    h100 = peak()["h100"]
    assert h100[BF, "intensity", "matmul"] == 989 / 3.35
    with pytest.raises(KeyError, match=r"\.sum\(\)"):
        _ = h100[BF]["intensity", "matmul"]


def test_a_lookup_is_typed_by_how_many_axes_it_names() -> None:
    t = _t()
    assert_type(t["flops", "primal", "matmul", BF], int)
    assert_type(t["flops", "matmul"], Cost)
    report = intensity(t)
    assert_type(report["primal", "matmul", BF], float | Report)
    assert_type(report["primal"], Report)


def test_one_axis_named_twice_is_rejected() -> None:
    with pytest.raises(KeyError, match="'adjoint' names the phase axis twice"):
        _ = _t()["primal", "adjoint"]


def test_missing_axis_error_names_the_requested_axis() -> None:
    partial = Cost(cells={("flops", "primal", "matmul"): 1})

    with pytest.raises(KeyError) as exc_info:
        _ = partial[torch.float64]

    assert exc_info.value.args == ("torch.float64 names no axis of a 3-axis table.",)


def test_a_dtype_may_be_named_by_string_or_alias() -> None:
    t = _t()
    assert t["flops", "primal", "matmul", "bfloat16"] == 60
    assert t["flops", "primal", "matmul", "bf16"] == 60
    assert t["bf16", "flops"].cells == t[BF, "flops"].cells
    assert t["f32", "flops"].cells == t[F32, "flops"].cells


def test_cost_has_only_execution_measures() -> None:
    c = Cost(cells={("flops", "primal", "matmul", BF): 60})
    assert MEASURES == ("flops", "bytes")
    with pytest.raises(KeyError, match="intensity") as exc_info:
        _ = c["intensity"]
    assert exc_info.value.args == ("'intensity' is a reporting-only measure",)
    with pytest.raises(ValueError, match="reporting intensity") as exc_info:
        Cost(cells={("intensity", "primal", "matmul", BF): 1})
    assert str(exc_info.value) == ("Cost cells cannot contain reporting intensity.")


def test_intensity_is_a_separate_float_reporting_table() -> None:
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 60,
            ("bytes", "primal", "matmul", BF): 4,
            ("flops", "adjoint", "matmul", BF): 120,
            ("bytes", "adjoint", "matmul", BF): 4,
            ("bytes", "primal", "selection", I64): 2,
        },
    )
    ratio = intensity(c)
    assert ratio["primal", "matmul", BF] == 15
    assert ratio["matmul", BF].cells == {("primal",): 15.0, ("adjoint",): 30.0}
    assert ratio["primal", "selection", I64] == 0.0
    assert all(isinstance(value, float) for value in ratio.cells.values())
    assert intensity(Cost())["primal", "matmul", BF] == 0.0


def test_intensity_of_work_without_traffic_is_infinite() -> None:
    result = intensity(Cost(cells={("flops", "primal", "sort", BF): 5}))
    assert result["primal", "sort", BF] == math.inf


def test_only_keeps_one_axis_value_without_dropping_the_axis() -> None:
    """Unlike indexing, ``only`` keeps the key shape so the result adds back."""
    t = _t()
    primal = t.only("primal")
    assert primal.cells == {
        ("flops", "primal", "matmul", BF): 60,
        ("flops", "primal", "elementwise", F32): 4,
    }
    assert primal.params == 0
    assert t.only("adjoint") + primal == Cost(cells=t.cells)
    assert t.only("primal").only("adjoint") == Cost()
    with pytest.raises(KeyError, match="'gemm' is not"):
        t.only("gemm")


def test_relabel_moves_cells_to_another_axis_value() -> None:
    """A frozen layer's adjoint is its primal relabeled; the two then add."""
    t = _t()
    frozen = t.only("primal") + t.only("primal").relabel("adjoint")
    assert frozen["flops", "adjoint", "matmul", BF] == 60
    assert frozen["flops", "adjoint", "selection", I64] == 0
    assert frozen.params == 0


def test_empty_cost_only_and_relabel_still_validate_axis_names() -> None:
    for transform in (Cost.only, Cost.relabel):
        with pytest.raises(KeyError) as exc_info:
            transform(Cost(), "gemm")

        assert exc_info.value.args == (
            "'gemm' is not a measure, phase, kernel, dtype or device.",
        )


def test_sum_totals_every_remaining_cell() -> None:
    assert _t().sum() == 186
    assert _t()["flops", "primal"].sum() == 64
    assert Cost().sum() == 0


def test_add_is_cell_wise_and_keeps_sparse_zeros_out() -> None:
    a = Cost(cells={("flops", "primal", "matmul", BF): 1})
    b = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 2,
            ("flops", "adjoint", "matmul", BF): 3,
        },
    )
    assert a + b == Cost(
        cells={
            ("flops", "primal", "matmul", BF): 3,
            ("flops", "adjoint", "matmul", BF): 3,
        },
    )


def test_cost_has_no_division_operator() -> None:
    assert "__truediv__" not in Cost.__dict__
    assert "__sub__" not in Cost.__dict__


def test_equality_ignores_explicit_zero_cells() -> None:
    assert Cost(cells={("flops", "primal", "matmul", BF): 0}) == Cost()


def test_cost_is_one_table_three_owned_integers_and_its_memory() -> None:
    names = [f.name for f in fields(Cost)]
    # The table is its cells and the axis each key position holds.
    assert names == [
        "cells",
        "axes",
        "params",
        "params_active",
        "bytes_state",
        "memory",
    ]


def test_cost_add_sums_cells_and_ownership() -> None:
    a = Cost(
        cells={("flops", "primal", "matmul", F32): 1},
        params=3,
        params_active=2,
        bytes_state=7,
    )
    b = Cost(cells={("flops", "primal", "matmul", F32): 10}, params=4, params_active=3)
    assert a + b == Cost(
        cells={("flops", "primal", "matmul", F32): 11},
        params=7,
        params_active=5,
        bytes_state=7,
    )


def test_cost_add_sums_carried_state_from_both_sides() -> None:
    assert (Cost(bytes_state=7) + Cost(bytes_state=3)).bytes_state == 10


def test_tile_scales_work_by_rows_and_ownership_by_copies() -> None:
    c = Cost(
        cells={("bytes", "adjoint", "reduction", F32): 2},
        params=5,
        params_active=5,
    )
    tiled = c.tile(3, copies=2)
    assert tiled["bytes", "adjoint", "reduction", F32] == 6
    assert tiled.params == tiled.params_active == 10

    stateful = Cost(bytes_state=3).tile(2)
    assert stateful.bytes_state == 6


def test_nbytes_matches_torch_storage_for_packed_fp4() -> None:
    fp4 = torch.float4_e2m1fn_x2
    # Each fp4 element holds two values in one byte.
    packed = torch.zeros(3, 5, dtype=torch.uint8).view(fp4)
    assert nbytes(2 * packed.numel(), fp4) == packed.nbytes
    assert nbytes(3, fp4) == 2
    assert nbytes(3, BF) == 6


def test_reports_of_an_empty_slice_keep_the_slice_s_axes() -> None:
    sliced = Cost()[BF]
    assert intensity(sliced).axes == ("phase", "kernel")
    assert utilization(sliced, device="h100").axes == ("phase", "kernel")


def test_tile_rejects_each_negative_count_independently() -> None:
    with pytest.raises(ValueError, match="nonnegative") as exc_info:
        Cost().tile(-1, copies=0)
    assert str(exc_info.value) == "repetitions and copies must be nonnegative."
    with pytest.raises(ValueError, match="nonnegative") as exc_info:
        Cost().tile(0, copies=-1)
    assert str(exc_info.value) == "repetitions and copies must be nonnegative."


@pytest.mark.parametrize("count", [1.5, True])
def test_cost_tile_reports_the_invalid_integer_field(count: object) -> None:
    with pytest.raises(TypeError, match="repetitions") as exc_info:
        Cost().tile(cast(int, count))
    assert str(exc_info.value) == (f"repetitions must be an integer; got {count!r}.")
    with pytest.raises(TypeError, match="copies") as exc_info:
        Cost().tile(1, copies=cast(int, count))
    assert str(exc_info.value) == f"copies must be an integer; got {count!r}."


def test_empty_cost_and_report_indexing_preserves_scalar_and_slice_shapes() -> None:
    empty = Cost()
    assert empty["flops"] == Cost()
    assert empty["flops", "primal", "matmul"] == Cost()
    assert empty["flops", "primal", "matmul", BF] == 0
    report = Report(axes=("device", "dtype", "measure", "kernel"))
    assert report["h100", BF] == Report()
    assert report["h100", BF, "intensity"] == Report()
    assert report["h100", BF, "intensity", "matmul"] == 0.0


def test_relabel_adds_cells_that_collide_at_the_destination() -> None:
    source = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 2,
            ("flops", "adjoint", "matmul", BF): 3,
        },
    )
    assert source.relabel("adjoint") == Cost(
        cells={("flops", "adjoint", "matmul", BF): 5},
    )


def test_report_retains_nan_cells_and_discards_zero_cells() -> None:
    nan = Report(cells={("h100", BF, "intensity", "matmul"): math.nan})
    assert len(nan.cells) == 1
    assert math.isnan(nan.sum())
    assert Report(cells={("h100", BF, "intensity", "matmul"): 0.0}) == Report()


def test_equal_costs_hash_alike_and_zero_cells_do_not_change_the_hash() -> None:
    a = Cost(cells={("flops", "primal", "matmul", BF): 2}, params=3)
    b = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 2,
            ("bytes", "adjoint", "sort", BF): 0,
        },
        params=3,
    )
    assert hash(a) == hash(b)
    assert hash(a) != hash(Cost(cells={("flops", "primal", "matmul", BF): 2}))


def test_repr_is_a_grid_with_totals() -> None:
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 64_000,
            ("bytes", "primal", "matmul", BF): 32,
            ("bytes", "primal", "selection", I64): 8,
            ("flops", "adjoint", "matmul", BF): 1_500_000_000,
        },
        params=7,
    )
    text = repr(c)
    lines = text.splitlines()
    assert lines[0] == "Cost(params=7, params_active=0, bytes_state=0)"
    measure, dtype, primal, selection, adjoint, total = lines[1:]
    assert measure.split() == ["flops", "bytes", "bytes", "intensity"]
    assert dtype.split() == ["bf16", "bf16", "int64", "bf16"]
    assert primal.split() == ["primal", "matmul", "64K", "32", "-", "2K"]
    assert selection.split() == ["primal", "selection", "-", "-", "8", "-"]
    assert adjoint.split() == ["adjoint", "matmul", "1.5G", "-", "-", "inf"]
    assert total.split() == ["total", "1.5G", "32", "8", "46.88M"]
    assert all(type(value) is int for value in c.cells.values())
    assert all("intensity" not in key for key in c.cells)


def test_repr_intensity_total_divides_totals_instead_of_adding_ratios() -> None:
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 60,
            ("bytes", "primal", "matmul", BF): 4,
            ("flops", "adjoint", "matmul", BF): 120,
            ("bytes", "adjoint", "matmul", BF): 12,
        },
    )
    assert repr(c).splitlines()[-1].split() == ["total", "180", "16", "11.25"]
    assert repr(c[BF]).splitlines()[-1].split() == ["total", "180", "16", "11.25"]
    assert repr(c["primal"]).splitlines()[-1].split() == ["matmul", "60", "4", "15"]


def test_report_repr_renders_float_reporting_cells() -> None:
    text = repr(Report(cells={("h100", BF, "intensity", "matmul"): 989 / 3.35}))
    assert "intensity" in text
    assert "295.2" in text


def test_si_formatting_uses_inclusive_decimal_boundaries_and_signs() -> None:
    assert [_si(value) for value in (1_000, 1_000_000, 1_000_000_000, 1e12)] == [
        "1K",
        "1M",
        "1G",
        "1T",
    ]
    assert _si(-1_000) == "-1K"


def test_tile_zero_repetitions_and_copies_are_independent() -> None:
    original = Cost(
        cells={("flops", "primal", "matmul", BF): 7},
        params=3,
        params_active=2,
        bytes_state=5,
    )
    assert original.tile(0) == Cost(params=3, params_active=2)
    assert original.tile(2, copies=0) == Cost(
        cells={("flops", "primal", "matmul", BF): 14},
        bytes_state=10,
    )


def test_grid_orders_dtype_columns_by_name_when_item_sizes_tie() -> None:
    text = repr(
        Report(
            cells={
                ("h100", "intensity", "matmul", F32): 3.0,
                ("h100", "intensity", "matmul", BF): 2.0,
            },
        ),
    )
    assert text.splitlines()[0].split() == ["intensity", "intensity"]
    assert text.splitlines()[1].split() == ["bf16", "f32"]


def test_report_sum_totals_all_values_and_empty_report() -> None:
    assert (
        Report(
            cells={
                ("h100", BF, "intensity", "matmul"): 2.5,
                ("h100", F32, "intensity", "sort"): 3.5,
            },
        ).sum()
        == 6.0
    )
    assert type(Report().sum()) is float
    assert Report().sum() == 0.0


def test_axis_kinds_and_column_orders_are_exact() -> None:
    axes = (BF, "flops", "capacity", "step", "matmul", "all_reduce", "h100")
    assert [_kind(axis) for axis in axes] == [
        "dtype",
        "measure",
        "measure",
        "phase",
        "kernel",
        "kernel",
        "device",
    ]
    assert _column_order(BF) == (2, "torch.bfloat16")
    assert _column_order("matmul") == (9, "matmul")
    assert _column_order("all_gather") == (16, "all_gather")
    assert _column_order("unlisted") == (-1, "unlisted")


def test_grid_formats_unmeasured_and_rows_only_tables_exactly() -> None:
    assert _grid({("left", "right"): 1}) == "     right\nleft     1"
    assert _grid({("flops", "primal"): 12}) == "       flops\nprimal    12"


def test_grid_left_aligns_row_labels_and_right_aligns_values() -> None:
    assert _grid({("a", "value"): 22, ("bbb", "value"): 1}).splitlines() == [
        "      value",
        "a        22",
        "bbb       1",
        "total    23",
    ]


def test_grid_formats_a_zero_axis_table() -> None:
    assert _grid({(): 12}) == "12"


def test_grid_sorts_unrecognized_labels_before_known_axes() -> None:
    text = _grid({("zebra", "value"): 2, ("adjoint", "value"): 1})
    assert [line.split() for line in text.splitlines()] == [
        ["value"],
        ["zebra", "2"],
        ["adjoint", "1"],
        ["total", "3"],
    ]


def test_grid_derives_each_dtype_intensity_from_its_matching_byte_column() -> None:
    result = Cost(
        cells={
            ("bytes", "primal", "matmul", BF): 2,
            ("flops", "primal", "matmul", F32): 6,
            ("bytes", "primal", "matmul", F32): 3,
        },
    )
    lines = [
        line.split() for line in _grid(result.cells, derive_intensity=True).splitlines()
    ]
    assert lines[-1] == ["primal", "matmul", "6", "2", "3", "2"]


def test_grid_drops_globally_empty_measure_columns() -> None:
    text = _grid({("flops", BF): 0, ("bytes", F32): 1})
    lines = [line.split() for line in text.splitlines()]
    assert lines[0] == ["bytes"]
    assert sorted(lines[1:-1]) == [["torch.bfloat16", "-"], ["torch.float32", "1"]]
    assert lines[-1] == ["total", "1"]


def test_division_handles_nan_and_signed_zero_denominators() -> None:
    assert math.isnan(_div(math.nan, 0.0))
    assert _div(3.0, -0.0) == -math.inf
    assert _div(-3.0, -0.0) == math.inf


def test_report_grid_omits_a_total_for_intensity_but_cost_grid_includes_it() -> None:
    cells: dict[tuple[object, ...], float] = {
        ("h100", "intensity", "matmul", BF): 2.0,
        ("h100", "intensity", "sort", BF): 3.0,
    }
    report_lines = repr(Report(cells=cells)).splitlines()
    assert report_lines[0].split() == ["intensity"]
    assert all(not line.startswith("total") for line in report_lines[2:])
    assert (
        repr(
            Cost(
                cells={
                    ("flops", "primal", "matmul", BF): 2,
                    ("flops", "adjoint", "matmul", BF): 3,
                },
            ),
        )
        .splitlines()[-1]
        .split()[0]
        == "total"
    )


def test_repr_of_a_slice_drops_the_fixed_axes_and_the_empty_table_says_so() -> None:
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 3,
            ("bytes", "primal", "matmul", BF): 6,
        },
    )
    assert repr(c["flops"]).splitlines()[1:] == [
        "              bf16",
        "primal matmul    3",
    ]
    assert repr(c["flops", BF]).splitlines()[1:] == ["       matmul", "primal      3"]
    assert repr(c["flops", "primal", "matmul"]).splitlines()[1:] == [" bf16", "    3"]
    assert repr(Cost()).splitlines()[1] == "(empty)"


# -- metrics -----------------------------------------------------------------


@pytest.mark.parametrize("use_report", [False, True])
def test_utilization_without_a_duration_is_intensity_over_the_ridge(
    use_report: bool,
) -> None:
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 2 * 989_000_000_000_000,
            ("bytes", "primal", "matmul", BF): 3_350_000_000_000,
            ("flops", "adjoint", "sort", F32): 1,
            ("bytes", "adjoint", "sort", F32): 1,
            ("flops", "primal", "matmul", torch.int32): 1,
            ("bytes", "primal", "matmul", torch.int32): 1,
        },
    )
    device: str | Report = peak()["h100"] if use_report else "h100"
    ratio = utilization(c, device=device)
    assert ratio["primal", "matmul", BF] == pytest.approx(2)
    assert ratio["adjoint", "sort", F32] == pytest.approx(3.35 / 67)
    assert ratio["primal", "matmul", torch.int32] == math.inf


@pytest.mark.parametrize("use_report", [False, True])
def test_utilization_with_a_duration_is_achieved_over_the_roofline_ceiling(
    use_report: bool,
) -> None:
    # 8 tokens a step: one compute-bound matmul, one memory-bound sort.
    c = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 989_000_000_000_000,
            ("bytes", "primal", "matmul", BF): 1,
            ("flops", "adjoint", "sort", F32): 1,
            ("bytes", "adjoint", "sort", F32): 1,
        },
    )
    device: str | Report = peak()["h100"] if use_report else "h100"
    achieved = utilization(c, device=device, duration_sec=2)
    assert achieved["primal", "matmul", BF] == pytest.approx(0.5)
    # Sort at intensity 1 is capped at bandwidth, 3.35e12 FLOP/s, not 67e12.
    assert achieved["adjoint", "sort", F32] == pytest.approx(1 / 2 / 3.35e12)


@pytest.mark.parametrize("duration_sec", [0.0, -1.0, math.nan, -math.inf])
def test_utilization_rejects_a_duration_that_is_not_positive(
    duration_sec: float,
) -> None:
    cost = Cost(cells={("flops", "primal", "matmul", BF): 1})
    with pytest.raises(ValueError, match="duration_sec"):
        utilization(cost, device="h100", duration_sec=duration_sec)


def test_utilization_treats_missing_bandwidth_as_zero() -> None:
    cost = Cost(
        cells={
            ("flops", "primal", "elementwise", F32): 2,
            ("bytes", "primal", "elementwise", F32): 1,
        },
    )
    ceiling = Report(cells={(F32, "flops", "elementwise"): 1.0})

    assert (
        utilization(cost, device=ceiling, duration_sec=1.0)[
            "primal",
            "elementwise",
            F32,
        ]
        == math.inf
    )


def test_utilization_handles_off_roofline_dtypes_and_memory_bound_work() -> None:
    no_dtype_peak = Cost(cells={("flops", "primal", "matmul", torch.complex64): 10})
    assert (
        utilization(no_dtype_peak, device="h100", duration_sec=2)[
            "primal",
            "matmul",
            torch.complex64,
        ]
        == math.inf
    )

    memory_bound = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 1,
            ("bytes", "primal", "matmul", BF): 1_000,
        },
    )
    achieved = utilization(memory_bound, device="h100", duration_sec=1)
    assert achieved["primal", "matmul", BF] == pytest.approx(1 / 3.35e9)


def test_peak_prices_matmul_per_dtype_and_every_other_silo_at_the_vector_rate() -> None:
    h100 = peak()["h100"]
    assert h100[BF, "flops", "matmul"] == 989e12
    assert h100[F32, "flops", "matmul"] == 494e12
    assert h100[BF, "flops", "elementwise"] == h100[F32, "flops", "reduction"] == 67e12
    assert h100[torch.float8_e4m3fn, "flops", "sort"] == 67e12
    assert h100[I64, "flops", "sort"] == 67e12
    assert h100[I64, "flops", "matmul"] == 0
    assert h100[BF, "bytes", "matmul"] == h100[F32, "bytes", "sort"] == 3.35e12
    assert h100[BF, "intensity", "matmul"] == 989 / 3.35


def test_peak_intensity_is_the_ridge() -> None:
    assert peak()["b200", "matmul", "fp4", "intensity"] == 9000 / 8
    assert peak()["rtx5090", "elementwise", F32, "intensity"] == 104.8 / 1.792


def test_peak_names_a_form_factor_without_moving_the_bare_name() -> None:
    # A bare name keeps meaning the form factor the table was sourced from, so
    # every recorded result is unchanged by the form-factor entries existing.
    # The table holds TB/s: 2.039 * 1e12 rounds to 2039000000000.0002, not 2.039e12.
    assert peak()["a100", BF, "bytes", "matmul"] == 2.039 * 1e12
    assert peak()["h100", BF, "bytes", "matmul"] == 3.35e12
    # The other forms move less memory. A100 compute is identical across forms;
    # the H100 PCIe board clocks lower, so its datasheet rates are lower too.
    assert peak()["a100-40g", BF, "bytes", "matmul"] == 1.555 * 1e12
    assert peak()["a100-80g-pcie", BF, "bytes", "matmul"] == 1.935 * 1e12
    assert peak()["h100-pcie", BF, "bytes", "matmul"] == 2.0e12
    assert (
        peak()["a100-40g", BF, "flops", "matmul"]
        == peak()["a100", BF, "flops", "matmul"]
    )
    assert peak()["h100-pcie", BF, "flops", "matmul"] == 756.5e12
    assert peak()["h100", BF, "flops", "matmul"] == 989e12
    assert peak()["h100-pcie", BF, "flops", "elementwise"] == 51e12


def test_peak_ridge_moves_with_the_form_factor() -> None:
    # The whole point of naming the form: the same model reads as differently
    # tuned on the two boards, which is what picking the wrong ridge would hide.
    sxm = peak()["h100", BF, "intensity", "matmul"]
    pcie = peak()["h100-pcie", BF, "intensity", "matmul"]
    assert sxm == 989 / 3.35
    assert pcie == 756.5 / 2.0
    # Sudoku exp000's transformer sits at intensity 272.
    assert 272 / sxm - 1 == pytest.approx(-0.07866532, abs=1e-6)
    assert 272 / pcie - 1 < -0.25
    a100_sxm = peak()["a100", BF, "intensity", "matmul"]
    a100_40g = peak()["a100-40g", BF, "intensity", "matmul"]
    assert a100_40g / a100_sxm == pytest.approx(2.039 / 1.555)
    a100_pcie = peak()["a100-80g-pcie", BF, "intensity", "matmul"]
    assert a100_pcie / a100_sxm == pytest.approx(2.039 / 1.935)


def test_resolve_dtype_falls_back_to_the_torch_default() -> None:
    assert resolve_dtype(None) == torch.get_default_dtype()
    assert resolve_dtype(BF) == BF


def test_an_empty_index_returns_the_whole_table() -> None:
    table = _t()
    report = intensity(table)
    empty = cast(Index, ())
    assert table[empty] is table
    assert report[empty] is report


# -- traced cost -------------------------------------------------------------


ROWS: Final = 2
WIDTH_IN: Final = 3
WIDTH_OUT: Final = 4


def test_traced_cost_counts_what_torch_dispatches_for_a_linear() -> None:
    table = cost(Linear.Config(WIDTH_IN, WIDTH_OUT), torch.randn(ROWS, WIDTH_IN))
    products = 2 * ROWS * WIDTH_IN * WIDTH_OUT
    assert table["flops", "primal", "matmul", F32] == products
    # The input needs no gradient, so the adjoint is the weight gradient alone.
    assert table["flops", "adjoint", "matmul", F32] == products
    operands = ROWS * WIDTH_IN + WIDTH_IN * WIDTH_OUT + ROWS * WIDTH_OUT
    assert table["bytes", "primal", "matmul", F32] == 4 * operands
    assert table["bytes", "adjoint", "matmul", F32] == 4 * operands
    assert table.params == table.params_active == WIDTH_IN * WIDTH_OUT


def test_traced_cost_prices_each_operand_at_its_autocast_dtype() -> None:
    table = cost(
        Linear.Config(WIDTH_IN, WIDTH_OUT),
        torch.randn(ROWS, WIDTH_IN),
        dtype=BF,
    )
    assert table["flops", "primal", "matmul", BF] == 2 * ROWS * WIDTH_IN * WIDTH_OUT
    assert table["flops", "primal", "matmul", F32] == 0
    # The weight is read once in float32 to cast it, then the cast is read in bf16.
    assert table["bytes", "primal", "copy", F32] >= 4 * WIDTH_IN * WIDTH_OUT
    assert table["flops", "primal", "copy"].sum() == 0


class _Doubler(nn.Module):
    """Doubles its input, asking for the device first, and twice more past a size."""

    class Config(Fig["_Doubler"]):
        threshold: int = 3
        """Rows above which the input is doubled again."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.threshold = config.threshold
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))

    @override
    def forward(self, x: Tensor) -> Tensor:
        y = torch.ones(x.shape, device=x.device) * x * self.scale
        return y * 2 if x.shape[0] > self.threshold else y


def test_traced_cost_does_not_count_device_queries_as_traffic() -> None:
    table = cost(_Doubler.Config(), torch.randn(ROWS, WIDTH_IN))
    elements = ROWS * WIDTH_IN
    # ``ones`` writes; each multiply reads two operands (``scale`` broadcasts
    # from its own size) and writes one.
    assert table["bytes", "primal"].sum() == 4 * (
        elements + 3 * elements + (2 * elements + WIDTH_IN)
    )


def test_a_formula_equals_a_fresh_trace_on_both_sides_of_a_guard() -> None:
    config = _Doubler.Config()
    formula = cost(config, torch.randn(ROWS, WIDTH_IN), dynamic={"rows": (0, 0)})
    for rows in (2, 3, 5, 7):
        assert formula(rows=rows) == cost(config, torch.randn(rows, WIDTH_IN))
    assert len(formula.pieces) == 2


class _Convolutions(nn.Module):
    """A grouped convolution feeding a grouped transposed one.

    The first sees an input that needs no gradient, so its backward computes
    only the weight gradient; the second computes both.
    """

    class Config(Fig["_Convolutions"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.conv = nn.Conv2d(4, 6, 3, groups=2, bias=False)
        self.deconv = nn.ConvTranspose2d(6, 4, 2, groups=2, bias=False)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.deconv(self.conv(x))


def test_convolution_backward_counts_each_requested_gradient_with_groups() -> None:
    batch, height, width = 2, 5, 7
    # Grouped: each output channel reads ``4 / 2`` input channels.
    conv = batch * (height - 2) * (width - 2) * 6 * 2 * 3 * 3
    # Transposed: one product per input position and weight element.
    deconv = batch * (height - 2) * (width - 2) * 6 * 2 * 2 * 2
    table = cost(_Convolutions.Config(), torch.randn(batch, 4, height, width))
    assert table["flops", "primal", "matmul"].sum() == 2 * (conv + deconv)
    assert table["flops", "adjoint", "matmul"].sum() == 2 * conv + 2 * 2 * deconv


@dataclass(kw_only=True, slots=True)
class _Losses:
    total: Tensor
    parts: list[Tensor]


class _ReturnsADataclass(nn.Module):
    """A linear whose loss comes back inside a dataclass, as a world model's does."""

    class Config(Fig["_ReturnsADataclass"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.linear = nn.Linear(WIDTH_IN, WIDTH_OUT, bias=False)

    @override
    def forward(self, x: Tensor) -> _Losses:
        y = self.linear(x)
        return _Losses(total=y.sum(), parts=[y])


def test_an_output_inside_a_dataclass_is_backpropagated() -> None:
    table = cost(_ReturnsADataclass.Config(), torch.randn(ROWS, WIDTH_IN))
    # The weight's gradient: one product per forward one.
    assert table["flops", "adjoint", "matmul"].sum() == 2 * ROWS * WIDTH_IN * WIDTH_OUT


class _Checkpointed(nn.Module):
    """Two linears whose hidden activation is recomputed in the backward."""

    class Config(Fig["_Checkpointed"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.stack = nn.Sequential(
            nn.Linear(WIDTH_IN, WIDTH_OUT, bias=False),
            nn.Linear(WIDTH_OUT, WIDTH_IN, bias=False),
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        return checkpoint(self.stack, x, use_reentrant=False)


def test_a_checkpointed_forward_is_recounted_in_the_backward() -> None:
    table = cost(_Checkpointed.Config(), torch.randn(ROWS, WIDTH_IN))
    layer = 2 * ROWS * WIDTH_IN * WIDTH_OUT
    assert table["flops", "primal", "matmul"].sum() == 2 * layer
    # The second weight's gradient needs the dropped hidden activation, so the
    # backward reruns the first layer, then takes both weights' gradients and
    # the hidden one (the input needs none): four layers' worth, as torch runs.
    assert table["flops", "adjoint", "matmul"].sum() == 4 * layer
    assert table.params == table.params_active == 2 * WIDTH_IN * WIDTH_OUT


def test_an_enclosing_dispatch_mode_does_not_change_the_count() -> None:
    config = Linear.Config(WIDTH_IN, WIDTH_OUT)
    x = torch.randn(ROWS, WIDTH_IN)
    with host_agnostic_numerics():
        inside = cost(config, x)
    assert inside == cost(config, x)


def test_a_formula_rejects_sizes_it_was_not_asked_for() -> None:
    formula = cost(
        _Doubler.Config(),
        torch.randn(ROWS, WIDTH_IN),
        dynamic={"rows": (0, 0)},
    )
    with pytest.raises(TypeError, match="rows"):
        formula(columns=2)


@torch.library.custom_op("priml_cost_test::scaled_copy", mutates_args=())
def _scaled_copy(x: Tensor) -> Tensor:
    return x * 3


@_scaled_copy.register_fake
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)


@register_flop_formula(torch.ops.priml_cost_test.scaled_copy)
def _(x_shape: torch.Size, *args: object, **kwargs: object) -> int:
    del args, kwargs
    return 5 * math.prod(x_shape)


@torch.library.custom_op("priml_cost_test::tripled", mutates_args=())
def _tripled(x: Tensor) -> Tensor:
    return x * 3


@_tripled.register_fake
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)


class _Tripled(nn.Module):
    class Config(Fig["_Tripled"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return _tripled(x)


class _Opaque(nn.Module):
    class Config(Fig["_Opaque"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    @override
    def forward(self, x: Tensor) -> Tensor:
        return _scaled_copy(x)


class _Positives(nn.Module):
    """Scales the positive entries: how many is known only from the values."""

    class Config(Fig["_Positives"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x[x > 0] * self.scale


def test_a_value_dependent_model_is_counted_on_its_real_run() -> None:
    x = torch.tensor([[1.0, -1.0, 2.0], [-3.0, 4.0, 5.0]])
    table = cost(_Positives.Config(), x)
    # ``x > 0`` compares all six entries; the scale multiplies the four kept.
    assert table["flops", "primal", "elementwise"].sum() == 6 + 4
    formula = cost(_Positives.Config(), x, dynamic={"rows": (0, 0)})
    assert formula(rows=2) == table
    with pytest.raises(ValueError, match="depends on the inputs' values"):
        formula(rows=3)


class _Unused(nn.Module):
    """Owns two tables and reads one."""

    class Config(Fig["_Unused"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.used = nn.Parameter(torch.ones(WIDTH_IN))
        self.unused = nn.Parameter(torch.ones(WIDTH_OUT))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x * self.used.t()


class _PositivesPastThree(nn.Module):
    """Scales every entry, and from four rows on only the positive ones."""

    class Config(Fig["_PositivesPastThree"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return (x[x > 0] if x.shape[0] > 3 else x) * self.scale


def test_a_formula_refuses_a_retrace_that_turns_value_dependent() -> None:
    formula = cost(
        _PositivesPastThree.Config(),
        torch.randn(ROWS, WIDTH_IN),
        dynamic={"rows": (0, 0)},
    )
    assert formula(rows=3) == cost(
        _PositivesPastThree.Config(),
        torch.randn(3, WIDTH_IN),
    )
    with pytest.raises(ValueError, match="depends on the inputs' values"):
        formula(rows=5)


class _Ranks(nn.Module):
    """Scales by an integer rank computed from the input's signs."""

    class Config(Fig["_Ranks"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x * ((x > 0).long() + 1) * self.scale


def test_integer_only_ops_move_bytes_but_count_no_flops() -> None:
    table = cost(_Ranks.Config(), torch.randn(ROWS, WIDTH_IN))
    elements = ROWS * WIDTH_IN
    # ``long()`` is a copy that writes the ranks; ``+ 1`` reads and writes
    # them, and the multiply by ``x`` reads them once more.
    assert table["bytes", "primal", "copy", I64] == 8 * elements
    assert table["bytes", "primal", "elementwise", I64] == 8 * (2 * elements + elements)
    assert table["flops", "primal", "elementwise", I64] == 0


def test_params_active_counts_only_the_parameters_the_forward_reads() -> None:
    table = cost(_Unused.Config(), torch.randn(ROWS, WIDTH_IN))
    assert table.params == WIDTH_IN + WIDTH_OUT
    assert table.params_active == WIDTH_IN


def test_a_custom_op_with_a_registered_flop_formula_counts_as_matmul() -> None:
    table = cost(_Opaque.Config(), torch.randn(ROWS, WIDTH_IN))
    assert table["flops", "primal", "matmul"].sum() == 5 * ROWS * WIDTH_IN
    assert table["bytes", "primal", "matmul"].sum() == 4 * 2 * ROWS * WIDTH_IN


def _tripled_by_adding(x: Tensor) -> Tensor:
    return x + x + x


def _tripled_by_adding_a_zero(x: Tensor) -> Tensor:
    return x + x + x + x * 0


def _elementwise_flops(inputs: Tensor) -> int:
    return cost(_Tripled.Config(), inputs)["flops", "primal", "elementwise"].sum()


def test_a_custom_op_with_a_registered_reference_costs_what_the_reference_traces() -> (
    None
):
    inputs = torch.randn(ROWS, WIDTH_IN)
    assert _elementwise_flops(inputs) == ROWS * WIDTH_IN
    unregister = register_reference("priml_cost_test::tripled", _tripled_by_adding)
    try:
        assert _elementwise_flops(inputs) == 2 * ROWS * WIDTH_IN
    finally:
        unregister()
    assert _elementwise_flops(inputs) == ROWS * WIDTH_IN


def test_unregistering_a_reference_restores_the_one_it_replaced() -> None:
    inputs = torch.randn(ROWS, WIDTH_IN)
    op = "priml_cost_test::tripled"
    unregister_first = register_reference(op, _tripled_by_adding)
    try:
        register_reference(op, _tripled_by_adding_a_zero)()
        assert _elementwise_flops(inputs) == 2 * ROWS * WIDTH_IN
    finally:
        unregister_first()


# -- placement -----------------------------------------------------------------


class _HostOffset(nn.Module):
    """Adds an offset it makes on the host, whatever device its input is on."""

    class Config(Fig["_HostOffset"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale + torch.zeros(WIDTH_IN)


def test_a_tensor_the_forward_leaves_on_the_host_fails_naming_the_line() -> None:
    with pytest.raises(MixedDeviceError) as caught:
        cost(_HostOffset.Config(), torch.randn(ROWS, WIDTH_IN))

    code = _HostOffset.forward.__code__
    assert str(caught.value).startswith(
        "_HostOffset mixes devices in aten::add.Tensor at "
        f"{code.co_filename}:{code.co_firstlineno + 2} in _HostOffset.forward: ",
    )


class _HostGradient(torch.autograd.Function):
    """Doubles its input; its gradient is made on the host."""

    @staticmethod
    @override
    def forward(ctx: torch.autograd.function.FunctionCtx, x: Tensor) -> Tensor:
        del ctx
        return x * 2

    @staticmethod
    @override
    def backward(ctx: torch.autograd.function.FunctionCtx, *grads: Tensor) -> Tensor:
        del ctx
        return grads[0] * torch.full((WIDTH_IN,), 2.0)


class _Doubled(nn.Module):
    class Config(Fig["_Doubled"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))

    @override
    def forward(self, x: Tensor) -> Tensor:
        return _HostGradient.apply(x * self.scale)


def test_a_tensor_the_backward_leaves_on_the_host_fails_naming_the_line() -> None:
    with pytest.raises(MixedDeviceError) as caught:
        cost(_Doubled.Config(), torch.randn(ROWS, WIDTH_IN))

    code = _HostGradient.backward.__code__
    assert str(caught.value).startswith(
        "_Doubled mixes devices in aten::mul.Tensor at "
        f"{code.co_filename}:{code.co_firstlineno + 4} in _HostGradient.backward: ",
    )


class _Constants(nn.Module):
    """Scales by a host scalar and offsets by a constant made on the input's device."""

    class Config(Fig["_Constants"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))

    @override
    def forward(self, x: Tensor) -> Tensor:
        offset = torch.tensor([1.0, 2.0, 3.0], device=x.device) * self.scale
        return x * torch.tensor(2.0) + offset


def test_constants_a_real_accelerator_accepts_pass() -> None:
    table = cost(_Constants.Config(), torch.randn(ROWS, WIDTH_IN))
    elements = ROWS * WIDTH_IN
    assert table["flops", "primal", "elementwise"].sum() == WIDTH_IN + 2 * elements


class _Rebuilt(nn.Module):
    """Holds a plain tensor that moving the module rebuilds, as a rotary table is."""

    class Config(Fig["_Rebuilt"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))
        self.table = torch.arange(float(WIDTH_IN))

    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse)
        self.table = torch.arange(float(WIDTH_IN), device=self.scale.device)
        return self

    @override
    def forward(self, x: Tensor) -> Tensor:
        return x * self.scale + self.table


def test_state_a_module_rebuilds_when_moved_is_on_the_inputs_device() -> None:
    table = cost(_Rebuilt.Config(), torch.randn(ROWS, WIDTH_IN))
    assert table["flops", "primal", "elementwise"].sum() == 2 * ROWS * WIDTH_IN


class _Projections(nn.Module):
    """Two projections sharing one weight."""

    class Config(Fig["_Projections"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.first = nn.Linear(WIDTH_IN, WIDTH_IN, bias=False)
        self.second = nn.Linear(WIDTH_IN, WIDTH_IN, bias=False)
        self.second.weight = self.first.weight

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.second(self.first(x))


def test_a_shared_weight_stays_shared() -> None:
    table = cost(_Projections.Config(), torch.randn(ROWS, WIDTH_IN))
    assert table.params == table.params_active == WIDTH_IN * WIDTH_IN


class _Paired(nn.Module):
    """Squares one input passed twice; multiplies two distinct ones by a third."""

    class Config(Fig["_Paired"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    @override
    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        return x * x if x is y else x * y * 3


def test_an_input_passed_twice_stays_one_tensor() -> None:
    x = torch.randn(ROWS, WIDTH_IN)
    table = cost(_Paired.Config(), x, x)
    assert table["flops", "primal", "elementwise"].sum() == ROWS * WIDTH_IN


@dataclass(kw_only=True, slots=True)
class _Held:
    offset: Tensor
    count: int


class _HeldOffset(nn.Module):
    """Adds an offset held in a dataclass, as a cache holds its keys."""

    class Config(Fig["_HeldOffset"]):
        pass

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()
        self.scale = nn.Parameter(torch.ones(WIDTH_IN))

    @override
    def forward(self, x: Tensor, *, held: _Held) -> Tensor:
        return x * self.scale + held.offset * held.count


def test_a_tensor_inside_a_dataclass_is_moved_with_the_inputs() -> None:
    held = _Held(offset=torch.zeros(WIDTH_IN), count=2)
    table = cost(
        _HeldOffset.Config(),
        torch.randn(ROWS, WIDTH_IN),
        keywords={"held": held},
    )
    assert (
        table["flops", "primal", "elementwise"].sum() == WIDTH_IN + 2 * ROWS * WIDTH_IN
    )
    assert held.offset.device == torch.device("cpu")


def _mix() -> None:
    with FakeTensorMode():
        _ = torch.ones(3, device="cpu:1") + torch.ones(3)


def _checked_kernel() -> None:
    with FakeTensorMode():
        _ = functional.scaled_dot_product_attention(
            torch.ones(4, 3, device="cpu:1"),
            torch.ones(4, 3),
            torch.ones(4, 3),
        )


def test_a_fake_device_mix_names_the_operation_and_the_line() -> None:
    with pytest.raises(MixedDeviceError) as caught, mixed_devices("a sum", skip=()):
        _mix()

    code = _mix.__code__
    assert str(caught.value).startswith(
        f"a sum mixes devices in aten::add.Tensor at {code.co_filename}:"
        f"{code.co_firstlineno + 2} in _mix: ",
    )
    assert isinstance(caught.value.__cause__, FakeTensorDeviceMismatchError)


def test_a_kernels_own_device_check_is_a_mix_too() -> None:
    with pytest.raises(MixedDeviceError) as caught, mixed_devices("a product", skip=()):
        _checked_kernel()

    code = _checked_kernel.__code__
    assert str(caught.value).startswith(
        f"a product mixes devices at {code.co_filename}:{code.co_firstlineno + 2} "
        "in _checked_kernel: ",
    )
    assert type(caught.value.__cause__) is RuntimeError


def test_any_other_error_passes_unchanged() -> None:
    refusal = RuntimeError("No product is defined here.")
    with pytest.raises(RuntimeError) as caught, mixed_devices("a product", skip=()):
        raise refusal

    assert caught.value is refusal


def test_location_names_the_innermost_frame_outside_torch_and_the_harness() -> None:
    with pytest.raises(FakeTensorDeviceMismatchError) as caught:
        _mix()

    code = _mix.__code__
    assert location(caught.value, skip=()) == (
        f"{code.co_filename}:{code.co_firstlineno + 2} in _mix"
    )


# -- optimizer step ------------------------------------------------------------


WEIGHTS: Final = WIDTH_IN * WIDTH_OUT


def test_an_optimizer_step_is_counted_in_its_own_phase() -> None:
    config = Linear.Config(WIDTH_IN, WIDTH_OUT)
    x = torch.randn(ROWS, WIDTH_IN)
    plain = cost(config, x)
    stepped = cost(config, x, optimizer=PartialConfig(torch.optim.SGD, lr=0.5))
    # SGD writes ``w - lr * g``: one fused product-sum per weight, reading the
    # weight and its gradient and writing the weight.
    assert stepped["flops", "step", "elementwise", F32] == WEIGHTS
    assert stepped["bytes", "step"].sum() == 4 * 3 * WEIGHTS
    assert stepped.only("primal") + stepped.only("adjoint") == Cost(cells=plain.cells)
    assert plain.only("step") == Cost()


def test_the_counted_step_excludes_the_first_steps_state_initialization() -> None:
    stepped = cost(
        Linear.Config(WIDTH_IN, WIDTH_OUT),
        torch.randn(ROWS, WIDTH_IN),
        optimizer=PartialConfig(torch.optim.AdamW),
    )
    assert stepped["flops", "step"].sum() > 0
    # The first step makes AdamW's moments with ``zeros_like``; a later one
    # only updates them.
    assert stepped["bytes", "step", "copy"].sum() == 0


def test_a_module_routing_builder_is_handed_the_module() -> None:
    composite = CompositeOptimizer.Config()
    composite.optimizers = [PartialConfig(torch.optim.SGD, lr=0.5)]
    stepped = cost(
        Linear.Config(WIDTH_IN, WIDTH_OUT),
        torch.randn(ROWS, WIDTH_IN),
        optimizer=composite,
    )
    assert stepped["flops", "step", "elementwise", F32] == WEIGHTS


# -- memory --------------------------------------------------------------------


def test_memory_breaks_the_peak_down_by_what_holds_it() -> None:
    table = cost(
        Linear.Config(WIDTH_IN, WIDTH_OUT),
        torch.randn(ROWS, WIDTH_IN),
        optimizer=PartialConfig(torch.optim.AdamW),
        memory=True,
    )
    # The peak is inside AdamW's step, where every gradient is live.
    assert table.memory["parameter"] == table.memory["gradient"] == 4 * WEIGHTS
    # Two moments per weight, and the two weight-sized temporaries of
    # ``sqrt(v) / c`` live at once inside the step, which MemTracker files under
    # the optimizer. The step counter lives on the host, which is not counted.
    assert table.memory["optimizer"] == 4 * 4 * WEIGHTS
    assert table.memory["input"] == 4 * ROWS * WIDTH_IN
    assert set(table.memory) <= set(MEMORY)


def test_memory_is_only_traced_when_asked_for() -> None:
    assert (
        cost(Linear.Config(WIDTH_IN, WIDTH_OUT), torch.randn(ROWS, WIDTH_IN)).memory
        == {}
    )


def test_memory_needs_concrete_sizes() -> None:
    with pytest.raises(ValueError, match="memory") as caught:
        cost(
            Linear.Config(WIDTH_IN, WIDTH_OUT),
            torch.randn(ROWS, WIDTH_IN),
            memory=True,
            dynamic={"rows": (0, 0)},
        )
    assert str(caught.value) == "memory is traced at concrete sizes; omit dynamic."


def test_memory_adds_what_both_hold_and_keeps_the_larger_temporary() -> None:
    a = Cost(memory={"parameter": 2, "activation": 3, "temporary": 5})
    b = Cost(memory={"parameter": 7, "temporary": 4})
    assert (a + b).memory == {"parameter": 9, "activation": 3, "temporary": 5}


def test_tile_scales_owned_memory_by_copies_and_activations_by_repetitions() -> None:
    held = Cost(
        memory={
            "parameter": 2,
            "buffer": 1,
            "gradient": 2,
            "optimizer": 4,
            "activation": 3,
            "input": 5,
            "temporary": 7,
        },
    )
    assert held.tile(3, copies=2).memory == {
        "parameter": 4,
        "buffer": 2,
        "gradient": 4,
        "optimizer": 8,
        "activation": 9,
        "input": 15,
        "temporary": 7,
    }
    assert held.tile(0, copies=0).memory == {}


def test_cost_rejects_an_unknown_or_negative_memory_category() -> None:
    with pytest.raises(KeyError, match="'weights' is not a memory category"):
        Cost(memory={"weights": 1})
    with pytest.raises(ValueError, match="memory must be nonnegative"):
        Cost(memory={"parameter": -1})


def test_memory_takes_part_in_equality_and_hash() -> None:
    assert Cost(memory={"parameter": 1}) != Cost()
    assert hash(Cost(memory={"parameter": 1})) != hash(Cost())
    assert Cost(memory={"parameter": 0}) == Cost()


def test_repr_appends_the_memory_table() -> None:
    lines = repr(Cost(memory={"activation": 3_000, "parameter": 2_000})).splitlines()
    assert lines[1:] == [
        "(empty)",
        "           memory",
        "parameter      2K",
        "activation     3K",
        "total          5K",
    ]


def test_peak_lists_each_devices_capacity_and_link() -> None:
    h100 = peak()["h100"]
    assert h100[BF, "capacity", "matmul"] == 80 * 2**30
    assert h100[I64, "capacity", "all_reduce"] == 80 * 2**30
    assert h100[BF, "bytes", "all_reduce"] == 450e9
    assert h100[BF, "flops", "all_gather"] == 0
    assert peak()["rtx5090", F32, "bytes", "reduce_scatter"] == 64e9
    assert peak()["rtx5090", F32, "capacity", "sort"] == 32 * 2**30


def test_occupancy_is_the_peak_over_each_devices_capacity() -> None:
    report = occupancy(Cost(memory={"parameter": 2**30, "activation": 2**30}))
    assert report.axes == ("device", "measure")
    assert report.cells[("rtx5090", "memory")] == 2 * 2**30
    assert report.cells[("rtx5090", "capacity")] == 32 * 2**30
    assert report.cells[("rtx5090", "occupancy")] == 1 / 16
    assert report.cells[("rtx5050", "occupancy")] == 1 / 4
    assert not any(line.startswith("total") for line in repr(report).splitlines())


# -- communication -------------------------------------------------------------


@pytest.mark.parametrize(
    ("collective", "size", "ranks", "sent"),
    [
        ("all_reduce", 12, 4, 18),
        ("all_gather", 12, 4, 9),
        ("reduce_scatter", 5, 4, 4),
        ("all_reduce", 12, 1, 0),
    ],
)
def test_ring_bytes_are_what_each_rank_sends(
    collective: Collective,
    size: int,
    ranks: int,
    sent: int,
) -> None:
    assert ring_bytes(collective, size, ranks=ranks) == sent


class _Halves(NoParallel):
    """Gathers every weight once and keeps half of each rank's parameters."""

    class Config(Makes["_Halves"], NoParallel.Config):
        pass

    @override
    @classmethod
    def collectives(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
    ) -> Cost:
        """All-gather the weights' bytes over the ``dp`` ranks."""
        del config
        held = sum(nbytes(p.numel(), p.dtype) for p in module.parameters())
        return Cost(
            cells={
                ("bytes", "primal", "all_gather", F32): ring_bytes(
                    "all_gather",
                    held,
                    ranks=mesh["dp"],
                ),
            },
        )

    @override
    @classmethod
    def rank_memory(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        module: nn.Module,
        mesh: Mapping[str, int],
        memory: Mapping[str, int],
    ) -> dict[str, int]:
        """Halve the parameters."""
        del config, module, mesh
        return {**memory, "parameter": memory["parameter"] // 2}

    @override
    @classmethod
    def shards(
        cls,
        config: Makeable[ParallelStrategyProtocol],
        mesh: Mapping[str, int],
    ) -> int:
        """Split each parameter in two."""
        del config, mesh
        return 2


def test_a_strategy_adds_its_collectives_and_its_per_rank_memory() -> None:
    table = cost(
        Linear.Config(WIDTH_IN, WIDTH_OUT),
        torch.randn(ROWS, WIDTH_IN),
        optimizer=PartialConfig(torch.optim.SGD, lr=0.5),
        memory=True,
        parallelism=_Halves.Config(),
        mesh={"dp": 4},
    )
    assert table["bytes", "primal", "all_gather", F32] == 3 * 4 * WEIGHTS // 4
    assert table.memory["parameter"] == 4 * WEIGHTS // 2
    # Each rank steps the half of every parameter it owns.
    assert table["flops", "step", "elementwise", F32] == WEIGHTS // 2


def test_a_strategy_without_a_communication_model_is_refused() -> None:
    with pytest.raises(TypeError, match="ManualDataParallel") as caught:
        cost(
            Linear.Config(WIDTH_IN, WIDTH_OUT),
            torch.randn(ROWS, WIDTH_IN),
            parallelism=ManualDataParallel.Config(),
            mesh={"dp": 4},
        )
    assert str(caught.value) == (
        "ManualDataParallel has no collectives, rank_memory and shards; cost cannot "
        "place it."
    )


def test_a_strategy_needs_a_mesh() -> None:
    with pytest.raises(ValueError, match="mesh") as caught:
        cost(
            Linear.Config(WIDTH_IN, WIDTH_OUT),
            torch.randn(ROWS, WIDTH_IN),
            parallelism=_Halves.Config(),
        )
    assert str(caught.value) == "parallelism needs mesh, its dimension sizes."


def test_duration_is_each_cells_roofline_seconds() -> None:
    table = Cost(
        cells={
            ("flops", "primal", "matmul", BF): 989_000_000_000_000,
            ("bytes", "primal", "matmul", BF): 1,
            ("bytes", "adjoint", "all_reduce", F32): 900_000_000_000,
            ("bytes", "primal", "copy", F32): 6_700_000_000_000,
            ("flops", "primal", "matmul", I64): 1,
            ("flops", "primal", "elementwise", F32): 67_000_000_000_000,
            ("bytes", "primal", "elementwise", F32): 10_050_000_000_000,
            ("bytes", "primal", "selection", torch.complex64): 1,
        },
    )
    seconds = duration(table, device="h100")
    assert seconds.axes == ("phase", "kernel", "dtype")
    assert seconds["primal", "matmul", BF] == 1.0
    assert seconds["adjoint", "all_reduce", F32] == 2.0
    assert seconds["primal", "copy", F32] == pytest.approx(2.0)
    # One second of compute, three of traffic: the slower bound wins.
    assert seconds["primal", "elementwise", F32] == pytest.approx(3.0)
    # No ceiling for the work or for the traffic.
    assert seconds["primal", "matmul", I64] == math.inf
    assert seconds["primal", "selection", torch.complex64] == math.inf
    assert duration(table, device=peak()["h100"]) == seconds
    assert duration(Cost()[BF], device="h100").axes == ("phase", "kernel")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
