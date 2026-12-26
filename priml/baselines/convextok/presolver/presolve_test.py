"""``presolve`` must sequence PSLP 0.0.8's main loop over the ``core`` kernels.

That the reduced program, its offset and the postsolved primal match PSLP's own
bit for bit is ``core_test``'s golden suite; this file tests the wiring around
it -- state construction, phase order, sort devices, postsolve validation, the
32-bit guard -- with the kernels run as Python (``conftest.py``'s ``kernels``).
How Numba specializes the compiled kernels is ``presolve_parity.py``'s, by hand.
"""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import partial
from typing import Final, cast

from numpy.typing import NDArray

import numpy as np
import pytest
import torch

from priml.baselines.convextok.presolver import bulk, core
from priml.baselines.convextok.presolver.custom_typings import IBuf
from priml.baselines.convextok.presolver.numba_api import typeof
from priml.baselines.convextok.presolver.presolve import (
    _fast,
    _kernel_array,
    _positions_overflow,
    _trivial,
    new_state,
    presolve,
    presolve_steps,
)
from priml.baselines.convextok.program import LinearProgram
from priml.baselines.convextok.testing import (
    TESTDATA,
    fixture_program,
    input_program,
    npz,
)
from priml.testing.golden import assert_text_golden


_CPU: Final = torch.device("cpu")


def test_index_dtypes_hand_the_kernel_its_recorded_compiled_signature(
    monkeypatch: pytest.MonkeyPatch,
    regenerate_golden: bool,
) -> None:
    # A second specialization of a cached kernel can segfault a later process.
    # Numba specializes by its arguments' types, so both index widths must type
    # as the one signature ``presolve_parity.py`` recorded from the compiled
    # kernel into ``testdata/new_core_signature.txt``, one argument per line.
    signatures: list[str] = []
    build = core._new_core

    def record_types(
        csr: tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]],
        n_cols: int,
        sides: tuple[NDArray[np.float64], NDArray[np.float64]],
        bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
        objective: NDArray[np.float64],
    ) -> core.Core:
        arguments = (csr, n_cols, sides, bounds, objective)
        signatures.append(rendered_signature(map(typeof, arguments)))
        return build(*arguments)

    monkeypatch.setattr(core, "_new_core", record_types)
    program = small_program()
    new_state(program, _CPU)
    new_state(wide_indices(program), _CPU)
    assert len(signatures) == 2
    for signature in signatures:
        assert_text_golden(
            regenerate=regenerate_golden,
            test_file=__file__,
            name="new_core_signature",
            rendered=signature,
        )


def test_index_dtypes_reduce_to_the_same_program() -> None:
    # A 69-entry fuzz program that presolve cuts to 40; keep a nonempty output.
    with npz(TESTDATA / "presolve_fuzz" / "general_01278.npz") as golden:
        wide = input_program(golden)
    narrow = replace(
        wide,
        crow_indices=wide.crow_indices.int(),
        col_indices=wide.col_indices.int(),
    )
    narrow_result = presolve(narrow, _CPU)
    wide_result = presolve(wide, _CPU)
    assert torch.equal(narrow_result.program.values, wide_result.program.values)


def test_snapshot_names_the_reduced_program() -> None:
    presolved = presolve(fixture_program(), _CPU)
    values = core.snapshot(presolved.state)
    fields = dict(zip(core.SNAPSHOT_FIELDS, values, strict=True))
    reduced = presolved.program
    assert (fields["m"], fields["n"]) == (reduced.num_rows, reduced.num_columns)
    # Compaction leaves the arrays their full size; the live entries lead.
    for field, tensor in (
        (fields["A_x"], reduced.values),
        (fields["A_i"], reduced.col_indices),
        (fields["lhs"], reduced.row_lower),
        (fields["rhs"], reduced.row_upper),
        (fields["c"], reduced.objective),
        (fields["lb"], reduced.lower),
        (fields["ub"], reduced.upper),
    ):
        live = cast(np.ndarray, field)[: len(tensor)]
        assert np.array_equal(live, tensor.numpy())
    rows, columns = reduced.num_rows, reduced.num_columns
    assert len(reduced.row_lower) == len(reduced.row_upper) == rows
    assert len(reduced.lower) == len(reduced.upper) == columns


def test_a_program_presolve_solves_keeps_its_objective_as_the_offset() -> None:
    program = LinearProgram(
        crow_indices=torch.tensor([0, 1, 2]),
        col_indices=torch.tensor([0, 1]),
        values=torch.tensor([2.0, 4.0], dtype=torch.float64),
        num_columns=2,
        row_lower=torch.tensor([4.0, 12.0], dtype=torch.float64),
        row_upper=torch.tensor([4.0, 12.0], dtype=torch.float64),
        objective=torch.tensor([5.0, 7.0], dtype=torch.float64),
        lower=torch.zeros(2, dtype=torch.float64),
        upper=torch.full((2,), 9.0, dtype=torch.float64),
        objective_offset=0.5,
    )
    presolved = presolve(program, _CPU)
    assert presolved.program.num_columns == 0
    assert presolved.program.objective_offset == 0.5 + 5 * 2 + 7 * 3
    solution = presolved.postsolve(torch.zeros(0, dtype=torch.float64))
    assert solution.tolist() == [2.0, 3.0]


def test_postsolve_rejects_a_point_of_the_wrong_size() -> None:
    presolved = presolve(fixture_program(), _CPU)
    wrong = torch.zeros(presolved.program.num_columns + 1, dtype=torch.float64)
    with pytest.raises(ValueError, match="reduced columns"):
        presolved.postsolve(wrong)


def test_postsolve_converts_the_primal_to_float64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    presolved = presolve(fixture_program(), _CPU)
    seen_dtypes: list[np.dtype[np.float64]] = []
    postsolve_primal = core.postsolve_primal

    def record_dtype(
        state: core.Core,
        primal: NDArray[np.float64],
        num_columns: int,
    ) -> NDArray[np.float64]:
        seen_dtypes.append(primal.dtype)
        return postsolve_primal(state, primal, num_columns)

    monkeypatch.setattr(core, "postsolve_primal", record_dtype)
    result = presolved.postsolve(
        torch.zeros(presolved.program.num_columns, dtype=torch.float32),
    )
    assert seen_dtypes == [np.dtype(np.float64)]
    assert result.dtype == torch.float64


def test_kernel_arrays_have_requested_dtype_and_contiguous_layout() -> None:
    tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64).T
    result = _kernel_array(tensor, torch.int32)
    assert result.dtype == np.dtype(np.int32)
    assert result.flags.c_contiguous
    assert np.array_equal(result, np.array([[1, 3], [2, 4]], dtype=np.int32))


def test_new_state_converts_all_kernel_arrays_to_fixed_dtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    program = fixture_program()
    mistyped = replace(
        program,
        values=program.values.float(),
        col_indices=program.col_indices.long(),
        crow_indices=program.crow_indices.long(),
        row_lower=program.row_lower.float(),
        row_upper=program.row_upper.float(),
        objective=program.objective.float(),
        lower=program.lower.float(),
        upper=program.upper.float(),
    )
    observed_dtypes: list[tuple[object, ...]] = []
    new_core = core.new_core

    def record_new_core(
        csr: tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]],
        n_cols: int,
        sides: tuple[NDArray[np.float64], NDArray[np.float64]],
        bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
        objective: NDArray[np.float64],
    ) -> core.Core:
        observed_dtypes.append(
            tuple(array.dtype for array in (*csr, *sides, *bounds, objective)),
        )
        return new_core(csr, n_cols, sides, bounds, objective)

    monkeypatch.setattr(core, "new_core", record_new_core)
    state = new_state(mistyped, _CPU)
    assert observed_dtypes == [
        (
            np.dtype(np.float64),
            np.dtype(np.int32),
            np.dtype(np.int32),
            np.dtype(np.float64),
            np.dtype(np.float64),
            np.dtype(np.float64),
            np.dtype(np.float64),
            np.dtype(np.float64),
        ),
    ]
    fields = dict(zip(core.SNAPSHOT_FIELDS, core.snapshot(state), strict=True))
    for name in ("A_x", "lhs", "rhs", "lb", "ub", "c"):
        assert np.asarray(fields[name]).dtype == np.dtype(np.float64), name
    for name in ("A_i", "A_start", "A_end"):
        assert np.asarray(fields[name]).dtype == np.dtype(np.int32), name


def test_position_overflow_check_includes_exact_largest_valid_size() -> None:
    assert not _positions_overflow(1, 536_870_911, 1)
    assert _positions_overflow(1, 536_870_911, 2)


@pytest.mark.parametrize(
    ("left", "phases"),
    [
        ([950, 949, 949, 949], ["fast", "medium", "fast", "medium"]),
        ([1000, 950], ["fast", "medium"]),
        (
            [900, 800, 800, 800, 800, 800],
            ["fast", "fast", "fast", "medium", "fast", "medium"],
        ),
    ],
    ids=["5%-ends-fast", "5%-ends-the-cycle", "over-5%-repeats-fast"],
)
def test_phases_alternate_until_a_medium_cycle_removes_at_most_5_percent(
    monkeypatch: pytest.MonkeyPatch,
    left: list[int],
    phases: list[str],
) -> None:
    def nonzeros(state: core.Core) -> int:
        del state
        return counts[-1]

    def no_hashes(state: core.Core, columns: bool) -> tuple[()]:
        del state, columns
        return ()

    state = new_state(small_program(), _CPU)
    counts, played = [1000], list[str]()
    end_phase = partial(_end_phase, played=played, counts=counts, left=iter(left))
    _stub_trivial_core(monkeypatch, events=[])
    monkeypatch.setattr(core, "remove_ston_cols", partial(end_phase, name="fast"))
    monkeypatch.setattr(core, "check_activities", partial(end_phase, name="medium"))
    monkeypatch.setattr(core, "nnz", nonzeros)
    monkeypatch.setattr(core, "parallel_hashes", no_hashes)
    for module, name in (
        (core, "dton_pending"),
        (core, "propagate_primal"),
        (core, "remove_parallel_rows"),
        (core, "remove_parallel_cols"),
        (core, "problem_clean"),
        (bulk, "sort_rows"),
    ):
        monkeypatch.setattr(module, name, _nothing)
    for _ in presolve_steps(state, _CPU):
        pass
    assert played == phases


def _end_phase(
    state: core.Core,
    *,
    name: str,
    played: list[str],
    counts: list[int],
    left: Iterator[int],
) -> None:
    """Stand in for a phase's first kernel: note it, and what the phase leaves."""
    del state
    played.append(name)
    counts.append(next(left))


def _nothing(*arguments: object) -> None:
    """Stand in for a kernel that reduces nothing."""
    del arguments


def test_trivial_phase_finishes_after_singleton_rows_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _stub_trivial_core(monkeypatch, events)
    list(_trivial(new_state(fixture_program(), _CPU)))
    assert events == [
        "close_bounds",
        "empty_cols",
        "simple_dual",
        "ston_rows",
        "empty_rows",
        "empty_cols",
    ]


def test_fast_phase_finishes_cleanup_after_doubleton_pass_stalls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    _stub_trivial_core(monkeypatch, events)

    def record_ston_cols(state: core.Core) -> None:
        del state
        events.append("ston_cols")

    def has_doubletons(state: core.Core) -> bool:
        del state
        return True

    monkeypatch.setattr(core, "remove_ston_cols", record_ston_cols)
    monkeypatch.setattr(core, "dton_pending", has_doubletons)

    def doubleton_pass(state: core.Core, max_shift: int) -> int:
        del state
        events.append(f"doubleton:{max_shift}")
        return core.UNCHANGED

    monkeypatch.setattr(core, "remove_dton_eq_rows_pass", doubleton_pass)
    list(_fast(new_state(fixture_program(), _CPU)))
    assert events == [
        "ston_cols",
        "close_bounds",
        "empty_cols",
        "simple_dual",
        "ston_rows",
        "empty_rows",
        "empty_cols",
        "doubleton:10",
        "close_bounds",
        "empty_cols",
        "simple_dual",
        "ston_rows",
        "empty_rows",
        "empty_cols",
    ]


def test_presolve_forwards_the_requested_device_to_every_sort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transpose_devices: list[object] = []
    sort_devices: list[object] = []
    column_flags: list[object] = []
    transpose_slots = bulk.transpose_slots
    sort_rows = bulk.sort_rows
    parallel_hashes = core.parallel_hashes

    def record_transpose_device(
        cols: NDArray[np.int32],
        starts: NDArray[np.int32],
        ends: NDArray[np.int32],
        n_cols: int,
        device: torch.device,
    ) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], int]:
        transpose_devices.append(device)
        return transpose_slots(cols, starts, ends, n_cols, device)

    def record_sort_device(
        active: NDArray[np.int32],
        sparsity: NDArray[np.int32],
        coeff: NDArray[np.int32],
        device: torch.device,
    ) -> NDArray[np.int32]:
        sort_devices.append(device)
        return sort_rows(active, sparsity, coeff, device)

    def record_parallel_hashes(
        state: core.Core,
        columns: bool,
    ) -> tuple[IBuf, IBuf, IBuf]:
        column_flags.append(columns)
        return parallel_hashes(state, columns)

    monkeypatch.setattr(bulk, "transpose_slots", record_transpose_device)
    monkeypatch.setattr(bulk, "sort_rows", record_sort_device)
    monkeypatch.setattr(core, "parallel_hashes", record_parallel_hashes)
    presolve(fixture_program(), _CPU)
    assert transpose_devices == [_CPU]
    assert len(sort_devices) >= 2
    assert all(device == _CPU for device in sort_devices)
    assert set(column_flags) == {False, True}
    assert all(type(columns) is bool for columns in column_flags)


def test_infeasible_program_raises() -> None:
    # One variable in [0, 1] that the only row pins to 2.
    one = torch.ones(1, dtype=torch.float64)
    program = LinearProgram(
        crow_indices=torch.tensor([0, 1], dtype=torch.int64),
        col_indices=torch.tensor([0], dtype=torch.int32),
        values=one,
        num_columns=1,
        row_lower=2 * one,
        row_upper=2 * one,
        objective=one,
        lower=0 * one,
        upper=one,
    )
    with pytest.raises(ValueError, match="infeasible"):
        presolve(program, _CPU)


def test_program_beyond_int32_positions_raises() -> None:
    # Four reserved slots per column overflow an int32 from 2**29 columns on;
    # expanded tensors describe that many without allocating them.
    columns = 2**29
    zeros = torch.zeros(1, dtype=torch.float64).expand(columns)
    empty = torch.zeros(0, dtype=torch.float64)
    program = LinearProgram(
        crow_indices=torch.zeros(1, dtype=torch.int64),
        col_indices=torch.zeros(0, dtype=torch.int32),
        values=empty,
        num_columns=columns,
        row_lower=empty,
        row_upper=empty,
        objective=zeros,
        lower=zeros,
        upper=zeros,
    )
    with pytest.raises(ValueError, match="32-bit"):
        presolve(program, _CPU)


def rendered_signature(types: Iterable[object]) -> str:
    """Return a kernel signature's argument types, one per line."""
    return "\n".join(map(str, types))


def small_program() -> LinearProgram:
    """Return two one-entry rows over three columns, with 32-bit indices."""
    return LinearProgram(
        crow_indices=torch.tensor([0, 1, 2], dtype=torch.int32),
        col_indices=torch.tensor([0, 2], dtype=torch.int32),
        values=torch.ones(2, dtype=torch.float64),
        num_columns=3,
        row_lower=torch.zeros(2, dtype=torch.float64),
        row_upper=torch.zeros(2, dtype=torch.float64),
        objective=torch.zeros(3, dtype=torch.float64),
        lower=torch.zeros(3, dtype=torch.float64),
        upper=torch.ones(3, dtype=torch.float64),
    )


def wide_indices(program: LinearProgram) -> LinearProgram:
    """Return ``program`` with 64-bit row and column indices."""
    return replace(
        program,
        crow_indices=program.crow_indices.long(),
        col_indices=program.col_indices.long(),
    )


def _stub_trivial_core(monkeypatch: pytest.MonkeyPatch, events: list[str]) -> None:
    def record_close_bounds(state: core.Core) -> None:
        del state
        events.append("close_bounds")

    def record_empty_cols(state: core.Core) -> None:
        del state
        events.append("empty_cols")

    def record_simple_dual(state: core.Core) -> None:
        del state
        events.append("simple_dual")

    def stop_ston_rows(state: core.Core) -> int:
        del state
        events.append("ston_rows")
        return core.UNCHANGED

    def record_empty_rows(state: core.Core) -> None:
        del state
        events.append("empty_rows")

    monkeypatch.setattr(core, "remove_variables_with_close_bounds", record_close_bounds)
    monkeypatch.setattr(core, "remove_empty_cols", record_empty_cols)
    monkeypatch.setattr(core, "simple_dual_fix", record_simple_dual)
    monkeypatch.setattr(core, "remove_ston_rows", stop_ston_rows)
    monkeypatch.setattr(core, "remove_empty_rows", record_empty_rows)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
