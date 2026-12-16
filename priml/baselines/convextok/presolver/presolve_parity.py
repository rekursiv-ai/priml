"""Check how Numba specializes ``presolve``'s compiled kernels; run explicitly with pytest.

A cold cache compiles the state builder in about 8 s, so the compiled check runs
here, by hand, with ``pytest -m '' -n 0`` and this file. It records the compiled
signature; ``presolve_test`` checks eagerly that both index widths type as it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest
import torch

from priml.baselines.convextok.presolver.core import _new_core
from priml.baselines.convextok.presolver.numba_api import (
    Dispatcher,
    get_num_threads,
    set_num_threads,
)
from priml.baselines.convextok.presolver.presolve import new_state
from priml.baselines.convextok.presolver.presolve_test import (
    rendered_signature,
    small_program,
    wide_indices,
)
from priml.testing.golden import assert_text_golden


if TYPE_CHECKING:
    from collections.abc import Iterator


_CPU: Final = torch.device("cpu")


@pytest.fixture
def two_numba_threads() -> Iterator[None]:
    """Run the parallel kernels on two threads, leaving torch's thread count alone.

    Numba sizes its pool to every core, and on these few-row programs the
    parallel kernels then spend their time synchronizing threads. Two still run
    each ``prange`` concurrently.

    Yields:
      None: The block runs on two Numba threads.

    """
    # Read first: launching Numba's OpenMP pool, which ``get_num_threads`` does,
    # raises the process's OpenMP thread count to every core, and torch reads
    # that count as its own. Unrestored, every later test in the worker ran
    # torch on 128 threads (measured: a 0.6 s CPU rollout test took 42 s).
    torch_threads = torch.get_num_threads()
    numba_threads = get_num_threads()
    set_num_threads(min(2, numba_threads))
    yield
    set_num_threads(numba_threads)
    torch.set_num_threads(torch_threads)


@pytest.mark.parametrize("kernels", ["compiled"], indirect=True)
@pytest.mark.usefixtures("two_numba_threads")
def test_index_dtypes_share_one_kernel_specialization(regenerate_golden: bool) -> None:
    """Build states from 32- and 64-bit indices; the state builder compiles once.

    Its one signature is recorded as ``presolve_test``'s text golden;
    ``--regenerate-golden`` records it anew.

    Args:
      regenerate_golden: Rewrite the signature golden instead of asserting it.

    """
    # A second specialization of a cached kernel can segfault a later process.
    # ``new_state`` fixes every kernel argument's dtype, so building a small state
    # compiles only what the check reads, not the whole presolve.
    program = small_program()
    new_state(program, _CPU)
    new_state(wide_indices(program), _CPU)
    # ``new_core`` is the Python entry that registers the struct proxies first;
    # the compiled kernel behind it is ``_new_core``.
    kernel = _new_core
    if not isinstance(kernel, Dispatcher):
        raise TypeError(f"Expected the compiled state builder, got {kernel!r}.")
    if len(kernel.signatures) != 1:
        raise ValueError(f"Expected one specialization, got {kernel.signatures}.")
    assert_text_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="new_core_signature",
        rendered=rendered_signature(kernel.signatures[0]),
    )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
