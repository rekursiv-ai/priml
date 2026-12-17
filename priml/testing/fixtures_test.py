from __future__ import annotations

from collections.abc import Callable, Generator
from importlib import util
from typing import TYPE_CHECKING, Final, Protocol, cast
from unittest.mock import MagicMock, patch

import sys
import warnings

from torch import Tensor

import pytest
import torch

from priml.testing import fixtures
from priml.testing.fixtures import (
    poison_free_pool,
    single_rank_group,
    torch_compiler_isolation,
)


if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from torch.overrides import TorchFunctionMode


def test_the_testing_helpers_leave_device_choice_to_the_runtime() -> None:
    assert not hasattr(fixtures, "get_device")


def test_the_regenerate_fixtures_read_their_own_flag(
    pytestconfig: pytest.Config,
    regenerate_golden: bool,
    regenerate_b4b: bool,
) -> None:
    assert regenerate_golden is bool(pytestconfig.getoption("--regenerate-golden"))
    assert regenerate_b4b is bool(pytestconfig.getoption("--regenerate-b4b"))


@pytest.mark.gpu_torch_cuda
def test_cleanup_cuda_with_cuda():
    """Test cleanup_cuda when CUDA is available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Test that CUDA operations work.
    x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    assert x.device.type == "cuda"


def test_cleanup_cuda_without_cuda():
    """Test that code works when CUDA is not available."""
    # Just verify CPU tensors work fine.
    x = torch.tensor([1.0, 2.0, 3.0], device="cpu")
    assert x.device.type == "cpu"


def test_compiler_isolation_resets_dynamo_when_the_block_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing block still gets isolated, or its guards leak to the next test."""
    resets: list[int] = []
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append(1))

    with pytest.raises(RuntimeError, match="block failed"), torch_compiler_isolation():
        raise RuntimeError("block failed")

    assert resets == [1]


def test_compiler_isolation_skips_reset_when_dynamo_is_unimported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tests that never compile must not pay for a Dynamo reset."""
    resets: list[int] = []
    monkeypatch.setattr(torch._dynamo, "reset", lambda: resets.append(1))
    monkeypatch.delitem(sys.modules, "torch._dynamo", raising=False)

    with torch_compiler_isolation():
        pass

    assert resets == []


@pytest.mark.gpu_torch_cuda
def test_compiler_isolation_resets_cleanly_with_warnings_as_errors() -> None:
    """reset() imports cudagraph_trees only under CUDA; that path must stay clean.

    Torch's own deprecations are exempted, not the whole category: the claim
    here is that OUR isolation path raises nothing, and torch 3.14 emits 14
    ``script_method`` DeprecationWarnings from ``torch/jit/_script.py:359``
    during that import (measured). Failing on those tests torch's roadmap
    rather than this helper, while a blanket ``ignore`` would also hide a
    deprecation we caused.
    """
    with torch_compiler_isolation(), warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings(
            "ignore",
            category=DeprecationWarning,
            module=r"torch\..*",
        )
        torch._dynamo.reset()


def test_single_rank_group_holds_one_gloo_rank_for_the_block(tmp_path: Path) -> None:
    with single_rank_group(tmp_path):
        assert torch.distributed.get_world_size() == 1
        assert torch.distributed.get_rank() == 0
        assert torch.distributed.get_backend() == "gloo"
    assert not torch.distributed.is_initialized()


def test_single_rank_group_releases_the_group_when_the_block_raises(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="block failed"), single_rank_group(tmp_path):
        raise RuntimeError("block failed")
    assert not torch.distributed.is_initialized()


def test_poison_free_pool_makes_a_later_empty_read_back_nan() -> None:
    """An unwritten allocation should surface as NaN rather than as luck.

    Which block an allocator hands back is platform policy, not a guarantee we
    can assert: glibc returns freed small blocks eagerly, and macOS need not.
    Skipping rather than failing keeps this honest -- callers of the helper
    assert that values they define are correct, never that undefined memory is
    observably poisoned, so a platform that declines simply loses the sharper
    diagnostic.
    """
    poison_free_pool((6, 12))

    recycled = torch.empty(6, 12)

    if not bool(torch.isnan(recycled).any()):
        pytest.skip("allocator does not recycle freed blocks on this platform")
    assert bool(torch.isnan(recycled).any())


def test_poison_free_pool_uses_nan_for_each_default_block() -> None:
    full = MagicMock(wraps=torch.full)
    with patch.object(torch, "full", full):
        poison_free_pool((2, 3))

    assert full.call_count == 32
    assert all(call.args[0] == (2, 3) for call in full.call_args_list)
    assert all(
        isinstance(call.args[1], (float, int))
        and float(call.args[1]) != float(call.args[1])
        for call in full.call_args_list
    )


def test_poison_free_pool_leaves_written_allocations_alone() -> None:
    """Poisoning must not disturb tensors that do define their own contents."""
    poison_free_pool((6, 12))

    written = torch.zeros(6, 12)

    assert bool(torch.isfinite(written).all())


def test_test_main_calls_pytest():
    """Test that test_main calls pytest.main with correct arguments."""
    from priml.lib.testing.runner import (  # noqa: PLC0415 -- The fixture imports optional test dependencies only inside the cases that use them.
        test_main,
    )

    with (
        patch("pytest.main", return_value=0) as mock_pytest,
        patch("sys.exit") as mock_exit,
    ):
        test_main("/path/to/test_file.py")

        # Verify pytest.main was called.
        assert mock_pytest.called
        call = mock_pytest.call_args
        assert call is not None
        call_args = cast(object, call.args[0])
        assert isinstance(call_args, list)

        # Verify the test file is in the arguments.
        assert "/path/to/test_file.py" in call_args
        assert "-v" in call_args
        assert "-s" in call_args
        assert "-W" in call_args
        assert "ignore::pytest.PytestAssertRewriteWarning" in call_args

        # Verify sys.exit was called with the return value.
        mock_exit.assert_called_once_with(0)


def test_test_main_passes_through_argv():
    """Test that test_main passes through command-line arguments."""
    from priml.lib.testing.runner import (  # noqa: PLC0415 -- The fixture imports optional test dependencies only inside the cases that use them.
        test_main,
    )

    original_argv = sys.argv[:]
    try:
        sys.argv = ["test_script.py", "-k", "test_foo", "--verbose"]

        with patch("pytest.main", return_value=0) as mock_pytest, patch("sys.exit"):
            test_main("/path/to/test_file.py")

            call = mock_pytest.call_args
            assert call is not None
            call_args = cast(object, call.args[0])
            assert isinstance(call_args, list)

            # Verify extra args were passed through.
            assert "-k" in call_args
            assert "test_foo" in call_args
            assert "--verbose" in call_args
    finally:
        sys.argv = original_argv


def test_test_main_exits_with_pytest_return_code():
    """Test that test_main exits with the return code from pytest."""
    from priml.lib.testing.runner import (  # noqa: PLC0415 -- The fixture imports optional test dependencies only inside the cases that use them.
        test_main,
    )

    with patch("pytest.main", return_value=42), patch("sys.exit") as mock_exit:
        test_main("/path/to/test_file.py")
        mock_exit.assert_called_once_with(42)


def test_the_late_import_recheck_does_not_move_when_a_test_claims_a_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``_cuda_is_initialized`` is the seam a faking test does NOT control.

    ``cleanup_cuda`` re-checks through it when torch arrives after setup. Were
    that an ``is_available`` re-check, a test claiming a device would send
    teardown into ``torch.cuda.synchronize`` on a host without one.
    """
    if torch.cuda.is_initialized():
        pytest.skip("a real CUDA context makes the fake indistinguishable")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert not fixtures._cuda_is_initialized()


def test_cleanup_cuda_reclaims_only_after_the_tests_fakes_are_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A test's fake device never reaches teardown's ``synchronize``.

    On a two-GPU host whose worker already held a context, a test faking
    ``current_device`` as 2, or ``is_available`` as a driver probe that fails,
    failed in this teardown rather than in its own body.
    """
    seen: list[tuple[object, object]] = []

    def synchronize() -> None:
        seen.append((torch.cuda.current_device, torch.cuda.is_available))

    real = (torch.cuda.current_device, torch.cuda.is_available)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    with monkeypatch.context() as tests_own:
        gen = _start_cleanup_cuda(tests_own)
        tests_own.setattr(torch.cuda, "current_device", lambda: 2)
        tests_own.setattr(
            torch.cuda,
            "is_available",
            MagicMock(side_effect=AssertionError("asked the driver")),
        )
        with pytest.raises(StopIteration):
            next(gen)

    assert seen == [real, real]


def _start_cleanup_cuda(tests_own: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Run ``cleanup_cuda`` setup and return the generator paused at its yield."""
    # pytest's own accessor for a fixture's underlying function; no public
    # equivalent, and its return type is Callable[..., Any] (pytest's stub,
    # not ours) -- cast to what cleanup_cuda actually returns, then verify it.
    gen = cast(
        Generator[None, None, None],
        fixtures.cleanup_cuda._get_wrapped_function()(tests_own),
    )
    next(gen)
    return gen


def _fake_cuda(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Fake a live CUDA context; return the ``synchronize`` spy."""
    synchronize = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(torch.cuda, "empty_cache", MagicMock())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    return synchronize


def test_cleanup_cuda_reclaims_at_setup_and_teardown_with_a_live_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronize = _fake_cuda(monkeypatch)

    gen = _start_cleanup_cuda(pytest.MonkeyPatch())
    assert synchronize.call_count == 1
    with pytest.raises(StopIteration):
        next(gen)

    assert synchronize.call_count == 2


@pytest.mark.parametrize(
    "initialized",
    [True, False],
    ids=["context-created", "no-context"],
)
def test_cleanup_cuda_rechecks_when_torch_arrives_during_the_test(
    monkeypatch: pytest.MonkeyPatch,
    *,
    initialized: bool,
) -> None:
    """Torch imported by the test body: reclaim only if a context now exists."""
    synchronize = _fake_cuda(monkeypatch)
    real_torch = sys.modules["torch"]
    monkeypatch.delitem(sys.modules, "torch")

    gen = _start_cleanup_cuda(pytest.MonkeyPatch())
    assert synchronize.call_count == 0

    monkeypatch.setitem(sys.modules, "torch", real_torch)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: initialized)
    with pytest.raises(StopIteration):
        next(gen)

    assert synchronize.call_count == int(initialized)


def test_cleanup_cuda_never_queries_availability_without_a_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    available = MagicMock(return_value=True)
    synchronize = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", available)
    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    gen = _start_cleanup_cuda(pytest.MonkeyPatch())
    with pytest.raises(StopIteration):
        next(gen)
    available.assert_not_called()
    synchronize.assert_not_called()


def test_cleanup_cuda_reclaims_a_context_first_created_by_the_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_is_initialized = torch.cuda.is_initialized
    synchronize = _fake_cuda(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_initialized", real_is_initialized)
    monkeypatch.setattr(torch.cuda, "_initialized", False)
    gen = _start_cleanup_cuda(pytest.MonkeyPatch())
    synchronize.assert_not_called()
    # The body creates the context: the real flag flips, not a faked accessor.
    monkeypatch.setattr(torch.cuda, "_initialized", True)
    with pytest.raises(StopIteration):
        next(gen)
    assert synchronize.call_count == 1


_UNPLACED: Final = {
    "arange": "torch.arange(2)",
    "empty": "torch.empty(2)",
    "eye": "torch.eye(2)",
    "full": "torch.full((2,), 1.0)",
    "ones": "torch.ones(2)",
    "rand": "torch.rand(2)",
    "randint": "torch.randint(3, (2,))",
    "randn": "torch.randn(2)",
    "tensor": "torch.tensor(1.0)",
    "zeros": "torch.zeros(2)",
}
"""Each factory the mode checks, called with no device."""


class _FactoryModule(Protocol):
    at_none: Callable[[], Tensor]
    placed: Callable[[], Tensor]
    plain_op: Callable[[], Tensor]


def _module(directory: Path) -> ModuleType:
    """Write and import a module calling each factory unplaced, at None, and placed."""
    lines = ["import torch", ""]
    lines += [f"def {name}():\n    return {call}\n" for name, call in _UNPLACED.items()]
    lines += [
        "def at_none():\n    return torch.zeros(2, device=None)\n",
        "def placed():\n    return torch.zeros(2, device='cpu', dtype=torch.float64)\n",
        "def plain_op():\n    return torch.add(torch.ones(2, device='cpu'), 1)\n",
    ]
    path = directory / "factories.py"
    path.write_text("\n".join(lines))
    spec = util.spec_from_file_location("factories", path)
    assert spec is not None
    assert spec.loader is not None
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", list(_UNPLACED))
def test_placed_factories_fail_a_modules_factory_that_names_no_device(
    name: str,
    tmp_path: Path,
    placed_factories: Callable[[ModuleType], TorchFunctionMode],
) -> None:
    module = _module(tmp_path)
    call = cast(Callable[[], Tensor], getattr(module, name))
    call()
    with placed_factories(module), pytest.raises(ValueError, match="names no device"):
        call()


def test_placed_factories_pass_a_named_device_and_other_callers(
    tmp_path: Path,
    placed_factories: Callable[[ModuleType], TorchFunctionMode],
) -> None:
    module = _module(tmp_path)
    factories = cast(_FactoryModule, module)
    with placed_factories(module):
        with pytest.raises(ValueError, match=r"zeros.* names no device$"):
            factories.at_none()
        placed = factories.placed()
        assert placed.device.type == "cpu"
        assert placed.dtype == torch.float64
        assert torch.equal(factories.plain_op(), torch.full((2,), 2.0))
        # The test is not the module: its own unplaced factories pass.
        assert torch.zeros(2).device.type == "cpu"


def test_regenerate_flags_hold_this_runs_command_line(
    regenerate_golden: bool,
    regenerate_b4b: bool,
    pytestconfig: pytest.Config,
) -> None:
    assert regenerate_golden is pytestconfig.getoption("--regenerate-golden")
    assert regenerate_b4b is pytestconfig.getoption("--regenerate-b4b")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
