"""Tests of the minimal GRU's Triton scan against the torch reference.

On a GPU the kernels agree with the torch reference at torch's bf16 tolerance; on
the CPU Triton's interpreter runs them.
"""

from __future__ import annotations

from functools import cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, cast, override
from unittest.mock import Mock

from torch import Tensor

import pytest
import torch

from priml.cost import Cost, cost
from priml.model import min_gru_kernel
from priml.model.min_gru import MinGRUBlock, ScanBackward, ScanForward, TorchScan
from priml.model.min_gru_kernel import (
    ScanKernels,
    TritonScan,
    _check_layout,
    _runs_triton,
    _terminals_view,
)
from priml.model.min_gru_test import _inputs, _slow_unit
from priml.testing.devices import fake_accelerator
from priml.testing.launches import DispatchLog, RecordingKernel
from priml.testing.triton_interpreter import is_jit, triton_interpreter


if TYPE_CHECKING:
    from triton import language
    from triton.runtime.jit import JITFunction


def test_the_triton_scan_costs_what_the_torch_scan_traces() -> None:
    """The kernels' ops count as :class:`TorchScan`'s, silo by silo, both passes."""
    values = (
        torch.randn(3, 5, 4, requires_grad=True),
        torch.zeros(3, 4),
        torch.zeros(3, 5),
    )
    traced: list[Cost] = []
    for scan in (TorchScan.Config(), TritonScan.Config()):
        config = MinGRUBlock.Config()
        config.channels_hidden = 4
        config.scan = scan
        traced.append(cost(config, *values))
    torch_path, triton_path = traced
    for phase in ("primal", "adjoint"):
        for kernel in ("elementwise", "reduction", "copy", "matmul"):
            assert triton_path["flops", phase, kernel].sum() == (
                torch_path["flops", phase, kernel].sum()
            )
    assert torch_path["flops", "adjoint", "elementwise"].sum() > 0


def test_runs_triton_checks_every_tensor_dtype() -> None:
    bf16, fp32 = torch.zeros(2, dtype=torch.bfloat16), torch.zeros(3)
    assert _runs_triton(bf16, fp32)
    assert not _runs_triton(fp32.double())
    assert not _runs_triton(fp32, bf16, fp32.double())


@pytest.mark.gpu_triton
@pytest.mark.parametrize(
    ("batch", "time", "width"),
    [(128, 256, 1024), (512, 1, 1024), (3, 5, 24)],
    ids=("learner", "step", "ragged"),
)
def test_the_triton_scan_matches_the_torch_reference(
    batch: int,
    time: int,
    width: int,
) -> None:
    combined, inputs, initial, terminals = _cuda_inputs(
        batch=batch,
        time=time,
        width=width,
    )
    # Triton's sigmoid and its contracted lerp and highway round a few fp32 ulp
    # from torch's. Where that flips a bf16 rounding of the carry and the result
    # then cancels, an element moves by one bf16 ulp of the values' scale (inputs
    # up to 16: 2^-4). Measured at the learner shape on an H200: at most 2^-5,
    # and 5 of 33.5M outputs and 30 of 101M gate gradients beyond torch's
    # default bf16 tolerance.
    torch_scan = TorchScan.Config().make()
    triton_scan = TritonScan.Config().make()
    expected = torch_scan(combined, inputs, initial, terminals)
    actual = triton_scan(combined, inputs, initial, terminals)
    grad_outputs = torch.randn_like(inputs, dtype=torch.float32).bfloat16()
    expected_backward = torch_scan.backward(
        combined,
        inputs,
        expected.states,
        terminals,
        grad_outputs,
    )
    actual_backward = triton_scan.backward(
        combined,
        inputs,
        actual.states,
        terminals,
        grad_outputs,
    )
    for ours, theirs in (
        (actual.states, expected.states),
        (actual.outputs, expected.outputs),
        (actual.final, expected.final),
        (actual_backward.grad_inputs, expected_backward.grad_inputs),
        (actual_backward.grad_combined, expected_backward.grad_combined),
        (actual_backward.grad_initial, expected_backward.grad_initial),
    ):
        torch.testing.assert_close(ours, theirs, rtol=1.6e-2, atol=2**-4)


@pytest.mark.gpu_triton
def test_the_triton_step_matches_the_torch_step() -> None:
    combined, inputs, initial, _ = _cuda_inputs(batch=512, time=1, width=1024)
    expected = TorchScan.Config().make().step(combined[:, 0], inputs[:, 0], initial)
    actual = TritonScan.Config().make().step(combined[:, 0], inputs[:, 0], initial)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    carry = initial.clone()
    in_place = (
        TritonScan.Config()
        .make()
        .step(combined[:, 0], inputs[:, 0], carry, carry=carry)
    )
    assert in_place[1] is carry
    assert torch.equal(carry, actual[1])
    assert torch.equal(in_place[0], actual[0])


@pytest.mark.gpu_triton
def test_a_triton_scan_block_traces_on_cuda_inputs() -> None:
    """The launches are torch ops with fake kernels, so fake CUDA tensors pass."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    config = MinGRUBlock.Config(channels_hidden=4)
    config.scan = TritonScan.Config()
    traced = cost(
        config,
        torch.randn(2, 3, 4, device="cuda", requires_grad=True),
        torch.zeros(2, 4, device="cuda"),
        torch.zeros(2, 3, dtype=torch.bool, device="cuda"),
    )
    assert traced.params == sum(p.numel() for p in config.make().parameters())
    assert traced["bytes", "adjoint"].sum() > 0


@pytest.mark.gpu_triton
def test_the_triton_scan_accepts_bool_terminals() -> None:
    combined, inputs, initial, terminals = _cuda_inputs(batch=4, time=3, width=16)
    scan = TritonScan.Config().make()
    assert torch.equal(
        scan(combined, inputs, initial, terminals != 0).outputs,
        scan(combined, inputs, initial, terminals).outputs,
    )


@pytest.mark.gpu_triton
def test_the_triton_scan_runs_the_reference_for_any_value_neither_bf16_nor_fp32() -> (
    None
):
    """The dtype rule covers every value, not the first three arguments."""
    combined, inputs, initial, terminals = _cuda_inputs(batch=2, time=2, width=8)
    reference = TorchScan.Config().make()
    scan = TritonScan.Config().make()
    wide = scan(combined.double(), inputs, initial, terminals)
    assert torch.equal(
        wide.outputs,
        reference(combined.double(), inputs, initial, terminals).outputs,
    )
    forward = scan(combined, inputs, initial, terminals)
    grad_outputs = torch.randn_like(inputs, dtype=torch.float64)
    actual = scan.backward(combined, inputs, forward.states, terminals, grad_outputs)
    expected = reference.backward(
        combined,
        inputs,
        forward.states,
        terminals,
        grad_outputs,
    )
    assert torch.equal(actual.grad_combined, expected.grad_combined)
    carry = torch.empty_like(initial, dtype=torch.float64)
    stepped = scan.step(combined[:, 0], inputs[:, 0], initial, carry=carry)
    assert stepped[1] is carry
    expected_carry = torch.empty_like(carry)
    reference.step(combined[:, 0], inputs[:, 0], initial, carry=expected_carry)
    assert torch.equal(carry, expected_carry)


@pytest.mark.gpu_triton
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=("bf16", "fp32"))
def test_the_triton_scan_keeps_an_fp32_carry_as_the_torch_reference_does(
    dtype: torch.dtype,
) -> None:
    """An fp32 carry over bf16 or fp32 gates, forward, backward and step, on the GPU.

    The kernels keep the carry unrounded, as the reference does. Tolerances: the
    carry, and every fp32 value, to 1e-5 -- a few fp32 ulp per step, which the
    lerp's contraction keeps from growing; a bf16 value to torch's bf16
    tolerance, one rounding flip of the fp32 value it stores.
    """
    combined, inputs, initial, terminals = _cuda_inputs(batch=16, time=64, width=256)
    combined, inputs, initial = combined.to(dtype), inputs.to(dtype), initial.float()
    torch_scan = TorchScan.Config().make()
    triton_scan = _kernels_only()
    expected = torch_scan(combined, inputs, initial, terminals)
    actual = triton_scan(combined, inputs, initial, terminals)
    assert actual.states.dtype == actual.final.dtype == torch.float32
    assert actual.outputs.dtype == dtype
    assert not torch.equal(actual.states, actual.states.bfloat16().float())
    grad_outputs = torch.randn_like(inputs, dtype=torch.float32).to(dtype)
    expected_backward = torch_scan.backward(
        combined,
        inputs,
        expected.states,
        terminals,
        grad_outputs,
    )
    actual_backward = triton_scan.backward(
        combined,
        inputs,
        actual.states,
        terminals,
        grad_outputs,
    )
    assert actual_backward.grad_initial.dtype == torch.float32
    # The kernels address contiguous memory, which one step of a window is not.
    step_combined, step_inputs = combined[:, 0].contiguous(), inputs[:, 0].contiguous()
    carry = initial.clone()
    stepped = triton_scan.step(step_combined, step_inputs, carry, carry=carry)
    reference_step = torch_scan.step(step_combined, step_inputs, initial)
    for ours, theirs in (
        (actual.states, expected.states),
        (actual.outputs, expected.outputs),
        (actual.final, expected.final),
        (actual_backward.grad_inputs, expected_backward.grad_inputs),
        (actual_backward.grad_combined, expected_backward.grad_combined),
        (actual_backward.grad_initial, expected_backward.grad_initial),
        (stepped[0], reference_step[0]),
        (carry, reference_step[1]),
    ):
        if ours.dtype == torch.bfloat16:
            torch.testing.assert_close(ours, theirs)
        else:
            torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)


@pytest.mark.gpu_triton
def test_the_triton_kernels_keep_a_slow_units_updates_in_an_fp32_carry() -> None:
    """The scan and the rollout's step decay a slow unit that a bf16 carry freezes."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    combined, inputs, terminals, expected = (
        value.cuda() for value in _slow_unit(time=64)
    )
    scan = _kernels_only()
    ones = torch.ones(2, 3, device="cuda")
    exact = scan(combined, inputs, ones, terminals)
    frozen = scan(combined, inputs, ones.bfloat16(), terminals)
    torch.testing.assert_close(
        exact.states[0, :, 0].double(),
        expected[:-1],
        rtol=0,
        atol=1e-5,
    )
    torch.testing.assert_close(
        exact.final[0, 0].double(),
        expected[-1],
        rtol=0,
        atol=1e-5,
    )
    assert torch.equal(frozen.final, ones.bfloat16())
    carry = ones.clone()
    for time in range(combined.shape[1]):
        scan.step(
            combined[:, time].contiguous(),
            inputs[:, time].contiguous(),
            carry,
            carry=carry,
        )
    torch.testing.assert_close(carry[0, 0].double(), expected[-1], rtol=0, atol=1e-5)


def test_the_triton_scan_refuses_cpu_tensors_rather_than_changing_their_bits() -> None:
    combined, inputs, initial, terminals = _inputs()
    scan = TritonScan.Config().make()
    forward = TorchScan.Config().make()(combined, inputs, initial, terminals)
    with pytest.raises(
        ValueError,
        match=(
            r"^TritonScan runs on a CUDA device, not cpu; select TorchScan to run "
            r"the scan elsewhere$"
        ),
    ):
        scan(combined, inputs, initial, terminals)
    with pytest.raises(ValueError, match="TorchScan"):
        scan.step(combined[:, 0].contiguous(), inputs[:, 0].contiguous(), initial)
    with pytest.raises(ValueError, match="TorchScan"):
        scan.backward(combined, inputs, forward.states, terminals, forward.outputs)
    with pytest.raises(ValueError, match="TorchScan"):
        scan(combined.double(), inputs, initial, terminals)


@pytest.mark.parametrize("field", ["block", "num_warps"])
def test_the_triton_scan_refuses_a_geometry_triton_cannot_tile(field: str) -> None:
    config = TritonScan.Config()
    setattr(config, field, 96)
    with pytest.raises(ValueError, match=field):
        config.make()


def _cuda_inputs(
    *,
    batch: int,
    time: int,
    width: int,
    seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Production-shaped bf16 inputs with sparse resets, on the GPU."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    combined = torch.randn(batch, time, 3 * width, device="cuda", generator=generator)
    inputs = torch.randn(batch, time, width, device="cuda", generator=generator)
    initial = torch.randn(batch, width, device="cuda", generator=generator)
    terminals = torch.rand(batch, time, device="cuda", generator=generator) < 0.01
    return (
        (combined * 3).bfloat16(),
        inputs.bfloat16(),
        initial.bfloat16(),
        terminals.bfloat16(),
    )


class _NoFallback(TorchScan):
    """A reference that refuses every call, so a test can tell the kernels ran."""

    @override
    def __call__(
        self,
        combined: Tensor,
        inputs: Tensor,
        initial: Tensor,
        terminals: Tensor,
    ) -> ScanForward:
        raise AssertionError("the scan fell back to its torch reference")

    @override
    def step(
        self,
        combined: Tensor,
        inputs: Tensor,
        state: Tensor,
        *,
        carry: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        raise AssertionError("the step fell back to its torch reference")

    @override
    def backward(
        self,
        combined: Tensor,
        inputs: Tensor,
        states: Tensor,
        terminals: Tensor,
        grad_outputs: Tensor,
    ) -> ScanBackward:
        raise AssertionError("the backward fell back to its torch reference")


def _kernels_only() -> TritonScan:
    """Return a TritonScan whose every call must run its kernels."""
    scan = TritonScan.Config().make()
    scan.reference = _NoFallback(TorchScan.Config())
    return scan


def _fake_cuda_inputs(cuda: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return :func:`_inputs` on the fake accelerator: bf16 gates, an fp32 carry."""
    combined, inputs, initial, terminals = _inputs(batch=2, time=3, width=4)
    return (
        combined.to(cuda),
        inputs.to(cuda),
        initial.to(cuda).float(),
        (terminals != 0).to(cuda),
    )


def _swapped(
    values: tuple[Tensor, ...],
    index: int,
    value: Tensor,
) -> tuple[Tensor, ...]:
    """Return ``values`` with the one at ``index`` replaced by ``value``."""
    return (*values[:index], value, *values[index + 1 :])


class _RecordedScan(TritonScan):
    """A scan whose launches reach recording kernels, with a launch option of its own."""

    launch_options: ClassVar[dict[str, bool]] = {"enable_fp_fusion": False}

    @classmethod
    @override
    def kernels(cls) -> ScanKernels:
        return _recorded_kernels()


@cache
def _recorded_kernels() -> ScanKernels:
    """Return :class:`_RecordedScan`'s kernels, one set for the process."""
    return ScanKernels(
        forward=RecordingKernel(),
        backward=RecordingKernel(),
        step=RecordingKernel(),
    )


def test_triton_scan_traces_through_its_ops_on_fake_tensors() -> None:
    """``cost``'s fake host tensors reach the ops' fake kernels, never a launch."""
    config = MinGRUBlock.Config(channels_hidden=4)
    config.scan = TritonScan.Config()
    traced = cost(
        config,
        torch.randn(2, 3, 4, requires_grad=True),
        torch.zeros(2, 4),
        torch.zeros(2, 3, dtype=torch.bool),
    )
    assert traced.params == sum(p.numel() for p in config.make().parameters())
    assert traced["bytes", "adjoint"].sum() > 0


def test_triton_scan_launches_run_the_kernels_on_real_tensors() -> None:
    """The ops' launches run the kernels: here on Triton's CPU interpreter.

    Eight lanes at a block of four make two programs. The step advances its
    carry in place, as the rollout runs it.
    """
    combined, inputs, initial, terminals = _inputs(batch=2, time=3, width=4)
    grad_outputs = torch.randn(inputs.shape).to(inputs.dtype)
    flags = _terminals_view(terminals != 0)
    step_combined, step_inputs = combined[:, 0].contiguous(), inputs[:, 0].contiguous()
    outputs, carry = torch.empty_like(step_inputs), initial.clone()
    with triton_interpreter(min_gru_kernel._kernels):
        forward = min_gru_kernel._launch_forward(
            combined,
            inputs,
            initial,
            flags,
            scan=TritonScan,
            block=4,
            num_warps=2,
        )
        backward = min_gru_kernel._launch_backward(
            combined,
            inputs,
            forward[2],
            flags,
            grad_outputs,
            scan=TritonScan,
            block=4,
            num_warps=2,
        )
        min_gru_kernel._launch_step(
            step_combined,
            step_inputs,
            carry,
            outputs,
            carry,
            scan=TritonScan,
            block=4,
            num_warps=2,
        )
    reference = TorchScan.Config().make()
    expected_step = reference.step(step_combined, step_inputs, initial)
    torch.testing.assert_close(outputs, expected_step[0])
    torch.testing.assert_close(carry, expected_step[1])
    expected = reference(combined, inputs, initial, terminals)
    for actual, want in zip(
        forward,
        (expected.outputs, expected.final, expected.states),
        strict=True,
    ):
        torch.testing.assert_close(actual, want)
    gradients = reference.backward(
        combined,
        inputs,
        expected.states,
        terminals,
        grad_outputs,
    )
    for actual, want in zip(
        backward,
        (gradients.grad_combined, gradients.grad_inputs, gradients.grad_initial),
        strict=True,
    ):
        torch.testing.assert_close(actual, want)


def test_triton_scan_runs_its_ops_on_cuda_tensors_of_the_kernels_dtypes() -> None:
    """On a fake accelerator: bf16 and fp32 reach the ops, fp64 the reference.

    The ops' fake kernels allocate as the launches do; the kernels' own
    arithmetic is the interpreter test's and the GPU tests'.
    """
    log = DispatchLog()
    with fake_accelerator("TritonScan") as cuda:
        combined, inputs, initial, terminals = _fake_cuda_inputs(cuda)
        scan = _kernels_only()
        with log:
            forward = scan(combined, inputs, initial, terminals)
            backward = scan.backward(
                combined,
                inputs,
                forward.states,
                terminals,
                forward.outputs,
            )
            step_combined, step_inputs = combined[:, 0].contiguous(), inputs[:, 0]
            step_inputs = step_inputs.contiguous()
            outputs, state = scan.step(step_combined, step_inputs, initial)
            carry = initial.clone()
            carried = scan.step(step_combined, step_inputs, carry, carry=carry)
        forward_args = (combined, inputs, initial, terminals)
        for index in range(3):
            wide = _swapped(forward_args, index, forward_args[index].double())
            with pytest.raises(AssertionError, match="the scan fell back"):
                scan(*wide)
        backward_args = (combined, inputs, forward.states, terminals, forward.outputs)
        for index in (0, 1, 2, 4):
            wide = _swapped(backward_args, index, backward_args[index].double())
            with pytest.raises(AssertionError, match="the backward fell back"):
                scan.backward(*wide)
        step_args = (step_combined, step_inputs, initial, carry)
        for index in range(4):
            wide = _swapped(step_args, index, step_args[index].double())
            with pytest.raises(AssertionError, match="the step fell back"):
                scan.step(wide[0], wide[1], wide[2], carry=wide[3])
    prefix = f"priml_min_gru::{TritonScan.__module__.replace('.', '_')}_TritonScan_"
    assert [
        name.removeprefix(prefix) for name in log.names if name.startswith("priml_")
    ] == ["forward", "backward", "step", "step"]
    for value, like, dtype in (
        (forward.outputs, inputs, torch.bfloat16),
        (forward.states, inputs, torch.float32),
        (forward.final, initial, torch.float32),
        (backward.grad_combined, combined, torch.bfloat16),
        (backward.grad_inputs, inputs, torch.bfloat16),
        (backward.grad_initial, initial, torch.float32),
        (outputs, step_inputs, torch.bfloat16),
        (state, initial, torch.float32),
    ):
        assert (value.shape, value.dtype, value.device) == (
            like.shape,
            dtype,
            like.device,
        )
    assert like.device.type == "cuda"
    assert carried[1] is carry


def test_the_triton_scan_hands_the_reference_every_argument() -> None:
    """fp64 gates run :class:`TorchScan`, which reads all of the call's tensors."""
    with fake_accelerator("TritonScan") as cuda:
        combined, inputs, initial, terminals = _fake_cuda_inputs(cuda)
        scan = TritonScan.Config().make()
        wide = combined.double()
        forward = scan(wide, inputs, initial, terminals)
        backward = scan.backward(
            wide,
            inputs,
            forward.states,
            terminals,
            forward.outputs,
        )
    assert forward.states.shape == inputs.shape
    assert backward.grad_combined.dtype == torch.float64
    assert backward.grad_initial.shape == initial.shape


def test_the_triton_scan_refuses_a_strided_tensor_in_every_position() -> None:
    with fake_accelerator("TritonScan") as cuda:
        combined, inputs, initial, terminals = _fake_cuda_inputs(cuda)
        scan = TritonScan.Config().make()
        forward = scan(combined, inputs, initial, terminals)
        forward_args = (combined, inputs, initial, terminals)
        backward_args = (combined, inputs, forward.states, terminals, forward.outputs)
        step_args = (combined[:, 0].contiguous(), inputs[:, 0].contiguous(), initial)
        for call, arguments in (
            (scan, forward_args),
            (scan.backward, backward_args),
            (scan.step, step_args),
        ):
            for index, value in enumerate(arguments):
                with pytest.raises(ValueError, match="contiguous"):
                    call(*_swapped(arguments, index, value.mT.contiguous().mT))
        with pytest.raises(ValueError, match="contiguous"):
            scan.step(*step_args, carry=initial.mT.contiguous().mT)


def test_the_launches_hand_each_kernel_its_tensors_sizes_and_options() -> None:
    """Eight lanes at a block of four make two programs; every launch adds the options."""
    combined, inputs, initial, terminals = _inputs(batch=2, time=3, width=4)
    flags = _terminals_view(terminals != 0)
    outputs, final, states = min_gru_kernel._launch_forward(
        combined,
        inputs,
        initial,
        flags,
        scan=_RecordedScan,
        block=4,
        num_warps=2,
    )
    gradients = min_gru_kernel._launch_backward(
        combined,
        inputs,
        states,
        flags,
        outputs,
        scan=_RecordedScan,
        block=4,
        num_warps=2,
    )
    step_combined, step_inputs = combined[:, 0], inputs[:, 0]
    step_outputs, carry = torch.empty_like(step_inputs), initial.clone()
    min_gru_kernel._launch_step(
        step_combined,
        step_inputs,
        carry,
        step_outputs,
        carry,
        scan=_RecordedScan,
        block=4,
        num_warps=2,
    )
    kernels = _recorded_kernels()
    for kernel, tensors, sizes in (
        (
            kernels.forward,
            (combined, inputs, initial, flags, outputs, final, states),
            (8, 3, 4),
        ),
        (
            kernels.backward,
            (combined, inputs, states, flags, outputs, *gradients),
            (8, 3, 4),
        ),
        (
            kernels.step,
            (step_combined, step_inputs, carry, step_outputs, carry),
            (8, 4),
        ),
    ):
        assert isinstance(kernel, RecordingKernel)
        args, options = kernel.calls[-1]
        assert kernel.grids[-1] == (2,)
        assert [id(arg) for arg in args[: len(tensors)]] == [*map(id, tensors)]
        assert args[len(tensors) :] == sizes
        assert options == {"block": 4, "num_warps": 2, "enable_fp_fusion": False}


def test_check_layout_accepts_a_single_contiguous_tensor() -> None:
    _check_layout(torch.zeros(2, 3))


def test_check_layout_rejects_a_strided_tensor_with_exact_text() -> None:
    with pytest.raises(
        ValueError,
        match=r"\ATritonScan needs contiguous tensors on one device\.\Z",
    ):
        _check_layout(torch.zeros(2, 3), torch.zeros(3, 2).t())


def test_check_layout_rejects_different_devices_with_exact_text() -> None:
    with pytest.raises(
        ValueError,
        match=r"\ATritonScan needs contiguous tensors on one device\.\Z",
    ):
        _check_layout(torch.zeros(2, 3), torch.empty(2, 3, device="meta"))


def test_triton_scan_step_fallback_reuses_requested_carry() -> None:
    """An fp64 carry runs the reference step, which writes into that carry."""
    combined, inputs, state, _ = _inputs(batch=2, time=3, width=4)
    with fake_accelerator("TritonScan") as cuda:
        combined_step = combined[:, 0].contiguous().to(cuda)
        inputs_step = inputs[:, 0].contiguous().to(cuda)
        carry = torch.empty(state.shape, dtype=torch.float64, device=cuda)
        outputs, next_state = (
            TritonScan.Config()
            .make()
            .step(combined_step, inputs_step, state.to(cuda), carry=carry)
        )
    assert next_state is carry
    assert (outputs.shape, outputs.dtype) == (inputs_step.shape, inputs_step.dtype)


def test_triton_scan_constructor_installs_torch_reference() -> None:
    scan = TritonScan.Config(block=4, num_warps=2).make()
    combined, inputs, initial, terminals = _inputs()
    result = scan.reference(
        combined.double(),
        inputs.double(),
        initial.double(),
        terminals,
    )
    assert isinstance(scan.reference, TorchScan)
    assert result.outputs.shape == inputs.shape
    assert result.outputs.dtype == torch.float64
    assert result.final.shape == initial.shape
    assert result.final.dtype == torch.float64
    assert result.states.shape == inputs.shape
    assert result.states.dtype == torch.float64


def test_the_triton_step_hands_its_op_every_tensor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = Mock()
    ops = Mock(return_value=SimpleNamespace(step=step))
    monkeypatch.setattr(min_gru_kernel, "_scan_ops", ops)
    combined, inputs, state, _ = _inputs(batch=2, time=3, width=4)
    combined, inputs = combined[:, 0].contiguous(), inputs[:, 0].contiguous()
    carry = state.clone()
    outputs, _ = TritonScan.Config().make().step(combined, inputs, state, carry=carry)
    ops.assert_called_once_with(TritonScan)
    args, options = cast("tuple[tuple[Tensor, ...], dict[str, int]]", step.call_args)
    handed = (combined, inputs, state, outputs, carry)
    assert [*map(id, args)] == [*map(id, handed)]
    assert options == {"block": 256, "num_warps": 8}


def test_the_kernel_table_binds_each_helper_into_its_callers() -> None:
    """Built once per helper set; an injected helper replaces the default.

    Each jitted kernel names the body it compiles and the jitted helpers its
    globals bind, down to the sigmoid every update calls.
    """
    kernels = min_gru_kernel._kernels(_sigmoid_triton=_sigmoid_stub)
    assert min_gru_kernel._kernels(_sigmoid_triton=_sigmoid_stub) is kernels
    for kernel, body, update, step in (
        (kernels.forward, "_scan_forward_triton", "_forward_update_triton", "fwd"),
        (kernels.backward, "_scan_backward_triton", "_backward_update_triton", "bwd"),
    ):
        assert _jitted(kernel).fn.__name__ == body, step
        updating = _bound(kernel, update)
        assert updating.fn.__name__ == update, step
        assert (
            _bound(updating, "_sigmoid_triton").fn is not min_gru_kernel._sigmoid_triton
        )
        assert _bound(updating, "_sigmoid_triton").fn.__code__ is (
            _sigmoid_stub.__code__
        ), step
        candidate = _bound(updating, "_candidate_triton")
        assert _bound(candidate, "_sigmoid_triton") is _bound(
            updating,
            "_sigmoid_triton",
        ), step
    assert _bound(kernels.step, "_sigmoid_triton").fn.__code__ is (
        _sigmoid_stub.__code__
    )
    plain = min_gru_kernel._kernels()
    assert _bound(plain.step, "_sigmoid_triton").fn.__code__ is (
        min_gru_kernel._sigmoid_triton.__code__
    )


def _sigmoid_stub(x: language.tensor) -> language.tensor:
    """Stand in for the default sigmoid helper."""
    return x


def _jitted(kernel: object) -> JITFunction[..., object]:
    """Narrow a kernel to the jitted function it is."""
    assert is_jit(kernel)
    return kernel


def _bound(kernel: object, name: str) -> JITFunction[..., object]:
    """Return the jitted helper ``kernel`` binds under ``name``."""
    return _jitted(cast("object", _jitted(kernel).fn.__globals__[name]))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
