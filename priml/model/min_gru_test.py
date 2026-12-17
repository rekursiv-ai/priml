"""Tests for the minimal gated recurrent units: the fp32 stack and the scan variants.

The scan tests pin the recurrence's contract: shapes and dtypes, the
step/sequence equivalence, the reset semantics, and derivatives that agree with
autograd on the same arithmetic. On a GPU the Triton kernels agree with the
torch reference at torch's bf16 tolerance.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final, cast, override

from torch import Tensor

import pytest
import torch

from priml.cost import Cost, cost
from priml.model import min_gru
from priml.model.min_gru import (
    MinGRU,
    MinGRUBlock,
    ScanBackward,
    ScanForward,
    ScanKernels,
    TorchScan,
    TritonScan,
    _check_layout,
    _runs_triton,
    _scan_affine,
    _terminals_view,
)
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import fake_accelerator
from priml.testing.golden import assert_pprint_golden
from priml.testing.launches import DispatchLog, RecordingKernel
from priml.testing.triton_interpreter import is_jit, triton_interpreter


if TYPE_CHECKING:
    from triton import language
    from triton.runtime.jit import JITFunction


_CWD: Final[Path] = Path(__file__).resolve().parent


def _min_gru(input_channels: int, channels: int, layers: int = 1) -> MinGRU:
    config = MinGRU.Config()
    config.channels_in = input_channels
    config.channels_hidden = channels
    config.num_layers = layers
    return config.make()


def test_min_gru_hidden_width_defaults_to_the_input_width() -> None:
    config = MinGRU.Config()
    config.channels_in = 3

    assert config.finalize().channels_hidden == 3


def test_min_gru_matches_hand_forward_and_returns_layer_state() -> None:
    model = _min_gru(5, 6, layers=2)
    with torch.no_grad():
        model.input_projection.weight.zero_()
        for layer in model.layers:
            layer.weight.zero_()
    inputs = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
    state = torch.zeros(2, 3, 6)
    reset = torch.tensor(
        [
            [True, False, False, False],
            [True, False, False, False],
            [True, False, False, False],
        ],
    )
    outputs, final = model(inputs, state=state, reset=reset)
    update = 1 / 2
    candidate = 1 / 2
    strength = 1 / 2
    carry0 = update * candidate
    carry1 = (1 - update) * carry0 + update * candidate
    carry2 = (1 - update) * carry1 + update * candidate
    carry3 = (1 - update) * carry2 + update * candidate
    layer1_values = [strength * carry for carry in (carry0, carry1, carry2, carry3)]
    layer2_values = [
        (1 - strength) * value + strength * carry
        for value, carry in zip(
            layer1_values,
            (carry0, carry1, carry2, carry3),
            strict=True,
        )
    ]
    expected = torch.tensor([[[value] * 6 for value in layer2_values]]).expand(
        3,
        -1,
        -1,
    )
    expected_final = torch.full((2, 3, 6), carry3)
    assert outputs.shape == (3, 4, 6)
    assert final.shape == expected_final.shape
    torch.testing.assert_close(outputs, expected)
    torch.testing.assert_close(final, expected_final)


def test_min_gru_builds_every_projection_without_a_bias() -> None:
    model = _min_gru(3, 4, layers=2)

    projections = [model.input_projection, *model.layers]
    assert all(isinstance(layer, torch.nn.Linear) for layer in projections)
    assert [layer.bias for layer in projections] == [None, None, None]
    assert not [name for name, _ in model.named_parameters() if name.endswith("bias")]


def test_min_gru_zero_hidden_uses_shifted_identity_gradient() -> None:
    model = _min_gru(4, 4)
    with torch.no_grad():
        model.layers[0].weight.zero_()
    inputs = torch.ones(3, 2, 4)

    outputs, _ = model(inputs)
    outputs.sum().backward()

    assert model.layers[0].weight.grad is not None
    # The gradient is the square input-to-hidden weight matrix.
    torch.testing.assert_close(
        model.layers[0].weight.grad[:4],
        torch.full((4, 4), 1.875),
    )


def test_min_gru_repeated_step_equals_sequence() -> None:
    torch.manual_seed(0)
    model = _min_gru(3, 4, layers=2)
    inputs = torch.randn(2, 5, 3)
    reset = torch.zeros(2, 5, dtype=torch.bool)
    sequence, state = model(inputs, reset=reset)
    carry = model.initial_state(2)
    pieces: list[torch.Tensor] = []
    for index in range(inputs.shape[1]):
        output, carry = model(
            inputs[:, index : index + 1],
            state=carry,
            reset=reset[:, index : index + 1],
        )
        pieces.append(output)
    torch.testing.assert_close(sequence, torch.cat(pieces, dim=1))
    torch.testing.assert_close(state, carry)


def test_min_gru_reset_discards_previous_state() -> None:
    model = _min_gru(4, 5, layers=1)
    inputs = torch.randn(3, 2, 4)
    reset = torch.tensor([[False, True], [False, True], [False, True]])
    outputs, _ = model(inputs, reset=reset)
    fresh_inputs = inputs[:, 1:].expand(-1, 2, -1)
    fresh, _ = model(
        fresh_inputs,
        state=model.initial_state(3),
        reset=torch.tensor([[True, False], [True, False], [True, False]]),
    )
    torch.testing.assert_close(outputs[:, 1:], fresh[:, :1])


def test_min_gru_rejects_an_empty_time_dimension() -> None:
    """Reject T=0 at the public boundary before stacked outputs fail incidentally."""
    model = _min_gru(2, 2)

    with pytest.raises(ValueError, match="time"):
        # Degenerate zero-time input is intentional for this pytest.raises case.
        model(torch.zeros(2, 0, 3))


def test_min_gru_validates_constructor_and_call_shapes() -> None:
    for values in ((0, 2, 1), (2, 0, 1), (2, 2, 0)):
        with pytest.raises(
            ValueError,
            match=r"\AMinGRU widths and layer count must be positive\.\Z",
        ):
            _min_gru(values[0], values[1], values[2])
    single_width = _min_gru(1, 1)
    assert len(single_width.layers) == 1
    assert isinstance(single_width.input_projection, torch.nn.Identity)
    default_model = _min_gru(2, 3)
    assert len(default_model.layers) == 1
    assert isinstance(default_model.input_projection, torch.nn.Linear)
    assert default_model.input_projection.bias is None
    assert default_model.layers[0].bias is None
    assert default_model.layers[0].weight.shape == (9, 3)
    model = _min_gru(2, 4, layers=2)
    inputs = torch.randn(3, 5, 2)
    with pytest.raises(ValueError, match="shape"):
        model(inputs[..., 0])
    with pytest.raises(ValueError, match="width"):
        model(torch.randn(4, 5, 3))
    with pytest.raises(ValueError, match="reset"):
        model(inputs, reset=torch.zeros(3, 4))
    with pytest.raises(ValueError, match="state"):
        model(inputs, state=torch.zeros(2, 3, 5))
    with pytest.raises(ValueError, match=r"\ABatch size must be positive\.\Z"):
        model.initial_state(0)
    assert model.initial_state(1).shape == (2, 1, 4)


def test_min_gru_initial_state_preserves_device_and_fp32_dtype() -> None:
    model = _min_gru(2, 3)
    initial = model.initial_state(2)
    assert initial.shape == (1, 2, 3)
    assert initial.dtype == torch.float32
    assert initial.device == next(model.parameters()).device
    assert torch.equal(initial, torch.zeros_like(initial))

    meta_model = _min_gru(2, 3).to("meta")
    assert meta_model.initial_state(2).device == torch.device("meta")
    assert model.initial_state(2, device="meta").device == torch.device("meta")

    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert model.initial_state(2).dtype == torch.float32
    finally:
        torch.set_default_dtype(default_dtype)


@pytest.mark.parametrize(
    ("channels_in", "highway"),
    [(3, True), (4, True), (3, False)],
    ids=["projected", "identity", "no-highway"],
)
def test_min_gru_is_placed_and_traces(channels_in: int, *, highway: bool) -> None:
    config = MinGRU.Config()
    config.channels_in = channels_in
    config.channels_hidden = 4
    config.num_layers = 2
    if not highway:
        config.highway = None
    module = config.make()
    inputs = torch.randn(2, 5, channels_in, requires_grad=True)
    traced = cost(config, inputs)
    assert traced.params == sum(p.numel() for p in module.parameters())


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


def test_scan_block_traces_and_triton_cpu_dispatch() -> None:
    config = MinGRUBlock.Config()
    config.channels_hidden = 4
    block = config.make()
    values = (
        torch.randn(3, 2, 4, requires_grad=True),
        torch.zeros(3, 4),
        torch.zeros(3, 2),
    )
    traced = cost(config, *values)
    assert traced.params == sum(p.numel() for p in block.parameters())
    block = config.make()
    inputs = torch.randn(2, 3, 4)
    state = torch.zeros(2, 4)
    terminals = torch.zeros(2, 3)
    with pytest.raises(
        ValueError,
        match=r"\ATritonScan runs on a CUDA device, not cpu; select TorchScan to run the scan elsewhere\Z",
    ):
        TritonScan.Config().make()(torch.randn(2, 3, 12), inputs, state, terminals)
    with pytest.raises(
        ValueError,
        match=r"\ATritonScan runs on a CUDA device, not cpu; select TorchScan to run the scan elsewhere\Z",
    ):
        TritonScan.Config().make().step(torch.randn(2, 12), torch.randn(2, 4), state)
    output, final = block(inputs, state, terminals)
    assert output.shape == inputs.shape
    assert final.shape == state.shape


def test_runs_triton_checks_every_tensor_dtype() -> None:
    bf16, fp32 = torch.zeros(2, dtype=torch.bfloat16), torch.zeros(3)
    assert _runs_triton(bf16, fp32)
    assert not _runs_triton(fp32.double())
    assert not _runs_triton(fp32, bf16, fp32.double())


def test_scan_private_metadata_paths() -> None:
    decay = torch.full((2, 3, 4), 0.5)
    result = _scan_affine(decay, innovation=decay, initial=torch.zeros(2, 4))
    assert result.shape == decay.shape
    boolean_terminals = torch.ones(2, 3, dtype=torch.bool)
    assert _terminals_view(boolean_terminals).dtype == torch.uint8
    numeric_terminals = torch.ones(2, 3)
    assert _terminals_view(numeric_terminals) is numeric_terminals


def test_min_gru_has_gradient_through_inputs_and_parameters() -> None:
    model = _min_gru(3, 4, layers=2)
    inputs = torch.randn(2, 5, 3, requires_grad=True)
    outputs, _ = model(inputs)
    outputs.square().mean().backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize(
    ("batch", "time", "channels", "layers"),
    [
        # One step and one layer: the scan's boundary, not a broadcast shape.
        (2, 1, 3, 1),
        (2, 5, 4, 2),
        (3, 17, 6, 3),
        (4, 64, 8, 2),
    ],
)
def test_min_gru_vectorized_scan_matches_sequential_reference(
    batch: int,
    time: int,
    channels: int,
    layers: int,
) -> None:
    """The doubling scan must reproduce the loop it replaced, resets included."""
    torch.manual_seed(0)
    model = _min_gru(channels, channels, layers=layers)
    inputs = torch.randn(batch, time, channels)
    reset = torch.rand(batch, time) < 0.3
    state = torch.randn(layers, batch, channels)

    outputs, final = model(inputs, state=state, reset=reset)
    expected_outputs, expected_final = _sequential_min_gru(
        model,
        inputs=inputs,
        state=state,
        reset=reset,
    )

    torch.testing.assert_close(outputs, expected_outputs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final, expected_final, atol=1e-5, rtol=1e-5)


def test_min_gru_without_highway_emits_its_carry_and_projects_two_slices() -> None:
    """The paper's minGRU: no highway logit, and each layer's output is ``h``."""
    torch.manual_seed(2)
    config = MinGRU.Config()
    config.channels_in = 3
    config.channels_hidden = 4
    config.num_layers = 2
    config.highway = None
    model = config.make()
    inputs = torch.randn(6, 5, 3)
    reset = torch.rand(6, 5) < 0.3
    state = torch.randn(2, 6, 4)

    outputs, final = model(inputs, state=state, reset=reset)
    expected_outputs, expected_final = _sequential_min_gru(
        model,
        inputs=inputs,
        state=state,
        reset=reset,
    )

    assert [layer.weight.shape for layer in model.layers] == [(8, 4), (8, 4)]
    torch.testing.assert_close(outputs, expected_outputs, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(final, expected_final, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(outputs[:, -1], final[-1])


def test_min_gru_forced_fp32_ignores_an_ambient_bf16_autocast() -> None:
    """MinGRU's carry must not degrade under a caller's bf16 autocast region."""
    torch.manual_seed(1)
    model = _min_gru(4, 4, layers=2)
    inputs = torch.randn(2, 6, 4)
    reset = torch.rand(2, 6) < 0.3

    plain_outputs, plain_final = model(inputs, reset=reset)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast_outputs, autocast_final = model(inputs, reset=reset)

    assert autocast_outputs.dtype == torch.float32
    assert autocast_final.dtype == torch.float32
    torch.testing.assert_close(autocast_outputs, plain_outputs, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(autocast_final, plain_final, atol=1e-6, rtol=1e-6)


def test_forward_shapes_and_dtypes_follow_the_inputs() -> None:
    combined, inputs, initial, terminals = _inputs()
    result = TorchScan.Config().make()(combined, inputs, initial, terminals)
    assert result.outputs.shape == inputs.shape
    assert result.outputs.dtype == torch.bfloat16
    assert result.final.shape == initial.shape
    assert result.final.dtype == torch.bfloat16
    assert result.states.shape == inputs.shape
    assert result.states.dtype == torch.bfloat16


def test_a_sequence_is_the_step_applied_repeatedly() -> None:
    combined, inputs, initial, terminals = _inputs()
    scan = TorchScan.Config().make()
    whole = scan(combined, inputs, initial, terminals)
    state = initial
    for time in range(inputs.shape[1]):
        step = scan(
            combined[:, time : time + 1],
            inputs[:, time : time + 1],
            state,
            terminals[:, time : time + 1],
        )
        assert torch.equal(step.outputs[:, 0], whole.outputs[:, time])
        assert torch.equal(step.states[:, 0], whole.states[:, time])
        state = step.final
    assert torch.equal(state, whole.final)


def test_a_reset_discards_the_carry_before_the_step() -> None:
    combined, inputs, initial, terminals = _inputs(batch=3, time=5, width=4)
    scan = TorchScan.Config().make()
    with_reset = scan(combined, inputs, initial, terminals)
    # Row 0 resets at t=0, so it must match a zero initial state with no reset.
    fresh = scan(
        combined[0:1],
        inputs[0:1],
        torch.zeros_like(initial[0:1]),
        torch.zeros_like(terminals[0:1]),
    )
    assert torch.equal(with_reset.outputs[0], fresh.outputs[0])
    assert torch.equal(with_reset.states[0, 0], torch.zeros_like(initial[0]))
    # Row 2 never resets, so a nonzero carry must matter.
    other = scan(combined[2:3], inputs[2:3], initial[2:3] + 1, terminals[2:3])
    assert not torch.equal(with_reset.outputs[2], other.outputs[0])


def test_the_carry_is_rounded_to_the_state_dtype_between_steps() -> None:
    combined, inputs, initial, terminals = _inputs(time=2)
    scan = TorchScan.Config().make()
    rounded = scan(combined, inputs, initial, terminals)
    # The same fp32 arithmetic from the same bf16 state, with an fp32 carry:
    # the bf16 run's stored state after step 0 must be that carry rounded once.
    exact = scan(combined.float(), inputs.float(), initial.float(), terminals.float())
    assert torch.equal(rounded.states[:, 1], exact.states[:, 1].to(torch.bfloat16))
    assert not torch.equal(
        exact.states[:, 1],
        exact.states[:, 1].to(torch.bfloat16).float(),
    )


def test_an_fp32_carry_keeps_the_updates_a_bf16_carry_rounds_away() -> None:
    """A slow unit decays in an fp32 carry over bf16 gates and freezes in a bf16 one."""
    combined, inputs, terminals, expected = _slow_unit(time=64)
    scan = TorchScan.Config().make()
    exact = scan(combined, inputs, torch.ones(2, 3), terminals)
    frozen = scan(combined, inputs, torch.ones(2, 3, dtype=torch.bfloat16), terminals)
    assert exact.states.dtype == exact.final.dtype == torch.float32
    # A step moves the carry by 2^-13 at most, 12 times this tolerance.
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
    assert torch.equal(frozen.states, torch.ones_like(frozen.states))
    assert torch.equal(frozen.final, torch.ones_like(frozen.final))


def test_backward_agrees_with_autograd_in_fp32() -> None:
    combined, inputs, initial, terminals = _inputs(dtype=torch.float32)
    scan = TorchScan.Config().make()
    forward = scan(combined, inputs, initial, terminals)
    grad_outputs = torch.randn_like(forward.outputs)
    backward = scan.backward(combined, inputs, forward.states, terminals, grad_outputs)

    leaves = (
        combined.double().requires_grad_(),
        inputs.double().requires_grad_(),
        initial.double().requires_grad_(),
    )
    outputs, _ = _reference(*leaves, terminals.double())
    outputs.backward(grad_outputs.double())
    for ours, reference in zip(
        (backward.grad_combined, backward.grad_inputs, backward.grad_initial),
        leaves,
        strict=True,
    ):
        assert reference.grad is not None
        torch.testing.assert_close(ours.double(), reference.grad, rtol=1e-4, atol=1e-5)


def test_zero_hidden_uses_the_shifted_identity_derivative_in_step_and_backward() -> (
    None
):
    width = 2
    combined = torch.zeros(2, 3 * width, requires_grad=True)
    inputs = torch.zeros(2, width)
    state = torch.zeros(2, width)
    outputs, next_state = TorchScan.Config().make().step(combined, inputs, state)
    (outputs.sum() + next_state.sum()).backward()
    assert combined.grad is not None
    assert torch.equal(combined.grad[:, :width], torch.full((2, width), 0.75))

    # One timestep isolates the backward recurrence's own derivative.
    combined_sequence = torch.zeros(2, 1, 3 * width)
    sequence_inputs = torch.zeros(2, 1, width)
    initial = torch.zeros(2, width)
    # TorchScan terminals are one flag per batch for one sequence step.
    terminals = torch.zeros(2, 1)
    scan = TorchScan.Config().make()
    forward = scan(combined_sequence, sequence_inputs, initial, terminals)
    backward = scan.backward(
        combined_sequence,
        sequence_inputs,
        forward.states,
        terminals,
        torch.ones_like(forward.outputs),
    )
    # TorchScan.backward preserves the one-step sequence shape.
    assert torch.equal(
        backward.grad_combined[..., :width],
        torch.full((2, 1, width), 0.25),
    )


def test_the_gradient_is_cut_at_a_reset() -> None:
    combined, inputs, initial, terminals = _inputs(
        batch=3,
        time=5,
        width=4,
        dtype=torch.float32,
    )
    scan = TorchScan.Config().make()
    forward = scan(combined, inputs, initial, terminals)
    backward = scan.backward(
        combined,
        inputs,
        forward.states,
        terminals,
        torch.ones_like(forward.outputs),
    )
    # Row 0 resets at t=0, so nothing reaches its initial carry. Row 1 resets
    # at the last step only, so the earlier steps still do; row 2 never resets.
    assert torch.equal(backward.grad_initial[0], torch.zeros_like(initial[0]))
    assert not torch.equal(backward.grad_initial[1], torch.zeros_like(initial[1]))
    assert not torch.equal(backward.grad_initial[2], torch.zeros_like(initial[2]))


def test_backward_output_dtypes_follow_the_inputs() -> None:
    combined, inputs, initial, terminals = _inputs()
    scan = TorchScan.Config().make()
    forward = scan(combined, inputs, initial, terminals)
    backward = scan.backward(
        combined,
        inputs,
        forward.states,
        terminals,
        torch.ones_like(forward.outputs),
    )
    assert backward.grad_combined.dtype == torch.bfloat16
    assert backward.grad_combined.shape == combined.shape
    assert backward.grad_inputs.dtype == torch.bfloat16
    assert backward.grad_inputs.shape == inputs.shape
    assert backward.grad_initial.dtype == torch.bfloat16
    assert backward.grad_initial.shape == initial.shape


def test_the_step_is_the_scan_at_one_time_step() -> None:
    combined, inputs, initial, terminals = _inputs(time=1)
    scan = TorchScan.Config().make()
    whole = scan(combined, inputs, initial, torch.zeros_like(terminals))
    outputs, state = scan.step(combined[:, 0], inputs[:, 0], initial)
    assert torch.equal(state, whole.final)
    assert torch.equal(outputs, whole.outputs[:, 0])
    assert outputs.dtype == inputs.dtype
    assert state.dtype == initial.dtype


def test_the_step_advances_a_carry_in_place() -> None:
    combined, inputs, initial, _ = _inputs(time=1)
    scan = TorchScan.Config().make()
    expected = scan.step(combined[:, 0], inputs[:, 0], initial)
    carry = initial.clone()
    outputs, state = scan.step(combined[:, 0], inputs[:, 0], carry, carry=carry)
    assert state is carry
    assert torch.equal(carry, expected[1])
    assert torch.equal(outputs, expected[0])


@pytest.mark.parametrize("time", [1, 2])
def test_short_sequences_run(time: int) -> None:
    combined, inputs, initial, terminals = _inputs(time=time)
    result = TorchScan.Config().make()(combined, inputs, initial, terminals)
    assert result.outputs.shape[1] == time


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
    with pytest.raises(ValueError, match="TorchScan"):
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


def test_a_blocks_gradients_agree_with_float64_autograd_in_fp32() -> None:
    config = MinGRUBlock.Config()
    config.channels_hidden = 4
    block = config.make()
    _, inputs, initial, terminals = _inputs(width=4, dtype=torch.float32)
    inputs.requires_grad_()
    outputs, final = block(inputs, initial, terminals)
    assert not final.requires_grad
    grad_outputs = torch.randn_like(outputs)
    outputs.backward(grad_outputs)

    weight = block.proj_gates.weight.detach().double().requires_grad_()
    leaves = (inputs.detach().double().requires_grad_(), weight)
    combined = leaves[0] @ weight.t()
    expected, _ = _reference(combined, leaves[0], initial.double(), terminals.double())
    expected.backward(grad_outputs.double())
    for ours, reference in zip(
        (inputs.grad, block.proj_gates.weight.grad),
        leaves,
        strict=True,
    ):
        assert ours is not None
        assert reference.grad is not None
        torch.testing.assert_close(ours.double(), reference.grad, rtol=1e-4, atol=1e-5)


def test_a_blocks_scan_gradient_is_the_scans_own_backward() -> None:
    """Autograd reaches the gates and the highway input through ``Scan.backward``."""
    config = MinGRUBlock.Config()
    config.channels_hidden = 4
    config.dtype = torch.bfloat16
    block = config.make()
    _, inputs, initial, terminals = _inputs(width=4)
    inputs.requires_grad_()
    initial.requires_grad_()
    outputs, _ = block(inputs, initial, terminals)
    generator = torch.Generator().manual_seed(1)
    grad_outputs = torch.randn(outputs.shape, generator=generator).bfloat16()
    outputs.backward(grad_outputs)

    with torch.no_grad():
        combined = block.proj_gates(inputs)
        forward = block.scan(combined, inputs, initial, terminals)
        expected = block.scan.backward(
            combined,
            inputs,
            forward.states,
            terminals,
            grad_outputs,
        )
        weight = block.proj_gates.weight
        grad_combined = expected.grad_combined.flatten(0, 1)
        grad_weight = torch.mm(grad_combined.t(), inputs.flatten(0, 1))
        grad_inputs = torch.mm(grad_combined, weight) + expected.grad_inputs.flatten(
            0,
            1,
        )
    assert torch.equal(outputs.detach(), forward.outputs)
    assert block.proj_gates.weight.grad is not None
    assert torch.equal(block.proj_gates.weight.grad, grad_weight)
    assert inputs.grad is not None
    assert torch.equal(inputs.grad, grad_inputs.reshape(inputs.shape))
    assert initial.grad is not None
    assert torch.equal(initial.grad, expected.grad_initial)


def test_a_blocks_step_is_its_forward_at_one_time_step() -> None:
    config = MinGRUBlock.Config()
    config.channels_hidden = 4
    config.dtype = torch.bfloat16
    block = config.make()
    _, inputs, initial, _ = _inputs(width=4, time=1)
    with torch.no_grad():
        whole, final = block(inputs, initial, torch.zeros(inputs.shape[:2]))
        outputs, state = block.step(inputs[:, 0], initial)
        carry = initial.clone()
        carried_outputs, carried_state = block.step(inputs[:, 0], initial, carry=carry)
    assert torch.equal(outputs, whole[:, 0])
    assert torch.equal(state, final)
    assert carried_state is carry
    assert torch.equal(carried_outputs, outputs)
    assert torch.equal(carry, state)


def test_min_gru_block_config_pprint(regenerate_golden: bool) -> None:
    config = MinGRUBlock.Config()
    config.channels_hidden = 4
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="min_gru_block",
        config=config,
    )


def test_min_gru_block_bfb(regenerate_b4b: bool) -> None:
    config = MinGRUBlock.Config()
    config.channels_hidden = 2
    _, inputs, initial, terminals = _inputs(dtype=torch.float32)

    def run(module: torch.nn.Module, values: tuple[Tensor, Tensor, Tensor]) -> Tensor:
        assert isinstance(module, MinGRUBlock)
        return module(*values)[0]

    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_CWD / "testdata",
        golden_name="min_gru_block",
        build_module=config.make,
        build_input=lambda: (inputs, initial, terminals),
        seed=0,
        run=run,
    )


def _sequential_min_gru(
    model: MinGRU,
    *,
    inputs: torch.Tensor,
    state: torch.Tensor,
    reset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reimplement the pre-scan per-step loop as an independent oracle."""
    time = inputs.shape[1]
    value = model.input_projection(inputs.float())
    carries: list[torch.Tensor] = []
    for layer_index, layer in enumerate(model.layers):
        combined = layer(value).float()
        hidden, gate, *highway = combined.split(model.channels, dim=-1)
        carry = state[layer_index].float()
        outputs: list[torch.Tensor] = []
        for step in range(time):
            carry = torch.where(reset[:, step, None], 0.0, carry)
            candidate = torch.where(
                hidden[:, step] >= 0,
                hidden[:, step] + 0.5,
                torch.sigmoid(hidden[:, step]),
            )
            carry = torch.lerp(carry, candidate, torch.sigmoid(gate[:, step]))
            if not highway:
                outputs.append(carry)
                continue
            strength = torch.sigmoid(highway[0][:, step])
            outputs.append((1 - strength) * value[:, step] + strength * carry)
        value = torch.stack(outputs, dim=1)
        carries.append(carry)
    return value, torch.stack(carries)


def _inputs(
    *,
    batch: int = 2,
    time: int = 2,
    width: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    combined = torch.randn(batch, time, 3 * width, generator=generator) * 3
    inputs = torch.randn(batch, time, width, generator=generator)
    initial = torch.randn(batch, width, generator=generator)
    terminals = torch.zeros(batch, time)
    terminals[0, 0] = 1.0
    terminals[1, -1] = 1.0
    return combined.to(dtype), inputs.to(dtype), initial.to(dtype), terminals.to(dtype)


# Gate -8.3125 is exact in bf16 and gives z = 2.45e-4, a time constant of 4,000 steps; a
# zero hidden gives the candidate 0.5. From a carry of 1 each step moves it by
# ``z * (0.5 - h)``, at most 2^-13, under half a bf16 ulp just below 1 (2^-9). The exact
# carries are float64, ``[time + 1]``: each step's, then the final one.
def _slow_unit(*, time: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return a slow unit's bf16 gates, inputs and terminals, and its exact carries."""
    combined = torch.zeros(2, time, 9, dtype=torch.bfloat16)
    combined[..., 3:6] = -8.3125
    z = torch.sigmoid(torch.tensor(-8.3125, dtype=torch.float64))
    expected = 0.5 + 0.5 * (1 - z) ** torch.arange(time + 1, dtype=torch.float64)
    return (
        combined,
        torch.zeros(2, time, 3, dtype=torch.bfloat16),
        torch.zeros(2, time),
        expected,
    )


def _reference(
    combined: Tensor,
    inputs: Tensor,
    initial: Tensor,
    terminals: Tensor,
) -> tuple[Tensor, Tensor]:
    """Run the same recurrence in float64 through autograd."""
    hidden, gate, highway = combined.chunk(3, dim=-1)
    state = initial
    outputs: list[Tensor] = []
    for time in range(inputs.shape[1]):
        state = torch.where(terminals[:, time, None] != 0, 0.0, state)
        candidate = torch.where(
            hidden[:, time] >= 0,
            hidden[:, time] + 0.5,
            torch.sigmoid(hidden[:, time]),
        )
        state = torch.lerp(state, candidate, torch.sigmoid(gate[:, time]))
        strength = torch.sigmoid(highway[:, time])
        outputs.append(strength * state + (1 - strength) * inputs[:, time])
    return torch.stack(outputs, dim=1), state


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
    with triton_interpreter(min_gru._kernels):
        forward = min_gru._launch_forward(
            combined,
            inputs,
            initial,
            flags,
            scan=TritonScan,
            block=4,
            num_warps=2,
        )
        backward = min_gru._launch_backward(
            combined,
            inputs,
            forward[2],
            flags,
            grad_outputs,
            scan=TritonScan,
            block=4,
            num_warps=2,
        )
        min_gru._launch_step(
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
    outputs, final, states = min_gru._launch_forward(
        combined,
        inputs,
        initial,
        flags,
        scan=_RecordedScan,
        block=4,
        num_warps=2,
    )
    gradients = min_gru._launch_backward(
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
    min_gru._launch_step(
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


def test_torch_scan_step_matches_the_explicit_three_gate_recurrence() -> None:
    hidden = torch.tensor([[0.25, -0.5, 1.0], [-1.0, 0.75, -0.25]])
    gate = torch.tensor([[-0.75, 0.5, 1.25], [0.25, -1.5, 0.75]])
    highway = torch.tensor([[1.5, -0.25, 0.75], [-1.0, 1.25, 0.5]])
    combined = torch.cat((hidden, gate, highway), dim=-1).to(torch.bfloat16)
    inputs = torch.tensor([[0.5, -1.0, 1.5], [-0.25, 0.75, -1.25]]).bfloat16()
    state = torch.tensor([[-1.5, 0.25, 1.0], [1.25, -0.75, 0.5]]).bfloat16()

    outputs, next_state = TorchScan.Config().make().step(combined, inputs, state)

    hidden32, gate32, highway32 = combined.float().chunk(3, dim=-1)
    candidate = torch.where(hidden32 >= 0, hidden32 + 0.5, torch.sigmoid(hidden32))
    updated = torch.lerp(state.float(), candidate, torch.sigmoid(gate32))
    strength = torch.sigmoid(highway32)
    expected_outputs = strength * updated + (1 - strength) * inputs.float()
    assert torch.equal(outputs, expected_outputs.to(inputs.dtype))
    assert torch.equal(next_state, updated.to(state.dtype))
    assert outputs.dtype == inputs.dtype
    assert next_state.dtype == state.dtype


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


def test_the_kernel_table_binds_each_helper_into_its_callers() -> None:
    """Built once per helper set; an injected helper replaces the default.

    Each jitted kernel names the body it compiles and the jitted helpers its
    globals bind, down to the sigmoid every update calls.
    """
    kernels = min_gru._kernels(_sigmoid_triton=_sigmoid_stub)
    assert min_gru._kernels(_sigmoid_triton=_sigmoid_stub) is kernels
    for kernel, body, update, step in (
        (kernels.forward, "_scan_forward_triton", "_forward_update_triton", "fwd"),
        (kernels.backward, "_scan_backward_triton", "_backward_update_triton", "bwd"),
    ):
        assert _jitted(kernel).fn.__name__ == body, step
        updating = _bound(kernel, update)
        assert updating.fn.__name__ == update, step
        assert _bound(updating, "_sigmoid_triton").fn is not min_gru._sigmoid_triton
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
    plain = min_gru._kernels()
    assert _bound(plain.step, "_sigmoid_triton").fn.__code__ is (
        min_gru._sigmoid_triton.__code__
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
