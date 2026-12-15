from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from types import FunctionType
from typing import Self, override

import warnings

from configgle import Fig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorDeviceMismatchError,
)

import pytest
import torch

from priml.testing.devices import (
    MixedDeviceError,
    OnCuda,
    RealKernel,
    Unchecked,
    UncheckedPlacementError,
    assert_placed_on_accelerator,
    fake_accelerator,
)


class _Offset(nn.Module):
    """Scales its input by a buffer made at build, then adds what ``offset`` makes."""

    class Config(Fig["_Offset"]):
        channels_in: int = -1
        """Input width; -1 means 3."""

        offset: Callable[[Tensor], Tensor] = field(default=torch.zeros_like)
        """Builds the tensor added to the scaled input."""

        @override
        def finalize(self) -> Self:
            if self.channels_in == -1:
                self.channels_in = 3
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.offset = config.offset
        self.scale: Tensor
        # Read back as a number: the build is real, so it may read values.
        scale = torch.ones(config.channels_in) * torch.ones(()).item()
        self.register_buffer("scale", scale)

    @override
    def forward(self, x: Tensor, *rest: Tensor) -> Tensor:
        out = x * self.scale + self.offset(x)
        for extra in rest:
            out = out + extra
        return out


@pytest.mark.parametrize(
    "offset",
    list[Callable[[Tensor], Tensor]](
        [
            lambda x: torch.zeros(x.shape[-1], device=x.device),
            torch.randn_like,
            lambda _: torch.tensor(2.0),
            lambda x: x[..., torch.arange(x.shape[-1])],
        ],
    ),
)
def test_what_a_real_accelerator_accepts_passes(
    offset: Callable[[Tensor], Tensor],
) -> None:
    """The buffer names no device either: moving the module places it."""
    config = _Offset.Config()
    config.offset = offset

    assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    assert config.channels_in == -1


def test_autocast_keyed_on_the_inputs_device_type_passes() -> None:
    def halved(x: Tensor) -> Tensor:
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
            return x * 2

    config = _Offset.Config()
    config.offset = halved
    assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))


@pytest.mark.parametrize(
    "offset",
    list[Callable[[Tensor], Tensor]](
        [
            lambda x: torch.zeros(x.shape[-1]),
            lambda x: torch.zeros(x.shape[-1], device="cpu"),
        ],
    ),
)
def test_a_tensor_made_off_the_accelerator_fails_naming_class_and_operation(
    offset: Callable[[Tensor], Tensor],
) -> None:
    config = _Offset.Config()
    config.offset = offset
    with pytest.raises(MixedDeviceError) as caught:
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    forward = _Offset.forward.__code__
    assert str(caught.value).startswith(
        "_Offset mixes devices in aten::add.Tensor at "
        f"{forward.co_filename}:{forward.co_firstlineno + 2} in _Offset.forward: "
        "Expected all tensors to be on the same device",
    )
    assert isinstance(caught.value.__cause__, FakeTensorDeviceMismatchError)


def test_a_host_convolution_kernel_fails_where_it_is_used() -> None:
    def convolved(x: Tensor) -> Tensor:
        return torch.conv1d(x, torch.ones(4, 2, 3)).sum()

    config = _Offset.Config()
    config.offset = convolved
    with pytest.raises(MixedDeviceError) as caught:
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    code = convolved.__code__
    assert str(caught.value).startswith(
        f"_Offset mixes devices at {code.co_filename}:{code.co_firstlineno + 1} in "
        f"{code.co_qualname}: Expected all tensors to be on the same device",
    )
    assert type(caught.value.__cause__) is RuntimeError


@pytest.mark.parametrize(
    ("offset", "operation", "cause"),
    list[tuple[Callable[[Tensor], Tensor], str, type[Exception]]](
        [
            (
                lambda x: x * x.sum().item(),
                "aten::_local_scalar_dense",
                DataDependentOutputException,
            ),
            (lambda x: x[x > 0].sum(), "aten::nonzero", DynamicOutputShapeException),
        ],
    ),
)
def test_a_forward_that_reads_values_is_reported_as_unchecked(
    offset: Callable[[Tensor], Tensor],
    operation: str,
    cause: type[Exception],
) -> None:
    config = _Offset.Config()
    config.offset = offset
    with pytest.raises(UncheckedPlacementError) as caught:
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    assert isinstance(offset, FunctionType)
    code = offset.__code__
    assert str(caught.value) == (
        f"_Offset cannot be checked on a fake accelerator: {operation} at "
        f"{code.co_filename}:{code.co_firstlineno} in {code.co_qualname} "
        "reads tensor values."
    )
    assert type(caught.value.__cause__) is cause


@pytest.mark.parametrize(
    "offset",
    list[Callable[[Tensor], Tensor]](
        [
            lambda x: torch.autograd.grad(x.sum(), x)[0],
            lambda x: x.sum().backward() or x,
        ],
    ),
)
def test_a_forward_that_differentiates_is_reported_as_unchecked(
    offset: Callable[[Tensor], Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same on a host with a GPU, where the engine would not refuse it."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    config = _Offset.Config()
    config.offset = offset
    with pytest.raises(UncheckedPlacementError) as caught:
        assert_placed_on_accelerator(
            config,
            build_input=lambda: torch.randn(2, 3, requires_grad=True),
        )

    assert isinstance(offset, FunctionType)
    code = offset.__code__
    assert caught.value.operation == "torch.autograd"
    assert str(caught.value) == (
        "_Offset cannot be checked on a fake accelerator: torch.autograd at "
        f"{code.co_filename}:{code.co_firstlineno} in {code.co_qualname} "
        "differentiates, which needs a real device."
    )


def test_a_waiver_naming_autograd_covers_a_forward_that_differentiates() -> None:
    config = _Offset.Config()
    config.offset = lambda x: torch.autograd.grad(x.sum(), x)[0]
    assert_placed_on_accelerator(
        config,
        build_input=lambda: torch.randn(2, 3, requires_grad=True),
        unchecked=Unchecked(
            operation="torch.autograd",
            reason="The offset is its own gradient.",
        ),
    )


def test_autograd_works_again_after_the_fake_accelerator() -> None:
    with fake_accelerator("an offset"):
        pass
    x = torch.ones(3, requires_grad=True)
    assert torch.equal(torch.autograd.grad((x * x).sum(), x)[0], torch.full((3,), 2.0))


def test_a_waiver_naming_the_value_read_passes() -> None:
    config = _Offset.Config()
    config.offset = lambda x: x * x.sum().item()
    assert_placed_on_accelerator(
        config,
        build_input=lambda: torch.randn(2, 3),
        unchecked=Unchecked(
            operation="aten::_local_scalar_dense",
            reason="The offset scales by the input's sum.",
        ),
    )


def test_a_waiver_naming_another_operation_does_not_cover_the_read() -> None:
    config = _Offset.Config()
    config.offset = lambda x: x * x.sum().item()
    with pytest.raises(UncheckedPlacementError) as caught:
        assert_placed_on_accelerator(
            config,
            build_input=lambda: torch.randn(2, 3),
            unchecked=Unchecked(operation="aten::nonzero", reason="No such read."),
        )

    assert caught.value.operation == "aten::_local_scalar_dense"


def test_a_waiver_on_a_forward_that_reads_no_values_is_stale() -> None:
    waiver = Unchecked(operation="aten::nonzero", reason="Offsets were masked.")
    with pytest.raises(ValueError, match="remove the waiver") as caught:
        assert_placed_on_accelerator(
            _Offset.Config(),
            build_input=lambda: torch.randn(2, 3),
            unchecked=waiver,
        )

    assert str(caught.value) == (
        "_Offset ran on the fake accelerator without reading values at "
        "aten::nonzero (Offsets were masked.); remove the waiver."
    )


def test_a_waiver_does_not_cover_mixed_devices() -> None:
    config = _Offset.Config()
    config.offset = lambda x: torch.zeros(x.shape[-1], device="cpu")
    with pytest.raises(MixedDeviceError):
        assert_placed_on_accelerator(
            config,
            build_input=lambda: torch.randn(2, 3),
            unchecked=Unchecked(operation="aten::add.Tensor", reason="Not a read."),
        )


def test_the_fake_accelerator_serves_code_that_is_not_a_module() -> None:
    with fake_accelerator("an offset") as device:
        x = torch.randn(2, 3, device=device)
        assert (x + torch.zeros(3, device=x.device)).device.type == "cuda"
        assert torch.randn(2, 3).cuda().device == x.device
    assert device == torch.device("cuda")

    with (
        pytest.raises(MixedDeviceError, match="an offset mixes devices in aten::add"),
        fake_accelerator("an offset") as device,
    ):
        _ = torch.randn(2, 3, device=device) + torch.zeros(3)


def test_a_host_with_a_gpu_gives_the_same_verdict_and_is_not_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torch would move a one-element constant to a real device and read it back."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    held_a_context = torch.cuda.is_initialized()

    with (
        pytest.raises(UncheckedPlacementError) as caught,
        fake_accelerator("a counter") as device,
    ):
        _ = bool(torch.ones(()).to(device) >= 0)

    assert caught.value.operation == "aten::_local_scalar_dense"
    assert torch.cuda.is_initialized() == held_a_context


def test_real_kernel_holds_only_its_reason() -> None:
    assert RealKernel(reason="A compiled scan.").reason == "A compiled scan."


def test_an_unrelated_failure_propagates_unchanged() -> None:
    def refuse(x: Tensor) -> Tensor:
        raise RuntimeError(f"No offset is defined for {x.shape[-1]} channels.")

    config = _Offset.Config()
    config.offset = refuse
    with pytest.raises(RuntimeError, match="No offset is defined for 3") as caught:
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    assert type(caught.value) is RuntimeError


def test_a_warning_the_forward_raises_itself_is_not_hidden() -> None:
    def warn(x: Tensor) -> Tensor:
        warnings.warn("This offset is retired.", UserWarning, stacklevel=1)
        return torch.zeros_like(x)

    config = _Offset.Config()
    config.offset = warn
    with pytest.warns(UserWarning, match="This offset is retired"):
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))


def test_inputs_are_moved_to_the_accelerator_and_a_tuple_is_splatted() -> None:
    assert_placed_on_accelerator(
        _Offset.Config(),
        build_input=lambda: (torch.randn(2, 3), torch.zeros(3, device="cpu")),
    )


def test_run_replaces_the_default_call() -> None:
    seen: list[tuple[type[nn.Module], str, str]] = []

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        x, extra = inputs
        seen.append((type(module), x.device.type, extra.device.type))
        return torch.as_tensor(module(x))

    assert_placed_on_accelerator(
        _Offset.Config(),
        build_input=lambda: (torch.randn(2, 3), torch.zeros(4)),
        run=run,
    )

    assert seen == [(_Offset, "cuda", "cuda")]


def test_an_op_on_a_cuda_value_stays_on_cuda() -> None:
    value = torch.arange(3.0).as_subclass(OnCuda)

    derived = value[1:] * 2

    assert value.device == torch.device("cuda", 0)
    assert isinstance(derived, OnCuda)
    assert derived.device == torch.device("cuda", 0)


def test_cpu_hands_back_a_plain_host_copy() -> None:
    value = torch.arange(6.0).view(2, 3).as_subclass(OnCuda)

    host = value.cpu()

    assert type(host) is Tensor
    assert host.device == torch.device("cpu")
    assert torch.equal(host, torch.arange(6.0).view(2, 3))
    assert host.data_ptr() != value.data_ptr()


def test_numpy_refuses_unless_forced_as_it_does_for_cuda_memory() -> None:
    value = torch.arange(3.0).as_subclass(OnCuda)

    with pytest.raises(TypeError, match=r"Use Tensor\.cpu"):
        value.numpy()
    assert value.cpu().numpy().tolist() == [0.0, 1.0, 2.0]
    assert value.numpy(force=True).tolist() == [0.0, 1.0, 2.0]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
