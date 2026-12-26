from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from pathlib import Path
from types import FunctionType
from typing import Final, Self, cast, override

import pickle
import warnings

from configgle import Fig
from torch import Tensor, nn
from torch._subclasses.fake_tensor import (
    DataDependentOutputException,
    DynamicOutputShapeException,
    FakeTensorDeviceMismatchError,
)
from torch.nn import functional

import numpy as np
import pytest
import torch

from priml.cost import MixedDeviceError
from priml.testing.devices import (
    CudaMemory,
    DeviceOnly,
    OnCuda,
    RealKernel,
    Unchecked,
    UncheckedPlacementError,
    assert_placed_on_accelerator,
    cpu_cuda_memory,
    fake_accelerator,
    saved_locations,
)


_CWD: Final[Path] = Path(__file__).resolve().parent

GPU_SAVED: Final = _CWD / "testdata" / "gpu_saved.pt"
"""A checkpoint a GPU saved, as ``torch.load`` meets one on any host."""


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


def _convolved(x: Tensor) -> Tensor:
    return torch.conv1d(x, torch.ones(4, 2, 3)).sum()


def _attended(x: Tensor) -> Tensor:
    return functional.scaled_dot_product_attention(
        x,
        torch.ones(4, 3),
        torch.ones(4, 3),
    )


@pytest.mark.parametrize(
    ("offset", "message"),
    [
        (_convolved, "Expected all tensors to be on the same device"),
        (_attended, "Expected query, key, and value to have the same device type"),
    ],
)
def test_a_kernels_own_device_check_fails_where_it_is_used(
    offset: Callable[[Tensor], Tensor],
    message: str,
) -> None:
    config = _Offset.Config()
    config.offset = offset
    with pytest.raises(MixedDeviceError) as caught:
        assert_placed_on_accelerator(config, build_input=lambda: torch.randn(2, 3))

    assert isinstance(offset, FunctionType)
    code = offset.__code__
    assert str(caught.value).startswith(
        f"_Offset mixes devices at {code.co_filename}:{code.co_firstlineno + 1} in "
        f"{code.co_qualname}: {message}",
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


@pytest.mark.parametrize(
    ("read", "operation"),
    list[tuple[Callable[[Tensor], object], str]](
        [
            (Tensor.tolist, "Tensor.tolist"),
            (lambda x: x.tolist(), "aten::_local_scalar_dense"),
            (lambda x: x.numpy(), "Tensor.numpy"),
            (np.asarray, "Tensor.__array__"),
            (lambda x: x.cpu().tolist(), "aten::_local_scalar_dense"),
            (lambda x: x.cpu().numpy(), "Tensor.numpy"),
            (lambda x: x.cpu().sum().item(), "aten::_local_scalar_dense"),
            (lambda x: bool(x.cpu()[0, 0]), "aten::_local_scalar_dense"),
            (lambda x: torch.equal(x.cpu(), x.cpu()), "aten::equal"),
            (lambda x: torch.zeros(2, 3).copy_(x), "aten::copy_"),
            (lambda x: torch.zeros(2, 3).fill_(x[0, 0]), "aten::fill_.Tensor"),
            (
                lambda x: torch.zeros(3).index_put_((x[0].long(),), torch.ones(3)),
                "aten::index_put_",
            ),
        ],
    ),
    ids=[
        "unbound tolist",
        "tolist",
        "numpy",
        "asarray",
        "host tolist",
        "host numpy",
        "host item",
        "host bool",
        "host equal",
        "copy into host",
        "fill a host tensor",
        "host write at accelerator indices",
    ],
)
def test_a_read_of_an_accelerator_value_is_unchecked_on_either_side(
    read: Callable[[Tensor], object],
    operation: str,
) -> None:
    """A copy to the host holds the accelerator's values, which no fake tensor has."""
    with (
        pytest.raises(UncheckedPlacementError) as caught,
        fake_accelerator("a read") as device,
    ):
        read(torch.ones(2, 3, device=device))

    assert caught.value.operation == operation
    assert str(caught.value).startswith(
        f"a read cannot be checked on a fake accelerator: {operation} at ",
    )


@pytest.mark.parametrize(
    ("write", "operation"),
    list[tuple[Callable[[Tensor], object], str]](
        [
            (lambda x: torch.zeros(2, 3).add_(x), "aten::add_.Tensor"),
            (lambda x: torch.add(x, 1, out=torch.zeros(2, 3)), "aten::add.out"),
        ],
    ),
    ids=["in place", "out"],
)
def test_a_host_write_a_real_accelerator_refuses_is_a_mix(
    write: Callable[[Tensor], object],
    operation: str,
) -> None:
    """Measured on a GPU: only a copy or an indexed write lands on the host."""
    with (
        pytest.raises(MixedDeviceError, match=f"a write mixes devices in {operation}"),
        fake_accelerator("a write") as device,
    ):
        write(torch.ones(2, 3, device=device))


def test_a_0dim_value_fills_a_tensor_on_any_device() -> None:
    """Measured on a GPU: ``fill_`` reads a 0-dim value from another device."""
    with fake_accelerator("a fill") as device:
        x = torch.ones(2, 3, device=device)
        filled = x.cpu().fill_(x[0, 1])

    assert (filled.device, filled.shape) == (torch.device("cpu"), (2, 3))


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


def test_the_fake_accelerator_is_the_current_cuda_device() -> None:
    current_device = torch.cuda.current_device
    with fake_accelerator("a sum") as device:
        current = torch.device("cuda", torch.cuda.current_device())
        total = torch.ones(2, 3).to(current) + torch.ones(3, device=device)

    assert total.device == torch.device("cuda", 0)
    assert torch.cuda.current_device is current_device


@pytest.mark.parametrize(
    ("index", "message"),
    list[tuple[Callable[[torch.device], object], str]](
        [
            (
                lambda cuda: torch.arange(4.0)[torch.tensor([0, 2], device=cuda)],
                (
                    "indices should be either on cpu or on the same device as the "
                    "indexed tensor (cpu)"
                ),
            ),
            (
                lambda cuda: torch.arange(4.0)[
                    torch.tensor([True, False, True, False], device=cuda)
                ],
                (
                    "indices should be either on cpu or on the same device as the "
                    "indexed tensor (cpu)"
                ),
            ),
            (
                lambda cuda: torch.arange(4.0, device=cuda).index_put_(
                    (torch.tensor([0, 2]),),
                    torch.ones(2),
                ),
                (
                    "Expected all tensors to be on the same device, but found at least "
                    "two devices, cuda:0 and cpu!"
                ),
            ),
        ],
    ),
    ids=["index", "mask", "values"],
)
def test_indexing_refuses_the_device_mixes_a_real_accelerator_refuses(
    index: Callable[[torch.device], object],
    message: str,
) -> None:
    """A read's index or a write's values on the wrong device, measured on a GPU."""
    with (
        pytest.raises(MixedDeviceError) as caught,
        fake_accelerator("an index") as device,
    ):
        _ = index(device)

    assert str(caught.value).endswith(message)
    assert type(caught.value.__cause__) is RuntimeError


@pytest.mark.parametrize(
    "index",
    list[Callable[[torch.device], object]](
        [
            lambda cuda: torch.arange(6.0, device=cuda).view(2, 3)[
                :,
                torch.tensor([0, 2]),
            ],
            lambda cuda: torch.arange(4.0, device=cuda).index_put_(
                (torch.tensor([0, 2]),),
                torch.tensor(1.0),
            ),
        ],
    ),
    ids=["host index", "0-dim values"],
)
def test_indexing_accepts_the_device_mixes_a_real_accelerator_accepts(
    index: Callable[[torch.device], object],
) -> None:
    """Host indices and 0-dim values cross devices on a GPU."""
    with fake_accelerator("an index") as device:
        _ = index(device)


@pytest.mark.parametrize(
    "operation",
    list[Callable[[Tensor, Tensor], Tensor]](
        [
            lambda x, bound: torch.clamp(x, bound, bound),
            lambda x, bound: x.clamp(min=bound),
            lambda x, bound: x.clamp(max=bound),
            lambda x, bound: x.clamp_(min=bound),
            lambda x, bound: x.clamp_min(bound),
            lambda x, bound: x.clamp_max(bound),
            lambda x, bound: x.clamp_min_(bound),
            lambda x, bound: x.clamp_max_(bound),
            torch.logaddexp,
            torch.logaddexp2,
        ],
    ),
)
def test_a_0dim_host_value_is_refused_where_a_real_accelerator_refuses_it(
    operation: Callable[[Tensor, Tensor], Tensor],
) -> None:
    """Measured on a GPU: most operations take one, and these do not."""
    with fake_accelerator("a bound") as device:
        x = torch.ones(2, 3, device=device)
        assert operation(x, torch.tensor(0.5, device=device)).device == x.device
        assert torch.maximum(x, torch.tensor(0.5)).device == x.device
    with (
        pytest.raises(
            MixedDeviceError,
            match=r"Expected all .* two devices, cuda:0 and cpu!",
        ),
        fake_accelerator("a bound") as device,
    ):
        operation(torch.ones(2, 3, device=device), torch.tensor(0.5))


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


def test_host_work_inside_runs_for_real_and_a_module_built_there_moves() -> None:
    """A module built inside the fake accelerator is on the host, as in a real run."""
    with fake_accelerator("a linear") as device:
        linear = nn.Linear(2, 3)
        built = type(linear.weight.data)
        total = torch.ones(3).sum().item()
        listed = torch.ones(3).tolist()
        array = torch.ones(3).numpy()
        out = linear.to(device)(torch.ones(4, 2, device=device))

    assert built is Tensor
    assert total == 3.0
    assert listed == [1.0, 1.0, 1.0]
    assert array.tolist() == [1.0, 1.0, 1.0]
    assert out.device == torch.device("cuda", 0)


def test_a_tensor_made_from_data_in_inference_mode_lands_on_the_accelerator() -> None:
    held_a_context = torch.cuda.is_initialized()
    with fake_accelerator("a mean") as device:
        x = torch.ones(3, device=device)
        with torch.inference_mode():
            made = x.new_tensor(3.0)

    assert made.device == x.device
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


@pytest.mark.parametrize(
    ("cuda_built", "message", "skips"),
    [
        (False, "PyTorch is not linked with support for cuda devices", True),
        (False, "No offset is defined for 3 channels.", False),
        (True, "PyTorch is not linked with support for cuda devices", False),
    ],
)
def test_a_torch_without_cuda_skips_only_on_its_own_refusal(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_built: bool,
    message: str,
    skips: bool,
) -> None:
    monkeypatch.setattr(torch.backends.cuda, "is_built", lambda: cuda_built)
    expected = pytest.skip.Exception if skips else RuntimeError
    with pytest.raises(expected) as caught, fake_accelerator("Probe"):
        raise RuntimeError(message)
    if skips:
        assert str(caught.value) == (
            "torch built without CUDA: the fake accelerator needs CUDA's autograd "
            "device guard; runs on Linux"
        )
    else:
        assert str(caught.value) == message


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


@pytest.mark.parametrize("device", ["mps", "cuda:1"])
def test_device_only_names_its_device_and_leaves_the_model_where_it_was_built(
    device: str,
) -> None:
    model = nn.Linear(2, 3)
    strategy = DeviceOnly.Config(device=device).make()

    assert strategy(model) is model
    assert strategy.device == torch.device(device)
    assert model.weight.device == torch.device("cpu")


def test_device_only_names_the_meta_device_by_default() -> None:
    assert DeviceOnly.Config().make().device == torch.device("meta")


@pytest.mark.gpu_torch_cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_the_gpu_saved_fixture_is_minted_on_a_gpu(regenerate_b4b: bool) -> None:
    """Writes the fixture when missing or under ``--regenerate-b4b``, else checks it."""
    if regenerate_b4b or not GPU_SAVED.is_file():
        torch.save({"weight": torch.arange(6.0, device="cuda").view(2, 3)}, GPU_SAVED)

    assert saved_locations(GPU_SAVED) == {"cuda:0"}


def test_cuda_memory_calls_answer_from_the_asked_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host, meta = torch.device("cpu"), torch.device("meta")
    memory = cpu_cuda_memory(
        monkeypatch,
        {
            host: CudaMemory(free=2, total=3, peak=5, reserved=7),
            meta: CudaMemory(free=11, total=13),
        },
    )
    assert torch.cuda.mem_get_info(meta) == (11, 13)
    assert torch.cuda.mem_get_info(host) == (2, 3)
    assert torch.cuda.memory_stats(host) == {
        "allocated_bytes.all.peak": 5,
        "reserved_bytes.all.current": 7,
    }
    torch.cuda.reset_peak_memory_stats(meta)
    torch.cuda.reset_peak_memory_stats(host)
    assert memory.reset == [meta, host]
    assert CudaMemory() == CudaMemory(free=0, total=0, peak=0, reserved=0)


def test_saved_locations_names_each_storages_device_on_any_host(tmp_path: Path) -> None:
    host = tmp_path / "host.pt"
    torch.save({"bias": torch.arange(2.0)}, host)

    assert saved_locations(GPU_SAVED) == {"cuda:0"}
    assert saved_locations(host) == {"cpu"}
    stored = cast(
        dict[str, Tensor],
        torch.load(GPU_SAVED, map_location="cpu", weights_only=True),
    )
    assert torch.equal(stored["weight"], torch.arange(6.0).view(2, 3))


def test_saved_locations_runs_no_code_from_the_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "pickled.pt"
    torch.save({"config": _Offset.Config()}, path)
    with pytest.raises(pickle.UnpicklingError):
        saved_locations(path)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
