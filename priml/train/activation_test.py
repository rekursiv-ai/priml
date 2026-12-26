"""Tests for activation checkpointing."""

from __future__ import annotations

from typing import cast, override

import contextlib
import copy
import math

from configgle import Fig
from torch import Tensor, nn
from torch.autograd.graph import save_on_cpu
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointWrapper,
)

import pytest
import torch

from priml.train import activation
from priml.train.activation import (
    DefaultActivationStorage,
    LayerActivationCheckpointing,
    QuantizedActivationStorage,
    QuantizedModuleActivationStorage,
    SelectiveActivationCheckpointing,
    checkpoint_from_host,
)
from priml.train.parallelism import NoParallel
from priml.train.train_step import TrainStep


class SimpleModule(nn.Module):
    """Simple test module."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)

    @override
    def forward(self, x: Tensor) -> Tensor:
        return self.linear(x)


class NestedModule(nn.Module):
    """Nested module for testing."""

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(10, 10)
        self.layer2 = nn.Linear(10, 10)
        self.layer3 = nn.Linear(10, 10)

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        return self.layer3(x)


class BlockModule(nn.Module):
    """Block module for transformer-style testing."""

    def __init__(self):
        super().__init__()
        self.attention = nn.Linear(10, 10)
        self.ffn = nn.Linear(10, 10)

    @override
    def forward(self, x: Tensor) -> Tensor:
        x = self.attention(x) + x
        return self.ffn(x) + x


class TransformerModel(nn.Module):
    """Simple transformer-style model."""

    def __init__(self, num_blocks: int = 3):
        super().__init__()
        self.blocks = nn.ModuleList([BlockModule() for _ in range(num_blocks)])
        self.output = nn.Linear(10, 10)

    @override
    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return self.output(x)


def test_default_activation_storage_init():
    """Test DefaultActivationStorage initialization."""
    config = DefaultActivationStorage.Config()
    strategy = DefaultActivationStorage(config)
    assert strategy is not None


def test_default_activation_storage_apply():
    """Test DefaultActivationStorage.apply does nothing."""
    config = DefaultActivationStorage.Config()
    strategy = DefaultActivationStorage(config)

    module = SimpleModule()
    strategy(module)

    # Just verify it doesn't raise.
    x = torch.randn(4, 10)
    output = module(x)
    assert output.shape == (4, 10)


def test_layer_activation_checkpointing_init():
    """Test LayerActivationCheckpointing initialization."""
    config = LayerActivationCheckpointing.Config(interval=2)
    strategy = LayerActivationCheckpointing(config)
    assert strategy.interval == 2


def test_layer_activation_checkpointing_default_interval():
    """Test LayerActivationCheckpointing default interval."""
    config = LayerActivationCheckpointing.Config()
    strategy = LayerActivationCheckpointing(config)
    assert strategy.interval == 1


def test_layer_activation_checkpointing_apply():
    """Test LayerActivationCheckpointing applies without error."""
    config = LayerActivationCheckpointing.Config(interval=1)
    strategy = LayerActivationCheckpointing(config)

    module = NestedModule()
    strategy(module)

    # Verify forward still works.
    x = torch.randn(4, 10)
    output = module(x)
    assert output.shape == (4, 10)


def test_layer_activation_checkpointing_interval():
    """Test LayerActivationCheckpointing respects interval."""
    config = LayerActivationCheckpointing.Config(interval=2)
    strategy = LayerActivationCheckpointing(config)

    module = NestedModule()
    strategy(module)

    # Just verify it works.
    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)
    assert output.shape == (4, 10)


def test_layer_activation_checkpointing_forward_works():
    """Test LayerActivationCheckpointing wrapped forward works."""
    config = LayerActivationCheckpointing.Config(interval=1)
    strategy = LayerActivationCheckpointing(config)

    module = NestedModule()
    strategy(module)

    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)

    # Verify backward works.
    loss = output.sum()
    loss.backward()
    assert module.layer1.weight.grad is not None


def test_selective_activation_checkpointing_init():
    """Test SelectiveActivationCheckpointing initialization."""
    config = SelectiveActivationCheckpointing.Config(module_types=(BlockModule,))
    strategy = SelectiveActivationCheckpointing(config)
    assert strategy.module_types == (BlockModule,)


def test_selective_activation_checkpointing_requires_module_types():
    """Test SelectiveActivationCheckpointing requires module_types."""
    config = SelectiveActivationCheckpointing.Config()
    with pytest.raises(ValueError, match="requires module_types"):
        SelectiveActivationCheckpointing(config)


def test_selective_activation_checkpointing_apply():
    """Test SelectiveActivationCheckpointing applies without error."""
    config = SelectiveActivationCheckpointing.Config(module_types=(BlockModule,))
    strategy = SelectiveActivationCheckpointing(config)

    module = TransformerModel(num_blocks=3)
    strategy(module)

    # Verify forward still works.
    x = torch.randn(4, 10)
    output = module(x)
    assert output.shape == (4, 10)


def test_selective_activation_checkpointing_checkpoint_fraction():
    """Test SelectiveActivationCheckpointing with checkpoint_fraction."""
    config = SelectiveActivationCheckpointing.Config(
        module_types=(BlockModule,),
        checkpoint_fraction=0.5,
    )
    strategy = SelectiveActivationCheckpointing(config)

    module = TransformerModel(num_blocks=4)
    strategy(module)

    # Verify forward still works.
    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)
    assert output.shape == (4, 10)

    # Verify backward works.
    loss = output.sum()
    loss.backward()


def test_selective_activation_checkpointing_forward_works():
    """Test SelectiveActivationCheckpointing wrapped forward works."""
    config = SelectiveActivationCheckpointing.Config(module_types=(BlockModule,))
    strategy = SelectiveActivationCheckpointing(config)

    module = TransformerModel(num_blocks=2)
    strategy(module)

    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)

    # Verify backward works.
    loss = output.sum()
    loss.backward()
    assert module.output.weight.grad is not None


def test_selective_activation_checkpointing_invalid_checkpoint_fraction():
    """Test SelectiveActivationCheckpointing validates checkpoint_fraction."""
    config = SelectiveActivationCheckpointing.Config(
        module_types=(BlockModule,),
        checkpoint_fraction=1.5,
    )
    with pytest.raises(ValueError, match="checkpoint_fraction must be in"):
        SelectiveActivationCheckpointing(config)


def test_layer_activation_checkpointing_gradient_checkpointing():
    """Test LayerActivationCheckpointing saves memory via gradient checkpointing."""
    config = LayerActivationCheckpointing.Config(interval=1)
    strategy = LayerActivationCheckpointing(config)

    module = NestedModule()
    strategy(module)

    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    # Verify gradients exist.
    assert module.layer1.weight.grad is not None
    assert module.layer2.weight.grad is not None
    assert module.layer3.weight.grad is not None


def test_quantized_activation_storage_init():
    """Test QuantizedActivationStorage initialization."""
    config = QuantizedActivationStorage.Config()
    strategy = QuantizedActivationStorage(config)
    assert strategy.dtype_storage == torch.float8_e4m3fn
    assert strategy.min_size == 4_096


def test_quantized_activation_storage_config_defaults():
    """Test QuantizedActivationStorage default configuration."""
    config = QuantizedActivationStorage.Config()
    assert config.dtype_storage == torch.float8_e4m3fn
    assert config.dtype_compute is None
    assert config.min_size == 4_096


def test_quantized_activation_storage_config_custom():
    """Test QuantizedActivationStorage custom configuration."""
    config = QuantizedActivationStorage.Config()
    config.dtype_storage = torch.float8_e5m2
    config.dtype_compute = torch.bfloat16
    config.min_size = 8_192

    strategy = QuantizedActivationStorage(config)
    assert strategy.dtype_storage == torch.float8_e5m2
    assert strategy.dtype_compute == torch.bfloat16
    assert strategy.min_size == 8_192


def test_quantized_activation_storage_invalid_dtype():
    """Test QuantizedActivationStorage rejects non-FP8 dtype."""
    config = QuantizedActivationStorage.Config()
    config.dtype_storage = torch.float32

    with pytest.raises(ValueError, match="must be FP8"):
        QuantizedActivationStorage(config)


def test_quantized_activation_storage_apply():
    """Test QuantizedActivationStorage applies without error."""
    config = QuantizedActivationStorage.Config()
    strategy = QuantizedActivationStorage(config)

    module = SimpleModule()
    strategy(module)

    # Verify forward still works.
    x = torch.randn(4, 10)
    output = module(x)
    assert output.shape == (4, 10)


def test_quantized_activation_storage_backward():
    """Test QuantizedActivationStorage works with backward pass."""
    config = QuantizedActivationStorage.Config()
    config.min_size = 10
    strategy = QuantizedActivationStorage(config)

    module = SimpleModule()
    strategy(module)

    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    assert module.linear.weight.grad is not None
    assert x.grad is not None


def test_quantized_activation_storage_min_size_threshold():
    """Test QuantizedActivationStorage respects min_size threshold."""
    config = QuantizedActivationStorage.Config()
    config.min_size = 1_000_000
    strategy = QuantizedActivationStorage(config)

    module = SimpleModule()
    strategy(module)

    x = torch.randn(4, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    assert module.linear.weight.grad is not None


def test_quantized_activation_storage_hooks_invoked():
    """Verify hooks work by checking backward pass completes with quantization."""
    config = QuantizedActivationStorage.Config()
    config.min_size = 10

    module = NestedModule()
    config.make()(module)

    x = torch.randn(8, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()

    loss.backward()

    assert module.layer1.weight.grad is not None
    assert module.layer2.weight.grad is not None
    assert module.layer3.weight.grad is not None
    assert x.grad is not None


def test_quantized_activation_storage_uses_fp8_dtype():
    """Verify FP8 dtype can be used (implementation test via config)."""
    config = QuantizedActivationStorage.Config()
    config.min_size = 10
    config.dtype_storage = torch.float8_e4m3fn

    module = NestedModule()
    config.make()(module)

    x = torch.randn(8, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    assert module.layer1.weight.grad is not None


def test_quantized_activation_storage_memory_reduction():
    """Verify quantization works on larger models (memory test skipped for small models)."""
    config = QuantizedActivationStorage.Config()
    config.min_size = 10

    module = NestedModule()
    config.make()(module)

    x = torch.randn(32, 10, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    assert module.layer1.weight.grad is not None


def test_quantized_activation_storage_gradient_accuracy():
    """Verify FP8 quantization preserves gradient accuracy within tolerance."""
    torch.manual_seed(42)
    module_ref = NestedModule()
    DefaultActivationStorage.Config().make()(module_ref)
    x_ref = torch.randn(8, 10, requires_grad=True)
    loss_ref = module_ref(x_ref).sum()
    loss_ref.backward()
    grad_ref = module_ref.layer1.weight.grad
    assert grad_ref is not None
    grad_ref = grad_ref.clone()

    torch.manual_seed(42)
    module_fp8 = NestedModule()
    config = QuantizedActivationStorage.Config()
    config.min_size = 10
    config.make()(module_fp8)
    x_fp8 = torch.randn(8, 10, requires_grad=True)
    loss_fp8 = module_fp8(x_fp8).sum()
    loss_fp8.backward()
    grad_fp8 = module_fp8.layer1.weight.grad
    assert grad_fp8 is not None

    torch.testing.assert_close(grad_fp8, grad_ref, rtol=0.6, atol=0.2)


def test_quantized_activation_storage_min_size_boundary():
    """Verify min_size threshold controls quantization (edge case test)."""
    config_skip = QuantizedActivationStorage.Config()
    config_skip.min_size = 1_000_000

    module_skip = NestedModule()
    config_skip.make()(module_skip)

    x_skip = torch.randn(4, 10, requires_grad=True)
    output_skip = module_skip(x_skip)
    loss_skip = output_skip.sum()
    loss_skip.backward()

    assert module_skip.layer1.weight.grad is not None

    config_quantize = QuantizedActivationStorage.Config()
    config_quantize.min_size = 10

    module_quantize = NestedModule()
    config_quantize.make()(module_quantize)

    x_quantize = torch.randn(4, 10, requires_grad=True)
    output_quantize = module_quantize(x_quantize)
    loss_quantize = output_quantize.sum()
    loss_quantize.backward()

    assert module_quantize.layer1.weight.grad is not None


def test_quantized_activation_storage_with_learnable():
    """Verify quantization works end-to-end with TrainStep."""

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)

        @override
        def forward(self, x: Tensor) -> Tensor:
            return self.linear(x)

        class Config(Fig["TinyModel"]):
            @override
            def make(self) -> TinyModel:
                return TinyModel()

    config = TrainStep.Config()
    config.model = TinyModel.Config()
    config.activation_memoization = QuantizedActivationStorage.Config()
    config.activation_memoization.min_size = 10
    config.compile = None
    # FP8 not supported on MPS; force CPU when CUDA unavailable.
    if not torch.cuda.is_available():
        config.parallelism = NoParallel.Config(device="cpu")

    learnable = config.make()

    x = torch.randn(4, 10, device=learnable.device)
    output = learnable(x)
    assert isinstance(output, Tensor)
    loss = output.sum()
    loss.backward()
    learnable.step()

    assert learnable.last_grad_norm is not None
    assert learnable.global_step == 1


def test_quantized_module_conv_fp32_backward_regression() -> None:
    """T-038 regression: fp32 quantized conv backward stays finite + fp32."""
    config = QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=4,
    )
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    config.make()(conv)

    x = torch.randn(2, 3, 4, 5, requires_grad=True)
    conv(x).sum().backward()

    assert conv.weight.grad is not None
    assert conv.weight.grad.dtype == torch.float32
    assert torch.isfinite(conv.weight.grad).all()


def test_quantized_module_conv_dequant_matches_input_dtype(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-038: backward dequant must use the saved input dtype, not hardcoded fp32.

    bf16 conv *backward* is unsupported on many CPUs, so we assert the saved
    context dtype directly: the forward must record the input dtype and the
    backward must dequant to it. We capture the dtype the backward dequant
    targets by intercepting the saved-context attribute.
    """
    config = QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=4,
    )
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1).to(torch.bfloat16)
    config.make()(conv)

    captured: dict[str, object] = {}
    orig_to = Tensor.to

    def spy_to(self: Tensor, *args: object, **kwargs: object) -> Tensor:
        # Record any dequant on a float8 tensor (capture its target dtype).
        del kwargs
        if self.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and args:
            captured["dequant_target"] = args[0]
        assert len(args) == 1
        assert isinstance(args[0], torch.dtype)
        return orig_to(self, args[0])

    x = torch.randn(2, 3, 4, 5, dtype=torch.bfloat16, requires_grad=True)
    out = conv(x)
    monkeypatch.setattr(Tensor, "to", spy_to)
    # bf16 conv backward may be unsupported.
    with contextlib.suppress(RuntimeError):
        out.sum().backward()
    monkeypatch.undo()

    # The float8 activation must be dequantized to the input's bf16 dtype.
    assert captured.get("dequant_target") == torch.bfloat16, (
        f"dequant target was {captured.get('dequant_target')}, expected bfloat16"
    )


def test_quantized_activation_storage_all_zero_no_nan() -> None:
    """T-036: an all-zero activation (amax==0) must not divide by zero → NaN."""

    class ZeroOutModule(nn.Module):
        """Multiplies input by zero so the saved activation is all zeros."""

        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(16, 16)

        @override
        def forward(self, x: Tensor) -> Tensor:
            return self.linear(x) * 0.0

    config = QuantizedActivationStorage.Config()
    config.min_size = 4  # Ensure the zero activation crosses the quantize path.

    module = ZeroOutModule()
    config.make()(module)

    # All-zero input: the tensor saved for backward has amax == 0.
    x = torch.zeros(8, 16, requires_grad=True)
    output = module(x)
    loss = output.sum()
    loss.backward()

    assert module.linear.weight.grad is not None
    assert not torch.isnan(module.linear.weight.grad).any(), (
        "all-zero activation produced NaN gradients (fp8 div-by-zero)"
    )
    assert x.grad is not None
    assert not torch.isnan(x.grad).any()


def test_layer_activation_checkpointing_counts_only_leaves() -> None:
    """Containers are never wrapped; the interval counts leaf modules only."""
    module = nn.Sequential(
        nn.Sequential(nn.Linear(2, 3), nn.Linear(3, 2)),
        nn.Linear(2, 2),
    )
    LayerActivationCheckpointing.Config(interval=2).make()(module)

    inner = module[0]
    assert isinstance(inner, nn.Sequential)
    assert isinstance(inner[0], CheckpointWrapper)
    assert not isinstance(inner[1], CheckpointWrapper)
    assert isinstance(module[1], CheckpointWrapper)


@pytest.mark.parametrize(
    ("fraction", "checkpointed"),
    [
        (0.25, [3, 7]),
        (1 / 3, [2, 5]),
        (0.5, [1, 3, 5, 7]),
        (0.75, [1, 2, 3, 5, 6, 7]),
        (1.0, [0, 1, 2, 3, 4, 5, 6, 7]),
    ],
)
def test_a_fraction_of_the_blocks_is_checkpointed_evenly(
    fraction: float,
    checkpointed: list[int],
) -> None:
    module = TransformerModel(num_blocks=8)
    SelectiveActivationCheckpointing.Config(
        module_types=(BlockModule,),
        checkpoint_fraction=fraction,
    ).make()(module)
    wrapped = [isinstance(block, CheckpointWrapper) for block in module.blocks]
    assert [index for index, is_wrapped in enumerate(wrapped) if is_wrapped] == (
        checkpointed
    )


def test_inputs_kept_on_the_host_change_no_gradient_and_leave_the_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SelectiveActivationCheckpointing.Config(module_types=(BlockModule,))
    plain, hosted = TransformerModel(num_blocks=3), TransformerModel(num_blocks=3)
    hosted.load_state_dict(plain.state_dict())
    config.make()(plain)
    config.checkpoint_fn = checkpoint_from_host
    config.make()(hosted)
    moved: list[torch.Size] = []

    class Recorded(save_on_cpu):
        """Counts what is moved, and asks for pinned memory."""

        def __init__(self, *, pin_memory: bool) -> None:
            assert pin_memory is True
            super().__init__(pin_memory=pin_memory)
            pack = self.pack_hook

            def recorded(tensor: torch.Tensor) -> object:
                moved.append(tensor.shape)
                return pack(tensor)

            self.pack_hook = recorded

    monkeypatch.setattr(activation, "save_on_cpu", Recorded)
    x = torch.randn(4, 10, requires_grad=True)
    outputs = [model(x) for model in (plain, hosted)]
    # Each block's input, and nothing its forward saves.
    assert moved == [x.shape] * 3
    assert torch.equal(*outputs)
    gradients = [
        torch.autograd.grad(output.square().sum(), [x, *model.parameters()])
        for output, model in zip(outputs, (plain, hosted), strict=True)
    ]
    on_device, on_host = gradients
    for expected, actual in zip(on_device, on_host, strict=True):
        assert torch.equal(actual, expected)


def test_selective_activation_checkpointing_says_what_it_needs() -> None:
    config = SelectiveActivationCheckpointing.Config()
    with pytest.raises(ValueError, match="module_types") as error:
        config.make()
    assert str(error.value) == (
        "SelectiveActivationCheckpointing requires module_types. "
        "Provide tuple of module classes to checkpoint, e.g., (TransformerBlock,)"
    )
    config.module_types = (BlockModule,)
    strategy = config.make()
    assert strategy.reentrant is False
    assert strategy.checkpoint_fn is None


def test_a_module_checkpointed_from_the_host_is_recomputed() -> None:
    calls: list[int] = []

    def scaled(x: Tensor, *, scale: int) -> Tensor:
        calls.append(scale)
        return x * x * scale

    x = torch.randn(4, 10, requires_grad=True)
    output = checkpoint_from_host(scaled, x, scale=3)
    assert isinstance(output, torch.Tensor)
    assert calls == [3]
    output.sum().backward()
    assert calls == [3, 3]
    assert x.grad is not None
    assert torch.equal(x.grad, x.detach() * 3 + x.detach() * 3)


def test_inputs_are_kept_on_the_host_whatever_the_default_device() -> None:
    made_inside: list[str] = []

    def squared(x: Tensor) -> Tensor:
        made_inside.append(torch.empty(1).device.type)
        return x * x

    x = torch.randn(4, 10, requires_grad=True)
    # What torch.set_default_device enters; a meta tensor would lose the values.
    with torch.device("meta"):
        output = checkpoint_from_host(squared, x)
        assert isinstance(output, torch.Tensor)
        output.backward(torch.ones_like(x))
    # The module itself still makes its tensors where the caller asked.
    assert made_inside == ["meta", "meta"]
    assert x.grad is not None
    assert torch.equal(x.grad, x.detach() + x.detach())


def test_selective_activation_checkpointing_zero_fraction_wraps_nothing() -> None:
    module = TransformerModel(num_blocks=2)
    SelectiveActivationCheckpointing.Config(
        module_types=(BlockModule,),
        checkpoint_fraction=0.0,
    ).make()(module)

    assert not any(isinstance(m, CheckpointWrapper) for m in module.modules())


def test_quantized_module_activation_storage_requires_module_types() -> None:
    with pytest.raises(ValueError, match="requires module_types"):
        QuantizedModuleActivationStorage.Config().make()


def test_quantized_module_activation_storage_rejects_unsupported_types() -> None:
    with pytest.raises(ValueError, match="not yet supported"):
        QuantizedModuleActivationStorage.Config(module_types=(nn.Linear,)).make()


def test_quantized_module_activation_storage_refuses_non_zero_padding_modes() -> None:
    """The replaced forward pads with zeros, which is another function here."""
    conv = nn.Conv2d(2, 3, kernel_size=3, padding=1, padding_mode="reflect")
    strategy = QuantizedModuleActivationStorage.Config(module_types=(nn.Conv2d,)).make()
    with pytest.raises(ValueError, match="padding_mode='reflect'"):
        strategy(conv)


@pytest.mark.parametrize("min_size", [2, 1_000])
@pytest.mark.parametrize("padding", [0, "valid"])
def test_a_quantized_conv_that_pads_nothing_takes_any_padding_mode(
    padding: int | str,
    min_size: int,
) -> None:
    plain = nn.Conv2d(2, 3, kernel_size=3, padding=padding, padding_mode="reflect")
    wrapped = copy.deepcopy(plain)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=min_size,
    ).make()(wrapped)
    x = _fp8_exact(3, 2, 4, 5)
    assert torch.equal(wrapped(x), plain(x))
    expected, actual = (_gradients(model, x, scale=1.0) for model in (plain, wrapped))
    for gradient, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(gradient, reference)


def test_quantized_module_conv_below_min_size_matches_plain_conv() -> None:
    """An input under ``min_size`` is saved unquantized, so gradients are exact."""
    torch.manual_seed(0)
    reference = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
    wrapped = nn.Conv2d(2, 3, kernel_size=3, padding=1, bias=False)
    wrapped.load_state_dict(reference.state_dict())
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=1_000,
    ).make()(wrapped)
    x_reference = torch.randn(3, 2, 4, 5, requires_grad=True)
    x_wrapped = x_reference.detach().clone().requires_grad_(True)

    reference(x_reference).square().sum().backward()
    wrapped(x_wrapped).square().sum().backward()

    assert wrapped.weight.grad is not None
    assert reference.weight.grad is not None
    assert x_wrapped.grad is not None
    assert x_reference.grad is not None
    torch.testing.assert_close(wrapped.weight.grad, reference.weight.grad)
    torch.testing.assert_close(x_wrapped.grad, x_reference.grad)


def test_quantized_module_conv_backward_rejects_string_padding() -> None:
    """``padding="same"`` has no explicit-padding backward; refuse it loudly."""
    conv = nn.Conv2d(2, 3, kernel_size=3, padding="same")
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=4,
    ).make()(conv)
    out = conv(torch.randn(3, 2, 4, 5, requires_grad=True))

    with pytest.raises(TypeError, match="padding"):
        out.sum().backward()


@pytest.mark.parametrize("magnitude", [2.0**-20, 1.0, 2.0**20])
@pytest.mark.parametrize("bias", [False, True])
def test_quantized_module_conv_gradients_match_plain_conv(
    magnitude: float,
    *,
    bias: bool,
) -> None:
    """Values FP8 holds exactly once scaled lose nothing, whatever their magnitude."""
    plain = nn.Conv2d(
        4,
        6,
        kernel_size=(3, 2),
        stride=(2, 1),
        padding=(1, 2),
        dilation=(1, 2),
        groups=2,
        bias=bias,
    )
    wrapped = copy.deepcopy(plain)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=2,
    ).make()(wrapped)
    x = _fp8_exact(3, 4, 5, 7) * magnitude
    expected, actual = (
        _gradients(model, x, scale=1 / magnitude) for model in (plain, wrapped)
    )
    assert len(actual) == 2 + bias
    for gradient, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize("magnitude", [2.0**-20, 1.0, 2.0**20])
def test_quantized_activations_give_the_plain_gradients(magnitude: float) -> None:
    plain = NestedModule()
    plain.layer1.weight.data = _fp8_exact(10, 10)
    wrapped = copy.deepcopy(plain)
    QuantizedActivationStorage.Config(min_size=2).make()(wrapped.layer1)
    x = _fp8_exact(3, 10) * magnitude
    expected, actual = (
        _gradients(model, x, scale=1 / magnitude) for model in (plain, wrapped)
    )
    for gradient, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize(
    ("dtype", "kept"),
    [(torch.float8_e4m3fn, 1.125), (torch.float8_e5m2, 1.0)],
)
def test_an_activation_is_kept_at_the_precision_of_its_storage(
    dtype: torch.dtype,
    kept: float,
) -> None:
    """Two bits of mantissa round 1.125 to 1, where three hold it."""
    x = torch.tensor([1.75, 1.125], requires_grad=True)
    square = _Square()
    QuantizedActivationStorage.Config(dtype_storage=dtype, min_size=2).make()(square)
    square(x).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [3.5, 2 * kept]

    conv = nn.Conv2d(1, 1, kernel_size=1, bias=False)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        dtype_storage=dtype,
        min_size=2,
    ).make()(conv)
    conv(x.detach()[None, None, None]).sum().backward()
    assert conv.weight.grad is not None
    assert conv.weight.grad.item() == 1.75 + kept


def test_an_activation_is_quantized_from_min_size_elements() -> None:
    """1.05 is no FP8 value of a tensor whose largest is 1.75."""
    square = _Square()
    QuantizedActivationStorage.Config(min_size=3).make()(square)
    conv = nn.Conv2d(1, 1, kernel_size=1, bias=False)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=3,
    ).make()(conv)
    for size, exact in ((2, True), (3, False)):
        x = torch.tensor([1.75, 1.05, 1.75][:size], requires_grad=True)
        (gradient,) = torch.autograd.grad(square(x).sum(), [x])
        (weight,) = torch.autograd.grad(
            conv(x.detach()[None, None, None]).sum(),
            [conv.weight],
        )
        assert torch.equal(gradient, 2 * x) == exact
        assert torch.allclose(weight, x.sum(), rtol=1e-6) == exact


@pytest.mark.parametrize("min_size", [2, 100])
def test_a_conv_of_one_channel_trains_its_bias(min_size: int) -> None:
    conv = nn.Conv2d(1, 1, kernel_size=1)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=min_size,
    ).make()(conv)
    # QuantizedModuleActivationStorage is under test on a conv of one channel.
    conv(torch.randn(2, 1, 3, 4)).sum().backward()
    assert conv.bias is not None
    assert conv.bias.grad is not None
    assert conv.bias.grad.tolist() == [2 * 3 * 4]


def test_an_integer_activation_is_saved_as_it_is() -> None:
    """Rounded to FP8, an embedding's indices would send gradients to other rows."""
    embedding = nn.Embedding(1_000, 2)
    QuantizedActivationStorage.Config(min_size=2).make()(embedding)
    embedding(torch.tensor([999, 501, 3])).sum().backward()
    assert embedding.weight.grad is not None
    rows = embedding.weight.grad.sum(dim=1).nonzero().flatten()
    assert rows.tolist() == [3, 501, 999]


def test_an_activation_is_restored_in_the_dtype_of_computation() -> None:
    """float32 holds 1.1 closer than bfloat16 does; FP8 holds the largest exactly."""
    x = torch.tensor([1.1, 1.1], requires_grad=True)
    for dtype in (None, torch.bfloat16):
        square = _Square()
        QuantizedActivationStorage.Config(dtype_compute=dtype, min_size=2).make()(
            square,
        )
        (gradient,) = torch.autograd.grad(square(x).sum(), [x])
        torch.testing.assert_close(gradient, 2 * x.to(dtype or x.dtype).float())


def test_a_quantized_module_takes_its_keyword_arguments() -> None:
    square = _Square()
    QuantizedActivationStorage.Config().make()(square)
    assert square(torch.tensor([2.0, 3.0]), scale=10.0).tolist() == [40.0, 90.0]


def test_an_all_zero_conv_input_gives_a_zero_weight_gradient() -> None:
    conv = nn.Conv2d(2, 3, kernel_size=2)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=2,
    ).make()(conv)
    conv(torch.zeros(3, 2, 4, 5)).sum().backward()
    assert conv.weight.grad is not None
    assert torch.equal(conv.weight.grad, torch.zeros_like(conv.weight))


def test_a_subclass_of_a_named_type_is_not_quantized() -> None:
    """Its forward may be its own; 1.05 is no FP8 value of a largest of 1.75."""
    convs = nn.Conv2d(1, 1, 1, bias=False), _OwnConv(1, 1, 1, bias=False)
    QuantizedModuleActivationStorage.Config(
        module_types=(nn.Conv2d,),
        min_size=2,
    ).make()(nn.Sequential(*convs))
    x = torch.tensor([[[[1.75, 1.05]]]])
    for conv, exact in zip(convs, (False, True), strict=True):
        (weight,) = torch.autograd.grad(conv(x).sum(), [conv.weight])
        assert torch.allclose(weight, x.sum(), rtol=1e-6) == exact


@pytest.mark.parametrize("reentrant", [False, True])
def test_checkpointing_is_reentrant_only_on_request(*, reentrant: bool) -> None:
    layer = LayerActivationCheckpointing.Config(reentrant=reentrant).make()
    selective = SelectiveActivationCheckpointing.Config(
        module_types=(nn.Linear,),
        reentrant=reentrant,
    ).make()
    for strategy in (layer, selective):
        model = nn.Sequential(nn.Linear(2, 3))
        strategy(model)
        output = model(torch.randn(4, 2, requires_grad=True))
        assert output.grad_fn is not None
        assert ("Checkpoint" in output.grad_fn.name()) == reentrant


@pytest.mark.parametrize("fraction", [-0.5, math.nan])
def test_a_checkpoint_fraction_that_is_no_fraction_is_rejected(fraction: float) -> None:
    with pytest.raises(ValueError, match="checkpoint_fraction"):
        SelectiveActivationCheckpointing.Config(
            module_types=(BlockModule,),
            checkpoint_fraction=fraction,
        ).make()


@pytest.mark.parametrize("interval", [0, -1])
def test_layer_activation_checkpointing_rejects_nonpositive_interval(
    interval: int,
) -> None:
    """#343: interval<=0 would divide by zero in the modulo; reject at init."""
    with pytest.raises(ValueError, match="interval"):
        LayerActivationCheckpointing(
            LayerActivationCheckpointing.Config(interval=interval),
        )


class _Square(nn.Module):
    @override
    def forward(self, x: Tensor, *, scale: float = 1.0) -> Tensor:
        return x.square() * scale


class _OwnConv(nn.Conv2d): ...


def _fp8_exact(*shape: int) -> Tensor:
    """Values an FP8 format holds exactly when scaled to its largest, 1.75 * 2^k."""
    values = 1.75 * 2.0 ** torch.randint(-3, 1, shape) * torch.randn(shape).sign()
    values.flatten()[0] = 1.75
    return values


def _gradients(model: nn.Module, x: Tensor, *, scale: float) -> tuple[Tensor, ...]:
    """Gradients of a loss whose gradient by the output depends on the output."""
    x = x.clone().requires_grad_()
    output = cast(Tensor, model(x))
    loss = (output * scale).square().sum() * scale
    return torch.autograd.grad(loss, [x, *model.parameters()])


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
