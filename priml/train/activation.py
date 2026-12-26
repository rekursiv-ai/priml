"""Activation checkpointing strategies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Protocol, cast, override

import logging
import math

from configgle import Fig
from torch import Tensor, nn
from torch.autograd.graph import save_on_cpu, saved_tensors_hooks
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.nn import grad
from torch.utils.checkpoint import checkpoint

import torch


logger = logging.getLogger(__name__)


class DefaultActivationStorage:
    """Default activation storage (full precision, no memory optimization)."""

    class Config(Fig["DefaultActivationStorage"]):
        pass

    def __init__(self, config: Config):
        """Initialize default activation storage.

        Args:
            config: Configuration (unused).

        """

    def __call__(self, model: nn.Module) -> None:
        """No-op - use PyTorch default activation storage.

        Args:
            model: Module (unused).

        """


class LayerActivationCheckpointing:
    """Activation checkpointing for every N-th layer.

    Uses torch.distributed checkpoint API for FSDP compatibility.
    Applies checkpointing to leaf modules (modules with no children).
    """

    class Config(Fig["LayerActivationCheckpointing"]):
        interval: int = 1
        """Checkpoint every N-th leaf module."""

        reentrant: bool = False
        """Use reentrant checkpointing (legacy, less safe)."""

    def __init__(self, config: Config):
        """Initialize layer-based activation checkpointing.

        Args:
            config: Configuration for layer-based checkpointing.

        """
        if config.interval < 1:
            raise ValueError(f"interval must be >= 1, got {config.interval}")
        self.interval = config.interval
        self.reentrant = config.reentrant

    def __call__(self, model: nn.Module) -> None:
        """Apply checkpointing to every N-th leaf module.

        Args:
            model: Module to apply checkpointing to.

        """
        layer_count = 0
        checkpoint_count = 0

        wrapper_fn = partial(
            checkpoint_wrapper,
            checkpoint_impl=(
                CheckpointImpl.REENTRANT
                if self.reentrant
                else CheckpointImpl.NO_REENTRANT
            ),
        )

        def check_fn(submodule: nn.Module) -> bool:
            nonlocal layer_count, checkpoint_count
            if len(list(submodule.children())) == 0:
                should_checkpoint = layer_count % self.interval == 0
                layer_count += 1
                if should_checkpoint:
                    checkpoint_count += 1
                return should_checkpoint
            return False

        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=wrapper_fn,
            check_fn=check_fn,
        )

        logger.info(
            "Applied LayerActivationCheckpointing: checkpointed %s of %s leaf modules (interval=%s)",
            checkpoint_count,
            layer_count,
            self.interval,
        )


class SelectiveActivationCheckpointing:
    """Selective activation checkpointing based on module types.

    Applies checkpointing to modules matching specified types, with optional
    sparse checkpointing via checkpoint_fraction (e.g., checkpoint_fraction=0.5
    checkpoints every other block).

    Uses torch.distributed checkpoint API for FSDP compatibility.
    """

    class Config(Fig["SelectiveActivationCheckpointing"]):
        module_types: Sequence[type[nn.Module]] = ()
        """Module classes to checkpoint (e.g., (TransformerBlock,))."""

        checkpoint_fraction: float = 1.0
        """Fraction of matching modules to checkpoint, evenly spaced (1.0=all,
        0.5=every other); the rest keep their activations."""

        reentrant: bool = False
        """Use reentrant checkpointing (legacy, less safe)."""

        checkpoint_fn: Callable[..., object] | None = None
        """Calls a module so that backward recomputes it; None is torch's, which keeps
        the module's inputs on its device. See :func:`checkpoint_from_host`."""

    def __init__(self, config: Config):
        """Initialize selective activation checkpointing.

        Args:
            config: Configuration for selective checkpointing.

        """
        if not config.module_types:
            raise ValueError(
                "SelectiveActivationCheckpointing requires module_types. "
                "Provide tuple of module classes to checkpoint, e.g., (TransformerBlock,)",
            )
        self.module_types = tuple(config.module_types)
        self.checkpoint_fraction = config.checkpoint_fraction
        self.reentrant = config.reentrant
        self.checkpoint_fn = config.checkpoint_fn

        if (
            math.isnan(self.checkpoint_fraction)
            or self.checkpoint_fraction < 0
            or self.checkpoint_fraction > 1
        ):
            raise ValueError(
                f"checkpoint_fraction must be in [0, 1], got {self.checkpoint_fraction}",
            )

    def __call__(self, model: nn.Module) -> None:
        """Apply checkpointing to modules matching types.

        Args:
            model: Module to apply checkpointing to.

        """
        wrapper_fn = partial(
            checkpoint_wrapper,
            checkpoint_impl=(
                CheckpointImpl.REENTRANT
                if self.reentrant
                else CheckpointImpl.NO_REENTRANT
            ),
            checkpoint_fn=self.checkpoint_fn,
        )

        if self.checkpoint_fraction <= 0:
            logger.info("checkpoint_fraction=0, skipping activation checkpointing.")
            return
        block_count = 0
        checkpoint_count = 0

        def check_fn(submodule: nn.Module) -> bool:
            nonlocal block_count, checkpoint_count
            if isinstance(submodule, self.module_types):
                block_count += 1
                # Whenever the count so far reaches another whole module, so that any
                # fraction is met, not only one over an integer.
                if int(block_count * self.checkpoint_fraction) > checkpoint_count:
                    checkpoint_count += 1
                    return True
            return False

        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=wrapper_fn,
            check_fn=check_fn,
        )

        logger.info(
            "Applied SelectiveActivationCheckpointing: checkpointed %s of %s modules matching %s (checkpoint_fraction=%s)",
            checkpoint_count,
            block_count,
            [t.__name__ for t in self.module_types],
            self.checkpoint_fraction,
        )


def checkpoint_from_host(
    module: Callable[..., object],
    *args: object,
    **kwargs: object,
) -> object:
    """Call a module so that backward recomputes it, from inputs kept in host memory.

    A deep stack of recomputed blocks still holds every block's input on the device.
    Moving them changes no value, and costs one copy each way.

    Args:
      module: Recomputed during backward.
      *args: Its inputs; the tensors among them are kept in pinned host memory.
      **kwargs: Its other inputs, which stay where they are.

    Returns:
      output: The module's output.

    """
    # Checkpoint saves its inputs under these hooks, and what the module saves under
    # its own, which drop it.
    hooks = save_on_cpu(pin_memory=True)
    with saved_tensors_hooks(
        partial(_pack_on_host, pack=hooks.pack_hook),
        hooks.unpack_hook,
    ):
        return checkpoint(partial(module, **kwargs), *args, use_reentrant=False)


class QuantizedActivationStorage:
    """Store activations in quantized format (FP8) for memory reduction.

    Alternative to recomputation-based checkpointing. Stores activations
    in FP8 format during forward pass, then upcasts to higher precision
    during backward pass for gradient computation.
    """

    class Config(Fig["QuantizedActivationStorage"]):
        dtype_storage: torch.dtype = torch.float8_e4m3fn
        """FP8 dtype for storing activations."""

        dtype_compute: torch.dtype | None = None
        """Dtype for backward computation (None = original dtype)."""

        min_size: int = 4_096
        """Minimum tensor numel to quantize (smaller tensors stored as-is)."""

    def __init__(self, config: Config):
        """Initialize quantized activation storage.

        Args:
            config: Configuration for quantization strategy.

        """
        if not str(config.dtype_storage).startswith("torch.float8"):
            raise ValueError(
                f"dtype_storage must be FP8 type, got {config.dtype_storage}",
            )
        self.dtype_storage = config.dtype_storage
        self.dtype_compute = config.dtype_compute
        self.min_size = config.min_size

    def __call__(self, model: nn.Module) -> None:
        """Apply quantized storage hooks to model activations.

        Args:
            model: Module to apply quantization to.

        """
        empty_marker = torch.tensor([], device="cpu")
        original_forward: Callable[..., object] = model.forward
        pack_hook = partial(
            _pack_quantized,
            dtype_storage=self.dtype_storage,
            min_size=self.min_size,
            empty_marker=empty_marker,
        )
        unpack_hook = partial(
            _unpack_quantized,
            dtype_compute=self.dtype_compute,
            empty_marker=empty_marker,
        )

        def wrapped_forward(*args: object, **kwargs: object) -> object:
            """Forward pass with quantized activation storage hooks.

            Args:
              *args: Positional inputs forwarded to the wrapped forward.
              **kwargs: Keyword inputs forwarded to the wrapped forward.

            Returns:
              output: Whatever the wrapped forward returned.

            """
            with saved_tensors_hooks(pack_hook, unpack_hook):
                return original_forward(*args, **kwargs)

        model.forward = wrapped_forward

        logger.info(
            "Applied QuantizedActivationStorage: dtype_storage=%s, dtype_compute=%s, min_size=%s",
            self.dtype_storage,
            self.dtype_compute,
            self.min_size,
        )


class QuantizedModuleActivationStorage:
    """Module-level activation quantization for reduced overhead.

    Instead of using saved_tensors_hooks (180% overhead), wraps specific
    module types with custom autograd.Function (20% overhead).

    Only quantizes module inputs, not all intermediate activations.
    Requires custom backward implementation per module type.
    """

    class Config(Fig["QuantizedModuleActivationStorage"]):
        module_types: Sequence[type[torch.nn.Module]] = ()
        """Module classes to quantize (e.g., (nn.Conv2d,))."""

        dtype_storage: torch.dtype = torch.float8_e4m3fn
        """FP8 dtype for storing activations."""

        min_size: int = 4_096
        """Minimum tensor numel to quantize (smaller tensors stored as-is)."""

    def __init__(self, config: Config):
        if not config.module_types:
            raise ValueError(
                "QuantizedModuleActivationStorage requires module_types. "
                "Provide tuple of module classes, e.g., (nn.Conv2d,)",
            )
        self.module_types = tuple(config.module_types)
        self.dtype_storage = config.dtype_storage
        self.min_size = config.min_size

        supported = {torch.nn.Conv2d}
        for mod_type in self.module_types:
            if mod_type not in supported:
                raise ValueError(
                    f"Module type {mod_type} not yet supported. "
                    f"Supported types: {supported}",
                )

    def __call__(self, model: torch.nn.Module) -> None:
        """Apply quantization to matching modules.

        Args:
            model: Module to apply quantization to.

        """
        quantized_count = 0

        for module in model.modules():
            if type(module) in self.module_types:
                self._wrap_module(module)
                quantized_count += 1

        logger.info(
            "Applied QuantizedModuleActivationStorage: quantized %s modules of types %s",
            quantized_count,
            [t.__name__ for t in self.module_types],
        )

    def _wrap_module(self, module: torch.nn.Module) -> None:
        """Wrap a module with quantized forward."""
        if isinstance(module, torch.nn.Conv2d):
            self._wrap_conv2d(module)

    def _wrap_conv2d(self, module: torch.nn.Conv2d) -> None:
        """Wrap Conv2d with quantized activation storage."""
        if module.padding_mode != "zeros" and module.padding not in {(0, 0), "valid"}:
            raise ValueError(
                "Quantized Conv2d pads with zeros, not "
                f"padding_mode={module.padding_mode!r}.",
            )

        class QuantizedConv2dFunction(torch.autograd.Function):
            @classmethod
            @override
            def forward(
                cls,
                ctx: _ConvContext,
                input: Tensor,
                weight: Tensor,
                bias: Tensor | None,
                stride: int | tuple[int, int],
                padding: int | tuple[int, int] | str,
                dilation: int | tuple[int, int],
                groups: int,
                dtype_storage: torch.dtype,
                min_size: int,
            ) -> Tensor:
                # Quantize input if large enough.
                if input.numel() >= min_size:
                    amax = input.abs().max()
                    # Clamp scale to 1 when amax == 0 (all-zero input) to avoid
                    # a 0/0 NaN; quantized zeros dequantize back to zeros.
                    scale = amax / torch.finfo(dtype_storage).max
                    scale = torch.where(scale > 0, scale, 1.0)
                    input_q = (input / scale).to(dtype_storage)
                    ctx.save_for_backward(
                        input_q,
                        weight,
                        bias if bias is not None else torch.tensor([]),
                    )
                    ctx.scale = scale.reshape(1)
                    ctx.quantized = True
                else:
                    ctx.save_for_backward(
                        input,
                        weight,
                        bias if bias is not None else torch.tensor([]),
                    )
                    ctx.quantized = False

                ctx.stride = stride
                ctx.padding = (0, 0) if padding == "valid" else padding
                ctx.dilation = dilation
                ctx.groups = groups
                ctx.input_dtype = input.dtype

                return torch.nn.functional.conv2d(
                    input,
                    weight,
                    bias,
                    stride,
                    padding,
                    dilation,
                    groups,
                )

            backward = staticmethod(_quantized_conv2d_backward)

        # Replace _conv_forward to intercept before F.conv2d call.
        def quantized_conv_forward(
            input: Tensor,
            weight: Tensor,
            bias: Tensor | None,
        ) -> Tensor:
            return QuantizedConv2dFunction.apply(
                input,
                weight,
                bias,
                cast(int | tuple[int, int], module.stride),
                cast(int | tuple[int, int] | str, module.padding),
                cast(int | tuple[int, int], module.dilation),
                module.groups,
                self.dtype_storage,
                self.min_size,
            )

        private_name = "_conv" + "_forward"
        setattr(module, private_name, quantized_conv_forward)


def _quantized_conv2d_backward(
    ctx: _ConvContext,
    /,
    *grad_outputs: Tensor,
) -> tuple[Tensor, Tensor, Tensor | None, None, None, None, None, None, None]:
    """Compute convolution gradients from the saved activation."""
    (grad_output,) = grad_outputs
    saved = ctx.saved_tensors

    if ctx.quantized:
        input_q, weight, bias = (
            saved[0],
            saved[1],
            (saved[2] if saved[2].numel() > 0 else None),
        )
        # Dequantize to the original input dtype (not hardcoded
        # fp32) so the backward matmuls stay dtype-consistent.
        input = input_q.to(ctx.input_dtype) * ctx.scale[0].to(ctx.input_dtype)
    else:
        input, weight, bias = (
            saved[0],
            saved[1],
            (saved[2] if saved[2].numel() > 0 else None),
        )

    if isinstance(ctx.padding, str):
        raise TypeError(f"Quantized Conv2d needs numeric padding, not {ctx.padding!r}.")
    grad_input = grad.conv2d_input(
        input.shape,
        weight,
        grad_output,
        ctx.stride,
        ctx.padding,
        ctx.dilation,
        ctx.groups,
    )
    grad_weight = grad.conv2d_weight(
        input,
        weight.shape,
        grad_output,
        ctx.stride,
        ctx.padding,
        ctx.dilation,
        ctx.groups,
    )
    grad_bias = grad_output.sum([0, 2, 3]) if bias is not None else None

    return (grad_input, grad_weight, grad_bias, None, None, None, None, None, None)


def _pack_quantized(
    tensor: Tensor,
    *,
    dtype_storage: torch.dtype,
    min_size: int,
    empty_marker: Tensor,
) -> tuple[Tensor, Tensor, torch.dtype]:
    """Quantize an activation for storage (forward pass)."""
    if tensor.numel() < min_size or not tensor.is_floating_point():
        return (tensor, empty_marker, tensor.dtype)
    amax = tensor.abs().max()
    # An all-zero tensor has amax == 0; clamp the scale to 1 so the division
    # yields zeros rather than NaN (0/0). Dequant recovers exact zeros since
    # quantized values are all zero.
    scale = amax / torch.finfo(dtype_storage).max
    scale = torch.where(scale > 0, scale, 1.0)
    quantized = (tensor / scale).to(dtype_storage)
    return (quantized, scale.reshape(1), tensor.dtype)


def _unpack_quantized(
    packed: tuple[Tensor, Tensor, torch.dtype],
    *,
    dtype_compute: torch.dtype | None,
    empty_marker: Tensor,
) -> Tensor:
    """Dequantize an activation for gradient computation (backward pass)."""
    quantized, scale, orig_dtype = packed
    if scale is empty_marker:
        return quantized
    dequantized = quantized.to(dtype_compute or orig_dtype) * scale[0]
    return dequantized.requires_grad_(quantized.requires_grad)


class _ConvContext(Protocol):
    """Context members used by the custom convolution autograd function."""

    scale: Tensor
    quantized: bool
    stride: int | tuple[int, int]
    padding: int | tuple[int, int] | str
    dilation: int | tuple[int, int]
    groups: int
    input_dtype: torch.dtype
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...


def _pack_on_host(tensor: Tensor, *, pack: Callable[[Tensor], object]) -> object:
    """Pack a tensor with ``save_on_cpu``'s hook, on the host."""
    # The hook allocates on torch's default device, and only host memory can be pinned.
    with torch.device("cpu"):
        return pack(tensor)
