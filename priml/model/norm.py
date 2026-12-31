"""Normalization layers."""

from __future__ import annotations

from dataclasses import KW_ONLY
from typing import TYPE_CHECKING, Self, override

import math

from configgle import Fig, Makes
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.math.custom_types import TensorFn
from priml.model.custom_types import Compiler, PreservesGrid, infer_same_width


if TYPE_CHECKING:
    from collections.abc import Callable


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    class Config(PreservesGrid, Fig["RMSNorm"], kw_only=False):
        channels_in: int = -1
        """Number of input channels (normalized shape)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        eps: float | None = 1e-6
        """Epsilon for numerical stability; None takes the dtype's own.

        ``None`` is not "no epsilon" -- torch substitutes ``finfo(dtype).eps``,
        which is ~1.19e-7 in float32 and 7.8e-3 in bfloat16. That is what a
        bare ``functional.rms_norm`` call uses, so a port reproducing one has
        to say ``None`` rather than any fixed number."""

        elementwise_affine: bool = False
        """Learn per-channel scale parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

        dtype_autocast: torch.dtype | None = None
        """Dtype the input is normalized in; None leaves it to torch's kernel.

        The normalized input is rounded to the input's dtype before the weight scales
        it, where the kernel rounds once, after the scale. Hugging Face spells the norm
        of Llama, Qwen and others so, in float32."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.normalized_shape = (config.channels_in,)
        self.eps = config.eps
        self.dtype_autocast = config.dtype_autocast
        self.elementwise_affine = config.elementwise_affine
        self.weight: nn.Parameter | None
        if config.elementwise_affine:
            self.weight = nn.Parameter(
                torch.empty(
                    config.channels_in,
                    device=config.device,
                    dtype=config.dtype,
                ),
            )
        else:
            self.register_parameter("weight", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        if self.weight is not None:
            nn.init.ones_(self.weight)

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        if self.dtype_autocast is None:
            # CUDA autocast runs rms_norm in float32 from torch 2.15 on and returns
            # float32; a normed query or key then reaches a custom attention op
            # (FA4) beside a half-precision value, which autocast never casts.
            return functional.rms_norm(
                input,
                self.normalized_shape,
                self.weight,
                self.eps,
            ).type_as(input)
        if input.shape[-1:] != self.normalized_shape:
            raise RuntimeError(
                f"Input width {input.shape[-1]} differs from normalized_shape "
                f"{self.normalized_shape}.",
            )
        # Not ``rms_norm`` of the cast input: its CUDA kernel rounds otherwise in float32.
        value = input.to(self.dtype_autocast)
        eps = torch.finfo(input.dtype).eps if self.eps is None else self.eps
        inverse_rms = torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + eps)
        normalized = (value * inverse_rms).to(input.dtype)
        return normalized if self.weight is None else self.weight * normalized


class RMSNormGated(nn.Module):
    """Normalize per value head, then scale by a gate's float32 activation."""

    class Config(Fig["RMSNormGated"]):
        channels_in: int = -1
        """Per-head value width, inherited from the attention layer."""

        eps: float = 1e-6
        """Epsilon added to the fp32 mean square."""

        activation: TensorFn = functional.silu
        """Applied to the fp32 gate; Qwen4 gates with ``torch.sigmoid``."""

    def __init__(self, config: Config) -> None:
        if not math.isfinite(config.eps) or config.eps <= 0:
            raise ValueError("eps must be finite and positive.")
        super().__init__()
        self.eps = config.eps
        self.activation = config.activation
        self.weight = nn.Parameter(torch.ones(config.channels_in))

    def reset_parameters(self) -> None:
        """Initialize the learned scale to one."""
        nn.init.ones_(self.weight)

    @override
    def forward(self, x: Tensor, *, gate: Tensor, **kwargs: object) -> Tensor:
        """Apply normalization and gating with reference rounding boundaries.

        Args:
          x: Per-head values whose final axis is the configured head width.
          gate: Output gate tensor with x's shape.
          **kwargs: Unused messages from the open bus.

        Returns:
          output: Gated normalized values with x's shape and dtype.

        """
        del kwargs
        dtype = x.dtype
        x = functional.rms_norm(x.float(), self.weight.shape, eps=self.eps)
        x = self.weight * x.to(dtype)
        return (x * self.activation(gate.float())).to(dtype)


class CenteredRMSNorm(nn.Module):
    """RMSNorm with ``(1 + weight)`` scaling (weight initialized to zeros).

    Equivalent to standard RMSNorm with ``elementwise_affine=True`` except
    the learnable scale is parameterized as ``1 + w`` where ``w`` starts at
    zero. This keeps the layer near-identity at init, which improves
    training stability in deep networks (used by Gemma, Qwen3.5, etc.).
    Computation is done in float32 for numerical precision.
    """

    class Config(PreservesGrid, Fig["CenteredRMSNorm"], kw_only=False):
        channels_in: int = -1
        """Number of input channels (normalized shape)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        eps: float = 1e-6
        """Epsilon for numerical stability."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.eps = config.eps
        self.weight = nn.Parameter(torch.zeros(config.channels_in))

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        nn.init.zeros_(self.weight)

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        normed = functional.rms_norm(input.float(), self.weight.shape, eps=self.eps)
        return ((1.0 + self.weight.float()) * normed).type_as(input)


class CompiledCenteredRMSNorm(CenteredRMSNorm):
    """``CenteredRMSNorm`` compiled into one kernel, for a norm no caller fuses.

    A norm before a sublayer compiles into the residual add it reads
    (``TransformerBlock.Config.compiler``). One after a sublayer, as Gemma 2 and Muse
    Glimmer have, would otherwise run an operation at a time.
    """

    class Config(
        Makes["CompiledCenteredRMSNorm"],
        CenteredRMSNorm.Config,
        kw_only=False,
    ):
        _: KW_ONLY

        compiler: Compiler | None = None
        """Compiles the norm; None runs it eagerly."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        # Unbound: a compiled bound method would hold the module it is an attribute of.
        self._normalize: Callable[[CenteredRMSNorm, Tensor], Tensor] = (
            CenteredRMSNorm.forward
            if config.compiler is None
            else config.compiler(CenteredRMSNorm.forward)
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return self._normalize(self, input)


class GroupedCenteredRMSNorm(CenteredRMSNorm):
    """``CenteredRMSNorm`` taking each RMS over a group of channels, one scale for all.

    Qwen4 normalizes its stacked residual streams this way: each stream's width
    is a group, while the learned ``1 + weight`` spans every stream's channels.
    """

    class Config(
        Makes["GroupedCenteredRMSNorm"],
        CenteredRMSNorm.Config,
        kw_only=False,
    ):
        _: KW_ONLY

        group_size: int = -1
        """Channels each RMS is taken over; -1 takes it over the whole width."""

    def __init__(self, config: Config) -> None:
        """Hold the group width; reject one that does not divide the channels.

        Raises:
          ValueError: ``group_size`` neither -1 nor a positive divisor of the width.

        """
        if config.group_size != -1 and (
            config.group_size < 1 or config.channels_in % config.group_size
        ):
            raise ValueError(
                f"group_size={config.group_size} must be -1 or divide "
                f"channels_in={config.channels_in}.",
            )
        super().__init__(config)
        self.group_size = (
            config.channels_in if config.group_size == -1 else config.group_size
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        normed = functional.rms_norm(
            input.float().unflatten(-1, (-1, self.group_size)),
            (self.group_size,),
            eps=self.eps,
        ).flatten(-2)
        return ((1.0 + self.weight.float()) * normed).type_as(input)


class CenteredRMSNormGated(CenteredRMSNorm):
    """Normalize as ``CenteredRMSNorm``, then scale by the float32 SiLU of a gate."""

    class Config(Makes["CenteredRMSNormGated"], CenteredRMSNorm.Config):
        """The existing CenteredRMSNorm fields and parameter layout."""

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        """Normalize ``input`` in its own dtype, then apply the gate.

        Args:
          input: Values whose final axis is the configured width.
          **kwargs: Messages from the open bus; ``gate``, the output gate with
            input's shape, is required.

        Returns:
          output: Gated normalized values with input's shape and dtype.

        Raises:
          TypeError: ``gate`` is missing or not a Tensor.

        """
        gate = kwargs.get("gate")
        if not isinstance(gate, Tensor):
            raise TypeError("gate must be a Tensor.")
        return super().forward(input) * functional.silu(gate.float()).type_as(input)


class LayerNorm(nn.LayerNorm):
    """Layer Normalization."""

    class Config(PreservesGrid, Fig["LayerNorm"], kw_only=False):
        channels_in: int = -1
        """Number of input channels (normalized shape)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        eps: float = 1e-5
        """Epsilon for numerical stability."""

        elementwise_affine: bool = False
        """Learn per-channel scale and shift parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(
            normalized_shape=config.channels_in,
            eps=config.eps,
            elementwise_affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


class LayerNorm2d(LayerNorm):
    """Normalize the channel axis of an NCHW tensor."""

    class Config(Makes["LayerNorm2d"], LayerNorm.Config):
        eps: float = 1e-6
        """Epsilon added to the channel variance."""

        elementwise_affine: bool = True
        """Learn a channel scale and bias."""

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        return super().forward(input.permute(0, 2, 3, 1), **kwargs).permute(0, 3, 1, 2)


class BatchNorm(nn.BatchNorm1d):
    """BatchNorm1d for (B, L, C) input."""

    class Config(PreservesGrid, Fig["BatchNorm"], kw_only=False):
        channels_in: int = -1
        """Number of input channels."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        momentum: float = 0.1
        """Running stats exponential moving average factor."""

        eps: float = 1e-5
        """Epsilon for numerical stability."""

        elementwise_affine: bool = False
        """Learn per-channel scale and shift parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__(
            config.channels_in,
            momentum=config.momentum,
            eps=config.eps,
            affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        shape = input.shape
        return super().forward(input.reshape(-1, shape[-1])).reshape(shape)


class BatchRenorm(nn.Module):
    """Batch statistics a small or shifting batch can trust.

    Batch normalization uses the current batch's statistics while training and
    running averages afterwards, so a network behaves differently in the two
    modes -- badly, when batches are small or their contents shift. This
    corrects each batch's statistics TOWARD the running ones with a clipped
    affine term, and lets the correction engage only once those running
    estimates are worth correcting toward.

    The correction is deliberately crude and detached from the backward pass.
    That is the point: it moves training-time behavior toward inference-time
    behavior without letting a stale estimate inject gradients of its own.

    Why a reinforcement learner cares: a network trained on its own changing
    policy sees the input distribution shift under it, which is the case plain
    batch normalization handles worst. Stabilizing that is what lets a
    Q-learner drop its target network.

    References:
      https://arxiv.org/abs/1702.03275
        Ioffe 2017. Batch renormalization: towards reducing minibatch
        dependence in batch-normalized models.

    """

    class Config(Fig["BatchRenorm"]):
        """Configure the normalization."""

        channels_in: int = -1
        """Width of the axis being normalized (-1 to infer from channels_out)."""

        channels_out: int = -1
        """Number of output channels (-1 to infer from channels_in)."""

        _: KW_ONLY

        @override
        def finalize(self) -> Self:
            """Fill and validate the preserved channel width."""
            infer_same_width(self)
            return super().finalize()

        momentum: float = 0.999
        """Retention of the running statistics per update.

        High, because the estimate has to survive a distribution that shifts
        with the policy; a fast average would track the current batch and
        defeat the purpose."""

        eps: float = 1e-3
        """Added under every square root, so a constant feature is finite."""

        warmup_steps: int = 1_000
        """Updates spent as plain batch normalization before correcting.

        The correction is measured AGAINST the running statistics, so applying
        it before those mean anything would correct toward noise."""

        max_ratio: float = 3.0
        """Bound on the scale correction, applied both ways."""

        max_drift: float = 5.0
        """Bound on the mean correction, in running standard deviations."""

    def __init__(self, config: Config) -> None:
        """Build the learned affine and the running statistics.

        Args:
          config: Width and correction bounds.

        Raises:
          ValueError: A dimension or bound is invalid.

        """
        super().__init__()
        if config.channels_in <= 0:
            raise ValueError("channels_in must be positive")
        if config.max_ratio < 1.0:
            raise ValueError("max_ratio must be at least one")
        if config.max_drift < 0.0:
            raise ValueError("max_drift must be non-negative")
        if config.momentum < 0.0 or config.momentum >= 1.0:
            raise ValueError("momentum must be in [0, 1)")

        self.config = config
        self.weight = nn.Parameter(torch.ones(config.channels_in))
        self.bias = nn.Parameter(torch.zeros(config.channels_in))
        # Buffers, not parameters: they are estimates the forward pass
        # maintains, and an optimizer must never step them.
        self.running_mean: Tensor
        self.running_var: Tensor
        self.steps: Tensor
        self.register_buffer("running_mean", torch.zeros(config.channels_in))
        self.register_buffer("running_var", torch.ones(config.channels_in))
        self.register_buffer("steps", torch.zeros((), dtype=torch.int64))

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        # The running estimates reset too: they are learned state, and the
        # correction this layer applies is measured against them, so leaving
        # them warm would reinitialize into the previous run's statistics.
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.running_mean)
        nn.init.ones_(self.running_var)
        nn.init.zeros_(self.steps)

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        """Normalize ``x`` over every axis but the last.

        Args:
          x: Input with features last, ``[..., channels_in]``.
          **kwargs: Open message bus ignored by this terminal layer.

        Returns:
          normalized: Same shape, affinely transformed.

        """
        del kwargs
        if not self.training:
            return self._affine(x, mean=self.running_mean, variance=self.running_var)

        axes = tuple(range(x.dim() - 1))
        batch_mean = x.mean(dim=axes)
        batch_var = ((x - batch_mean) ** 2).mean(dim=axes)

        mean, variance = self._corrected(batch_mean, batch_var)
        self._accumulate(batch_mean, batch_var)
        return self._affine(x, mean=mean, variance=variance)

    def _corrected(
        self,
        batch_mean: Tensor,
        batch_var: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return the statistics to normalize by, corrected once warm."""
        config = self.config
        deviation = (batch_var + config.eps).sqrt()
        running_deviation = (self.running_var + config.eps).sqrt()

        # Detached: these correct the normalization toward inference-time
        # behavior, and are not a path the loss should differentiate through.
        ratio = (
            (deviation / running_deviation)
            .detach()
            .clamp(1.0 / config.max_ratio, config.max_ratio)
        )
        drift = (
            ((batch_mean - self.running_mean) / running_deviation)
            .detach()
            .clamp(-config.max_drift, config.max_drift)
        )

        # A tensor select, not a Python branch: reading the step count would
        # synchronize the device every training step.
        warm = self.steps >= config.warmup_steps
        return (
            torch.where(warm, batch_mean - drift * deviation / ratio, batch_mean),
            torch.where(warm, batch_var / ratio**2, batch_var),
        )

    @torch.no_grad()
    def _accumulate(self, batch_mean: Tensor, batch_var: Tensor) -> None:
        """Fold this batch into the running statistics."""
        momentum = self.config.momentum
        self.running_mean.mul_(momentum).add_(batch_mean, alpha=1.0 - momentum)
        self.running_var.mul_(momentum).add_(batch_var, alpha=1.0 - momentum)
        self.steps.add_(1)

    def _affine(self, x: Tensor, *, mean: Tensor, variance: Tensor) -> Tensor:
        """Standardize by the supplied statistics, then scale and shift."""
        normalized = (x - mean) / (variance + self.config.eps).sqrt()
        return normalized * self.weight + self.bias


class BatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d for (B, C, H, W) input."""

    class Config(PreservesGrid, Fig["BatchNorm2d"], kw_only=False):
        channels_in: int = -1
        """Number of input channels."""

        channels_out: int = -1
        """Number of output channels."""

        _: KW_ONLY

        @override
        def finalize(self) -> Self:
            """Fill and validate the preserved channel width."""
            infer_same_width(self)
            return super().finalize()

        momentum: float = 0.1
        """Running stats exponential moving average factor."""

        eps: float = 1e-5
        """Epsilon for numerical stability."""

        elementwise_affine: bool = False
        """Learn per-channel scale and shift parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

    def __init__(self, config: Config) -> None:
        super().__init__(
            config.channels_in,
            momentum=config.momentum,
            eps=config.eps,
            affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


class GroupNorm2d(nn.GroupNorm):
    """GroupNorm for (B, C, H, W) input.

    Batch-independent (no running statistics), so train and eval modes
    are identical -- the norm of choice for weight-shared recursive
    cores where BatchNorm's single running-stat set cannot represent
    per-iteration activation distributions.
    """

    class Config(PreservesGrid, Fig["GroupNorm2d"], kw_only=False):
        channels_in: int = -1
        """Number of input channels."""

        channels_out: int = -1
        """Number of output channels."""

        _: KW_ONLY

        @override
        def finalize(self) -> Self:
            """Fill and validate the preserved channel width."""
            infer_same_width(self)
            return super().finalize()

        num_groups: int = 8
        """Number of groups to divide channels into."""

        eps: float = 1e-5
        """Epsilon for numerical stability."""

        elementwise_affine: bool = False
        """Learn per-channel scale and shift parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

    def __init__(self, config: Config) -> None:
        super().__init__(
            config.num_groups,
            config.channels_in,
            eps=config.eps,
            affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


class GroupNorm(nn.GroupNorm):
    """GroupNorm for (B, L, C) input."""

    class Config(PreservesGrid, Fig["GroupNorm"], kw_only=False):
        channels_in: int = -1
        """Number of input channels."""

        channels_out: int = -1
        """Number of output channels."""

        _: KW_ONLY

        @override
        def finalize(self) -> Self:
            """Fill and validate the preserved channel width."""
            infer_same_width(self)
            return super().finalize()

        num_groups: int = 8
        """Number of groups to divide channels into."""

        eps: float = 1e-5
        """Epsilon for numerical stability."""

        elementwise_affine: bool = False
        """Learn per-channel scale and shift parameters."""

        device: torch.device | str | None = None
        """Device for parameter allocation."""

        dtype: torch.dtype | None = None
        """Data type for parameters."""

    def __init__(self, config: Config) -> None:
        super().__init__(
            config.num_groups,
            config.channels_in,
            eps=config.eps,
            affine=config.elementwise_affine,
            device=config.device,
            dtype=config.dtype,
        )

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        shape = input.shape
        x = input.reshape(-1, *shape[-2:]).movedim(-2, -1)
        return super().forward(x).movedim(-2, -1).reshape(shape)
