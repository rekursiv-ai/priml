"""Minimal gated recurrent units for batch-first sequences, in two numerical variants.

Each layer carries a hidden vector ``h`` through time:

    z = sigma(gate)              candidate = hidden + 0.5 if hidden >= 0 else sigma(hidden)
    h = lerp(h, candidate, z)    out = s * h + (1 - s) * x,  s = sigma(highway)

where ``hidden``, ``gate`` and ``highway`` are the three slices of one
projection of the layer's input ``x``, and a reset zeroes the carry before its
step. The two variants compute it differently, so their bits differ and
neither stands in for the other:

- :class:`MinGRU` is a stack of layers in fp32, differentiated by autograd.
  Each layer's carry is solved for every step at once by a parallel scan. Its
  ``highway`` slot is PufferLib's mix above by default; without one, a layer
  emits ``h`` itself and projects only ``hidden`` and ``gate`` -- the paper's
  minGRU (Feng et al., arXiv:2410.01201).
- :class:`MinGRUBlock` is one layer between low-precision boundaries. Its
  :class:`Scan` walks time sequentially in fp32 and rounds the carry to the
  state dtype -- the initial carry's -- before each next step; the projection,
  the input and the output stay in their own dtype. A bf16 carry rounds away
  every update smaller than half its ulp, which freezes the slowest units; an
  fp32 carry keeps them. Autograd differentiates the block, but through the
  scan it runs the scan's own backward (:meth:`Scan.backward`): that
  recomputes the gates from the saved carries, keeps its own fp32 carry
  gradient across steps and cuts it at a reset. Autograd through the scan's
  ops would sum and round in another order, which is enough to move the bits.

:class:`MinGRU` is the one to reach for. :class:`MinGRUBlock` exists to
reproduce PufferLib's recurrent policy.

:class:`TorchScan` is the sequential scan op by op in torch, on any device.
:class:`~priml.model.min_gru_kernel.TritonScan` runs the same recurrence as Triton
kernels, on a CUDA device only.

References:
    https://github.com/PufferAI/PufferLib
        Suarez. PufferLib (MIT, ``LICENSES/PufferLib``), ``src/algo.cu``, pin ``6ffa5b10``.

"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Self, override

from configgle import Fig, Makeable
from torch import Tensor, nn

import torch

from priml.model.linear import Linear


class Highway(Protocol):
    """Mixes a layer's carry with its input, steered by one projected slice."""

    def __call__(self, carry: Tensor, *, inputs: Tensor, logit: Tensor) -> Tensor:
        """Return the layer output from carry, input and gate logit, all ``[B, T, c]``."""
        ...


class SigmoidHighway:
    """PufferLib's highway: ``out = s * h + (1 - s) * x`` with ``s = sigma(logit)``."""

    class Config(Fig["SigmoidHighway"]):
        """Nothing to configure; the gate's logit is a slice of the layer projection."""

    def __init__(self, config: Config) -> None:
        del config

    def __call__(self, carry: Tensor, *, inputs: Tensor, logit: Tensor) -> Tensor:
        """Return ``(1 - s) * inputs + s * carry``."""
        strength = torch.sigmoid(logit)
        return (1 - strength) * inputs + strength * carry


class MinGRU(nn.Module):
    """Apply a gated recurrence, highway-mixed or not, to ``[batch,time,channels]``."""

    class Config(Fig["MinGRU"]):
        """Widths, depth, and how each layer's carry reaches its output."""

        channels_in: int = -1
        """Width of the first recurrent layer's inputs."""

        channels_hidden: int = -1
        """Width of every recurrent state; -1 takes ``channels_in``."""

        num_layers: int = 1
        """Stacked recurrent layers."""

        highway: Makeable[Highway] | None = field(default_factory=SigmoidHighway.Config)
        """Mixes each carry with its layer input; None emits the carry itself."""

        @override
        def finalize(self) -> Self:
            if self.channels_hidden == -1:
                self.channels_hidden = self.channels_in
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        input_channels, channels = config.channels_in, config.channels_hidden
        if input_channels <= 0 or channels <= 0 or config.num_layers <= 0:
            raise ValueError("MinGRU widths and layer count must be positive.")
        self.input_channels = input_channels
        self.channels = channels
        self.highway = None if config.highway is None else config.highway.make()
        slices = 2 if self.highway is None else 3
        self.input_projection = (
            nn.Identity()
            if input_channels == channels
            else nn.Linear(input_channels, channels, bias=False)
        )
        self.layers = nn.ModuleList(
            nn.Linear(channels, slices * channels, bias=False)
            for _ in range(config.num_layers)
        )

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
    ) -> Tensor:
        """Return zero carry with shape ``[layers,batch,channels]``.

        Args:
          batch_size: Number of independent recurrent sequences.
          device: Optional destination device.

        Returns:
          state: Zero FP32 carry with shape ``[layers,batch,channels]``.

        """
        if batch_size <= 0:
            raise ValueError("Batch size must be positive.")
        parameter = next(self.parameters())
        return torch.zeros(
            len(self.layers),
            batch_size,
            self.channels,
            device=parameter.device if device is None else device,
            dtype=torch.float32,
        )

    @override
    def forward(
        self,
        inputs: Tensor,
        *,
        state: Tensor | None = None,
        reset: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return recurrent outputs and final carry for a batch-first sequence.

        Every layer's carry is a linear recurrence ``h_t = a_t*h_(t-1)+b_t``
        (``a_t`` zeroed by a reset, matching the highway gate ordering below),
        solved for every ``t`` at once by ``_scan_affine`` instead of a Python
        loop over time -- an inclusive parallel scan, not a sequential
        unroll. This changes only how the sum is associated, not its value: a
        one-step call (``time == 1``) skips the scan's doubling loop entirely
        and reduces to the same single affine update the loop body used to
        perform, at matching cost.

        Args:
          inputs: Sequence values with shape ``[batch,time,input_channels]``.
          state: Optional initial carry with shape ``[layers,batch,channels]``.
          reset: Boolean resets applied before each observation.

        Returns:
          outputs: Recurrent sequence with shape ``[batch,time,channels]``.
          state: Final carry with shape ``[layers,batch,channels]``.

        """
        if inputs.ndim != 3:
            raise ValueError("MinGRU inputs must have shape [batch,time,channels].")
        batch, time, width = inputs.shape
        if time <= 0:
            raise ValueError("MinGRU inputs must have a positive time dimension.")
        if width != self.input_channels:
            raise ValueError("MinGRU input width does not match input_channels.")
        if reset is None:
            reset = torch.zeros(batch, time, dtype=torch.bool, device=inputs.device)
        if reset.shape != (batch, time):
            raise ValueError("MinGRU reset must have shape [batch,time].")
        if state is None:
            state = self.initial_state(batch, device=inputs.device)
        if state.shape != (len(self.layers), batch, self.channels):
            raise ValueError("MinGRU state must have shape [layers,batch,channels].")

        # Every projection and recurrent step below must run at true FP32
        # regardless of an ambient autocast the caller (ArcPolicy) may have
        # enabled around the surrounding encoder for throughput: autocast
        # would otherwise downcast these matmuls to its compute dtype despite
        # the `.float()` calls, silently reintroducing the instability this
        # module's FP32 carry exists to avoid.
        device_type = "cuda" if inputs.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            value = self.input_projection(inputs.float())
            reset_mask = reset[..., None]
            carries: list[Tensor] = []
            for layer_index, layer in enumerate(self.layers):
                combined = layer(value).float()
                hidden, gate, *logit = combined.split(self.channels, dim=-1)
                update = torch.sigmoid(gate)
                decay = torch.where(reset_mask, torch.zeros_like(update), 1 - update)
                carry = _scan_affine(
                    decay,
                    innovation=update * _candidate(hidden),
                    initial=state[layer_index].float(),
                )
                value = (
                    carry
                    if self.highway is None
                    else self.highway(carry, inputs=value, logit=logit[0])
                )
                carries.append(carry[:, -1])
            return value, torch.stack(carries)


@dataclass(frozen=True, slots=True, kw_only=True)
class ScanForward:
    """What one layer's forward produces, and what its backward reads back.

    Attributes:
      outputs: The highway outputs, ``[batch, time, width]``, in the input
        dtype.
      final: The carry after the last step, ``[batch, width]``, in the state
        dtype.
      states: The carry each step read AFTER its reset, ``[batch, time,
        width]``, in the state dtype.

    """

    outputs: Tensor
    final: Tensor
    states: Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class ScanBackward:
    """The gradients one layer's backward produces.

    Attributes:
      grad_combined: Gradient of the projected gates, ``[batch, time, 3 *
        width]``, in the projection dtype.
      grad_inputs: Gradient reaching the layer input through the highway,
        ``[batch, time, width]``; the gradient through the projection is the
        caller's GEMM.
      grad_initial: Gradient reaching the initial carry, ``[batch, width]``.

    """

    grad_combined: Tensor
    grad_inputs: Tensor
    grad_initial: Tensor


class Scan(Protocol):
    """One layer's recurrence over a ``[batch, time]`` window, and its adjoint."""

    def __call__(
        self,
        combined: Tensor,
        inputs: Tensor,
        initial: Tensor,
        terminals: Tensor,
    ) -> ScanForward:
        """Run the recurrence forward.

        Args:
          combined: Projected gates, ``[batch, time, 3 * width]``: the
            ``hidden``, ``gate`` and ``highway`` slices in that order.
          inputs: The layer input, ``[batch, time, width]``.
          initial: The carry before the first step, ``[batch, width]``.
          terminals: Nonzero where the carry is reset BEFORE that step,
            ``[batch, time]``.

        Returns:
          result: Outputs, final carry and the per-step carries.

        """
        ...

    def step(
        self,
        combined: Tensor,
        inputs: Tensor,
        state: Tensor,
        *,
        carry: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one time step of the recurrence, without its reset or per-step stores.

        What a rollout runs once per environment step; any reset is the
        caller's, applied to ``state`` first.

        Args:
          combined: Projected gates, ``[batch, 3 * width]``.
          inputs: The layer input, ``[batch, width]``.
          state: The carry, ``[batch, width]``.
          carry: Where the next carry is written; a new tensor if None. It
            may be ``state`` itself, which is then advanced in place.

        Returns:
          outputs: ``[batch, width]`` in the input dtype.
          state: The next carry, ``[batch, width]``; ``carry`` if given.

        """
        ...

    def backward(
        self,
        combined: Tensor,
        inputs: Tensor,
        states: Tensor,
        terminals: Tensor,
        grad_outputs: Tensor,
    ) -> ScanBackward:
        """Run the recurrence backward from the gradient of ``outputs``.

        Args:
          combined: As in the forward.
          inputs: As in the forward.
          states: The forward's ``states``.
          terminals: As in the forward.
          grad_outputs: Gradient of the forward's ``outputs``, same shape and
            dtype.

        Returns:
          result: Gradients of the gates, the input and the initial carry.

        """
        ...


class TorchScan:
    """The reference scan: the recurrence's arithmetic, one torch op at a time."""

    class Config(Fig["TorchScan"]):
        """Build the reference scan; it has nothing to configure."""

    def __init__(self, config: Config) -> None:
        del config

    def __call__(
        self,
        combined: Tensor,
        inputs: Tensor,
        initial: Tensor,
        terminals: Tensor,
    ) -> ScanForward:
        """Run the recurrence forward, one step at a time.

        Args:
          combined: Projected gates, ``[batch, time, 3 * width]``.
          inputs: The layer input, ``[batch, time, width]``.
          initial: The carry before the first step, ``[batch, width]``.
          terminals: Nonzero where the carry resets before that step.

        Returns:
          result: Outputs, final carry and the per-step carries.

        """
        hidden, gate, highway = combined.float().chunk(3, dim=-1)
        resets = terminals != 0
        state = initial.float()
        states: list[Tensor] = []
        outputs: list[Tensor] = []
        for time in range(inputs.shape[1]):
            state = torch.where(resets[:, time, None], 0.0, state)
            states.append(state.to(initial.dtype))
            carry = torch.lerp(
                state,
                _candidate(hidden[:, time]),
                torch.sigmoid(gate[:, time]),
            )
            strength = torch.sigmoid(highway[:, time])
            outputs.append(
                (strength * carry + (1 - strength) * inputs[:, time].float()).to(
                    inputs.dtype,
                ),
            )
            state = carry.to(initial.dtype).float()
        return ScanForward(
            outputs=torch.stack(outputs, dim=1),
            final=state.to(initial.dtype),
            states=torch.stack(states, dim=1),
        )

    def step(
        self,
        combined: Tensor,
        inputs: Tensor,
        state: Tensor,
        *,
        carry: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one time step of the recurrence.

        Args:
          combined: Projected gates, ``[batch, 3 * width]``.
          inputs: The layer input, ``[batch, width]``.
          state: The carry, ``[batch, width]``.
          carry: Where the next carry is written, as :meth:`Scan.step` takes it.

        Returns:
          outputs: ``[batch, width]`` in the input dtype.
          state: The next carry; ``carry`` if given.

        """
        hidden, gate, highway = combined.float().chunk(3, dim=1)
        updated = torch.lerp(state.float(), _candidate(hidden), torch.sigmoid(gate))
        strength = torch.sigmoid(highway)
        outputs = strength * updated + (1 - strength) * inputs.float()
        if carry is None:
            return outputs.to(inputs.dtype), updated.to(state.dtype)
        return outputs.to(inputs.dtype), carry.copy_(updated)

    def backward(
        self,
        combined: Tensor,
        inputs: Tensor,
        states: Tensor,
        terminals: Tensor,
        grad_outputs: Tensor,
    ) -> ScanBackward:
        """Run the recurrence backward, one step at a time from the last.

        Args:
          combined: As in the forward.
          inputs: As in the forward.
          states: The forward's ``states``.
          terminals: As in the forward.
          grad_outputs: Gradient of the forward's ``outputs``.

        Returns:
          result: Gradients of the gates, the input and the initial carry.

        """
        hidden, gate, highway = combined.float().chunk(3, dim=-1)
        resets = terminals != 0
        grad_combined = torch.empty_like(combined)
        grad_inputs = torch.empty_like(inputs)
        dh = torch.zeros_like(states[:, 0])
        for time in range(inputs.shape[1] - 1, -1, -1):
            previous = states[:, time].float()
            z = torch.sigmoid(gate[:, time])
            candidate = _candidate(hidden[:, time])
            carry = torch.lerp(previous, candidate, z)
            strength = torch.sigmoid(highway[:, time])
            current = grad_outputs[:, time].float()
            grad_highway = (
                current * (carry - inputs[:, time].float()) * strength * (1 - strength)
            )
            grad_inputs[:, time] = current * (1 - strength)
            total = dh + current * strength
            grad_candidate = total * z
            grad_gate = total * (candidate - previous) * z * (1 - z)
            grad_hidden = torch.where(
                hidden[:, time] >= 0,
                grad_candidate,
                grad_candidate * candidate * (1 - candidate),
            )
            grad_combined[:, time] = torch.cat(
                (grad_hidden, grad_gate, grad_highway),
                dim=1,
            )
            dh = torch.where(resets[:, time, None], 0.0, total * (1 - z))
        return ScanBackward(
            grad_combined=grad_combined,
            grad_inputs=grad_inputs,
            grad_initial=dh.to(states.dtype),
        )


class MinGRUBlock(nn.Module):
    """One gate projection and one recurrence over its output."""

    class Config(Fig["MinGRUBlock"]):
        """Configure one block; a parent may fill the width and dtype."""

        channels_hidden: int = -1
        """Width of the input, the carry and the output."""

        proj_gates: Linear.Config = field(default_factory=Linear.Config)
        """The ``width -> 3 * width`` projection into hidden, gate, highway."""

        scan: Makeable[Scan] = field(default_factory=TorchScan.Config)
        """The recurrence: the torch reference, or the Triton kernels."""

        dtype: torch.dtype | None = None
        """Parameter dtype, pushed into ``proj_gates`` where it has none."""

        @override
        def finalize(self) -> Self:
            self.proj_gates.channels_in = self.channels_hidden
            self.proj_gates.channels_out = 3 * self.channels_hidden
            if self.proj_gates.dtype is None:
                self.proj_gates.dtype = self.dtype
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.proj_gates = config.proj_gates.make()
        self.scan = config.scan.make()

    @override
    def forward(
        self,
        inputs: Tensor,
        initial: Tensor,
        terminals: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Project the gates and run the recurrence.

        Args:
          inputs: ``[batch, time, width]``.
          initial: The carry before the first step, ``[batch, width]``.
          terminals: Nonzero where the carry resets before that step,
            ``[batch, time]``.

        Returns:
          outputs: ``[batch, time, width]`` in the input dtype; autograd
            differentiates them through :meth:`Scan.backward`.
          final: The carry after the last step, ``[batch, width]``; not
            differentiated.

        """
        return _Recurrence.apply(
            self.scan,
            self.proj_gates(inputs),
            inputs,
            initial,
            terminals,
        )

    def step(
        self,
        inputs: Tensor,
        state: Tensor,
        *,
        carry: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run one time step: the projection, then :meth:`Scan.step`.

        Args:
          inputs: ``[batch, width]``.
          state: The carry, ``[batch, width]``, already reset where a
            sequence starts.
          carry: Where the next carry goes, as :meth:`Scan.step` takes it.

        Returns:
          outputs: ``[batch, width]``.
          state: The next carry.

        """
        return self.scan.step(self.proj_gates(inputs), inputs, state, carry=carry)


__all__ = [
    "Highway",
    "MinGRU",
    "MinGRUBlock",
    "Scan",
    "ScanBackward",
    "ScanForward",
    "SigmoidHighway",
    "TorchScan",
]


class _RecurrenceContext(Protocol):
    """What :class:`_Recurrence` keeps between its forward and its backward."""

    scan: Scan
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor) -> None: ...

    def mark_non_differentiable(self, *tensors: Tensor) -> None: ...

    def set_materialize_grads(self, value: bool) -> None: ...


def _recurrence_backward(
    ctx: _RecurrenceContext,
    /,
    *grad_outputs: Tensor | None,
) -> tuple[None, Tensor, Tensor, Tensor, None]:
    """Run the scan's own backward from the outputs' gradient."""
    grad, _ = grad_outputs
    assert isinstance(grad, Tensor)
    combined, inputs, states, terminals = ctx.saved_tensors
    # Autograd may hand over a strided gradient (an expanded ``sum``'s); the
    # kernels address contiguous memory.
    result = ctx.scan.backward(combined, inputs, states, terminals, grad.contiguous())
    return None, result.grad_combined, result.grad_inputs, result.grad_initial, None


# The block input reaches the loss through the projection and through the highway;
# autograd adds the two gradients in one bf16 add (fp32 opmath, rounded once), which
# is the sum PufferLib's backward forms. The final carry's gradient is never seeded
# into the walk, so the final carry is marked non-differentiable rather than
# silently dropped.
class _Recurrence(torch.autograd.Function):
    """One layer's scan as an autograd node whose backward is the scan's own."""

    @classmethod
    @override
    def forward(
        cls,
        ctx: _RecurrenceContext,
        /,
        scan: Scan,
        combined: Tensor,
        inputs: Tensor,
        initial: Tensor,
        terminals: Tensor,
    ) -> tuple[Tensor, Tensor]:
        result = scan(combined, inputs, initial, terminals)
        ctx.scan = scan
        ctx.save_for_backward(combined, inputs, result.states, terminals)
        ctx.mark_non_differentiable(result.final)
        # An unseeded final carry then arrives as None, not as a zeroed buffer.
        ctx.set_materialize_grads(False)
        return result.outputs, result.final

    # Torch declares ``backward`` a staticmethod, and an override must stay one.
    backward = staticmethod(_recurrence_backward)


# An inclusive Hillis-Steele parallel scan over the associative affine-map composition
# ``combine((A,B),(a,b)) = (a*A, a*B+b)``: after ``ceil(log2(time))`` doubling rounds,
# ``(decay,innovation)`` at position ``t`` holds the composed map from the sequence
# start through ``t``. A ``decay`` of exactly zero (a reset) composes to zero for every
# later position, so it discards `initial` and every prior step with no special casing
# -- the same reason a log-space cumulative-sum scan is not used here, since ``log(0)``
# would need segment-aware handling to recover this property.
def _scan_affine(decay: Tensor, *, innovation: Tensor, initial: Tensor) -> Tensor:
    """Solve ``h_t = decay_t*h_(t-1)+innovation_t`` for every ``t`` at once."""
    time = decay.shape[1]
    coefficient, offset = decay, innovation
    for exponent in range((time - 1).bit_length()):
        stride = 1 << exponent
        shifted_coefficient = torch.cat(
            (torch.ones_like(coefficient[:, :stride]), coefficient[:, :-stride]),
            dim=1,
        )
        shifted_offset = torch.cat(
            (torch.zeros_like(offset[:, :stride]), offset[:, :-stride]),
            dim=1,
        )
        offset = coefficient * shifted_offset + offset
        coefficient = coefficient * shifted_coefficient
    return coefficient * initial[:, None, :] + offset


def _candidate(hidden: Tensor) -> Tensor:
    """Return the candidate: a shifted identity above zero, a sigmoid below."""
    return torch.where(hidden >= 0, hidden + 0.5, torch.sigmoid(hidden))
