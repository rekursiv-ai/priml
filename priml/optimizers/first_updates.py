"""Stop a run whose first updates show that it is not learning.

A zero learning rate, a detached loss, a frozen adapter, or a step too small for the
parameters' precision all train to the end without an error. Each leaves a mark on the
first few updates: some parameter that should move does not.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from functools import partial
from typing import cast, override

import logging

from configgle import Fig, Makeable, PartialConfig
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer

import torch

from priml.optimizers.composite import build_optimizer


logger = logging.getLogger(__name__)


class FirstUpdates:
    """Watch an optimizer's first updates, then report or raise and step aside.

    A parameter may sit out one update: a schedule can start at zero, and a LoRA's first
    factor has no gradient until its second has moved. It may not sit out all of them.
    """

    class Config(Fig["Callable[..., Optimizer]"]):
        """Fills an optimizer slot; what it makes builds ``optimizer``, watched."""

        optimizer: Makeable[Callable[..., Optimizer]] = field(
            default_factory=lambda: PartialConfig(torch.optim.AdamW),
        )
        """Builds the optimizer to watch."""

        updates: int = 3
        """Updates to watch before the verdict."""

        @override
        def make(self) -> Callable[..., Optimizer]:
            """Return a builder awaiting the model whose parameters to watch.

            Returns:
              build: Takes an ``nn.Module``, returns its optimizer.

            Raises:
              ValueError: ``updates`` is not positive.

            """
            final = self.finalized()
            if final.updates < 1:
                raise ValueError(f"updates must be positive; got {final.updates}.")
            return partial(
                _watched,
                build=final.optimizer.make(),
                updates=final.updates,
            )

    def __init__(self, model: nn.Module, optimizer: Optimizer, *, updates: int) -> None:
        # A rank may hold none of a sharded parameter, and says nothing of it.
        self.parameters = {
            name: p for name, p in model.named_parameters() if _local(p).numel()
        }
        self.updates = updates
        self.seen = 0
        self.rates: list[float] = []
        self.before = {name: _hash(p) for name, p in self.parameters.items()}
        self.samples = {name: _sample(p) for name, p in self.parameters.items()}
        self.gradients: dict[str, Tensor] = {}
        """Largest gradient magnitude of each parameter that had one."""
        # The hooks stay: torch is going through them when the watch ends, and to remove
        # one then breaks off any that come after.
        self.watching = True
        optimizer.register_step_pre_hook(self._before_step)
        optimizer.register_step_post_hook(self._after_step)
        optimizer.register_load_state_dict_post_hook(self._stand_aside)

    # A resumed run's first updates were watched when it started. These may come at the
    # end of a schedule, whose rate moves nothing.
    def _stand_aside(self, *args: object) -> None:
        """Stop watching."""
        del args
        self.watching = False

    def _before_step(self, optimizer: Optimizer, *args: object) -> None:
        """Record the rate and every gradient the update will read."""
        del args
        if not self.watching:
            return
        rates = [cast("float", g["lr"]) for g in optimizer.param_groups]
        self.rates.append(float(max(rates)))
        for name, parameter in self.parameters.items():
            if parameter.grad is None:
                continue
            peak = _local(parameter.grad).detach().abs().amax().float()
            earlier = self.gradients.get(name)
            # ``maximum`` keeps a NaN from any update.
            self.gradients[name] = (
                peak if earlier is None else torch.maximum(earlier, peak)
            )

    def _after_step(self, optimizer: Optimizer, *args: object) -> None:
        """Give the verdict after the last watched update."""
        del args
        if not self.watching:
            return
        self.seen += 1
        if self.seen < self.updates:
            return
        self._stand_aside()
        owned = {
            id(p)
            for group in optimizer.param_groups
            for p in cast("list[Tensor]", group["params"])
        }
        faults = self._faults(owned)
        if faults:
            raise RuntimeError(
                f"Not learning after {self.updates} updates at rates {self.rates}: "
                + "; ".join(
                    f"{len(names)} parameter(s) {fault}, e.g. {names[0]}"
                    for fault, names in faults.items()
                ),
            )
        logger.info(
            "First %d updates: rates %s, %d parameters moved by %.1e of their size, "
            "largest gradient %.1e.",
            self.updates,
            self.rates,
            len(owned),
            self._movement(owned),
            max(float(g) for g in self.gradients.values()),
        )

    def _faults(self, owned: set[int]) -> dict[str, list[str]]:
        """Name the parameters at fault, by what is wrong with them."""
        faults: dict[str, list[str]] = {}
        for name, parameter in self.parameters.items():
            moved = not torch.equal(_hash(parameter), self.before[name])
            gradient = self.gradients.get(name)
            fault = ""
            if id(parameter) not in owned:
                fault = "moved though frozen" if moved else ""
            elif gradient is None or not gradient:
                fault = "got no gradient"
            elif not gradient.isfinite():
                fault = "got a gradient that is not finite"
            elif not moved:
                fault = "did not move"
            if fault:
                faults.setdefault(fault, []).append(name)
        return faults

    def _movement(self, owned: set[int]) -> float:
        """Return the size of the updates over that of the parameters, from samples."""
        names = [name for name, p in self.parameters.items() if id(p) in owned]
        before = torch.cat([self.samples[name] for name in names])
        after = torch.cat([_sample(self.parameters[name]) for name in names])
        return float((after - before).norm() / before.norm())


def _watched(
    model: nn.Module,
    *,
    build: Callable[..., Optimizer],
    updates: int,
) -> Optimizer:
    """Build an optimizer over ``model`` and watch its first updates."""
    optimizer = build_optimizer(build, model)
    FirstUpdates(model, optimizer, updates=updates)
    return optimizer


def _local(tensor: Tensor) -> Tensor:
    """Return this rank's part of a tensor."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _hash(parameter: Tensor) -> Tensor:
    """Hash this rank's values and their places to a scalar on the host."""
    flat = _local(parameter).detach().flatten()
    total = torch.zeros((), dtype=torch.int64, device=flat.device)
    for start in range(0, len(flat), 1 << 20):
        x = flat[start : start + (1 << 20)]
        places = torch.arange(start, start + len(x), device=x.device)
        # Widened, so that a cast that loses nothing changes no value.
        x = x.double().view(torch.int64) if x.is_floating_point() else x
        # SplitMix64 (https://doi.org/10.1145/2660193.2660195). A plain sum or
        # exclusive-or of the bits cancels when equal elements take equal steps, as
        # a norm's or a zero-initialized weight's do.
        x = x + places * -0x61C8864680B583EB
        for shift, factor in (
            (30, -0x40A7B892E31B1A47),
            (27, -0x6B2FB644ECCEEE15),
            (31, 1),
        ):
            x = (x ^ ((x >> shift) & ((1 << (64 - shift)) - 1))) * factor
        total += x.sum()
    # A run may put a frozen parameter on another device before the verdict.
    return total.cpu()


def _sample(parameter: Tensor) -> Tensor:
    """Copy at most 1,024 evenly spaced elements to the host."""
    flat = _local(parameter).detach().flatten()
    step = max(1, -(-len(flat) // 1_024))
    return flat[::step].to("cpu", torch.float32, copy=True)
