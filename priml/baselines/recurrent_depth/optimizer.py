"""Their ``ELLISAdam``, on the path the paper's run takes: atan2 Adam, clipped, warm-started.

A port of ``ELLISAdam`` and ``_single_tensor_modded_adamw`` from
seal-rg/recurrent-pretraining ``recpre/optim.py`` at commit
1ea7220ec7eb42d13e89db0663df254d0bcdc28e (Apache-2.0), with the options
``launch_configs/frontier_nebel_512_nodes.yaml`` sets: ``running_init``,
``update_clipping``, ``atan_adam``, and ``decouple_wd`` on; every other option
at its default, off. The branches those options select are the only ones
ported, each in their operation order:

- The moments start at the first gradient and its square, not zero.
- The step is divided by the RMS of ``g^2 / v`` when it exceeds one (the
  update clipping of Wortsman et al.).
- The update is ``atan2(m, sqrt(v / (1 - beta2^t)))``, which has no epsilon
  (Everett et al.); epsilon only floors ``v`` inside the clip.
- Weight decay is ``1 - lr / lr_0 * wd``: it follows the schedule's ratio to
  the initial rate rather than the rate itself.

The rate a group holds is a float32 tensor, as their ``train_step`` writes it,
and the step count a long tensor; both enter the arithmetic as tensors.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast, overload, override

from configgle import Fig
from torch import Tensor
from torch.optim import Optimizer

import numpy as np
import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class EllisAdam(Optimizer):
    """Atan2 Adam with update clipping, gradient-initialized moments, scheduled decay."""

    class Config(Fig["Callable[..., EllisAdam]"]):
        """Rate, betas, the clip's epsilon, and decoupled weight decay.

        ``make()`` yields a constructor awaiting the parameters.
        """

        lr: float = 4e-5
        """Initial rate (``optim_config.lr``); the decay is scaled by the rate over it."""

        betas: tuple[float, float] = (0.9, 0.95)
        """Moment decay rates (``optim_config.betas``)."""

        eps: float = 1e-6
        """Floor of the squared moment, squared, inside the update clip."""

        weight_decay: float = 4e-5
        """Decoupled weight decay at the initial rate (``optim_config.weight_decay``)."""

        @override
        def make(self) -> Callable[..., EllisAdam]:
            """Return a constructor awaiting the parameters to optimize."""
            final = self.finalized()
            return partial(
                EllisAdam,
                lr=final.lr,
                betas=final.betas,
                eps=final.eps,
                weight_decay=final.weight_decay,
            )

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict[str, object]],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        defaults: dict[str, object] = {
            "lr": torch.tensor(lr, dtype=torch.float32),
            "init_lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], Tensor | float]) -> Tensor | float: ...

    @override
    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], Tensor | float] | None = None,
    ) -> Tensor | float | None:
        """Update every parameter with a gradient, group by group.

        Args:
          closure: Recomputes the loss; called first when given.

        Returns:
          loss: The closure's value, or None.

        """
        loss: Tensor | float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = cast(tuple[float, float], group["betas"])
            for p in cast(list[Tensor], group["params"]):
                if p.grad is not None:
                    self._update(p, p.grad, group, beta1=beta1, beta2=beta2)
        return loss

    def _update(
        self,
        param: Tensor,
        grad: Tensor,
        group: dict[str, object],
        *,
        beta1: float,
        beta2: float,
    ) -> None:
        """One parameter's step, in ``_single_tensor_modded_adamw``'s order."""
        state = cast(dict[str, Tensor], self.state[param])
        if not state:
            state["step"] = torch.tensor(0)
            state["exp_avg"] = grad.clone()
            state["exp_avg_sq"] = grad.pow(2).clone()
        exp_avg, exp_avg_sq, step = state["exp_avg"], state["exp_avg_sq"], state["step"]
        lr = cast(Tensor, group["lr"])
        eps = cast(float, group["eps"])
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        rms = grad.pow(2).div_(exp_avg_sq.clamp_(min=eps**2)).mean().sqrt()
        step_size = lr.clone() / rms.clamp(min=1.0)
        step += 1
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 - beta2**step
        # Their ``math.sqrt`` of the float32 tensor, in double: a ``**`` on the
        # tensor would round the root to float32 first. IEEE sqrt is correctly
        # rounded, so numpy's double sqrt is the same bits.
        bias_correction2_sqrt = float(
            cast(np.float64, np.sqrt(float(bias_correction2))),
        )
        step_size = step_size / bias_correction1
        init_lr = cast(float, group["init_lr"])
        param.mul_(1 - lr / init_lr * cast(float, group["weight_decay"]))
        update = torch.atan2(exp_avg, exp_avg_sq.sqrt().div_(bias_correction2_sqrt))
        param.add_(update, alpha=cast(float, -step_size))
