"""Activations of the MLS-Bench ``dl-activation-function`` baselines.

Each fills
:attr:`~priml.baselines.mlsbench.dl.vision.model.ResNet.Config.activation`,
the slot the task's editable ``CustomActivation`` becomes. ReLU, SiLU and GELU
need nothing here: :func:`priml.model.swiglu.relu`,
:func:`priml.model.swiglu.silu` and :func:`priml.model.swiglu.gelu`
call the same torch functions as the reference's ``F.relu``, ``F.silu`` and
``F.gelu``.

Every expression keeps the reference's operations: a run that must reproduce
the reference bit for bit follows its arithmetic, so an algebraically equal
rewrite, a fused kernel included, is not a refactor.
"""

from __future__ import annotations

from torch import Tensor
from torch.nn import functional

import torch


def mish(x: Tensor) -> Tensor:
    """Apply ``x * tanh(softplus(x))``.

    Args:
      x: Pre-activation values, any shape.

    Returns:
      activated: ``x * tanh(log(1 + exp(x)))``, elementwise, with softplus
        returning ``x`` itself above torch's threshold of 20.

    References:
      https://arxiv.org/abs/1908.08681
        Misra 2020, "Mish: A Self Regularized Non-Monotonic Activation
        Function."

    """
    return x * torch.tanh(functional.softplus(x))
