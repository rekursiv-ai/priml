"""Tests for the ``dl-activation-function`` activations, against their closed forms."""

from __future__ import annotations

import torch

from priml.baselines.mlsbench.dl.activation.activations import mish


def test_mish_is_x_times_tanh_of_softplus() -> None:
    x = torch.tensor([-3.0, 0.0, 1.0, 30.0], dtype=torch.float64)
    expected = x * torch.tanh(torch.log1p(torch.exp(x)))
    torch.testing.assert_close(mish(x), expected, rtol=1e-12, atol=0.0)


def test_mish_gradient_matches_its_closed_form() -> None:
    x = torch.tensor([-1.5, 0.0, 2.0], dtype=torch.float64, requires_grad=True)
    mish(x).sum().backward()
    assert x.grad is not None
    sp = torch.nn.functional.softplus(x.detach())
    expected = torch.tanh(sp) + x.detach() * (1 - torch.tanh(sp) ** 2) * torch.sigmoid(
        x.detach(),
    )
    torch.testing.assert_close(x.grad, expected, rtol=1e-12, atol=0.0)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
