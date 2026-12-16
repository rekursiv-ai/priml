"""Canonical tests for ``ResidualMix``.

Regenerate canonical artifacts through pytest so Priml's deterministic setup
applies::

    uv --quiet run --frozen pytest priml/model/residual_mix_test.py --regenerate-b4b
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.residual_mix import ResidualMix
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_residual_mix_config_pprint() -> None:
    assert_pprint_golden(
        test_file=__file__,
        name="residual_mix",
        config=ResidualMix.Config(num_layers=2, running=0.5, original=0.25),
    )


def test_residual_mix_forward_and_open_kwargs() -> None:
    module = ResidualMix.Config(num_layers=2, running=0.5, original=0.25).make()
    x = torch.tensor([[2.0, 4.0]])
    original = torch.tensor([[8.0, 12.0]])

    output = module(x, original=original, layer=1, message=object())

    assert torch.equal(output, torch.tensor([[3.0, 5.0]]))


def test_residual_mix_bfb() -> None:
    def run(module: nn.Module, inputs: tuple[Tensor, Tensor]) -> Tensor:
        assert isinstance(module, ResidualMix)
        return module(inputs[0], original=inputs[1], layer=1, message=object())

    assert_bfb_against_golden(
        golden_dir=_CWD / "testdata",
        golden_name="residual_mix",
        build_module=lambda: ResidualMix.Config(num_layers=2).make(),
        build_input=lambda: (weyl_randn(2, 3, 4), weyl_randn(2, 3, 4, salt=1)),
        seed=0,
        run=run,
    )


def test_residual_mix_is_placed_and_traces() -> None:
    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, ResidualMix)
        return module(inputs[0], original=inputs[1], layer=1)

    config = ResidualMix.Config(num_layers=5)
    module = config.make()
    x = torch.randn(2, 3, 4, requires_grad=True)
    original = torch.randn(2, 3, 4, requires_grad=True)
    assert_forward_placed(module, (x, original), run)
    traced = cost(config, x, keywords={"original": original, "layer": 1})
    assert traced.params == sum(p.numel() for p in module.parameters())


def test_residual_mix_needs_a_positive_layer_count() -> None:
    config = ResidualMix.Config()
    with pytest.raises(ValueError, match="num_layers must be positive") as error:
        config.make()
    assert str(error.value) == (
        "num_layers must be positive; got -1. It is normally inherited from the "
        "stack during finalize."
    )
    config.num_layers = 0
    with pytest.raises(ValueError, match="got 0"):
        config.make()
    # One layer is the smallest stack ``ResidualMix.__init__`` accepts.
    config.num_layers = 1
    assert config.make().running.shape == (1,)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
