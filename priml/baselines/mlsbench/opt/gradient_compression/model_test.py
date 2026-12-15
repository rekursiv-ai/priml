"""Tests for the VGG-11 network."""

from __future__ import annotations

from typing import Final

import torch

from priml.baselines.mlsbench.opt.gradient_compression.model import VGG
from priml.cost import cost
from priml.testing.devices import assert_forward_placed


BATCH: Final = 2
"""Images of the traced run."""


def tiny() -> VGG:
    """Return a two-stage VGG with three classes."""
    config = VGG.Config()
    config.channels_in = 3
    config.channels_out = 5
    config.channels_hidden = ((4,), (6, 7))
    config.channels_head = (8, 9)
    return config.make()


def test_the_network_traces_and_makes_its_tensors_on_the_inputs_device() -> None:
    config = VGG.Config()
    config.channels_in = 3
    config.channels_out = 5
    config.channels_hidden = ((4,), (6, 7))
    config.channels_head = (8, 9)
    # Two stages halve both sides to 1.
    media = torch.randn(BATCH, 3, 4, 5, requires_grad=True)
    model = config.make()
    assert cost(config, media).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, media)


def test_the_default_is_vgg11_with_a_three_layer_classifier() -> None:
    config = VGG.Config()
    assert sum(map(len, config.channels_hidden)) == 8
    assert config.channels_head == (512, 512)
    assert config.dropout == 0.5


def test_layers_are_registered_in_the_reference_order() -> None:
    """The reference's ReLUs run in place: five of them, three convolutions and two hidden layers."""
    relus = [m for m in tiny().modules() if isinstance(m, torch.nn.ReLU)]
    assert [relu.inplace for relu in relus] == [True] * 5
    names = [name for name, _ in tiny().state_dict().items()]
    assert names[:2] == ["features.0.weight", "features.0.bias"]
    # Conv, norm, ReLU, then the stage's max pool at index 3: the next conv is 4.
    assert "features.4.weight" in names
    assert "features.3.weight" not in names
    assert [n for n in names if n.startswith("classifier")] == [
        "classifier.0.weight",
        "classifier.0.bias",
        "classifier.3.weight",
        "classifier.3.bias",
        "classifier.6.weight",
        "classifier.6.bias",
    ]


def test_forward_pools_globally_and_drops_only_in_training() -> None:
    model = tiny()
    media = torch.randn(2, 3, 4, 6, generator=torch.Generator().manual_seed(0))
    model.eval()
    first = model(media)
    assert first.shape == (2, 5)
    assert torch.equal(first, model(media))
    model.train()
    state = torch.get_rng_state()
    _ = model(media)
    assert not torch.equal(torch.get_rng_state(), state)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
