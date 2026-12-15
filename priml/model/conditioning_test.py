"""Tests for diffusion timestep and label conditioning."""

from __future__ import annotations

import math

from configgle import InlineConfig

import pytest
import torch

from priml.cost import cost
from priml.math.diffusion.conditioning import timestep_embedding
from priml.model.conditioning import (
    CategorySlotFiLM,
    LabelEmbedder,
    SigmoidResidualGate,
    TimestepEmbedder,
)
from priml.model.linear import Linear
from priml.testing.devices import assert_forward_placed


def test_timestep_embedder_features_and_forward() -> None:
    config = TimestepEmbedder.Config(4, channels_frequency=6, max_period=100.0)
    embedder = config.make()
    times = torch.tensor([0.25, 0.75])
    features = embedder.frequencies(times)
    assert features.shape == (2, 6)
    torch.testing.assert_close(features, timestep_embedding(times, 6, 100.0))
    assert embedder(times, ignored=True).shape == (2, 4)


def test_timestep_embedder_traces_and_places_its_forward() -> None:
    config = TimestepEmbedder.Config()
    config.channels_out = 4
    config.channels_frequency = 6
    config.max_period = 100.0
    times = torch.tensor([0.2, 0.4, 0.6], requires_grad=True)
    module = config.make()
    assert cost(config, times).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, times)


def test_timestep_embedder_accepts_custom_activation() -> None:
    config = TimestepEmbedder.Config(
        4,
        channels_frequency=6,
        activation=InlineConfig(torch.nn.ReLU),
    )
    embedder = config.make()
    first = embedder.mlp[0]
    activation = embedder.mlp[1]
    second = embedder.mlp[2]
    assert isinstance(first, torch.nn.Linear)
    assert isinstance(activation, torch.nn.ReLU)
    assert isinstance(second, torch.nn.Linear)
    assert first.bias is not None
    assert second.bias is not None
    assert first.weight.shape == (4, 6)
    assert second.weight.shape == (4, 4)


def test_token_drop_uses_device_and_strict_probability_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fixed_random(size: int, *, device: torch.device) -> torch.Tensor:
        if device.type == "cpu":
            assert size == 3
            assert device.type == "cpu"
        return torch.full((size,), 0.5, device=device)

    monkeypatch.setattr(torch, "rand", fixed_random)
    embedder = LabelEmbedder.Config(5, 4, dropout=0.5).make()
    labels = torch.tensor([0, 2, 4])
    assert torch.equal(embedder.token_drop(labels), labels)
    assert embedder.token_drop(torch.empty((2,), device="meta")).device.type == "meta"


@pytest.mark.parametrize("dropout", [math.nan, -0.1, 1.0])
def test_label_embedder_rejects_invalid_dropout(dropout: float) -> None:
    with pytest.raises(ValueError, match="dropout"):
        LabelEmbedder.Config(5, 4, dropout=dropout).finalize()


def test_label_embedder_forced_and_training_drop_paths() -> None:
    config = LabelEmbedder.Config(5, 4, dropout=0.5)
    embedder = config.make()
    assert config.num_rows == 6
    labels = torch.tensor([0, 2, 4])
    forced = embedder(labels, force_drop=torch.tensor([True, False, True]))
    expected_labels = torch.tensor([5, 2, 5])
    assert torch.equal(forced, embedder.embedding_table(expected_labels))
    embedder.eval()
    assert torch.equal(embedder(labels), embedder.embedding_table(labels))
    embedder.train()
    torch.manual_seed(0)
    dropped = embedder.token_drop(labels)
    assert dropped.shape == labels.shape
    assert torch.all((dropped == labels) | (dropped == 5))
    torch.manual_seed(0)
    assert torch.equal(embedder(labels), embedder.embedding_table(dropped))


def test_label_embedder_without_dropout_has_no_null_row() -> None:
    config = LabelEmbedder.Config(5, 4, dropout=0.0)
    embedder = config.make()
    assert config.num_rows == 5
    assert embedder(torch.tensor([1, 3])).shape == (2, 4)


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_label_embedder_traces_and_places_its_forward(dropout: float) -> None:
    config = LabelEmbedder.Config()
    config.channels_in = 5
    config.channels_out = 4
    config.dropout = dropout
    labels = torch.tensor([1, 3, 4])
    module = config.make()
    assert cost(config, labels).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, labels)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            CategorySlotFiLM.Config(num_categories=0, channels_out=4),
            "Category, augmentation, and slot counts",
        ),
        (
            CategorySlotFiLM.Config(channels_out=-2),
            "CategorySlotFiLM requires positive channels_out",
        ),
    ],
)
def test_category_slot_film_rejects_invalid_config_geometry(
    config: CategorySlotFiLM.Config,
    message: str,
) -> None:
    config.finalize()
    with pytest.raises(ValueError, match=message):
        config.make()


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (
            CategorySlotFiLM.Config(channels_out=0),
            "CategorySlotFiLM requires positive channels_out",
        ),
        (
            CategorySlotFiLM.Config(num_slots=0, channels_out=4),
            "Category, augmentation, and slot counts",
        ),
        (
            CategorySlotFiLM.Config(num_slots=4, channels_out=4),
            "channels_out must provide a channel for each slot and the base",
        ),
    ],
)
def test_category_slot_film_constructor_checks_raw_geometry(
    config: CategorySlotFiLM.Config,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CategorySlotFiLM(config)


@pytest.mark.parametrize(
    ("augmentations", "slots", "width", "message"),
    [
        (0, 1, 4, r"^Category, augmentation, and slot counts must be positive\.$"),
        (3, 1, 0, r"^CategorySlotFiLM requires positive channels_out\.$"),
        (
            3,
            1,
            # CategorySlotFiLM.__init__ needs a channel per slot and the base.
            1,
            (
                r"^CategorySlotFiLM channels_out must provide a channel for each "
                r"slot and the base\.$"
            ),
        ),
    ],
)
def test_category_slot_film_names_the_geometry_it_rejects(
    augmentations: int,
    slots: int,
    width: int,
    message: str,
) -> None:
    config = CategorySlotFiLM.Config()
    config.num_categories = 2
    config.num_augmentations = augmentations
    config.num_slots = slots
    config.channels_out = width
    with pytest.raises(ValueError, match=message):
        CategorySlotFiLM(config)


def test_category_slot_film_splits_its_width_into_a_base_and_equal_slots() -> None:
    config = CategorySlotFiLM.Config()
    config.num_categories = 2
    config.num_augmentations = 3
    config.num_slots = 2
    config.channels_out = 9
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        module = config.make()
        after = torch.get_rng_state()
        torch.manual_seed(7)
        torch.empty(2, 9).normal_()
        torch.empty(3, 9).normal_()
        for _ in range(2):
            projection = Linear.Config()
            projection.channels_in = 2 * 9
            projection.channels_out = 9
            projection.bias = True
            projection.init_bias = None
            projection.make()
        assert torch.equal(torch.get_rng_state(), after)
    assert (module.channels_out, module.num_slots) == (9, 2)
    assert (module.slot_dim, module.base_dim) == (9 // 3, 9 - 2 * (9 // 3))
    assert module.slot_base.shape == (1, 3)
    assert module.slot_embeddings.shape == (1, 2, 3)
    for film in (module.film_gamma, module.film_beta):
        assert film.bias is not None
        assert film.bias.count_nonzero() > 0
    config.channels_out = 3
    tight = config.make()
    assert (tight.slot_dim, tight.base_dim) == (1, 1)


def test_sigmoid_residual_gate_starts_open_with_one_square_projection() -> None:
    config = SigmoidResidualGate.Config()
    config.channels_out = 4
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        module = config.make()
        after = torch.get_rng_state()
        torch.manual_seed(3)
        projection = Linear.Config()
        projection.channels_in = projection.channels_out = 4
        projection.bias = True
        projection.init_bias = None
        projection.make()
        assert torch.equal(torch.get_rng_state(), after)
    assert module.channels_out == 4
    assert module.linear.weight.shape == (4, 4)
    output = module(torch.ones(3, 4))
    assert torch.equal(output, torch.sigmoid(torch.full((3, 4), 2.0)))


def test_category_slot_film_composes_slots_and_resets_semantic_tables() -> None:
    config = CategorySlotFiLM.Config(
        num_categories=3,
        num_augmentations=2,
        num_slots=2,
        channels_out=6,
    )
    module = config.make()
    category = torch.tensor([0, 2, 1])
    augmentation = torch.tensor([1, 0, 1])
    permutation = torch.tensor([[1, 0], [0, 1], [1, 0]])
    output = module(category, augmentation, permutation)
    assert output.shape == (3, 6)
    assert torch.isfinite(output).all()
    with torch.no_grad():
        module.category_embed.weight.fill_(1)
        module.augmentation_embed.weight.fill_(1)
        module.slot_base.fill_(1)
        module.slot_embeddings.fill_(1)
    module.reset_parameters()
    assert torch.equal(
        module.category_embed.weight,
        torch.zeros_like(module.category_embed.weight),
    )
    assert torch.equal(
        module.augmentation_embed.weight,
        torch.zeros_like(module.augmentation_embed.weight),
    )
    assert torch.equal(module.slot_base, torch.zeros_like(module.slot_base))
    assert torch.equal(module.slot_embeddings, torch.zeros_like(module.slot_embeddings))


def test_category_slot_film_traces_and_places_its_forward() -> None:
    config = CategorySlotFiLM.Config()
    config.num_categories = 4
    config.num_augmentations = 2
    config.num_slots = 2
    config.channels_out = 10
    inputs = (
        torch.tensor([0, 3, 1]),
        torch.tensor([1, 0, 1]),
        torch.tensor([[1, 0], [0, 1], [1, 0]]),
    )
    module = config.make()
    assert cost(config, *inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_sigmoid_residual_gate_resets_with_bias_two_and_open_probability() -> None:
    module = SigmoidResidualGate.Config(channels_out=4).make()
    with torch.no_grad():
        module.linear.weight.fill_(3)
        assert module.linear.bias is not None
        module.linear.bias.zero_()
    module.reset_parameters()
    output = module(torch.zeros(2, 4))
    assert torch.equal(output, torch.sigmoid(torch.full_like(output, 2.0)))


def test_sigmoid_residual_gate_traces_and_places_its_forward() -> None:
    config = SigmoidResidualGate.Config()
    config.channels_out = 4
    task = torch.randn(3, 4, requires_grad=True)
    module = config.make()
    assert cost(config, task).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, task)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
