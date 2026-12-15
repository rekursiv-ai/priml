from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final, cast

import math

from torch import nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.long_range_arena.model import (
    TRUNCATED_STD,
    LraTransformer,
    sinusoid,
)
from priml.cost import cost
from priml.testing.devices import assert_forward_placed, fake_accelerator


_CWD: Final[Path] = Path(__file__).resolve().parent

BATCH: Final = 3
LENGTH: Final = 8
"""Ids per example; the model sees one more, ``CLS``."""
VOCAB: Final = 17
WIDTH: Final = 4
HEADS: Final = 2
HEAD: Final = 5
HIDDEN: Final = 7
LAYERS: Final = 2
CLASSES: Final = 10


def tiny_model() -> LraTransformer.Config:
    """exp000's model at minimum size: every axis that meets another is distinct."""
    config = LraTransformer.Config()
    config.vocab_size = VOCAB
    config.max_seq_len = LENGTH
    config.channels_in = WIDTH
    config.heads = HEADS
    config.channels_head = HEAD
    config.channels_hidden = HIDDEN
    config.num_layers = LAYERS
    return config


def tiny_media() -> torch.Tensor:
    """Ids ``[BATCH, LENGTH]``: every id but 0, then each row padded from a different place."""
    ids = (torch.arange(BATCH * LENGTH).reshape(BATCH, LENGTH) * 5) % (VOCAB - 1) + 1
    keep = torch.arange(LENGTH) < torch.tensor([[LENGTH], [5], [3]])
    return torch.where(keep, ids, 0)


def test_each_parameter_follows_their_initializer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Their recipe per parameter: which initializer, at which deviation."""
    calls: dict[int, tuple[str, dict[str, float]]] = {}

    def recording(name: str) -> Callable[..., torch.Tensor]:
        original = cast(Callable[..., torch.Tensor], getattr(nn.init, name))

        def init(tensor: torch.Tensor, **kwargs: float) -> torch.Tensor:
            calls[id(tensor)] = (name, kwargs)
            return original(tensor, **kwargs)

        return init

    for name in ("normal_", "xavier_uniform_", "trunc_normal_", "zeros_"):
        monkeypatch.setattr(nn.init, name, recording(name))
    model = tiny_model().make()
    recipe = {n: calls.get(id(p)) for n, p in model.named_parameters()}
    hidden_std = WIDTH**-0.5 / TRUNCATED_STD
    out_std = HIDDEN**-0.5 / TRUNCATED_STD
    expected: dict[str, tuple[str, dict[str, float]] | None] = {
        "cls": None,
        "embed.weight": ("normal_", {"std": 1.0}),
        "norm_out.weight": None,
        "norm_out.bias": ("zeros_", {}),
        "proj_hidden.weight": (
            "trunc_normal_",
            {"std": hidden_std, "a": -2 * hidden_std, "b": 2 * hidden_std},
        ),
        "proj_hidden.bias": ("zeros_", {}),
        "proj_out.weight": (
            "trunc_normal_",
            {"std": out_std, "a": -2 * out_std, "b": 2 * out_std},
        ),
        "proj_out.bias": ("zeros_", {}),
    }
    for i in range(LAYERS):
        block = f"blocks.{i}"
        for norm in ("norm1", "norm2"):
            expected[f"{block}.{norm}.weight"] = None
            expected[f"{block}.{norm}.bias"] = ("zeros_", {})
        for kind in ("query", "key", "value", "out"):
            expected[f"{block}.attn.{kind}.weight"] = ("xavier_uniform_", {})
        for layer in ("proj_in", "proj_out"):
            expected[f"{block}.mlp.{layer}.weight"] = ("xavier_uniform_", {})
            expected[f"{block}.mlp.{layer}.bias"] = ("normal_", {"std": 1e-6})
    assert recipe == expected
    assert torch.count_nonzero(model.cls) == 0
    assert torch.equal(model.norm_out.weight, torch.ones(WIDTH))
    assert model.blocks[0].attn.query.weight.shape == (HEADS * HEAD, WIDTH)


def test_logits_are_per_example_and_padding_is_masked() -> None:
    """Changing the padding id's embedding moves nothing: padded keys are masked out."""
    model = tiny_model().make()
    model.eval()
    media = tiny_media()
    with torch.no_grad():
        logits = model(media)
        model.embed.weight[0] += 1.0
        moved = model(media)
    assert logits.shape == (BATCH, CLASSES)
    assert torch.equal(logits, moved)


def test_training_drops_in_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embeddings, then per block: attention weights, attention output, MLP twice."""
    shapes: list[tuple[tuple[int, ...], float]] = []
    original = functional.dropout

    def dropout(
        x: torch.Tensor,
        p: float = 0.5,
        training: bool = True,
        inplace: bool = False,
    ) -> torch.Tensor:
        shapes.append((tuple(x.shape), p))
        return original(x, p, training, inplace)

    monkeypatch.setattr(functional, "dropout", dropout)
    config = tiny_model()
    config.dropout_attention = 0.2
    model = config.make()
    model.train()
    model(tiny_media())
    positions = LENGTH + 1
    per_layer = [
        ((BATCH, HEADS, positions, positions), 0.2),
        ((BATCH, positions, WIDTH), 0.1),
        ((BATCH, positions, HIDDEN), 0.1),
        ((BATCH, positions, WIDTH), 0.1),
    ]
    assert shapes == [((BATCH, positions, WIDTH), 0.1), *per_layer * LAYERS]


@pytest.mark.parametrize("dropout", [0.1, 0.0])
def test_traces_on_meta_and_keeps_its_devices(dropout: float) -> None:
    config = tiny_model()
    config.dropout = config.dropout_attention = dropout
    media = tiny_media()
    model = config.make()
    assert cost(config, media).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, media)


@pytest.mark.parametrize("training", [True, False])
def test_every_tensor_is_made_where_the_inputs_live(*, training: bool) -> None:
    model = tiny_model().make()
    model.train(training)
    with fake_accelerator("LraTransformer") as device:
        logits = model.to(device)(tiny_media().to(device))
    assert logits.device.type == "cuda"
    assert logits.shape == (BATCH, CLASSES)


def test_positions_are_their_sinusoid_table() -> None:
    table = sinusoid(3, 4)
    assert table.shape == (1, 3, 4)
    assert table[0, 0].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert table[0, 2, 0].item() == torch.tensor(math.sin(2.0)).float().item()
    assert table[0, 2, 3].item() == torch.tensor(math.cos(2.0 / 100.0)).float().item()


def test_late_positions_take_their_frequencies_in_float64() -> None:
    """Their numpy computes the table in float64; at position 2,000 it shows."""
    channels = 512
    table = sinusoid(2_001, channels)
    expected = [
        math.sin(2_000 * math.exp(k * -(math.log(10000.0) / channels)))
        for k in range(0, channels, 2)
    ]
    assert table[0, 2_000, 0::2].tolist() == torch.tensor(expected).float().tolist()


def test_positions_cover_cls_and_are_not_saved() -> None:
    model = tiny_model().make()
    assert model.positions.shape == (1, LENGTH + 1, WIDTH)
    assert "positions" not in model.state_dict()
    assert model.state_dict()["cls"].shape == (1, 1, WIDTH)


def test_every_layer_norm_takes_the_configured_epsilon() -> None:
    config = tiny_model()
    config.eps = 1e-3
    model = config.make()
    norms = {n: m.eps for n, m in model.named_modules() if isinstance(m, nn.LayerNorm)}
    names = [f"blocks.{i}.{norm}" for i in range(LAYERS) for norm in ("norm1", "norm2")]
    assert norms == dict.fromkeys([*names, "norm_out"], 1e-3)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
