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
from priml.cost import cost, elementwise_cost, matmul_cost
from priml.model.attention.kernel import attention_kernel_cost
from priml.model.norm import LayerNorm
from priml.model.special import dropout_cost
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.cost import assert_cost_matches_torch
from priml.testing.golden import assert_tensor_golden, expect_golden_mismatch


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
def test_the_model_costs_what_torch_measures(dropout: float) -> None:
    """Every product and parameter, ``CLS`` included; dropout or none."""
    config = tiny_model()
    config.dropout = config.dropout_attention = dropout
    measured = assert_cost_matches_torch(
        config,
        build_input=tiny_media,
        seq_len=LENGTH,
        batch_size=BATCH,
        dtype=None,
    )
    assert measured.params == sum(p.numel() for p in config.make().parameters())


@pytest.mark.parametrize(("p", "p_attention"), [(0.1, 0.0), (0.0, 0.2)])
def test_the_model_cost_counts_each_dropout(p: float, p_attention: float) -> None:
    """Embeddings, then per block the attention and MLP outputs (width C) and the
    MLP hidden (width M); the attention weights' dropout is the kernel's. Each
    rate is on alone, so neither stands in for the other.
    """
    rows = (LENGTH + 1) * BATCH
    dropped = tiny_model()
    dropped.dropout, dropped.dropout_attention = p, p_attention
    plain = tiny_model()
    plain.dropout, plain.dropout_attention = 0.0, 0.0
    per_width = dropout_cost(p, elements=rows * WIDTH, masks=rows * WIDTH, dtype=None)
    per_hidden = dropout_cost(
        p,
        elements=rows * HIDDEN,
        masks=rows * HIDDEN,
        dtype=None,
    )
    kernels = [
        attention_kernel_cost(
            seq_len=LENGTH + 1,
            batch_size=BATCH,
            dtype=None,
            num_heads=HEADS,
            channels_head=HEAD,
            dropout_p=rate,
        ).tile(LAYERS, copies=LAYERS)
        for rate in (0.0, p_attention)
    ]
    assert cost(dropped, seq_len=LENGTH, batch_size=BATCH, dtype=None) + kernels[0] == (
        cost(plain, seq_len=LENGTH, batch_size=BATCH, dtype=None)
        + per_width.tile(2 * LAYERS + 1, copies=2 * LAYERS + 1)
        + per_hidden.tile(LAYERS, copies=LAYERS)
        + kernels[1]
    )


def test_the_model_cost_counts_its_maps() -> None:
    """With dropout off, the maps beside the library-priced products, kernel and
    norms: the lookup (2 ops a value each way), per block two residual sums (1
    forward) and the tanh GELU (8 forward, 10 backward), and the head's ReLU.
    """
    config = tiny_model()
    config.dropout = config.dropout_attention = 0.0
    t, c, m, hd = LENGTH + 1, WIDTH, HIDDEN, HEADS * HEAD
    rows = t * BATCH
    norm = LayerNorm.Config(channels_in=c, elementwise_affine=True).cost(
        seq_len=t,
        batch_size=BATCH,
        dtype=None,
    )
    products = (
        matmul_cost(channels_in=c, channels_out=hd, rows=rows).tile(3, copies=3)
        + attention_kernel_cost(
            seq_len=t,
            batch_size=BATCH,
            dtype=None,
            num_heads=HEADS,
            channels_head=HEAD,
        )
        + matmul_cost(channels_in=hd, channels_out=c, rows=rows)
        + matmul_cost(channels_in=c, channels_out=m, bias=True, rows=rows)
        + matmul_cost(channels_in=m, channels_out=c, bias=True, rows=rows)
    )
    residual = elementwise_cost(
        primal=rows * c,
        adjoint=0,
        channels=c,
        rows=rows,
        inputs=2,
    )
    gelu = elementwise_cost(
        primal=8 * rows * m,
        adjoint=10 * rows * m,
        channels=m,
        rows=rows,
    )
    block = norm + norm + products + residual + residual + gelu
    lookup = elementwise_cost(
        primal=2 * rows * c,
        adjoint=2 * rows * c,
        channels=c,
        params=VOCAB * c + c,
        rows=rows,
        inputs=2,
    )
    head = (
        matmul_cost(channels_in=c, channels_out=m, bias=True, rows=BATCH)
        + elementwise_cost(primal=BATCH * m, adjoint=BATCH * m, channels=m, rows=BATCH)
        + matmul_cost(channels_in=m, channels_out=CLASSES, bias=True, rows=BATCH)
    )
    expected = lookup + block.tile(LAYERS, copies=LAYERS) + norm + head
    assert cost(config, seq_len=LENGTH, batch_size=BATCH, dtype=None) == expected


def test_the_model_cost_is_priced_at_its_dtype() -> None:
    bus: dict[str, object] = {"seq_len": LENGTH, "batch_size": BATCH}
    single = cost(tiny_model(), dtype=torch.float32, **bus)
    double = cost(tiny_model(), dtype=torch.float64, **bus)
    assert double["bytes", torch.float64].sum() == 2 * single["bytes"].sum()
    assert double["bytes", torch.float32].sum() == 0
    assert double["flops", torch.float64].sum() == single["flops"].sum()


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


# ``nudge`` adds one ULP to the first query weight after initialization.
def _record(
    config: LraTransformer.Config,
    *,
    nudge: bool = False,
) -> dict[str, torch.Tensor]:
    """Record the seeded initial parameters, then eval and train logits."""
    with host_agnostic_numerics(), torch.random.fork_rng():
        torch.manual_seed(0)
        model = config.make()
        if nudge:
            # On the bits: a float nextafter would run in float64 here and round back.
            with torch.no_grad():
                model.blocks[0].attn.query.weight.view(-1).view(torch.int32)[0] += 1
        record = {f"init/{n}": p.detach().clone() for n, p in model.named_parameters()}
        model.eval()
        with torch.no_grad():
            record["eval"] = model(tiny_media())
            model.train()
            record["train"] = model(tiny_media())
    return record


def test_initialization_and_both_forwards_match_the_golden() -> None:
    """Pin OUR seeded initialization and forward, bit for bit."""
    assert_tensor_golden(_CWD / "testdata" / "model.pt", _record(tiny_model()))


def test_the_golden_detects_a_changed_epsilon() -> None:
    config = tiny_model()
    config.eps = 1e-5
    with expect_golden_mismatch("eval: "):
        assert_tensor_golden(_CWD / "testdata" / "model.pt", _record(config))


def test_the_golden_detects_one_ulp_in_one_weight() -> None:
    """One ULP on one query weight is reported where it lands."""
    with expect_golden_mismatch("init/blocks.0.attn.query.weight: 1/40 differ"):
        assert_tensor_golden(
            _CWD / "testdata" / "model.pt",
            _record(tiny_model(), nudge=True),
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
