"""Tests for priml.inference.embed."""

from __future__ import annotations

from functools import partial

from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.inference.embed import embed_packed
from priml.model.norm import RMSNorm
from priml.model.transformer.qwen3 import Qwen3
from priml.model.transformer.transformer import Transformer
from priml.testing.devices import Unchecked, assert_forward_placed


def test_packed_rows_embed_as_each_row_alone_in_input_order() -> None:
    """Rows of 3, 5, 4 and 9 tokens in packs of at most 7: the 9 rides alone."""
    model = _model()
    rows = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12], list(range(13, 22))]
    vectors = embed_packed(model, rows, tokens_per_forward=7, dim=16)
    torch.testing.assert_close(vectors, _alone(model, rows, dim=16))
    assert vectors.dtype == torch.float32


def test_rows_pack_shortest_first_within_the_token_budget() -> None:
    """Each pack's positions restart per row, as each row alone counts them."""
    model = _model()
    calls: list[dict[str, object]] = []
    model.register_forward_hook(partial(_record, calls), with_kwargs=True)
    rows = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10, 11, 12], list(range(13, 22))]
    embed_packed(model, rows, tokens_per_forward=7, dim=16)
    embed_packed(model, [[1, 2], [3, 4], [5, 6]], tokens_per_forward=5, dim=16)
    embed_packed(model, [[3, 4, 5], [1, 2]], tokens_per_forward=5, dim=16)
    bounds = [[0, 3, 7], [0, 5], [0, 9], [0, 2, 4], [0, 2], [0, 2, 5]]
    for call, expected in zip(calls, bounds, strict=True):
        torch.testing.assert_close(
            _tensor(call, "cu_seqlens"),
            torch.tensor(expected, dtype=torch.int32),
        )
    torch.testing.assert_close(
        _tensor(calls[0], "positions"),
        torch.tensor([0, 1, 2, 0, 1, 2, 3]),
    )


def test_vectors_keep_the_first_dim_features_then_normalize() -> None:
    """Matryoshka: the first ``dim`` features renormalized, not a unit vector cut."""
    model = _model()
    rows = [[1, 2, 3], [4, 5]]
    vectors = embed_packed(model, rows, tokens_per_forward=7, dim=6)
    torch.testing.assert_close(vectors, _alone(model, rows, dim=6))


def test_a_pack_runs_where_the_model_is() -> None:
    """Tokens, positions and segment bounds move to the weights' device."""
    model = _model()
    calls: list[dict[str, object]] = []
    model.register_forward_hook(partial(_record, calls), with_kwargs=True)
    assert_forward_placed(
        model,
        torch.tensor([1, 2, 3]),
        _embed_on_device,
        unchecked=Unchecked(
            operation="aten::index_put_",
            reason="The pack's vectors are written into the host's matrix.",
        ),
    )
    placed = {_tensor(calls[0], key).device.type for key in ("positions", "cu_seqlens")}
    assert placed == {"cuda"}


def test_no_rows_embed_to_an_empty_matrix() -> None:
    assert embed_packed(_model(), [], tokens_per_forward=7, dim=16).shape == (0, 16)


def _model() -> Qwen3:
    """Build a tiny float64 Qwen3 whose head is its final norm, as an embedder's is."""
    torch.manual_seed(0)
    config = Qwen3.Config.from_hf(
        {
            "model_type": "qwen3",
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
        },
    )
    # The vocabulary is Qwen3's ``channels_out``, so the norm states its own width.
    config.proj_out = norm = RMSNorm.Config(elementwise_affine=True)
    norm.channels_out = config.channels_in
    return config.make().double().eval()


def _alone(model: nn.Module, rows: list[list[int]], *, dim: int) -> Tensor:
    """Run each row alone; return its last output's first ``dim`` features, unit."""
    with torch.no_grad():
        last = torch.stack([model(torch.tensor([row]))[0, -1, :dim] for row in rows])
    return functional.normalize(last, dim=-1).float()


def _embed_on_device(model: nn.Module, unread: Tensor) -> Tensor:
    """Embed two rows in one pack on ``model``'s device; the input goes unread."""
    del unread
    assert isinstance(model, Transformer)
    return embed_packed(model, [[1, 2, 3], [4, 5]], tokens_per_forward=7, dim=16)


def _record(
    calls: list[dict[str, object]],
    module: nn.Module,
    args: tuple[object, ...],
    kwargs: dict[str, object],
    output: object,
) -> None:
    """Keep the keyword arguments of one forward."""
    del module, args, output
    calls.append(kwargs)


def _tensor(kwargs: dict[str, object], name: str) -> Tensor:
    """Return the tensor a forward received as ``name``."""
    tensor = kwargs[name]
    assert isinstance(tensor, Tensor)
    return tensor


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
