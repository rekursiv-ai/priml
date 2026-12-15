"""Tests for sparse token selection and fusion."""

from __future__ import annotations

from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.model.token_routing import SparseDenseFusion, kept_token_count, select_tokens
from priml.testing.devices import assert_forward_placed


@pytest.mark.parametrize(
    ("drop_ratio", "kept"),
    [
        (0.0, 5),
        # ``1 - 2**-54`` rounds to one in float64, so nothing is dropped.
        (2.0**-54, 5),
        # ``1 - 2**-53`` is the largest float below one: the floor drops a token.
        (2.0**-53, 4),
        (0.4, 3),
        (0.5, 2),
        (0.8, 1),
        (0.99, 1),
    ],
)
def test_kept_token_count_floors_the_kept_share_and_keeps_one(
    drop_ratio: float,
    kept: int,
) -> None:
    assert kept_token_count(5, drop_ratio) == kept
    tokens = torch.zeros(2, 5, 3)
    selected, ids = select_tokens(tokens, drop_ratio)
    assert selected.shape[1] == kept
    assert (ids is None) == (kept == 5)


def test_select_tokens_keeps_all_or_returns_original_ids() -> None:
    tokens = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    kept, ids = select_tokens(tokens, 0.0)
    assert ids is None
    assert torch.equal(kept, tokens)
    torch.manual_seed(0)
    kept, ids = select_tokens(tokens, 0.5)
    assert ids is not None
    assert kept.shape == (2, 2, 3)
    assert torch.equal(kept, tokens.gather(1, ids[..., None].expand(-1, -1, 3)))


@pytest.mark.parametrize("ratio", [-0.1, 1.0])
def test_select_tokens_rejects_invalid_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"^drop_ratio must be in \[0, 1\)$"):
        select_tokens(torch.zeros(2, 3, 4), ratio)


def test_select_tokens_can_keep_one_token() -> None:
    tokens = torch.arange(4 * 5 * 2, dtype=torch.float32).reshape(4, 5, 2)

    kept, ids = select_tokens(tokens, 0.8)

    assert ids is not None
    assert kept.shape == (4, 1, 2)
    assert ids.shape == (4, 1)
    assert torch.equal(kept, tokens.gather(1, ids[..., None].expand(-1, -1, 2)))


def test_select_tokens_compares_keep_count_to_sequence_length() -> None:
    tokens = torch.arange(4 * 5 * 2, dtype=torch.float32).reshape(4, 5, 2)

    kept, ids = select_tokens(tokens, 0.4)

    assert ids is not None
    assert kept.shape == (4, 3, 2)


def test_select_tokens_samples_on_the_input_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    random = torch.rand
    received: dict[str, torch.device | None] = {}

    def record_rand(
        size: tuple[int, ...],
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        received["device"] = device
        return random(size, device=device)

    monkeypatch.setattr(torch, "rand", record_rand)
    tokens = torch.zeros(4, 5, 2)

    select_tokens(tokens, 0.5)

    assert received == {"device": tokens.device}


def test_sparse_dense_fusion_scatter_and_drop_path() -> None:
    fusion = SparseDenseFusion.Config(channels=4).make()
    assert fusion.mask_token.shape == (1, 1, 4)
    assert fusion.mask_token.count_nonzero() == 0
    assert fusion.proj.weight.shape == (4, 8)
    assert fusion.proj.bias is not None
    dense = torch.randn(3, 5, 4)
    sparse = torch.randn(3, 2, 4)
    ids = torch.tensor([[0, 3], [1, 4], [0, 2]])
    fused = fusion(dense, sparse, ids)
    expected_sparse = fusion.mask_token.expand_as(dense).clone()
    expected_sparse.scatter_(1, ids[..., None].expand_as(sparse), sparse)
    expected = fusion.proj(torch.cat((dense, expected_sparse), dim=-1))
    assert torch.equal(fused, expected)
    dropped = fusion(dense, sparse, ids, drop_path=True)
    mask = fusion.mask_token.expand_as(dense)
    assert torch.equal(dropped, fusion.proj(torch.cat((dense, mask), dim=-1)))
    assert fusion(dense, dense, None).shape == dense.shape


@pytest.mark.parametrize("drop_path", [False, True])
@pytest.mark.parametrize("kept", [0, 2])
def test_sparse_dense_fusion_is_placed_and_traces(kept: int, drop_path: bool) -> None:
    batch_size, seq_len, channels = 5, 3, 4
    config = SparseDenseFusion.Config(channels=channels)
    module = config.make()
    dense = torch.randn(batch_size, seq_len, channels, requires_grad=True)
    sparse = torch.randn(batch_size, kept or seq_len, channels, requires_grad=True)
    ids = torch.tensor([[0, 2], [1, 2], [0, 1], [1, 2], [0, 2]]) if kept else None
    traced = cost(config, dense, sparse, ids, keywords={"drop_path": drop_path})
    assert traced.params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(
        module,
        (dense, sparse),
        lambda module, inputs: _fuse(
            module,
            inputs,
            ids=None if ids is None else ids.to(inputs[0].device),
            drop_path=drop_path,
        ),
    )


def _fuse(
    module: nn.Module,
    inputs: tuple[Tensor, ...],
    *,
    ids: Tensor | None,
    drop_path: bool,
) -> Tensor:
    assert isinstance(module, SparseDenseFusion)
    dense, sparse = inputs
    return module(dense, sparse, ids, drop_path=drop_path)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
