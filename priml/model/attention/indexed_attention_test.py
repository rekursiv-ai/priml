"""Block selection and attention over the selected keys."""

from __future__ import annotations

from functools import partial
from typing import cast

from torch import nn

import pytest
import torch

from priml.math.probability import weyl_randn
from priml.model.attention.indexed_attention import BlockSelector, IndexedAttention
from priml.model.hyper_connection import HyperConnectionBlock
from priml.model.norm import CenteredRMSNorm
from priml.model.transformer.qwen4 import Qwen4
from priml.testing.bfb import fill_parameters
from priml.testing.devices import assert_forward_placed
from priml.testing.qwen4 import hf_config


def test_selection_keeps_the_best_complete_blocks_and_the_query_own() -> None:
    # Blocks of 4, a budget of one block; block 1 outscores block 0.
    selector = _selector(budget=4, block_size=4)
    scores = torch.tensor([0.5, 2.0, 9.0]).expand(1, 10, 3)
    selected = selector._selection(scores, sequence=10)
    keys = [set(torch.nonzero(row).flatten().tolist()) for row in selected[0]]
    assert keys[0] == {0}
    assert keys[2] == {0, 1, 2}
    # Block 0 just completed: it is the only candidate, and the query's own.
    assert keys[3] == {0, 1, 2, 3}
    assert keys[6] == {0, 1, 2, 3, 4, 5, 6}
    # Blocks 0 and 1 complete: the budget keeps block 1, then the tail 8-9.
    assert keys[9] == {4, 5, 6, 7, 8, 9}


@pytest.mark.parametrize(("budget", "block_size"), [(6, 4), (4, 0)])
def test_selector_refuses_a_budget_of_partial_blocks(
    budget: int,
    block_size: int,
) -> None:
    with pytest.raises(ValueError, match="positive multiple"):
        _selector(budget=budget, block_size=block_size)


def test_selector_without_rotary_selects_only_causal_keys() -> None:
    config = BlockSelector.Config(5)
    config.num_heads = 2
    config.channels_head = 3
    config.budget = 4
    config.rope = None
    selector = config.make()
    fill_parameters(selector, std=0.5)
    selected = selector(
        weyl_randn(2 * 9 * 5).reshape(2, 9, 5),
        positions=torch.arange(9),
    )
    assert selected.shape == (2, 9, 9)
    assert not selected.triu(diagonal=1).any()
    assert selected.diagonal(dim1=-2, dim2=-1)[:, :4].all()


def test_packed_rows_attend_as_each_row_alone() -> None:
    attention = _indexed().make().to(torch.float64)
    fill_parameters(attention, std=0.5)
    # IndexedAttention.forward packs rows along one batch entry; a second raises.
    x = weyl_randn(31 * 16, dtype=torch.float64).reshape(1, 31, 16)
    packed = attention(x, cu_seqlens=torch.tensor([0, 17, 31], dtype=torch.int32))
    alone = torch.cat([attention(x[:, :17]), attention(x[:, 17:])], dim=1)
    assert torch.equal(packed, alone)
    positions = torch.cat([torch.arange(17), torch.arange(14)])
    assert torch.equal(
        attention(x, positions=positions, cu_seqlens=torch.tensor([0, 17, 31])),
        packed,
    )


def test_attention_turns_off_only_cudnn_and_restores_it() -> None:
    attention = _indexed().make()
    inside: list[tuple[bool, bool, bool, bool]] = []
    attention.attn.register_forward_pre_hook(partial(_record_backends, inside))
    cuda = torch.backends.cuda
    before = _backends()
    try:
        # A caller's choice, as enable_determinism makes it, survives the call.
        cuda.enable_flash_sdp(False)
        cuda.enable_mem_efficient_sdp(False)
        attention(torch.zeros(1, 5, 16), cu_seqlens=torch.tensor([0, 2, 5]))
        attention(torch.zeros(2, 3, 16))
        assert inside == [(False, False, False, True)] * 3
        assert _backends() == (True, False, False, True)
        cuda.enable_cudnn_sdp(False)
        attention(torch.zeros(2, 3, 16))
        assert _backends() == (False, False, False, True)
    finally:
        cudnn, flash, efficient, _ = before
        cuda.enable_cudnn_sdp(cudnn)
        cuda.enable_flash_sdp(flash)
        cuda.enable_mem_efficient_sdp(efficient)


def test_attention_hands_its_attention_the_selection_and_the_positions() -> None:
    attention = _indexed().make()
    fill_parameters(attention, std=0.5)
    handed: list[dict[str, object]] = []
    attention.attn.register_forward_pre_hook(
        partial(_record_kwargs, handed),
        with_kwargs=True,
    )
    # IndexedAttention.forward packs rows along one batch entry; a second raises.
    x = weyl_randn(31 * 16).reshape(1, 31, 16)
    given = [torch.arange(3, 20), torch.arange(5, 19)]
    attention(x, positions=torch.cat(given), cu_seqlens=torch.tensor([0, 17, 31]))
    attention(x[:, :17])
    rows = [(x[:, :17], given[0]), (x[:, 17:], given[1]), (x[:, :17], torch.arange(17))]
    minimum = torch.finfo(x.dtype).min
    for kwargs, (row, positions) in zip(handed, rows, strict=True):
        assert torch.equal(cast(torch.Tensor, kwargs["positions"]), positions)
        selected = attention.indexer(row, positions=positions)
        # The budget keeps two blocks of four, so some earlier keys are dropped.
        assert (~selected & selected.new_ones(selected.shape).tril()).any()
        expected = torch.where(selected, 0.0, minimum).unsqueeze(1)
        assert torch.equal(cast(torch.Tensor, kwargs["attn_mask"]), expected)


def test_attention_makes_its_positions_and_mask_on_its_input_device() -> None:
    attention = _indexed().make()
    handed: list[dict[str, object]] = []
    attention.attn.register_forward_pre_hook(
        partial(_record_kwargs, handed),
        with_kwargs=True,
    )
    assert_forward_placed(attention, torch.zeros(2, 5, 16))
    # Its consumers would move host positions, a copy per call, so check them here.
    assert cast(torch.Tensor, handed[0]["positions"]).device.type == "cuda"


def test_packed_rows_refuse_more_than_one_batch_entry() -> None:
    attention = _indexed().make()
    with pytest.raises(ValueError, match="packs one row of rows"):
        attention(torch.zeros(2, 5, 16), cu_seqlens=torch.tensor([0, 2, 5]))


def test_reset_parameters_resets_attention_and_indexer() -> None:
    attention = _indexed().make()
    fill_parameters(attention, std=0.5)
    attention.reset_parameters()
    assert isinstance(attention.indexer.norm_q, CenteredRMSNorm)
    assert isinstance(attention.attn.norm_q, CenteredRMSNorm)
    assert not attention.indexer.norm_q.weight.any()
    assert not attention.attn.norm_q.weight.any()


def _backends() -> tuple[bool, bool, bool, bool]:
    """Return which SDPA backends are on: cuDNN, flash, memory-efficient, math."""
    cuda = torch.backends.cuda
    return (
        cuda.cudnn_sdp_enabled(),
        cuda.flash_sdp_enabled(),
        cuda.mem_efficient_sdp_enabled(),
        cuda.math_sdp_enabled(),
    )


def _record_kwargs(
    seen: list[dict[str, object]],
    module: nn.Module,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> None:
    """Keep the keywords ``module`` is called with."""
    del module, args
    seen.append(kwargs)


def _record_backends(
    seen: list[tuple[bool, bool, bool, bool]],
    module: nn.Module,
    args: tuple[object, ...],
) -> None:
    """Note which SDPA backends are on as ``module`` runs."""
    del module, args
    seen.append(_backends())


def _selector(*, budget: int, block_size: int) -> BlockSelector:
    config = BlockSelector.Config(5)
    config.num_heads = 2
    config.channels_head = 3
    config.budget = budget
    config.block_size = block_size
    return config.make()


def _indexed() -> IndexedAttention.Config:
    """Return the tiny Qwen4's indexed attention, its widths pushed in."""
    finalized = Qwen4.Config.from_hf(hf_config()).copy_tree().finalize()
    assert isinstance(finalized.block, list)
    block = finalized.block[3]
    assert isinstance(block, HyperConnectionBlock.Config)
    assert isinstance(block.attn, IndexedAttention.Config)
    return block.attn


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
