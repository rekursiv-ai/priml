from __future__ import annotations

from typing import TYPE_CHECKING

from torch import nn
from torch.nn import functional

import pytest
import torch

from priml.baselines.sudoku.testing import sudoku_solution
from priml.baselines.sudoku.verifier import (
    DenoisingVerifier,
    SudokuVerifier,
    VerifierAcceptor,
    cell_positions,
    group_attention_mask,
    row_column_positions,
)
from priml.cost import cost


if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_verifier_channels_must_divide_by_heads() -> None:
    with pytest.raises(ValueError, match="channels_hidden"):
        SudokuVerifier.Config(channels_hidden=5, heads=2).make()


def test_acceptor_rejects_an_empty_committee_or_chunk() -> None:
    with pytest.raises(ValueError, match=r"^max_rows must be >= 1, got 0\.$"):
        VerifierAcceptor.Config(checkpoint_paths=("v.pt",), max_rows=0).make()
    with pytest.raises(
        ValueError,
        match=r"^the verifier committee needs >= 1 checkpoint\.$",
    ):
        VerifierAcceptor.Config(checkpoint_paths=()).make()


def test_cell_positions_index_one_table_row_per_cell() -> None:
    assert cell_positions().tolist() == [[cell] for cell in range(81)]


def test_row_column_positions_give_each_cell_its_row_then_its_offset_column() -> None:
    index = row_column_positions()
    assert index.shape == (81, 2)
    assert index[[0, 9, 17, 80]].tolist() == [[0, 9], [1, 9], [1, 17], [8, 17]]


@pytest.mark.parametrize("builder", [cell_positions, row_column_positions])
def test_positions_are_built_on_the_host_whatever_the_default_device(
    builder: Callable[[], torch.Tensor],
) -> None:
    """The table is sized from their largest entry, which ``meta`` cannot read."""
    with torch.device("meta"):
        assert builder().device.type == "cpu"


def test_group_mask_joins_exactly_the_cells_sharing_a_row_column_or_box() -> None:
    mask = group_attention_mask()
    assert mask.shape == (81, 81)
    assert mask.dtype == torch.bool
    assert torch.equal(mask, mask.T)
    assert mask.sum(dim=0).tolist() == [1 + 8 + 8 + 4] * 81
    corner_peers = {*range(9), *range(0, 81, 9), 10, 11, 19, 20}
    assert mask[0].nonzero().flatten().tolist() == sorted(corner_peers)


def test_group_masked_attention_moves_only_a_changed_cell_s_peers() -> None:
    """One block reaches a cell only from its 20 peers.

    Cell 80 (row 8, column 8) shares its row with cell 72 and nothing with
    cell 0, so changing its candidate digit moves cell 72's logit and leaves
    cell 0's bit for bit. Output column ``1 + cell`` is that cell's logit.
    """
    config = SudokuVerifier.Config()
    config.channels_hidden = 8
    config.num_layers = 1
    config.heads = 2
    model = config.make().eval()
    assert model.attention_mask is not None
    assert torch.equal(model.attention_mask, group_attention_mask())
    assert {"attention_mask", "position_index"}.isdisjoint(model.state_dict())
    puzzle = torch.randint(1, 11, (3, 81))
    candidate = torch.randint(2, 11, (3, 81))
    moved = candidate.clone()
    moved[:, 80] = (candidate[:, 80] - 1) % 9 + 2
    with torch.no_grad():
        before = model(puzzle, candidate)
        after = model(puzzle, moved)
    assert torch.equal(before[:, 1 + 0], after[:, 1 + 0])
    assert not torch.equal(before[:, 1 + 72], after[:, 1 + 72])


def test_trunk_sums_candidate_puzzle_and_both_position_rows() -> None:
    """With no block the trunk is the embedding sum: three tables, four rows."""
    config = _small_verifier()
    config.num_layers = 0
    model = config.make()
    puzzle = torch.randint(1, 11, (3, 81))
    candidate = torch.randint(2, 11, (3, 81))
    cell = torch.arange(81)
    positions = model.position_embedding.weight
    expected = (
        model.candidate_embedding.weight[candidate]
        + model.puzzle_embedding.weight[puzzle]
        + positions[cell // 9]
        + positions[9 + cell % 9]
    )
    torch.testing.assert_close(model.trunk(puzzle, candidate), expected)


def test_grid_head_and_block_mlp_apply_exact_gelu_between_their_products() -> None:
    model = _small_verifier().make()
    block = model.blocks[0]
    x = torch.randn(3, 6)
    for stack in (model.grid_head, block.mlp):
        first, last = stack[0], stack[2]
        assert isinstance(first, nn.Linear)
        assert isinstance(last, nn.Linear)
        torch.testing.assert_close(stack(x), last(functional.gelu(first(x))))


def test_acceptor_freezes_members_on_its_device(tmp_path: Path) -> None:
    config = VerifierAcceptor.Config()
    config.model.channels_hidden = 4
    config.model.num_layers = 1
    config.model.heads = 2
    torch.save({"model": config.model.make().state_dict()}, tmp_path / "b.pt")
    config.base_dir = tmp_path
    config.checkpoint_paths = ("b.pt",)
    config.device = "meta"
    [member] = config.make().members
    assert not member.training
    assert all(p.device.type == "meta" for p in member.parameters())
    assert not any(p.requires_grad for p in member.parameters())


def test_a_logical_path_without_a_base_resolves_beneath_scratch() -> None:
    config = VerifierAcceptor.Config()
    config.checkpoint_paths = ("missing-verifier/b.pt",)
    with pytest.raises(
        FileNotFoundError,
        match=r"'/opt/scratch/missing-verifier/b\.pt'",
    ):
        config.make()


def _small_verifier() -> SudokuVerifier.Config:
    """Width 6, two heads, two blocks, row and column position lookups."""
    config = SudokuVerifier.Config()
    config.channels_hidden = 6
    config.num_layers = 2
    config.heads = 2
    config.position_index = row_column_positions
    return config


def _denoising_verifier(seed: int) -> DenoisingVerifier:
    """Build a tiny prior-free verifier: full attention, row/column coordinates."""
    cfg = DenoisingVerifier.Config()
    cfg.channels_hidden = 4
    cfg.num_layers = 1
    cfg.heads = 2
    cfg.attention_mask = None
    cfg.position_index = row_column_positions
    torch.manual_seed(seed)
    return cfg.make()


def test_denoising_verifier_scores_like_its_parent_in_eval_mode() -> None:
    model = _denoising_verifier(0).eval()
    assert model.attention_mask is None
    assert model.position_embedding.weight.shape == (18, 4)
    parent = SudokuVerifier.Config()
    parent.channels_hidden = 4
    parent.num_layers = 1
    parent.heads = 2
    parent.attention_mask = None
    parent.position_index = row_column_positions
    torch.manual_seed(0)
    plain = parent.make().eval()
    puzzle = torch.stack([sudoku_solution(), sudoku_solution()])
    puzzle[:, ::3] = 1
    candidate = torch.stack([sudoku_solution(), sudoku_solution().roll(1)])
    assert torch.equal(model(puzzle, candidate), plain(puzzle, candidate))


def test_denoising_verifier_appends_masked_digit_targets_in_training() -> None:
    model = _denoising_verifier(0).train()
    puzzle = torch.stack([sudoku_solution(), sudoku_solution(), sudoku_solution()])
    puzzle[:, 40:] = 1
    candidate = puzzle.clone()
    candidate[:, 40:] = sudoku_solution()[40:]
    torch.manual_seed(1)
    output = model(puzzle, candidate)
    assert output.shape == (3, 82 + 81 * 9 + 81)
    target = output[:, 82 + 81 * 9 :]
    masked = target >= 0
    assert not masked[:, :40].any()
    assert masked[:, 40:].any()
    assert torch.equal(target[masked], (candidate - 2).float()[masked])
    assert bool((target[~masked] == -1).all())
    for fraction in (0.0, 1.0, float("nan")):
        cfg = DenoisingVerifier.Config()
        cfg.denoise_fraction = fraction
        with pytest.raises(ValueError, match="denoise_fraction"):
            cfg.make()


@pytest.mark.parametrize("denoising", [False, True])
def test_verifier_traces_and_runs_on_its_input_s_device(denoising: bool) -> None:
    config = DenoisingVerifier.Config() if denoising else SudokuVerifier.Config()
    config.channels_hidden = 8
    config.num_layers = 1
    config.heads = 2
    final = config.finalize()
    model = final.make()
    rows = (torch.randint(1, 11, (3, 81)), torch.randint(2, 11, (3, 81)))
    assert cost(final, *rows).params == sum(p.numel() for p in model.parameters())


def _member(seed: int) -> SudokuVerifier:
    """Build a tiny group-masked verifier member: three heads of 4 over two rows."""
    torch.manual_seed(seed)
    return (
        SudokuVerifier.Config(channels_hidden=12, num_layers=1, heads=3).make().eval()
    )


def test_acceptor_locks_only_when_every_member_strictly_clears(tmp_path: Path) -> None:
    """Members load from either checkpoint schema; the lock is their minimum."""
    first, second = _member(0), _member(1)
    torch.save(
        {"step": {"model": first.state_dict(), "global_step": 3}},
        tmp_path / "a.pt",
    )
    (tmp_path / "runs").mkdir()
    torch.save({"model": second.state_dict()}, tmp_path / "runs" / "b.pt")
    puzzle = torch.stack([sudoku_solution(), sudoku_solution()])
    puzzle[:, ::2] = 1
    candidate = torch.stack([sudoku_solution(), sudoku_solution().roll(1)])
    # One row per forward, as max_rows=1 scores them: a two-row batch takes a
    # different x86 BLAS blocking and differs in the last bit, so the exact
    # comparison only holds when both sides run the same shapes.
    with torch.no_grad():
        expected = torch.cat(
            [
                torch.minimum(
                    first(puzzle[row : row + 1], candidate[row : row + 1])[:, 0],
                    second(puzzle[row : row + 1], candidate[row : row + 1])[:, 0],
                )
                for row in range(candidate.shape[0])
            ],
        )
    config = VerifierAcceptor.Config(
        model=SudokuVerifier.Config(channels_hidden=12, num_layers=1, heads=3),
        base_dir=tmp_path,
        checkpoint_paths=(tmp_path / "a.pt", "/runs/b.pt"),
        max_rows=1,
        device="cpu",
    )
    acceptor = config.make()
    scores = acceptor.scores(candidate, puzzle)
    assert torch.equal(scores, expected)
    empty = acceptor.scores(candidate[:0], puzzle[:0])
    assert empty.shape == (0,)
    assert empty.dtype == torch.float32
    config.threshold = float(scores.min())
    accepted = config.make()(candidate, puzzle)
    assert accepted.tolist() == (scores > scores.min()).tolist()
    assert not accepted[scores.argmin()]
    config.max_rows = 2
    chunked = config.make().scores(
        torch.cat([candidate, candidate[:1]]),
        torch.cat([puzzle, puzzle[:1]]),
    )
    torch.testing.assert_close(chunked, torch.cat([expected, expected[:1]]))


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
