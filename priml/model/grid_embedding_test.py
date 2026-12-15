"""Tests for the sudoku input-embedding channels."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import re

from configgle import Fig
from torch import Tensor, nn

import pytest
import torch

from priml.cost import cost
from priml.model.embedding import Embedding
from priml.model.grid_embedding import (
    FactoredPositions,
    GridChannel,
    GridEmbedding,
    PredictionFeedback,
)
from priml.model.init import fill_truncated_normal, scaled_normal
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from configgle import Makeable


def _embedding(*channels: Makeable[GridChannel]) -> GridEmbedding:
    config = GridEmbedding.Config(channels_in=11, channels_out=8, grid_shape=(81,))
    for channel in channels:
        if isinstance(channel, FactoredPositions.Config):
            channel.grid_shape = (9, 9)
            channel.box_shape = (3, 3)
    config.channels = list(channels)
    torch.manual_seed(0)
    return config.make()


def test_plain_embedding_is_token_lookup_only() -> None:
    embedding = _embedding()
    tokens = torch.randint(0, 11, (2, 81))
    assert embedding(tokens).shape == (2, 81, 8)


def test_scaled_normal_matches_truncated_normal_at_inverse_sqrt_width() -> None:
    expected = torch.empty(2, 3)
    actual = torch.empty_like(expected)
    torch.manual_seed(0)
    fill_truncated_normal(expected, std=1.0 / 3**0.5)
    torch.manual_seed(0)
    scaled_normal(actual)
    assert torch.equal(actual, expected)


def test_channels_inherit_the_models_width() -> None:
    """A channel left at its sentinel is sized by the parent, not by hand."""
    config = GridEmbedding.Config(channels_in=11, channels_out=8, grid_shape=(81,))
    config.channels = [
        FactoredPositions.Config(grid_shape=(9, 9), box_shape=(3, 3)),
        PredictionFeedback.Config(),
    ]
    final = config.copy_tree().finalize()
    positions, feedback = final.channels
    assert isinstance(positions, FactoredPositions.Config)
    assert isinstance(feedback, PredictionFeedback.Config)
    assert positions.channels_out == 8
    assert feedback.channels_out == 8
    # The vocabulary reaches the one channel that is sized by it.
    assert feedback.channels_in == config.channels_in


def test_finalize_fills_the_token_table_and_grid_sized_channels() -> None:
    config = GridEmbedding.Config(channels_in=11, channels_out=8, grid_shape=(3, 4))
    config.token_table = Embedding.Config()
    config.channels = [_GridSized.Config()]

    final = config.copy_tree().finalize()

    assert final.token_table is not None
    assert (final.token_table.channels_in, final.token_table.channels_out) == (11, 8)
    (channel,) = final.channels
    assert isinstance(channel, _GridSized.Config)
    assert (channel.channels_in, channel.channels_out, channel.grid_len) == (11, 8, 12)


@pytest.mark.parametrize(
    ("grid_shape", "box_shape"),
    [((0, 0), (0, 0)), ((0, 3), (2, 3)), ((2, 3), (2, 0))],
)
def test_unfilled_position_geometry_is_rejected(
    grid_shape: tuple[int, int],
    box_shape: tuple[int, int],
) -> None:
    config = FactoredPositions.Config(channels_out=4)
    config.grid_shape = grid_shape
    config.box_shape = box_shape
    with pytest.raises(
        ValueError,
        match=r"^FactoredPositions requires grid_shape and box_shape\.$",
    ):
        config.make()


def test_an_embedding_without_a_grid_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match=r"^GridEmbedding requires grid_shape from the dataset\.$",
    ):
        GridEmbedding.Config(channels_in=6, channels_out=4).make()


def test_factored_positions_accept_a_one_cell_grid_at_one_channel() -> None:
    config = FactoredPositions.Config()
    # ``FactoredPositions.__init__`` rejects extents and a width below one:
    # these are its boundaries.
    config.grid_shape = (1, 1)
    config.box_shape = (1, 1)
    config.channels_out = 1
    module = config.make()
    assert module.embed_pos_row.shape == module.embed_pos_box.shape
    assert module.box_index.tolist() == [0]


def test_factored_positions_requires_a_positive_output_width() -> None:
    message = (
        "channels_out must be positive; got 0. It is normally inherited from the "
        "model during finalize."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        FactoredPositions.Config(
            grid_shape=(2, 3),
            box_shape=(2, 3),
            channels_out=0,
        ).make()


@pytest.mark.parametrize(("channels_in", "channels_out"), [(4, 0), (0, 4)])
def test_feedback_requires_positive_vocabulary_and_output_widths(
    channels_in: int,
    channels_out: int,
) -> None:
    message = (
        f"channels_in and channels_out must be positive; got {channels_in} and "
        f"{channels_out}. Both are normally inherited from the model during finalize."
    )
    config = PredictionFeedback.Config()
    config.channels_in = channels_in
    config.channels_out = channels_out
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_feedback_accepts_one_token_at_one_channel() -> None:
    config = PredictionFeedback.Config()
    # ``PredictionFeedback.__init__`` rejects widths below one: its boundary.
    config.channels_in = 1
    config.channels_out = 1
    assert config.make().embed_feedback.numel() == 1


@pytest.mark.parametrize("embed_scale", [-1.0, 0.0, 0.5])
def test_channels_scale_by_the_configured_or_derived_multiplier(
    embed_scale: float,
) -> None:
    """Only a negative scale is the sentinel; zero is a legitimate multiplier."""
    expected = 9**0.5 if embed_scale < 0 else embed_scale
    tokens = torch.tensor([[0, 3, 1, 4, 2, 0], [4, 4, 0, 1, 2, 3]])
    stream = torch.zeros(2, 6, 9)

    positions_config = FactoredPositions.Config(grid_shape=(2, 3), box_shape=(2, 3))
    positions_config.channels_out = 9
    positions_config.embed_scale = embed_scale
    positions = positions_config.make()
    assert positions.embed_scale == expected
    assert torch.equal(
        positions(tokens, stream),
        expected
        * (
            positions.embed_pos_row[positions.row_index]
            + positions.embed_pos_col[positions.col_index]
            + positions.embed_pos_box[positions.box_index]
        ),
    )

    feedback_config = PredictionFeedback.Config(init_std=1.0)
    feedback_config.channels_in = 5
    feedback_config.channels_out = 9
    feedback_config.embed_scale = embed_scale
    feedback = feedback_config.make()
    feedback.set_feedback(tokens)
    assert feedback.embed_scale == expected
    assert torch.equal(
        feedback(tokens, stream),
        expected * feedback.embed_feedback[tokens],
    )

    grid_config = GridEmbedding.Config(grid_shape=(2, 3))
    grid_config.channels_in = 5
    grid_config.channels_out = 9
    grid_config.embed_scale = embed_scale
    grid = grid_config.make()
    assert grid.embed_scale == expected
    assert torch.equal(grid(tokens), expected * grid.embed_tokens.weight[tokens])
    assert torch.count_nonzero(grid.embed_tokens.weight) > 0


def test_tables_are_drawn_at_the_realized_scale_under_the_runtime_multiplier() -> None:
    """A table times ``sqrt(channels_out)`` has deviation ``init_std``.

    The draw is corrected for its truncation at two deviations, which alone
    would realize 0.88 of the request; 4,096 entries place the sample
    deviation within 0.05 of it. Reset draws the same way. The table is
    float32 whatever torch's default dtype.
    """
    config = PredictionFeedback.Config(init_std=0.5)
    config.channels_in = 256
    config.channels_out = 16
    torch.manual_seed(0)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        module = config.make()
    finally:
        torch.set_default_dtype(default)
    assert module.embed_feedback.dtype is torch.float32
    table = module.embed_feedback.detach()
    assert abs(float(table.std()) * 16**0.5 / 0.5 - 1) < 0.05
    with torch.no_grad():
        table.zero_()
    module.reset_parameters()
    assert abs(float(table.std()) * 16**0.5 / 0.5 - 1) < 0.05


@pytest.mark.parametrize("has_table", [False, True])
def test_token_table_child_owns_initialization_when_present(has_table: bool) -> None:
    """``init_weight`` fills the default table; a table child keeps its own."""
    config = GridEmbedding.Config(grid_shape=(2, 3))
    config.channels_in = 5
    config.channels_out = 4
    config.init_weight = nn.init.ones_
    if has_table:
        config.token_table = Embedding.Config(init_weight=nn.init.zeros_)
    module = config.copy_tree().finalize().make()
    weight = module.embed_tokens.weight
    expected = torch.zeros(5, 4) if has_table else torch.ones(5, 4)
    assert torch.equal(weight, expected)
    with torch.no_grad():
        weight.fill_(float("nan"))
    module.reset_parameters()
    assert torch.equal(weight, expected)


def test_a_channel_that_is_not_a_module_is_rejected_by_name() -> None:
    class PlainChannel:
        """A channel that is not an ``nn.Module``, so nothing could register it."""

        class Config(Fig["PlainChannel"]):
            pass

        def __init__(self, config: Config) -> None:
            del config

        def forward(self, tokens: Tensor, embeddings: Tensor) -> Tensor:
            del tokens
            return embeddings

    config = GridEmbedding.Config(grid_shape=(2, 3))
    config.channels_in = 5
    config.channels_out = 4
    config.channels = [PlainChannel.Config()]
    with pytest.raises(AssertionError, match=r"^PlainChannel$"):
        config.make()


@pytest.mark.parametrize("field", ["channels_in", "channels_out"])
def test_grid_embedding_rejects_a_zero_width(field: str) -> None:
    config = GridEmbedding.Config(grid_shape=(2, 3))
    config.channels_in = 0 if field == "channels_in" else 5
    config.channels_out = 0 if field == "channels_out" else 4
    message = (
        f"{field} must be positive; got 0. It is normally inherited from the model "
        "during finalize."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_grid_embedding_accepts_one_token_at_one_channel() -> None:
    config = GridEmbedding.Config(grid_shape=(2, 3))
    # ``GridEmbedding.__init__`` rejects widths below one: these are its boundary.
    config.channels_in = 1
    config.channels_out = 1
    assert config.make().embed_tokens.weight.numel() == 1


def test_factored_positions_share_a_row() -> None:
    """Cells in one row get the same row component, which is the point."""
    embedding = _embedding(FactoredPositions.Config())
    positions = embedding.channels[0]
    assert isinstance(positions, FactoredPositions)
    # Cells 0..8 are row 0; cells 9..17 are row 1.
    assert set(positions.row_index[:9].tolist()) == {0}
    assert set(positions.row_index[9:18].tolist()) == {1}
    # Column indices cycle within a row.
    assert positions.col_index[:9].tolist() == list(range(9))
    # The first three cells of the first three rows are one box.
    box = positions.box_index.reshape(9, 9)
    assert set(box[:3, :3].flatten().tolist()) == {0}


@pytest.mark.parametrize("grid_shape", [(4, 6), (6, 4)])
def test_box_shape_must_tile_the_grid_along_each_axis(
    grid_shape: tuple[int, int],
) -> None:
    """A three-by-three box fits six cells and not four, whichever axis is short."""
    config = FactoredPositions.Config(grid_shape=grid_shape, box_shape=(3, 3))
    config.channels_out = 8
    message = f"box_shape (3, 3) does not tile grid_shape {grid_shape}."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_factored_positions_number_boxes_in_row_major_order() -> None:
    """Four rows of six cells in two-by-three boxes: two boxes a band, two bands."""
    config = FactoredPositions.Config(grid_shape=(4, 6), box_shape=(2, 3))
    config.channels_out = 8
    module = config.make()
    upper = [0, 0, 0, 1, 1, 1]
    lower = [2, 2, 2, 3, 3, 3]
    assert module.box_index.tolist() == upper + upper + lower + lower
    # The indices are rebuilt from the config, so a checkpoint holds tables only.
    assert module.state_dict().keys() == {
        "embed_pos_row",
        "embed_pos_col",
        "embed_pos_box",
    }


def test_factored_positions_reset_builds_indices_on_the_tables_device() -> None:
    """A bf16 table's float32 scratch is on the table's device: meta draws nothing."""
    config = FactoredPositions.Config(grid_shape=(4, 6), box_shape=(2, 3))
    config.channels_out = 8
    module = config.make().to("meta")
    module.reset_parameters()
    assert module.row_index.device.type == "meta"
    assert module.col_index.device.type == "meta"
    assert module.box_index.device.type == "meta"
    half = config.make().to(torch.bfloat16).to("meta")
    before = torch.get_rng_state()
    half.reset_parameters()
    assert torch.get_rng_state().equal(before)


def test_factored_positions_reset_restores_parameters_and_indices() -> None:
    config = FactoredPositions.Config(grid_shape=(2, 3), box_shape=(2, 3))
    config.channels_out = 4
    module = config.make()
    expected_indices = (
        module.row_index.clone(),
        module.col_index.clone(),
        module.box_index.clone(),
    )
    with torch.no_grad():
        module.embed_pos_row.fill_(float("nan"))
        module.embed_pos_col.fill_(float("nan"))
        module.embed_pos_box.fill_(float("nan"))
        module.row_index.fill_(-1)
        module.col_index.fill_(-1)
        module.box_index.fill_(-1)
    torch.manual_seed(17)
    module.reset_parameters()
    assert all(
        torch.isfinite(value).all()
        for value in (module.embed_pos_row, module.embed_pos_col, module.embed_pos_box)
    )
    for actual, expected in zip(
        (module.row_index, module.col_index, module.box_index),
        expected_indices,
        strict=True,
    ):
        assert torch.equal(actual, expected)
    actual_rng = torch.get_rng_state()
    torch.manual_seed(17)
    expected_module = config.make()
    expected_rng = torch.get_rng_state()
    for actual, expected in zip(
        (module.embed_pos_row, module.embed_pos_col, module.embed_pos_box),
        (
            expected_module.embed_pos_row,
            expected_module.embed_pos_col,
            expected_module.embed_pos_box,
        ),
        strict=True,
    ):
        assert torch.equal(actual, expected)
    assert actual_rng.equal(expected_rng)


def test_factored_positions_meta_reset_rebuilds_nonpersistent_indices() -> None:
    config = FactoredPositions.Config(grid_shape=(2, 3), box_shape=(2, 3))
    config.channels_out = 4
    module = config.make().to("meta")
    module.to_empty(device="cpu")
    module.row_index.fill_(-1)
    module.col_index.fill_(-1)
    module.box_index.fill_(-1)
    module.reset_parameters()
    assert torch.equal(module.row_index, torch.tensor([0, 0, 0, 1, 1, 1]))
    assert torch.equal(module.col_index, torch.tensor([0, 1, 2, 0, 1, 2]))
    assert torch.equal(module.box_index, torch.zeros(6, dtype=torch.long))


def test_factored_positions_reset_preserves_bf16_storage_and_fp32_draws() -> None:
    """Tables and their draws are float32 whatever torch's default dtype."""
    config = FactoredPositions.Config(grid_shape=(2, 3), box_shape=(2, 3))
    config.channels_out = 4
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        built = config.make()
        assert built.embed_pos_row.dtype is torch.float32
        assert built.embed_pos_col.dtype is torch.float32
        assert built.embed_pos_box.dtype is torch.float32
        module = built.to(torch.bfloat16)
        tables = (module.embed_pos_row, module.embed_pos_col, module.embed_pos_box)
        identities = tuple(id(table) for table in tables)
        torch.manual_seed(17)
        module.reset_parameters()
        actual_rng = torch.get_rng_state()
    finally:
        torch.set_default_dtype(default)

    torch.manual_seed(17)
    expected_module = config.make().to(torch.bfloat16)
    expected_rng = torch.get_rng_state()

    expected_tables = (
        expected_module.embed_pos_row,
        expected_module.embed_pos_col,
        expected_module.embed_pos_box,
    )
    assert all(table.dtype is torch.bfloat16 for table in tables)
    assert tuple(id(table) for table in tables) == identities
    assert all(
        torch.equal(actual, expected)
        for actual, expected in zip(tables, expected_tables, strict=True)
    )
    assert actual_rng.equal(expected_rng)


def test_feedback_is_inert_until_stashed_and_consumed_once() -> None:
    """A zero-initialized table cannot change the forward, and the stash clears.

    Both halves matter: inertness makes an A/B against the no-feedback model
    start from identical weights, and consume-once stops a stale grid from
    leaking into a later step.
    """
    embedding = _embedding(PredictionFeedback.Config())
    feedback = embedding.channels[0]
    assert isinstance(feedback, PredictionFeedback)
    tokens = torch.randint(0, 11, (2, 81))
    base = embedding(tokens)

    feedback.set_feedback(torch.randint(0, 11, (2, 81)))
    assert torch.equal(embedding(tokens), base)  # Zero table: no contribution.
    assert feedback._feedback_ids is None

    # A trained table does contribute, and only for the step it was stashed on.
    with torch.no_grad():
        feedback.embed_feedback.fill_(0.5)
    feedback.set_feedback(torch.randint(0, 11, (2, 81)))
    assert not torch.equal(embedding(tokens), base)
    assert torch.equal(embedding(tokens), base)  # `stash` already consumed.


def test_prediction_feedback_reset_clears_parameters_and_stash() -> None:
    module = PredictionFeedback.Config(channels_in=11, channels_out=8).make()
    module.set_feedback(torch.ones(2, 3, dtype=torch.long))
    with torch.no_grad():
        module.embed_feedback.fill_(2)
    module.reset_parameters()
    assert torch.equal(module.embed_feedback, torch.zeros_like(module.embed_feedback))
    assert module._feedback_ids is None


def test_prediction_feedback_reset_replays_the_constructor_draw() -> None:
    config = PredictionFeedback.Config(init_std=1.0)
    config.channels_in = 5
    config.channels_out = 4
    torch.manual_seed(17)
    expected = config.make().embed_feedback.detach().clone()
    module = config.make()
    assert not torch.equal(module.embed_feedback, expected)
    torch.manual_seed(17)
    module.reset_parameters()
    assert torch.equal(module.embed_feedback, expected)


def test_grid_embedding_reset_resets_owned_channels() -> None:
    embedding = _embedding(PredictionFeedback.Config())
    feedback = embedding.channels[0]
    assert isinstance(feedback, PredictionFeedback)
    feedback.set_feedback(torch.ones(2, 3, dtype=torch.long))
    with torch.no_grad():
        feedback.embed_feedback.fill_(2)

    embedding.reset_parameters()

    assert torch.equal(
        feedback.embed_feedback,
        torch.zeros_like(feedback.embed_feedback),
    )
    assert feedback._feedback_ids is None


def test_channel_order_changes_the_result() -> None:
    """Order is a numerics contract, so the test states it rather than assumes."""
    tokens = torch.randint(0, 11, (2, 81))
    # Same channels, different draw order at init: the tables differ, so the
    # sum differs. Equality here would mean the order was not observable.
    assert not torch.equal(_ordered(tokens, swap=False), _ordered(tokens, swap=True))


def test_channels_must_be_inherited_or_set() -> None:
    with pytest.raises(ValueError, match="channels_in must be positive"):
        GridEmbedding.Config().make()
    with pytest.raises(ValueError, match="channels_out must be positive"):
        GridEmbedding.Config(channels_in=11).make()


def test_factored_positions_trace_and_place_their_forward() -> None:
    config = FactoredPositions.Config(
        grid_shape=(4, 4),
        box_shape=(2, 2),
        channels_out=8,
    )
    inputs = (torch.zeros(2, 16, dtype=torch.long), torch.zeros(2, 16, 8))
    module = config.make()
    assert cost(config, *inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs)


def test_prediction_feedback_traces_and_places_its_forward() -> None:
    config = PredictionFeedback.Config(channels_in=11, channels_out=8)
    inputs = (torch.randint(0, 11, (2, 16)), torch.zeros(2, 16, 8))
    module = config.make()
    assert cost(config, *inputs).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, inputs, _run_feedback)


def test_grid_embedding_traces_and_places_the_token_table_and_every_channel() -> None:
    config = GridEmbedding.Config(channels_in=11, channels_out=8, grid_shape=(81,))
    config.channels = [
        FactoredPositions.Config(grid_shape=(9, 9), box_shape=(3, 3)),
        PredictionFeedback.Config(),
    ]
    tokens = torch.randint(0, 11, (2, 81))
    module = config.make()
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, tokens, _run_with_feedback)


class _GridSized(nn.Module):
    """A channel sized by vocabulary, width, and grid-token count."""

    class Config(Fig["_GridSized"]):
        channels_in: int = -1
        channels_out: int = -1
        grid_len: int = -1

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.zeros(config.grid_len, config.channels_out))

    @override
    def forward(self, tokens: Tensor, embeddings: Tensor) -> Tensor:
        del tokens, embeddings
        return self.table


def _run_feedback(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
    """Stash ``tokens`` as the fed-back grid, then run the channel."""
    assert isinstance(module, PredictionFeedback)
    tokens, embeddings = inputs
    module.set_feedback(tokens)
    return module(tokens, embeddings)


def _run_with_feedback(module: nn.Module, tokens: Tensor) -> Tensor:
    """Stash ``tokens`` on every feedback channel, then embed them."""
    assert isinstance(module, GridEmbedding)
    for channel in module.channels:
        if isinstance(channel, PredictionFeedback):
            channel.set_feedback(tokens)
    return module(tokens)


def _ordered(tokens: Tensor, *, swap: bool) -> Tensor:
    """Embed ``tokens`` with the two channels in one order or the other."""
    positions = FactoredPositions.Config(grid_shape=(9, 9), box_shape=(3, 3))
    feedback = PredictionFeedback.Config(init_std=1.0)
    channels: list[Makeable[GridChannel]] = (
        [feedback, positions] if swap else [positions, feedback]
    )
    config = GridEmbedding.Config(channels_in=11, channels_out=8, grid_shape=(81,))
    config.channels = channels
    torch.manual_seed(0)
    embedding = config.make()
    stash = embedding.channels[0 if swap else 1]
    assert isinstance(stash, PredictionFeedback)
    stash.set_feedback(tokens)
    return embedding(tokens)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
