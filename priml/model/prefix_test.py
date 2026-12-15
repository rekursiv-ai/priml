"""Tests for puzzle prefix tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import re

from configgle import Fig
from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.cost import cost
from priml.model.conditioning import (
    CategorySlotFiLM,
    SigmoidResidualGate,
    WeightedProjectionConfig,
)
from priml.model.prefix import (
    ComposedSparsePrefix,
    PrefixStack,
    RegisterTokens,
    SparsePuzzleEmbedding,
)
from priml.model.special import Identity
from priml.testing.devices import assert_forward_placed


if TYPE_CHECKING:
    from priml.model.prefix import PrefixConfig


def _sparse(**overrides: object) -> SparsePuzzleEmbedding:
    config = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    config.channels_out = 8
    for name, value in overrides.items():
        setattr(config, name, value)
    torch.manual_seed(0)
    return config.make()


def test_register_tokens_are_shared_across_the_batch() -> None:
    config = RegisterTokens.Config(num_tokens=3)
    config.channels_out = 8
    torch.manual_seed(0)
    tokens = config.make()(4)
    assert tokens.shape == (4, 3, 8)
    assert torch.equal(tokens[0], tokens[3])


def test_register_tokens_can_be_frozen() -> None:
    """A fixed random basis is a legitimate choice, so it must not train."""
    config = RegisterTokens.Config(num_tokens=2, learnable=False)
    config.channels_out = 8
    module = config.make()
    assert not any(p.requires_grad for p in module.parameters())
    # The basis is drawn once, so a checkpoint must carry it.
    assert module.state_dict().keys() == {"register_tokens"}
    assert module.register_tokens.shape == (2, 8)
    assert module(3).shape == (3, 2, 8)


@pytest.mark.parametrize("embed_scale", [-1.0, 0.0, 0.5])
def test_register_tokens_scale_by_the_configured_or_derived_multiplier(
    embed_scale: float,
) -> None:
    """Only a negative scale is the sentinel; zero is a legitimate multiplier."""
    config = RegisterTokens.Config(num_tokens=2)
    config.channels_out = 9
    config.embed_scale = embed_scale
    module = config.make()
    expected = 9**0.5 if embed_scale < 0 else embed_scale
    assert module.embed_scale == expected
    assert torch.equal(module(3)[2], expected * module.register_tokens)
    assert torch.count_nonzero(module.register_tokens) > 0


def test_register_tokens_accept_one_channel_and_reject_none() -> None:
    config = RegisterTokens.Config(num_tokens=2)
    # ``RegisterTokens.__init__`` rejects a width below one: this is its boundary.
    config.channels_out = 1
    assert config.make()(3).shape == (3, 2, 1)
    config.channels_out = 0
    message = (
        "channels_out must be positive; got 0. It is normally inherited from the "
        "model during finalize."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_register_tokens_reset_on_meta_draws_nothing() -> None:
    """The fresh basis is made on the tokens' device, where meta holds no values."""
    config = RegisterTokens.Config(num_tokens=2)
    config.channels_out = 4
    module = config.make().to("meta")
    before = torch.get_rng_state()
    module.reset_parameters()
    assert torch.get_rng_state().equal(before)
    assert module.register_tokens.device.type == "meta"


def test_sparse_embedding_is_inert_at_zero_init() -> None:
    """A fresh model behaves as though the prefix were absent."""
    module = _sparse()
    module.eval()
    out = module(4, puzzle_identifiers=torch.arange(4, dtype=torch.int32))
    assert out.shape == (4, 2, 8)
    assert bool((out == 0).all())


def test_sparse_embedding_checkpoints_only_the_master_table() -> None:
    """The per-batch buffers are scratch: integer ids and a gradient-bearing copy."""
    module = _sparse()
    assert module.state_dict().keys() == {"weights"}
    assert module.local_ids.dtype is torch.int32
    assert module.local_weights.requires_grad


@pytest.mark.parametrize("embed_scale", [-1.0, 0.0, 0.5])
def test_sparse_embedding_scales_by_the_configured_or_derived_multiplier(
    embed_scale: float,
) -> None:
    """Only a negative scale is the sentinel; zero is a legitimate multiplier."""
    module = _sparse(init_std=1.0, embed_scale=embed_scale)
    module.eval()
    identifiers = torch.tensor([3, 1, 0, 2])
    out = module(4, puzzle_identifiers=identifiers)
    # Two tokens of eight channels: the derived scale is the token width's root.
    expected = 8**0.5 if embed_scale < 0 else embed_scale
    assert module.embed_scale == expected
    assert torch.equal(out[:, 0], expected * module.weights[identifiers])
    assert torch.count_nonzero(module.weights) > 0


def test_sparse_embedding_draws_the_table_at_the_realized_scale() -> None:
    """``init_std`` is the realized deviation, after the truncation correction.

    Uncorrected, a normal clipped at two deviations realizes 0.88 of the
    request; 4,096 entries place the sample deviation within 0.05 of it.
    """
    config = SparsePuzzleEmbedding.Config(num_puzzles=128, num_tokens=2, batch_size=4)
    config.channels_out = 32
    config.init_std = 0.5
    torch.manual_seed(0)
    module = config.make()
    assert abs(float(module.weights.std()) / 0.5 - 1) < 0.05
    with torch.no_grad():
        module.weights.zero_()
    module.reset_parameters()
    assert abs(float(module.weights.std()) / 0.5 - 1) < 0.05


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64])
def test_sparse_embedding_reads_rows_by_identifiers_of_any_integer_dtype(
    dtype: torch.dtype,
    training: bool,
) -> None:
    """A byte tensor names rows too; torch alone would read it as a mask."""
    module = _sparse(init_std=1.0)
    module.train(training)
    identifiers = torch.tensor([3, 1, 3, 0], dtype=dtype)
    out = module(4, puzzle_identifiers=identifiers)
    rows = module.weights[torch.tensor([3, 1, 3, 0])]
    assert torch.equal(out[:, 0], module.embed_scale * rows)
    if training:
        assert module.local_ids.dtype is torch.int32
        assert module.local_ids.tolist() == [3, 1, 3, 0]


def test_training_reads_through_the_gradient_buffer() -> None:
    """Only the batch's rows may carry gradient, or the table is undertrainable.

    A dense gradient over an 876k-row table is gigabytes per step; the local
    buffer is what keeps the cost proportional to the batch.
    """
    module = _sparse(init_std=1.0)
    module.train()
    identifiers = torch.tensor([3, 1, 3, 0], dtype=torch.int32)
    out = module(4, puzzle_identifiers=identifiers)
    out.square().mean().backward()
    assert module.local_weights.grad is not None
    assert module.local_weights.grad.shape == (4, 8)
    # The master table stays gradient-free: the optimizer scatters into it.
    assert module.weights.grad is None
    # The ids the optimizer will scatter to were recorded this step.
    assert torch.equal(module.local_ids, identifiers)


def test_eval_reads_the_master_table_directly() -> None:
    """Nothing needs a gradient at eval, so the buffer indirection is skipped."""
    module = _sparse(init_std=1.0)
    module.eval()
    identifiers = torch.tensor([2, 2, 2, 2], dtype=torch.int32)
    out = module(4, puzzle_identifiers=identifiers)
    # The per-puzzle vector is ``channels_out`` wide (8) and the prefix is 2 tokens
    # of 8, so it occupies the first token and the pad fills the second.
    assert torch.allclose(out[0, 0], module.weights[2] * module.embed_scale)
    assert bool((out[0, 1] == 0).all())
    # Every row asked for the same puzzle, so every row got the same vector.
    assert torch.equal(out[0], out[3])


@pytest.mark.parametrize("training", [True, False])
def test_sparse_embedding_scales_after_the_configured_upcast(training: bool) -> None:
    """Round rows to bf16, then upcast before multiplying by the scale."""
    config = SparsePuzzleEmbedding.Config(
        num_puzzles=8,
        num_tokens=2,
        batch_size=4,
        dtype=torch.bfloat16,
        dtype_scale=torch.float32,
    )
    config.channels_out = 512
    module = config.make()
    with torch.no_grad():
        module.weights[0, 0] = 0.3
    module.train(training)

    out = module(4, puzzle_identifiers=torch.zeros(4, dtype=torch.int32))

    assert out.dtype == torch.float32
    expected = torch.tensor(0.3).to(torch.bfloat16).to(torch.float32) * cast(
        float,
        512**0.5,
    )
    assert torch.equal(out[0, 0, 0], expected)
    assert not torch.equal(out[0, 0, 0], expected.to(torch.bfloat16).float())


def test_gradient_buffer_survives_a_device_move() -> None:
    """``_apply`` replaces buffers with copies that drop ``requires_grad``.

    Without the override the table silently stops training the moment the
    model moves to a device -- the failure has no error, only a frozen table.
    """
    module = _sparse()
    module.to(torch.float64)
    assert module.local_weights.requires_grad


def test_sparse_embedding_reset_clears_grad_buffer_without_breaking_autograd() -> None:
    module = _sparse(init_std=0.0)
    module.train()
    module(4, puzzle_identifiers=torch.arange(4, dtype=torch.int32)).sum().backward()
    assert module.local_weights.grad is not None

    module.reset_parameters()

    assert bool((module.weights == 0).all())
    assert bool((module.local_weights == 0).all())
    assert bool((module.local_ids == 0).all())
    assert module.local_weights.requires_grad


def test_a_vector_narrower_than_the_model_pads_out_to_model_width_tokens() -> None:
    """``channels_out`` sizes the stored row; ``channels_in`` sizes each token.

    The row is zero-padded to ``num_tokens * channels_in`` and scaled like the
    grid tokens it precedes.
    """
    config = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    config.channels_in = 8
    config.channels_out = 5
    config.init_std = 1.0
    module = config.make()
    module.eval()
    identifiers = torch.tensor([3, 1, 0, 2])
    out = module(4, puzzle_identifiers=identifiers)
    assert out.shape == (4, 2, 8)
    assert torch.equal(out[:, 0, :5], module.weights[identifiers] * 8**0.5)
    assert bool((out[:, 0, 5:] == 0).all())
    assert bool((out[:, 1] == 0).all())


def test_a_vector_wider_than_its_tokens_is_rejected_at_construction() -> None:
    """The reshape into tokens cannot hold it; fail where the field is named."""
    config = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    config.channels_in = 4
    config.channels_out = 9
    message = (
        "channels_out=9 exceeds num_tokens * channels_token=2 * 4; the per-puzzle "
        "vector cannot be reshaped into its prefix tokens."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_a_training_batch_must_fill_the_gradient_buffer() -> None:
    """A short batch would broadcast into, or fail to fill, the gradient buffer."""
    module = _sparse()
    module.train()
    with pytest.raises(ValueError, match=r"batch_size=4"):
        module(2, puzzle_identifiers=torch.arange(2))
    module.eval()
    assert module(2, puzzle_identifiers=torch.arange(2)).shape == (2, 2, 8)


def test_missing_identifiers_is_rejected() -> None:
    module = _sparse()
    with pytest.raises(TypeError, match="requires puzzle_identifiers"):
        module(4)


def test_stack_concatenates_in_order() -> None:
    """The halt readout reads position 0, so order decides which part owns it."""
    puzzle = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    puzzle.channels_out = 8
    registers = RegisterTokens.Config(num_tokens=3)
    registers.channels_out = 8
    config = PrefixStack.Config()
    config.parts = [puzzle, registers]
    torch.manual_seed(0)
    out = config.make()(4, puzzle_identifiers=torch.arange(4, dtype=torch.int32))
    assert out.shape == (4, 5, 8)


def test_channels_must_be_inherited() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        RegisterTokens.Config().make()


@pytest.mark.parametrize("learnable", [True, False])
def test_register_tokens_are_placed_and_trace(learnable: bool) -> None:
    _assert_placed_and_traces(
        RegisterTokens.Config(num_tokens=2, channels_out=8, learnable=learnable),
    )


def test_sparse_embedding_is_placed_and_traces() -> None:
    config = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    config.channels_out = 8
    _assert_placed_and_traces(config)


def test_stack_is_placed_and_traces() -> None:
    puzzle = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    puzzle.channels_out = 8
    registers = RegisterTokens.Config(num_tokens=3)
    registers.channels_out = 8
    config = PrefixStack.Config()
    config.channels_out = 8
    config.parts = [puzzle, registers]
    _assert_placed_and_traces(config)


def _assert_placed_and_traces(config: PrefixConfig) -> None:
    """Trace a prefix fed four puzzles; place its forward on a fake accelerator."""
    module = config.make()
    identifiers = torch.arange(4, dtype=torch.int32)
    traced = cost(config, 4, keywords={"puzzle_identifiers": identifiers})
    assert traced.params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, identifiers, _run_prefix)


def test_a_stack_counts_its_tokens_from_its_parts() -> None:
    """A stack is itself a prefix: its token count is the sum of its parts'.

    Nested stacks compose the same way, so the model that reads
    ``num_tokens`` never has to know a stack from a leaf.
    """
    inner = PrefixStack.Config()
    inner.parts = [RegisterTokens.Config(num_tokens=3)]
    outer = PrefixStack.Config()
    outer.parts = [
        SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4),
        inner,
    ]
    assert inner.num_tokens == 3
    assert outer.num_tokens == 5


def _run_prefix(module: nn.Module, identifiers: Tensor) -> Tensor:
    """Call a prefix module as the model does: the row count plus the batch's ids."""
    out = cast(object, module(identifiers.shape[0], puzzle_identifiers=identifiers))
    assert isinstance(out, Tensor)
    return out


def test_register_tokens_reset_replays_the_constructor_initializer() -> None:
    config = RegisterTokens.Config(num_tokens=2, channels_out=4)
    torch.manual_seed(17)
    module = config.make()
    expected = module.register_tokens.detach().clone()
    torch.manual_seed(23)
    module.reset_parameters()
    actual_rng = torch.get_rng_state()

    torch.manual_seed(23)
    expected_module = config.make()
    expected_reset_rng = torch.get_rng_state()

    assert torch.equal(module.register_tokens, expected_module.register_tokens)
    assert actual_rng.equal(expected_reset_rng)
    assert not torch.equal(module.register_tokens, expected)


def test_prefix_stack_reset_materializes_and_resets_its_parts() -> None:
    config = PrefixStack.Config(
        parts=[RegisterTokens.Config(num_tokens=2, channels_out=4)],
        channels_out=4,
    )
    module = config.make().to("meta")
    registers = module.parts[0]
    assert isinstance(registers, RegisterTokens)
    module.to_empty(device="cpu")
    with torch.no_grad():
        registers.register_tokens.fill_(float("nan"))

    module.reset_parameters()

    assert torch.isfinite(registers.register_tokens).all()


def test_prefix_stack_finalizes_child_widths_and_reports_token_count() -> None:
    config = PrefixStack.Config(
        parts=[RegisterTokens.Config(num_tokens=2)],
        channels_out=4,
    )
    final = config.copy_tree().finalize()
    first_part = final.parts[0]
    assert isinstance(first_part, RegisterTokens.Config)
    assert first_part.channels_out == 4
    assert final.num_tokens == 2


@pytest.mark.parametrize("residual_gate", [True, False])
def test_composed_sparse_prefix_builds_padded_prefix(residual_gate: bool) -> None:
    config = _composed_config(residual_gate=residual_gate)
    module = config.make()
    module.eval()
    output = module(
        5,
        category_indices=torch.tensor([0, 1, 2, 0, 1]),
        augmentation_indices=torch.tensor([1, 0, 1, 0, 1]),
        slot_permutation=torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]]),
        puzzle_identifiers=torch.tensor([1, 2, 3, 4, 5]),
    )
    assert output.shape == (5, 3, 4)
    assert module.channels_out == output.shape[-1]
    assert output.dtype is torch.bfloat16
    assert torch.equal(output[:, 1:], torch.zeros_like(output[:, 1:]))


@pytest.mark.parametrize("gated", [False, True])
def test_composed_prefix_matches_nonzero_closed_form_and_gradients(gated: bool) -> None:
    """Check nonzero FiLM, slot, sparse residual, gate, and gradient paths."""
    config = ComposedSparsePrefix.Config(channels_out=21, num_tokens=2)
    config.forward_dtype = torch.float32
    config.composition = CategorySlotFiLM.Config(
        num_categories=5,
        num_augmentations=8,
        num_slots=9,
        channels_out=21,
    )
    config.residual.num_puzzles = 7
    config.residual.channels_in = 2
    config.residual.channels_out = 4
    config.residual.num_tokens = 2
    config.residual.batch_size = 3
    config.residual.embed_scale = 1.0
    config.residual.dtype = torch.float32
    config.residual_projection.channels_in = 4
    config.residual_projection.channels_out = 21
    config.residual_gate = SigmoidResidualGate.Config() if gated else None
    module = config.make()
    composition = module.composition
    assert isinstance(composition, CategorySlotFiLM)
    with torch.no_grad():
        composition.category_embed.weight.copy_(
            torch.arange(105, dtype=torch.float32).reshape(5, 21) / 16,
        )
        composition.augmentation_embed.weight.copy_(
            torch.arange(168, dtype=torch.float32).reshape(8, 21) / 32,
        )
        # CategorySlotFiLM.__init__ keeps the released slot-table head axis at one;
        # adding heads would change the checkpoint parameter shape.
        composition.slot_base.copy_(torch.arange(3).reshape(1, 3) / 8)
        composition.slot_embeddings.copy_(torch.arange(18).reshape(1, 9, 2) / 8)
        composition.film_gamma.weight.copy_(
            torch.arange(882, dtype=torch.float32).reshape(21, 42) / 512,
        )
        assert composition.film_gamma.bias is not None
        composition.film_gamma.bias.copy_(torch.arange(21) / 16)
        composition.film_beta.weight.copy_(
            torch.arange(882, dtype=torch.float32).flip(0).reshape(21, 42) / 512,
        )
        assert composition.film_beta.bias is not None
        composition.film_beta.bias.copy_(-torch.arange(21) / 32)
        module.residual.weights.copy_(torch.arange(28).reshape(7, 4) / 16)
        module.residual_projection.weight.copy_(
            torch.arange(84, dtype=torch.float32).reshape(21, 4) / 32,
        )
        if module.residual_gate is not None:
            assert isinstance(module.residual_gate, SigmoidResidualGate)
            # SigmoidResidualGate.__init__ uses the released task-to-gate layout;
            # a rectangular matrix would change the checkpoint weight shape.
            module.residual_gate.linear.weight.copy_(
                torch.arange(441, dtype=torch.float32).reshape(21, 21) / 50_000_000,
            )
            assert module.residual_gate.linear.bias is not None
            module.residual_gate.linear.bias.copy_(
                torch.arange(21, dtype=torch.float32) / 1_600_000 - 0.00000625,
            )

    inputs = {
        "category_indices": torch.tensor([1, 4, 0]),
        "augmentation_indices": torch.tensor([7, 2, 5]),
        "slot_permutation": torch.tensor(
            [
                [8, 1, 6, 3, 0, 5, 2, 7, 4],
                [2, 5, 8, 1, 4, 7, 0, 3, 6],
                [4, 0, 7, 2, 6, 1, 8, 5, 3],
            ],
        ),
        "puzzle_identifiers": torch.tensor([4, 1, 3]),
    }
    actual = module(3, **inputs)
    puzzle = composition.category_embed(inputs["category_indices"])
    dih = composition.augmentation_embed(inputs["augmentation_indices"])
    slots = composition.slot_embeddings.expand(3, -1, -1, -1)
    # CategorySlotFiLM.forward mirrors the released single-head slot layout;
    # widening this gather would test a different stored-state geometry.
    indices = inputs["slot_permutation"].unsqueeze(1).unsqueeze(-1).expand(-1, 1, -1, 2)
    slots = torch.gather(slots, 2, indices)
    colorperm = torch.cat(
        [composition.slot_base.expand(3, -1), slots.flatten(start_dim=2).squeeze(1)],
        dim=-1,
    )
    augmentation = torch.cat([dih, colorperm], dim=-1)
    combined = (
        1 + composition.film_gamma(augmentation)
    ) * puzzle + composition.film_beta(augmentation)
    residual_config = module.residual.config
    residual = module.residual.local_weights.to(residual_config.dtype)
    residual = residual.reshape(
        residual_config.batch_size,
        residual_config.num_tokens,
        residual_config.channels_token,
    )
    if residual_config.dtype_scale is not None:
        residual = residual.to(residual_config.dtype_scale)
    residual = (module.residual.embed_scale * residual).flatten(start_dim=1)
    residual = residual.to(module.residual_projection.weight.dtype)
    residual = module.residual_projection(residual).to(combined.dtype)
    if module.residual_gate is not None:
        residual = residual * torch.sigmoid(module.residual_gate.linear(combined))
    expected = functional.pad(
        (combined + residual).to(module.forward_dtype).unsqueeze(1),
        (0, 0, 0, 1),
    )

    assert actual.shape == (3, 2, 21)
    assert torch.equal(actual, expected)
    assert torch.count_nonzero(actual[:, 0]) > 0
    assert torch.equal(actual[:, 1], torch.zeros(3, 21))
    actual.sum().backward()
    actual_gradients = {
        name: parameter.grad.detach().clone()
        for name, parameter in module.named_parameters()
        if parameter.grad is not None
    }
    actual_sparse_gradient = module.residual.local_weights.grad
    assert actual_sparse_gradient is not None
    actual_sparse_gradient = actual_sparse_gradient.detach().clone()
    for parameter in module.parameters():
        parameter.grad = None
    module.residual.local_weights.grad = None

    expected.sum().backward()

    assert actual_gradients.keys() == {
        name
        for name, parameter in module.named_parameters()
        if parameter.grad is not None
    }
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None, name
        assert torch.equal(actual_gradients[name], parameter.grad), name
    assert module.residual.local_weights.grad is not None
    assert torch.equal(actual_sparse_gradient, module.residual.local_weights.grad)


def test_composed_sparse_prefix_reset_reinitializes_each_owned_child() -> None:
    module = _composed_config(residual_gate=True).make()
    assert isinstance(module.composition, CategorySlotFiLM)
    assert isinstance(module.residual_gate, SigmoidResidualGate)
    with torch.no_grad():
        module.composition.category_embed.weight.fill_(1)
        module.residual.weights.fill_(1)
        assert module.residual_gate is not None
        module.residual_gate.linear.weight.fill_(1)

    module.reset_parameters()

    assert torch.equal(
        module.composition.category_embed.weight,
        torch.zeros_like(module.composition.category_embed.weight),
    )
    assert torch.equal(
        module.residual.weights,
        torch.zeros_like(module.residual.weights),
    )
    assert module.residual_gate is not None
    assert torch.equal(
        module.residual_gate.linear.weight,
        torch.zeros_like(module.residual_gate.linear.weight),
    )


def test_composed_sparse_prefix_rejects_invalid_construction() -> None:
    config = _composed_config(residual_gate=False)
    config.channels_out = 0
    with pytest.raises(
        ValueError,
        match=r"^ComposedSparsePrefix requires positive channels_out\.$",
    ):
        config.make()

    config = _composed_config(residual_gate=False)
    config.num_tokens = 0
    with pytest.raises(ValueError, match=r"^num_tokens must be positive\.$"):
        config.make()

    config = _composed_config(residual_gate=False)
    config.residual_projection = cast(
        WeightedProjectionConfig,
        Identity.Config(channels_in=4, channels_out=4),
    )
    with pytest.raises(
        TypeError,
        match=r"^residual_projection must expose a weight tensor\.$",
    ):
        config.make()

    assert ComposedSparsePrefix.Config(num_tokens=5).num_prefix_tokens == 5


def test_composed_sparse_prefix_accepts_one_channel() -> None:
    class OnesComposer(nn.Module):
        """A composer with no width floor of its own: one vector of ones per row."""

        class Config(Fig["OnesComposer"]):
            channels_out: int = -1

        def __init__(self, config: Config) -> None:
            super().__init__()
            self.channels_out = config.channels_out

        def reset_parameters(self) -> None:
            """Own nothing to reset."""

        @override
        def forward(
            self,
            category_indices: Tensor,
            augmentation_indices: Tensor,
            slot_permutation: Tensor,
        ) -> Tensor:
            del augmentation_indices, slot_permutation
            return torch.ones(category_indices.shape[0], self.channels_out)

    config = _composed_config(residual_gate=False)
    # ``ComposedSparsePrefix.__init__`` rejects a width below one: its boundary.
    config.channels_out = 1
    config.composition = OnesComposer.Config(channels_out=1)
    module = config.make()
    module.eval()
    output = _run_composed(module, torch.tensor([1, 2, 3, 4, 5]))
    assert output.shape == (5, 3, 1)
    assert torch.equal(output[:, 0], torch.ones_like(output[:, 0]))


@pytest.mark.parametrize("num_tokens", [1, 3])
@pytest.mark.parametrize("residual_gate", [True, False])
def test_composed_sparse_prefix_is_placed_and_traces(
    residual_gate: bool,
    num_tokens: int,
) -> None:
    config = _composed_config(residual_gate=residual_gate)
    # ``ComposedSparsePrefix.forward`` skips the pad at one token.
    config.num_tokens = num_tokens
    config.forward_dtype = torch.float32
    config.residual.dtype = torch.float32
    config.residual.dtype_scale = torch.float32
    module = config.make()
    identifiers = torch.tensor([1, 2, 3, 4, 5])
    traced = cost(
        config,
        5,
        keywords={
            "category_indices": identifiers % 3,
            "augmentation_indices": identifiers % 2,
            "slot_permutation": torch.stack([identifiers % 2, 1 - identifiers % 2], -1),
            "puzzle_identifiers": identifiers,
        },
    )
    assert traced.params == sum(p.numel() for p in module.parameters())
    assert_forward_placed(module, identifiers, _run_composed)


def test_composed_sparse_prefix_gives_an_unsized_composition_its_width() -> None:
    config = _composed_config(residual_gate=False)
    config.composition = CategorySlotFiLM.Config(
        num_categories=3,
        num_augmentations=2,
        num_slots=2,
    )
    finalized = config.finalize()
    assert isinstance(finalized.composition, CategorySlotFiLM.Config)
    assert finalized.composition.channels_out == 4


def test_sparse_embedding_requires_a_positive_width() -> None:
    config = SparsePuzzleEmbedding.Config(num_puzzles=8, num_tokens=2, batch_size=4)
    # ``SparsePuzzleEmbedding.__init__`` rejects a width below one: its boundary.
    config.channels_out = 1
    module = config.make()
    module.eval()
    assert module(4, puzzle_identifiers=torch.arange(4)).shape == (4, 2, 1)
    config.channels_out = 0
    message = (
        "channels_out must be positive; it is normally inherited from the model "
        "during finalize. Got 0."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


def test_composed_sparse_prefix_requires_tensor_task_ids() -> None:
    module = _composed_config(residual_gate=False).make()
    with pytest.raises(TypeError, match="category_indices"):
        module(5, category_indices=[0, 1, 2, 0, 1])


def _run_composed(module: nn.Module, identifiers: Tensor) -> Tensor:
    """Call a composed prefix with task ids derived from the puzzle ids."""
    out = cast(
        object,
        module(
            identifiers.shape[0],
            category_indices=identifiers % 3,
            augmentation_indices=identifiers % 2,
            slot_permutation=torch.stack([identifiers % 2, 1 - identifiers % 2], -1),
            puzzle_identifiers=identifiers,
        ),
    )
    assert isinstance(out, Tensor)
    return out


def _composed_config(*, residual_gate: bool) -> ComposedSparsePrefix.Config:
    config = ComposedSparsePrefix.Config(channels_out=4, num_tokens=3)
    config.composition = CategorySlotFiLM.Config(
        num_categories=3,
        num_augmentations=2,
        num_slots=2,
        channels_out=4,
    )
    config.residual.num_puzzles = 7
    config.residual.batch_size = 5
    config.residual.channels_out = 4
    if not residual_gate:
        config.residual_gate = None
    return config


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
