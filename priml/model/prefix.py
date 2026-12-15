"""Prefix tokens prepended to a puzzle's grid embedding.

The grid says what THIS puzzle looks like; a prefix says what task it belongs
to, and gives the halt readout a token of its own that no grid cell has to
share. Both are tokens the solver sees before the grid, so they fill one slot.

Two kinds compose:

* :class:`RegisterTokens` -- a few learned vectors shared by every puzzle.
  Scratch space, and a stable position for a readout.
* :class:`SparsePuzzleEmbedding` -- one learned vector PER PUZZLE. A benchmark
  where each task is a distinct rule, seen many times under augmentation,
  can learn a per-task vector; the table is large (ARC-AGI: ~876k rows) so it
  is trained sparsely, only the rows a batch touches.

Sparse training is why this is not a plain ``nn.Embedding``. Backpropagating
into an 876k-row table would allocate a gradient the size of the table every
step; instead the forward copies the batch's rows into a small buffer that
carries the gradient, and the optimizer scatters those few rows back.
"""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from typing import TYPE_CHECKING, Protocol, Self, cast, override

from configgle import Fig, Makeable
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.model.conditioning import (
    CategorySlotFiLM,
    ResidualGateConfig,
    SigmoidResidualGate,
    TaskComposerConfig,
    WeightedProjectionConfig,
)
from priml.model.custom_types import ChannelsOut, HasResetParameters, has_weight
from priml.model.init import (
    InitFn,
    call_init,
    corrected_fan_in_normal,
    truncated_normal,
)
from priml.model.linear import Linear


if TYPE_CHECKING:
    from collections.abc import Callable


class PrefixConfig(Makeable[nn.Module], Protocol):
    """A config that builds a prefix module and declares its token count.

    The solver sizes its latent sequence from this number before anything is
    built, so a prefix that cannot say how many tokens it prepends cannot fill
    the slot -- or be stacked.
    """

    @property
    def num_tokens(self) -> int:
        """Tokens this prefix prepends to every puzzle."""
        ...


class RegisterTokens(nn.Module):
    """Learned vectors prepended to every puzzle, identical across the batch.

    Gives the model scratch positions that carry no grid cell, and a fixed
    place to read a per-puzzle scalar from -- the halt head reads position 0,
    so with a prefix that position is never a cell whose value the head would
    otherwise have to share.
    """

    class Config(Fig["RegisterTokens"]):
        """How many tokens, how wide, and how strongly initialized."""

        num_tokens: int = 1
        """Tokens prepended. 0 disables the module."""

        channels_out: int = -1
        """Token width; -1 inherits the model's hidden size."""

        init_weight: InitFn = corrected_fan_in_normal
        """Token initializer, at the scale the runtime multiply expects."""

        learnable: bool = True
        """Train the tokens. False freezes them as a fixed random basis."""

        embed_scale: float = -1.0
        """Runtime multiplier; -1 derives it from ``channels_out``.

        Must match the grid embedding's, or the prefix enters the sequence at
        a different magnitude than the tokens it precedes."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.channels_out <= 0:
            raise ValueError(
                f"channels_out must be positive; got {config.channels_out}. It is "
                "normally inherited from the model during finalize.",
            )
        self.config = config
        self.embed_scale = (
            float(cast(float, config.channels_out**0.5))
            if config.embed_scale < 0
            else config.embed_scale
        )
        tokens = torch.empty(config.num_tokens, config.channels_out)
        call_init(config.init_weight, tokens)
        self.register_tokens = (
            nn.Parameter(tokens) if config.learnable else nn.Buffer(tokens)
        )

    def reset_parameters(self) -> None:
        """Reset the shared register basis in place."""
        with torch.no_grad():
            initial = torch.empty(
                self.register_tokens.shape,
                device=self.register_tokens.device,
            )
            call_init(self.config.init_weight, initial)
            self.register_tokens.copy_(initial)

    @override
    def forward(self, batch_size: int, **kwargs: object) -> Tensor:
        """Return ``[B, num_tokens, C]``, the same tokens for every row."""
        del kwargs
        tokens: Tensor = self.register_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        return self.embed_scale * tokens


class SparsePuzzleEmbedding(nn.Module):
    """One learned vector per puzzle, trained only on the rows a batch uses.

    The table is far too large to backpropagate densely -- ARC-AGI has ~876k
    puzzles, so a dense gradient would be gigabytes per step. Instead the master
    table is a buffer (no autograd), the forward copies the batch's rows into a
    small ``local_weights`` buffer that DOES carry gradient, and a sparse
    optimizer scatters those rows back afterwards. Evaluation reads the master
    table directly, since nothing needs a gradient there.

    Zero-initialized by default, so a fresh model behaves as though the prefix
    were absent and must learn to use it.
    """

    class Config(Fig["SparsePuzzleEmbedding"], kw_only=False):
        """Cost size, prefix width, and the per-batch gradient buffer."""

        channels_in: int = -1
        """Width of each prefix token; -1 uses ``channels_out``.

        Set it when the per-puzzle vector is narrower than the model: the vector
        is zero-padded to ``num_tokens * channels_in`` before the reshape."""

        channels_out: int = -1
        """Per-puzzle vector width; -1 inherits the model's hidden size."""

        _: KW_ONLY

        num_puzzles: int = 1
        """Rows in the table: one per distinct puzzle in the dataset.

        Must match the dataset's identifier count, or an identifier indexes off
        the end of the table -- the dataset verifies this at build time."""

        num_tokens: int = 16
        """Prefix tokens this embedding contributes.

        The per-puzzle vector is reshaped into this many tokens, so a wider
        prefix gives a task more room without a wider model."""

        batch_size: int = 384
        """Rows in the gradient buffer: the training batch size.

        Sized once at construction because the buffer is preallocated; a batch
        larger than this cannot be scattered back."""

        init_std: float = 0.0
        """Realized standard deviation; 0 zero-initializes the table."""

        embed_scale: float = -1.0
        """Runtime multiplier; -1 derives it from :attr:`channels_token`."""

        dtype: torch.dtype | None = None
        """Cast applied to looked-up rows before reshape; ``None`` keeps their dtype."""

        dtype_scale: torch.dtype | None = None
        """Cast the prefix before scaling; ``None`` scales in its current dtype."""

        @property
        def channels_token(self) -> int:
            """Width of one prefix token: ``channels_in``, else ``channels_out``."""
            return self.channels_in if self.channels_in > 0 else self.channels_out

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.channels_out <= 0:
            raise ValueError(
                "channels_out must be positive; it is normally inherited "
                f"from the model during finalize. Got {config.channels_out}.",
            )
        if config.channels_out > config.num_tokens * config.channels_token:
            raise ValueError(
                f"channels_out={config.channels_out} exceeds num_tokens * "
                f"channels_token={config.num_tokens} * {config.channels_token}; "
                "the per-puzzle vector cannot be reshaped into its prefix tokens.",
            )
        self.config = config
        self.embed_scale = (
            float(cast(float, config.channels_token**0.5))
            if config.embed_scale < 0
            else config.embed_scale
        )
        table = torch.zeros(config.num_puzzles, config.channels_out)
        # A buffer, not a Parameter: autograd must not build a dense gradient
        # for a table this size. The sparse optimizer writes it directly.
        self.weights = nn.Buffer(table)
        self.local_weights = nn.Buffer(
            torch.zeros(config.batch_size, config.channels_out, requires_grad=True),
            persistent=False,
        )
        self.local_ids = nn.Buffer(
            torch.zeros(config.batch_size, dtype=torch.int32),
            persistent=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Reset the master table and empty the per-batch gradient buffer."""
        with torch.no_grad():
            self.weights.zero_()
            if self.config.init_std > 0:
                truncated_normal(
                    self.weights,
                    std=self.config.init_std,
                    variance_correction=True,
                )
            self.local_weights.zero_()
            self.local_ids.zero_()

    @override
    def forward(self, batch_size: int, **kwargs: object) -> Tensor:
        """Return ``[B, num_tokens, hidden]`` for this batch's puzzle ids.

        Args:
          batch_size: Rows in the batch.
          **kwargs: Must carry ``puzzle_identifiers``, ``[B]`` integer ids.

        Returns:
          prefix: The per-puzzle vectors, reshaped into prefix tokens.

        Raises:
          TypeError: If ``puzzle_identifiers`` is absent from the batch.
          ValueError: If a training batch does not fill the gradient buffer.

        """
        identifiers = kwargs.get("puzzle_identifiers")
        if not isinstance(identifiers, Tensor):
            raise TypeError(
                "SparsePuzzleEmbedding requires puzzle_identifiers in the batch; "
                f"got {type(identifiers).__name__}.",
            )
        config = self.config
        if self.training and identifiers.shape[0] != config.batch_size:
            raise ValueError(
                f"A training batch of {identifiers.shape[0]} puzzles does not fill "
                f"the gradient buffer sized by batch_size={config.batch_size}; pad "
                "the batch or set batch_size to the training batch size.",
            )
        vectors = self._lookup(identifiers)
        width = config.num_tokens * config.channels_token
        if vectors.shape[-1] < width:
            vectors = nn.functional.pad(vectors, (0, width - vectors.shape[-1]))
        prefix: Tensor = vectors.reshape(
            batch_size,
            config.num_tokens,
            config.channels_token,
        )
        if config.dtype_scale is not None:
            prefix = prefix.to(config.dtype_scale)
        return self.embed_scale * prefix

    def _lookup(self, identifiers: Tensor) -> Tensor:
        """Read the batch's rows, via the gradient buffer when training."""
        config = self.config
        if not self.training:
            rows = self.weights[identifiers.to(torch.long)]
            return rows if config.dtype is None else rows.to(config.dtype)
        with torch.no_grad():
            self.local_weights.copy_(self.weights[identifiers.to(torch.long)])
            self.local_ids.copy_(identifiers.to(torch.int32))
        return (
            self.local_weights
            if config.dtype is None
            else self.local_weights.to(config.dtype)
        )

    # ``nn.Module._apply`` replaces buffers with transformed copies, and a copy does not
    # carry ``requires_grad`` -- so without this the local buffer stops receiving
    # gradients the moment the model moves to a GPU, and the table silently never
    # trains.
    @override
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        """Re-establish the gradient buffer after a device or dtype move."""
        module = super()._apply(fn, recurse=recurse)
        self.local_weights = nn.Buffer(
            self.local_weights.detach().requires_grad_(True),
            persistent=False,
        )
        self.local_ids = nn.Buffer(self.local_ids.detach(), persistent=False)
        return module


class PrefixStack(nn.Module):
    """Concatenates several prefix modules into one ``[B, P, C]`` block.

    The solver holds a single prefix slot, but ARC needs both a per-puzzle
    embedding and register tokens. Order is a numerics contract only in that it
    fixes which position the halt readout lands on: the readout reads position
    0, so whichever module comes first owns it.
    """

    class Config(Fig["PrefixStack"]):
        """The prefix modules, in sequence order."""

        parts: list[PrefixConfig] = field(default_factory=list["PrefixConfig"])
        """Modules whose outputs are concatenated along the token axis."""

        channels_out: int = -1
        """Token width; -1 inherits the model's.

        Declared even though this module owns no weights: the model propagates
        the width to whatever fills its prefix slot, and without the field the
        stack is skipped and its parts are built at the sentinel."""

        @property
        def num_tokens(self) -> int:
            """Tokens the stack prepends: every part's, in order."""
            return sum(part.num_tokens for part in self.parts)

        @override
        def finalize(self) -> Self:
            for part in self.parts:
                if isinstance(part, ChannelsOut) and part.channels_out == -1:
                    part.channels_out = self.channels_out
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        built: list[nn.Module] = []
        for part in config.parts:
            module = part.make()
            assert isinstance(module, nn.Module), type(module).__name__
            built.append(module)
        self.parts = nn.ModuleList(built)

    def reset_parameters(self) -> None:
        """Reset every prefix part that owns initialized state."""
        for part in self.parts:
            if isinstance(part, HasResetParameters):
                part.reset_parameters()

    @override
    def forward(self, batch_size: int, **kwargs: object) -> Tensor:
        """Concatenate every part's tokens along the sequence axis."""
        pieces = [part(batch_size, **kwargs) for part in self.parts]
        return torch.cat(pieces, dim=1)


class ComposedSparsePrefix(nn.Module):
    """Build CoSE memory vectors and place them in a padded model prefix."""

    class Config(Fig["ComposedSparsePrefix"]):
        """Composition, sparse residual, prefix length, and compute dtype."""

        channels_out: int = -1
        """Task-vector width; inherited from the model."""

        num_tokens: int = 16
        """Prefix tokens; the task vector occupies the first token."""

        forward_dtype: torch.dtype = torch.bfloat16
        """Dtype used before prefix padding; the model owner scales the sequence."""

        composition: TaskComposerConfig = field(default_factory=CategorySlotFiLM.Config)
        """Injectable compositional task-memory behavior."""

        residual: SparsePuzzleEmbedding.Config = field(
            default_factory=lambda: SparsePuzzleEmbedding.Config(
                channels_in=-1,
                channels_out=32,
                num_tokens=1,
                batch_size=384,
                embed_scale=1.0,
                dtype=torch.bfloat16,
                dtype_scale=torch.bfloat16,
            ),
        )
        """Sparse instance table; semantic task count is configured separately."""

        residual_projection: WeightedProjectionConfig = field(
            default_factory=lambda: Linear.Config(channels_in=-1, bias=False),
        )
        """Injectable projection from the sparse lookup boundary to task width."""

        residual_gate: ResidualGateConfig | None = field(
            default_factory=SigmoidResidualGate.Config,
        )
        """Optional sigmoid gate; ``None`` adds the residual ungated."""

        @property
        def num_prefix_tokens(self) -> int:
            """Tokens emitted by this prefix."""
            return self.num_tokens

        @override
        def finalize(self) -> Self:
            if self.composition.channels_out == -1:
                self.composition.channels_out = self.channels_out
            lookup_width = self.residual.num_tokens * self.residual.channels_token
            if self.residual_projection.channels_in == -1:
                self.residual_projection.channels_in = lookup_width
            if self.residual_projection.channels_out == -1:
                self.residual_projection.channels_out = self.channels_out
            if (
                isinstance(self.residual_gate, ChannelsOut)
                and self.residual_gate.channels_out == -1
            ):
                self.residual_gate.channels_out = self.channels_out
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.channels_out <= 0:
            raise ValueError("ComposedSparsePrefix requires positive channels_out.")
        if config.num_tokens < 1:
            raise ValueError("num_tokens must be positive.")
        self.channels_out = config.channels_out
        self.num_tokens = config.num_tokens
        self.forward_dtype = config.forward_dtype
        self.composition = config.composition.make()
        self.residual_gate = (
            None if config.residual_gate is None else config.residual_gate.make()
        )
        self.residual = config.residual.make()
        projection = config.residual_projection.make()
        if not has_weight(projection):
            raise TypeError("residual_projection must expose a weight tensor.")
        self.residual_projection = projection

    def reset_parameters(self) -> None:
        """Reset each injectable child that owns initialization state."""
        self.composition.reset_parameters()
        if self.residual_gate is not None:
            self.residual_gate.reset_parameters()
        self.residual.reset_parameters()
        self.residual_projection.reset_parameters()

    @override
    def forward(self, batch_size: int, **kwargs: object) -> Tensor:
        """Return an unscaled, padded task prefix for a complete batch.

        Args:
          batch_size: Number of puzzle rows; training must fill the sparse buffer.
          **kwargs: Must include ``category_indices:[B]`` semantic category IDs,
            ``augmentation_indices:[B]`` augmentation IDs, ``slot_permutation``
            with shape ``[B, num_slots]``, and ``puzzle_identifiers:[B]`` sparse
            instance-row IDs.
            Semantic task IDs select shared composition rows; instance IDs select
            rows in the separately sized sparse residual table.

        Returns:
          prefix: Unscaled ``[B, num_tokens, channels_out]`` output. The task
            vector occupies token 0; remaining tokens are zeros. The model owner
            applies its hidden-width scale once after concatenating the sequence.

        """
        category_indices = _tensor_arg(kwargs, name="category_indices")
        augmentation_indices = _tensor_arg(kwargs, name="augmentation_indices")
        slot_permutation = _tensor_arg(kwargs, name="slot_permutation")
        puzzle_identifiers = _tensor_arg(kwargs, name="puzzle_identifiers")
        composed = self.composition(
            category_indices=category_indices,
            augmentation_indices=augmentation_indices,
            slot_permutation=slot_permutation,
        )
        residual = self.residual(
            batch_size,
            puzzle_identifiers=puzzle_identifiers,
        ).flatten(start_dim=1)
        residual = residual.to(self.residual_projection.weight.dtype)
        residual = self.residual_projection(residual).to(composed.dtype)
        if self.residual_gate is not None:
            residual = residual * self.residual_gate(composed)
        composed = composed + residual
        prefix = composed.to(self.forward_dtype).unsqueeze(1)
        if self.num_tokens > 1:
            prefix = functional.pad(prefix, (0, 0, 0, self.num_tokens - 1))
        return prefix


def _tensor_arg(kwargs: dict[str, object], *, name: str) -> Tensor:
    """Read a required tensor-valued prefix keyword."""
    value = kwargs.get(name)
    if not isinstance(value, Tensor):
        raise TypeError(f"ComposedSparsePrefix requires tensor kwarg {name!r}.")
    return value
