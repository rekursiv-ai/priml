"""Nanochat's decoder with its blocks run in a configured pass order.

``NanoChatLM`` runs each block once, in order. Here a pass order names which
block each pass runs, so a stack of ``m`` blocks can run ``K`` passes:
``[0, 1, 2, 0, 1, 2]`` cycles three blocks twice. A repeated block shares its
weights and its residual-mix pair. With no order given the model is
``NanoChatLM`` exactly.

The model's own forward runs the passes: the stack holds the built blocks in
pass order (a repeat is the same module again), and the mix reads the weights
of the block a pass runs. A module that must know which pass runs -- one that
draws a mask once per pass, say -- implements :class:`PassAware`; the mix tells
it as each pass starts.

References:
    https://arxiv.org/abs/1807.03819
      Dehghani et al. Universal Transformers.
    https://arxiv.org/abs/2104.06022
      Takase & Kiyono. Lessons on Parameter Sharing across Layers in
      Transformers.

"""

from __future__ import annotations

from collections import Counter
from dataclasses import field
from typing import Protocol, Self, override, runtime_checkable

import functools

from configgle import Makes
from torch import Tensor, nn

import torch

from priml.baselines.nanochat.model import NanoChatLM
from priml.cost import Cost, cost
from priml.model.residual_mix import ResidualMix


@runtime_checkable
class PassAware(Protocol):
    """A module told which pass of a looped model is running."""

    def begin_pass(self, index: int, count: int) -> None:
        """Note that pass ``index`` of ``count`` starts."""
        ...


class BlockMix(ResidualMix):
    """``ResidualMix`` whose pass ``t`` applies the weights of the block it runs."""

    class Config(Makes["BlockMix"], ResidualMix.Config):
        """``ResidualMix``'s fields and the block each pass runs."""

        pass_blocks: list[int] = field(default_factory=list[int])
        """Block of each pass; empty reads pass ``t`` as block ``t``."""

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.pass_blocks = tuple(config.pass_blocks)
        self.listeners: list[PassAware] = []
        """Modules told each pass as it starts, set by the model that holds
        them; empty for a model without one."""

    @override
    def forward(
        self,
        x: Tensor,
        *,
        original: Tensor,
        layer: int,
        **kwargs: object,
    ) -> Tensor:
        """Mix pass ``layer``'s stream with the weights of the block it runs.

        The mix runs once per pass, before the pass's block, so it is where
        each listener learns which pass starts.

        Args:
          x: The running stream.
          original: The value the stream started from, same shape.
          layer: The pass.
          **kwargs: Open message bus, forwarded.

        Returns:
          mixed: ``running * x + original_weight * original`` for that block.

        """
        for listener in self.listeners:
            listener.begin_pass(layer, len(self.pass_blocks))
        block = self.pass_blocks[layer] if self.pass_blocks else layer
        return super().forward(x, original=original, layer=block, **kwargs)


class LoopedNanoChatLM(NanoChatLM):
    """``NanoChatLM`` whose blocks run in the order ``pass_blocks`` names."""

    class Config(Makes["LoopedNanoChatLM"], NanoChatLM.Config):
        """``NanoChatLM``'s fields and the pass order."""

        pass_blocks: list[int] | None = None
        """Which block each pass runs, in order; a repeated index reuses that
        block's weights and its residual-mix pair. None runs every block once,
        in order, as ``NanoChatLM`` does."""

        @property
        def passes(self) -> list[int]:
            """The pass order, with None read as each block once."""
            if self.pass_blocks is None:
                return list(range(self.num_layers))
            return list(self.pass_blocks)

        @override
        def finalize(self) -> Self:
            # The mix must read each pass's block weights; a plain
            # ResidualMix would read the pass index and run off its rows.
            if not isinstance(self.mix, BlockMix.Config):
                mix = BlockMix.Config()
                mix.update(self.mix)
                self.mix = mix
            self.mix.pass_blocks = self.passes
            return super().finalize()

        @override
        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Add, to one run of each block, the passes that run it again.

            A repeat runs a block and its mix again but owns no new weights.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every child.

            Returns:
              cost: Whole-invocation cost of this module.

            """
            run = functools.partial(
                cost,
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )
            total = super().cost(
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )
            assert isinstance(self.block, list)
            repeats = Counter(self.passes)
            for layer, block in enumerate(self.block):
                total += run(block).tile(repeats[layer] - 1, copies=0)
            again = len(self.passes) - self.num_layers
            if again:
                mix = self.mix.copy_tree()
                mix.num_layers = again
                total += run(mix).tile(1, copies=0)
            return total

    def __init__(self, config: Config) -> None:
        passes = config.passes
        if sorted(set(passes)) != list(range(config.num_layers)):
            raise ValueError(
                f"pass_blocks must run each of the {config.num_layers} blocks at "
                f"least once and name no other; got {config.pass_blocks}.",
            )
        if config.value_embedding_stride and config.pass_blocks is not None:
            # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
            raise ValueError(
                "a pass order with value embeddings is not supported: a value "
                "table is keyed by pass, not by block.",
            )
            # pragma: no mutate end
        super().__init__(config)
        built: list[nn.Module] = list(self.blocks)
        self.blocks = nn.ModuleList([built[block] for block in passes])
        mix = self.mix
        assert isinstance(mix, BlockMix)  # The Config's finalize made it one.
        mix.listeners = list(
            dict.fromkeys(m for m in self.modules() if isinstance(m, PassAware)),
        )
