"""Noise on what a transformer block adds to the stream.

:class:`NoisyUpdateBlock` is :class:`~priml.model.transformer.block.TransformerBlock`
returning ``x + noise(block(x) - x)``: the noise acts on the block's whole
update (its attention and FFN sublayers together), never on the stream it
carries forward. The ``noise`` slot takes :class:`UpdateDropout` (each element,
the residual dropout of Vaswani et al. 2017), :class:`UpdateStochasticDepth`
(the whole update per sequence, Huang et al. 2016), or :class:`UpdateScale` (a
fixed step size, not noise). Each piece costs itself on the block's bus.
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Protocol, override

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional

from priml.cost import Cost, cost, elementwise_cost
from priml.model.special import dropout_cost
from priml.model.transformer.block import TransformerBlock


if TYPE_CHECKING:
    import torch


class UpdateNoise(Protocol):
    """Noise applied to a block's update, ``block(x) - x``."""

    def __call__(self, update: Tensor, /) -> Tensor:
        """Return the noised update, same shape."""
        ...


class UpdateDropout(nn.Module):
    """Dropout on each element of a block's update, in training only."""

    class Config(Fig["UpdateDropout"]):
        """The dropout rate."""

        dropout: float = 0.0
        """Fraction of update elements zeroed, in training only."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            channels: int,
            **kwargs: object,
        ) -> Cost:
            """Count one mask element per update element.

            Args:
              seq_len: Positions per example.
              batch_size: Examples per invocation.
              dtype: Activation dtype.
              channels: The update's width.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation training cost.

            """
            del kwargs
            elements = channels * seq_len * batch_size
            return dropout_cost(
                self.dropout,
                elements=elements,
                masks=elements,
                dtype=dtype,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.dropout = config.dropout

    @override
    def forward(self, update: Tensor) -> Tensor:
        """Return ``update`` with elements dropped and the rest scaled up."""
        return functional.dropout(update, self.dropout, training=self.training)


class UpdateStochasticDepth(nn.Module):
    """Drop a block's whole update per sequence, in training only.

    Each sequence keeps the update with probability ``1 - dropout``, scaled by
    ``1 / (1 - dropout)`` so its expectation is the update (Huang et al. 2016,
    arXiv:1603.09382; torchvision's ``stochastic_depth`` "row" mode).
    """

    class Config(Fig["UpdateStochasticDepth"]):
        """The drop probability."""

        dropout: float = 0.0
        """Chance a sequence skips the update, in training only."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            channels: int,
            **kwargs: object,
        ) -> Cost:
            """Count one mask element per sequence, visiting every update element.

            Args:
              seq_len: Positions per example.
              batch_size: Examples per invocation.
              dtype: Activation dtype.
              channels: The update's width.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation training cost.

            """
            del kwargs
            return dropout_cost(
                self.dropout,
                elements=channels * seq_len * batch_size,
                masks=batch_size,
                dtype=dtype,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.dropout = config.dropout

    @override
    def forward(self, update: Tensor) -> Tensor:
        """Return ``update`` zeroed for dropped sequences, scaled for kept ones."""
        if not self.training or self.dropout == 0.0:
            return update
        keep = update.new_empty((update.shape[0],) + (1,) * (update.ndim - 1))
        keep = keep.bernoulli_(1.0 - self.dropout) / (1.0 - self.dropout)
        return update * keep


class UpdateScale(nn.Module):
    """A fixed step size on a block's update, in training and evaluation alike.

    Not noise: a block called ``n`` times in a row with its update scaled by
    ``1 / n`` takes ``n`` short steps where one call takes a whole one.
    """

    class Config(Fig["UpdateScale"]):
        """The step size."""

        scale: float = 1.0
        """Multiplier on the update."""

        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            channels: int,
            **kwargs: object,
        ) -> Cost:
            """Count one product per update element, forward and backward.

            Args:
              seq_len: Positions per example.
              batch_size: Examples per invocation.
              dtype: Activation dtype.
              channels: The update's width.
              **kwargs: The open bus, unread.

            Returns:
              cost: Whole-invocation cost.

            """
            del kwargs
            rows = seq_len * batch_size
            return elementwise_cost(
                primal=rows * channels,
                adjoint=rows * channels,
                channels=channels,
                rows=rows,
                dtype=dtype,
            )

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.scale = config.scale

    @override
    def forward(self, update: Tensor) -> Tensor:
        """Return ``scale * update``."""
        return self.scale * update


class NoisyUpdateBlock(TransformerBlock):
    """:class:`TransformerBlock` returning ``x + noise(block(x) - x)``."""

    class Config(Makes["NoisyUpdateBlock"], TransformerBlock.Config):
        """``TransformerBlock``'s fields and the noise on its update."""

        noise: Makeable[UpdateNoise] = field(default_factory=UpdateDropout.Config)
        """Noise on the update; the default, dropout 0, is the plain block."""

        @override
        def cost(
            self,
            *,
            seq_len: int,
            batch_size: int,
            dtype: torch.dtype | None,
            **kwargs: object,
        ) -> Cost:
            """Add the update's subtraction, its noise, and its addition to the block's.

            Args:
              seq_len: Tokens per sequence.
              batch_size: Sequences per step.
              dtype: Activation dtype; ``None`` is torch's default.
              **kwargs: The open bus, forwarded to every child.

            Returns:
              cost: Whole-invocation cost of this module.

            """
            rows = seq_len * batch_size
            width = self.channels_in
            difference_and_sum = elementwise_cost(
                primal=rows * 2 * width,
                adjoint=rows * 2 * width,
                channels=2 * width,
                rows=rows,
                inputs=2,
                dtype=dtype,
            )
            noise = cost(
                self.noise,
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                channels=width,
                **kwargs,
            )
            block = super().cost(
                seq_len=seq_len,
                batch_size=batch_size,
                dtype=dtype,
                **kwargs,
            )
            return block + difference_and_sum + noise

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        noise = config.noise.make()
        # Registered as a child so the block's train() and eval() reach it.
        assert isinstance(noise, nn.Module)
        self.noise: UpdateNoise = noise

    @override
    def _forward(self, x: Tensor, **kwargs: object) -> Tensor:
        return x + self.noise(super()._forward(x, **kwargs) - x)
