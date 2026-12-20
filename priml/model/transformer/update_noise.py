"""Noise on what a transformer block adds to the stream.

:class:`NoisyUpdateBlock` is :class:`~priml.model.transformer.block.TransformerBlock`
returning ``x + noise(block(x) - x)``: the noise acts on the block's whole
update (its attention and FFN sublayers together), never on the stream it
carries forward. The ``noise`` slot takes :class:`UpdateDropout` (each element,
the residual dropout of Vaswani et al. 2017), :class:`UpdateStochasticDepth`
(the whole update per sequence, Huang et al. 2016), or :class:`UpdateScale` (a
fixed step size, not noise).
"""

from __future__ import annotations

from dataclasses import field
from typing import Protocol, override

from configgle import Fig, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional

from priml.model.custom_types import stream
from priml.model.transformer.block import TransformerBlock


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

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        noise = config.noise.make()
        # Registered as a child so the block's train() and eval() reach it.
        assert isinstance(noise, nn.Module)
        self.noise: UpdateNoise = noise

    # The noise needs the whole update, so this block defers no skip.
    @override
    def _forward(
        self,
        x: Tensor,
        residual: Tensor | None,
        /,
        **kwargs: object,
    ) -> tuple[Tensor, dict[str, Tensor | None]]:
        x = x if residual is None else x + residual
        out = stream(super()._forward(x, None, **kwargs))
        return x + self.noise(out - x), {"residual": None}
