"""Utility modules: Dropout, Activation, Identity, Skip, LayerScale, TiedLinear."""

from __future__ import annotations

from dataclasses import KW_ONLY, field
from operator import attrgetter
from typing import Self, override

from configgle import Fig, LateBound, Makeable, Makes
from torch import Tensor, nn
from torch.nn import functional

import torch

from priml.math.custom_types import TensorFn
from priml.model.custom_types import (
    ChannelsIn,
    ChannelsOut,
    DepthIndex,
    HasDepthIndex,
    PreservesGrid,
    TensorModule,
    WeightedTensorModule,
    has_weight,
    infer_same_width,
    propagate_attr,
    validate_same_width,
)
from priml.model.init import InitFn, call_init
from priml.model.passthrough import (
    PassthroughAttribute,
    ReadPassthroughMixin,
    ReadWritePassthroughMixin,
)
from priml.model.swiglu import SwiGLU, silu


class Dropout(nn.Dropout):
    """Apply native elementwise dropout."""

    class Config(PreservesGrid, Fig["Dropout"], kw_only=False):
        channels_in: int = -1
        """Width entering dropout."""

        channels_out: int = -1
        """Width preserved by dropout."""

        _: KW_ONLY

        p: float = 0.5
        """Probability of zeroing each element during training."""

        inplace: bool = False
        """Update the input in place using the native Torch primitive."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        validate_same_width(config)
        super().__init__(p=config.p, inplace=config.inplace)

    def reset_parameters(self) -> None:
        """Retain the stateless dropout operation."""

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return super().forward(input)


class Dropout2d(Dropout):
    """Apply native channel dropout."""

    class Config(Makes["Dropout2d"], Dropout.Config):
        """Zero whole channels rather than single elements."""

    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return functional.dropout2d(input, self.p, self.training, self.inplace)


class Activation(nn.Module):
    """Apply an injected tensor function without changing its primitive."""

    class Config(PreservesGrid, Fig["Activation"], kw_only=False):
        channels_in: int = -1
        """Width entering the activation."""

        channels_out: int = -1
        """Width preserved by the activation."""

        _: KW_ONLY

        act: TensorFn = silu
        """Injected activation."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        validate_same_width(config)
        super().__init__()
        self.act = config.act

    def reset_parameters(self) -> None:
        """Retain the stateless activation."""

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        return self.act(x)


class Identity(nn.Identity):
    """Identity that returns only the first positional argument."""

    class Config(PreservesGrid, Fig["Identity"], kw_only=False):
        channels_in: int = -1
        """Input channel width."""

        channels_out: int = -1
        """Output channel width."""

        _: KW_ONLY

        @override
        def finalize(self) -> Self:
            """Fill and validate the preserved channel width."""
            infer_same_width(self)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        del config
        super().__init__()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""

    # Narrower than ``nn.Identity``'s on purpose: an extra positional is a bug.
    @override
    def forward(self, input: Tensor, **kwargs: object) -> Tensor:  # pyrefly: ignore[bad-override] -- Rejecting extra positionals is the contract ``test_identity`` pins.
        del kwargs
        return input


class Skip(ReadPassthroughMixin, nn.Module, passthrough="inner"):
    """Residual connection: output = x + inner(x, ...)."""

    class Config(ReadWritePassthroughMixin, Fig["Skip"], passthrough="inner"):
        inner: Makeable[TensorModule] | None = None
        """Submodule to wrap with a residual connection."""

        channels_in = PassthroughAttribute[int]()
        channels_out = PassthroughAttribute[int]()

    def __init__(self, config: Config) -> None:
        if config.inner is None:
            raise ValueError("Must specify `inner`.")
        # The inner module's own widths are its invariant, not this one's: a
        # residual add over mismatched widths raises from torch, naming both
        # sizes and the dimension they disagree on.
        super().__init__()
        self.inner = config.inner.make()

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.inner.reset_parameters()

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        return x + self.inner(x, **kwargs)


class LayerScale(nn.Module):
    """A sublayer whose output each channel scales by a learned factor.

    References:
      https://arxiv.org/abs/2103.17239
        Touvron et al. 2021, "Going Deeper with Image Transformers."

    """

    class Config(Fig["LayerScale"], kw_only=False):
        channels_in: int = -1
        """Residual width."""

        channels_out: int = -1
        """Output width; equals ``channels_in``."""

        _: KW_ONLY

        module: Makeable[TensorModule] = field(default_factory=SwiGLU.Config)
        """The sublayer."""

        init_scale: InitFn = nn.init.zeros_
        """Initializer of the factors; zero silences a fresh sublayer."""

        depth_index: DepthIndex = ()
        """Position in the stack, handed to the sublayer."""

        @override
        def finalize(self) -> Self:
            infer_same_width(self)
            for name, value, protocol in (
                ("channels_in", self.channels_in, ChannelsIn),
                ("channels_out", self.channels_in, ChannelsOut),
                ("depth_index", self.depth_index, HasDepthIndex),
            ):
                propagate_attr(self.module, name, value, protocol=protocol)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.module = config.module.make()
        self.scale = nn.Parameter(torch.empty(config.channels_in))
        self.init_scale = config.init_scale
        call_init(self.init_scale, self.scale)

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        self.module.reset_parameters()
        call_init(self.init_scale, self.scale)

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        return self.module(x, **kwargs) * self.scale


class TiedLinear(nn.Module, LateBound):
    """Linear map through another module's weight; owns no parameter.

    The weight is borrowed, so it appears once in the state dict and once to
    the optimizer. ``tied`` is a dotted path from the ROOT of the built tree
    (``LateBound``: configgle's outermost ``make`` hands the root over after
    everything is built), so the tie prints, may point at a module built
    later, and the enclosing module writes nothing.

    Integer input selects rows -- the one-hot matmul, done as a lookup -- so
    the same module serves as a head tied to an embedding (``transpose=True``,
    the table read as ``[hidden, vocab]``) or as an embedding tied to a head
    (``transpose=False``, the head's ``[vocab, hidden]`` weight read as a
    table).
    """

    class Config(Fig["TiedLinear"], kw_only=False):
        channels_in: int = -1
        """Input width; the borrowed weight's column count after transpose."""

        channels_out: int = -1
        """Output width; the borrowed weight's row count after transpose."""

        _: KW_ONLY

        tied: str = ""
        """Dotted path from the built tree's root to the weight's owner."""

        transpose: bool = True
        """Read the weight as ``weight.T``; the usual head-over-embedding tie."""

    def __init__(self, config: Config) -> None:
        if not config.tied:
            raise ValueError("TiedLinear requires `tied`, a path to a sibling.")
        super().__init__()
        self.tied = config.tied
        self.transpose = config.transpose
        self._source: WeightedTensorModule | None = None

    @override
    def bind(self, root: object) -> None:
        """Resolve ``tied`` against the built tree's root.

        Raises:
          ValueError: The path names nothing with a tensor ``weight``.

        """
        source: object = attrgetter(self.tied)(root)  # pyright: ignore[reportAny] -- runtime path resolution returns the configured module.
        if not has_weight(source):
            raise ValueError(f"tied={self.tied!r} must name a module with a weight.")
        # Not ``self._source = source``: nn.Module registers a Module value as
        # a child, which would duplicate the source's parameters under this
        # module's prefix.
        object.__setattr__(self, "_source", source)

    def reset_parameters(self) -> None:
        """Nothing owned; the source resets its own weight."""

    @property
    def weight(self) -> Tensor:
        """The borrowed weight in ``nn.Linear``'s ``[out, in]`` layout.

        A head tied to an embedding returns the table itself, so readers that
        take ``weight.T`` as the ``[in, out]`` projection treat both alike.

        Raises:
          AttributeError: No ``make()`` has bound the source yet, so there is
            no weight; ``has_weight`` reads this as absent.

        """
        if self._source is None:
            raise AttributeError(f"TiedLinear for {self.tied!r} is unbound.")
        return self._source.weight if self.transpose else self._source.weight.T

    @override
    def forward(self, x: Tensor, **kwargs: object) -> Tensor:
        del kwargs
        if self._source is None:
            raise RuntimeError(
                f"TiedLinear is unbound; a make() must build the root holding "
                f"{self.tied!r}.",
            )
        if x.dtype.is_floating_point:
            return x @ self.weight.T
        return functional.embedding(x, self.weight.T)
