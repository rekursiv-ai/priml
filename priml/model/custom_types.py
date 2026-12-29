"""Runtime-checkable Protocols for model channel attributes."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypeGuard,
    cast,
    runtime_checkable,
)
from typing_extensions import ParamSpec, TypeVar

from configgle import Makeable
from torch import Tensor, nn

import torch

from priml.model.passthrough import attribute_target


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

    from torch.utils.hooks import RemovableHandle


__all__ = [
    "AttentionKernel",
    "CachedAttention",
    "ChannelsHead",
    "ChannelsIn",
    "ChannelsInOut",
    "ChannelsInOutConfig",
    "ChannelsOut",
    "Compiler",
    "CoreFn",
    "CoreOutput",
    "DeepModelConfig",
    "DenseLinearProjection",
    "DepthIndex",
    "EmbeddingConfig",
    "ForwardOutput",
    "GroupSize",
    "HasAttention",
    "HasDepthIndex",
    "HasForward",
    "HasOutputGrid",
    "HasResetParameters",
    "HeadGeometry",
    "KeyValueStore",
    "LatentAttentionKernel",
    "LayerCache",
    "LinearProjection",
    "LookupTable",
    "MixFn",
    "MultiTensorModule",
    "NonspatialGrid",
    "NumHeads",
    "PreservesGrid",
    "RotaryFactors",
    "RotaryRotation",
    "ShardStyle",
    "Shardable",
    "TensorModule",
    "WeightedTensorModule",
    "chain",
    "flatten_depth_index",
    "handed_on",
    "has_weight",
    "infer_same_width",
    "is_cached_attention",
    "propagate_attr",
    "stream",
    "validate_same_width",
]


class CoreOutput(NamedTuple):
    """One application of a reasoning core."""

    logits: Tensor
    """``[B, S, V]`` token logits over the whole sequence."""

    halt: Tensor
    """``[B]`` halt logit read at the readout position."""

    z_slow: Tensor
    """``[B, S, C]`` updated slow latent."""

    z_fast: Tensor
    """``[B, S, C]`` updated fast latent."""


class ForwardOutput(NamedTuple):
    """One full forward: the final core output plus per-cycle intermediates."""

    logits: Tensor
    """``[B, grid_len, V]`` final logits, prefix tokens stripped."""

    halt: Tensor
    """``[B]`` final halt logit."""

    z_slow: Tensor
    """``[B, S, C]`` final slow latent, detached for carrying."""

    z_fast: Tensor
    """``[B, S, C]`` final fast latent, detached for carrying."""

    all_logits: tuple[Tensor, ...] = ()
    """Per-cycle logits when the caller asked for intermediates."""


class Compiler(Protocol):
    """Turn a function into a faster one with the same signature."""

    def __call__[FunctionT: Callable[..., object]](
        self,
        function: FunctionT,
        /,
    ) -> FunctionT:
        """Return the compiled ``function``."""
        ...


class CoreFn(Protocol):
    """One application of a reasoning core."""

    def __call__(
        self,
        input_emb: Tensor,
        z_slow: Tensor,
        z_fast: Tensor,
        cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> CoreOutput:
        """Apply to the input."""
        ...


class MixFn(Protocol):
    """One pass of the block stack over a latent state."""

    def __call__(self, z: Tensor, cos_sin: tuple[Tensor, Tensor] | None) -> Tensor:
        """Apply to the input."""
        ...


_Kwargs = ParamSpec("_Kwargs", default=...)
"""The open keyword bus a module accepts beyond its positional contract.

Defaults to ``...`` (gradual), so a bare ``TensorModule`` accepts every
module whose ``forward`` starts with the named tensors: ``nn.Module.__call__``
is generic over the subclass's ``forward``, and a fixed ``**kwargs: object``
rejects a kernel that names its own keywords (``window: int = -1``).
"""

_ModuleT_co = TypeVar(
    "_ModuleT_co",
    bound="MultiTensorModule",
    default="MultiTensorModule",
    covariant=True,
)
"""The module a width-configurable config builds; any tensor module by default."""

type DepthIndex = tuple[tuple[int, int], ...]
"""Global-to-local ``(index, count)`` pairs; empty means unspecified."""

ShardStyle = Literal["colwise", "rowwise", "vocab"]
"""Tensor-parallel shard style for a building-block config.

The styles themselves; a slot that may decline to shard spells that
``ShardStyle | None``, so absence reads where it is declared rather than being
folded into the name. ``get_args`` therefore yields exactly the real styles.
"""


class PreservesGrid:
    """Declare a shape-preserving configuration's spatial geometry."""

    __slots__ = ()

    def output_grid(self, input_grid: tuple[int, ...], /) -> tuple[int, ...]:
        """Preserve the supplied spatial extents."""
        return input_grid


class NonspatialGrid:
    """Declare an operation on feature vectors without spatial axes."""

    __slots__ = ()

    def output_grid(self, input_grid: tuple[int, ...], /) -> tuple[int, ...]:
        """Require a vector input with no spatial extents."""
        if input_grid:
            raise TypeError("This operation requires nonspatial feature vectors.")
        return ()


@runtime_checkable
class HasOutputGrid(Protocol):
    """Declares how a configured module transforms its spatial extents.

    Spatial transformations implement this contract so compositions can pass
    the executed grid to the next child without inspecting concrete types.
    """

    def output_grid(self, input_grid: tuple[int, ...], /) -> tuple[int, ...]:
        """Return the spatial extents produced from the supplied input grid."""
        ...


class HasForward[**P, R](Protocol):
    """Whatever ``forward`` accepts and returns, its ``__call__`` does too."""

    def forward(self, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run the module."""
        ...


@runtime_checkable
class HasResetParameters(Protocol):
    """Owns resettable parameters or buffers."""

    def reset_parameters(self) -> None:
        """Initialize every parameter in place."""
        ...


class TensorModule(HasResetParameters, Protocol[_Kwargs]):
    """A module that maps a Tensor to a Tensor.

    ``nn.Module.__call__`` is untyped, so a plain ``nn.Module`` annotation makes
    every call site ``Any``. This names the contract those call sites need.
    """

    def forward(
        self,
        x: Tensor,
        /,
        *args: _Kwargs.args,
        **kwargs: _Kwargs.kwargs,
    ) -> Tensor:
        """Apply to the input."""
        ...

    def __call__[**P, R](
        self: HasForward[P, R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Dispatch to ``forward``, exactly as ``nn.Module.__call__`` does."""
        ...


class MultiTensorModule(HasResetParameters, Protocol[_Kwargs]):
    """A module that maps a Tensor to a Tensor, or to a Tensor and messages.

    The messages update the keyword bus its container hands the next element,
    taking precedence over what the container was given. A transformer block
    sends its deferred ``residual`` this way; a chain's end adds it back with
    :func:`stream`. Every ``TensorModule`` is one, sending nothing.
    """

    def forward(
        self,
        x: Tensor,
        /,
        *args: _Kwargs.args,
        **kwargs: _Kwargs.kwargs,
    ) -> Tensor | tuple[Tensor, Mapping[str, object]]:
        """Apply to the input."""
        ...

    def __call__[**P, R](
        self: HasForward[P, R],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> R:
        """Dispatch to ``forward``, exactly as ``nn.Module.__call__`` does."""
        ...


def chain(
    modules: Iterable[nn.Module],
    x: Tensor,
    /,
    **kwargs: object,
) -> tuple[Tensor, Mapping[str, object]]:
    """Run ``modules`` in order, each handed the bus as the ones before it left it.

    Args:
      modules: ``MultiTensorModule`` s, each fed the one before's tensor.
      x: The first module's input.
      **kwargs: The bus.

    Returns:
      x: The last module's tensor.
      bus: ``kwargs`` updated by every module's messages, later ones winning.

    """
    bus: Mapping[str, object] = kwargs
    for module in modules:
        x, bus = handed_on(cast(MultiTensorModule, module)(x, **bus), bus)
    return x, bus


def handed_on(
    output: Tensor | tuple[Tensor, Mapping[str, object]],
    bus: Mapping[str, object],
    /,
) -> tuple[Tensor, Mapping[str, object]]:
    """Return a module's tensor and the bus it leaves for the next one.

    Args:
      output: What a ``MultiTensorModule`` returned.
      bus: The keyword bus it was handed.

    Returns:
      x: Its tensor.
      bus: ``bus`` updated by its messages, theirs winning; unchanged for a
        plain tensor.

    """
    if not isinstance(output, tuple):
        return output, bus
    x, messages = output
    updated = dict(bus)
    updated.update(messages)
    return x, updated


def stream(output: Tensor | tuple[Tensor, Mapping[str, object]], /) -> Tensor:
    """Return the stream a module's output stands for: its tensor plus any ``residual``.

    Args:
      output: What a ``MultiTensorModule`` returned, or the last element of a
        chain with the bus it built.

    Returns:
      stream: The tensor, plus the ``residual`` message when one is pending.

    """
    if not isinstance(output, tuple):
        return output
    x, messages = output
    residual = messages.get("residual")
    return x + residual if isinstance(residual, Tensor) else x


class WeightedTensorModule(TensorModule[_Kwargs], Protocol[_Kwargs]):
    """A tensor module exposing its ``weight``.

    Not ``runtime_checkable``: ``nn.Module`` stores parameters in ``_parameters``
    and resolves them via ``__getattr__``, so a data-member protocol check
    (``inspect.getattr_static``) misses every real weight and accepts a plain
    class attribute; use :func:`has_weight` at runtime.
    """

    weight: Tensor


class LinearProjection(Protocol):
    """A configurable linear projection with explicit parameter geometry."""

    depth_index: DepthIndex
    training: bool

    @property
    def weight(self) -> Tensor:
        """Projection weight, rank two or three for ensemble heads."""
        ...

    @property
    def bias(self) -> Tensor | None:
        """Optional projection bias."""
        ...

    @property
    def shard(self) -> ShardStyle | None:
        """Tensor-parallel shard style, if configured."""
        ...

    def __call__(self, x: Tensor, /, **kwargs: object) -> Tensor:
        """Apply the projection."""
        ...

    def reset_parameters(self) -> None:
        """Reset parameters in place."""
        ...

    def train(self, mode: bool = True) -> Self:
        """Set module training mode."""
        ...

    def eval(self) -> Self:
        """Set module evaluation mode."""
        ...

    def register_forward_hook(
        self,
        hook: Callable[..., object],
        *,
        prepend: bool = False,
        with_kwargs: bool = False,
        always_call: bool = False,
    ) -> RemovableHandle:
        """Register a forward hook."""
        ...


class DenseLinearProjection(LinearProjection, Protocol):
    """A linear projection with dense input/output feature attributes."""

    in_features: int
    out_features: int


@runtime_checkable
class RotaryFactors(Protocol):
    """Maps positions to the ``(cos, sin)`` factors a rotation applies.

    Not a :class:`TensorModule`: a rotary embedding returns a PAIR, and its
    consumer unpacks it. Naming the pair is what lets the slot hold a learned
    or NTK-scaled variant rather than pinning ``RoPE`` itself.

    Fill the slot with an ``nn.Module``: every consumer binds what it builds as
    a child attribute, so a plain object is left out of the module tree.
    """

    def __call__(self, positions: Tensor, /) -> tuple[Tensor, Tensor]:
        """Apply to the input."""
        ...


@runtime_checkable
class RotaryRotation(Protocol):
    """Optional rotary capability owning the arithmetic applied to its factors."""

    def rotate(
        self,
        q: Tensor,
        k: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Rotate queries and keys with the supplied factors."""
        ...


@runtime_checkable
class LayerCache(Protocol):
    """Per-layer decode state keyed by each layer's full ``depth_index``."""

    def __getitem__(self, key: DepthIndex, /) -> object:
        """Return the state for one layer."""
        ...

    def __contains__(self, key: object, /) -> bool:
        """Return whether state exists for a layer."""
        ...


@runtime_checkable
class KeyValueStore(Protocol):
    """One attention layer's key-value storage: dense rows, quantized rows, or pages."""

    def update(self, k: Tensor, v: Tensor, /) -> tuple[Tensor, Tensor]:
        """Store ``[..., H_kv, S, D]`` keys and values; return what the kernel reads."""
        ...


@runtime_checkable
class CachedAttention[CacheT](Protocol):
    """An attention sublayer that accepts and allocates its cache.

    Method-only on purpose: ``isinstance`` against a runtime-checkable Protocol
    resolves data members through ``inspect.getattr_static``, which never sees
    an ``nn.Module`` submodule (those surface only via ``Module.__getattr__``).
    A protocol naming ``attn`` as a member would therefore be False for every
    real block; read the attribute with a plain ``getattr`` instead.
    """

    def __call__(self, x: Tensor, /, *, cache: LayerCache, **kwargs: object) -> Tensor:
        """Apply the attention while reading and updating ``cache``."""
        ...

    def alloc_kv_cache(
        self,
        *,
        batch: int | tuple[int, ...],
        max_seq: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> CacheT:
        """Allocate an empty cache sized for this attention."""
        ...


@runtime_checkable
class AttentionKernel(Protocol[_Kwargs]):
    """Windowed causal attention over ``[..., S, num_heads, channels_head]``.

    The layout is the one every priml projection emits and the one a fused
    kernel wants, so a kernel needing SDPA's ``[..., num_heads, S, ...]`` transposes
    internally -- a stride view, not a copy. The window is an argument rather
    than a mask because a mask disqualifies every flash backend; a kernel that
    cannot express one builds the mask itself.

    Keyword arguments are an open message bus from the model boundary. Each
    layer consumes what it owns and forwards the remainder unchanged; the
    concrete kernel reads only the messages it understands. The protocol does
    not enumerate that open set because doing so would make every new modular
    consumer a change to this shared interface.
    """

    def __call__(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        *args: _Kwargs.args,
        **kwargs: _Kwargs.kwargs,
    ) -> Tensor:
        """Apply to the input."""
        ...


@runtime_checkable
class LatentAttentionKernel(Protocol[_Kwargs]):
    """Attends over a COMPRESSED kv latent rather than materialized K and V.

    A separate protocol from :class:`AttentionKernel` because the inputs differ
    in kind, not in spelling: there is no K or V to pass. What exists is the
    latent ``c_kv``, the head-shared rope key, and the projection that would
    expand them -- so a kernel may either fold that projection into the
    contraction (never forming K/V, which is what makes the cache ~25x
    smaller) or apply it and delegate to an ordinary
    :class:`AttentionKernel`.

    ``w_kr`` and ``w_uv`` arrive as per-head views rather than as the module
    that owns them: under tensor parallelism only this rank's head rows are
    valid, and slicing them in ONE place keeps that correctness argument out
    of every kernel.

    Args:
      q_nope: ``[..., S, num_heads, qk_nope]`` non-rotary query part.
      q_pe: ``[..., S, num_heads, qk_rope]`` rotary query part.
      c_kv: ``[..., T, kv_lora_rank]`` compressed kv latent, head-shared.
      k_pe: ``[..., T, qk_rope]`` rotary key, head-shared.
      w_kr: ``[num_heads, qk_nope, kv_lora_rank]`` latent-to-key projection.
      w_uv: ``[num_heads, v, kv_lora_rank]`` latent-to-value projection.
      **kwargs: Open message bus forwarded unchanged to the attention kernel.

    Returns:
      out: ``[..., S, num_heads, v]`` per-head attention output.

    """

    def __call__(
        self,
        q_nope: Tensor,
        q_pe: Tensor,
        c_kv: Tensor,
        k_pe: Tensor,
        *args: _Kwargs.args,
        **kwargs: _Kwargs.kwargs,
    ) -> Tensor:
        """Apply to the input."""
        ...


class LookupTable(WeightedTensorModule[_Kwargs], Protocol[_Kwargs]):
    """A table mapping integer ids to rows, whose rows are readable.

    Wider than :class:`TensorModule` in the two ways a wrapper needs: the
    weight, because an init the recipe states applies to the table itself, and
    ``to``, because holding a table at a narrower width is a move rather than a
    computation.
    """

    def to(self, *, dtype: torch.dtype) -> Self:
        """To."""
        ...


@runtime_checkable
class HasAttention(Makeable[nn.Module], Protocol):
    """A module config exposing residual-stream attention as ``attn``.

    ``Makeable`` already says it builds a module; this adds the one thing a
    STACK needs beyond that -- the attention, to push what follows from DEPTH
    (how far back this layer attends, whether a table feeds its gate) and to
    size the tensors the attention heads consume.

    Declared as a shape rather than as a block CLASS, so a wrapper or a
    replacement qualifies by exposing an attention instead of by inheriting.
    Builds a bare ``nn.Module``, not a :class:`TensorModule`: the stack holds
    its blocks in a ``ModuleList`` and resets only those that are
    :class:`HasResetParameters`, so a block without ``reset_parameters`` is a valid
    layer here.
    """

    attn: Makeable[TensorModule]
    """The attention sublayer; the stack narrows it to the one it requires."""


@runtime_checkable
class NumHeads(Protocol):
    """Has a uniform attention-head count."""

    num_heads: int


@runtime_checkable
class ChannelsHead(Protocol):
    """Has a uniform per-head channel width."""

    channels_head: int


class HeadGeometry(NumHeads, ChannelsHead, Protocol):
    """Declares both the head count and the per-head width.

    A wrapper or stack reads its attention slot through this type:
    ``cast(HeadGeometry, self.attn).num_heads``. The read is a plain
    attribute access, so an attention declaring neither raises
    ``AttributeError`` naming it rather than being sized to a guess.
    """


class EmbeddingConfig(Makeable[TensorModule], Protocol):
    """A lookup-table config that says which width its table is held at.

    What a stack holding SIBLING tables reads beyond ``Makeable``: it narrows
    them as this one is narrowed, and asks the config rather than guessing
    from its class. ``None`` is torch's default width.
    """

    dtype: torch.dtype | None


@runtime_checkable
class HasDepthIndex(Protocol):
    """Carries global-to-local positions within nested module stacks."""

    depth_index: DepthIndex


@runtime_checkable
class ChannelsIn(Protocol):
    """Has a channels_in attribute."""

    channels_in: int


@runtime_checkable
class ChannelsOut(Protocol):
    """Has a channels_out attribute."""

    channels_out: int


@runtime_checkable
class ChannelsInOut(ChannelsIn, ChannelsOut, Protocol):
    """Has both channels_in and channels_out attributes."""


@runtime_checkable
class ChannelsInOutConfig(Makeable[_ModuleT_co], ChannelsInOut, Protocol[_ModuleT_co]):
    """A config with input/output widths that builds a tensor module."""


@runtime_checkable
class GroupSize(Protocol):
    """Has a width of the channel groups it works on."""

    group_size: int


class DeepModelConfig(ChannelsInOutConfig, Protocol):
    """A buildable deep model exposing its projections and block stack."""

    num_layers: int
    proj_in: Makeable[TensorModule] | None
    block: ChannelsInOutConfig | list[ChannelsInOutConfig]
    proj_out: Makeable[TensorModule] | None


@runtime_checkable
class Shardable(Protocol):
    """A building-block config that declares a tensor-parallel shard style."""

    shard: ShardStyle | None


def has_weight(module: object) -> TypeGuard[WeightedTensorModule]:
    """Check tensor weights, including parameters registered through nn.Module.

    Runtime protocol checks use static lookup, missing registered parameters.

    Args:
      module: Candidate to check for a weight attribute; any object qualifies
        because the tie path is resolved by name at runtime.

    Returns:
      guard: True if module has a weight attribute that is a Tensor.

    """
    return isinstance(getattr(module, "weight", None), Tensor)


def flatten_depth_index(depth_index: DepthIndex) -> int:
    """Flatten a hierarchical depth index using global-to-local mixed radix.

    Args:
      depth_index: Global-to-local ``(index, count)`` pairs. Empty means the
        position is unspecified.

    Returns:
      index: Zero-based flattened index, or ``-1`` when unspecified.

    Raises:
      ValueError: A count is non-positive or an index is outside its level.

    """
    flattened: int = -1
    for level, pair in enumerate(depth_index):
        index: int = pair[0]
        count: int = pair[1]
        if count < 1 or index < 0 or index >= count:
            raise ValueError(
                f"depth_index level {level} must satisfy 0 <= index < count; "
                f"got ({index}, {count}).",
            )
        flattened = index if flattened == -1 else flattened * count + index
    return flattened


# ``isinstance`` against a generic Protocol leaves ``CacheT`` unsolved, so
# every downstream cache is Unknown; this guard names the erased parameter.
def is_cached_attention(module: object) -> TypeGuard[CachedAttention[object]]:
    """Check for cache allocation plus the cache-aware call."""
    return isinstance(module, CachedAttention)


def propagate_attr(
    config: object,
    name: str,
    value: object,
    *,
    protocol: type | None = None,
) -> None:
    """Propagate a parent value to a child config attribute.

    Used by composite-module configs to push shared dimensions down to
    their child configs during ``finalize``. Participation is decided by
    ``protocol``: a child that implements it MUST have the attribute, so a
    MISSING one (a typo, a misdeclared field) raises rather than silently
    producing a child built with a default sentinel dimension. A child that
    does not implement ``protocol`` legitimately opts out and is skipped.

    A participating attribute is assigned normally. Transparent Config wrappers
    participate according to the target receiving that attribute's writes.

    Args:
      config: Child config to mutate.
      name: Attribute name to set.
      value: Value to assign.
      protocol: Runtime-checkable Protocol gating participation. ``None``
        means every child participates (best-effort attributes such as
        ``depth`` that no Protocol governs); absence then skips silently.

    Raises:
      AttributeError: ``config`` implements ``protocol`` yet has no such
        attribute at all -- a typo or a misdeclared field.

    """
    if protocol is not None and not isinstance(
        attribute_target(config, name),
        protocol,
    ):
        return
    if not hasattr(config, name):
        if protocol is None:
            return
        raise AttributeError(
            f"{type(config).__name__} satisfies {protocol.__name__} but has "
            f"no attribute {name!r}; cannot propagate value {value!r}.",
        )
    setattr(config, name, value)


def infer_same_width(config: ChannelsInOut) -> None:
    """Fill a width-preserving layer's missing width; both set and unequal raises.

    A norm, a residual block, an attention writing back into its own stream --
    none widens or narrows, so a parent may push either width down and
    ``finalize`` fills the other. Raised at finalize so the ``pprint`` of the
    offending tree names both values.

    Args:
      config: A config declaring ``channels_in`` and ``channels_out`` with ``-1``
        sentinels.

    Raises:
      ValueError: Both widths are set and differ.

    """
    if config.channels_in == -1:
        config.channels_in = config.channels_out
    if config.channels_out == -1:
        config.channels_out = config.channels_in
    if config.channels_in != config.channels_out:
        raise ValueError(
            f"channels_in={config.channels_in} must equal "
            f"channels_out={config.channels_out}.",
        )


def validate_same_width(config: ChannelsInOut) -> None:
    """Reject unequal explicit widths when constructing a preserving module.

    Args:
      config: The finalized configuration, or a directly supplied constructor
        configuration whose unused output width may still be unspecified.

    Raises:
      ValueError: Both widths are explicit and differ.

    """
    if (
        -1 not in (config.channels_in, config.channels_out)
        and config.channels_in != config.channels_out
    ):
        raise ValueError(
            f"channels_in={config.channels_in} must equal "
            f"channels_out={config.channels_out}.",
        )
