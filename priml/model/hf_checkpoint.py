"""A model as its Hugging Face checkpoint: what its weights are called, and the maps.

:class:`HfCheckpoint` is one class for every model. A model's config holds one as
``hf``, filled with that model's ``model_type``s and a table of its weights' names.
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

import math
import re

from configgle import Fig
from torch import Tensor, nn

import torch

from priml.model.linear import EnsembleLinear, Linear
from priml.model.state_dict import refuse_unread, take_tensor, text_prefix


if TYPE_CHECKING:
    from collections.abc import Mapping

    from priml.model.custom_types import DeepModelConfig


class HfTensor(NamedTuple):
    """One Hugging Face tensor, and the native weight it comes from."""

    name: str
    """The Hugging Face name."""

    natives: tuple[str, ...]
    """The native name; several, in order, for a ``stacked`` tensor."""

    rows: slice
    """The native weight's rows it holds."""

    shape: tuple[int, ...]
    """Its shape."""

    native_shape: tuple[int, ...]
    """The shape of its part of each native weight."""

    stacked: bool = False
    """Whether it stacks ``natives`` along a new first axis."""

    floating: bool = True
    """Whether it holds floats, or else integers."""

    shards: int = 1
    """Chunks of rows a checkpoint's files split it into."""

    def read(self, state: Mapping[str, Tensor]) -> Tensor:
        """Return this tensor of a native state dict: a view, unless it is stacked."""
        if self.stacked:
            return torch.stack([state[native] for native in self.natives])
        rows = state[self.natives[0]][self.rows]
        return rows if self.native_shape == self.shape else rows.reshape(self.shape)

    def pieces(self, tensor: Tensor) -> list[tuple[str, Tensor]]:
        """Return this Hugging Face ``tensor`` as native names' rows, uncopied.

        Args:
          tensor: The tensor this describes.

        Returns:
          pieces: ``(native_name, rows)`` pairs, one per native weight.

        """
        parts = tensor.unbind() if self.stacked else (tensor,)
        return [
            (
                native,
                part
                if self.stacked or self.native_shape == self.shape
                else part.reshape(self.native_shape),
            )
            for native, part in zip(self.natives, parts, strict=True)
        ]

    def sharded(self) -> list[HfTensor]:
        """Split this tensor as a checkpoint's files do.

        Returns:
          tensors: Its chunks of rows, the last the shorter; itself where it has one.

        """
        if self.shards == 1:
            return [self]
        rows, *trailing = self.shape
        size = math.ceil(rows / self.shards)
        stem, _, leaf = self.name.rpartition(".")
        chunks: list[HfTensor] = []
        for index, start in enumerate(range(0, rows, size)):
            shape = (min(size, rows - start), *trailing)
            chunks.append(
                self._replace(
                    name=f"{stem}.shard_{index}.{leaf}",
                    rows=slice(start, start + shape[0]),
                    shape=shape,
                    native_shape=shape,
                    shards=1,
                ),
            )
        return chunks


@runtime_checkable
class TableShards(Protocol):
    """A module whose table a checkpoint's files split by rows."""

    table_shards: int


class HfCheckpoint:
    """Maps a model's weights to and from its Hugging Face checkpoint."""

    class Config(Fig["HfCheckpoint"]):
        model_types: list[str] = field(default_factory=list[str])
        """The ``model_type``s of the ``config.json``s the model reads."""

        weight_names: dict[str, str | list[str]] = field(
            default_factory=dict[str, str | list[str]],
        )
        """Every weight's Hugging Face name, by a regular expression its whole native
        name fits, both less their ``.weight`` or ``.bias``; the first that fits names
        it, its groups written ``\\1``. A weight packing several matrices
        (``Linear.output_sizes``) lists one name for each. Where two kinds of layer use
        one native name, the module holding the weight goes by its class:
        ``blocks\\.(\\d+)\\.GatedDeltaNet\\.proj_out``."""

        stacked: list[str] = field(default_factory=list[str])
        """Regular expressions found in the Hugging Face names of tensors that stack
        every native weight of their name along a new first axis: a mixture's experts."""

        sharded: list[str] = field(default_factory=list[str])
        """The same, for tables whose rows its files split into the ``table_shards``
        chunks the module holding them states."""

        prefix: str = "model."
        """What an exported checkpoint's weights start with, before the names above;
        ``lm_head`` has none. Any prefix loads."""

    def __init__(self, config: Config) -> None:
        self.weight_names = config.weight_names
        self.stacked = config.stacked
        self.sharded = config.sharded
        self.prefix = config.prefix

    def remap(
        self,
        state: Mapping[str, Tensor],
        config: DeepModelConfig,
        *,
        non_text: str = "reject",
    ) -> dict[str, Tensor]:
        """Map every text tensor, rejecting unexpected keys and malformed shapes.

        Args:
          state: A checkpoint's tensors, or an in-memory model's, by Hugging Face name.
          config: The native configuration.
          non_text: ``reject`` refuses any extra tensor; ``discard`` leaves
            :data:`~priml.model.state_dict.NON_TEXT` subtrees unread.

        Returns:
          mapped: Native tensors, preserving source dtype and device; one stored whole is
            the checkpoint's own, uncopied.

        Raises:
          ValueError: Missing, unexpected, or incorrectly shaped tensors.

        """
        prefix = text_prefix(state, prefixes=("model.language_model.", "model.", ""))
        tensors = self._tensors(config, prefix=prefix)
        state = _joined(state)
        remaining = set(state)
        parts: dict[str, list[Tensor]] = {}
        for tensor in tensors:
            value = take_tensor(
                state,
                remaining=remaining,
                name=tensor.name,
                shape=tensor.shape,
                floating=tensor.floating,
            )
            for native, part in tensor.pieces(value):
                parts.setdefault(native, []).append(part)
        mapped = {
            native: pieces[0] if len(pieces) == 1 else torch.cat(pieces)
            for native, pieces in parts.items()
        }
        # A head that holds no weight of its own borrows the embedding's.
        if config.proj_out is not None and "lm_head.weight" in remaining:
            _refuse_another_head(
                take_tensor(
                    state,
                    remaining=remaining,
                    name="lm_head.weight",
                    shape=tuple(mapped["proj_in.weight"].shape),
                ),
                embedding=mapped["proj_in.weight"],
            )
        refuse_unread(remaining, non_text=non_text)
        return mapped

    def plan(self, config: DeepModelConfig) -> list[HfTensor]:
        """Return where each checkpoint tensor comes from, in the backbone's order.

        A caller can read one native tensor at a time, as a weight sync building each on
        demand does, without holding the whole state.

        Args:
          config: The native configuration that built the module.

        Returns:
          plan: One :class:`HfTensor` per checkpoint tensor. A tied head has none.

        Raises:
          ValueError: The model holds a weight Hugging Face has no name for.

        """
        return [
            shard
            for tensor in self._tensors(config, prefix=self.prefix)
            for shard in tensor.sharded()
        ]

    def export(
        self,
        state: dict[str, Tensor],
        config: DeepModelConfig,
    ) -> dict[str, Tensor]:
        """Map every native tensor to its checkpoint name: the inverse of the remap.

        A tied head emits no ``lm_head.weight``: the native module stores the shared tensor
        once under the embedding, safetensors refuses a duplicate, and the config's
        ``tie_word_embeddings`` carries the sharing downstream.

        Args:
          state: Native tensors, keyed as the built module's ``state_dict``.
          config: The native configuration that built the module.

        Returns:
          mapped: Checkpoint tensors, preserving source dtype and device.

        Raises:
          ValueError: Missing, unexpected, or incorrectly shaped tensors.

        """
        expected = _native_module(config).state_dict()
        remaining = set(state)
        for name, template in expected.items():
            take_tensor(
                state,
                remaining=remaining,
                name=name,
                shape=tuple(template.shape),
                floating=template.is_floating_point(),
            )
        if remaining:
            raise ValueError(f"Unexpected native weights: {sorted(remaining)}.")
        return {tensor.name: tensor.read(state) for tensor in self.plan(config)}

    def _tensors(self, config: DeepModelConfig, *, prefix: str) -> list[HfTensor]:
        """Return every Hugging Face tensor of the model, each whole."""
        module = _native_module(config)
        tensors: dict[str, HfTensor] = {}
        for native, template in module.state_dict().items():
            stem = re.sub(r"\.(weight|bias)$", "", native)
            names = self._hf_names(module, stem)
            if not names:
                raise ValueError(
                    f"Hugging Face's {type(module).__name__} has no {native}.",
                )
            stacked = any(re.search(name, names[0]) for name in self.stacked)
            sharded = any(re.search(name, names[0]) for name in self.sharded)
            leaf = "" if stacked else native.removeprefix(stem)
            targets = [
                f"{name}{leaf}" if name == "lm_head" else f"{prefix}{name}{leaf}"
                for name in names
            ]
            shape = tuple(template.shape)
            whole = HfTensor(
                name=targets[0],
                natives=(native,),
                rows=slice(None),
                shape=shape,
                native_shape=shape,
                stacked=stacked,
                floating=template.is_floating_point(),
                shards=_shards(module, stem) if sharded else 1,
            )
            if stacked:
                before = tensors.get(targets[0])
                natives = (*(() if before is None else before.natives), native)
                tensors[targets[0]] = whole._replace(
                    natives=natives,
                    shape=(len(natives), *shape),
                )
            elif len(targets) == 1:
                tensors[targets[0]] = whole
            else:
                tensors |= {
                    tensor.name: tensor
                    for tensor in _split(whole, targets, module=module)
                }
        return list(tensors.values())

    def _hf_names(self, module: nn.Module, native: str) -> list[str]:
        """Return the Hugging Face names of a weight of ``module``; none for no entry."""
        path, _, leaf = native.rpartition(".")
        above = path.rpartition(".")[0]
        owner = module.get_submodule(path)
        natives = [native, *(f"{above}.{c.__name__}.{leaf}" for c in type(owner).mro())]
        for pattern, names in self.weight_names.items():
            for name in natives:
                if found := re.fullmatch(pattern, name):
                    return [
                        found.expand(hf)
                        for hf in ([names] if isinstance(names, str) else names)
                    ]
        return []


def _split(whole: HfTensor, targets: list[str], *, module: nn.Module) -> list[HfTensor]:
    """Return the matrices a packed layer's weight or bias holds, under ``targets``."""
    (native,) = whole.natives
    layer = module.get_submodule(native.rpartition(".")[0])
    if not isinstance(layer, Linear | EnsembleLinear):
        raise TypeError(f"{native} does not say what widths it packs.")
    # A weight's last axis is its input's; an ensemble holds its output in two.
    trailing = whole.native_shape[-1:] if native.endswith(".weight") else ()
    outputs = whole.native_shape[: len(whole.native_shape) - len(trailing)]
    per_row = math.prod(outputs[1:])
    split: list[HfTensor] = []
    start = 0
    for target, width in zip(targets, layer.output_sizes, strict=True):
        rows = width // per_row
        split.append(
            whole._replace(
                name=target,
                rows=slice(start, start + rows),
                shape=(width, *trailing),
                native_shape=(rows, *whole.native_shape[1:]),
            ),
        )
        start += rows
    return split


def _joined(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Return a checkpoint's tensors, each that its files split by rows whole."""
    joined = dict[str, Tensor]()
    chunks = dict[str, dict[int, Tensor]]()
    for name, tensor in state.items():
        table, _, index = name.removesuffix(".weight").partition(".shard_")
        if index:
            chunks.setdefault(f"{table}.weight", {})[int(index)] = tensor
        else:
            joined[name] = tensor
    for name, parts in chunks.items():
        joined[name] = torch.cat([parts[index] for index in sorted(parts)])
    return joined


def _shards(module: nn.Module, stem: str) -> int:
    """Return how many chunks the module holding ``stem`` states."""
    owner = module.get_submodule(stem.rpartition(".")[0])
    if not isinstance(owner, TableShards):
        raise TypeError(f"{stem}'s module does not say how many shards it has.")
    return owner.table_shards


def _native_module(config: DeepModelConfig) -> nn.Module:
    """Return the model on meta: its weights' names, shapes and packed widths."""
    with torch.device("meta"):
        module = config.make()
    if not isinstance(module, nn.Module):
        raise TypeError("A deep model config must build an nn.Module.")
    return module


def _refuse_another_head(head: Tensor, *, embedding: Tensor) -> None:
    """Raise unless a tied checkpoint's stored head is its embedding."""
    if head.dtype != embedding.dtype:
        raise ValueError("Tied lm_head.weight must match the embedding dtype.")
    if head.device != embedding.device:
        raise ValueError("Tied lm_head.weight must match the embedding device.")
    if not torch.equal(head, embedding):
        raise ValueError("Tied lm_head.weight differs from the embedding weight.")
