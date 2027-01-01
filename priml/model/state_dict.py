"""Validate, rename and load mapped checkpoint tensors into a model."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final, NamedTuple, Protocol, cast

import math
import re

from torch import Tensor, nn

import torch

from priml.model.custom_types import DeepModelConfig
from priml.model.linear import EnsembleLinear, Linear


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from configgle import Makeable


NON_TEXT: Final = (
    "model.visual.",
    "visual.",
    "mtp.",
    "model.mtp.",
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
)
"""Subtrees of a checkpoint outside its text model: vision and MTP."""


class HfName(NamedTuple):
    """What Hugging Face calls the weights whose native names match."""

    native: str
    """Regular expression a module's whole native name fits, its ``.weight`` or
    ``.bias`` left off: ``blocks\\.(\\d+)\\.norm1``."""

    hf: str | tuple[str, ...]
    """The Hugging Face name, the text prefix written ``{}`` and the expression's
    groups ``\\1``; several for a weight that packs several matrices
    (``Linear.output_sizes``), in order."""

    owner: type[nn.Module] = nn.Module
    """The class of module the weight's module is a child of, where two kinds of layer
    use one name."""

    stacked: bool = False
    """Whether Hugging Face stacks every weight of this name into one tensor, along a
    new first axis: a mixture's experts."""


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


class HfConfig(DeepModelConfig, Protocol):
    """A model's config that says what Hugging Face calls its weights."""

    hf_names: ClassVar[tuple[HfName, ...]]
    """Every weight's name there; the first entry that matches a weight names it."""

    hf_prefix: ClassVar[str]
    """What a published checkpoint's text weights start with, the head aside."""

    def joined_hf_state(self, state: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Return a checkpoint's tensors, each that it splits in files whole."""
        ...

    def split_hf_tensors(self, tensors: list[HfTensor]) -> list[HfTensor]:
        """Return ``tensors`` as a checkpoint's files split them."""
        ...


def validate_state_dict(
    state: Mapping[str, Tensor],
    *,
    expected: Mapping[str, Tensor],
) -> None:
    """Require complete matching names, shapes and dtypes before copying tensors.

    Checkpoint format decoding and name remapping belong to the caller. This
    validation never converts a dtype or changes either mapping or its tensors.

    Args:
      state: Complete mapped checkpoint state.
      expected: Destination model's complete state dictionary.

    Raises:
      ValueError: A tensor name, shape or dtype differs.

    """
    if state.keys() != expected.keys():
        raise ValueError(
            "Checkpoint tensor names differ: "
            f"missing={sorted(expected.keys() - state.keys())}; "
            f"unexpected={sorted(state.keys() - expected.keys())}.",
        )
    for name, value in state.items():
        destination = expected[name]
        if value.shape != destination.shape or value.dtype != destination.dtype:
            raise ValueError(f"Checkpoint tensor shape or dtype differs: {name}.")


def remap_state_dict(
    state: Mapping[str, Tensor],
    rename: Callable[[str], str],
) -> dict[str, Tensor]:
    """Rename every tensor of a checkpoint, refusing two names that land together.

    Args:
      state: Checkpoint state with its original names.
      rename: Maps an original name to its destination name.

    Returns:
      mapped: The same tensors under their destination names.

    Raises:
      ValueError: Two source names map to one destination name.

    """
    mapped: dict[str, Tensor] = {}
    for name, value in state.items():
        target = rename(name)
        if target in mapped:
            raise ValueError(f"Checkpoint names collide at {target}.")
        mapped[target] = value
    return mapped


def fuse_heads(
    state: Mapping[str, Tensor],
    *,
    layers: tuple[str, ...],
    fused: str,
    heads: int,
) -> dict[str, Tensor]:
    """Stack separate projections into one ``EnsembleLinear``, a member per head.

    Args:
      state: Checkpoint state.
      layers: Name components of the separate layers, in the order to stack them,
        e.g. ``("q_proj", "k_proj", "v_proj")``.
      fused: Name component that replaces them, e.g. ``"proj_qkv"``.
      heads: Heads in each separate layer.

    Returns:
      mapped: The state with each group's weights as ``[len(layers) * heads,
        channels_head, channels_in]`` and its biases as ``[len(layers) * heads,
        channels_head]``; every other tensor is unchanged.

    Raises:
      KeyError: A group lacks one of its layers.

    """
    mapped: dict[str, Tensor] = {}
    for name, value in state.items():
        parts = name.split(".")
        found = [layer for layer in layers if layer in parts]
        if not found:
            mapped[name] = value
        elif found[0] == layers[0]:
            index = parts.index(layers[0])
            prefix, suffix = parts[:index], parts[index + 1 :]
            mapped[".".join((*prefix, fused, *suffix))] = torch.cat(
                [
                    state[".".join((*prefix, layer, *suffix))].unflatten(0, (heads, -1))
                    for layer in layers
                ],
            )
    return mapped


def take_tensor(
    state: Mapping[str, Tensor],
    *,
    remaining: set[str],
    name: str,
    shape: tuple[int, ...],
    floating: bool = True,
) -> Tensor:
    """Read one tensor of a checkpoint, once, checked against what the model holds.

    Args:
      state: Checkpoint state.
      remaining: Names not read yet; ``name`` leaves it.
      name: The tensor.
      shape: The shape it must have.
      floating: Whether it must hold floats, or else integers.

    Returns:
      value: ``state[name]``.

    Raises:
      ValueError: It is missing, already read, or of another shape or kind.

    """
    if name not in remaining:
        raise ValueError(f"Missing checkpoint weight: {name}.")
    value = state[name]
    if tuple(value.shape) != shape:
        raise ValueError(f"{name} has shape {tuple(value.shape)}; expected {shape}.")
    if value.is_floating_point() != floating:
        kind = "unquantized floating-point" if floating else "integer"
        raise ValueError(f"{name} must be an {kind} tensor.")
    remaining.remove(name)
    return value


def text_prefix(state: Mapping[str, Tensor], *, prefixes: tuple[str, ...]) -> str:
    """Return the prefix of a checkpoint's text tensors, by where its embedding is.

    Args:
      state: Checkpoint state.
      prefixes: The prefixes it may have.

    Returns:
      prefix: The one it has.

    Raises:
      ValueError: None of them, or several, hold an embedding.

    """
    found = [prefix for prefix in prefixes if f"{prefix}embed_tokens.weight" in state]
    if len(found) != 1:
        raise ValueError("The checkpoint needs exactly one embed_tokens.weight.")
    return found[0]


def refuse_unread(remaining: set[str], *, non_text: str) -> None:
    """Refuse the tensors a weight map did not read.

    Args:
      remaining: Their names.
      non_text: ``reject`` refuses any; ``discard`` leaves :data:`NON_TEXT` unread.

    Raises:
      ValueError: ``non_text`` is neither, or a tensor it does not excuse remains.

    """
    if non_text not in ("reject", "discard"):
        raise ValueError(f"Unsupported non_text policy: {non_text!r}.")
    if non_text == "discard":
        remaining = {name for name in remaining if not name.startswith(NON_TEXT)}
    if remaining:
        raise ValueError(f"Unexpected checkpoint weights: {sorted(remaining)}.")


def checkpoint_model[ModuleT: nn.Module](
    config: Makeable[ModuleT],
    state: Mapping[str, Tensor],
    *,
    rebuilt: tuple[type[nn.Module], ...],
) -> ModuleT:
    """Build ``config`` on meta, then take ``state``'s tensors as its own.

    The checkpoint supplies every parameter, so no initializer runs only to be
    overwritten.

    Args:
      config: The model to build.
      state: Every tensor of the model's state dict, by native name.
      rebuilt: Module types holding state no checkpoint has; each is re-made
        empty on the host, where its own ``_apply`` rebuilds that state.

    Returns:
      model: The model, holding ``state``'s tensors uncopied on their devices.

    """
    with torch.device("meta"):
        model = config.make()
    for module in model.modules():
        if isinstance(module, rebuilt):
            module.to_empty(device="cpu")
    model.load_state_dict(state, assign=True)
    return model


def remap_hf_state_dict(
    state: Mapping[str, Tensor],
    config: HfConfig,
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
    tensors = _hf_tensors(config, prefix=prefix)
    state = config.joined_hf_state(state)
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


def export_hf_plan(config: HfConfig, *, prefix: str | None = None) -> list[HfTensor]:
    """Return where each checkpoint tensor comes from, in the backbone's order.

    A caller can read one native tensor at a time, as a weight sync building each on
    demand does, without holding the whole state.

    Args:
      config: The native configuration that built the module.
      prefix: What the text weights' names start with; None for the published
        checkpoint's.

    Returns:
      plan: One :class:`HfTensor` per checkpoint tensor. A tied head has none.

    Raises:
      ValueError: The model holds a weight Hugging Face has no name for.

    """
    prefix = config.hf_prefix if prefix is None else prefix
    return config.split_hf_tensors(_hf_tensors(config, prefix=prefix))


def export_hf_state_dict(
    state: dict[str, Tensor],
    config: HfConfig,
    *,
    prefix: str | None = None,
) -> dict[str, Tensor]:
    """Map every native tensor to its checkpoint name: the inverse of the remap.

    A tied head emits no ``lm_head.weight``: the native module stores the shared tensor
    once under the embedding, safetensors refuses a duplicate, and the config's
    ``tie_word_embeddings`` carries the sharing downstream.

    Args:
      state: Native tensors, keyed as the built module's ``state_dict``.
      config: The native configuration that built the module.
      prefix: As :func:`export_hf_plan` takes it.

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
    return {
        tensor.name: tensor.read(state)
        for tensor in export_hf_plan(config, prefix=prefix)
    }


def _hf_tensors(config: HfConfig, *, prefix: str) -> list[HfTensor]:
    """Return every Hugging Face tensor of the model, each whole."""
    module = _native_module(config)
    tensors: dict[str, HfTensor] = {}
    for native, template in module.state_dict().items():
        name = _matching(config.hf_names, module, native)
        stem = re.sub(r"\.(weight|bias)$", "", native)
        leaf = "" if name.stacked else native.removeprefix(stem)
        hfs = (name.hf,) if isinstance(name.hf, str) else name.hf
        found = cast(re.Match[str], re.fullmatch(name.native, stem))
        targets = [found.expand(hf).format(prefix) + leaf for hf in hfs]
        shape = tuple(template.shape)
        whole = HfTensor(
            name=targets[0],
            natives=(native,),
            rows=slice(None),
            shape=shape,
            native_shape=shape,
            stacked=name.stacked,
            floating=template.is_floating_point(),
        )
        if name.stacked:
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
                tensor.name: tensor for tensor in _split(whole, targets, module=module)
            }
    return list(tensors.values())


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


def _matching(names: tuple[HfName, ...], module: nn.Module, native: str) -> HfName:
    """Return the entry of ``names`` for a native weight."""
    stem = re.sub(r"\.(weight|bias)$", "", native)
    owner = module.get_submodule(stem.rpartition(".")[0])
    for name in names:
        if isinstance(owner, name.owner) and re.fullmatch(name.native, stem):
            return name
    raise ValueError(f"Hugging Face's {type(module).__name__} has no {native}.")


def _native_module(config: HfConfig) -> nn.Module:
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
