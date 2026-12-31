"""Validate, rename and load mapped checkpoint tensors into a model."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from torch import nn

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from configgle import Makeable
    from torch import Tensor

    from priml.model.custom_types import DeepModelConfig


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


def native_layout(config: DeepModelConfig) -> tuple[dict[str, Tensor], DeepModelConfig]:
    """Return what a weight map fills: every native tensor, and the finalized config.

    Args:
      config: The model; unchanged.

    Returns:
      expected: The state dict of the model built on meta.
      finalized: The config that built it.

    Raises:
      TypeError: ``config`` does not build a module.

    """
    with torch.device("meta"):
        module = config.make()
    if not isinstance(module, nn.Module):
        raise TypeError("A deep model config must build an nn.Module.")
    return module.state_dict(), config.copy_tree().finalize()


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
