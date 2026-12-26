"""Validate, rename and load mapped checkpoint tensors into a model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from configgle import Makeable
    from torch import Tensor, nn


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
