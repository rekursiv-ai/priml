"""A transformer whose weights a Hugging Face checkpoint holds, under other names.

A model subclasses :class:`HfTransformer` and states, on its config, what differs
between checkpoints: the ``model_type``s it reads, how it reads their ``config.json``,
and a table of its weights' names. Loading, exporting and syncing are here, once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Literal, Self

from configgle import Makes

from priml import hub
from priml.model.attention.rope import RoPE
from priml.model.state_dict import HfName, checkpoint_model, remap_hf_state_dict
from priml.model.transformer.transformer import Transformer


if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from torch import Tensor

    import torch

    from priml.model.state_dict import HfTensor


class HfTransformer(Transformer):
    """A :class:`Transformer` that loads from and saves as a Hugging Face checkpoint."""

    class Config(Makes["HfTransformer"], Transformer.Config):
        """The stack, and how its checkpoints name it."""

        hf_types: ClassVar[tuple[str, ...]] = ()
        """The ``model_type``s of the ``config.json``s ``from_hf`` reads."""

        hf_names: ClassVar[tuple[HfName, ...]] = ()
        """Every weight's Hugging Face name; the first that matches a weight names it."""

        hf_prefix: ClassVar[str] = "model."
        """What a published checkpoint's text weights start with, the head aside."""

        @classmethod
        def from_hf(cls, config: Mapping[str, object]) -> Self:
            """Parse a checkpoint's ``config.json``.

            Args:
              config: The parsed file.

            Returns:
              result: The architecture.

            Raises:
              NotImplementedError: The model does not say how.

            """
            del config
            raise NotImplementedError(f"{cls.__qualname__} reads no config.json.")

        def joined_hf_state(self, state: Mapping[str, Tensor]) -> dict[str, Tensor]:
            """Return a checkpoint's tensors, each that it splits in files whole."""
            return dict(state)

        def split_hf_tensors(self, tensors: list[HfTensor]) -> list[HfTensor]:
            """Return ``tensors`` as a checkpoint's files split them."""
            return tensors

    @classmethod
    def load(
        cls,
        path_or_repo: Path | str,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        non_text: Literal["reject", "discard"] = "discard",
    ) -> Self:
        """Load a Hugging Face checkpoint's text model.

        Args:
          path_or_repo: Local directory with ``config.json`` and weight shards, or a
            Hugging Face repo id.
          device: Target device; None is the host.
          dtype: Target dtype; None takes the serialized embedding's.
          non_text: Refuse vision and MTP tensors, or leave them unread.

        Returns:
          model: The model, every text tensor loaded.

        """
        hf_config, state = hub.load_hf_checkpoint(path_or_repo)
        config = cls.Config.from_hf(hf_config)
        model = cls.from_checkpoint(config, state, non_text=non_text)
        if dtype is None:
            dtype = model.get_parameter("proj_in.weight").dtype
        return model.to(device=device, dtype=dtype)

    @classmethod
    def from_checkpoint(
        cls,
        config: Config,
        hf_state_dict: Mapping[str, Tensor],
        *,
        non_text: Literal["reject", "discard"] = "reject",
    ) -> Self:
        """Build ``config`` with a Hugging Face checkpoint's tensors as its weights.

        Args:
          config: The architecture, as ``Config.from_hf`` parses it and a caller
            edits it (a kernel, a compiler).
          hf_state_dict: The checkpoint's tensors, by Hugging Face name.
          non_text: Refuse vision and MTP tensors, or leave them unread.

        Returns:
          model: The model, its weights the checkpoint's own, on their device.

        """
        weights = remap_hf_state_dict(hf_state_dict, config, non_text=non_text)
        # RoPE's dtype marker is not in the checkpoint.
        model = checkpoint_model(config, weights, rebuilt=(RoPE,))
        assert isinstance(model, cls)
        return model
