"""Load and run a trained world model as its training loop scored it.

A score is comparable with the loop's own only under the loop's numerics: its
attention backend and its autocast. ``Sdpa`` runs the backend the loop ran on the
same device, FlashAttention 4 on CUDA, and on CUDA ``autocast`` enters the
experiment's ``dtype_autocast``, so evaluating a checkpoint reproduces what its
run logged; elsewhere the model scores in float32 on SDPA, as no experiment
trains there.
"""

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path

import torch

from priml.baselines.craftax.world_model.checkpoint import load_world_model
from priml.baselines.craftax.world_model.experiments import WorldModelLoop
from priml.baselines.craftax.world_model.model import WorldModel


def load_trained(
    experiment: str,
    checkpoint: Path,
    *,
    overrides: Sequence[str] = (),
    device: torch.device,
) -> tuple[WorldModel, WorldModelLoop.Config]:
    """Rebuild a trained world model on ``device``.

    Args:
      experiment: Dotted path of the ``WorldModelLoop`` experiment factory that
        trained it.
      checkpoint: A ``TrainLoop`` checkpoint, the model under ``step``/``model``.
      overrides: ``PATH=VALUE`` config overrides the run was launched with.
      device: Where the model scores.

    Returns:
      model: The model in eval mode, float32 on ``device``.
      config: The experiment's finalized config, overrides applied.

    """
    model, config = load_world_model(experiment, checkpoint, overrides=overrides)
    return model.to(device), config


def autocast(
    config: WorldModelLoop.Config,
    device: torch.device,
) -> AbstractContextManager[object]:
    """Return the experiment's training autocast on CUDA, else no autocast.

    Args:
      config: The experiment's config; its step names the autocast dtype.
      device: Where the model scores.

    Returns:
      context: ``torch.autocast`` of ``config.step.dtype_autocast`` on CUDA,
        or a null context elsewhere or when the experiment trains without one.

    """
    dtype = config.step.dtype_autocast
    if device.type != "cuda" or dtype is None:
        return nullcontext()
    return torch.autocast(
        device.type,
        dtype=dtype,
        cache_enabled=config.step.autocast_cache_enabled,
    )
