"""The CLRS update: summed output and hint losses, then clipped Adam.

A port of google-deepmind/clrs ``clrs/_src/baselines.py``'s
``BaselineModel._loss`` and ``_update_params`` at commit
67148904783a33e10183ec84de908c706031524f (Apache-2.0,
https://github.com/google-deepmind/clrs). Their optimizer,
``optax.chain(clip_by_global_norm(1.0), adam(1e-3))``, is the step's global
gradient-norm clip at 1 and ``torch.optim.Adam`` at ``1e-3``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import field, replace
from typing import TYPE_CHECKING, Final, cast, override

from configgle import Makeable, Makes, PartialConfig
from torch import Tensor

import torch

from priml.baselines.clrs.losses import ClrsLoss
from priml.baselines.clrs.model import Probe
from priml.baselines.clrs.net import ClrsNet, postprocess
from priml.baselines.clrs.probing import DataPoint
from priml.baselines.clrs.specs import Location
from priml.loss.custom_types import LossOutput
from priml.train.custom_types import GradientClipProtocol
from priml.train.grad_clip import GlobalNormClip
from priml.train.train_step import TrainStep


SINKHORN_OUTPUT_STEPS: Final = 50
"""Sinkhorn steps of a permutation output's prediction (``_predict``)."""


if TYPE_CHECKING:
    from priml.train.custom_types import TrainStepOutput


class ClrsTrainStep(TrainStep):
    """One CLRS update: the summed loss, its gradient, clipped Adam."""

    class Config(Makes["ClrsTrainStep"], TrainStep.Config[ClrsNet.Config]):
        """The network, eager, trained by Adam at ``1e-3``, gradients clipped at norm 1."""

        model: ClrsNet.Config = field(default_factory=ClrsNet.Config)
        """The network."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=lambda: PartialConfig(torch.optim.Adam, lr=1e-3),
        )
        """Adam at ``--learning_rate`` (optax's ``adam``)."""

        clip: Makeable[GradientClipProtocol] | None = field(
            default_factory=lambda: GlobalNormClip.Config(max_norm=1.0),
        )
        """Clips the global gradient norm at 1 (``--grad_clip_max_norm``)."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=ClrsLoss.Config,
        )
        """Every output's and every hint's loss, summed (``BaselineModel._loss``)."""

        compile: (
            Makeable[Callable[[Callable[..., object]], Callable[..., object]]] | None
        ) = None
        """Eager: the step count varies with every batch's hint length."""

    @override
    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        """Move every probe's tensor, and the lengths, to the step's device."""
        return {
            key: (
                tuple(
                    replace(p, data=p.data.to(self.device))
                    for p in cast(tuple[Probe, ...], value)
                )
                if isinstance(value, tuple)
                else cast(Tensor, value).to(self.device)
            )
            for key, value in batch.items()
        }

    @override
    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Forward with true first hints, the summed loss, backward, one update.

        Args:
          **preprocessed_batch: ``inputs``, ``hints``, ``lengths``, ``outputs``.

        Returns:
          result: The ``loss``, ``[1]``, as ``model`` too: a CLRS output is
            one tensor per probe, scored by :meth:`predict`, not by metrics.

        """
        loss, _ = self.loss_and_outputs(preprocessed_batch)
        loss.backward()
        self.step()
        result = loss.detach().reshape(1)
        return {"loss": result, "model": result}

    def predict(self, **preprocessed_batch: object) -> dict[str, DataPoint]:
        """Return hard output predictions, as ``BaselineModel.predict`` does.

        Evaluation mode feeds back the model's own soft hints from the second
        step; outputs are then argmaxed and thresholded, permutations after 50
        Sinkhorn steps.

        Args:
          **preprocessed_batch: ``inputs``, ``hints``, ``lengths``.

        Returns:
          predictions: Each output as a NumPy ``DataPoint``.

        """
        outputs, _ = cast(
            tuple[dict[str, Tensor], list[dict[str, Tensor]]],
            self.call_eval(
                preprocessed_batch["inputs"],
                preprocessed_batch["hints"],
                preprocessed_batch["lengths"],
                repred=True,
            ),
        )
        model = cast(ClrsNet, self.model)
        hard = postprocess(model.spec, outputs, steps=SINKHORN_OUTPUT_STEPS, hard=True)
        return {
            name: DataPoint(
                name=name,
                location=point.location,
                type_=point.type_,
                data=point.data.cpu().numpy(),
            )
            for name, point in hard.items()
        }

    def loss_and_outputs(
        self,
        batch: Mapping[str, object],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return ``_loss``: each output's loss, then each hint's, summed from 0.

        Args:
          batch: ``inputs``, ``hints``, ``lengths``, ``outputs``.

        Returns:
          loss: The float32 total.
          outputs: The output logits by name.

        """
        inputs = cast(tuple[Probe, ...], batch["inputs"])
        hints = cast(tuple[Probe, ...], batch["hints"])
        lengths = cast(Tensor, batch["lengths"])
        outputs, hint_preds = cast(
            tuple[dict[str, Tensor], list[dict[str, Tensor]]],
            self(
                inputs,
                hints,
                lengths,
                repred=False,  # pragma: no mutate[truthiness] -- Only its truth is read.
            ),
        )
        nb_nodes = next(
            p.data.shape[1]
            for p in inputs
            if p.location in (Location.NODE, Location.EDGE)
        )
        loss = self.loss(
            (outputs, hint_preds),
            hints=hints,
            lengths=lengths,
            outputs=cast(tuple[Probe, ...], batch["outputs"]),
            nb_nodes=nb_nodes,
        )["loss"]
        return loss, outputs
