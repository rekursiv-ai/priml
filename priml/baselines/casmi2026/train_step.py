"""Native FPNet fine-tuning and the budgeted run around it."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING, cast, override

import inspect

from configgle import Fig, Makeable, Makes, PartialConfig
from torch import Tensor
from treekle import from_plain, to_plain

import torch

from priml.baselines.casmi2026.data import SpectrumData
from priml.baselines.casmi2026.model import FPNet, PeakAttention
from priml.custom_types import TakesClosure
from priml.loss.custom_types import LossOutput
from priml.loss.simple_loss import SimpleLoss
from priml.optimizers.composite import CompositeOptimizer
from priml.train.budget import BudgetedRun
from priml.train.checkpointer import Checkpointer, MultiCheckpointer
from priml.train.custom_types import CheckpointerProtocol
from priml.train.train_loop import TrainLoop
from priml.train.train_step import TrainStep


if TYPE_CHECKING:
    from priml.custom_types import CheckpointableProtocol
    from priml.train.custom_types import OptimizerProtocol, TrainStepOutput


class FingerprintLoss:
    """Score the fingerprint logits, the first model output, one value per spectrum."""

    class Config(Fig["FingerprintLoss"]):
        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=SimpleLoss.Config,
        )
        """Unreduced per-bit loss on the float32 fingerprint logits."""

    def __init__(self, config: Config) -> None:
        self.loss = config.loss.make()

    def __call__(
        self,
        prediction: tuple[Tensor, Tensor],
        **batch: object,
    ) -> LossOutput:
        """Average the per-bit loss within each spectrum.

        Args:
          prediction: Fingerprint logits, then the element predictions.
          **batch: The batch carrying the selected-bit target.

        Returns:
          result: The mean loss of each spectrum, under ``loss``.

        """
        return {"loss": self.loss(prediction[0].float(), **batch)["loss"].mean(-1)}


class FingerprintFineTune(TrainStep):
    """Fine-tune released FPNet weights with per-bit binary cross entropy."""

    class Config(Makes["FingerprintFineTune"], TrainStep.Config[FPNet.Config]):
        model: FPNet.Config = field(default_factory=FPNet.Config)
        """The source-compatible spectral transformer."""

        pretrained: Path | None = None
        """Released checkpoint to initialize; None trains a new model."""

        optimizer: Makeable[Callable[..., torch.optim.Optimizer]] = field(
            default_factory=lambda: PartialConfig(torch.optim.AdamW, lr=1e-5),
        )
        """New fine-tuning recipe; the public optimizer was not released."""

        loss: Makeable[Callable[..., LossOutput]] = field(
            default_factory=FingerprintLoss.Config,
        )
        """Per-spectrum binary cross entropy on the fingerprint logits."""

    def __init__(self, config: Config) -> None:
        # The source recipe backpropagates the batch mean in one update, which
        # TrainStep.train_on_output's sum-then-divide rounds differently.
        if config.accumulate_grad_batches != 1:
            raise ValueError("Fingerprint source recipe requires accumulation=1.")
        super().__init__(config)
        optimizers: list[OptimizerProtocol | torch.optim.Optimizer] = [self.optimizer]
        while optimizers:
            optimizer = optimizers.pop()
            if isinstance(optimizer, CompositeOptimizer):
                optimizers.extend(optimizer.optimizers)
            closure = inspect.signature(optimizer.step).parameters.get("closure")
            needs_closure = (
                isinstance(optimizer, TakesClosure) and optimizer.requires_closure
            )
            if needs_closure or (
                closure is not None
                and cast(object, closure.default) is inspect.Parameter.empty
            ):
                raise ValueError(
                    "Fingerprint mean-backward recipe does not support closure optimizers.",
                )
        if config.pretrained is not None:
            checkpoint = cast(
                dict[str, object],
                torch.load(config.pretrained, map_location="cpu", weights_only=True),
            )
            state = cast(dict[str, Tensor], checkpoint["model"])
            model = self.model
            assert isinstance(model, FPNet)
            model.load_released_state(state)

    @override
    def train_step(self, **preprocessed_batch: object) -> TrainStepOutput:
        output = from_plain(self(**preprocessed_batch), tuple[Tensor, Tensor])
        loss = self.loss(output, **preprocessed_batch)["loss"]
        loss.mean().backward()
        self.step()
        return {
            "loss": loss.detach(),
            "model": cast(Tensor, (output[0].detach(), output[1].detach())),
        }


class FpnetExport:
    """Publish the evaluated EMA weights with the geometry that rebuilds them.

    A checkpointer that writes only at the end of training and never resumes.
    """

    class Config(Fig["FpnetExport"]):
        """Declare the FPNet export; it has no tunables."""

    def __init__(self, config: Config) -> None:
        del config

    def maybe_save(self, target: CheckpointableProtocol, step: int) -> bool:
        """Write nothing mid-run: the export is the evaluated, finished model."""
        del target, step
        return False

    def save(self, target: CheckpointableProtocol, step: int) -> None:
        """Write ``fpnet.pt`` into the run directory.

        Args:
          target: The trained loop, whose step is a fingerprint fine-tune.
          step: Optimizer updates behind the weights.

        """
        loop = target
        assert isinstance(loop, TrainLoop)
        train_step = loop.step
        assert isinstance(train_step, FingerprintFineTune)
        model = train_step.config.model
        assert isinstance(model, FPNet.Config)
        assert isinstance(model.block.attn, PeakAttention.Config)
        with train_step.ema.apply_to(train_step.model):
            torch.save(
                {
                    "model": train_step.model.state_dict(),
                    "config": to_plain(model),
                    "step": step,
                    "nbits": model.channels_out,
                    "d": model.channels_hidden,
                    "layers": model.num_layers,
                    "heads": model.block.attn.attention.num_heads,
                    "note": "New training recipe; not public-best training parity.",
                },
                Path(loop.working_dir) / "fpnet.pt",
            )

    def on_eval(
        self,
        target: CheckpointableProtocol,
        step: int,
        metrics: Mapping[str, float],
    ) -> bool:
        """Write nothing on an eval: the end of training writes the export."""
        del target, step, metrics
        return False

    def load(
        self,
        target: CheckpointableProtocol,
        *,
        max_steps: float,
        guard: bool = True,
    ) -> bool:
        """Resume nothing: the export is not training state."""
        del target, max_steps, guard
        return False

    def available_steps(self) -> list[int]:
        """Return no steps: the export is not a checkpoint a run resumes from."""
        return []

    def close(self) -> None:
        """Release nothing: ``save`` finishes its write before returning."""


class CasmiTrainLoop(
    Makes["TrainLoop"],
    TrainLoop.Config[FingerprintFineTune.Config, SpectrumData.Config],
):
    """Narrow the native dataset and train-step slots for campaign forks."""

    step: FingerprintFineTune.Config = field(default_factory=FingerprintFineTune.Config)
    """Source-compatible FPNet with an explicitly new optimization recipe."""

    dataset: SpectrumData.Config = field(default_factory=SpectrumData.Config)
    """Official-identity-disjoint spectra from the prepared public CSR store."""

    checkpointer: Makeable[CheckpointerProtocol] | None = field(
        default_factory=lambda: MultiCheckpointer.Config(
            parts=[Checkpointer.Config(), FpnetExport.Config()],
        ),
    )
    """Resumable state on its cadence, and the evaluated weights at the end."""


class CasmiRun(Makes["BudgetedRun"], BudgetedRun.Config):
    """Narrow the budgeted run to the native loop and its FPNet export."""

    loop: TrainLoop.Config = field(default_factory=CasmiTrainLoop)
    """Native dataset, training, final metrics and fresh checkpoint policy."""


def casmi_loop(run: BudgetedRun.Config) -> CasmiTrainLoop:
    """Narrow a run's loop slot to the native dataset and fine-tune step."""
    assert isinstance(run.loop, CasmiTrainLoop)
    return run.loop
