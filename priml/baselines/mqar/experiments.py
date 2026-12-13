"""Zoology's MQAR attention runs, reproduced from its paper's Figure 2 config.

``exp000`` is HazyResearch/zoology's
``zoology/experiments/paper_configs/iclr24_zoology_figure2/configs.py`` run
``attention-seqlen256-dmodel512-lr0.0001-kv16`` at commit
1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb: attention at the sweep's largest
width, 512, the first rate of its grid, on its hardest trained length, 256
tokens holding 16 key-value pairs. It is never edited.
``scripts/zoology_parity.py`` proves its data, model, evaluation, and first
five updates equal to theirs, bit for bit, and a whole tiny run in lockstep.

Figure 2 reports, per width and length, the best of four rates, so the figure's
number at width 512 and length 256 is the best of exp000-exp003. exp004 and
exp005 run exp000's rate at the paper's two shorter lengths. Their config's
length 512 with 64 pairs is commented out and is not reproduced. The data
cache, wandb logging, and the run's GPU are theirs alone: generation here is
uncached (see ``data``), and nothing is logged to wandb.

Generate and train in one command; there is no data to prepare::

    uv --quiet run --frozen python -m priml priml.baselines.mqar.experiments.exp000
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Self, cast, override

import math

from configgle import Makes, PartialConfig

import numpy as np
import torch

from priml.baselines.mqar.data import Mqar, MqarSegment
from priml.baselines.mqar.model import Mha
from priml.baselines.mqar.train_step import MqarTrainStep
from priml.optimizers.lr_schedule import RecursiveCosine
from priml.runtime import SingleProcess
from priml.train.train_loop import TrainLoop


if TYPE_CHECKING:
    from collections.abc import Iterable

    from priml.baselines.mqar.data import Batch


class MqarLoop(TrainLoop):
    """Their ``fit``: test after every epoch, stop once accuracy clears a threshold."""

    class Config(
        Makes["MqarLoop"],
        TrainLoop.Config[MqarTrainStep.Config, Mqar.Config],
    ):
        """The step, the data, and their epoch budget and early stop."""

        step: MqarTrainStep.Config = field(default_factory=MqarTrainStep.Config)
        """Model, AdamW, and the per-epoch cosine."""

        dataset: Mqar.Config = field(default_factory=Mqar.Config)
        """Generated train and test segments."""

        max_epochs: float = 100
        """Passes over the training data (``max_epochs``); the cosine's horizon too."""

        num_steps_eval: float = 0
        """Never by update count: theirs tests after every epoch alone."""

        early_stopping_threshold: float = 0.99
        """Stop after an epoch whose test accuracy exceeds this
        (``early_stopping_threshold``); infinite never stops."""

        @override
        def finalize(self) -> Self:
            # ``CosineAnnealingLR(T_max=max_epochs)``: one count, two roles.
            schedule = self.step.lr_schedule
            if isinstance(schedule, RecursiveCosine.Config):
                schedule.T_max = int(self.max_epochs)
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.early_stopping_threshold = config.early_stopping_threshold
        self.stop = False  # pragma: no mutate[truthiness] -- Read only by truth.
        """Whether the last test cleared the threshold."""
        super().__init__(config)

    @override
    def eval(self) -> dict[str, object]:
        """Their ``test``: the batch-mean loss and the example-mean accuracy.

        The loss sums each batch's mean divided by the batch count, in
        float32, as ``test_loss += loss / len(test_dataloader)`` does. Each
        example's accuracy is the float64 mean of its scored positions; the
        test accuracy is their mean, summed as pandas sums a float64 column.

        Returns:
          metrics: ``loss``, ``accuracy``, and ``total_loss`` (the loss).

        """
        batches = list(cast("Iterable[Batch]", self.dataset.eval_dataloader()))
        loss = torch.zeros((), dtype=torch.float32)
        accuracies: list[float] = []
        for batch in batches:
            prepared = self.step.preprocess_batch(dict(batch))
            result = self.step.eval_loss(**prepared)
            loss = loss + result["loss"].reshape(()).cpu() / len(batches)
            accuracies += example_accuracies(
                result["model"].argmax(dim=-1).cpu(),
                batch["label"],
            )
        accuracy = mean_accuracy(accuracies)
        self.stop = accuracy > self.early_stopping_threshold
        return {"loss": loss.item(), "accuracy": accuracy, "total_loss": loss.item()}

    @override
    def _should_stop_early(self) -> bool:
        return self.stop

    @override
    def _on_epoch_boundary(self) -> None:
        super()._on_epoch_boundary()
        if not self.stop:
            return
        # The test that stopped the run is its last; no final one follows.
        self._terminal_epoch_evaluated = True
        # Their ``fit`` breaks before iterating the next epoch's loader, whose
        # ``iter`` draws a seed from torch's generator; the base would iterate
        # it at once. Inside the exhausted-loader handler (``train_iter`` is
        # None there), a StopIteration ends ``train`` before that draw.
        if self._training and self.train_iter is None:
            raise StopIteration


def example_accuracies(preds: torch.Tensor, label: torch.Tensor) -> list[float]:
    """Their ``compute_metrics``: each example's float64 mean over scored positions.

    Args:
      preds: Predicted ids, ``[B, T]``.
      label: Labels, ``[B, T]``; ``-100`` is not scored.

    Returns:
      accuracies: One value per example.

    """
    return [
        (preds[row] == label[row])[label[row] != -100].to(torch.float64).mean().item()
        for row in range(len(label))
    ]


def mean_accuracy(accuracies: list[float]) -> float:
    """Return pandas' ``Series.mean``: NumPy's pairwise float64 sum over the count."""
    return float(np.asarray(accuracies).sum() / len(accuracies))


def exp000() -> MqarLoop.Config:
    """Attention, width 512, rate 1e-4, on 256 tokens holding 16 pairs: Zoology's Figure 2.

    - Data: 100,000 training and 3,000 test examples, vocabulary 8,192, power
      law 0.01 over the query gaps, zeros between queries kept; batches of
      256, never shuffled; data seed 123.
    - Model: two blocks of softmax attention, one head, dropout 0.1 on the
      attention weights and on the first block's input, no state mixer,
      learned positions for 256 tokens, the head tied to the token table.
    - AdamW at 1e-4, weight decay 0.1, no clipping; a cosine stepped per
      epoch to 0 at epoch 64; at most 64 epochs, stopping after the first
      whose test accuracy exceeds 0.99. Seed 123, as ``torch.manual_seed``.

    Hypothesis:
      The port is bit-identical to Zoology's code in its data, model,
      evaluation, and updates, so it reaches the test accuracy their Figure 2
      reports for attention at width 512 and length 256.

    References:
      https://arxiv.org/abs/2312.04927
        Arora, Eyuboglu, et al. Zoology: measuring and improving recall in
        efficient language models. Figure 2.
      https://github.com/HazyResearch/zoology
        Commit 1ad20d193b6113cae1e8f3c655c300d7b4b3f4bb.

    Results:
      TBD.

    """
    cfg = MqarLoop.Config()
    cfg.study_name = "mqar"
    cfg.experiment_name = "exp000"
    cfg.seed = 123
    cfg.model_torch_seed = torch.manual_seed

    model = cfg.step.model
    model.channels_in = 512
    model.max_seq_len = 256
    mixer = model.block.mixer = Mha.Config()
    mixer.dropout = 0.1

    adamw = cfg.step.optimizer = PartialConfig(torch.optim.AdamW)
    adamw.lr = 1e-4
    adamw.weight_decay = 0.1

    train, test = MqarSegment.Config(), MqarSegment.Config()
    for segment in (train, test):
        segment.vocab_size = model.vocab_size
        segment.seq_len = model.max_seq_len
        segment.num_kv_pairs = 16
        segment.random_non_queries = False
    train.num_examples = 100_000
    test.num_examples = 3_000
    cfg.dataset.train = [train]
    cfg.dataset.test = [test]
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = 256

    cfg.max_epochs = 64
    return cfg


def exp001() -> MqarLoop.Config:
    """exp000 at the grid's second rate, about 4.6e-4.

    Hypothesis:
      Figure 2 takes the best of four rates; this is the second of
      ``np.logspace(-4, -2, 4)``.

    References:
      https://arxiv.org/abs/2312.04927

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp001"
    adamw = cfg.step.optimizer
    assert isinstance(adamw, PartialConfig)
    adamw.lr = np.logspace(-4, -2, 4).tolist()[1]
    return cfg


def exp002() -> MqarLoop.Config:
    """exp000 at the grid's third rate, about 2.2e-3.

    Hypothesis:
      Figure 2 takes the best of four rates; this is the third of
      ``np.logspace(-4, -2, 4)``.

    References:
      https://arxiv.org/abs/2312.04927

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp002"
    adamw = cfg.step.optimizer
    assert isinstance(adamw, PartialConfig)
    adamw.lr = np.logspace(-4, -2, 4).tolist()[2]
    return cfg


def exp003() -> MqarLoop.Config:
    """exp000 at the grid's last rate, 1e-2.

    Hypothesis:
      Figure 2 takes the best of four rates; this is the last of
      ``np.logspace(-4, -2, 4)``.

    References:
      https://arxiv.org/abs/2312.04927

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp003"
    adamw = cfg.step.optimizer
    assert isinstance(adamw, PartialConfig)
    adamw.lr = 1e-2
    return cfg


def exp004() -> MqarLoop.Config:
    """exp000 on the paper's 128 tokens holding 8 pairs, in batches of 512.

    Their config sets the batch by length (512 below 256 tokens) and the
    position table to the length, so the three move with the data as one
    change.

    Hypothesis:
      At half the length and half the pairs, attention recalls at least as
      well as at exp000's.

    References:
      https://arxiv.org/abs/2312.04927

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp004"
    cfg.step.model.max_seq_len = 128
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.seq_len = cfg.step.model.max_seq_len
        segment.num_kv_pairs = 8
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = 512
    return cfg


def exp005() -> MqarLoop.Config:
    """exp000 on the paper's 64 tokens holding 4 pairs, in batches of 512.

    Their config sets the batch by length (512 below 256 tokens) and the
    position table to the length, so the three move with the data as one
    change.

    Hypothesis:
      At a quarter of the length and of the pairs, attention recalls at least
      as well as at exp000's.

    References:
      https://arxiv.org/abs/2312.04927

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp005"
    cfg.step.model.max_seq_len = 64
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.seq_len = cfg.step.model.max_seq_len
        segment.num_kv_pairs = 4
    cfg.dataset.batch_size = cfg.dataset.eval_batch_size = 512
    return cfg


def exp_smoke() -> MqarLoop.Config:
    """exp000 at minimum size, for checking that the loop runs.

    Hypothesis:
      Two epochs on CPU of seven 8-token examples through a 6-wide model
      exercise every path the full run takes: generation, a short last
      batch, both epochs' tests, the cosine, and the threshold check.

    References:
      None.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp_smoke"
    model = cfg.step.model
    model.vocab_size = 20
    model.channels_in = 6
    model.max_seq_len = 8
    for segment in (*cfg.dataset.train, *cfg.dataset.test):
        segment.vocab_size = model.vocab_size
        segment.seq_len = model.max_seq_len
        segment.num_kv_pairs = 2
    cfg.dataset.train[0].num_examples = 7
    cfg.dataset.test[0].num_examples = 5
    cfg.dataset.batch_size = 4
    cfg.dataset.eval_batch_size = 3
    cfg.max_epochs = 2
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    cfg.checkpointer = None
    cfg.early_stopping_threshold = math.inf
    return cfg
