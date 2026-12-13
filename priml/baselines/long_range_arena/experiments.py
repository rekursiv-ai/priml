"""Long Range Arena's ListOps, reproduced from its Transformer config.

``exp000`` is google-research/long-range-arena
``lra_benchmarks/listops/configs/transformer_base.py`` at commit
cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8, run as its ``listops/train.py`` runs
it, and is never edited. The paper reports 36.37% test accuracy for this
Transformer on ListOps (Tay et al. 2021, Table 1; the repository README's
leaderboard). ``scripts/lra_parity.py`` proves the data and the metric counts
equal to theirs bit for bit, and compares the rate, the forward and the
updates, from their initial weights and dropout masks, with their code run
eagerly.

Their authors' released data (``lra_release.gz``) is no longer downloadable,
so the data is regenerated with their generator (``scripts/prepare_data.py``).

Train, then score the final weights on the test split, as their
``--test_only`` run does::

    uv --quiet run --frozen python -m priml.baselines.long_range_arena.scripts.prepare_data
    uv --quiet run --frozen python -m priml priml.baselines.long_range_arena.experiments.exp000
    uv --quiet run --frozen python -m priml priml.baselines.long_range_arena.experiments.eval000
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Self, override

from configgle import Makes, PartialConfig

from priml.baselines.long_range_arena.data import ListOps
from priml.baselines.long_range_arena.train_step import ListOpsTrainStep, Metrics
from priml.runtime import SingleProcess
from priml.train.train_loop import TrainLoop


if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")


class ListOpsLoop(TrainLoop):
    """A training loop that evaluates as their ``run_eval`` does."""

    class Config(
        Makes["ListOpsLoop"],
        TrainLoop.Config[ListOpsTrainStep.Config, ListOps.Config],
    ):
        """The step and the ListOps splits."""

        step: ListOpsTrainStep.Config = field(default_factory=ListOpsTrainStep.Config)
        """Model, Adam, and the rate."""

        dataset: ListOps.Config = field(default_factory=ListOps.Config)
        """ListOps' three splits."""

        @override
        def finalize(self) -> Self:
            # Their encoder sizes the model's table and their max_length its
            # positions: one value, two roles each.
            self.step.model.vocab_size = len(self.dataset.vocab) + 2
            self.dataset.max_length = self.step.model.max_seq_len
            return super().finalize()

    @override
    def eval(self) -> dict[str, object]:
        """Score validation, and in an ``eval_only`` run the test split too.

        Their training run scores validation (``eval_ds``); their
        ``--test_only`` run restores the final weights and scores the test
        split. Each split's metrics are ``run_eval``'s: every batch's summed
        loss, correct count and one-hot count, summed over the split, then
        loss and accuracy divided by the count; perplexity ``exp(loss)``
        clipped at 1e4.

        Returns:
          metrics: ``<split>_loss``, ``<split>_accuracy``, ``<split>_perplexity``
            for each split scored, and ``total_loss``, the validation loss.

        """
        data, step = self.dataset, self.step
        assert isinstance(data, ListOps)
        assert isinstance(step, ListOpsTrainStep)
        results: dict[str, object] = {}
        for split in ("val", "test") if self.eval_only else ("val",):
            summed = [
                step.eval_metrics(**step.preprocess_batch(dict(batch)))[1]
                for batch in data.eval_dataloader(split)
            ]
            for key, value in summarize(summed).items():
                results[f"{split}_{key}"] = value
        results["total_loss"] = results["val_loss"]
        return results


def summarize(batches: Sequence[Metrics]) -> dict[str, float]:
    """Return ``run_eval``'s summary of per-batch sums.

    Args:
      batches: Each batch's ``loss``, ``accuracy`` and ``denominator`` sums.

    Returns:
      summary: ``loss`` and ``accuracy`` over the split's one-hot count, and
        ``perplexity``.

    """
    denominator = torch.stack([b["denominator"].cpu() for b in batches]).sum()
    loss = torch.stack([b["loss"].cpu() for b in batches]).sum() / denominator
    correct = torch.stack([b["accuracy"].cpu() for b in batches]).sum()
    accuracy = correct / denominator
    perplexity = torch.clamp(torch.exp(loss), max=1.0e4)
    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "perplexity": float(perplexity),
    }


def exp000() -> ListOpsLoop.Config:
    """Their ListOps Transformer: ``transformer_base.py`` over ``base_listops_config``.

    - Data: their generator's 96,000 / 2,000 / 2,000 equations of 500-2,000
      tokens, depth up to 10, up to 10 operands; ids cut and padded to 2,000;
      batches of 32; buffer shuffles of 10,000 then 1,024, reshuffled each pass.
    - Model: a ``CLS`` token, sinusoidal positions, 4 pre-norm blocks of width
      512, 8 heads of 64, MLP 1,024 with tanh-GELU, dropout 0.1 on the
      embeddings, each update, the MLP and the attention weights; a final norm;
      a ReLU MLP of 1,024 on ``CLS`` to 10 logits.
    - Their Adam (Flax's, with decay: ``torch.optim.AdamW``'s formula) at
      0.05, betas (0.9, 0.98), eps 1e-9, decay 0.1 on every weight; the rate ``0.05 * min(1, step / 1000) / sqrt(max(step, 1000))``;
      no clipping; 5,000 updates.
    - Validation every 50 updates (theirs after updates 51, 101, ...; ours
      after 50, 100, ...: the evaluation draws nothing, so training is
      unchanged).

    Hypothesis:
      The port matches their data bit for bit and their recipe in every
      formula, so its test accuracy lands within seed spread of the paper's
      36.37%.

    References:
      https://arxiv.org/abs/2011.04006
        Tay, Dehghani, et al. Long Range Arena: a benchmark for efficient
        Transformers. Table 1, Transformer, ListOps 36.37.
      https://github.com/google-research/long-range-arena
        Commit cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8.

    Results:
      TBD.

    """
    cfg = ListOpsLoop.Config()
    cfg.study_name = "long_range_arena"
    cfg.experiment_name = "exp000"

    adam = cfg.step.optimizer = PartialConfig(torch.optim.AdamW)
    adam.lr = 0.05
    adam.betas = (0.9, 0.98)
    adam.eps = 1e-9
    adam.weight_decay = 0.1

    cfg.max_steps = cfg.step.train_budget_steps = 5000
    cfg.num_steps_eval = 50
    cfg.eval_every_epoch = False
    return cfg


def exp_smoke() -> ListOpsLoop.Config:
    """exp000 at minimum size, for checking that the data is prepared and the loop runs.

    Hypothesis:
      Six updates of a 4-wide, 2-layer model on CPU over 8-id examples
      exercise every path the full run takes: shuffled passes, padding, the
      warmup, evaluation and its summary.

    References:
      None.

    Results:
      Installation check only, not a result. Ran 2026-12-12 on CPU over the
      prepared data: six updates, validation after updates 3 and 6, exit 0.

    """
    cfg = exp000()
    cfg.experiment_name = "exp_smoke"
    model = cfg.step.model
    model.max_seq_len = 8
    model.channels_in = 4
    model.heads = 2
    model.channels_head = 5
    model.channels_hidden = 7
    model.num_layers = 2
    cfg.dataset.batch_size = 3
    cfg.max_steps = cfg.step.train_budget_steps = 6
    cfg.num_steps_eval = 3
    runtime = cfg.runtime = SingleProcess.Config()
    runtime.device = "cpu"
    cfg.checkpointer = None
    return cfg


def eval000() -> ListOpsLoop.Config:
    """exp000's final weights scored on validation and test, as their ``--test_only`` run.

    It keeps exp000's name, so its checkpointer resumes exp000's latest
    checkpoint (the one saved at the end of training) and evaluates once.

    Hypothesis:
      None: an evaluation of exp000, not an experiment.

    References:
      https://github.com/google-research/long-range-arena
        ``lra_benchmarks/listops/train.py --test_only``.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.eval_only = True
    return cfg
