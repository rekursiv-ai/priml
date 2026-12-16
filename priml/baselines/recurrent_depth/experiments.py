"""Geiping et al.'s recurrent-depth model (Huginn), reproduced from its released code.

``exp000`` is seal-rg/recurrent-pretraining's paper run at commit
1ea7220ec7eb42d13e89db0663df254d0bcdc28e: the ``nebel-raven-3.5b`` shape of
``recpre/model_registry.py`` trained as ``launch_configs/frontier_nebel_512_nodes.yaml``
sets. It is never edited. ``scripts/recpre_parity.py`` proves its data, model,
evaluation, and training steps equal to their code's, bit for bit, at small
widths on the CPU.

The ladder:

- ``exp000``: their run, reproduced. 4,096 ranks of one 4,096-token row
  each; it cannot run on one host.
- ``exp001``: exp000 at their ``debug-recurrent`` widths and depths, a rung
  one GPU trains.

Their validation scores the first ``eval_iters`` batches of each rank's
validation shard at every depth of ``partial_depth_eval`` and at the mean
recurrence; ``val_loss`` is the last, the mean depth.

Prepare the data once, then launch::

    uv --quiet run --frozen python -m priml.baselines.recurrent_depth.scripts.prepare_data
    uv --quiet run --frozen python -m priml priml.baselines.recurrent_depth.experiments.exp001
"""

from __future__ import annotations

from dataclasses import field
from typing import Self, override

from configgle import Makes, PartialConfig
from torch.utils import checkpoint

import torch
import torch.distributed as dist

from priml.baselines.recurrent_depth.data import Huginn
from priml.baselines.recurrent_depth.train_step import RecurrentDepthTrainStep
from priml.runtime import SingleProcess
from priml.train.train_loop import TrainLoop


class RecurrentDepthLoop(TrainLoop):
    """A training loop that evaluates as their ``validate`` does."""

    class Config(
        Makes["RecurrentDepthLoop"],
        TrainLoop.Config[RecurrentDepthTrainStep.Config, Huginn.Config],
    ):
        """Their step, their data, and their validation depths."""

        step: RecurrentDepthTrainStep.Config = field(
            default_factory=RecurrentDepthTrainStep.Config,
        )
        """Model, ELLISAdam, clip, and the trapezoid."""

        dataset: Huginn.Config = field(default_factory=Huginn.Config)
        """The Huginn shards."""

        partial_depth_eval: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 64])
        """Depths scored besides the mean recurrence (``partial_depth_eval``)."""

        eval_iters: int = 1
        """Validation batches per depth, per rank (``eval_iters``)."""

        @override
        def finalize(self) -> Self:
            if self.step.pad_label == -1:
                self.step.pad_label = self.dataset.pad_id
            return super().finalize()

    def __init__(self, config: Config) -> None:
        self.partial_depth_eval = list(config.partial_depth_eval)
        self.eval_iters = config.eval_iters
        super().__init__(config)

    @override
    def eval(self) -> dict[str, object]:
        """Their ``validate``: each depth over the first ``eval_iters`` batches.

        Each depth iterates a fresh validation loader (one draw from torch's
        generator, as theirs) and stops after ``eval_iters`` batches; the
        float32 loss table is averaged over batches, then over ranks.

        Returns:
          metrics: ``val_loss_<d>`` and ``val_ppl_<d>`` per depth; ``val_loss``,
            ``val_ppl``, and ``total_loss`` at the mean depth.

        """
        step = self.step
        assert isinstance(step, RecurrentDepthTrainStep)
        assert isinstance(self.dataset, Huginn)
        depths = [*self.partial_depth_eval, step.model.mean_recurrence]
        losses = torch.zeros(self.eval_iters, len(depths), device=step.device)
        for column, depth in enumerate(depths):
            for row, batch in enumerate(self.dataset.eval_dataloader()):
                if row >= self.eval_iters:
                    break
                ready = step.preprocess_batch(dict(batch))
                media, label = ready["media"], ready["label"]
                assert isinstance(media, torch.Tensor)
                assert isinstance(label, torch.Tensor)
                losses[row, column] = step.validation_loss(media, label, depth=depth)
        means = losses.mean(dim=0)
        if dist.is_initialized():
            dist.all_reduce(means, op=dist.ReduceOp.AVG)
        metrics: dict[str, object] = {}
        for column, depth in enumerate(depths):
            metrics[f"val_loss_{depth}"] = means[column].item()
            metrics[f"val_ppl_{depth}"] = means[column].exp().item()
        metrics["val_loss"] = metrics["total_loss"] = means[-1].item()
        metrics["val_ppl"] = means[-1].exp().item()
        return metrics


def exp000() -> RecurrentDepthLoop.Config:
    """Huginn-0125's run: ``nebel-raven-3.5b`` trained as on 512 Frontier nodes.

    - Model: width 5,280, 55 heads of 96, MLP 17,920; blocks (2, 4, 2) in
      sandwich form; RMSNorm eps 1e-6; learned q/k biases; RoPE base 50,000;
      linear adapter; the Takase init (variance 2 / 5h, outputs over 2 x 132);
      embedding scaled by sqrt(h); head tied to the 65,536-row table.
    - Depth: Poisson-lognormal iterations around 32, the last 8 differentiated;
      each differentiated iteration recomputed in backward.
    - ELLISAdam at 4e-5, betas (0.9, 0.95), decay 4e-5 (none on norms and
      biases), update clipping, atan2, moments from the first gradient;
      gradient clip 1; the trapezoid: 4,096 steps up, flat, 4,096 down before
      step 238,418, which their 4e12-token budget sets and their run never
      reached; the first step's update skipped.
    - 4,096 ranks of one 4,096-token row (16.8M tokens per step), bfloat16
      autocast, TF32, ``torch.compile``; 47,683 steps, the 800B tokens the
      paper trained; validation every 128 steps, one batch per depth.

    Hypothesis:
      The port is bit-identical to their code in data, model, evaluation,
      and steps, so trained as theirs it reaches their reported scores.

    References:
      https://arxiv.org/abs/2502.05171
        Geiping, McLeish, et al. Scaling up Test-Time Compute with Latent
        Reasoning: A Recurrent Depth Approach. Table 1 (r=32): ARC-E 69.91,
        ARC-C 38.23, HellaSwag 65.21, MMLU 31.38, OBQA 38.80, PiQA 76.22,
        SciQ 93.50, WinoGrande 59.43; GSM8K CoT 34.80/42.08 (Table 2, with
        the system prompt).
      https://github.com/seal-rg/recurrent-pretraining
        Commit 1ea7220ec7eb42d13e89db0663df254d0bcdc28e.

    Results:
      Not run: 4,096 GPUs for 800B tokens. The authors report the scores in
      References.

    """
    cfg = RecurrentDepthLoop.Config()
    cfg.study_name = "recurrent_depth"
    cfg.experiment_name = "exp000"
    cfg.seed = 233
    cfg.model_torch_seed = torch.manual_seed

    runtime = cfg.runtime
    assert isinstance(runtime, SingleProcess.Config)
    runtime.float32_matmul_precision = "high"

    recompute = cfg.step.model.checkpoint = PartialConfig(checkpoint.checkpoint)
    recompute.use_reentrant = False
    recompute.preserve_rng_state = False
    recompute.determinism_check = "none"
    compile_ = cfg.step.compile = PartialConfig(torch.compile)
    compile_.fullgraph = False
    compile_.dynamic = False
    compile_.mode = "max-autotune-no-cudagraphs"
    cfg.step.dtype_autocast = torch.bfloat16

    cfg.max_steps = 47_683
    cfg.num_steps_eval = 128
    cfg.eval_every_epoch = False
    return cfg


def exp001() -> RecurrentDepthLoop.Config:
    """exp000 at their ``debug-recurrent`` widths and depths: a rung one GPU trains.

    One change, the model's size, field by field as ``debug-recurrent`` sets
    it: width 256, 16 heads of 16 with 8 key/value heads, MLP 256, blocks
    (1, 2, 1). Everything else is exp000's: the sandwich blocks, the Takase
    init, the depth sampler around 32, the vocabulary the data fixes, the
    optimizer, and the schedule. On one GPU the batch is one rank's row.

    Hypothesis:
      Their recipe trains an 18.5M-parameter recurrent model (16.8M of it
      the token table) stably on one GPU,
      and its validation loss falls as the evaluated depth grows.

    References:
      https://github.com/seal-rg/recurrent-pretraining
        ``recpre/model_registry.py``, ``debug-recurrent``.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp001"
    model = cfg.step.model
    model.channels_in = 256
    model.block.attn.num_heads = 16
    model.block.attn.num_heads_kv = 8
    model.block.ffn.channels_hidden = 256
    model.num_layers_prelude = 1
    model.num_layers_core = 2
    model.num_layers_coda = 1
    return cfg


def exp_smoke() -> RecurrentDepthLoop.Config:
    """exp000 at minimum size, for checking that the data is staged and the loop runs.

    Hypothesis:
      Three steps of a 12-wide model on the staged shards, then one
      validation at two shallow depths and the mean, exercise every path the
      full run takes: the stream, the sampler, the skipped first update, the
      clip, the trapezoid, and their validation.

    References:
      None.

    Results:
      Installation check only. Ran 2026-12-12 on the CPU (CUDA hidden) over
      the staged shards 0-1. Three steps, train losses 11.2468, 11.2935,
      11.2795, then validation: val_loss 11.2515 at depth 3, 11.2744 at 1,
      11.2612 at 2. 27 s in all. Not a measurement of the recipe.

    """
    cfg = exp000()
    cfg.experiment_name = "exp_smoke"
    model = cfg.step.model
    model.channels_in = 12
    model.block.attn.num_heads = 2
    model.block.attn.num_heads_kv = 2
    model.block.ffn.channels_hidden = 20
    model.sampler.mean_recurrence = 3
    model.sampler.mean_backprop_depth = 2
    cfg.step.compile = None
    cfg.partial_depth_eval = [1, 2]
    cfg.max_steps = 3
    cfg.checkpointer = None
    return cfg
