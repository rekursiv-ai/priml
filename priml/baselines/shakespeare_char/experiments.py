"""nanoGPT's shakespeare_char baseline, and sic2's exp889 on its infrastructure.

``exp000`` reproduces karpathy/nanoGPT's ``config/train_shakespeare_char.py``
(commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291) and is never edited: its
best validation loss is the number every fork is compared with. The README
reports 1.4697 on one A100. ``scripts/nanogpt_parity.py`` proves the model,
the batches, five updates, and the evaluation equal to the reference's, bit
for bit. ``exp001`` is sic2's exp730 as a diff against it, and ``exp002``
is sic2's exp889: exp001 with its restart.

Prepare the data once, then launch; seeds are overrides, each in its own run::

    uv --quiet run --frozen python -m priml.baselines.shakespeare_char.scripts.prepare_data
    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.experiments.exp000
    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.experiments.exp001 --override seed=1 --override experiment_name=exp001_seed1
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Self, cast, override

from configgle import Makes, PartialConfig

from priml.baselines.nanochat.model import NanoChatLM
from priml.baselines.shakespeare_char.data import ShakespeareChar, SplitEvalData
from priml.baselines.shakespeare_char.train_step import Cycles, NanoGptTrainStep
from priml.math.schedules import cosine, one_cycle
from priml.model.attention.value_gated_attention import (
    DropoutSdpaCausal,
    ValueGatedAttention,
)
from priml.runtime import SingleProcess
from priml.train.checkpointer import Checkpointer
from priml.train.train_loop import TrainLoop


if TYPE_CHECKING:
    import torch

    from priml.train.custom_types import TrainStepProtocol
else:
    from wrapt import lazy_import

    torch = lazy_import("torch")


class NanoGptLoop(TrainLoop):
    """A training loop that evaluates as nanoGPT's ``estimate_loss`` does."""

    class Config(
        Makes["NanoGptLoop"],
        TrainLoop.Config[NanoGptTrainStep.Config, ShakespeareChar.Config],
    ):
        """The nanoGPT step and the character data in place."""

        step: NanoGptTrainStep.Config = field(default_factory=NanoGptTrainStep.Config)
        """Model, optimizer, clip, and rate."""

        dataset: ShakespeareChar.Config = field(default_factory=ShakespeareChar.Config)
        """Tiny Shakespeare windows."""

        @override
        def finalize(self) -> Self:
            # The text decides the vocabulary and the window, and one seed drives
            # the batches as well as initialization and dropout, as the
            # reference's single ``torch.manual_seed`` does.
            self.dataset.vocab_size = self.step.model.vocab_size
            self.dataset.max_seq_len = self.step.model.max_seq_len
            if self.seed is not None:
                self.dataset.seed = self.seed
            return super().finalize()

    @override
    def eval(self) -> dict[str, object]:
        """Score both splits as ``estimate_loss`` does.

        Returns:
          metrics: See :func:`estimate_loss`.

        """
        # The dataset slot is typed by the base loop; this loop's datasets
        # score one split at a time.
        return estimate_loss(self.step, cast(SplitEvalData, self.dataset))


def estimate_loss(step: TrainStepProtocol, dataset: SplitEvalData) -> dict[str, object]:
    """Score both splits as ``train.py``'s ``estimate_loss`` does (lines 216-228).

    The training split's ``eval_iters`` batches, then the validation split's,
    each batch's loss read into a float32 vector whose mean is the split's
    loss.

    Args:
      step: Supplies ``eval_loss`` and ``preprocess_batch``.
      dataset: Draws each split's batches in turn.

    Returns:
      metrics: ``total_loss``, the validation loss the checkpointer ranks, and
        ``train_loss``.

    """
    out: dict[str, float] = {}
    for split in ("train", "val"):
        losses = torch.stack(
            [
                step.eval_loss(**step.preprocess_batch(dict(batch)))["loss"]
                .mean()
                .to("cpu", torch.float32)
                for batch in dataset.eval_dataloader(split)
            ],
        )
        out[split] = losses.mean().item()
    return {"total_loss": out["val"], "train_loss": out["train"]}


def exp000() -> NanoGptLoop.Config:
    """NanoGPT's baby GPT on shakespeare_char, as ``train_shakespeare_char.py`` sets it.

    - Six layers, six heads, width 384, context 256, dropout 0.2, no biases,
      the head tied to the token table; 10,745,088 weights (the reference
      prints 10.65M, which leaves out the position table).
    - AdamW at 1e-3, betas (0.9, 0.99), weight decay 0.1 on matrices only;
      clip 1.0; 100 warmup updates, then a cosine to 1e-4 at update 5000.
    - Batch 64, 5000 updates, bfloat16 autocast, TF32 matrix products,
      ``torch.compile``.
    - Evaluate every 250 updates as ``estimate_loss``: 200 training batches
      then 200 validation batches of 64, drawn from the generator training
      draws from; the reported number is the best validation loss
      (``best.json``).

    Hypothesis:
      The port is bit-identical to the reference in its model, batches,
      updates, and evaluation, so its best validation loss lands within seed
      spread of the reference's 1.4697.

    References:
      https://github.com/karpathy/nanoGPT
        Karpathy. nanoGPT, commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291;
        README: "the best validation loss is 1.4697".

    Results:
      Supported. Seeds 1-3 on the locked evaluation: best validation loss
      1.4705 (update 2000) / 1.4715 (1500) / 1.4684 (1750), mean 1.4701
      against the README's 1.4697; final 1.6986 / 1.7139 / 1.6949, mean
      1.7025. nanoGPT's own train.py on the same RTX 5090: 1.4647 best, 1.6952
      final (seeds 1-3; 1337 gives 1.4686, 1.6918). RTX 5090, 2026-12-10;
      each seed ran as
      ``python -m priml priml.baselines.shakespeare_char.experiments.exp000 --override seed=N --override experiment_name=exp000_seedN``
      (then named ``nanogpt``: runs under /opt/scratch/runs/nanogpt/exp000_seedN,
      logs /opt/scratch/runs/nanogpt_logs/exp000_seedN.log).

    """
    cfg = NanoGptLoop.Config()
    cfg.study_name = "shakespeare_char"
    cfg.experiment_name = "exp000"

    runtime = cfg.runtime
    assert isinstance(runtime, SingleProcess.Config)
    runtime.float32_matmul_precision = "high"

    cfg.max_steps = 5000
    cfg.num_steps_eval = 250
    cfg.eval_every_epoch = False

    checkpointer = cfg.checkpointer
    assert isinstance(checkpointer, Checkpointer.Config)
    checkpointer.best_metric = "total_loss"
    checkpointer.best_mode = "min"
    return cfg


def exp001() -> NanoGptLoop.Config:
    """exp000 trained as sic2's exp730: its network and recipe.

    sic2's exp730 (exp747-749 are its seeds) on nanoGPT's data, update, and
    evaluation.

    - Model: nanochat's decoder (``NanoChatLM``), 6 layers at width 104, 4
      heads of 26, every layer global, ReLU-squared MLP of 416, QK-norm,
      rotary positions, residual mix; attention-weight dropout 0.4 (no
      residual dropout); 792,284 weights.
    - One AdamW over every weight at 2e-3, betas (0.9, 0.999), decay 1.0.
    - 8000 updates, a cosine from 2e-3 to 0, no warmup.
    - exp000's execution: bfloat16 autocast, TF32, ``torch.compile``.

    Hypothesis:
      On nanoGPT's proven data, update, and evaluation, sic2's exp730 reaches
      about what sic2 measured for it, and well below exp000's recipe at this
      width (1.5524 best).

    References:
      None.

    Results:
      TBD.

    """
    cfg = exp000()
    cfg.experiment_name = "exp001"

    nanogpt = cfg.step.model
    model = cfg.step.model = NanoChatLM.Config()
    model.vocab_size = nanogpt.vocab_size
    model.max_seq_len = nanogpt.max_seq_len
    model.channels_in = 104
    model.num_layers = 6
    attention = model.template.attn
    assert isinstance(attention, ValueGatedAttention.Config)
    attention.channels_head = 26
    attention.window_pattern = "L"
    kernel = attention.kernel = DropoutSdpaCausal.Config()
    kernel.dropout = 0.4

    adamw = cfg.step.optimizer = PartialConfig(torch.optim.AdamW)
    adamw.lr = 2e-3
    adamw.betas = (0.9, 0.999)
    adamw.weight_decay = 1.0
    cfg.step.lr_schedule = PartialConfig(cosine)

    cfg.max_steps = cfg.step.train_budget_steps = 8000
    return cfg


def exp002() -> NanoGptLoop.Config:
    """exp001 restarted after its 8000 updates and trained 8000 more: sic2's exp889.

    sic2 ran exp889 in two stages: exp730 for 8000 updates, then from those
    weights with a fresh AdamW for 8000 more (exp890-892). Here that is one run
    of 16000 updates.

    - Updates 0-7999: exp001's cosine.
    - Update 8000: the optimizer forgets its moments and step count, as
      sic2's fresh AdamW started; then the rate rises along a half cosine
      from 0 to 2e-3 over 500 updates and falls along a cosine to 0 at 16000.
    - Unlike sic2, the data stream continues through the restart rather than
      replaying stage 1's batches.

    Hypothesis:
      The restart is one change of three inseparable parts: the budget, the
      second cycle, and the optimizer reset that starts it. sic2's exp889
      reaches about what sic2 measured for it: seed mean 1.3913 final, 1.3890
      best; the gain holds if both land within 0.006.

    References:
      None.

    Results:
      TBD. Superseded, eager float32 (before this recipe took exp000's
      execution): seeds 1-3 final 1.4016 / 1.3900 / 1.3867, mean 1.3928; best
      1.3987 / 1.3877 / 1.3818, mean 1.3894. These ran under the name
      ``exp001`` and study ``nanogpt``: logs
      /opt/scratch/runs/nanogpt_logs/exp001_seedN.log and
      exp001_seedN_rerun2/3.log.

    """
    cfg = exp001()
    cfg.experiment_name = "exp002"
    cycle = int(cfg.max_steps)
    cycles = cfg.step.lr_schedule = Cycles.Config()
    restart = PartialConfig(one_cycle)
    restart.warmup_fraction = 500 / cycle
    restart.initial = 0.0
    cycles.schedules = [PartialConfig(cosine), restart]
    cfg.step.reset_optimizer_at = [cycle]
    cfg.max_steps = cfg.step.train_budget_steps = 2 * cycle
    return cfg
