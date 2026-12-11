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
from typing import TYPE_CHECKING, Protocol, Self, cast, override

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
    from torch import Tensor

    import torch

    from priml.train.custom_types import TrainStepOutput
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
        """Score both splits as ``estimate_loss`` does; an ``eval_only`` run adds the test slice.

        A training run never scores the test slice, so neither its checkpoint
        ranking nor anything read off its log can be picked on it. Relaunching
        a finished run with ``eval_only`` restores its final weights and
        scores the slice once.

        Returns:
          metrics: See :func:`estimate_loss`; with ``eval_only``, also
            ``test_loss`` (:func:`score_test_split`).

        """
        # The dataset slot is typed by the base loop; this loop's datasets
        # score one split at a time.
        dataset = cast(SplitEvalData, self.dataset)
        metrics = estimate_loss(self.step, dataset)
        if self.eval_only:
            metrics["test_loss"] = score_test_split(self.step, dataset)
        return metrics


class LossStep(Protocol):
    """What scoring needs of a train step: batch preparation and the eval loss."""

    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        """Prepare a batch for the model (move it to the device, say)."""
        ...

    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return the batch's mean ``loss`` in eval mode."""
        ...


def estimate_loss(step: LossStep, dataset: SplitEvalData) -> dict[str, object]:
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
        losses = [
            step.eval_loss(**step.preprocess_batch(dict(batch)))["loss"].item()
            for batch in dataset.eval_dataloader(split)
        ]
        # train.py reads each ``loss.item()`` into ``torch.zeros(eval_iters)``:
        # a float32 vector on the CPU, whatever device the model is on.
        vector = torch.tensor(losses, dtype=torch.float32, device="cpu")
        out[split] = vector.mean().item()
    return {"total_loss": out["val"], "train_loss": out["train"]}


def score_test_split(step: LossStep, dataset: SplitEvalData) -> float:
    """Score the test split: the mean loss over its windows, each counted once.

    Args:
      step: Supplies ``eval_loss`` and ``preprocess_batch``.
      dataset: Serves the test split's fixed windows.

    Returns:
      loss: Each batch's mean loss weighted by its windows, so a short last
        batch counts as its windows do.

    Raises:
      ValueError: The test split is empty.

    """
    total = 0.0
    windows = 0
    for batch in dataset.eval_dataloader("test"):
        size = len(cast("Tensor", batch["media"]))
        loss = step.eval_loss(**step.preprocess_batch(dict(batch)))["loss"]
        total += loss.mean().item() * size
        windows += size
    if windows == 0:
        # pragma: no mutate[diagnostic-text] start -- Only a person reads it.
        raise ValueError("The test split is empty; set dataset.num_test_chars.")
        # pragma: no mutate end
    return total / windows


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
      (``best.json``). The run evaluates through the compiled model, as
      train.py does; the parity proofs run both sides eager.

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

      Rerun after the rename, compiled, three runs per GPU: seeds 1-5 best
      1.4729 / 1.4710 / 1.4680 / 1.4650 / 1.4715, mean 1.4697 (the README's
      number); final mean 1.7063. Same-seed reruns of seeds 1-3: best 1.4695 /
      1.4791 / 1.4608. Wall time 78 s alone on a GPU (49 s training), 146-223 s
      three to a GPU. Logs
      /opt/scratch/runs/shakespeare_char_logs/exp000_seedN[_rerun2|_solo].log.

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
      Supported. Seeds 1-10 final 1.4000 / 1.4057 / 1.4088 / 1.4007 / 1.4040 /
      1.4013 / 1.3999 / 1.4109 / 1.4019 / 1.3979, mean 1.4031, sd 0.0042;
      best mean 1.4027. sic2's exp730 measured 1.4074 (six runs), within that
      spread. Same-seed reruns of seeds 1-3 move the final by +0.0038 /
      -0.0070 / +0.0016. Eager float32 (no compile, autocast, or TF32) at
      seeds 1-3: 1.4005 / 1.4154 / 1.3967, mean 1.4042 against 1.4048
      compiled, so the execution does not move the loss. Wall time 69 s alone
      on a GPU (42 s training), 122-146 s three to a GPU, 472-616 s eager.
      RTX 5090, 2026-12-10; logs
      /opt/scratch/runs/shakespeare_char_logs/exp001_seedN[_rerun2|_eager|_solo].log.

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
      best; it reproduces if both land within exp001's measured noise (seed
      sd 0.0042; a same-seed rerun moves the final by up to 0.0070).

    References:
      None.

    Results:
      Reproduces exp889, instability included. Eight runs (seeds 1-5 and
      same-seed reruns of 1-3) final 1.3966 / 1.4525 / 1.3839 / 1.5115 /
      1.3931 / 1.3859 / 1.4417 / 1.4808: four of eight blow up after the
      restart (final above 1.43; their best is the pre-restart 1.3997-1.4048
      at update 7750-8000). The other four: final mean 1.3899, best
      1.3810-1.3905, as exp889's good draws. A seed does not fix the outcome:
      seed 1 kept 1.3966, its rerun blew up to 1.4525. Wall time 136 s alone on
      a GPU (85 s training), 233-293 s three to a GPU. RTX 5090, 2026-12-10;
      logs /opt/scratch/runs/shakespeare_char_logs/exp002_seedN[_rerun2|_solo].log.
      The solo seed-1 run (final 1.3844) is not among the eight.

      Earlier, eager float32 (before this recipe took exp000's execution):
      seeds 1-3 final 1.4016 / 1.3900 / 1.3867; rerun 1.3923 / 1.3926 /
      1.4305 and 1.4009 / 1.4892 / 1.3919. Run as ``exp001`` in study
      ``nanogpt``: logs /opt/scratch/runs/nanogpt_logs/exp001_seedN[_rerun2|_rerun3].log.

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
