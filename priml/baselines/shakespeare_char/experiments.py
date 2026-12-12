"""nanoGPT's shakespeare_char baseline, and the best plain-transformer recipes on its infrastructure.

``exp000`` reproduces karpathy/nanoGPT's ``config/train_shakespeare_char.py``
(commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291) and is never edited. The
README reports 1.4697 best validation loss on one A100.
``scripts/nanogpt_parity.py`` proves the model, the batches, five updates, and
the evaluation equal to the reference's, bit for bit.

From ``exp001`` on, the first 50,000 characters of the training text are held
out (``data.py`` says why the start): each fork is picked on validation, then
scored once on that test slice (``eval_only``, final weights). exp001 is the
control every later fork is compared with.

- ``exp001``: sic2's exp730 (nanochat's decoder at 792,284 weights, AdamW,
  8000 updates), the control for the forks below; sic2's experiments8.exp000.
- ``exp002``: exp001 restarted for 8000 more updates, warming up over 2000;
  sic2's experiments8.exp064.
- ``exp003``: exp001 with dropout 0.1 on each block's update; sic2's
  experiments8.exp250.
- ``exp004``: exp002 with exp003's update dropout.

The current best on test is exp004 (1.3134, against exp002's 1.3199 and
exp001's 1.3353; paired against exp002, -0.0065 with 9 of 10 seeds lower). It
was one pre-planned run, so nothing was picked on validation; validation ties
it with exp002 (1.3979 against 1.3965, +0.0014).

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
from priml.model.transformer.update_noise import NoisyUpdateBlock, UpdateDropout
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
    """exp000 trained as sic2's exp730, with a 50,000-character test slice held out.

    sic2's exp730 (exp747-749 are its seeds) on nanoGPT's data, update, and
    evaluation.

    - Model: nanochat's decoder (``NanoChatLM``), 6 layers at width 104, 4
      heads of 26, every layer global, ReLU-squared MLP of 416, QK-norm,
      rotary positions, residual mix; attention-weight dropout 0.4 (no
      residual dropout); 792,284 weights.
    - One AdamW over every weight at 2e-3, betas (0.9, 0.999), decay 1.0.
    - 8000 updates, a cosine from 2e-3 to 0, no warmup.
    - exp000's execution: bfloat16 autocast, TF32, ``torch.compile``.
    - The first 50,000 characters of the training text (5% of it) held out as
      a test slice. A
      training run never scores it, so every fork from here is picked on
      validation and then scored once on test (``eval_only``, final weights).

    This is sic2's ``experiments8.exp000``, config for config (names and paths
    aside); its runs are this experiment's.

    Hypothesis:
      On nanoGPT's proven data, update, and evaluation, sic2's exp730 reaches
      about what sic2 measured for it, and well below exp000's recipe at this
      width (1.5524 best).

    References:
      None.

    Results:
      Supported. Test loss (held-out 50,000 characters), seeds 1-10: 1.3341 /
      1.3345 / 1.3334 / 1.3317 / 1.3357 / 1.3353 / 1.3343 / 1.3360 / 1.3426 /
      1.3357; mean 1.3353. Final validation loss: 1.4035 / 1.4135 / 1.4071 /
      1.4059 / 1.4100 / 1.4137 / 1.3986 / 1.4059 / 1.4021 / 1.4008; mean
      1.4061 (sd 0.0051). Train loss: 1.1034 / 1.1005 / 1.0897 / 1.0824 /
      1.0696 / 1.1066 / 1.0883 / 1.1020 / 1.0977 / 1.0956; mean 1.0936. RTX
      5090, 2026-12-11; run as sic2 ``experiments8.exp000``, logs
      /opt/scratch/runs/sic2_redo_logs/exp000_seedN[_test].log.

      Before the test slice (2026-12-10, training on all of the text):
      seeds 1-10 final 1.4000 / 1.4057 / 1.4088 / 1.4007 / 1.4040 /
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
    cfg.dataset.num_test_chars = 50_000
    return cfg


def exp002() -> NanoGptLoop.Config:
    """exp001 restarted after its 8000 updates and trained 8000 more, warming up over 2000.

    sic2's exp889 ran in two stages: exp730 for 8000 updates, then from those
    weights with a fresh AdamW for 8000 more (exp890-892). Here that is one run
    of 16000 updates.

    - Updates 0-7999: exp001's cosine.
    - Update 8000: the optimizer forgets its moments and step count, as
      sic2's fresh AdamW started; then the rate rises along a half cosine
      from 0 to 2e-3 over 2000 updates and falls along a cosine to 0 at 16000.
    - Unlike sic2, the data stream continues through the restart rather than
      replaying stage 1's batches.

    This is sic2's ``experiments8.exp064``, config for config (names and paths
    aside); its runs are this experiment's. The 500-update warmup sic2's
    exp889 used blows up in half its runs; that variant lives on as sic2's
    ``experiments8.exp004``.

    Hypothesis:
      The restart is one change of three inseparable parts: the budget, the
      second cycle, and the optimizer reset that starts it. A 2000-update
      warmup lets the fresh AdamW's moments fill before the rate peaks, so
      every run holds and lands below exp001.

    References:
      Loshchilov & Hutter 2017, arXiv:1608.03983 (warm restarts).

    Results:
      Supported. Test loss, seeds 1-10: 1.3256 / 1.3199 / 1.3209 / 1.3159 /
      1.3232 / 1.3203 / 1.3146 / 1.3232 / 1.3213 / 1.3145; mean 1.3199.
      Final validation loss: 1.4009 / 1.3932 / 1.3941 / 1.3961 / 1.3994 /
      1.3970 / 1.3926 / 1.4038 / 1.3955 / 1.3927; mean 1.3965 (sd 0.0038).
      Train loss: 1.0333 / 1.0726 / 1.0351 / 1.0342 / 1.0518 / 1.0482 /
      1.0397 / 1.0295 / 1.0487 / 1.0612; mean 1.0454. Paired by seed against
      exp001: validation -0.0096 (10/10 lower), test -0.0154 (10/10). Same-seed
      second runs, seeds 1-10: test 1.3196 / 1.3766 / 1.3162 / 1.3216 /
      1.3217 / 1.3274 / 1.3141 / 1.3250 / 1.3213 / 1.3186; validation 1.3884 /
      1.4412 / 1.3944 / 1.3881 / 1.3906 / 1.3983 / 1.3890 / 1.3967 / 1.3973 /
      1.3994; train 1.0556 / 1.2009 / 1.0480 / 1.0413 / 1.0590 / 1.0420 /
      1.0615 / 1.0529 / 1.0574 / 1.0478: one of twenty runs (seed 2's second)
      spikes after the restart. RTX 5090, 2026-12-11; run as sic2
      ``experiments8.exp064``, logs
      /opt/scratch/runs/sic2_redo_logs/exp064_seedN[_rerun][_test].log.

      Before the test slice and with a 500-update warmup (2026-12-10),
      reproducing exp889, instability included. Eight runs (seeds 1-5 and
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
    restart.warmup_fraction = 2000 / cycle
    restart.initial = 0.0
    cycles.schedules = [PartialConfig(cosine), restart]
    cfg.step.reset_optimizer_at = [cycle]
    cfg.max_steps = cfg.step.train_budget_steps = 2 * cycle
    return cfg


def exp003() -> NanoGptLoop.Config:
    """exp001 with dropout 0.1 on each block's update: sic2's experiments8.exp250.

    One change: every block returns ``x + dropout(block(x) - x)``
    (:class:`~priml.model.transformer.update_noise.NoisyUpdateBlock`),
    the residual dropout of Vaswani et al. on the attention and MLP update
    together, beside exp001's attention-weight dropout 0.4. Config for config
    (names and paths aside) sic2's exp250; its runs are this experiment's.

    Hypothesis:
      Noise on each block's whole update regularizes the stack the way
      attention-weight dropout alone does not: held-out loss falls.

    References:
      Srivastava et al. 2014, JMLR 15:1929-1958 (dropout); Vaswani et al.
      2017, arXiv:1706.03762 (residual dropout).

    Results:
      Supported. Test loss, seeds 1-10: 1.3199 / 1.3343 / 1.3215 / 1.3210 /
      1.3289 / 1.3159 / 1.3268 / 1.3215 / 1.3224 / 1.3259; mean 1.3238.
      Final validation loss: 1.4035 / 1.4139 / 1.3962 / 1.4074 / 1.4114 /
      1.4020 / 1.3975 / 1.4089 / 1.4032 / 1.3987; mean 1.4043. Train loss:
      1.1104 / 1.1162 / 1.1126 / 1.1132 / 1.1119 / 1.1066 / 1.1190 / 1.1106 /
      1.1140 / 1.1082; mean 1.1123. Paired by seed against exp001: test
      -0.0115 (10/10 lower), validation -0.0018. Dropout 0.2 (sic2's exp251)
      loses on validation (1.4215). RTX 5090, 2026-12-11; run as sic2
      ``experiments8.exp250``, logs
      /opt/scratch/runs/sic2_redo_logs/exp250_seedN[_test].log.

    """
    cfg = exp001()
    cfg.experiment_name = "exp003"
    model = cfg.step.model
    assert isinstance(model, NanoChatLM.Config)
    noisy = NoisyUpdateBlock.Config()
    noisy.update(model.template)
    noise = noisy.noise = UpdateDropout.Config()
    noise.dropout = 0.1
    model.block = noisy
    return cfg


def exp004() -> NanoGptLoop.Config:
    """exp002 (the restart) with dropout 0.1 on each block's update, as exp003 adds it to exp001.

    Hypothesis:
      The restart and the update noise act on different things (the rate
      schedule's second cycle; each block's output), so their gains add.

    References:
      Vaswani et al. 2017, arXiv:1706.03762 (residual dropout).

    Results:
      Supported on test; the current best. Test loss, seeds 1-10: 1.3051 / 1.3156 /
      1.3119 / 1.3116 / 1.3129 / 1.3191 / 1.3085 / 1.3177 / 1.3161 / 1.3156;
      mean 1.3134. Final validation loss: 1.3893 / 1.4069 / 1.3928 / 1.3982 /
      1.3975 / 1.4013 / 1.3961 / 1.3968 / 1.4020 / 1.3979; mean 1.3979 (sd
      0.0049). Train loss: 1.0839 / 1.0912 / 1.0855 / 1.0829 / 1.0870 /
      1.0922 / 1.0907 / 1.0821 / 1.0829 / 1.0864; mean 1.0865. Paired by
      seed against exp002: test -0.0065 (sd 0.0059, 9/10 lower); validation
      ties, +0.0014 (sd 0.0072, 4/10 lower). One pre-planned run, so nothing
      was picked on validation. RTX
      5090, 2026-12-11; logs
      /opt/scratch/runs/shakespeare_char_logs/exp004_seedN[_test].log.

    """
    cfg = exp002()
    cfg.experiment_name = "exp004"
    model = cfg.step.model
    assert isinstance(model, NanoChatLM.Config)
    noisy = NoisyUpdateBlock.Config()
    noisy.update(model.template)
    noise = noisy.noise = UpdateDropout.Config()
    noise.dropout = 0.1
    model.block = noisy
    return cfg
