"""nanoGPT's shakespeare_char baseline, and the best plain-transformer recipes on its infrastructure.

``exp000`` reproduces karpathy/nanoGPT's ``config/train_shakespeare_char.py``
(commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291) and is never edited. The
README reports 2.120 bpb best validation on one A100. Every loss here is in
bits per byte (bpb); the text is ASCII, one byte per character.
``scripts/nanogpt_parity.py`` proves the model, the batches, five updates, and
the evaluation equal to the reference's, bit for bit.

Every experiment trains and validates on nanoGPT's split: the first 90% of the
text trains, the last 10% validates, as everyone scoring tiny Shakespeare
scores the end of the file.

The ladder:

- ``exp000``: nanoGPT, reproduced.
- ``exp001``: the model can be much smaller: nanochat's decoder at 792,284
  weights (13x fewer), 8000 updates; sic2's experiments8.exp000.
- ``exp002``: it can be trained much better: exp001 restarted for 8000 more
  updates, warming up over 2000; sic2's experiments8.exp064. The baseline:
  the control every table compares with.
- ``exp003``: the role of dropout: exp002's restart with update dropout 0.1.
- ``exp004``: the role of looping: exp002's restart with the 6 blocks cycled
  four times and update dropout 0.2; sic2's experiments8.exp286.

exp002-exp004 each fork exp001 directly and state every change they make
from it. Update dropout alone, without the restart, was run as an earlier
exp003, now retired; exp003's Results give its numbers.

Final validation, mean of 10 seeds (exp000: 5): exp000 2.457371, exp001
2.021793, exp002 2.007034, exp003 2.014406 (+0.007372 against exp002),
exp004 1.998984 (-0.008050 against exp002), the best recipe.

Until 2026-12-12, exp001-exp004 held out the first 50,000 training characters
as a test slice, which no one else scores. Those runs are retired; their logs
are named in each Results.

Prepare the data once, then launch; seeds are overrides, each in its own run::

    uv --quiet run --frozen python -m priml.baselines.shakespeare_char.scripts.prepare_data
    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.experiments.exp000
    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.experiments.exp001 --override seed=1 --override experiment_name=exp001_seed1
"""

from __future__ import annotations

from dataclasses import field
from typing import TYPE_CHECKING, Protocol, Self, cast, override

from configgle import Makes, PartialConfig

from priml.baselines.nanochat.looped import LoopedNanoChatLM
from priml.baselines.nanochat.model import NanoChatLM
from priml.baselines.shakespeare_char.data import ScoredData, Scorer, ShakespeareChar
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
    from collections.abc import Iterable, Mapping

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
        """Score each split by its scorer, in order; ``held_out`` ones only when ``eval_only``.

        A training run never scores a held-out split, so neither its
        checkpoint ranking nor anything read off its log can be picked on it.
        Relaunching a finished run with ``eval_only`` restores its final
        weights and scores it once.

        Returns:
          metrics: ``<split>_loss`` for each split scored, and ``total_loss``,
            the validation loss the checkpointer ranks.

        """
        # The dataset slot is typed by the base loop; this loop's datasets
        # score one split at a time.
        data = cast(ScoredData, self.dataset)
        metrics: dict[str, object] = {}
        for split, scorer in data.scorers.items():
            if split in data.held_out and not self.eval_only:
                continue
            batches = data.eval_dataloader(split)
            metrics[f"{split}_loss"] = score(self.step, batches, scorer)
        metrics["total_loss"] = metrics["val_loss"]
        return metrics


class LossStep(Protocol):
    """What scoring needs of a train step: batch preparation and the eval loss."""

    def preprocess_batch(self, batch: dict[str, object]) -> dict[str, object]:
        """Prepare a batch for the model (move it to the device, say)."""
        ...

    def eval_loss(self, **preprocessed_batch: object) -> TrainStepOutput:
        """Return the batch's mean ``loss`` over its scored labels, in eval mode."""
        ...


def score(
    step: LossStep,
    batches: Iterable[Mapping[str, object]],
    scorer: Scorer,
) -> float:
    """Return one split's loss: each batch's mean loss, averaged as ``scorer`` says.

    Args:
      step: Supplies ``eval_loss`` and ``preprocess_batch``.
      batches: The split's evaluation batches.
      scorer: Averages the batch losses (:meth:`Scorer.mean`).

    Returns:
      loss: The split's loss.

    """
    losses: list[float] = []
    sizes: list[int] = []
    for batch in batches:
        loss = step.eval_loss(**step.preprocess_batch(dict(batch)))["loss"]
        losses.append(loss.mean().item())
        sizes.append(len(cast("Tensor", batch["media"])))
    return scorer.mean(losses, sizes)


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
      updates, and evaluation, so its best validation lands within seed
      spread of the reference's 2.120 bpb.

    References:
      https://github.com/karpathy/nanoGPT
        Karpathy. nanoGPT, commit 3adf61e154c3fe3fca428ad6bc3818b27a3b8291;
        README: best validation 2.120 bpb.

    Results:
      Supported: best validation 2.117041 against the README's 2.120. bpb,
      seeds 1-5, 2026-12-12:
        best validation   [2.126198, 2.127224, 2.109582, 2.100584, 2.121615]
        final validation  [2.470038, 2.450129, 2.462680, 2.458497, 2.445512]
        train             [0.890864, 0.863020, 0.867493, 0.888123, 0.893317]
      Means: best 2.117041, final 2.457371, train 0.880563. Logs
      /opt/scratch/runs/shakespeare_char_logs/exp000_seedN.log. Earlier
      runs (2026-12-10, before the configurable loader; nanoGPT's own
      train.py on the same GPU) agree: /opt/scratch/runs/nanogpt_logs,
      /opt/scratch/runs/shakespeare_char_logs/exp000_seedN_{preloader,rerun2,solo}.log.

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
    """exp000 trained as sic2's exp730.

    sic2's exp730 (exp747-749 are its seeds) on nanoGPT's data, update, and
    evaluation.

    - Model: nanochat's decoder (``NanoChatLM``), 6 layers at width 104, 4
      heads of 26, every layer global, ReLU-squared MLP of 416, QK-norm,
      rotary positions, residual mix; attention-weight dropout 0.4 (no
      residual dropout); 792,284 weights.
    - One AdamW over every weight at 2e-3, betas (0.9, 0.999), decay 1.0.
    - 8000 updates, a cosine from 2e-3 to 0, no warmup.
    - exp000's execution: bfloat16 autocast, TF32, ``torch.compile``.

    This is sic2's ``experiments8.exp000``, config for config (names and paths
    aside); its runs are this experiment's.

    Hypothesis:
      On nanoGPT's proven data, update, and evaluation, sic2's exp730 reaches
      about what sic2 measured for it, and well below exp000's recipe at this
      width (2.2396 bpb best).

    References:
      None.

    Results:
      Supported: 0.435578 bpb below exp000 with 13x fewer weights;
      +0.014759 against exp002. bpb, seeds 1-10, 2026-12-12:
        final validation  [2.018186, 2.047040, 2.022947, 2.019340, 2.021071,
                           2.027131, 2.007366, 2.018907, 2.022514, 2.013425]
        best validation   [2.018186, 2.047040, 2.022947, 2.016327, 2.021071,
                           2.026550, 2.007366, 2.018907, 2.022514, 2.013425]
        train             [1.570806, 1.608172, 1.582059, 1.579318, 1.593457,
                           1.592735, 1.567921, 1.595476, 1.592014, 1.576000]
      Means: final 2.021793, best 2.021433, train 1.585796. Logs
      /opt/scratch/runs/shakespeare_char_logs/exp001_seedN.log; retired runs
      exp001_seedN_{first50k,rerun2,eager,solo}.log there and
      /opt/scratch/runs/sic2_redo_logs/exp000_seedN[_test].log.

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
      Supported; the baseline. -0.014759 against exp001 (10 of 10 seeds
      lower). bpb, seeds 1-10, 2026-12-12:
        final validation  [2.013569, 2.009963, 2.017753, 2.011550, 1.999864,
                           2.014579, 1.996978, 2.014002, 1.994382, 1.997700]
        best validation   [2.013569, 2.008671, 2.012607, 2.011550, 1.999864,
                           2.013509, 1.992719, 2.013408, 1.994382, 1.994798]
        train             [1.520601, 1.527670, 1.564747, 1.518581, 1.537769,
                           1.525794, 1.507905, 1.515695, 1.532863, 1.520023]
      Means: final 2.007034, best 2.005508, train 1.527165. On the head of
      the text (``protocols.exp002``) one seed of ten blows up after the
      restart; so did 1 of 20 retired runs. With a 500-update warmup (sic2's
      exp889) 4 of 8 runs blow up. Logs
      /opt/scratch/runs/shakespeare_char_logs/exp002_seedN.log; retired runs
      exp002_seedN_{first50k,warmup500,rerun2,solo}.log there and
      /opt/scratch/runs/sic2_redo_logs/exp064_seedN[_rerun][_test].log.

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
    """exp001 with exp002's restart and update dropout 0.1: the role of dropout.

    Two changes from exp001:

    - The restart: the optimizer reset at update 8000, a 2000-update
      warmup, and 16,000 updates in all (exp002).
    - Update dropout 0.1: every block returns ``x + dropout(block(x) - x)``
      (:class:`~priml.model.transformer.update_noise.NoisyUpdateBlock`),
      the residual dropout of Vaswani et al. on the attention and MLP update
      together, beside exp001's attention-weight dropout 0.4.

    Hypothesis:
      The restart and the update noise act on different things (the rate
      schedule's second cycle; each block's output), so update dropout
      lowers held-out loss below exp002's.

    References:
      Srivastava et al. 2014, JMLR 15:1929-1958 (dropout); Vaswani et al.
      2017, arXiv:1706.03762 (residual dropout).

    Results:
      Not supported on nanoGPT's validation: +0.007372 against exp002. The
      loss is The Tempest's speaker names, unseen in training: +0.57 bpb
      there (sic2 experiments8 exp299); on the validation's dialogue and on
      the head of the text (``protocols.exp003``, -0.015870 against head
      exp002) update dropout gains. bpb, seeds 1-10, 2026-12-12:
        final validation  [2.013137, 2.016599, 2.019485, 2.009530, 2.022947,
                           2.016599, 2.002316, 2.016888, 2.003615, 2.022947]
        best validation   [2.013137, 2.012182, 2.011993, 2.009530, 2.018515,
                           2.015902, 2.002316, 2.016888, 2.003615, 2.017440]
        train             [1.575567, 1.587542, 1.578020, 1.579030, 1.582492,
                           1.579895, 1.580472, 1.577010, 1.582492, 1.607595]
      Means: final 2.014406, best 2.012152, train 1.583012. Update dropout
      alone, without the restart, was run as the retired exp003: final
      validation mean 2.028357 (+0.006564 against exp001, 1 of 10 seeds
      lower), best 2.027757; on the head of the text 1.889238 (-0.006521
      against head exp001); logs
      /opt/scratch/runs/shakespeare_char{,_head}_logs/exp003_seedN_retired_update_dropout.log.
      Logs /opt/scratch/runs/shakespeare_char_logs/exp003_seedN.log (run as
      exp004 until 2026-12-12); retired runs exp003_seedN_first50k.log there.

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
    cycle = int(cfg.max_steps)
    cycles = cfg.step.lr_schedule = Cycles.Config()
    restart = PartialConfig(one_cycle)
    restart.warmup_fraction = 2000 / cycle
    restart.initial = 0.0
    cycles.schedules = [PartialConfig(cosine), restart]
    cfg.step.reset_optimizer_at = [cycle]
    cfg.max_steps = cfg.step.train_budget_steps = 2 * cycle
    return cfg


def exp004() -> NanoGptLoop.Config:
    """exp001 with exp002's restart, 3 loops, and update dropout 0.2: the role of looping.

    sic2's ``experiments8.exp286``, config for config (names and paths aside);
    its runs are this experiment's. Three changes from exp001:

    - The same 6 blocks and 792,284 weights run 24 passes: the stack cycled
      four times (:class:`~priml.baselines.nanochat.looped.LoopedNanoChatLM`).
      A repeated block reuses its weights and its residual-mix pair.
    - Update dropout 0.2 on every block.
    - The restart: the optimizer reset at update 8000, a 2000-update
      warmup, and 16,000 updates in all (exp002).

    The loop and the noise are inseparable: a looped stack lowers train loss
    faster than test loss and needs more noise. sic2 picked the strength on
    validation at 3 loops: 0.1 ties 0.2 (exp227, 2.0201 bpb against exp228,
    2.0189), and stochastic depth 0.2 ties update dropout (exp285, 2.0072
    against exp286, 2.0065).

    Hypothesis:
      At equal weights and steps, calling the same blocks again lowers
      held-out loss below the best plain model's, once each block's update
      carries noise.

    References:
      Takase & Kiyono 2021, arXiv:2104.06022 (cycle sharing); Dehghani et al.
      2018, arXiv:1807.03819 (universal transformers).

    Results:
      Supported; the best recipe. -0.008050 against exp002; on the head of
      the text -0.042372 against head exp002 (``protocols.exp004``). bpb,
      seeds 1-10, 2026-12-12:
        final validation  [1.997844, 2.000152, 1.997411, 1.991641, 1.989188,
                           1.996978, 2.007510, 1.998565, 1.995536, 2.015012]
        best validation   [1.997844, 1.996280, 1.989846, 1.990716, 1.984758,
                           1.994304, 2.002715, 1.990996, 1.995536, 2.005311]
        train             [1.510357, 1.514541, 1.510502, 1.511367, 1.511079,
                           1.508770, 1.517859, 1.512233, 1.511800, 1.512810]
      Means: final 1.998984, best 1.994831, train 1.512132. Logs
      /opt/scratch/runs/shakespeare_char_logs/exp004_seedN.log (run as
      exp005 until 2026-12-12).

    """
    cfg = exp001()
    cfg.experiment_name = "exp004"
    looped = LoopedNanoChatLM.Config()
    looped.update(cfg.step.model)
    looped.pass_blocks = list(range(looped.num_layers)) * 4
    noisy = NoisyUpdateBlock.Config()
    noisy.update(looped.template)
    noise = noisy.noise = UpdateDropout.Config()
    noise.dropout = 0.2
    looped.block = noisy
    cfg.step.model = looped
    cycle = int(cfg.max_steps)
    cycles = cfg.step.lr_schedule = Cycles.Config()
    restart = PartialConfig(one_cycle)
    restart.warmup_fraction = 2000 / cycle
    restart.initial = 0.0
    cycles.schedules = [PartialConfig(cosine), restart]
    cfg.step.reset_optimizer_at = [cycle]
    cfg.max_steps = cfg.step.train_budget_steps = 2 * cycle
    return cfg
