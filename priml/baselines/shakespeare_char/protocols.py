"""The baseline ladder under other validation texts and scorings: head vs tail, random vs strided.

nanoGPT validates on the tail of the text (the last 10%): the rest of The
Taming of the Shrew, whose opening trains, then The Tempest (31% of
validation), a play with no text in training. These forks ask whether the
ladder's gains depend on that text, and on how it is scored.

- ``exp000``-``exp004``: the baseline's ``exp000``-``exp004`` with the split
  reversed, ``[("val", 0.1), ("train", 0.9)]``: validation is the first
  111,539 characters of the file, which open with Coriolanus, and training
  is the remaining 1,003,855, which now include The Tempest. Study
  ``shakespeare_char_head``, so its runs never share a directory with the
  baseline's.
- ``exp005``-``exp009``: the baseline's ``exp000``-``exp004`` (tail),
  validation scored by :class:`~priml.baselines.shakespeare_char.data.StridedWindows`
  at stride = context, every character once, on the final weights
  (``eval_only``).
- ``exp010``-``exp014``: the same scoring of this module's head
  ``exp000``-``exp004``.

Numbering since 2026-12-12, when the baseline retired its update-dropout-alone
experiment: this module's head ``exp003``, tail strided ``exp009`` and head
strided ``exp015`` were that experiment's; their logs carry
``_retired_update_dropout``. Every later number moved down: head 004-005 to
003-004, tail strided 006-011 to 005-009, head strided 012-017 to 010-014.

An evaluation fork restores a trained run: it is launched under that run's
name, ``--override experiment_name=exp001_seedN``, in the run's own study, and
``eval_only`` scores its final weights. The launch refuses a run whose
training log has no ``RESULT``.

Every loss here is in bits per byte (bpb).

Predictions, written 2026-12-12 before any of these losses was read:
  (a) Strided and random scoring of the same weights differ by under 0.0029
      (measured once: 2.0335 against 2.0313).
  (b) Gains against exp001 are larger on head than on tail for update
      dropout alone (retired), exp003, and exp004.
  (c) The restart's gain (exp002) is the most similar across head and tail.

Results (2026-12-12, RTX 5090; 10 seeds, exp000 5): mean validation bpb, and
change against exp002 of the same cell.

  arm      tail random         tail strided        head random         head strided
  exp000   2.457371 +0.450337  2.453303 +0.446817  2.237360 +0.349103  2.235658 +0.346680
  exp001   2.021793 +0.014759  2.022254 +0.015768  1.895759 +0.007502  1.897000 +0.008022
  exp002   2.007034            2.006486            1.888257            1.888978
  exp003   2.014406 +0.007372  2.013901 +0.007415  1.872387 −0.015870  1.872229 −0.016749
  exp004   1.998984 −0.008050  1.997887 −0.008599  1.845885 −0.042372  1.846751 −0.042227

(a) holds for exp001-exp004 (strided and random within 0.0012); exp000
differs by 0.0041 on the tail. (b) holds; against exp001, tail then head:
update dropout alone +0.006564 then −0.006521, exp003 −0.007387 then
−0.023372, exp004 −0.022809 then −0.049874. (c) holds, with a caveat: head
exp002's mean is pulled by seed 10 (1.958747; median 1.879687); without it
the mean is 1.880425, −0.015334 against head exp001, the tail's −0.014759.
The 2,000-update-warmup restart still blows up in about 1 run of 20-30. The
tail's smaller gains come from The Tempest's speaker names, unseen in
training (sic2 experiments8 exp296-exp299). Logs:
/opt/scratch/runs/shakespeare_char_head_logs/exp0NN_seedS.log (head runs and
every strided evaluation), /opt/scratch/runs/shakespeare_char_logs (tail
runs).

Prepare the data once (``scripts/prepare_data.py``), then launch seeds as
overrides, each in its own run::

    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.protocols.exp001 --override seed=1 --override experiment_name=exp001_seed1
    uv --quiet run --frozen python -m priml priml.baselines.shakespeare_char.protocols.exp006 --override seed=1 --override experiment_name=exp001_seed1
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from priml.baselines.shakespeare_char import experiments
from priml.baselines.shakespeare_char.data import StridedWindows


if TYPE_CHECKING:
    from priml.baselines.shakespeare_char.experiments import NanoGptLoop


def exp000() -> NanoGptLoop.Config:
    """Validate the baseline's exp000 on the head of the text: the first 10%.

    One change, the split: ``[("val", 0.1), ("train", 0.9)]``. Validation is
    the first 111,539 characters (Coriolanus); training is the rest,
    including The Tempest.

    Hypothesis:
      nanoGPT's recipe lands at about its tail number on a validation text
      from plays training also holds.

    References:
      https://github.com/karpathy/nanoGPT

    Results:
      Lower than the tail, as the text is. Final validation, seeds 1-5:
      [2.237331, 2.224347, 2.242958, 2.246276, 2.235889]; mean 2.237360
      against the tail's 2.457371.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp000()
    cfg.study_name = "shakespeare_char_head"
    cfg.dataset.splits = [("val", 0.1), ("train", 0.9)]
    return cfg


def exp001() -> NanoGptLoop.Config:
    """Validate the baseline's exp001 on the head of the text, as exp000.

    One change, the split, as exp000.

    Hypothesis:
      As the baseline's exp001.

    References:
      None.

    Results:
      Final validation, seeds 1-10: [1.894547, 1.901905, 1.897433, 1.893970,
      1.892960, 1.908830, 1.882428, 1.897577, 1.892672, 1.895268]; mean
      1.895759, +0.007502 against exp002.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp001()
    cfg.study_name = "shakespeare_char_head"
    cfg.dataset.splits = [("val", 0.1), ("train", 0.9)]
    return cfg


def exp002() -> NanoGptLoop.Config:
    """Validate the baseline's exp002 (the restart) on the head of the text, as exp000.

    One change, the split, as exp000. The control of this module's head
    tables, as the baseline's exp002 is of its tail ones.

    Hypothesis:
      Prediction (c): the restart's gain against exp001 is about what it is
      on the tail.

    References:
      Loshchilov & Hutter 2017, arXiv:1608.03983 (warm restarts).

    Results:
      Supported once seed 10's blow-up is set beside the rest. Final
      validation, seeds 1-10: [1.887766, 1.879399, 1.880842, 1.877956,
      1.879687, 1.886612, 1.878966, 1.879687, 1.872907, 1.958747]; mean
      1.888257 (−0.007502 against exp001, 9 of 10 lower), median 1.879687.
      Without seed 10 the mean is 1.880425, −0.015334, the tail's −0.014759.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp002()
    cfg.study_name = "shakespeare_char_head"
    cfg.dataset.splits = [("val", 0.1), ("train", 0.9)]
    return cfg


def exp003() -> NanoGptLoop.Config:
    """Validate the baseline's exp003 (restart, update dropout 0.1) on the head of the text, as exp000.

    One change, the split, as exp000.

    Hypothesis:
      Prediction (b): the gain against exp001 is larger than on the tail.

    References:
      Vaswani et al. 2017, arXiv:1706.03762 (residual dropout).

    Results:
      Supported. Final validation, seeds 1-10: [1.884304, 1.869444,
      1.876225, 1.874205, 1.870021, 1.867857, 1.874494, 1.870887, 1.865260,
      1.871175]; mean 1.872387, −0.015870 against exp002 and −0.023372
      against exp001; on the tail +0.007372 and −0.007387. Logs (run as
      exp004 until 2026-12-12)
      /opt/scratch/runs/shakespeare_char_head_logs/exp003_seedN.log.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp003()
    cfg.study_name = "shakespeare_char_head"
    cfg.dataset.splits = [("val", 0.1), ("train", 0.9)]
    return cfg


def exp004() -> NanoGptLoop.Config:
    """Validate the baseline's exp004 (restart, 3 loops, update dropout 0.2) on the head of the text, as exp000.

    One change, the split, as exp000.

    Hypothesis:
      Prediction (b): the gain against exp001 is larger than on the tail.

    References:
      Takase & Kiyono 2021, arXiv:2104.06022 (cycle sharing).

    Results:
      Supported. Final validation, seeds 1-10: [1.843187, 1.844630,
      1.843187, 1.840013, 1.851555, 1.846217, 1.844630, 1.849535, 1.849679,
      1.846217]; mean 1.845885, −0.042372 against exp002 and −0.049874
      against exp001; on the tail −0.008050 and −0.022809. Logs (run as
      exp005 until 2026-12-12)
      /opt/scratch/runs/shakespeare_char_head_logs/exp004_seedN.log.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp004()
    cfg.study_name = "shakespeare_char_head"
    cfg.dataset.splits = [("val", 0.1), ("train", 0.9)]
    return cfg


def exp005() -> NanoGptLoop.Config:
    """Score the baseline's exp000 (tail) validation strided, on its final weights.

    One change, the scoring: ``eval_only``, and validation scored by
    ``StridedWindows`` at stride = context, every character once, in place
    of 200 random batches. Launched under the source run's name. The
    training split is still scored by random windows, so ``train_loss`` in
    these logs is the training run's kind.

    Hypothesis:
      Prediction (a): within 0.0029 of the run's random-window validation.

    References:
      None.

    Results:
      Not within 0.0029 for this arm: seeds 1-5 [2.466143, 2.445801,
      2.459795, 2.446522, 2.448253], mean 2.453303 against random 2.457371
      (−0.004068).

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp000()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp006() -> NanoGptLoop.Config:
    """Score the baseline's exp001 (tail) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [2.022803, 2.044876, 2.025111, 2.017320,
      2.021504, 2.026121, 2.010973, 2.018619, 2.021071, 2.014147]; mean
      2.022254 against random 2.021793.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp001()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp007() -> NanoGptLoop.Config:
    """Score the baseline's exp002 (tail) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [2.015301, 2.011838, 2.016311, 2.013714,
      2.001162, 2.011983, 1.997556, 2.010396, 1.992218, 1.994382]; mean
      2.006486 against random 2.007034.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp002()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp008() -> NanoGptLoop.Config:
    """Score the baseline's exp003 (tail) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [2.016888, 2.016743, 2.018907, 2.011550,
      2.023957, 2.012560, 2.004480, 2.012848, 2.002172, 2.018907]; mean
      2.013901 against random 2.014406. Logs (exp010 until 2026-12-12)
      /opt/scratch/runs/shakespeare_char_head_logs/exp008_seedN.log.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp003()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp009() -> NanoGptLoop.Config:
    """Score the baseline's exp004 (tail) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [2.000874, 2.000585, 1.995103, 1.993083,
      1.990775, 1.993372, 2.006933, 1.993372, 1.992795, 2.011983]; mean
      1.997887 against random 1.998984. Logs (exp011 until 2026-12-12)
      /opt/scratch/runs/shakespeare_char_head_logs/exp009_seedN.log.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = experiments.exp004()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp010() -> NanoGptLoop.Config:
    """Score exp000 (head) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-5: [2.233725, 2.226078, 2.241371, 2.243102,
      2.234013]; mean 2.235658 against random 2.237360.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp000()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp011() -> NanoGptLoop.Config:
    """Score exp001 (head) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [1.895268, 1.903780, 1.900318, 1.894836,
      1.895701, 1.905079, 1.883006, 1.899885, 1.893970, 1.898154]; mean
      1.897000 against random 1.895759.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp001()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp012() -> NanoGptLoop.Config:
    """Score exp002 (head) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [1.888344, 1.882573, 1.882140, 1.879976,
      1.881419, 1.886757, 1.879832, 1.879110, 1.872762, 1.956872]; mean
      1.888978 against random 1.888257.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp002()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp013() -> NanoGptLoop.Config:
    """Score exp003 (head) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [1.883150, 1.872330, 1.876513, 1.875359,
      1.870887, 1.866703, 1.873628, 1.870743, 1.864972, 1.868002]; mean
      1.872229 against random 1.872387.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp003()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg


def exp014() -> NanoGptLoop.Config:
    """Score exp004 (head) strided, as exp005.

    One change, the scoring, as exp005.

    Hypothesis:
      Prediction (a), as exp005.

    References:
      None.

    Results:
      Supported. Seeds 1-10: [1.842899, 1.849535, 1.844486, 1.842033,
      1.853430, 1.845928, 1.844918, 1.850401, 1.848814, 1.845063]; mean
      1.846751 against random 1.845885.

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp004()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg
