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
      Lower than the tail's 2.457371, as the text is.
      val bpb, seeds 1-5: [2.237331, 2.224347, 2.242958, 2.246276, 2.235889]; mean
        2.237360 ± 0.38%
      train bpb: [0.886392, 0.885382, 0.878024, 0.877591, 0.883939]; mean 0.882266 ±
        0.47%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp000_seedN.log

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
      +0.007502 against exp002.
      val bpb, seeds 1-10: [1.894547, 1.901905, 1.897433, 1.893970, 1.892960, 1.908830,
        1.882428, 1.897577, 1.892672, 1.895268]; mean 1.895759 ± 0.36%
      train bpb: [1.589706, 1.589273, 1.596342, 1.600093, 1.572826, 1.597063, 1.572970,
        1.602690, 1.597929, 1.597929]; mean 1.591682 ± 0.67%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp001_seedN.log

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
      Supported once seed 10's blow-up is set beside the rest: −0.007502
      against exp001, 9 of 10 lower, median 1.879687. Without seed 10 the
      mean is 1.880425, −0.015334, the tail's −0.014759.
      val bpb, seeds 1-10: [1.887766, 1.879399, 1.880842, 1.877956, 1.879687, 1.886612,
        1.878966, 1.879687, 1.872907, 1.958747]; mean 1.888257 ± 1.33%
      train bpb: [1.503000, 1.530844, 1.523919, 1.532142, 1.553350, 1.536903, 1.538779,
        1.528103, 1.517138, 1.718971]; mean 1.548315 ± 3.97%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp002_seedN.log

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
      Supported: −0.015870 against exp002 and −0.023372 against exp001; on
      the tail +0.007372 and −0.007387. Run as exp004 until 2026-12-12.
      val bpb, seeds 1-10: [1.884304, 1.869444, 1.876225, 1.874205, 1.870021, 1.867857,
        1.874494, 1.870887, 1.865260, 1.871175]; mean 1.872387 ± 0.28%
      train bpb: [1.614231, 1.578597, 1.581338, 1.578885, 1.580905, 1.585233, 1.587686,
        1.593601, 1.579607, 1.578308]; mean 1.585839 ± 0.70%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp003_seedN.log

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
      Supported: −0.042372 against exp002 and −0.049874 against exp001; on
      the tail −0.008050 and −0.022809. Run as exp005 until 2026-12-12.
      val bpb, seeds 1-10: [1.843187, 1.844630, 1.843187, 1.840013, 1.851555, 1.846217,
        1.844630, 1.849535, 1.849679, 1.846217]; mean 1.845885 ± 0.19%
      train bpb: [1.509492, 1.507039, 1.511223, 1.510502, 1.516417, 1.513243, 1.512521,
        1.515263, 1.511656, 1.516561]; mean 1.512392 ± 0.20%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp004_seedN.log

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
      Not within 0.0029 for this arm: −0.004068 against random 2.457371.
      val bpb, seeds 1-5: [2.466143, 2.445801, 2.459795, 2.446522, 2.448253]; mean
        2.453303 ± 0.37%
      train bpb: [0.890720, 0.865473, 0.867925, 0.888556, 0.894615]; mean 0.881458 ±
        1.55%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp005_seedN.log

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
      Supported: against random 2.021793.
      val bpb, seeds 1-10: [2.022803, 2.044876, 2.025111, 2.017320, 2.021504, 2.026121,
        2.010973, 2.018619, 2.021071, 2.014147]; mean 2.022254 ± 0.46%
      train bpb: [1.569941, 1.607595, 1.582348, 1.574413, 1.590283, 1.593168, 1.569652,
        1.596919, 1.594755, 1.573259]; mean 1.585233 ± 0.83%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp006_seedN.log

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
      Supported: against random 2.007034.
      val bpb, seeds 1-10: [2.015301, 2.011838, 2.016311, 2.013714, 2.001162, 2.011983,
        1.997556, 2.010396, 1.992218, 1.994382]; mean 2.006486 ± 0.46%
      train bpb: [1.521322, 1.525073, 1.564459, 1.519014, 1.539500, 1.526948, 1.506462,
        1.515984, 1.530411, 1.522043]; mean 1.527122 ± 1.03%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp007_seedN.log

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
      Supported: against random 2.014406. Run as exp010 until 2026-12-12.
      val bpb, seeds 1-10: [2.016888, 2.016743, 2.018907, 2.011550, 2.023957, 2.012560,
        2.004480, 2.012848, 2.002172, 2.018907]; mean 2.013901 ± 0.33%
      train bpb: [1.576721, 1.584656, 1.577587, 1.579174, 1.583214, 1.580905, 1.578885,
        1.576577, 1.578741, 1.610336]; mean 1.582680 ± 0.64%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp008_seedN.log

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
      Supported: against random 1.998984. Run as exp011 until 2026-12-12.
      val bpb, seeds 1-10: [2.000874, 2.000585, 1.995103, 1.993083, 1.990775, 1.993372,
        2.006933, 1.993372, 1.992795, 2.011983]; mean 1.997887 ± 0.35%
      train bpb: [1.512233, 1.511512, 1.510646, 1.510502, 1.512089, 1.509492, 1.515695,
        1.511367, 1.507616, 1.515984]; mean 1.511714 ± 0.17%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp009_seedN.log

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
      Supported: against random 2.237360.
      val bpb, seeds 1-5: [2.233725, 2.226078, 2.241371, 2.243102, 2.234013]; mean
        2.235658 ± 0.31%
      train bpb: [0.887113, 0.888123, 0.881631, 0.878168, 0.884516]; mean 0.883910 ±
        0.46%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp010_seedN.log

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
      Supported: against random 1.895759.
      val bpb, seeds 1-10: [1.895268, 1.903780, 1.900318, 1.894836, 1.895701, 1.905079,
        1.883006, 1.899885, 1.893970, 1.898154]; mean 1.897000 ± 0.33%
      train bpb: [1.593168, 1.589561, 1.594178, 1.599083, 1.571816, 1.595188, 1.574702,
        1.602257, 1.599660, 1.595332]; mean 1.591495 ± 0.65%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp011_seedN.log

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
      Supported: against random 1.888257.
      val bpb, seeds 1-10: [1.888344, 1.882573, 1.882140, 1.879976, 1.881419, 1.886757,
        1.879832, 1.879110, 1.872762, 1.956872]; mean 1.888978 ± 1.28%
      train bpb: [1.505019, 1.532575, 1.524207, 1.534595, 1.551763, 1.534450, 1.538490,
        1.528103, 1.517427, 1.718538]; mean 1.548517 ± 3.94%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp012_seedN.log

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
      Supported: against random 1.872387.
      val bpb, seeds 1-10: [1.883150, 1.872330, 1.876513, 1.875359, 1.870887, 1.866703,
        1.873628, 1.870743, 1.864972, 1.868002]; mean 1.872229 ± 0.28%
      train bpb: [1.615386, 1.580617, 1.582204, 1.581482, 1.578453, 1.582059, 1.586965,
        1.593457, 1.580040, 1.578164]; mean 1.585883 ± 0.71%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp013_seedN.log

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
      Supported: against random 1.845885.
      val bpb, seeds 1-10: [1.842899, 1.849535, 1.844486, 1.842033, 1.853430, 1.845928,
        1.844918, 1.850401, 1.848814, 1.845063]; mean 1.846751 ± 0.20%
      train bpb: [1.511512, 1.508626, 1.511800, 1.513820, 1.514541, 1.510646, 1.512233,
        1.515551, 1.512089, 1.515695]; mean 1.512651 ± 0.15%
      logs /opt/scratch/runs/shakespeare_char_head_logs/exp014_seedN.log

    Returns:
      cfg: The experiment's training loop.

    """
    cfg = exp004()
    cfg.eval_only = True
    cfg.dataset.scorers["val"] = StridedWindows.Config()
    return cfg
