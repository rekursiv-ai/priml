"""RULER's scoring: clean each prediction, then match reference strings in it.

A port of NVIDIA/RULER ``scripts/eval/evaluate.py`` (``postprocess_pred``,
the per-task score of ``run_evaluation_per_task``) and
``scripts/eval/synthetic/constants.py`` (``string_match_all``,
``string_match_part``) at commit db43f92ff634bbce1c33d1fb15858aec4bba509a
(Apache-2.0, https://github.com/NVIDIA/RULER). ``scripts/ruler_parity.py``
proves every score equal to theirs on the same predictions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import re


if TYPE_CHECKING:
    from collections.abc import Sequence


class Metric(Protocol):
    """Scores predictions against their references, in percent, to 2 decimals."""

    def __call__(self, preds: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
        """Return the score of ``preds`` against ``refs``."""
        ...


def postprocess_pred(predict_str: str) -> str:
    """Strip a prediction and turn each control character into a newline.

    Args:
      predict_str: The model's raw generated text.

    Returns:
      prediction: The cleaned text.

    """
    return re.sub(
        r"[\x00-\x1f]",  # pragma: no mutate[case-insensitive] -- Hex escapes ignore case.
        "\n",
        predict_str.strip(),
    ).strip()


def string_match_all(preds: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    """Return the mean fraction of each sample's references found in its prediction.

    Args:
      preds: Cleaned predictions.
      refs: Each sample's reference strings; matched case-insensitively as
        substrings.

    Returns:
      score: Percent, rounded to 2 decimals.

    """
    score = (
        sum(
            sum(1.0 if r.lower() in pred.lower() else 0.0 for r in ref) / len(ref)
            for pred, ref in zip(
                preds,
                refs,
                strict=False,  # pragma: no mutate[truthiness] -- zip tests only its truth.
            )
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def string_match_part(preds: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    """Return the fraction of samples whose prediction holds any of their references.

    Args:
      preds: Cleaned predictions.
      refs: Each sample's reference strings; matched case-insensitively as
        substrings.

    Returns:
      score: Percent, rounded to 2 decimals.

    """
    score = (
        sum(
            max(1.0 if r.lower() in pred.lower() else 0.0 for r in ref)
            for pred, ref in zip(
                preds,
                refs,
                strict=False,  # pragma: no mutate[truthiness] -- zip tests only its truth.
            )
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


def task_score(
    metric: Metric,
    preds: Sequence[str],
    refs: Sequence[Sequence[str]],
) -> tuple[float, str]:
    """Score one task's raw predictions as ``run_evaluation_per_task`` does.

    Args:
      metric: The task's metric.
      preds: Raw generated texts, cleaned here.
      refs: Each sample's reference strings.

    Returns:
      score: The metric, or 0.0 when there are no samples. (Theirs also
        returns 0.0 when the first reference is JSON ``null``; a generated
        sample's references are strings, so that case cannot arise here.)
      nulls: ``"<empty predictions>/<predictions>"``.

    """
    cleaned = [postprocess_pred(p) for p in preds]
    nulls = f"{sum(len(p) == 0 for p in cleaned)}/{len(cleaned)}"
    return (metric(cleaned, refs) if refs else 0.0), nulls
