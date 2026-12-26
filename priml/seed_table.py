"""Compare experiments on shared seeds, independently of log format and task."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import statistics
import textwrap

from priml.math.stats import wasserstein_split


@dataclass(frozen=True, slots=True, kw_only=True)
class SeedRow:
    """One experiment's lineage, settings, and measurements by seed and metric."""

    parent: str
    settings: Mapping[str, object]
    scores: Mapping[int, Mapping[str, float]]


def seed_table(
    rows: Mapping[str, SeedRow],
    *,
    control: str,
    metric: str,
    means: tuple[str, ...] = (),
    same: str = "",
    note: str = "",
) -> str:
    """Render the primary metric against the control on each row's seed IDs.

    Args:
      rows: Experiment names in display order. An empty score map means pending.
      control: Reference experiment, independent of parentage and row order.
      metric: Primary score in display units.
      means: Additional scores to summarize by mean and relative sample SD.
      same: Common recipe description, before the constant settings.
      note: Optional description of the control.

    Returns:
      markdown: Fixed settings, control, and comparison table.

    Raises:
      ValueError: Settings differ in keys or a control seed is missing.

    """
    reference = rows[control]
    fixed = [same] if same else []
    header = ["exp", "parent"]
    body = {name: [name, row.parent] for name, row in rows.items()}
    for name, row in rows.items():
        if row.settings.keys() != reference.settings.keys():
            raise ValueError(f"{name} and {control} have different settings keys.")
        missing = row.scores.keys() - reference.scores.keys()
        if missing:
            raise ValueError(f"{name} lacks {control} for seeds {sorted(missing)}")
    columns = {
        name: {**row.settings, "seeds": len(row.scores)} for name, row in rows.items()
    }
    for key in columns[control]:
        values = [str(settings[key]) for settings in columns.values()]
        if len(set(values)) == 1:
            fixed.append(f"{key} {values[0]}")
        else:
            header.append(key)
            for cells, value in zip(body.values(), values, strict=True):
                cells.append(value)
    header.extend(
        (
            f"{metric} median [min/med−1, max/med−1]",
            f"{metric} mean ± sd/mean",
            f"{metric} W vs",
        ),
    )
    header.extend(f"{key} mean ± sd/mean" for key in means)
    for name, row in rows.items():
        body[name].extend(
            _statistics(
                row,
                control=None if name == control else reference,
                metric=metric,
                means=means,
            ),
        )
    description = f" ({note})" if note else ""
    lines = [
        textwrap.fill("Same in every row: " + "; ".join(fixed) + ".", width=76),
        "",
        f"Control: {control}{description}.",
        "",
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    lines.extend("| " + " | ".join(cells) + " |" for cells in body.values())
    return "\n".join(lines)


def _statistics(
    row: SeedRow,
    *,
    control: SeedRow | None,
    metric: str,
    means: tuple[str, ...],
) -> list[str]:
    if not row.scores:
        return ["pending"] * (3 + len(means))
    values = [s[metric] for s in row.scores.values()]
    comparison = "--"
    if control is not None:
        comparison = _wasserstein(
            values,
            [control.scores[i][metric] for i in row.scores],
        )
    return [
        _spread(values),
        _mean_sd(values),
        comparison,
        *(_mean_sd([s[k] for s in row.scores.values()]) for k in means),
    ]


def _spread(values: list[float]) -> str:
    median = statistics.median(values)
    shown = f"{median:,.4f}"
    if len(values) == 1:
        return shown
    low, high = min(values), max(values)
    if median == 0:
        return f"{shown} [{low:,.4f}, {high:,.4f}]"
    bounds = [
        _percent(100 * (v - median) / abs(median)) or "0.00%" for v in (low, high)
    ]
    return f"{shown} [{', '.join(bounds)}]"


def _mean_sd(values: list[float]) -> str:
    mean = statistics.fmean(values)
    if len(values) == 1:
        return f"{mean:,.4f}"
    sd = statistics.stdev(values)
    relative = f"{100 * sd / abs(mean):.2f}%" if mean else f"{sd:,.4f}"
    return f"{mean:,.4f} ± {relative}"


def _percent(value: float) -> str:
    magnitude = f"{abs(value):.2f}"
    if magnitude == "0.00":
        return ""
    return ("−" if value < 0 else "+") + magnitude + "%"


def _wasserstein(values: list[float], control: list[float]) -> str:
    scale = abs(statistics.fmean(control))
    if not scale:
        return "--"
    below, above = wasserstein_split(values, control)
    low = _percent(-100 * float(below) / scale)
    high = _percent(100 * float(above) / scale)
    return f"[{low}, {high}]" if low and high else low or high
