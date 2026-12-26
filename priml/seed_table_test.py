"""Check the seed table independently of any dataset or log format."""

from __future__ import annotations

import pytest

from priml.seed_table import SeedRow, seed_table


def test_comparison() -> None:
    variant = SeedRow(
        parent="other",
        settings={"depth": 4, "width": 8},
        scores={1: {"loss": 1}, 3: {"loss": 5}},
    )
    control = SeedRow(
        parent="base",
        settings={"depth": 2, "width": 8},
        scores={1: {"loss": 2}, 2: {"loss": 99}, 3: {"loss": 4}},
    )
    assert seed_table(
        {"variant": variant, "ref": control},
        control="ref",
        metric="loss",
    ) == (
        "Same in every row: width 8.\n\nControl: ref.\n\n"
        "| exp | parent | depth | seeds | loss median [min/med−1, max/med−1] | loss mean ± sd/mean | loss W vs |\n"
        "|---|---|---|---|---|---|---|\n"
        "| variant | other | 4 | 2 | 3.0000 [−66.67%, +66.67%] | 3.0000 ± 94.28% | [−16.67%, +16.67%] |\n"
        "| ref | base | 2 | 3 | 4.0000 [−50.00%, +2375.00%] | 35.0000 ± 158.38% | -- |"
    )


def test_single_seed_and_pending() -> None:
    rows = {
        name: SeedRow(parent="p", settings={}, scores={10: {"x": v, "y": 0}})
        for name, v in (("control", 2), ("down", 1), ("up", 3), ("tie", 2))
    }
    text = seed_table(
        rows,
        control="control",
        metric="x",
        means=("y",),
        same="fixed",
        note="recipe",
    )
    assert text.startswith(
        "Same in every row: fixed; seeds 1.\n\nControl: control (recipe).",
    )
    assert "| y mean ± sd/mean |" in text
    assert "| down | p | 1.0000 | 1.0000 | −50.00% | 0.0000 |" in text
    assert "| up | p | 3.0000 | 3.0000 | +50.00% | 0.0000 |" in text
    assert "| tie | p | 2.0000 | 2.0000 |  | 0.0000 |" in text
    rows["control"] = SeedRow(parent="p", settings={}, scores={})
    with pytest.raises(ValueError, match=r"down.*control.*10"):
        seed_table(rows, control="control", metric="x")
    assert seed_table({"a": rows["control"]}, control="a", metric="x").endswith(
        "| a | p | pending | pending | pending |",
    )


def test_zero_scale() -> None:
    zero = SeedRow(parent="p", settings={}, scores={1: {"x": 0}, 2: {"x": 0}})
    tied = SeedRow(parent="p", settings={}, scores={1: {"x": 4}, 2: {"x": 4}})
    text = seed_table({"z": zero, "t": tied}, control="z", metric="x")
    assert "0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | --" in text
    assert "4.0000 [0.00%, 0.00%] | 4.0000 ± 0.00% | --" in text
    with pytest.raises(ValueError, match="settings"):
        seed_table(
            {"z": zero, "b": SeedRow(parent="z", settings={"extra": 1}, scores={})},
            control="z",
            metric="x",
        )


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
