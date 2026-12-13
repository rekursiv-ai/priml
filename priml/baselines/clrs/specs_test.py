"""Tests for the CLRS-30 specs' consistency."""

from __future__ import annotations

from priml.baselines.clrs.specs import (
    CATEGORIES,
    CLRS_30_ALGS,
    NUM_SAMPLES_MULTIPLIER,
    SPECS,
    Location,
    Stage,
    Type,
    _spec,
)


def test_specs_hold_exactly_the_thirty_algorithms() -> None:
    assert len(CLRS_30_ALGS) == len(set(CLRS_30_ALGS)) == 30
    assert set(SPECS) == set(CLRS_30_ALGS)
    assert set(NUM_SAMPLES_MULTIPLIER) <= set(CLRS_30_ALGS)


def test_every_algorithm_has_node_positions_and_an_output() -> None:
    for spec in SPECS.values():
        assert spec["pos"] == (Stage.INPUT, Location.NODE, Type.SCALAR)
        assert any(stage == Stage.OUTPUT for stage, _, _ in spec.values())


def test_a_spec_maps_each_probe_name_to_its_stage_location_and_type() -> None:
    spec = _spec(
        ("pos", Stage.INPUT, Location.NODE, Type.SCALAR),
        ("pi", Stage.OUTPUT, Location.EDGE, Type.POINTER),
    )
    assert dict(spec) == {
        "pos": (Stage.INPUT, Location.NODE, Type.SCALAR),
        "pi": (Stage.OUTPUT, Location.EDGE, Type.POINTER),
    }
    assert list(spec) == ["pos", "pi"]


def test_categories_name_exactly_the_categorical_probes() -> None:
    for name, spec in SPECS.items():
        categorical = {p for p, (_, _, t) in spec.items() if t == Type.CATEGORICAL}
        assert set(CATEGORIES.get(name, {})) == categorical, name


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
