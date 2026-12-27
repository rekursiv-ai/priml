"""Checks for the fragnet module."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast
from zipfile import ZipFile

import hashlib
import io
import math
import pickle
import sys
import types

from pyarrow import Table, parquet
from treekle import ReadError, json_dumps

import numpy as np
import pytest

from priml.baselines.casmi2026 import fragnet
from priml.baselines.casmi2026.boosting import LightGBMModel
from priml.baselines.casmi2026.boosting_test import model_text, stump
from priml.baselines.casmi2026.fragnet import (
    Fragments,
    FragnetTable,
    StageA,
    _matches,
    aggregates,
    categorical_fields,
    features,
    fragments,
    prepare_candidates,
    prepare_peaks,
    stage_b_features,
    stage_b_names,
)
from priml.baselines.casmi2026.isolated import IDENTITY_RDKIT, SIMULATOR_RDKIT


if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from priml.baselines.casmi2026.custom_types import FragnetRecord, SpectrumRequest


def test_complete_reader_preserves_duplicates_invalid_rows_and_local_bonds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    original = parquet.read_table

    def projected(path: Path, *, columns: list[str]) -> Table:
        assert columns == ["smiles", "parsed", "valid"]
        return original(path, columns=columns)

    monkeypatch.setattr(fragnet, "parquet", types.SimpleNamespace(read_table=projected))
    _write(tmp_path)
    table = FragnetTable(tmp_path)
    assert table.row(1) is None
    assert table.for_smiles("invalid") is None
    first, third = table.row(0), table.row(2)
    assert first is not None
    assert third is not None
    selected = table.for_smiles("same")
    assert selected is not None
    assert selected["mass"] == first["mass"]
    assert first["mass"] == 30.0
    assert third["mass"] == 29.0
    for actual, expected in (
        (third["amass"], [17.0, 12.0]),
        (third["kind"], [9, 0]),
        (third["bonds"], [[1, 0]]),
        (third["bring"], [1]),
        (first["amass"], [13.0, 17.0]),
        (first["kind"], [0, 9]),
        (first["el"], [0, 2]),
        (first["nh"], [1, 1]),
        (first["el10"], [0, 2]),
        (first["bonds"], [[0, 1]]),
        (first["bring"], [0]),
    ):
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable
    with pytest.raises(KeyError, match="absent"):
        table.for_smiles("absent")
    for index in (-1, 3):
        with pytest.raises(IndexError, match=f"^{index}$"):
            table.row(index)
    np.save(tmp_path / "bond_off.npy", np.array([0, 2, 2, 2]))
    bondless = FragnetTable(tmp_path).row(2)
    assert bondless is not None
    np.testing.assert_array_equal(bondless["bonds"], np.empty((0, 2), dtype=np.int32))


def test_reader_refuses_malformed_ragged_arrays_and_scientific_versions(
    tmp_path: Path,
) -> None:
    _write(tmp_path)
    for name, malformed, message in (
        ("kind", np.zeros(3, dtype=np.int32), "dtype or rank"),
        # FragnetTable requires a flat element vector, not a column matrix.
        ("el", np.zeros((3, 1), dtype=np.int8), "dtype or rank"),
        (
            "nh",
            np.zeros(2, dtype=np.int8),
            r"^Fragnet atom arrays differ from the complete atom layout\.$",
        ),
        (
            "el10",
            np.zeros(5, dtype=np.uint8),
            r"^Fragnet atom arrays differ from the complete atom layout\.$",
        ),
        (
            "mass",
            np.zeros(2),
            r"^Fragnet molecular masses differ from the metadata rows\.$",
        ),
        (
            "bring",
            np.zeros(3, dtype=np.int8),
            r"^Fragnet bond arrays differ from the complete edge layout\.$",
        ),
        (
            "bonds",
            # FragnetTable requires two atom indices per bond, not three.
            np.zeros((2, 3), dtype=np.int32),
            r"^Fragnet bond arrays differ from the complete edge layout\.$",
        ),
        ("atom_off", np.array([0, 2, 4]), "ragged offsets"),
        ("atom_off", np.array([1, 2, 2, 4]), "ragged offsets"),
        ("atom_off", np.array([0, 2, 2, 5]), "ragged offsets"),
        ("atom_off", np.array([0, 2, 1, 4]), "ragged offsets"),
        ("bond_off", np.array([0, 2, 1, 2]), "ragged offsets"),
        ("bond_off", np.array([0, 1, 3, 2]), "ragged offsets"),
    ):
        path = tmp_path / f"{name}.npy"
        correct = cast("NDArray[np.generic]", np.load(path))
        np.save(path, malformed)
        with pytest.raises(ValueError, match=message):
            FragnetTable(tmp_path)
        np.save(path, correct)
    for version, release in ((2, IDENTITY_RDKIT), (1, SIMULATOR_RDKIT)):
        (tmp_path / "manifest.json").write_text(
            json_dumps({"format_version": version, "rdkit": release}),
        )
        with pytest.raises(
            ValueError,
            match=r"^Fragnet data requires format 1 and RDKit 2026\.03\.3\.$",
        ):
            FragnetTable(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json_dumps({"format_version": True, "rdkit": IDENTITY_RDKIT}),
    )
    with pytest.raises(ReadError):
        FragnetTable(tmp_path)


def _write(directory: Path) -> None:
    parquet.write_table(
        Table.from_pydict(
            {
                "smiles": ["same", "invalid", "same"],
                "parsed": [True, False, True],
                "valid": [True, False, True],
            },
        ),
        directory / "molecules.parquet",
    )
    for name, values in (
        ("amass", np.array([13.0, 17.0, 17.0, 12.0])),
        ("kind", np.array([0, 9, 9, 0], dtype=np.int8)),
        ("el", np.array([0, 2, 2, 0], dtype=np.int8)),
        ("nh", np.array([1, 1, 1, 0], dtype=np.int8)),
        ("el10", np.array([0, 2, 2, 0], dtype=np.uint8)),
        ("bonds", np.array([[0, 1], [1, 0]], dtype=np.int32)),
        ("bring", np.array([0, 1], dtype=np.int8)),
        ("mass", np.array([30.0, np.nan, 29.0])),
        ("atom_off", np.array([0, 2, 2, 4])),
        ("bond_off", np.array([0, 1, 1, 2])),
    ):
        np.save(directory / f"{name}.npy", values)
    (directory / "manifest.json").write_text(
        json_dumps({"format_version": 1, "rdkit": IDENTITY_RDKIT}),
    )


def chain_record() -> FragnetRecord:
    """Return a three-atom chain whose cleavages weigh 60, 70, 80, 130 and 150."""
    return {
        "amass": np.array([60.0, 70.0, 80.0]),
        "kind": np.array([0, 6, 9], np.int8),
        "el": np.array([0, 1, 2], np.int8),
        "nh": np.zeros(3, np.int8),
        "bonds": np.array([[0, 1], [1, 2]], np.int32),
        "bring": np.zeros(2, np.int8),
        "mass": 210.0,
        "el10": np.zeros(3, np.uint8),
    }


def test_chain_cleavages_carry_their_cut_classes_and_element_counts() -> None:
    assert fragment_rows(chain_record()) == [
        (60.0, 1, cut_class(0, outside=6), -1, 1, 0, 0),
        (150.0, 1, cut_class(6, outside=0), -1, 2, 1, 1),
        (70.0, 3, cut_class(6, outside=0), cut_class(6, outside=9), 1, 1, 0),
        (130.0, 1, cut_class(6, outside=9), -1, 2, 1, 0),
        (80.0, 1, cut_class(9, outside=6), -1, 1, 0, 1),
    ]


def test_ring_fragments_need_two_ring_cuts_that_never_pair_with_a_chain_cut() -> None:
    first, second, third, chain = 0, 6, 9, 0
    ring_cuts = {
        (inside, outside): cut_class(inside, outside=outside, ring=1)
        for inside in (first, second, third)
        for outside in (first, second, third)
    }
    assert fragment_rows(bridged_record()) == [
        (110.0, 2, ring_cuts[first, second], ring_cuts[third, second], 3, 0, 1),
        (30.0, 2, ring_cuts[second, first], ring_cuts[second, third], 1, 1, 0),
        (20.0, 2, ring_cuts[first, second], ring_cuts[first, third], 1, 0, 0),
        (120.0, 2, ring_cuts[second, first], ring_cuts[third, first], 3, 1, 1),
        (50.0, 2, ring_cuts[first, third], ring_cuts[second, third], 2, 1, 0),
        (90.0, 2, ring_cuts[third, first], ring_cuts[third, second], 2, 0, 1),
        (90.0, 1, cut_class(third, outside=chain), -1, 3, 1, 1),
        (50.0, 1, cut_class(chain, outside=third), -1, 1, 0, 0),
    ]


@pytest.mark.parametrize("order", [[0, 3, 1, 2], [3, 2, 1, 0]])
def test_the_order_of_the_bonds_changes_no_fragment(order: list[int]) -> None:
    bridged = bridged_record()
    reordered: FragnetRecord = {
        **bridged,
        "bonds": bridged["bonds"][order],
        "bring": bridged["bring"][order],
    }
    assert sorted(fragment_rows(reordered)) == sorted(fragment_rows(bridged))


def bridged_record() -> FragnetRecord:
    """Return a 20-30-40 ring whose heaviest atom carries a 50 Da chain atom."""
    return {
        "amass": np.array([20.0, 30.0, 40.0, 50.0]),
        "kind": np.array([0, 6, 9, 0], np.int8),
        "el": np.array([0, 1, 2, 0], np.int8),
        "nh": np.zeros(4, np.int8),
        "bonds": np.array([[0, 1], [1, 2], [2, 0], [2, 3]], np.int32),
        "bring": np.array([1, 1, 1, 0], np.int8),
        "mass": 140.0,
        "el10": np.zeros(4, np.uint8),
    }


def cut_class(inside: int, *, outside: int, ring: int = 0) -> int:
    """Return the class of a cut between two atom kinds."""
    return (inside * 13 + outside) * 3 + ring


def fragment_rows(record: FragnetRecord) -> list[tuple[float, ...]]:
    """Return each fragment as mass, cut kind, both cut classes, atoms, N and O."""
    columns = fragments(record)
    assert [column.dtype for column in columns] == [
        np.float64,
        np.int8,
        *[np.int16] * 5,
    ]
    return list(
        zip(*(cast("list[float]", column.tolist()) for column in columns), strict=True),
    )


def test_candidates_concatenate_their_fragments_and_repeat_the_parent_mass() -> None:
    peaks = prepare_peaks([protonated([60.4004, 30.0])])
    assert peaks is not None
    records = [chain_record(), None, bridged_record()]
    prepared = prepare_candidates(records, peaks)
    assert prepared.coff.tolist() == [0, 5, 5, 13]
    assert prepared.M.tolist() == [210.0] * 5 + [140.0] * 8
    for index, column in enumerate(prepared.cat):
        expected = [
            *fragments(chain_record())[index].tolist(),
            *fragments(bridged_record())[index].tolist(),
        ]
        assert column.tolist() == expected


def test_fragment_masses_equal_to_six_decimals_share_one_match_row() -> None:
    peaks = prepare_peaks([protonated([100.4])])
    assert peaks is not None
    twins = pair_record(0, second=0, masses=(100.4000001, 100.4000003))
    prepared = prepare_candidates([twins], peaks)
    assert prepared.inv.tolist() == [0, 0]
    assert prepared.cls.tolist() == [[1], [1]]
    assert prepared.pkix.tolist() == [[0], [0]]


def test_no_candidates_prepare_empty_columns_of_the_declared_types() -> None:
    peaks = prepare_peaks([protonated([100.4])])
    assert peaks is not None
    empty = prepare_candidates([], peaks)
    assert empty.n == 0
    assert [(len(column), column.dtype) for column in empty.cat] == [
        (0, np.float64),
        (0, np.int8),
        *[(0, np.int16)] * 5,
    ]


def protonated(
    masses: list[float],
    intensity: list[float] | None = None,
    *,
    prec: float = 1500.0,
) -> SpectrumRequest:
    """Observe the given neutral masses as protonated peaks."""
    return {
        "mz": [mass + 1.00727645217 for mass in masses],
        "it": intensity or [1.0] * len(masses),
        "adduct": "[M+H]+",
        "mode": 1,
        "prec": prec,
        "ce": 20.0,
    }


def test_features_keep_tied_leaders_and_score_only_explained_candidates() -> None:
    chain = chain_record()
    assert fragments(chain)[0].tolist() == [60.0, 150.0, 70.0, 130.0, 80.0]
    pair: FragnetRecord = {
        **chain,
        "amass": np.array([100.0, 110.0]),
        "kind": np.zeros(2, np.int8),
        "el": np.zeros(2, np.int8),
        "nh": np.zeros(2, np.int8),
        "bonds": np.array([[0, 1]], np.int32),
        "bring": np.zeros(1, np.int8),
        "el10": np.zeros(2, np.uint8),
    }
    spectrum: SpectrumRequest = {
        "mz": [61.00727645217, 81.00727645217],
        "it": [1.0, 1.0],
        "adduct": "[M+H]+",
        "mode": 1,
        "prec": 220.0,
        "ce": 20.0,
    }
    table = np.tile(np.array([0.0, 2.0, 2.0, 2.0, 2.0, 2.0], np.float32), (8, 1))
    stage_a = StageA(
        chains=((("mode", "ft"),), (("mode", "ft"), ("c1",))),
        tabs=(
            ((np.arange(8), table),),
            (
                (np.arange(8), table),
                (np.zeros(0, np.int64), np.zeros((0, 6), np.float32)),
            ),
        ),
        alpha=80.0,
    )
    stage_b = LightGBMModel.parse(
        model_text(stump(5, left=-1.0, right=1.0), features=stage_b_names()),
    )
    values = features(
        [chain, pair, None],
        [spectrum, spectrum],
        formulas=["X", "X", "Y"],
        model_score=np.array([0.3, 0.3, 0.1], np.float32),
        stage_a=stage_a,
        stage_b=stage_b,
        maximum=2,
    )
    assert tuple(values)[:4] == ("fn_score", "fn_score_max", "fn_rank", "fn_gap")
    assert len(values) == 14
    assert all(array.dtype == np.float32 for array in values.values())
    assert values["fn_score"].tolist() == [1.0, -1.0, -2.0]
    assert values["fn_score_max"].tolist() == [1.0, -1.0, -2.0]
    assert values["fn_gap"].tolist() == [0.0, -2.0, -3.0]
    assert values["fn_vs_lead"].tolist() == [1.0, -1.0, -2.0]
    assert values["fn_grp_gap"].tolist() == [0.0, -2.0, 0.0]
    assert values["fn_raw_vs_lead"].tolist() == [1.0, -1.0, -2.0]
    assert values["fn_raw_gap"].tolist() == [0.0, -2.0, -3.0]
    assert values["fn_raw_grp_gap"].tolist() == [0.0, -2.0, 0.0]
    for name in ("fn_rank", "fn_raw_rank", "fn_pk_rank", "fn_fc_rank"):
        assert values[name].tolist() == [0.0, 0.5, 1.0], name
    assert values["fn_grp_rank"].tolist() == [0.0, 1.0, 0.0]
    assert values["fn_sp_rank"].tolist() == [0.0, 1.0, 1.0]
    empty = features(
        [chain],
        [],
        formulas=["X"],
        model_score=np.ones(1, np.float32),
        stage_a=stage_a,
        stage_b=stage_b,
    )
    assert all(array.tolist() == [0.0] for array in empty.values())
    assert all(array.dtype == np.float32 for array in empty.values())
    none = features(
        [],
        [spectrum],
        formulas=[],
        model_score=np.zeros(0, np.float32),
        stage_a=stage_a,
        stage_b=stage_b,
    )
    assert [array.shape for array in none.values()] == [(0,)] * 14


def test_features_average_spectra_and_rank_every_evidence_channel_by_hand() -> None:
    oxygenated = pair_record(2, second=0, masses=(100.0, 110.0))
    aminated = pair_record(1, second=0, masses=(100.0, 110.0))
    values = features(
        [chain_record(), oxygenated, aminated, None],
        [
            protonated([60.0, 80.0], [1.0, 0.25], prec=220.0),
            protonated([100.0], prec=220.0),
        ],
        formulas=["X", "Y", "Y", "Z"],
        model_score=np.array([0.1, 0.2, 0.4, 0.3], np.float32),
        stage_a=element_stage_a(),
        stage_b=explanation_stage_b(),
    )
    raw = [
        ((0.5 + 1.0 - 0.02 * 4) / 1.5 - 0.02 * 3) / 2,
        (-0.02 * 3 / 1.5 + 2.0 - 0.02) / 2,
        (-0.02 * 2 / 1.5 - 0.5 - 0.02) / 2,
        0.0,
    ]
    expected = {
        "fn_score": [0.0, 0.0, -1.0, -1.0],
        "fn_score_max": [1.0, 1.0, -1.0, -1.0],
        "fn_rank": [1 / 6, 1 / 6, 5 / 6, 5 / 6],
        "fn_gap": [0.0, 0.0, -1.0, -1.0],
        "fn_grp_rank": [0.0, 0.0, 1.0, 0.0],
        "fn_grp_gap": [0.0, 0.0, -1.0, 0.0],
        "fn_vs_lead": [1.0, 1.0, 0.0, 0.0],
        "fn_raw_rank": [1 / 3, 0.0, 1.0, 2 / 3],
        "fn_raw_gap": [value - raw[1] for value in raw],
        "fn_raw_grp_gap": [0.0, 0.0, raw[2] - raw[1], 0.0],
        "fn_raw_vs_lead": [value - raw[2] for value in raw],
        "fn_pk_rank": [1 / 3, 0.0, 1.0, 2 / 3],
        "fn_fc_rank": [1.0, 1 / 3, 2 / 3, 0.0],
        "fn_sp_rank": [1 / 3, 1 / 3, 2 / 3, 2 / 3],
    }
    assert set(values) == set(expected)
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted, abs=1e-6), name


def element_stage_a() -> StageA:
    """Rate a fragment by whether it holds nitrogen, oxygen, both or neither."""
    unmatched, unshifted = [-1.0, -2.0, -1.0, -2.0], [0.5, 2.0, -0.5, 0.0]
    table = np.zeros((4, 6), np.float32)
    table[:, :2] = np.column_stack([unmatched, unshifted])
    return StageA(
        chains=((("nN", "nO"),),),
        tabs=(((np.array([0, 1, 6, 7]), table),),),
        alpha=80.0,
    )


def explanation_stage_b() -> LightGBMModel:
    """Score a candidate by the sign of the peak weight it explains."""
    return LightGBMModel.parse(
        model_text(stump(5, left=-1.0, right=1.0), features=stage_b_names()),
    )


def pair_record(
    first: int,
    *,
    second: int,
    masses: tuple[float, float],
) -> FragnetRecord:
    """Return two bonded atoms of the given elements and masses."""
    return {
        **chain_record(),
        "amass": np.array(masses),
        "kind": np.zeros(2, np.int8),
        "el": np.array([first, second], np.int8),
        "bonds": np.array([[0, 1]], np.int32),
        "bring": np.zeros(1, np.int8),
        "mass": sum(masses),
    }


def test_fragment_evidence_is_averaged_over_the_observable_fragments_only() -> None:
    observable = pair_record(0, second=0, masses=(100.0, 110.0))
    too_light = pair_record(0, second=0, masses=(100.0, 20.0))
    values = features(
        [observable, too_light],
        [protonated([60.0], prec=220.0)],
        formulas=["X", "X"],
        model_score=np.zeros(2, np.float32),
        stage_a=element_stage_a(),
        stage_b=explanation_stage_b(),
    )
    assert values["fn_fc_rank"].tolist() == [0.5, 0.5]


def test_the_candidate_cap_keeps_only_the_best_scored_rows() -> None:
    values = features(
        [chain_record()] * 3,
        [protonated([60.0], prec=220.0)],
        formulas=["X"] * 3,
        model_score=np.array([0.1, 0.3, 0.2], np.float32),
        stage_a=element_stage_a(),
        stage_b=explanation_stage_b(),
        maximum=1,
    )
    assert values["fn_score"].tolist() == [0.0, 1.0, 0.0]
    assert values["fn_sp_rank"].tolist() == [1.0, 0.0, 1.0]


def test_nonfinite_booster_outputs_are_published_as_zero() -> None:
    with np.errstate(invalid="ignore"):
        values = features(
            [chain_record(), None],
            [protonated([60.0], prec=220.0)],
            formulas=["X", "X"],
            model_score=np.zeros(2, np.float32),
            stage_a=element_stage_a(),
            stage_b=LightGBMModel.parse(
                model_text(
                    stump(5, left=-math.inf, right=math.inf),
                    features=stage_b_names(),
                ),
            ),
        )
    for name in ("fn_score", "fn_score_max", "fn_gap", "fn_vs_lead"):
        assert values[name].tolist() == [0.0, 0.0], name


def test_stage_b_columns_follow_the_names_the_released_booster_declares() -> None:
    first = np.arange(19, dtype=np.float64) + 1
    second = 2 * first
    second[[3, 13]] = 0.5
    columns = stage_b_features(np.stack([first, second]))
    actual = {
        name: columns[:, index].tolist() for index, name in enumerate(stage_b_names())
    }
    aggregate = (
        *("fc", "fc_m", "fc_u", "n_obs", "n_match"),
        *("pk", "pk_pos", "expl", "top5", "top5_n"),
        *("fc_d1", "fc_ro", "fc_mid", "obs_d1", "match_d1"),
        *("unexpl_top", "pkd", "pkd_pos", "expl_d"),
    )
    expected = {
        name: [first.item(index), second.item(index)]
        for index, name in enumerate(aggregate)
    }
    expected |= {
        "fc_n": [1 / 4, 2.0],
        "match_r": [5 / 4, 10.0],
        "pk_fcu": [6 + 0.02 * 3, 12 + 0.02 * 6],
        "cov1": [15 / 14, 30.0],
    }
    for name in ("pk", "fc", "pk_fcu", "expl"):
        low, high = expected[name]
        expected[name + "_rk"] = [1.0, 0.0]
        expected[name + "_gap"] = [low - high, 0.0]
    assert actual == expected
    assert len(stage_b_names()) == 31


def test_stage_a_reads_mixed_radix_keys_over_the_whole_released_vocabulary(
    tmp_path: Path,
) -> None:
    sizes = {
        "nO": 6,
        "nN": 4,
        "frac": 10,
        "size": 8,
        "c2": 508,
        "c1": 507,
        "ft": 4,
        "ce": 5,
        "mode": 2,
    }
    fields = {name: np.array([size - 1, 0]) for name, size in sizes.items()}
    rows = np.ravel_multi_index(
        tuple(fields[name] for name in sizes),
        tuple(sizes.values()),
    )
    classes = np.arange(12, dtype=np.float32).reshape(2, 6)
    path = tmp_path / "model.npz"
    np.savez(
        path,
        allow_pickle=True,
        chains=np.array([[list(sizes)]], dtype=object),
        alpha=np.array(80),
        k_0_0=np.sort(rows),
        l_0_0=classes,
    )
    model = StageA.load(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert model.chains == ((tuple(sizes),),)
    assert model.alpha == 80.0
    np.testing.assert_array_equal(model.llr(fields), classes[::-1])


@pytest.mark.parametrize("name", ["k_0_0", "l_0_0", "alpha"])
def test_stage_a_never_unpickles_a_numeric_table(tmp_path: Path, name: str) -> None:
    arrays: dict[str, NDArray[np.generic]] = {
        "chains": np.array([[["mode", "ft"]]], dtype=object),
        "alpha": np.array(80),
        "k_0_0": np.arange(2),
        "l_0_0": np.zeros((2, 6), np.float32),
    }
    arrays[name] = np.array([range(3)], dtype=object)
    path = tmp_path / "model.npz"
    np.savez(path, allow_pickle=True, **arrays)
    with pytest.raises(ValueError, match="allow_pickle"):
        StageA.load(path, hashlib.sha256(path.read_bytes()).hexdigest())


@pytest.mark.parametrize(
    "case",
    ["pin", "chains", "field", "width", "dtype", "order", "repeat", "base"],
)
def test_released_stage_a_requires_pinned_complete_categorical_tables(
    tmp_path: Path,
    case: str,
) -> None:
    chains = np.array(
        [[["mode", "ft"], ["c1"], ["c2"]], [["mode", "ft"], ["size"], ["frac"]]],
        dtype=object,
    )
    if case == "chains":
        chains = np.array([], dtype=object)
    elif case == "field":
        chains[1, 2] = np.array(["unknown"])
    elif case == "base":
        chains[1, 0] = np.array(["ce", "ft"])
    arrays: dict[str, NDArray[np.generic]] = {"chains": chains, "alpha": np.array(80)}
    for ci in range(len(chains)):
        for li in range(3):
            arrays[f"k_{ci}_{li}"] = np.array([0, 1], np.int64)
            arrays[f"l_{ci}_{li}"] = np.zeros((2, 6), np.float32)
    if case == "width":
        arrays["l_0_0"] = np.zeros((2, 5), np.float32)
    elif case == "dtype":
        arrays["k_0_0"] = np.array([0, 1], np.int32)
    elif case == "order":
        arrays["k_0_0"] = np.array([1, 0], np.int64)
    elif case == "repeat":
        arrays["k_0_0"] = np.array([1, 1], np.int64)
    path = tmp_path / "model.npz"
    np.savez(path, allow_pickle=True, **arrays)
    with pytest.raises(ValueError, match=r"digest|chains|schema|dtype|first"):
        StageA.load(
            path,
            "invalid"
            if case == "pin"
            else hashlib.sha256(path.read_bytes()).hexdigest(),
        )


def test_empty_contexts_and_missing_energy_remain_explicit() -> None:
    assert all(not len(array) for array in fragments(None))
    assert prepare_peaks([]) is None
    assert stage_b_features(np.zeros((0, 19))).shape == (0, 31)
    spectrum: SpectrumRequest = {
        "mz": [100.0, 120.0],
        "it": [1.0, 0.5],
        "adduct": "[M+H]+",
        "mode": 1,
        "prec": 150.0,
        "ce": None,
    }
    with pytest.raises(TypeError, match="energy"):
        prepare_peaks([spectrum])


def test_all_six_match_classes_unobservable_windows_and_complete_matches() -> None:
    masses = np.array(
        [20.0, 59.4, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 196.9, 197.5, 220.0],
    )
    ion = 1.00727645217
    hydrogen = 1.00782503207
    spectrum: SpectrumRequest = {
        "mz": [
            60.0 + ion,
            80.0 + ion - hydrogen,
            100.0 + ion + hydrogen,
            120.0 + ion - 2 * hydrogen,
            140.0 + ion + 2 * hydrogen,
        ],
        "it": [1.0, 0.5, 0.8, 0.6, 0.7],
        "adduct": "[M+H]+",
        "mode": 1,
        "prec": 200.0,
    }
    peaks = prepare_peaks([spectrum])
    assert peaks is not None
    categories, best, offsets, positions, classes = _matches(masses, peaks)
    assert categories[:, 0].tolist() == [-1, -1, 1, 2, 3, 4, 5, 0, 0, -1, -1]
    assert best[:, 0].tolist() == [-1, -1, 0, 1, 2, 3, 4, -1, -1, -1, -1]
    assert offsets.tolist() == [0, 0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 5]
    assert positions.tolist() == [0, 1, 2, 3, 4]
    assert classes.tolist() == [1, 2, 3, 4, 5]
    assert [column.dtype for column in (categories, best, offsets)] == [
        np.int8,
        np.int32,
        np.int64,
    ]
    assert (positions.dtype, classes.dtype) == (np.int32, np.int8)


def test_the_least_shifted_then_heaviest_then_first_peak_explains_a_fragment() -> None:
    hydrogen = 1.00782503207
    peaks = prepare_peaks(
        [
            protonated(
                [99.995, 100.0, 100.005, 100.0 + hydrogen],
                [0.04, 0.25, 0.25, 1.0],
            ),
        ],
    )
    assert peaks is not None
    record = pair_record(0, second=0, masses=(100.0, 300.0))
    prepared = prepare_candidates([record], peaks)
    assert prepared.cls.tolist() == [[1], [0]]
    assert prepared.pkix.tolist() == [[1], [-1]]


def test_heavy_ions_match_within_fifteen_ppm() -> None:
    near, far = 1000.0 * (1 - 14e-6), 1100.0 * (1 + 16e-6)
    peaks = prepare_peaks([protonated([near, far])])
    assert peaks is not None
    record = pair_record(0, second=0, masses=(1000.0, 1100.0))
    assert prepare_candidates([record], peaks).cls.tolist() == [[1], [0]]


def test_observable_windows_and_tolerances_include_their_bounds() -> None:
    peaks = prepare_peaks([protonated([60.0, 70.0]), protonated([60.0, 70.0])])
    assert peaks is not None
    ion = 60.0 + 1.00727645217
    exact = replace(
        peaks,
        lo=np.array([50.0, ion]),
        hi=np.array([55.0, ion]),
        pk_mz=np.array([ion + 0.01, 71.0, ion + 0.01, 71.0]),
    )
    record = pair_record(0, second=0, masses=(60.0, 1000.0))
    prepared = prepare_candidates([record], exact)
    assert prepared.cls.tolist() == [[-1, 1], [-1, -1]]
    assert prepared.pkix.tolist() == [[-1, 2], [-1, -1]]


def test_categorical_boundaries_and_nitrogen_oxygen_saturation() -> None:
    rows: Fragments = (
        np.arange(10.0, 101.0, 10.0),
        np.arange(10, dtype=np.int8) % 4,
        np.arange(10, dtype=np.int16),
        np.arange(-1, 9, dtype=np.int16),
        np.array([2, 3, 4, 5, 7, 10, 14, 20, 30, 31], np.int16),
        np.arange(10, dtype=np.int16),
        np.arange(10, dtype=np.int16),
    )
    for energy, category in (
        (float("nan"), 0),
        (-1.0, 1),
        (15.0, 1),
        (15.000000000000002, 2),
        (30.0, 2),
        (30.000000000000004, 3),
        (50.0, 3),
        (51.0, 4),
        (float("inf"), 0),
    ):
        values = categorical_fields(rows, np.full(10, 100.0), mode=-1, energy=energy)
        assert values["ce"].tolist() == [category] * 10
        assert values["mode"].tolist() == [0] * 10
        assert values["ft"].tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        assert values["c1"].tolist() == list(range(10))
        assert values["c2"].tolist() == list(range(10))
        assert values["size"].tolist() == [0, 1, 1, 2, 3, 4, 5, 6, 7, 7]
        assert values["frac"].tolist() == list(range(10))
        assert values["nN"].tolist() == [0, 1, 2, 3, 3, 3, 3, 3, 3, 3]
        assert values["nO"].tolist() == [0, 1, 2, 3, 4, 5, 5, 5, 5, 5]
        assert all(value.dtype == np.int64 for value in values.values())
    small: Fragments = (
        np.array([0.1, 5e-10, 1.1]),
        rows[1][:3],
        rows[2][:3],
        rows[3][:3],
        rows[4][:3],
        rows[5][:3],
        rows[6][:3],
    )
    values = categorical_fields(small, np.array([0.25, 0.0, 0.25]), mode=0, energy=30.0)
    assert values["mode"].tolist() == [0, 0, 0]
    assert values["frac"].tolist() == [3, 4, 9]


def test_positive_explanations_mask_and_ring_chain_capacity() -> None:
    record = bridged_record()
    complete = fragments(record)
    capped = fragments(record, maximum=1)
    assert len(capped[0]) == 1
    assert capped[0].item(0) == complete[0].item(0)
    assert 2 in complete[1]
    assert 1 in complete[1]
    assert complete[5].max() == 1
    assert complete[6].max() == 1
    peaks = prepare_peaks(
        [
            {
                "mz": [51.00727645217, 91.00727645217],
                "it": [1.0, 0.5],
                "adduct": "[M+H]+",
                "mode": 1,
                "prec": 180.0,
            },
        ],
    )
    assert peaks is not None
    table = np.tile(np.array([0.0, 2.0, 2.0, 2.0, 2.0, 2.0], np.float32), (8, 1))
    stage_a = StageA(
        chains=((("mode", "ft"),),),
        tabs=(((np.arange(8), table),),),
        alpha=80.0,
    )
    prepared = prepare_candidates([record], peaks)
    values = aggregates(stage_a, prepared, peaks, mask=np.array([False]))
    assert values[0, 0, 5] > 0
    assert values[0, 0, 5] == values[0, 0, 6] == values[0, 0, 16] == values[0, 0, 17]
    with pytest.raises(ValueError, match="StageB"):
        features(
            [record],
            [
                {
                    "mz": [100.0],
                    "it": [1.0],
                    "adduct": "[M+H]+",
                    "mode": 1,
                    "prec": 150.0,
                },
            ],
            formulas=["C"],
            model_score=np.array([1.0], np.float32),
            stage_a=stage_a,
            stage_b=LightGBMModel(
                features=(),
                trees=(),
                objective="lambdarank",
                sigmoid=1.0,
                average=False,
            ),
        )


def test_aggregates_sum_class_kind_peak_and_frequency_channels_by_hand() -> None:
    peaks = prepare_peaks(
        [
            {
                "mz": [61.00727645217, 81.00727645217],
                "it": [1.0, 0.25],
                "adduct": "[M+H]+",
                "mode": 1,
                "prec": 220.0,
                "ce": 20.0,
            },
        ],
    )
    assert peaks is not None
    assert peaks.pk_w.tolist() == [1.0, 0.5]
    table = np.zeros((8, 6), np.float32)
    table[5, :2] = [-1.0, 3.0]
    table[7, 0] = -2.0
    stage_a = StageA(
        chains=((("mode", "ft"),),),
        tabs=(((np.arange(8), table),),),
        alpha=80.0,
    )
    prepared = prepare_candidates([chain_record(), None], peaks)
    fragment = [2.0, 6.0, -4.0, 5.0, 2.0]
    peak = [4.5, 4.5, 1.5, 6.0, 2.0]
    kind = [4.0, 0.0, -2.0, 4.0, 2.0, 0.0]
    for mask, frequency in (
        (None, 0.5),
        (np.array([False, True]), 0.0),
        (np.array([True, False]), 1.0),
    ):
        values = aggregates(stage_a, prepared, peaks, mask=mask)
        assert values.shape == (2, 1, 19)
        discount = [value * (1.0 - frequency) for value in (4.5, 4.5, 1.5)]
        assert values[0, 0, :].tolist() == [*fragment, *peak, *kind, *discount]
        assert values[1, 0, :].tolist() == [0.0] * 15 + [1.5] + [0.0] * 3


def test_each_candidate_aggregates_only_its_own_fragments_and_matches() -> None:
    peaks = prepare_peaks([protonated([60.0, 80.0], [1.0, 0.25], prec=220.0)])
    assert peaks is not None
    records = [chain_record(), pair_record(2, second=0, masses=(100.0, 80.0))]
    unmasked = np.zeros(2, np.bool_)
    together = aggregates(
        element_stage_a(),
        prepare_candidates(records, peaks),
        peaks,
        mask=unmasked,
    )
    for index, record in enumerate(records):
        alone = aggregates(
            element_stage_a(),
            prepare_candidates([record], peaks),
            peaks,
            mask=unmasked[:1],
        )
        np.testing.assert_array_equal(together[index : index + 1], alone)
    assert together[0, 0, [5, 6, 7]].tolist() == [0.5 * 1.0 + 2.0 * 0.5] * 3


def test_peaks_below_the_five_strongest_stay_out_of_the_top_channels() -> None:
    peaks = prepare_peaks(
        [
            protonated(
                [60.0, 61.5, 80.0, 90.0, 95.0, 100.0, 105.0],
                [0.25, 0.25, 1.0, 1.0, 1.0, 1.0, 1.0],
                prec=220.0,
            ),
        ],
    )
    assert peaks is not None
    values = aggregates(
        element_stage_a(),
        prepare_candidates([chain_record()], peaks),
        peaks,
    )
    assert values[0, 0, 7] == 1.5
    assert values[0, 0, [8, 9]].tolist() == [2.0, 1.0]
    assert values[0, 0, 15] == 4.0


def test_llr_backs_off_each_chain_and_counts_the_shared_level_once() -> None:
    fields = {
        "mode": np.ones(4, np.int64),
        "ft": np.array([1, 1, 2, 3], np.int64),
        "c1": np.array([0, 4, 0, 0], np.int64),
        "size": np.array([0, 2, 0, 0], np.int64),
    }
    classes = np.arange(1, 7, dtype=np.float32)
    shared = np.array([5, 6], np.int64)
    model = StageA(
        chains=((("mode", "ft"), ("size",)), (("mode", "ft"), ("c1",))),
        tabs=(
            (
                (shared, np.stack([classes, 2 * classes])),
                (np.array([42], np.int64), 10 * classes[None]),
            ),
            (
                (shared, np.stack([100 * classes, 200 * classes])),
                (np.array([2535], np.int64), 1000 * classes[None]),
            ),
        ),
        alpha=80.0,
    )
    np.testing.assert_array_equal(
        model.llr(fields),
        np.array([1000.0, 109.0, 200.0, 0.0])[:, None] * classes,
    )


def test_peaks_flag_the_five_strongest_of_each_spectrum() -> None:
    peaks = prepare_peaks(
        [
            {
                "mz": [100.0, 110.0, 120.0, 130.0, 140.0, 150.0],
                "it": [1.0, 6.0, 3.0, 5.0, 2.0, 4.0],
                "adduct": "[M+H]+",
                "mode": 1,
                "prec": 200.0,
            },
            {
                "mz": [60.0, 70.0, 80.0],
                "it": [1.0, 1.0, 1.0],
                "adduct": "[M+H]+",
                "mode": 1,
                "prec": 200.0,
            },
        ],
    )
    assert peaks is not None
    assert peaks.pk_off.tolist() == [0, 6, 9]
    assert peaks.top.tolist() == [0, 1, 1, 1, 1, 1, 1, 1, 1]
    assert peaks.top.dtype == np.int64


def test_each_spectrum_lists_its_ion_carriers_and_fills_up_with_zeros() -> None:
    proton, sodium = 1.00727645217, 22.989220701
    sodiated: SpectrumRequest = {**protonated([80.0]), "adduct": "[M+Na]+"}
    peaks = prepare_peaks([protonated([60.0]), sodiated])
    assert peaks is not None
    assert peaks.sp_nd.tolist() == [1, 2]
    assert peaks.sp_del.tolist() == [
        [proton, 0.0, 0.0, 0.0],
        [proton, sodium, 0.0, 0.0],
    ]


def test_the_first_five_of_many_equally_strong_peaks_lead() -> None:
    peaks = prepare_peaks(
        [protonated([100.0 + index for index in range(40)], [1.0, 2.0] * 20)],
    )
    assert peaks is not None
    assert np.flatnonzero(peaks.top).tolist() == [1, 3, 5, 7, 9]


def test_peaks_of_equal_mass_keep_their_encounter_order() -> None:
    intensity = [1.0 + index for index in range(40)]
    peaks = prepare_peaks(
        [protonated([100.0 + index % 2 for index in range(40)], intensity)],
    )
    assert peaks is not None
    ordered = np.array([*intensity[::2], *intensity[1::2]]) / 40
    np.testing.assert_allclose(peaks.pk_w, np.sqrt(ordered), rtol=1e-14)


def test_peak_contexts_skip_empty_spectra_and_read_either_polarity_spelling() -> None:
    peaks = prepare_peaks(
        [
            protonated([]),
            protonated([50.0, 70.0], [0.0, 0.0]),
            {**protonated([30.0, 60.0]), "mode": "positive"},
            {**protonated([80.0]), "mode": "negative"},
        ],
    )
    assert peaks is not None
    assert peaks.S == 2
    assert peaks.mode.tolist() == [1, -1]


@pytest.mark.parametrize(
    ("mode", "sign"),
    [("positive", 1), ("negative", -1), (1, 1), (-1, -1), (0, 0), ("1", 1), ("-1", -1)],
)
def test_a_polarity_may_be_a_word_or_any_spelling_of_its_sign(
    mode: int | str,
    sign: int,
) -> None:
    peaks = prepare_peaks([{**protonated([60.0, 80.0]), "mode": mode}])
    assert peaks is not None
    assert peaks.mode.tolist() == [sign]


@pytest.mark.parametrize("mode", ["", "Positive", "junk"])
def test_an_unknown_polarity_word_is_rejected(mode: str) -> None:
    with pytest.raises(ValueError, match="invalid literal"):
        prepare_peaks([{**protonated([60.0, 80.0]), "mode": mode}])


def test_the_window_opens_below_the_lightest_peak_but_never_under_fifty() -> None:
    peaks = prepare_peaks([protonated([30.0, 60.0]), protonated([80.0])])
    assert peaks is not None
    lightest = 80.0 + 1.00727645217
    assert peaks.lo.tolist() == [50.0, pytest.approx(lightest - 0.5)]
    assert peaks.hi.tolist() == [1500.0 - 2.0] * 2


@pytest.mark.parametrize("case", ["version2", "version3", "numeric", "value"])
def test_stage_a_chain_envelope_uses_bounded_numpy_data(
    tmp_path: Path,
    case: str,
) -> None:
    chain = np.array([[["mode", "ft"]]], dtype=object)
    payload = io.BytesIO()
    if case == "value":
        np.lib.format.write_array_header_1_0(
            payload,
            {"descr": "|O", "fortran_order": False, "shape": (2,)},
        )
        pickle.dump(["invalid", "object"], payload)
    else:
        np.lib.format.write_array(
            payload,
            np.arange(2) if case == "numeric" else chain,
            version=(2, 0)
            if case == "version2"
            else (1, 0)
            if case == "numeric"
            else (3, 0),
            allow_pickle=True,
        )
    path = tmp_path / "chains.npz"
    with ZipFile(path, "w") as archive:
        archive.writestr("chains.npy", payload.getvalue())
        for name, value in (
            ("alpha", np.array(80)),
            ("k_0_0", np.arange(8)),
            ("l_0_0", np.zeros((8, 6), np.float32)),
        ):
            array = io.BytesIO()
            np.save(array, value, allow_pickle=False)
            archive.writestr(name + ".npy", array.getvalue())
    seal = hashlib.sha256(path.read_bytes()).hexdigest()
    if case == "version2":
        assert StageA.load(path, seal).chains == ((("mode", "ft"),),)
    else:
        with pytest.raises(
            (ValueError, TypeError),
            match=r"format|object array|NumPy array",
        ):
            StageA.load(path, seal)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
