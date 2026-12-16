"""Checks for the chemistry module."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import patch

import importlib
import math
import sys

from pyarrow import Table, parquet
from treekle import ReadError, json_dumps

import numpy as np
import pytest

from priml.baselines.casmi2026.chemistry import (
    CandidatePool,
    ChemicalTable,
    IdentityTable,
    MainSearch,
    OfficialIdentity,
    PeakStore,
    SecondSearch,
    SpectralLibrary,
    clean_block,
    clean_main,
    instrument_family,
    merge_main,
)
from priml.baselines.casmi2026.isolated import IDENTITY_RDKIT, SIMULATOR_RDKIT
from priml.baselines.casmi2026.testing import (
    identity_fingerprints,
    identity_rows,
    write_identity,
)


if TYPE_CHECKING:
    from types import ModuleType


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_complete_numeric_chemical_assets_and_selected_bit_order(
    tmp_path: Path,
) -> None:
    parquet.write_table(
        Table.from_pydict(
            {
                "input_smiles": ["CCO", "OCC", "bad"],
                "smiles": ["CCO", "CCO", ""],
                "valid": [True, True, False],
                "formula": ["C2H6O", "C2H6O", ""],
                "mass": [46.041864812, 46.041864812, float("nan")],
                "heavy_atoms": np.array([3, 3, 0], dtype=np.int32),
                "key": ["engine", "engine", ""],
                "raw_key": ["raw", "raw", ""],
                "metric_key": ["metric", "metric", ""],
                "composition": ['[["C",2],["O",1]]', '[["C",2],["O",1]]', "[]"],
            },
        ),
        tmp_path / "structures.parquet",
    )
    np.save(
        tmp_path / "raw_fp.npy",
        np.array([[132, 128], [132, 128], [0, 0]], np.uint8),
    )
    (tmp_path / "fingerprint_bits.txt").write_text("9\n")
    table = ChemicalTable.load(tmp_path)
    assert table.input_smiles == ("CCO", "OCC", "bad")
    assert table.smiles == ("CCO", "CCO", "")
    assert table.formula == ("C2H6O", "C2H6O", "")
    assert table.keys == ("engine", "engine", "")
    assert table.raw_keys == ("raw", "raw", "")
    assert table.metric_keys == ("metric", "metric", "")
    assert table.compositions == ((("C", 2), ("O", 1)), (("C", 2), ("O", 1)), ())
    np.testing.assert_array_equal(table.valid, [True, True, False])
    np.testing.assert_array_equal(
        table.mass,
        [46.041864812, 46.041864812, float("nan")],
    )
    np.testing.assert_array_equal(table.heavy_atoms, np.array([3, 3, 0], np.int32))
    assert table.mass.dtype == np.float64
    assert table.heavy_atoms.dtype == np.int32
    assert table.raw_bits == 9
    assert table.metric_identity("CCO") == ("metric", (("C", 2), ("O", 1)))
    assert table.metric_identity("OCC") == table.metric_identity("CCO")
    assert table.metric_identity("bad") is None
    with pytest.raises(KeyError, match="CN"):
        table.metric_identity("CN")
    np.testing.assert_array_equal(
        table.fingerprints(
            np.array([1, 2, 0], np.int64),
            np.array([8, 0, 5], np.int64),
        ),
        [[1, 1, 1], [0, 0, 0], [1, 1, 1]],
    )
    for bits in ([-1], [9]):
        with pytest.raises(
            ValueError,
            match="Selected fingerprint bits exceed the generated layout",
        ):
            table.fingerprints(np.array([0], np.int64), np.array(bits, np.int64))
    # ChemicalTable.load must reject two fingerprint rows for three molecules.
    np.save(tmp_path / "raw_fp.npy", np.zeros((2, 2), np.uint8))
    with pytest.raises(
        ValueError,
        match=r"^Generated fingerprint shape differs from metadata\.$",
    ):
        ChemicalTable.load(tmp_path)
    # ChemicalTable.load requires two packed bytes for the declared nine bits.
    np.save(tmp_path / "raw_fp.npy", np.zeros((3, 3), np.uint8))
    with pytest.raises(
        ValueError,
        match=r"^Generated fingerprint shape differs from metadata\.$",
    ):
        ChemicalTable.load(tmp_path)
    (tmp_path / "fingerprint_bits.txt").write_text("0\n")
    with pytest.raises(
        ValueError,
        match=r"^Generated fingerprint width must be positive\.$",
    ):
        ChemicalTable.load(tmp_path)
    for width in (1, 8):
        (tmp_path / "fingerprint_bits.txt").write_text(f"{width}\n")
        # ChemicalTable.load packs widths one through eight into one byte.
        np.save(tmp_path / "raw_fp.npy", np.zeros((3, 1), np.uint8))
        assert ChemicalTable.load(tmp_path).raw_bits == width
    empty = parquet.read_table(tmp_path / "structures.parquet").slice(0, 0)
    parquet.write_table(empty, tmp_path / "structures.parquet")
    # ChemicalTable.load accepts an empty molecule table with one packed byte.
    np.save(tmp_path / "raw_fp.npy", np.zeros((0, 1), np.uint8))
    assert ChemicalTable.load(tmp_path).valid.dtype == np.bool_


def test_clean_block_keeps_the_strongest_ties_in_encounter_order() -> None:
    values = np.arange(19, dtype=np.float64)
    offsets, mz, intensity = clean_block(
        np.array([0, 19], dtype=np.int64),
        mz=values % 5 + 1,
        intensity=values % 3 + 1,
        precursor=np.array([20.0]),
        floor=0.001,
        topk=7,
        over=2.0,
    )
    np.testing.assert_array_equal(offsets, [0, 7])
    np.testing.assert_array_equal(mz, np.array([1, 2, 2, 3, 3, 4, 5], np.float32))
    np.testing.assert_array_equal(
        intensity,
        np.array([1, 2 / 3, 1, 1, 1, 1, 1], np.float32),
    )


def test_instrument_labels_map_to_the_six_main_engine_families() -> None:
    labels = (
        None,
        np.nan,
        3,
        "timsTOF",
        "ftms",
        "itft",
        "Exactive",
        "FT-ICR",
        "fticr",
        "QTOF",
        "trap",
        "lit",
        "quattro",
        "triple",
        "unmapped",
        "Orbitrap TOF",
    )
    assert [instrument_family(label) for label in labels] == [
        5,
        5,
        5,
        0,
        1,
        1,
        1,
        1,
        1,
        2,
        3,
        3,
        4,
        4,
        5,
        1,
    ]


def test_cleaning_keeps_finite_peaks_and_an_empty_block() -> None:
    offsets, mz, intensity = clean_block(
        np.array([0, 3], dtype=np.int64),
        mz=np.array([1.0, 2.0, np.nan]),
        intensity=np.array([2.0, np.nan, 4.0]),
        precursor=np.array([20.0]),
        floor=0.001,
        topk=512,
        over=2.0,
    )
    np.testing.assert_array_equal(offsets, [0, 1])
    np.testing.assert_array_equal(mz, np.array([1.0], np.float32))
    np.testing.assert_array_equal(intensity, np.array([1.0], np.float32))
    offsets, mz, intensity = clean_block(
        np.array([0], dtype=np.int64),
        mz=np.array([], dtype=np.float64),
        intensity=np.array([], dtype=np.float64),
        precursor=np.array([], dtype=np.float64),
        floor=0.001,
        topk=512,
        over=2.0,
    )
    np.testing.assert_array_equal(offsets, [0])
    assert mz.dtype == intensity.dtype == np.float32
    assert mz.shape == intensity.shape == (0,)


def observe_identity(table: IdentityTable) -> list[tuple[object, ...]]:
    """Read every staged identity row back through the public native lookups."""
    observed: list[tuple[object, ...]] = []
    for expected in identity_rows():
        value = expected["smiles"]
        row = table.for_smiles(value)
        standardized = table.standardize(value)
        fingerprint = (
            table.fingerprint(standardized) if standardized is not None else None
        )
        observed.append(
            (
                row["smiles"],
                standardized,
                table.key(value),
                row["standard_key"],
                table.formula(value),
                json_dumps(table.identity(value), separators=(",", ":")),
                row["standard_metric"],
                table.properties(standardized) if standardized is not None else None,
                None if fingerprint is None else fingerprint.tolist(),
            ),
        )
    return observed


def staged_identity() -> list[tuple[object, ...]]:
    """Return what ``observe_identity`` reads back from the staged identity rows."""
    fingerprints = identity_fingerprints()
    return [
        (
            row["smiles"],
            row["standardized"],
            row["key"],
            row["standard_key"],
            row["formula"],
            row["metric"],
            row["standard_metric"],
            (row["standard_formula"], row["standard_mass"], row["standard_heavy"])
            if row["properties_valid"]
            else None,
            fingerprints.take(index, axis=0).tolist()
            if row["fingerprint_valid"]
            else None,
        )
        for index, row in enumerate(identity_rows())
    ]


def test_complete_identity_and_product_table_without_rdkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    write_identity(tmp_path)
    table = IdentityTable.Config(working_dir=tmp_path).make()
    assert observe_identity(table) == staged_identity()
    for row in identity_rows():
        standardized = row["standardized"]
        if standardized is not None:
            fingerprint = table.fingerprint(standardized)
            if fingerprint is not None:
                assert not fingerprint.flags.writeable
            assert table.key(standardized) == row["standard_key"]
            assert table.formula(standardized) == row["standard_formula"]
            assert (
                json_dumps(table.identity(standardized), separators=(",", ":"))
                == row["standard_metric"]
            )
    assert table.key("*C") is None
    assert table.fingerprint("*C") is not None
    assert table.identity("*C") is None
    assert table.fingerprint("") is not None
    assert table.properties("") is not None
    for lookup in (
        table.for_smiles,
        table.standardize,
        table.key,
        table.formula,
        table.identity,
        table.properties,
        table.fingerprint,
    ):
        with pytest.raises(KeyError, match=r"^'unstaged'$"):
            lookup("unstaged")


def test_identity_rows_preserve_first_duplicate_and_reject_malformed_layouts(
    tmp_path: Path,
) -> None:
    write_identity(tmp_path)
    rows = identity_rows()
    rows[1] = rows[0].copy()
    rows[1].update(key="second", standard_key="second")
    parquet.write_table(
        Table.from_pylist([dict(row) for row in rows]),
        tmp_path / "molecules.parquet",
    )
    table = IdentityTable.Config(working_dir=tmp_path).make()
    assert table.key(rows[0]["smiles"]) == rows[0]["key"]
    np.save(tmp_path / "fingerprints.npy", np.zeros((8, 2069), np.int8))
    with pytest.raises(TypeError, match=r"expected uint8, got int8\.$"):
        IdentityTable.Config(working_dir=tmp_path).make()
    for malformed in (
        np.zeros(2069, np.uint8),
        np.zeros((7, 2069), np.uint8),
        np.zeros((8, 2068), np.uint8),
    ):
        np.save(tmp_path / "fingerprints.npy", malformed)
        with pytest.raises(
            ValueError,
            match=r"^Identity fingerprints require complete U8\[rows,2069\] layout\.$",
        ):
            IdentityTable.Config(working_dir=tmp_path).make()
    write_identity(tmp_path)
    for header in (
        {"format_version": 2, "rdkit": IDENTITY_RDKIT, "raw_bits": 16_551},
        {"format_version": 1, "rdkit": SIMULATOR_RDKIT, "raw_bits": 16_551},
        {"format_version": 1, "rdkit": IDENTITY_RDKIT, "raw_bits": 16_552},
    ):
        (tmp_path / "manifest.json").write_text(json_dumps(header))
        with pytest.raises(
            ValueError,
            match=r"^Identity data requires format 1, RDKit 2026\.03\.3 and 16551 bits\.$",
        ):
            IdentityTable.Config(working_dir=tmp_path).make()
    (tmp_path / "manifest.json").write_text(
        f'{{"format_version":true,"rdkit":"{IDENTITY_RDKIT}","raw_bits":16551}}',
    )
    with pytest.raises(ReadError):
        IdentityTable.Config(working_dir=tmp_path).make()


def test_identity_types_partial_failures_and_restricted_numpy_loading(
    tmp_path: Path,
) -> None:
    for field in ("metric", "standard_metric"):
        write_identity(tmp_path)
        rows = [dict(row) for row in identity_rows()]
        rows[0][field] = json_dumps((123, ()))
        parquet.write_table(Table.from_pylist(rows), tmp_path / "molecules.parquet")
        with pytest.raises(ReadError):
            IdentityTable.Config(working_dir=tmp_path).make()
    write_identity(tmp_path)
    rows = [dict(row) for row in identity_rows()]
    rows[0].update(properties_valid=False, fingerprint_valid=False)
    parquet.write_table(Table.from_pylist(rows), tmp_path / "molecules.parquet")
    table = IdentityTable.Config(working_dir=tmp_path).make()
    standardized = table.for_smiles(identity_rows()[0]["smiles"])["standardized"]
    assert standardized is not None
    assert table.properties(standardized) is None
    assert table.fingerprint(standardized) is None
    assert table.identity(standardized) is not None
    (tmp_path / "fingerprints.npy").write_bytes(b"\x80\x04K\x01.")
    with pytest.raises(ValueError, match=r"pickled.*data"):
        IdentityTable.Config(working_dir=tmp_path).make()


def test_complete_provided_pool_and_library_state(tmp_path: Path) -> None:
    counts = np.array([3, 7, 4, 5, 7, 1, 6, 4, 5], dtype=np.int32)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.save(tmp_path / "spec_off.npy", offsets)
    np.save(
        tmp_path / "spec_mz.npy",
        np.arange(offsets.item(-1), dtype=np.float32) / 8 + 10,
    )
    np.save(
        tmp_path / "spec_it.npy",
        (np.arange(offsets.item(-1), dtype=np.float32) % 5 + 1) / 5,
    )
    parquet.write_table(
        Table.from_pydict(
            {
                "sid": [0, 1, 2, 3, 4],
                "mass": [100.0, 100.001, 99.999, 150.0, 300.0],
                "key": ["a", "b", "c", "d", "e"],
                "smiles": ["C", "CC", "CCC", "O", "N"],
            },
        ),
        where=tmp_path / "train_structs.parquet",
    )
    parquet.write_table(
        Table.from_pydict(
            {
                "sid": [0, 0, 1, 2, 3, 4, -1, 1, 2],
                "lib": np.arange(9, dtype=np.int8) % 3,
                "mode": [1, 1, -1, 1, -1, 1, -1, 1, 1],
                "instr": np.arange(9, dtype=np.int8) % 6,
                "adduct_ix": np.arange(9, dtype=np.int16),
                "precursor_mz": np.arange(9, dtype=np.float64) / 8 + 101,
                "n_clean": counts,
            },
        ),
        where=tmp_path / "spec_meta.parquet",
    )
    formulas = [
        "C2H6O",
        "H2O",
        "C+H-2",
        "+",
        "C0H0",
        "CH4Na",
        "C(OH)2",
        "X2",
        "Cl2BrFI",
    ]
    parquet.write_table(
        Table.from_pydict(
            {
                "mass": [
                    99.999,
                    100.0,
                    100.001,
                    130.0,
                    150.0,
                    170.0,
                    200.0,
                    300.0,
                    400.0,
                ],
                "key": ["a", "b", "a", "d", "e", "f", "g", "h", "i"],
                "smiles": ["C", "CC", "CCC", "O", "N", "CO", "CN", "Cl", "Br"],
                "formula": formulas,
                "n_heavy": np.arange(9, dtype=np.int32) + 1,
                "src": np.arange(9, dtype=np.int8) % 3,
                "train_sid": [0, 1, 2, -1, -1, 3, 4, -1, -1],
            },
        ),
        where=tmp_path / "pool_meta.parquet",
    )
    np.save(tmp_path / "fp_bits.npy", np.arange(9, dtype=np.int64) * 3)
    np.save(tmp_path / "pool_fp.npy", np.arange(18, dtype=np.uint8).reshape(9, 2) * 13)
    np.save(tmp_path / "pool_frag_off.npy", np.arange(10, dtype=np.int64) * 2)
    np.save(tmp_path / "pool_frag_mass.npy", np.arange(18, dtype=np.float32) / 9 + 1)
    library = SpectralLibrary.load(tmp_path)
    pool = CandidatePool.load(tmp_path)
    assert library.keys == ("a", "b", "c", "d", "e")
    assert library.smiles == ("C", "CC", "CCC", "O", "N")
    assert pool.keys == ("a", "b", "a", "d", "e", "f", "g", "h", "i")
    assert pool.smiles == ("C", "CC", "CCC", "O", "N", "CO", "CN", "Cl", "Br")
    assert pool.formulas == tuple(formulas)
    assert library.offsets.tolist() == [0, *np.cumsum(counts).tolist()]
    assert library.mass.tolist() == [
        100.0,
        100.0,
        100.001,
        99.999,
        150.0,
        300.0,
        300.0,
        100.001,
        99.999,
    ]
    assert library.order.tolist() == [3, 8, 0, 1, 2, 7, 4, 5, 6]
    assert np.array_equal(library.mass_sorted, np.sort(library.mass))
    assert library.mode.dtype == np.int8
    assert library.adduct.dtype == np.int16
    excluded = np.isin(np.arange(9), [1, 3])
    near = library.window(100.0, ppm=20.0)
    assert near.tolist() == [3, 8, 0, 1, 2, 7]
    assert library.window(100.0, ppm=20.0, mode=1).tolist() == [3, 8, 0, 1, 7]
    assert library.window(100.0, ppm=20.0, mode=-1).tolist() == [2]
    assert library.window(100.0, ppm=20.0, excluded=excluded).tolist() == [8, 0, 2, 7]
    assert library.window(300.0, ppm=10.0, excluded=excluded).tolist() == [5, 6]
    assert not len(library.window(40.0, ppm=10.0, mode=1))
    assert pool.window(100.0, ppm=20.0).tolist() == [0, 1, 2]
    assert pool.window(150.0, ppm=10.0).tolist() == [4]
    default = library.representatives()
    assert default.indices.tolist() == [3, 1, 2, 7, 4, 6, 5]
    assert default.sid.tolist() == [2, 0, 1, 1, 3, -1, 4]
    assert default.mode.tolist() == [1, 1, -1, 1, -1, -1, 1]
    assert default.mass.tolist() == library.mass[default.indices].tolist()
    restricted = library.representatives(excluded=excluded, key="excluded")
    assert restricted.indices.tolist() == [8, 0, 2, 7, 4, 6, 5]
    everything = np.ones(9, dtype=np.bool_)
    assert not len(library.representatives(excluded=everything, key="empty").indices)
    assert library.representatives(excluded=everything) is default
    assert pool.fingerprints(np.array([8, 1, 2, 1], dtype=np.int64)).tolist() == [
        [1, 1, 0, 1, 0, 0, 0, 0, 1],
        [0, 0, 0, 1, 1, 0, 1, 0, 0],
        [0, 0, 1, 1, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 1, 0, 0],
    ]
    assert list(pool.key_to_pid.values()) == [2, 1, 3, 4, 5, 6, 7, 8]
    fragments = pool.fragments(3)
    assert fragments.dtype == np.float64
    assert fragments.tolist() == pool.fragment_mass[6:8].tolist()
    vectors = [pool.formula_vector(pid) for pid in range(9)]
    assert [None if vector is None else vector.tolist() for vector in vectors] == [
        [2, 6, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 2, 0, 1, 0, 0, 0, 0, 0, 0],
        [1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
        [0] * 10,
        [0] * 10,
        None,
        None,
        None,
        [0, 0, 0, 0, 0, 0, 1, 2, 1, 1],
    ]
    assert library.representatives().indices is library.representatives().indices
    assert pool.formula_vector(0) is pool.formula_vector(0)
    assert pool.fingerprints(np.empty(0, dtype=np.int64)).shape == (0, 9)


def test_runtime_reads_all_staged_identities_without_rdkit(tmp_path: Path) -> None:
    valid: dict[str, tuple[str, float, int, str, tuple[tuple[str, int], ...]]] = {
        "CCO": ("C2H6O", 46.041864812, 3, "LFQSCWFLJHTTHZ", (("C", 2), ("O", 1))),
        "O=c1cccc[nH]1": (
            "C5H5NO",
            95.03711378,
            7,
            "UBQKCCHYAOITMY",
            (("C", 5), ("N", 1), ("O", 1)),
        ),
        "C[C@H](O)F": (
            "C2H5FO",
            64.032443,
            4,
            "OGBOTYGRYZDLMG",
            (("C", 2), ("F", 1), ("O", 1)),
        ),
        "[13CH3]CO": ("C2H6O", 47.045219652, 3, "LFQSCWFLJHTTHZ", (("C", 2), ("O", 1))),
        "CCO.[Na+]": (
            "C2H6NaO+",
            69.03108551209,
            4,
            "CDPFDOHSBWKTDU",
            (("C", 2), ("Na", 1), ("O", 1)),
        ),
        "[NH4+]": ("H4N+", 18.03382554809, 1, "QGZKDVFQNNGYKY", (("N", 1),)),
    }
    structures = (*valid, "not-smiles")
    prepared = [valid.get(smiles) for smiles in structures]
    identities = [None if row is None else (row[3], row[4]) for row in prepared]
    parquet.write_table(
        Table.from_pydict(
            {
                "input_smiles": list(structures),
                "smiles": [smiles if smiles in valid else "" for smiles in structures],
                "valid": [row is not None for row in prepared],
                "formula": [row[0] if row else "" for row in prepared],
                "mass": [row[1] if row else float("nan") for row in prepared],
                "heavy_atoms": [row[2] if row else 0 for row in prepared],
                "key": [row[3] if row else "" for row in prepared],
                "raw_key": [row[3] if row else "" for row in prepared],
                "metric_key": [row[3] if row else "" for row in prepared],
                "composition": [json_dumps(row[4] if row else ()) for row in prepared],
            },
        ),
        tmp_path / "structures.parquet",
    )
    np.save(tmp_path / "raw_fp.npy", np.zeros((7, (16_551 + 7) // 8), np.uint8))
    (tmp_path / "fingerprint_bits.txt").write_text("16551\n")
    (tmp_path / "manifest.json").write_text(f'{{"rdkit":"{IDENTITY_RDKIT}"}}\n')
    original_import = importlib.import_module

    def no_rdkit(name: str, package: str | None = None) -> ModuleType:
        if name.startswith("rdkit"):
            raise AssertionError("Runtime attempted an RDKit import.")
        return original_import(name, package)

    config = OfficialIdentity.Config()
    config.working_dir = tmp_path
    with patch("importlib.import_module", side_effect=no_rdkit):
        lookup = config.make()
        assert [lookup(smiles) for smiles in structures] == identities
        with pytest.raises(KeyError, match="unprepared"):
            lookup("unprepared")


def test_wrong_prepared_chemistry_version_is_rejected_before_loading(
    tmp_path: Path,
) -> None:
    (tmp_path / "manifest.json").write_text(f'{{"rdkit":"{SIMULATOR_RDKIT}"}}\n')
    config = OfficialIdentity.Config()
    config.working_dir = tmp_path
    with pytest.raises(
        ValueError,
        match=rf"^Official identity data requires RDKit {IDENTITY_RDKIT}; got {SIMULATOR_RDKIT}\.$",
    ):
        config.make()


@pytest.mark.parametrize("manifest", ["null", "[]", '{"rdkit":7}'])
def test_identity_provenance_requires_the_declared_schema(
    tmp_path: Path,
    manifest: str,
) -> None:
    (tmp_path / "manifest.json").write_text(manifest)
    config = OfficialIdentity.Config()
    config.working_dir = tmp_path
    with pytest.raises(ReadError):
        config.make()


def search_store() -> PeakStore:
    """Hold an exact copy, a disjoint pair, a silent pair, no peaks and a +10 copy."""
    masses: tuple[list[int], ...] = (
        [10, 20, 30],
        [110, 120],
        [10, 20],
        [],
        [20, 30, 40],
    )
    intensity: tuple[list[int], ...] = ([1, 1, 1], [1, 1], [0, 0], [], [1, 1, 1])
    return PeakStore(
        offsets=np.concatenate([[0], np.cumsum([len(row) for row in masses])]).astype(
            np.int64,
        ),
        mz=np.concatenate([np.array(row, np.float32) for row in masses]),
        intensity=np.concatenate([np.array(row, np.float32) for row in intensity]),
    )


def test_main_search_scores_exact_disjoint_silent_and_shifted_rows() -> None:
    store = search_store()
    search = MainSearch.Config().make()
    query = (np.array([10.0, 20.0, 30.0]), np.ones(3))
    candidates = np.arange(5, dtype=np.int64)
    direct = search.score(query, store=store, candidates=candidates)
    assert direct.dtype == np.float32
    assert direct.item(0) == 1.0
    assert 0 <= direct.item(1) < 1e-12
    assert direct.tolist()[2:4] == [0.0, 0.0]
    assert direct.item(4) == np.float32(2 / 3)
    hybrid = search.score(
        query,
        store=store,
        candidates=candidates,
        shifts=np.array([5e-5, -100.0, 0.0, 0.0, 0.0]),
    )
    assert hybrid.item(0) == direct.item(0)
    assert np.array_equal(hybrid[2:], direct[2:])
    mixture = 5 / 6 * math.log(12 / 5) + math.log(6) / 6
    assert hybrid.item(1) == np.float32((math.log(6) - 2 * mixture) / math.log(4) + 1)
    pair = (np.array([10.0, 20.0]), np.ones(2))
    cosine = search.score(pair, store=store, candidates=candidates, cosine=True)
    assert cosine.tolist() == [
        float(np.float32(cast(float, (2 / 3) ** 0.5))),
        0.0,
        0.0,
        0.0,
        float(np.float32(6**-0.5)),
    ]
    silent = (np.zeros(0), np.zeros(0))
    assert not search.score(silent, store=store, candidates=candidates).any()
    assert not search.score(
        silent,
        store=store,
        candidates=candidates,
        cosine=True,
    ).any()
    assert not search.score(
        silent,
        store=store,
        candidates=candidates,
        shifts=np.full(5, -10.0),
    ).any()


def test_second_search_keeps_encounter_order_and_takes_the_better_shift() -> None:
    store = search_store()
    search = SecondSearch.Config().make()
    capped = SecondSearch.Config(max_peaks=2).make()
    mz, weights = capped.prepare(
        (np.array([30, 10, 20, 40], np.float32), np.array([1, 4, 2, 3], np.float32)),
    )
    assert mz.tolist() == [10.0, 40.0]
    assert weights.dtype == np.float32
    assert weights.item(0) > weights.item(1) > 0
    query = search.prepare(store.row(0))
    candidates = np.arange(5, dtype=np.int64)
    direct = search.score(query, store=store, candidates=candidates)
    assert direct.item(0) == direct.max()
    assert direct.tolist()[2:4] == [0.0, 0.0]
    shifts = np.array([5e-4, -100.0, 0.0, 0.0, -10.0], np.float32)
    shifted = search.score(query, store=store, candidates=candidates, shifts=shifts)
    assert shifted.item(0) == direct.item(0)
    assert bool((shifted >= direct).all())
    assert shifted.item(4) > direct.item(4)
    cleaned = search.clean_store(store, indices=candidates)
    assert cleaned.offsets.tolist() == [0, 3, 5, 5, 5, 8]
    assert np.array_equal(
        search.score_prepared(query, store=cleaned, start=1, stop=5, shifts=shifts[1:]),
        search.score(query, store=store, candidates=candidates[1:], shifts=shifts[1:]),
    )
    empty = search.clean_store(store, indices=np.empty(0, dtype=np.int64))
    assert empty.offsets.tolist() == [0]
    assert empty.mz.shape == empty.intensity.shape == (0,)


def test_merging_keeps_the_stronger_near_duplicate_then_caps_by_intensity() -> None:
    later = [[float(np.float32(10.004)), 20.0], [0.5, 1.0]]
    assert _merged([([10, 10.004, 20], [1, 2, 4])]) == later
    assert _merged([([10, 10.004], [2, 1])]) == [[10.0], [1.0]]
    assert _merged([([10], [2]), ([10.003, 30], [4, 8])]) == [[10.0, 30.0], [1.0, 1.0]]
    assert _merged([([10, 20, 30], [1, 3, 2])], maximum=1) == [[20.0], [1.0]]
    assert _merged([([3, 4], [0, 0])]) == _merged([]) == [[], []]


def _merged(
    spectra: list[tuple[list[float], list[float]]],
    maximum: int | None = None,
) -> list[list[float]]:
    """Merge plain spectra and return float32 masses and intensities as lists."""
    merged = merge_main(
        [
            (np.array(mz, np.float64), np.array(intensity, np.float64))
            for mz, intensity in spectra
        ],
        tolerance=0.005,
        max_peaks=maximum,
    )
    assert merged[0].dtype == merged[1].dtype == np.float32
    return [merged[0].tolist(), merged[1].tolist()]


def test_complete_query_cleaning_keeps_stable_peak_orders() -> None:
    cases: tuple[tuple[list[float], list[float], float, float, int, float], ...] = (
        ([], [], 100.0, 0.001, 512, 2.0),
        ([10.0, 20.0], [0.0, -1.0], 100.0, 0.001, 512, 2.0),
        (
            [-2.0, 0.0, 10.0, 20.0, 103.0],
            [1000.0, 900.0, 2.0, 1.0, 2000.0],
            100.0,
            0.001,
            512,
            2.0,
        ),
        (
            [102.0, 102.000001, 100.0, 1.0],
            [7.0, 10.0, 1.0, 0.0069999],
            100.0,
            0.001,
            512,
            2.0,
        ),
        ([40.0 - index for index in range(40)], [1.0] * 40, 100.0, 0.001, 7, 2.0),
        (
            [20.0, 10.0, 20.0, 20.0, 10.0, 30.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            100.0,
            0.0,
            4,
            2.0,
        ),
        ([10.0, 20.0, 30.0], [1.0, 2.0, 3.0], float("nan"), 0.001, 512, 2.0),
        (
            [11.0, 15.0, 10.0, 14.0, 12.0, 13.0],
            [1.0, 4.0, 2.0, 3.0, 1.0, 2.0],
            10.0,
            0.5,
            2,
            4.0,
        ),
    )
    expected: tuple[tuple[list[float], list[float]], ...] = (
        ([], []),
        ([], []),
        ([10.0, 20.0], [0.002, 0.001]),
        ([100.0, 102.0], [1 / 7, 1.0]),
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], [1.0] * 7),
        ([10.0, 20.0, 20.0, 30.0], [5 / 6, 3 / 6, 4 / 6, 1.0]),
        ([], []),
        ([13.0, 14.0], [2 / 3, 1.0]),
    )
    for case, peaks in zip(cases, expected, strict=True):
        mass, intensity, precursor, floor, maximum, over = case
        actual = clean_main(
            (np.array(mass, np.float64), np.array(intensity, np.float64)),
            precursor=precursor,
            floor=floor,
            max_peaks=maximum,
            over=over,
        )
        assert actual[0].dtype == actual[1].dtype == np.float32
        np.testing.assert_array_equal(actual[0], np.array(peaks[0], np.float32))
        np.testing.assert_array_equal(actual[1], np.array(peaks[1], np.float32))


def test_main_preparation_normalizes_reweights_low_entropy_and_caps_peaks() -> None:
    linear = MainSearch.Config(entropy_weight=False)
    assert _prepared([3.0, 1.0], linear) == [[10, 11], [0.75, 0.25]]
    assert _prepared(
        [4.0, 1.0],
        MainSearch.Config(entropy_weight=False, power=0.5),
    ) == [[10, 11], [2 / 3, 1 / 3]]
    assert _prepared([1.0] * 21, MainSearch.Config()) == [
        list(range(10, 31)),
        [1 / 21] * 21,
    ]
    assert _prepared([1.0, 0.5, 0.2, 0.1], MainSearch.Config(floor=0.5))[0] == [10, 11]
    assert _prepared([0.2, 1.0, 0.5], MainSearch.Config(max_peaks=2))[0] == [11, 12]
    assert _prepared([0.0, 0.0], MainSearch.Config()) == [[], []]
    assert _prepared([], MainSearch.Config()) == [[], []]


def _prepared(intensity: list[float], config: MainSearch.Config) -> list[list[float]]:
    """Prepare peaks at masses 10, 11, ... and return masses and weights as lists."""
    values = np.array(intensity, np.float64)
    mass = np.arange(len(values), dtype=np.float64) + 10
    mz, weights = config.make().prepare((mass, values))
    return [mz.tolist(), weights.tolist()]


def test_low_entropy_reweighting_gives_both_engines_the_closed_form_shares() -> None:
    exponent = 0.25 + (math.log(4) - 0.75 * math.log(3)) / 4
    weak = 1 / (1 + 3**exponent)
    mass = np.array([10.0, 11.0])
    main = MainSearch.Config().make().prepare((mass, np.array([3.0, 1.0])))[1]
    # Both the weak weight and this closed form sit about 1 ulp from the exact share.
    assert main.tolist() == pytest.approx([1 - weak, weak], rel=1e-15, abs=0)
    second = (
        SecondSearch.Config()
        .make()
        .prepare((mass.astype(np.float32), np.array([3.0, 1.0], np.float32)))[1]
    )
    assert second.tolist() == np.array([1 - weak, weak], np.float32).tolist()


def test_unmatched_query_peaks_enter_both_mixtures_at_their_own_weight() -> None:
    query = (np.array([10.0, 20.0]), np.array([1.0, 1.0]))
    shifted = PeakStore(
        offsets=np.array([0, 1], np.int64),
        mz=np.array([15.0], np.float32),
        intensity=np.array([1.0], np.float32),
    )
    rows = np.array([0], np.int64)
    expected = [float(np.float32(0.75 * math.log2(3) - 0.5))]
    main = MainSearch.Config().make()
    hybrid = main.score(query, store=shifted, candidates=rows, shifts=np.array([5.0]))
    assert hybrid.tolist() == expected
    direct = replace(shifted, mz=np.array([10.0], np.float32))
    assert (
        main.score(query, store=direct, candidates=rows, shifts=np.array([10.0]))
    ).tolist() == expected
    search = SecondSearch.Config().make()
    prepared = search.prepare(
        (query[0].astype(np.float32), query[1].astype(np.float32)),
    )
    assert search.score(prepared, store=direct, candidates=rows).tolist() == expected
    assert (
        search.score(
            prepared,
            store=shifted,
            candidates=rows,
            shifts=np.array([5.0], np.float32),
        ).tolist()
        == expected
    )


def test_prepared_spectra_compare_without_narrowing_to_float32() -> None:
    search = MainSearch.Config().make()
    peaks = (np.array([100.0, 200.0, 300.0]), np.array([1.0, 0.5, 0.25]))
    other = (np.array([150.0, 250.0]), np.array([1.0, 1.0]))
    query, same, different = (
        search.prepare(spectrum) for spectrum in (peaks, peaks, other)
    )
    assert search.similarity(query, same) == pytest.approx(1.0, abs=1e-12)
    assert search.similarity(query, different) == math.ulp(1.0)


def test_prepared_similarity_clips_a_rounded_excess_to_one() -> None:
    search = MainSearch.Config().make()
    masses = np.array([100.0, 200.0])
    query = search.prepare((masses, np.array([6.0, 2.0])))
    near = search.prepare((masses, np.array([6.0, 2.0 + 2.0**-31])))
    assert search.similarity(query, near) == 1.0


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
