"""Checks for the data module."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast
from unittest.mock import patch

import hashlib
import json
import sys

from pyarrow import Table, parquet
from treekle import from_plain, json_dumps, json_loads

import numpy as np
import pytest
import torch

from priml.baselines.casmi2026 import data as data_module
from priml.baselines.casmi2026.data import (
    SpectrumData,
    TrainingPreparation,
    build_spectral_cache,
    molecule_bucket,
    prepare_data,
)
from priml.baselines.casmi2026.testing import identity_rows, write_identity


if TYPE_CHECKING:
    from numpy.typing import NDArray


_CWD: Final[Path] = Path(__file__).resolve().parent


def cache(root: Path) -> SpectrumData.Config:
    """Write a deterministic, tiny public-cache schema with repeated molecules."""
    np.save(root / "spec_off.npy", np.arange(9, dtype=np.int64) * 5)
    np.save(root / "spec_mz.npy", np.arange(40, dtype=np.float32) + 20)
    np.save(root / "spec_it.npy", np.arange(40, dtype=np.float32))
    np.save(
        root / "train_fp_sel.npy",
        # Source pool_fp/train_fp_sel stores eight fingerprint bits per packed byte.
        np.array([[42], [55], [27], [39]], dtype=np.uint8),
    )
    np.save(root / "fp_bits.npy", np.arange(7, dtype=np.int64))
    parquet.write_table(
        Table.from_pydict(
            {"sid": [0, 1, 2, 3], "metric_identity": ["a", "b", "c", "d"]},
        ),
        where=root / "train_metric_structs.parquet",
    )
    parquet.write_table(
        Table.from_pydict(
            {
                "sid": np.arange(8) // 2,
                "precursor_mz": [100.0] * 8,
                "ce_mean": [10.0, np.nan] * 4,
                "ce_n": [1, 2] * 4,
                "adduct_ix": [0, 2] * 4,
                "mode": [1, -1] * 4,
                "nm": [99.0] * 8,
            },
        ),
        where=root / "spec_meta.parquet",
    )
    config = SpectrumData.Config()
    config.working_dir = root
    config.batch_size = 3
    config.validation_modulus = 2
    return config


def test_cache_split_and_exact_resume(tmp_path: Path) -> None:
    config = cache(tmp_path)
    data = config.make()
    train_sid = set(data.sids[data.train_indices.numpy()])
    eval_sid = set(data.sids[data.eval_indices.numpy()])
    assert train_sid
    assert eval_sid
    assert train_sid.isdisjoint(eval_sid)
    loader = iter(data.train_dataloader())
    first = next(loader)
    assert first["mz"].shape == (3, 5)
    assert first["label"].shape == (3, 7)
    snapshot = data.state_dict()
    restored = config.make()
    restored.load_state_dict(snapshot)
    expected, actual = list(loader), list(restored.train_dataloader())
    assert len(actual) == len(expected)
    assert all(
        torch.equal(a["mz"], b["mz"]) for a, b in zip(actual, expected, strict=True)
    )
    assert data.cursor == 0
    assert data.order is None
    held_out = list(data.eval_dataloader())
    assert torch.equal(
        torch.cat([batch["sid"] for batch in held_out]),
        torch.from_numpy(data.sids[data.eval_indices.numpy()]),
    )
    assert torch.equal(
        torch.cat([batch["mz"] for batch in held_out]),
        data.collate(data.eval_indices)["mz"],
    )
    assert len(list(data.train_dataloader())) > 0


def test_empty_peak_mask_and_missing_energy(tmp_path: Path) -> None:
    config = cache(tmp_path)
    data = config.make()
    data.intensities[:] = 0
    output = data.collate(torch.tensor([0, 1, 2]))
    # SpectrumData.collate mirrors source collate's forced one-slot empty spectrum.
    assert output["pad"].shape == (3, 1)
    assert not bool(output["pad"].any())
    assert output["ce"].tolist() == [10, 0, 10]
    assert output["ce_known"].tolist() == [1, 0, 1]


def test_each_known_molecule_is_drawn_once_from_its_own_population(
    tmp_path: Path,
) -> None:
    config = cache(tmp_path)
    config.batch_size = 1
    config.validation_bucket = 1
    rows = parquet.read_table(tmp_path / "spec_meta.parquet").to_pylist()
    rows[0]["sid"] = -1
    parquet.write_table(Table.from_pylist(rows), where=tmp_path / "spec_meta.parquet")
    data = config.make()
    assert data.state_dict()["cursor"] == 0
    withheld = [molecule_bucket(key, modulus=2) == 1 for key in "abcd"]
    spectra = [(index, index // 2) for index in range(1, 8)]
    assert data.eval_indices.tolist() == [i for i, sid in spectra if withheld[sid]]
    expected = [sid for _, sid in spectra if not withheld[sid]]
    for _ in range(2):
        drawn = [batch["sid"].item() for batch in data.train_dataloader()]
        assert sorted(drawn) == expected
        assert data.state_dict()["cursor"] == 0


def test_null_measurements_collate_as_an_unknown_energy_and_mass(
    tmp_path: Path,
) -> None:
    config = cache(tmp_path)
    rows = parquet.read_table(tmp_path / "spec_meta.parquet").to_pylist()
    rows[1] |= {"ce_mean": None, "nm": None}
    parquet.write_table(Table.from_pylist(rows), where=tmp_path / "spec_meta.parquet")
    batch = config.make().collate(torch.tensor([1, 2, 3]))
    assert batch["ce"].tolist() == [0.0, 10.0, 0.0]
    np.testing.assert_array_equal(batch["neutral_mass"].numpy(), [np.nan, 99.0, 99.0])
    assert batch["neutral_mass"].dtype == torch.float64
    assert batch["valid_count"].item() == 3


def test_conditioning_inputs_are_float32(tmp_path: Path) -> None:
    batch = cache(tmp_path).make().collate(torch.tensor([1, 2, 3]))
    assert batch["mode"].tolist() == [-1.0, 1.0, -1.0]
    assert {
        tensor.dtype
        for tensor in (
            batch["prec"],
            batch["ce"],
            batch["ce_known"],
            batch["merged"],
            batch["mode"],
        )
    } == {torch.float32}


def test_collate_bounds_merged_counts_before_scaling(tmp_path: Path) -> None:
    config = cache(tmp_path)
    rows = parquet.read_table(tmp_path / "spec_meta.parquet").to_pylist()
    for row, count in zip(rows, [0, 4, 9, 1, 2, 3, 4, 5], strict=True):
        row["ce_n"] = count
    parquet.write_table(Table.from_pylist(rows), where=tmp_path / "spec_meta.parquet")

    output = config.make().collate(torch.tensor([2, 0, 1]))

    assert output["merged"].tolist() == [2.0, 0.25, 1.0]


def test_invalid_batch_geometry_and_identity_buckets(tmp_path: Path) -> None:
    config = SpectrumData.Config()
    config.working_dir = tmp_path
    config.batch_size = 0
    with pytest.raises(ValueError, match="batch_size"):
        config.make()
    assert molecule_bucket("same-molecule", modulus=10) == molecule_bucket(
        "same-molecule",
        modulus=10,
    )


@pytest.mark.parametrize("bucket", [-1, 10])
def test_invalid_validation_bucket_fails_before_loading(
    tmp_path: Path,
    bucket: int,
) -> None:
    config = SpectrumData.Config()
    config.working_dir = tmp_path
    config.validation_bucket = bucket
    with pytest.raises(ValueError, match="validation_bucket"):
        config.make()


@pytest.mark.parametrize("bucket", [0, 1])
def test_empty_required_population_is_rejected(tmp_path: Path, bucket: int) -> None:
    config = cache(tmp_path)
    parquet.write_table(
        Table.from_pydict({"sid": [0, 1, 2, 3], "metric_identity": ["a"] * 4}),
        where=tmp_path / "train_metric_structs.parquet",
    )
    config.validation_bucket = bucket
    with pytest.raises(ValueError, match="nonempty train and evaluation"):
        config.make()


def test_complete_cleaned_cache_record(tmp_path: Path) -> None:
    parquet.write_table(
        Table.from_pydict({"inchikey14": ["first", "last", "first"], "sid": [0, 1, 2]}),
        where=tmp_path / "structures.parquet",
    )
    rows = 8
    masses: list[list[float]] = [
        [-1.0, 0.0, 10.0, 20.0, 32.0, 32.001],
        [],
        [10.0, 20.0],
        [10.0, 20.0, 30.0, 40.0],
        [float(index) / 8 + 1 for index in range(530)],
        [20.0, 10.0, 10.0, 30.0],
        [0.0, -1.0, 200.0],
        [15.0, 25.0, 35.0],
    ]
    intensity: list[list[float]] = [
        [100.0, 200.0, 1.0, 0.2, 0.1999, 1000.0],
        [],
        [0.0, -1.0],
        [4.0, 8.0, 0.008, 0.00799],
        [float(index % 7 + 1) for index in range(530)],
        [3.0, 1.0, 2.0, 1.0],
        [1.0, 2.0, 3.0],
        [1.0, 0.002, 0.0009],
    ]
    raw = Table.from_pydict(
        {
            "inchikey14": ["first", "last", "missing", "first"] * 2,
            "ingest_lib": [
                "enveda-180",
                "pluskal_ms2",
                "riken",
                "gnps",
                "massbank",
                "mona",
                "spectraverse",
                "masaryk",
            ],
            "instrument_type": [
                "timsTOF",
                "QFT",
                "QTOF",
                "QIT",
                "QQQ",
                "unknown",
                None,
                "hybrid FT",
            ],
            "adduct": [
                "[M+H]+",
                "[M-H]-",
                "unknown",
                "[2M+Ca]2+",
                "[M+Na]+",
                "[M+Cl]-",
                "[M]+",
                "[M-H2O+H]+",
            ],
            "ionization_mode": ["positive", "negative", None, "positive"] * 2,
            "precursor_mz": [30.0, 50.0, 60.0, 70.0, 100.0, 50.0, 40.0, 90.0],
            "precursor_error_ppm": list(np.arange(rows, dtype=np.float64) / 3),
            "collision_energy_ev": [
                [10.0, 20.0],
                [],
                None,
                [25.0],
                [1.0, np.nan],
                [3.0, 4.0, 8.0],
                [0.0],
                [],
            ],
            "collision_energy_orig_units": ["eV"] * rows,
            "base_peak_intensity": [100.0] * rows,
            "num_peaks": [len(peaks) for peaks in masses],
            "ms2_mzs": masses,
            "ms2_normalized_intensities": intensity,
        },
    )
    parquet.write_table(raw, where=tmp_path / "train.parquet", row_group_size=3)
    output = tmp_path / "prepared"
    build_spectral_cache(
        tmp_path / "train.parquet",
        structures=tmp_path / "structures.parquet",
        output=output,
        intensity_floor=0.001,
        max_peaks=512,
        precursor_margin=2.0,
    )
    offsets, mz, it = (
        cast("NDArray[np.generic]", np.load(output / f"spec_{field}.npy"))
        for field in ("off", "mz", "it")
    )
    assert (offsets.dtype, mz.dtype, it.dtype) == (np.int64, np.float32, np.float32)
    np.testing.assert_array_equal(offsets, [0, 2, 2, 2, 5, 517, 521, 521, 523])
    kept = [index for index in range(530) if index % 7 or index >= 7 * 18]
    np.testing.assert_array_equal(
        mz,
        np.array(
            [10, 20, 10, 20, 30, *(masses[4][i] for i in kept), 10, 10, 20, 30, 15, 25],
            np.float32,
        ),
    )
    np.testing.assert_array_equal(
        it,
        np.array(
            [
                *(1 / 200, 0.2 / 200, 4 / 8, 8 / 8, 0.008 / 8),
                *((index % 7 + 1) / 7 for index in kept),
                *(1 / 3, 2 / 3, 3 / 3, 1 / 3, 1.0, 0.002),
            ],
            np.float32,
        ),
    )
    metadata = parquet.read_table(output / "spec_meta.parquet")
    assert {
        name: metadata.column(name).to_pylist() for name in metadata.column_names
    } == {
        "adduct": raw.column("adduct").to_pylist(),
        "precursor_mz": [30.0, 50.0, 60.0, 70.0, 100.0, 50.0, 40.0, 90.0],
        "precursor_error_ppm": [index / 3 for index in range(rows)],
        "collision_energy_orig_units": ["eV"] * rows,
        "base_peak_intensity": [100.0] * rows,
        "num_peaks": [6, 0, 2, 4, 530, 4, 3, 3],
        "ce_mean": [15.0, None, None, 25.0, None, 5.0, 0.0, None],
        "ce_min": [10.0, None, None, 25.0, None, 3.0, 0.0, None],
        "ce_max": [20.0, None, None, 25.0, None, 8.0, 0.0, None],
        "ce_n": [2, 0, 0, 1, 2, 3, 1, 0],
        "sid": [2, 1, -1, 2, 2, 1, -1, 2],
        "lib": [0, 1, 2, 3, 4, 5, 6, 10],
        "instr": [0, 1, 2, 3, 4, 5, 5, 1],
        "adduct_ix": [0, 6, 59, 50, 4, 9, 12, 2],
        "mode": [1, -1, -1, 1, 1, -1, -1, 1],
        "nm": [
            30.0 - 1.00727645217,
            50.0 + 1.00727645217,
            None,
            (140.0 - 39.961493820200005) / 2,
            100.0 - 22.989220701,
            50.0 - 34.969401259899996,
            40.0 + 0.0005485799,
            90.0 + 17.00328823157,
        ],
        "n_clean": [2, 0, 0, 3, 512, 4, 0, 2],
    }
    widths = {
        "sid": "int64",
        "lib": "int8",
        "instr": "int8",
        "adduct_ix": "int16",
        "mode": "int8",
        "n_clean": "int32",
        "ce_n": "int64",
    }
    assert {name: str(metadata.schema.field(name).type) for name in widths} == widths


def test_late_libraries_keep_their_codes_and_a_partial_energy_list_is_unknown(
    tmp_path: Path,
) -> None:
    parquet.write_table(
        Table.from_pydict({"inchikey14": ["k0", "k1"], "sid": [0, 1]}),
        where=tmp_path / "structures.parquet",
    )
    parquet.write_table(
        Table.from_pydict(
            raw_spectra()
            | {
                "ingest_lib": ["msdial", "drug_plus", "enveda-np-examples"],
                "collision_energy_ev": [[10.0, None], [20.0], [30.0]],
            },
        ),
        where=tmp_path / "train.parquet",
    )
    build_spectral_cache(
        tmp_path / "train.parquet",
        structures=tmp_path / "structures.parquet",
        output=tmp_path / "new" / "cache",
        intensity_floor=0.001,
        max_peaks=512,
        precursor_margin=2.0,
    )
    metadata = parquet.read_table(tmp_path / "new/cache/spec_meta.parquet")
    assert metadata.column("lib").to_pylist() == [7, 8, 9]
    assert metadata.column("ce_mean").to_pylist() == [None, 20.0, 30.0]


@pytest.mark.parametrize("protected", ["train.parquet", "structures.parquet"])
def test_the_cache_never_overwrites_its_own_inputs(
    tmp_path: Path,
    protected: str,
) -> None:
    with pytest.raises(ValueError, match="protected input"):
        build_spectral_cache(
            tmp_path / "train.parquet",
            structures=tmp_path / "structures.parquet",
            output=tmp_path / protected,
            intensity_floor=0.001,
            max_peaks=512,
            precursor_margin=2.0,
        )


def test_native_cold_cache_and_every_verified_output_without_rdkit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    config = _config(tmp_path)
    preparation = config.make()
    assert not preparation.cache_ready()
    with patch.object(data_module, "json_dumps", wraps=json_dumps) as plain:
        preparation.run()
    assert preparation.cache_ready()
    assert any(call.kwargs.get("dialect") == "python" for call in plain.call_args_list)
    receipt_text = (config.working_dir / "cache_receipt.json").read_text()
    assert (
        receipt_text
        == json.dumps(json_loads(receipt_text, dict[str, object]), indent=2) + "\n"
    )
    work = config.working_dir / "work"
    for filename in (
        "pool_meta.parquet",
        "pool_fp.npy",
        "pool_frag_off.npy",
        "pool_frag_mass.npy",
        "fp_bits.npy",
        "train_structs.parquet",
        "train_fp_sel.npy",
    ):
        assert (work / filename).is_symlink()
        assert (work / filename).read_bytes() == (config.pool / filename).read_bytes()
    for filename, expected in (
        ("spec_off.npy", [0.0, 2.0, 4.0, 6.0]),
        ("spec_mz.npy", [10.0, 20.0] * 3),
        ("spec_it.npy", [1.0, 0.5] * 3),
    ):
        actual = cast("NDArray[np.generic]", np.load(work / filename))
        np.testing.assert_array_equal(actual, expected)
    identities = config.identities.make()
    before = parquet.read_table(config.pool / "train_structs.parquet")
    after = parquet.read_table(work / "train_metric_structs.parquet")
    for name in before.column_names:
        assert before.column(name).to_pylist() == after.column(name).to_pylist()
    assert after.column("metric_identity").to_pylist() == [
        json_dumps(identities.identity(smiles), dialect="python", separators=(",", ":"))
        for smiles in cast(Sequence[str], before.column("smiles").to_pylist())
    ]
    receipt = json_loads(
        (config.working_dir / "cache_receipt.json").read_text(),
        dict[str, object],
    )
    outputs = from_plain(receipt["outputs"], dict[str, str])
    assert len(outputs) == 12
    for filename, seal in outputs.items():
        path = config.working_dir / filename
        original = path.read_bytes()
        assert seal == hashlib.sha256(original).hexdigest()
        if path.is_symlink():
            path.unlink()
        path.write_bytes(original + b"corruption")
        assert not preparation.cache_ready()
        path.write_bytes(original)
        assert preparation.cache_ready()
    with pytest.raises(
        ValueError,
        match=r"^TrainingPreparation accepts configuration fields only\.$",
    ):
        preparation.run("--truncate")


def test_input_changes_incomplete_receipts_and_owned_refresh_keep_previous_bytes(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    preparation = config.make()
    preparation.run()
    marker = config.working_dir / "work/spec_it.npy"
    marker.write_bytes(b"partial")
    assert not preparation.cache_ready()
    preparation.run()
    assert preparation.cache_ready()
    previous = list(tmp_path.glob("prepared.incomplete-*/previous/work/spec_it.npy"))
    assert len(previous) == 1
    assert previous[0].read_bytes() == b"partial"
    source = config.pool / "train_fp_sel.npy"
    original = source.read_bytes()
    source.write_bytes(original + b"changed input")
    assert not preparation.cache_ready()
    source.write_bytes(original)
    assert preparation.cache_ready()
    receipt = config.working_dir / "cache_receipt.json"
    original_receipt = receipt.read_text()
    for malformed in (
        "[]",
        '{"owner":4}',
        original_receipt.replace('"format_version": 1', '"format_version": 2'),
    ):
        receipt.write_text(malformed)
        assert not preparation.cache_ready()
    receipt.write_text(original_receipt)
    (config.working_dir / "work/spec_mz.npy").unlink()
    assert not preparation.cache_ready()


@pytest.mark.parametrize(
    ("owner", "message"),
    [
        (None, r"^Unowned preparation directory: "),
        (
            '{"training":"different","pool":"different","identities":"different"}',
            r"^Unowned preparation directory: ",
        ),
        (
            (
                '{"training":"a","pool":"b","identities":"c","intensity_floor":0.001,'
                '"max_peaks":512,"precursor_margin":2.0}'
            ),
            r"^Preparation belongs to different inputs: ",
        ),
    ],
)
def test_unowned_destination_is_never_rotated(
    tmp_path: Path,
    owner: str | None,
    message: str,
) -> None:
    config = _config(tmp_path)
    config.working_dir.mkdir()
    marker = config.working_dir / "keep"
    marker.write_text("foreign data")
    if owner is not None:
        (config.working_dir / ".preparation.json").write_text(owner)
    with pytest.raises(FileExistsError, match=message):
        config.make().run()
    assert marker.read_text() == "foreign data"
    assert not list(tmp_path.glob("prepared.incomplete-*"))


def test_owner_record_and_each_receipt_section_gate_the_cache(tmp_path: Path) -> None:
    config = _config(tmp_path)
    preparation = config.make()
    preparation.run()
    owner = json_loads(
        (config.working_dir / ".preparation.json").read_text(),
        dict[str, object],
    )
    assert owner == {
        "training": str(config.training.resolve()),
        "pool": str(config.pool.resolve()),
        "identities": str(Path(config.identities.working_dir).resolve()),
        "intensity_floor": config.intensity_floor,
        "max_peaks": config.max_peaks,
        "precursor_margin": config.precursor_margin,
    }
    receipt_path = config.working_dir / "cache_receipt.json"
    original = receipt_path.read_text()
    for section, name in (
        ("owner", "pool"),
        ("sources", "data.py"),
        ("inputs", str(config.training.resolve())),
    ):
        receipt_path.write_text(_tampered(original, section, name, "tampered"))
        assert not preparation.cache_ready()
    receipt_path.write_text(_tampered(original, "outputs", "work/surplus", "0" * 64))
    assert not preparation.cache_ready()
    receipt_path.write_text(original)
    assert preparation.cache_ready()


def test_preparation_rejects_contained_inputs_and_invalid_official_identity(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.working_dir = tmp_path
    with pytest.raises(
        ValueError,
        match=r"^Preparation output must not contain protected input artifacts\.$",
    ):
        config.make().run()
    config.working_dir = config.training
    with pytest.raises(ValueError, match=r"^output path aliases protected input"):
        config.make().run()
    config.working_dir = tmp_path / "prepared"
    rows = identity_rows()
    rows[0]["metric"] = "null"
    parquet.write_table(
        Table.from_pylist([dict(row) for row in rows]),
        Path(config.identities.working_dir) / "molecules.parquet",
    )
    with pytest.raises(ValueError, match=r"^Invalid prepared training identity: .+$"):
        config.make().run()
    assert not (config.working_dir / "cache_receipt.json").exists()


def _tampered(receipt: str, section: str, entry: str, value: str) -> str:
    sections = json_loads(receipt, dict[str, object])
    entries = from_plain(sections[section], dict[str, object])
    entries[entry] = value
    sections[section] = entries
    return json.dumps(sections)


def _config(root: Path) -> TrainingPreparation.Config:
    config = TrainingPreparation.Config()
    config.base_dir = root
    config.training = Path("train.parquet")
    config.pool = Path("pool")
    config.identities.working_dir = "identities"
    config.working_dir = Path("prepared")
    config = config.finalized()
    config.pool.mkdir()
    identities = Path(config.identities.working_dir)
    identities.mkdir()
    write_identity(identities)
    smiles = [row["smiles"] for row in identity_rows()[:2]]
    parquet.write_table(
        Table.from_pydict(
            {
                "sid": [0, 1],
                "inchikey14": ["k0", "k1"],
                "smiles": smiles,
                "mass": [100.0, 101.0],
            },
        ),
        config.pool / "train_structs.parquet",
    )
    parquet.write_table(
        Table.from_pydict({"smiles": smiles}),
        config.pool / "pool_meta.parquet",
    )
    # TrainingPreparation.run consumes three selected bits in one packed byte.
    for name, value in (
        ("pool_fp", np.zeros((2, 1), np.uint8)),
        ("train_fp_sel", np.zeros((2, 1), np.uint8)),
        ("pool_frag_off", np.array([0, 1, 2], np.int64)),
        ("pool_frag_mass", np.array([100.0, 101.0], np.float32)),
        ("fp_bits", np.arange(3, dtype=np.int64)),
    ):
        np.save(config.pool / f"{name}.npy", value)
    parquet.write_table(Table.from_pydict(raw_spectra()), config.training)
    return config


def raw_spectra() -> dict[str, list[object]]:
    """Return three raw training spectra as named columns."""
    return {
        "inchikey14": ["k0", "k1", "k0"],
        "ingest_lib": ["gnps"] * 3,
        "instrument_type": ["timsTOF"] * 3,
        "adduct": ["[M+H]+"] * 3,
        "ionization_mode": ["positive"] * 3,
        "precursor_mz": [101.0, 102.0, 101.0],
        "precursor_error_ppm": [0.0] * 3,
        "collision_energy_ev": [[25.0]] * 3,
        "collision_energy_orig_units": ["eV"] * 3,
        "base_peak_intensity": [1.0] * 3,
        "num_peaks": [2] * 3,
        "ms2_mzs": [[20.0, 10.0]] * 3,
        "ms2_normalized_intensities": [[0.5, 1.0]] * 3,
    }


def test_staging_factory_declares_resolved_inputs() -> None:
    config = prepare_data().finalized()
    root = Path("/opt/scratch/datasets/casmi2026")
    assert config.working_dir == root / "training"
    assert (
        config.training
        == root / "inputs/enveda-CASMI26-molecule-id-mass-spectra/train.parquet"
    )
    assert config.pool == root / "inputs/datasets/ahmedberatozer/casmi26-v2-pool"
    assert config.identities.working_dir == root / "native-chemistry/identities"


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
