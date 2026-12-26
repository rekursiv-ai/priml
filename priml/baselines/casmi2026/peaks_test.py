"""Reference peak selection and the nine-argument FPNet packing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from priml.baselines.casmi2026.peaks import pack_inputs, prepare_peaks


if TYPE_CHECKING:
    from numpy.typing import NDArray

    from priml.baselines.casmi2026.peaks import FPNetInputs


def test_reference_peak_selection_and_degenerate_spectra() -> None:
    masses, values = prepare_peaks(
        np.array([20, 10, -1, 200, 30], dtype=np.float32),
        np.array([4, 1, 20, 40, 0], dtype=np.float32),
        precursor=50,
        max_peaks=2,
        floor=0.001,
    )
    assert masses.tolist() == [10, 20]
    assert values.tolist() == [0.5, 1.0]
    selected = prepare_peaks(
        np.arange(5, dtype=np.float32) + 10,
        np.arange(5, dtype=np.float32),
        precursor=50,
        max_peaks=2,
        floor=0.001,
    )
    assert selected[0].tolist() == [13, 14]
    for mz, intensity in [
        (list[int](), list[int]()),
        ([0, 200], [1, 2]),
        ([10, 20], [0, 0]),
    ]:
        result = prepare_peaks(
            np.array(mz, dtype=np.float32),
            np.array(intensity, dtype=np.float32),
            precursor=50,
            max_peaks=2,
            floor=0.001,
        )
        assert result[0].size == result[1].size == 0
        assert result[0].dtype == result[1].dtype == np.float32


def test_peak_selection_includes_both_bounds() -> None:
    masses, values = prepare_peaks(
        np.array([0.5, 52, 52.5, 20]),
        np.array([0.125, 0.5, 8, 0.0625]),
        precursor=50,
        max_peaks=4,
        floor=0.25,
    )
    assert masses.tolist() == [0.5, 52]
    assert values.tolist() == [0.5, 1.0]
    assert masses.dtype == values.dtype == np.float32


def test_peak_selection_keeps_encounter_order_among_equal_peaks() -> None:
    # Up to 16 elements every numpy sort is stable, so ties need a longer spectrum.
    count = 64
    tied, _ = prepare_peaks(
        np.arange(count, 0, -1, dtype=np.float32),
        np.tile([0.5, 1.0], count // 2),
        precursor=count,
        max_peaks=3,
        floor=0.001,
    )
    assert tied.tolist() == [59, 61, 63]
    intensity = np.arange(1, count + 1) / count
    grouped = np.concatenate([intensity[::2], intensity[1::2]])
    for max_peaks in (count, count + 1):
        _, values = prepare_peaks(
            np.tile([10.0, 20.0], count // 2),
            intensity,
            precursor=50,
            max_peaks=max_peaks,
            floor=0.001,
        )
        np.testing.assert_array_equal(values, np.sqrt(grouped).astype(np.float32))


def test_peak_selection_compares_float32_inputs_in_double_precision() -> None:
    # float32 rounds 52.2 up past the mass bound and 0.7 down past the floor.
    masses, _ = prepare_peaks(
        np.array([10, 52.2, 20], dtype=np.float32),
        np.array([1, 1, 0.7], dtype=np.float32),
        precursor=50.2,
        max_peaks=4,
        floor=0.7,
    )
    assert masses.tolist() == [10]


def test_packing_rejects_misaligned_spectra_and_widens_only_to_the_longest() -> None:
    energy = np.zeros(2, np.float32)

    def pack(intensities: list[NDArray[np.float32]]) -> FPNetInputs:
        return pack_inputs(
            [np.zeros(0, np.float32)] * 2,
            intensities,
            precursor=energy,
            adduct=np.zeros(2, np.int64),
            energy=energy,
            energy_known=energy,
            merged_count=energy,
            mode=energy,
        )

    inputs = pack([np.zeros(0, np.float32)] * 2)
    assert inputs["mz"].tolist() == inputs["it"].tolist() == [[0], [0]]
    assert inputs["pad"].tolist() == [[False], [False]]
    with pytest.raises(ValueError, match="shorter"):
        pack([np.zeros(0, np.float32)])


def test_packing_pads_peaks_and_keeps_one_slot_for_an_empty_spectrum() -> None:
    inputs = pack_inputs(
        [np.array([10, 20], np.float32), np.zeros(0, np.float32)],
        [np.array([0.5, 1], np.float32), np.zeros(0, np.float32)],
        precursor=np.array([50, 60], np.float32),
        adduct=np.array([3, 4], np.int64),
        energy=np.array([10, 0], np.float32),
        energy_known=np.array([1, 0], np.float32),
        merged_count=np.array([8, 2], np.float32),
        mode=np.array([1, -1], np.float32),
    )
    assert list(inputs) == [
        "mz",
        "it",
        "pad",
        "prec",
        "ad",
        "ce",
        "ce_known",
        "merged",
        "mode",
    ]
    assert inputs["mz"].tolist() == [[10, 20], [0, 0]]
    assert inputs["it"].tolist() == [[0.5, 1], [0, 0]]
    assert inputs["pad"].tolist() == [[False, False], [False, True]]
    assert inputs["prec"].tolist() == [50, 60]
    assert inputs["ad"].tolist() == [3, 4]
    assert inputs["ce"].tolist() == [10, 0]
    assert inputs["ce_known"].tolist() == [1, 0]
    assert torch.equal(inputs["merged"], torch.tensor([2.0, 0.5]))
    assert inputs["mode"].tolist() == [1, -1]
    assert inputs["ad"].dtype == torch.int64
    assert inputs["pad"].dtype == torch.bool
    assert inputs["mz"].dtype == inputs["it"].dtype == torch.float32


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
