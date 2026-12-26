"""Checks for the main engine module."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from statistics import pstdev
from typing import TYPE_CHECKING, Final, Literal, cast

import hashlib
import math
import pickle
import sys

from numpy.typing import NDArray
from pyarrow import Table, parquet
from torch import Tensor
from treekle import ReadError, from_plain, json_dumps

import numpy as np
import pytest
import torch

from priml.baselines.casmi2026.boosting import LightGBMModel
from priml.baselines.casmi2026.boosting_test import model_text, stump
from priml.baselines.casmi2026.chemistry import (
    CandidatePool,
    MainSearch,
    PeakStore,
    SpectralLibrary,
)
from priml.baselines.casmi2026.custom_types import (
    Analog,
    ReactionRequest,
    SpectrumRequest,
)
from priml.baselines.casmi2026.dreams import (
    MainBank,
    ModelViews,
    keep_count,
    modal_adduct,
)
from priml.baselines.casmi2026.dreams_test import checkpoint_config, source_checkpoint
from priml.baselines.casmi2026.fragnet import FragnetTable, StageA, stage_b_names
from priml.baselines.casmi2026.isolated import (
    ELEMENT_MASSES,
    HYDROGEN_MASS,
    IDENTITY_RDKIT,
    SIMULATOR_RDKIT,
    AnalogRecord,
    AnalogTable,
    ElementGraph,
    IntrinsicTable,
    adduct_parameters,
    formula_vector as family_data_formula_vector,
    main_ion_deltas,
    record_fields,
)
from priml.baselines.casmi2026.main_engine import (
    CandidateRows,
    Combo,
    DerivationContext,
    DerivationLog,
    DerivationPriors,
    DerivationTable,
    FragmentChannels,
    GeneratedCandidate,
    GenerationResult,
    MainBase,
    MainEngine,
    MainFamilyData,
    MainFamilyRows,
    MainFragmentTable,
    MainLibraryEvidence,
    MainPoolFamilies,
    MainRetrieval,
    PolarityMerge,
    PriorFeatures,
    PriorTables,
    ReactionScreen,
    SubformulaChannels,
    Support,
    TreeBank,
    _main_analog_features,
    _main_library,
    _main_model_features,
    _stable_ranks,
    aggregate,
    analog_structure_features,
    candidates,
    combo_mass,
    contains,
    delta_codes,
    derivation_features,
    diagnostic_losses,
    family_features,
    formula_vector as engine_formula_vector,
    frag2_features,
    load_tree,
    main_feature_names,
    main_features,
    main_fragment_features,
    main_subformula_features,
    main_subformula_masses,
    select_features,
    supports,
    training_smiles,
    view_features,
)
from priml.baselines.casmi2026.scripts.intrinsic import capability_rules
from priml.baselines.casmi2026.scripts.main_fragments import fragment_masses
from priml.baselines.casmi2026.testing import retrieval_inputs
from priml.math import stats


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from priml.baselines.casmi2026.custom_types import (
        EngineResult,
        FragnetRecord,
        ProposalPath,
        ReactionProduct,
    )
    from priml.baselines.casmi2026.main_engine import MainFamilyProvider
    from priml.math.custom_types import Tensorable


def structure(
    elements: Sequence[int],
    bonds: Sequence[tuple[int, int]],
    *,
    hashes: Sequence[int],
    numbers: Sequence[int],
    formula: Sequence[int],
    core: ElementGraph | None = None,
) -> AnalogRecord:
    """Build a prepared structure from literal hashes, counts and element graphs."""
    return AnalogRecord(
        smiles="",
        formula_input=None,
        hashes=np.array(hashes, np.int64),
        numbers=np.array(numbers, np.int16),
        formula=np.array([*formula, *[0] * (10 - len(formula))], np.int16),
        core_smiles="",
        element_smiles="",
        query_smiles="",
        graph=element_graph(elements, bonds),
        core=core,
        core_mask=np.zeros(len(elements), np.bool_),
    )


def element_graph(
    elements: Sequence[int],
    bonds: Sequence[tuple[int, int]],
) -> ElementGraph:
    """Pair atomic numbers with undirected bonds."""
    return ElementGraph(
        elements=np.array(elements, np.int16),
        bonds=np.array(bonds, np.int32).reshape(-1, 2),
    )


def ethanol() -> AnalogRecord:
    """Hash, count and graph C-C-O without a core."""
    return structure(
        (6, 6, 8),
        ((0, 1), (1, 2)),
        hashes=(5, 7, 11, 13, 0, 0, 0, 0),
        numbers=(0, 0, 0, 0, 0, 0, 0, 3),
        formula=(2, 6, 0, 1),
    )


def propanol() -> AnalogRecord:
    """Share ethanol's generic hash and first ring hash; keep a C-O core."""
    return structure(
        (6, 6, 6, 8),
        ((0, 1), (1, 2), (2, 3)),
        hashes=(9, 7, 11, 17, 0, 0, 0, 0),
        numbers=(1, 0, 0, 0, 0, 0, 0, 4),
        formula=(3, 8, 0, 1),
        core=element_graph((6, 8), ((0, 1),)),
    )


# One selected bit in each of ecfp4, fcfp4, rdk6, ap, tt and maccs.
STRUCTURE_BITS: Final = np.array([10, 8200, 10_300, 12_300, 14_400, 16_400], np.int64)


def test_identical_structures_relate_on_every_channel() -> None:
    values = analog_structure_features(
        [ethanol(), ethanol()],
        analogs=[ethanol(), ethanol(), ethanol()],
        similarities=np.array([1.0, 0.5, 0.25]),
        analog_sid=np.array([4, 9, 12], np.int64),
        parent_sid=np.array([-1, -1], np.int64),
        fingerprints=np.ones((2, 6), np.float32),
        analog_fingerprints=np.ones((3, 6), np.float32),
        bits=STRUCTURE_BITS,
    )
    assert len(values) == 36
    assert all(array.dtype == np.float32 for array in values.values())
    ones = (
        "sc_el_max",
        "sc_el_wsum",
        "sc_gen_max",
        "sc_gen_wsum",
        "sc_el_top",
        "rs_jac_max",
        "rs_jac_wmean",
        "rs_cov_max",
        "rs_big_max",
        "subf_ca_max",
        "subf_ac_max",
        "fx_max",
        "fx_top",
        *("bt_" + block for block in ("maccs", "rdk6", "fcfp4", "ap", "tt")),
    )
    for name, array in values.items():
        expected = 1.0 if name in ones else 0.0
        if name == "st_ap":
            expected = float(np.float32(5 / 6))
        elif name == "st_rank":
            expected = (0 + 1) / 2
        assert array.tolist() == [expected, expected], name


def test_structures_exclude_donors_and_cap_invalid_formula_distance() -> None:
    blank = structure((), (), hashes=(0,) * 8, numbers=(0,) * 8, formula=(-1,))
    values = analog_structure_features(
        [propanol(), propanol()],
        analogs=[ethanol(), replace(blank, graph=None)],
        similarities=np.array([1.0, 0.5]),
        analog_sid=np.array([4, 9], np.int64),
        parent_sid=np.array([-1, 4], np.int64),
        fingerprints=np.ones((2, 6), np.float32),
        analog_fingerprints=np.vstack([np.ones(6), np.zeros(6)]).astype(np.float32),
        bits=STRUCTURE_BITS,
    )
    weights = 1.0 + 0.5**4
    expected = {
        "sc_el_max": [0.0, 0.0],
        "sc_gen_max": [1.0, 0.0],
        "sc_gen_wsum": [1.0 / weights, 0.0],
        "sc_el_top": [0.0, 0.0],
        "rs_jac_max": [1 / 3, 0.0],
        "rs_jac_wmean": [1 / 3 / weights, 0.0],
        "rs_cov_max": [0.5, 0.0],
        "rs_big_max": [1.0, 0.0],
        "sub_ca_max": [0.0, 0.0],
        "sub_ac_max": [1.0, 0.0],
        "subf_ca_max": [1.0, 0.0],
        "subf_ac_max": [0.0, 0.0],
        "fd_wmean": [(3.0 + 50.0 * 0.5**4) / weights, 50.0],
        "fd_top": [3.0, 50.0],
        "fd_min": [3.0, 50.0],
        "fx_max": [1.0, 0.0],
        "fx_top": [1.0, 0.0],
        "dr_ring_top": [1.0, 1.0],
        "dr_ring_wabs": [1.0, 1.0],
        "da_ring_top": [1.0, 1.0],
        "bt_maccs": [1.0, 0.0],
        "st_ap": [(1 + 1 / 3 + 1 / 2 + 0.5 + 0.5) / 6, 0.0],
        "st_rank": [0.0, 1.0],
        "st_gap": [0.0, -(1 + 1 / 3 + 1 / 2 + 0.5 + 0.5) / 6],
        "st_fgap": [0.0, -(1 + 1 / 3 + 1 / 2 + 0.5 + 0.5) / 6],
    }
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted, abs=1e-6), name
    for name in ("dr_rs_top", "dr_core_top", "dr_rhet_top"):
        assert values[name].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(("size", "count"), [(1, 0), (0, 1)])
def test_structures_without_candidates_or_analogs_keep_sentinels(
    size: int,
    count: int,
) -> None:
    values = analog_structure_features(
        [ethanol()][:size],
        analogs=[ethanol()][:count],
        similarities=np.ones(count),
        analog_sid=np.zeros(count, np.int64),
        parent_sid=np.full(size, -1, np.int64),
        fingerprints=np.ones((size, 6), np.float32),
        analog_fingerprints=np.ones((count, 6), np.float32),
        bits=STRUCTURE_BITS,
    )
    assert len(values) == 36
    for name, array in values.items():
        sentinel = -1.0 if name.startswith("fd_") else 0.5 if name == "st_rank" else 0
        assert array.tolist() == [sentinel] * size, name


def test_only_the_fifteen_nearest_analogs_are_related() -> None:
    values = related([ethanol()], analogs=[propanol()] * 15 + [ethanol()])
    assert values["sc_el_max"].tolist() == [0.0]
    assert values["fd_min"].tolist() == [3.0]


def related(
    structures: Sequence[AnalogRecord],
    *,
    analogs: Sequence[AnalogRecord],
    parents: Sequence[int] = (),
) -> dict[str, NDArray[np.float32]]:
    """Relate structures to equally similar analogs of training SIDs 0, 1, ..."""
    count, width = len(structures), len(analogs)
    return analog_structure_features(
        structures,
        analogs=analogs,
        similarities=np.ones(width),
        analog_sid=np.arange(width, dtype=np.int64),
        parent_sid=np.array(parents or [-1] * count, np.int64),
        fingerprints=np.ones((count, 6), np.float32),
        analog_fingerprints=np.ones((width, 6), np.float32),
        bits=STRUCTURE_BITS,
    )


def test_a_candidate_whose_only_analog_is_its_donor_keeps_the_sentinels() -> None:
    values = related([ethanol(), ethanol()], analogs=[ethanol()], parents=[0, -1])
    expected = {
        "sc_el_max": [0.0, 1.0],
        "sc_el_wsum": [0.0, 1.0],
        "sc_el_top": [0.0, 1.0],
        "rs_jac_wmean": [0.0, 1.0],
        "fd_wmean": [-1.0, 0.0],
        "fd_top": [-1.0, 0.0],
        "fd_min": [-1.0, 0.0],
        "fx_top": [0.0, 1.0],
    }
    for name, wanted in expected.items():
        assert values[name].tolist() == wanted, name


def test_counts_are_compared_to_the_nearest_analog_column_by_column() -> None:
    candidate = replace(ethanol(), numbers=np.array([9, 4, 1, 1, 2, 4, 0, 3], np.int16))
    nearest = replace(ethanol(), numbers=np.array([1, 2, 5, 2, 5, 9, 0, 3], np.int16))
    farther = replace(ethanol(), numbers=np.array([4, 0, 0, 0, 0, 0, 0, 3], np.int16))
    values = related([candidate], analogs=[nearest, farther])
    differences = {"ring": 9 - 1, "rs": 4 - 2, "core": 1 - 5, "rhet": 7 - 16}
    for name, difference in differences.items():
        assert values[f"dr_{name}_top"].tolist() == [difference], name
        assert values[f"da_{name}_top"].tolist() == [abs(difference)], name
    assert values["dr_ring_wabs"].tolist() == [((9 - 1) + (9 - 4)) / 2]


def test_a_candidate_contains_the_core_of_a_larger_analog() -> None:
    values = related([ethanol()], analogs=[propanol()])
    assert values["sub_ca_max"].tolist() == [1.0]
    assert values["subf_ca_max"].tolist() == [0.0]


def test_only_the_five_nearest_analogs_are_searched_for_substructures() -> None:
    ammonia = replace(ethanol(), graph=element_graph((7,), ()))
    values = related([ethanol()], analogs=[ammonia] * 5 + [ethanol()])
    assert values["subf_ca_max"].tolist() == values["subf_ac_max"].tolist() == [0.0]


def test_the_formula_gap_compares_only_candidates_of_one_formula() -> None:
    values = related([ethanol(), propanol()], analogs=[ethanol()])
    assert values["st_gap"].item(1) < 0.0
    assert values["st_fgap"].tolist() == [0.0, 0.0]


def test_block_similarity_starts_at_the_first_bit_of_its_block() -> None:
    first_fcfp4_bit = 4096 + 4096
    values = analog_structure_features(
        [ethanol()],
        analogs=[ethanol()],
        similarities=np.ones(1),
        analog_sid=np.zeros(1, np.int64),
        parent_sid=np.full(1, -1),
        fingerprints=np.array([[1, 1, 1]], np.float32),
        analog_fingerprints=np.array([[0, 1, 0]], np.float32),
        bits=np.array([first_fcfp4_bit - 1, first_fcfp4_bit, first_fcfp4_bit + 1]),
    )
    assert values["bt_fcfp4"].tolist() == [1 / 2]


@pytest.mark.parametrize(
    ("scaffold", "generic", "ring", "expected"),
    [
        pytest.param(1, 1, 1, [1.0, 1.0, 1.0], id="all-shared"),
        pytest.param(3, 1, 5, [0.0, 1.0, 0.0], id="only-the-generic-scaffold"),
    ],
)
def test_scaffolds_and_rings_match_by_their_own_hashes(
    scaffold: int,
    generic: int,
    ring: int,
    expected: list[float],
) -> None:
    values = related([hashed(1, 1, 1)], analogs=[hashed(scaffold, generic, ring)])
    assert [values[name].item() for name in ("sc_el_max", "sc_gen_max")] == expected[:2]
    for name in ("rs_jac_max", "rs_cov_max", "rs_big_max"):
        assert values[name].tolist() == expected[2:], name


def test_missing_scaffold_and_ring_hashes_match_nothing() -> None:
    values = related([hashed(0, 0, 0)], analogs=[hashed(0, 0, 0)])
    for name in ("sc_el_max", "sc_gen_max", "rs_jac_max", "rs_cov_max", "rs_big_max"):
        assert values[name].tolist() == [0.0], name


def hashed(*hashes: int) -> AnalogRecord:
    """Return ethanol under a scaffold, a generic scaffold and one ring hash."""
    return replace(ethanol(), hashes=np.array([*hashes, *[0] * 5], np.int64))


def test_formulas_at_most_two_reactions_apart_are_reachable() -> None:
    parent, acetylated_glycoside, methylidyne_added = (
        replace(ethanol(), formula=np.array([*counts, *[0] * 6], np.int16))
        for counts in ((10, 20, 0, 5), (18, 32, 0, 11), (11, 21, 0, 5))
    )
    values = related([acetylated_glycoside, methylidyne_added], analogs=[parent])
    assert values["fx_max"].tolist() == [1.0, 0.0]


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize(
    ("small", "small_bonds", "matched"),
    [
        pytest.param((6,), (), True, id="C"),
        pytest.param((), (), False, id="nothing"),
        pytest.param((16,), (), False, id="S"),
        pytest.param((6, 7), ((0, 1),), True, id="C-N"),
        pytest.param((6, 7, 8), ((0, 1), (1, 2)), True, id="C-N-O"),
        pytest.param((6, 8), ((0, 1),), False, id="C-O"),
        pytest.param((6, 6), ((0, 1),), False, id="C-C"),
        pytest.param((8, 7, 8), ((0, 1), (1, 2)), False, id="O-N-O"),
        pytest.param((6, 7, 8, 6), ((0, 1), (1, 2), (2, 3)), False, id="C-N-O-C"),
    ],
)
def test_a_carbon_nitrogen_oxygen_chain_contains_only_its_own_subchains(
    small: tuple[int, ...],
    small_bonds: tuple[tuple[int, int], ...],
    *,
    matched: bool,
    flipped: bool,
) -> None:
    direction = -1 if flipped else 1
    big = element_graph((6, 7, 8), ((0, 1), (1, 2)))
    query = element_graph(small, small_bonds)
    big, query = (
        replace(graph, bonds=graph.bonds[:, ::direction]) for graph in (big, query)
    )
    assert contains(big, small=query) is matched


def test_an_absent_graph_neither_contains_nor_is_contained() -> None:
    graph = element_graph((6, 7), ((0, 1),))
    assert contains(None, small=graph) is False
    assert contains(graph, small=None) is False


def test_signed_codes_keep_vector_axes_and_exact_sentinel_boundaries() -> None:
    differences = np.zeros((2, 3, 10), np.int64)
    differences[0, 0, 0] = 40
    differences[0, 1, 1] = -40
    differences[0, 2, 0] = 41
    differences[1, 0, 1] = -41
    differences[1, 1, 9] = 40
    differences[1, 2, 9] = -40
    result = delta_codes(differences)
    assert np.array_equal(
        result,
        np.array(
            [
                [40, -40 * 81, np.iinfo(np.int64).max],
                [np.iinfo(np.int64).max, 40 * 81**9, -40 * 81**9],
            ],
            np.int64,
        ),
    )
    assert result.dtype == np.int64


def test_codes_keep_the_int64_absolute_value_wraparound() -> None:
    # np.abs maps the lowest int64 to itself, so it never exceeds the sentinel bound.
    differences = np.zeros((2, 10), np.int64)
    differences[0, 0] = differences[1, 9] = np.iinfo(np.int64).min
    np.testing.assert_array_equal(
        delta_codes(differences),
        np.array([-40, -40 * 81**9], np.int64),
        strict=True,
    )


def test_stable_ranks_reuses_shared_inversion_with_original_permutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = (np.arange(129) % 5).astype(np.float32)[::-1]
    order = np.argsort(-values, stable=True)
    expected = np.empty(len(values), np.float64)
    expected[order] = np.arange(len(values))
    observed: list[Tensor | None] = []
    original = stats.ordinal_ranks

    def capture(x: Tensorable, *, order: Tensor | None = None) -> Tensor:
        observed.append(order)
        return original(x, order=order)

    monkeypatch.setattr(stats, "ordinal_ranks", capture)
    actual = _stable_ranks(values)
    np.testing.assert_array_equal(
        actual.view(np.uint64),
        (expected / 128).view(np.uint64),
    )
    assert len(observed) == 1
    assert observed[0] is not None
    assert torch.equal(observed[0], torch.from_numpy(order))


def test_main_engine_empty_group_keeps_all94_columns() -> None:
    _, pool, _ = retrieval_inputs()
    rows = candidates(pool, target=900.0, ppm=10.0, fallback_ppm=30.0)
    empty = np.zeros(0, np.float64)
    result = main_features(
        rows,
        target=900.0,
        spectra=[],
        library=MainLibraryEvidence(
            maximum=empty,
            mean=empty,
            top3=empty,
            count=empty,
            cosine=empty,
            same_adduct=empty,
        ),
        analogs=(),
        # main_features reads the retrieval fixture's seven bits in one byte.
        train_fingerprints=np.zeros((9, 1), np.uint8),
        views=None,
        fragments=None,
        fragment_counts=np.zeros(0, np.float32),
        subformulas=None,
        similarity_power=4.0,
    )
    assert result.shape == (0, 94)


def frag2_spectrum() -> SpectrumRequest:
    """Place protonated peaks at 50 and 80 Da, with water lost from the first."""
    proton = main_ion_deltas("[M+H]+")[0]
    return {
        "mz": [50.0 + proton, 80.0 + proton],
        "it": [1.0, 0.25],
        "prec": 50.0 + proton + 18.010565,
        "adduct": "[M+H]+",
        "mode": 1,
    }


def _frag2(
    spectra: Sequence[SpectrumRequest],
    *,
    scores: Sequence[float],
    limit: int = 600,
) -> dict[str, NDArray[np.float32]]:
    capabilities = np.zeros((len(scores), 22), np.uint8)
    capabilities[:1, 0] = 1
    return frag2_features(
        spectra,
        search=MainEngine.Config().fragment_search.make(),
        formulas=("C3H8O",) * len(scores),
        model_score=np.array(scores, np.float32),
        depth1=[np.array([50.0, 130.0]), np.zeros(0)][: len(scores)],
        depth2=[np.array([50.0, 80.0]), np.array([50.0 + HYDROGEN_MASS])][
            : len(scores)
        ],
        capabilities=capabilities,
        max_candidates=limit,
    )


def test_frag2_explains_shared_peaks_coverage_and_water_loss_by_hand() -> None:
    values = _frag2([frag2_spectrum()], scores=(0.5, 0.2))
    assert len(values) == 31
    assert all(array.dtype == np.float32 for array in values.values())
    base, heavy = math.log(0.1 / 0.5), math.log(0.1 / (5 / 6))
    background = (base + 0.5 * heavy) / 1.5
    mixed = (0.25 + 0.5 * 0.375, 0.5 * 0.25)
    expected = {
        "disc_max": [0.25 / 1.5, 0.0],
        "disc_mean": [0.25 / 1.5, 0.0],
        "disc1_mean": [0.25 / 1.5, 0.0],
        "idf_frac": [1.0, 0.0],
        "idf_rank": [0.0, 1.0],
        "uniq_int": [0.5 / 1.5, 0.0],
        "top5_expl": [1.0, 0.5],
        "top5_unexpl": [0.0, 0.5 / 1.5],
        "grp_disc": [0.25 / 1.5, 0.0],
        "grp_miss": [0.0, 0.25 / 1.5],
        "grp_rank": [0.0, 1.0],
        "grp_gap": [0.0, -1.0],
        "d1_int": [1 / 1.5, 0.0],
        "mix_disc": [mixed[0] / 1.5, mixed[1] / 1.5],
        "mix_rank": [0.0, 1.0],
        "mix_grp_gap": [0.0, (mixed[1] - mixed[0]) / 1.5],
        "llr1": [background + math.log(9) / 1.5, background],
        "cov1": [1.0, 0.0],
        "covw1": [1.0, 0.0],
        "cov_rank": [0.0, 1.0],
        "cov_grp_gap": [0.0, -1.0],
        "excl_gain": [0.0, 0.0],
        "excl_loss": [0.0, 0.75 / 1.5],
        "mix_vs_lead": [0.0, (mixed[1] - mixed[0]) / 1.5],
        "cov_vs_lead": [0.0, -1.0],
        "llr_vs_lead": [0.0, -math.log(9) / 1.5],
        "dl_sup_spec": [0.0, 0.0],
        "dl_unsup_spec": [0.0, 0.0],
        "dl_sup_gen": [1 / 1.5, 0.0],
        "dl_unsup_gen": [0.0, 1 / 1.5],
        "dl_sup_gap": [0.0, -1 / 1.5],
    }
    assert set(values) == set(expected)
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted, abs=1e-6), name


def test_frag2_caps_candidates_with_ties_and_skips_empty_inputs() -> None:
    capped = _frag2([frag2_spectrum()], scores=(0.5, 0.2), limit=1)
    assert capped["top5_unexpl"].tolist() == [0.0, 1.0]
    assert capped["disc_max"].tolist() == [0.0, 0.0]
    assert capped["d1_int"].tolist() == pytest.approx([1 / 1.5, 0.0], abs=1e-6)
    tied = _frag2([frag2_spectrum()], scores=(0.5, 0.5), limit=1)
    assert tied["top5_unexpl"].tolist() == pytest.approx([0.0, 0.5 / 1.5], abs=1e-6)
    for values in (
        _frag2([], scores=(0.5, 0.2)),
        _frag2([{**frag2_spectrum(), "mz": [], "it": []}], scores=(0.5, 0.2)),
    ):
        assert all(array.tolist() == [0.0, 0.0] for array in values.values())
    assert all(
        array.shape == (0,) for array in _frag2([frag2_spectrum()], scores=()).values()
    )


def test_frag2_accepts_two_hydrogen_shifts_but_calls_only_one_strict() -> None:
    shifted_once, shifted_twice = 50.0 - HYDROGEN_MASS, 50.0 - 2 * HYDROGEN_MASS
    values = frag2(
        [observed([50.0, 80.0], intensity=[1.0, 0.25])],
        depth1=[[shifted_twice], []],
        depth2=[[shifted_twice], [shifted_once]],
    )
    assert values["top5_expl"].tolist() == [0.5, 0.5]
    assert values["d1_int"].tolist() == pytest.approx([1 / 1.5, 0.0])
    assert values["disc1_mean"].tolist() == pytest.approx([0.0, 0.5 / 1.5])


def frag2(
    spectra: Sequence[SpectrumRequest],
    *,
    depth1: Sequence[Sequence[float]],
    depth2: Sequence[Sequence[float]],
    scores: Sequence[float] = (),
    capabilities: NDArray[np.uint8] | None = None,
    limit: int = 600,
) -> dict[str, NDArray[np.float32]]:
    """Explain spectra by the given neutral fragments of one-formula candidates."""
    count = len(depth2)
    return frag2_features(
        spectra,
        search=MainEngine.Config().fragment_search.make(),
        formulas=("C3H8O",) * count,
        model_score=np.array(scores or np.arange(count), np.float32),
        depth1=[np.array(row, np.float64) for row in depth1],
        depth2=[np.array(row, np.float64) for row in depth2],
        capabilities=(
            np.zeros((count, 22), np.uint8) if capabilities is None else capabilities
        ),
        max_candidates=limit,
    )


def observed(
    masses: Sequence[float],
    *,
    intensity: Sequence[float],
    prec: float = 200.0,
) -> SpectrumRequest:
    """Observe neutral masses as protonated peaks."""
    proton = main_ion_deltas("[M+H]+")[0]
    return {
        "mz": [mass + proton for mass in masses],
        "it": list(intensity),
        "prec": prec,
        "adduct": "[M+H]+",
        "mode": 1,
    }


def test_frag2_calls_a_peak_unique_when_a_tenth_of_the_pool_explains_it() -> None:
    explained = frag2(
        [observed([50.0, 80.0], intensity=[1.0, 0.25])],
        depth1=[list[float]()] * 20,
        depth2=[[50.0]] * 2 + [[]] * 18,
    )
    assert explained["uniq_int"].tolist() == pytest.approx([1 / 1.5] * 2 + [0.0] * 18)


def test_frag2_top_channels_read_the_first_five_of_the_strongest_peaks() -> None:
    masses = [50.0 + 3 * index for index in range(20)]
    strongest = masses[1::2]
    values = frag2(
        [observed(masses, intensity=[0.25, 1.0] * 10)],
        depth1=[[], []],
        depth2=[strongest[:5], [strongest[5]]],
    )
    assert values["top5_expl"].tolist() == [1.0, 0.0]
    total_weight = 10 * 0.5 + 10 * 1.0
    assert values["top5_unexpl"].tolist() == pytest.approx([0.0, 5 / total_weight])


def test_frag2_matches_heavy_peaks_within_fifteen_ppm() -> None:
    near, far = 2000.0 * (1 + 14e-6), 2100.0 * (1 + 16e-6)
    values = frag2(
        [observed([near, far], intensity=[1.0, 1.0], prec=3000.0)],
        depth1=[[]],
        depth2=[[2000.0, 2100.0]],
    )
    assert values["top5_expl"].tolist() == [0.5]


@pytest.mark.parametrize(
    ("peak", "fragments"),
    [
        (100.0 + HYDROGEN_MASS, [100.0, 100.0115, 100.013]),
        (100.0 - HYDROGEN_MASS, [99.987, 99.9885, 100.0]),
    ],
)
def test_frag2_finds_a_shifted_fragment_among_crowded_neighbours(
    peak: float,
    fragments: list[float],
) -> None:
    values = frag2([observed([peak], intensity=[1.0])], depth1=[[]], depth2=[fragments])
    assert values["top5_expl"].tolist() == [1.0]


def test_frag2_means_weigh_every_spectrum_equally() -> None:
    explained = observed([50.0], intensity=[1.0])
    unexplained = observed([80.0], intensity=[1.0])
    values = frag2(
        [unexplained, explained, unexplained],
        depth1=[[50.0]],
        depth2=[[50.0]],
    )
    assert values["top5_expl"].tolist() == pytest.approx([1 / 3])
    assert values["d1_int"].tolist() == pytest.approx([1 / 3])


def test_frag2_gives_no_rarity_to_peaks_that_every_candidate_explains() -> None:
    values = frag2([frag2_spectrum()], depth1=[[50.0]], depth2=[[50.0, 80.0]])
    assert values["top5_expl"].tolist() == [1.0]
    assert values["idf_frac"].tolist() == [0.0]


def test_frag2_ranks_rarity_and_coverage_apart() -> None:
    values = frag2(
        [frag2_spectrum()],
        depth1=[[50.0, 130.0], []],
        depth2=[[], [50.0, 80.0]],
    )
    assert values["idf_rank"].tolist() == values["grp_rank"].tolist() == [1.0, 0.0]
    assert values["cov_rank"].tolist() == [0.0, 1.0]


def test_frag2_measures_exclusive_evidence_against_the_mean_of_tied_leaders() -> None:
    values = _frag2([frag2_spectrum()], scores=(0.5, 0.5))
    lead = (1.0 * (1.0 - 0.5) / 2 + 0.5 * (0.5 - 0.0) / 2) / 1.5
    assert values["excl_gain"].tolist() == pytest.approx([lead, 0.0])
    assert values["excl_loss"].tolist() == pytest.approx([0.0, lead])


def test_frag2_candidates_beyond_the_cap_explain_nothing() -> None:
    values = frag2(
        [frag2_spectrum()],
        depth1=[[50.0, 130.0]] * 4,
        depth2=[[50.0, 80.0]] * 4,
        scores=(0.4, 0.1, 0.3, 0.2),
        limit=2,
    )
    assert values["top5_expl"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert values["top5_unexpl"].tolist() == [0.0, 1.0, 0.0, 1.0]
    explained_rate, unexplained_rate = (2 + 0.5) / 3, 0.5 / 3
    background = math.log(0.1 / unexplained_rate) + 0.5 * math.log(0.1 / explained_rate)
    assert values["llr1"][[1, 3]].tolist() == pytest.approx([background / 1.5] * 2)


@pytest.mark.parametrize(
    ("error", "explained"),
    [(0.0, True), (0.0145, True), (0.0155, False)],
)
def test_frag2_sums_each_diagnostic_loss_within_ten_ppm(
    error: float,
    explained: bool,
) -> None:
    prec, proton = 1500.0, main_ion_deltas("[M+H]+")[0]
    acetic_acid, ketene, water = 60.021129, 42.010565, 18.010565
    peaks = [prec - proton - loss - error for loss in (acetic_acid, ketene, water)]
    values = frag2(
        [observed(peaks, intensity=[0.25, 1.0, 0.25], prec=prec)],
        depth1=[[], []],
        depth2=[[], []],
        capabilities=np.stack([capability_counts("acetyl"), capability_counts()]),
    )
    specific, generic = (1.5 / 2, 0.5 / 2) if explained else (0.0, 0.0)
    assert values["dl_sup_spec"].tolist() == pytest.approx([specific, 0.0])
    assert values["dl_unsup_spec"].tolist() == pytest.approx([0.0, specific])
    assert values["dl_sup_gen"].tolist() == [0.0, 0.0]
    assert values["dl_unsup_gen"].tolist() == pytest.approx([generic] * 2)
    assert values["dl_sup_gap"].tolist() == pytest.approx([0.0, -specific])


def capability_counts(*groups: str) -> NDArray[np.uint8]:
    """Count the named diagnostic groups of one molecule in vocabulary order."""
    return np.array([groups.count(name) for name, _ in capability_rules()], np.uint8)


@pytest.mark.parametrize("shift", [-HYDROGEN_MASS, HYDROGEN_MASS])
def test_coverage_averages_the_best_side_of_every_observable_cleavage(
    shift: float,
) -> None:
    uncleaved, cleaved = [200.0], [60.0, 65.0, 70.0, 130.0, 135.0, 140.0, 200.0]
    values = frag2(
        [observed([130.0 + shift, 60.0], intensity=[1.0, 0.25], prec=250.0)],
        depth1=[uncleaved, cleaved],
        depth2=[[], []],
    )
    assert values["cov1"].tolist() == pytest.approx([0.0, 2 / 3])
    assert values["covw1"].tolist() == pytest.approx([0.0, (0.5 + 1.0) / 3])


@pytest.mark.parametrize(
    ("lighter", "lightest_peak", "prec", "expected"),
    [
        pytest.param(49.0, 49.4, 150.0, 0.5, id="ion-above-50"),
        pytest.param(48.9, 49.4, 150.0, 1.0, id="ion-below-50"),
        pytest.param(89.6, 90.0, 102.0, 0.5, id="near-the-lightest-peak"),
        pytest.param(88.7, 90.0, 102.0, 1.0, id="under-the-lightest-peak"),
        pytest.param(40.0, 90.0, 163.1, 0.5, id="complement-under-the-precursor"),
        pytest.param(40.0, 90.0, 162.9, 1.0, id="complement-near-the-precursor"),
    ],
)
def test_coverage_expects_only_cleavages_inside_the_observable_window(
    lighter: float,
    lightest_peak: float,
    prec: float,
    expected: float,
) -> None:
    values = frag2(
        [observed([lightest_peak, 90.0], intensity=[1.0, 1.0], prec=prec)],
        depth1=[[lighter, 90.0, 200.0]],
        depth2=[[]],
    )
    assert values["cov1"].tolist() == [expected]


@pytest.mark.parametrize(
    ("fragments", "peaks", "expected"),
    [
        pytest.param([100.0, 200.0], [100.0], 1.0, id="equal-halves"),
        pytest.param(
            [60.0, 99.75, 100.25, 140.0, 200.0],
            [50.0, 99.75],
            0.5,
            id="unequal-halves",
        ),
    ],
)
def test_coverage_counts_a_complementary_pair_once(
    fragments: list[float],
    peaks: list[float],
    expected: float,
) -> None:
    spectrum = observed(peaks, intensity=[1.0] * len(peaks), prec=250.0)
    values = frag2([spectrum], depth1=[fragments], depth2=[[]])
    assert values["cov1"].tolist() == [expected]


@pytest.mark.parametrize(
    ("mass", "error", "expected"),
    [
        (100.0, 0.009, 1.0),
        (100.0, 0.02, 0.0),
        (2000.0, 0.029, 1.0),
        (2000.0, 0.031, 0.0),
    ],
)
def test_coverage_matches_within_the_larger_of_a_centidalton_and_fifteen_ppm(
    mass: float,
    error: float,
    expected: float,
) -> None:
    peaks = observed([mass - 0.4, mass + error], intensity=[1.0, 1.0], prec=5000.0)
    values = frag2([peaks], depth1=[[mass, 2 * mass]], depth2=[[]])
    assert values["cov1"].tolist() == [expected]


@pytest.mark.parametrize(
    ("column", "formula", "groups"),
    [
        (0, "H2O", {"oh_aliph", "cooh"}),
        (1, "CO", {"carbonyl", "phenol"}),
        (2, "CO2", {"cooh", "ester"}),
        (3, "CH2O2", {"cooh"}),
        (4, "CH3", {"ome_ar", "nme"}),  # spellchecker:disable-line
        (5, "CH4O", {"ome"}),  # spellchecker:disable-line
        (6, "H3N", {"nh2"}),
        (7, "CH5N", {"nme", "nh2"}),
        (8, "C2H7N", {"nme"}),
        (9, "C3H9N", {"nme"}),
        (10, "C2H2O", {"acetyl"}),
        (11, "C2H4O2", {"acetyl", "cglyc", "hex", "pent"}),
        (12, "C3H6O3", {"cglyc"}),
        (13, "C4H8O4", {"cglyc"}),
        (14, "C6H10O5", {"hex"}),
        (15, "C6H10O4", {"dhex"}),
        (16, "C5H8O4", {"pent"}),
        (17, "C6H8O6", {"glca"}),
        (18, "C3H2O3", {"malonyl"}),
        (19, "C9H6O2", {"coum"}),
        (20, "C9H6O3", {"caff"}),
        (21, "C10H8O3", {"ferul"}),
        (22, "C7H4O4", {"galloyl"}),
        (23, "O3S", {"sulf"}),
        (24, "H2O4S", {"sulf"}),
        (25, "HO3P", {"phos"}),
        (26, "H3O4P", {"phos"}),
    ],
)
def test_a_single_loss_weighs_its_formula_and_needs_a_group_that_can_leave_it(
    column: int,
    formula: str,
    groups: set[str],
) -> None:
    names = [name for name, _ in capability_rules()]
    masses, _, support = diagnostic_losses(np.eye(len(names), dtype=np.uint8))
    assert masses.item(column) == pytest.approx(formula_mass(formula), abs=2e-6)
    supporting = {
        names[row] for row in range(len(names)) if support.item((row, column))
    }
    assert supporting == groups


@pytest.mark.parametrize(
    ("column", "formula", "first", "second"),
    [
        (27, "C12H20O10", "hex", "hex"),
        (28, "C12H20O9", "hex", "dhex"),
        (29, "C11H18O9", "hex", "pent"),
        (30, "C12H18O11", "hex", "glca"),
        (31, "C12H20O8", "dhex", "dhex"),
        (32, "C11H18O8", "dhex", "pent"),
        (33, "C10H16O8", "pent", "pent"),
        (34, "C12H16O12", "glca", "glca"),
        (35, "C9H12O8", "hex", "malonyl"),
        (36, "C15H16O7", "hex", "coum"),
        (37, "C15H16O8", "hex", "caff"),
        (38, "C16H18O8", "hex", "ferul"),
        (39, "C13H14O9", "hex", "galloyl"),
        (40, "C8H12O6", "hex", "acetyl"),
    ],
)
def test_a_paired_loss_weighs_both_halves_and_needs_a_group_for_each(
    column: int,
    formula: str,
    first: str,
    second: str,
) -> None:
    held = ((first,), (second,), (first, second))
    masses, _, support = diagnostic_losses(
        np.stack([capability_counts(*groups) for groups in held]),
    )
    assert masses.item(column) == pytest.approx(formula_mass(formula), abs=4e-6)
    assert support[:, column].tolist() == [False, False, True]


def formula_mass(formula: str) -> float:
    """Weigh a formula of the six organic elements."""
    counts = engine_formula_vector(formula)
    assert counts is not None
    elements = ("C", "H", "N", "O", "P", "S")
    return sum(
        counts.item(index) * ELEMENT_MASSES[element]
        for index, element in enumerate(elements)
    )


def test_diagnostic_losses_bind_singles_and_pairs_to_capabilities() -> None:
    capabilities = np.zeros((3, 22), np.uint8)
    capabilities[0, 0] = 1
    capabilities[1, 10] = 2
    capabilities[2, 10] = 1
    masses, specific, support = diagnostic_losses(capabilities)
    assert masses.shape == specific.shape == (41,)
    assert masses[0] == 18.010565
    assert masses[27] == 162.052824 + 162.052824
    assert specific.tolist() == [False] * 6 + [True] * 35
    assert support.dtype == np.bool_
    assert support[:, 0].tolist() == [True, False, False]
    assert support[:, 14].tolist() == [False, True, True]
    assert support[:, 27].tolist() == [False, True, False]


def _views(
    fingerprints: list[list[int]],
    *,
    spectra: int = 1,
    modes: Sequence[int] = (1,),
) -> dict[str, NDArray[np.float32]]:
    logits = np.tile(np.array([1.0, 3.0], np.float32), (3, 1, 1))
    return view_features(
        np.array(fingerprints, np.float32),
        logits[:, :spectra],
        np.tile(logits, (1, len(modes), 1)),
        np.array(modes, np.int64),
        np.array([10, 8200], np.int64),
        pairwise_rank_limit=7,
    )


def test_model_views_rank_scores_spectra_polarities_and_blocks_by_hand() -> None:
    values = _views([[1, 0], [0, 1], [1, 0]])
    assert len(values) == 36
    assert all(array.dtype == np.float32 for array in values.values())
    ranks, gaps = [0.75, 0.0, 0.75], [-0.02, 0.0, -0.02]
    expected = {
        **{f"fz{name}_gap": gaps for name in ("A", "B", "D")},
        **{f"fz{name}_rank": ranks for name in ("A", "B", "D")},
        **{
            f"fz{name}_z": [-(0.5**0.5), 2**0.5, -(0.5**0.5)]
            for name in ("A", "B", "D")
        },
        "rank_spread": [0.0] * 3,
        "rank_worst": ranks,
        "fzABD_gap": gaps,
        "fzABD_rank": ranks,
        "sp_rank_mean": ranks,
        "sp_rank_min": ranks,
        "sp_rank_max": ranks,
        "sp_top3_frac": [1.0] * 3,
        "sp_gap_mean": gaps,
        "pol_pos_rank": ranks,
        "pol_pos_gap": gaps,
        "pol_neg_rank": [0.5] * 3,
        "pol_neg_gap": [0.0] * 3,
        "blk_ecfp4_gap": [0.0, -0.01, 0.0],
        "blk_ecfp4_rank": [0.25, 1.0, 0.25],
        "blk_fcfp4_gap": [-0.03, 0.0, -0.03],
        "blk_fcfp4_rank": ranks,
        **{
            f"blk_{name}_{field}": [0.0] * 3 if field == "gap" else [0.5] * 3
            for name in ("ecfp6", "rdk6", "ap", "tt", "maccs")
            for field in ("gap", "rank")
        },
    }
    assert set(values) == set(expected)
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted, abs=1e-6), name


def test_model_views_without_spectra_or_spread_fall_back_to_zero() -> None:
    silent = _views([[1, 0], [0, 1], [1, 0]], spectra=0, modes=(1, -1))
    for name in (
        "sp_rank_mean",
        "sp_rank_min",
        "sp_rank_max",
        "sp_top3_frac",
        "sp_gap_mean",
    ):
        assert silent[name].tolist() == [0.0] * 3, name
    assert silent["fzA_gap"].tolist() == pytest.approx([-0.01, 0.0, -0.01], abs=1e-6)
    assert silent["pol_neg_rank"].tolist() == silent["pol_pos_rank"].tolist()
    constant = _views([[1, 0]] * 3)
    assert constant["fzA_z"].tolist() == [0.0] * 3
    assert constant["fzA_rank"].tolist() == [0.5] * 3
    for values in (silent, constant):
        assert all(array.dtype == np.float32 for array in values.values())


def test_single_spectra_keep_their_half_weight_without_merged_ones() -> None:
    fingerprints = [[1, 0], [0, 1], [1, 0]]
    complete, unmerged = _views(fingerprints), _views(fingerprints, modes=())
    for name in ("fzA_gap", "blk_fcfp4_gap"):
        halved = [value / 2 for value in cast(list[float], complete[name].tolist())]
        assert unmerged[name].tolist() == pytest.approx(halved), name


def test_block_views_split_the_fingerprint_exactly_at_its_block_edges() -> None:
    logits = np.tile(np.array([1.0, 3.0], np.float32), (3, 1, 1))
    last_ecfp4_bit = 4095
    values = view_features(
        np.array([[1, 0], [0, 1], [0, 0]], np.float32),
        logits,
        logits,
        np.array([1], np.int64),
        np.array([last_ecfp4_bit, last_ecfp4_bit + 1], np.int64),
        pairwise_rank_limit=7,
    )
    assert values["blk_ecfp4_gap"].tolist() == pytest.approx([0.0, -0.01, -0.01])
    assert values["blk_ecfp6_gap"].tolist() == pytest.approx([-0.03, 0.0, -0.03])


@pytest.mark.parametrize(
    ("limit", "top_three"),
    [(5, [0.5, 0.5, 1.0, 0.5, 0.5]), (4, [0.0] * 5)],
)
def test_spectra_gap_and_up_to_the_candidate_limit_rank_on_their_own(
    limit: int,
    top_three: list[float],
) -> None:
    falling, weakly_rising = np.arange(5, 0, -1), np.arange(1, 6) / 10
    logits = np.tile(np.stack([falling, weakly_rising]), (3, 1, 1)).astype(np.float32)
    values = view_features(
        np.eye(5, dtype=np.float32),
        logits,
        logits[:, :1],
        np.array([1], np.int64),
        np.arange(5, dtype=np.int64),
        pairwise_rank_limit=limit,
    )
    assert values["sp_top3_frac"].tolist() == top_three
    assert values["sp_gap_mean"].tolist() == pytest.approx(
        [-(step + (4 - step) / 10) / 2 / 100 for step in range(5)],
    )


def test_a_fourth_model_does_not_enter_the_three_model_views() -> None:
    fingerprints = np.array([[1, 0], [0, 1], [1, 0]], np.float32)
    logits = np.tile(np.array([1.0, 3.0], np.float32), (4, 1, 1))
    logits[3] = [90.0, -90.0]
    expected, actual = (
        view_features(
            fingerprints,
            logits[:models],
            logits[:models],
            np.array([1], np.int64),
            np.array([10, 8200], np.int64),
            pairwise_rank_limit=7,
        )
        for models in (3, 4)
    )
    for name, wanted in expected.items():
        assert actual[name].tolist() == wanted.tolist(), name


def test_spectrum_and_block_views_average_only_the_first_two_models() -> None:
    logits = np.array([[[1.0, 3.0]], [[1.0, 3.0]], [[5.0, -3.0]]], np.float32)
    values = view_features(
        np.array([[1, 0], [0, 1], [1, 0]], np.float32),
        logits,
        logits,
        np.array([1], np.int64),
        np.array([10, 8200], np.int64),
        pairwise_rank_limit=7,
    )
    ranks, gaps = [0.75, 0.0, 0.75], [-0.02, 0.0, -0.02]
    reversed_ranks = [0.25, 1.0, 0.25]
    expected = {
        "fzD_gap": [0.0, -0.08, 0.0],
        "fzD_rank": reversed_ranks,
        "rank_spread": [0.5, 1.0, 0.5],
        "rank_worst": [0.75, 1.0, 0.75],
        "fzABD_gap": [0.0, (1 - 7 / 3) / 100, 0.0],
        "fzABD_rank": reversed_ranks,
        "sp_rank_mean": ranks,
        "sp_gap_mean": gaps,
        "pol_pos_rank": ranks,
        "pol_pos_gap": gaps,
        "blk_ecfp4_gap": [0.0, -0.01, 0.0],
        "blk_fcfp4_gap": [-0.03, 0.0, -0.03],
        "blk_fcfp4_rank": ranks,
    }
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted, abs=1e-6), name


def test_formula_vocabulary_retains_all_elements_and_complete_grammar() -> None:
    vector = engine_formula_vector("CH2N3O4P5S6F7Cl8Br9I10")
    assert vector is not None
    assert vector.dtype == np.int64
    assert np.array_equal(vector, np.arange(1, 11, dtype=np.int64))
    repeated = np.zeros(10, np.int64)
    repeated[:2] = [5, 1]
    vector = engine_formula_vector("C2C3H+-")
    assert vector is not None
    assert np.array_equal(vector, repeated)
    vector = engine_formula_vector("+")
    assert vector is not None
    assert np.array_equal(vector, np.zeros(10, np.int64))
    for formula in ("", "NaCl", "C.2H", "xCH", "C1xH", "[C]"):
        assert engine_formula_vector(formula) is None


def test_peaks_without_masses_or_intensity_are_skipped_by_the_explanation() -> None:
    masses = np.array([10.0, 20.0, 30.0])
    valid = (np.array([10.0, 20.0]), np.array([1.0, 0.5]), "[M+H]+")
    blank = [
        (np.zeros(0), np.zeros(0), "[M+H]+"),
        (np.array([10.0]), np.zeros(1), "[M+H]+"),
    ]
    assert np.array_equal(
        main_fragment_features(masses, peaks=[*blank, valid]),
        main_fragment_features(masses, peaks=[valid]),
    )
    assert not main_fragment_features(masses, peaks=blank).any()


def test_main_ranker_top_gap_keeps_float32_subtraction() -> None:
    _, pool, _ = retrieval_inputs()
    rows = candidates(pool, target=100.0, ppm=10.0, fallback_ppm=30.0, drop_row=0)
    logits = np.array([0.0, 0.0, -0.2, 0.3, 0.0, 0.0, 0.0], np.float32)
    # The pinned Full1 bank loads exactly one checkpoint for these base columns.
    views = ModelViews(
        single=np.tile(logits[None, None], (1, 3, 1)),
        merged=np.tile(logits[None, None], (1, 2, 1)),
        single_elements=np.zeros((1, 3, 10), np.float32),
        merged_elements=np.zeros((1, 2, 10), np.float32),
        modes=np.array([1, -1], np.float32),
    )
    values, scores = _main_model_features(rows, views=views)
    assert np.array_equal(scores, np.array([-0.2, 0.3], np.float32))
    gap = values["fz_grp_gap"]
    assert isinstance(gap, float)
    assert np.float32(gap) == (np.float32(0.3) - np.float32(-0.2)) / 100.0


def test_analog_sum_is_correctly_rounded_float32_log1p() -> None:
    similarity = 0.46771079301834106
    values = _main_analog_features(
        # _main_analog_features isolates one candidate's single similarity term.
        np.ones((1, 1), np.float32),
        (Analog(sid=0, similarity=similarity),),
        np.array([[128]], np.uint8),
        1.0,
    )
    expected = np.array([math.log1p(np.float32(similarity))], np.float32)
    assert np.array_equal(values["ap_sum"], expected)


def test_main_likelihood_is_evaluated_in_float64_and_rounded_once() -> None:
    _, pool, _ = retrieval_inputs()
    rows = replace(
        candidates(pool, target=100.0, ppm=10.0, fallback_ppm=30.0),
        fingerprints=np.array(
            [[1, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0]],
            np.float32,
        ),
    )
    logits = np.array(
        [
            -0.32868582010269165,
            -0.17201346158981323,
            0.22252917289733887,
            -0.4066565930843353,
            -0.29706329107284546,
            0.056098613888025284,
            -0.24937939643859863,
        ],
        np.float32,
    )
    views = ModelViews(
        single=logits[None, None],
        merged=logits[None, None],
        # ModelViews holds one Full1 checkpoint and one source query spectrum.
        single_elements=np.zeros((1, 1, 10), np.float32),
        merged_elements=np.zeros((1, 1, 10), np.float32),
        modes=np.ones(1, np.float32),
    )
    values, _ = _main_model_features(rows, views=views)
    one = np.float32(1)
    probability = [
        one / (one + np.float32(math.exp(-z)))
        for z in cast(list[float], logits.tolist())
    ]
    likelihood = np.zeros(3, np.float32)
    for row, bits in enumerate(cast(list[list[float]], rows.fingerprints.tolist())):
        present = absent = np.float32(0)
        for bit, p in zip(bits, probability, strict=True):
            present += np.float32(bit) * np.float32(math.log(p))
            absent += np.float32(1 - bit) * np.float32(math.log(one - p))
        likelihood[row] = present + absent
    assert np.array_equal(values["fp_ll"], likelihood / np.float32(7) * 100)


def ranker_text(feature: int, *, scale: float = 1.0) -> str:
    """Serialize three stumps over the first three columns, led by one feature."""
    return model_text(
        stump(feature, left=-scale, right=scale),
        stump((feature + 1) % 3, left=0.5 * scale, right=-0.5 * scale),
        stump((feature + 2) % 3, left=0.25, right=0.75),
    )


def test_complete_tree_asset_bank_binds_features_and_averages_its_models(
    tmp_path: Path,
) -> None:
    models = [ranker_text(feature, scale=feature + 1.0) for feature in (0, 1, 2, 0)]
    payload = pickle.dumps(
        {
            "features": ["Column_0", "Column_1", "Column_2"],
            "boosters": models,
            "params": {},
            "rounds": 3,
        },
    )
    path = tmp_path / "ranker.pkl"
    path.write_bytes(payload)
    bank = TreeBank.load(path, hashlib.sha256(payload).hexdigest())
    query = np.array([[0.0, 1.0, -1.0], [2.0, 0.0, 3.0], [-1.0, -2.0, 0.0]], np.float32)
    actual = bank.score(query[:, ::-1], ["Column_2", "Column_1", "Column_0"])
    wanted = np.mean(
        [
            LightGBMModel.parse(text).predict(query.astype(np.float64))
            for text in models
        ],
        axis=0,
    )
    np.testing.assert_array_equal(actual, wanted, strict=True)
    first = LightGBMModel.parse(models[0]).predict(query.astype(np.float64))
    assert first.tolist()[0] == -1.0 - 0.5 + 0.25
    assert len(bank.models) == 4
    assert [len(model.trees) for model in bank.models] == [3, 3, 3, 3]
    with pytest.raises(ValueError, match="missing"):
        bank.score(query, ["Column_0", "other", "Column_2"])


def test_stage_b_text_is_read_as_a_complete_numeric_tree_asset(tmp_path: Path) -> None:
    text = ranker_text(0)
    path = tmp_path / "stageB.txt"
    path.write_text(text)
    model = load_tree(path, hashlib.sha256(text.encode()).hexdigest())
    assert len(model.trees) == 3
    assert model.features == ("Column_0", "Column_1", "Column_2")


def test_tree_asset_digest_is_checked_before_decoding(tmp_path: Path) -> None:
    path = tmp_path / "ranker.pkl"
    path.write_bytes(b"invalid model")
    with pytest.raises(RuntimeError, match="hashes to"):
        TreeBank.load(path, "0" * 64)
    with pytest.raises(ValueError, match="requires its SHA256"):
        TreeBank.load(path, "")


def test_tree_asset_rejects_pickled_runtime_objects(tmp_path: Path) -> None:
    payload = pickle.dumps(Path("runtime"))
    path = tmp_path / "ranker.pkl"
    path.write_bytes(payload)
    with pytest.raises(pickle.UnpicklingError, match="plain data"):
        TreeBank.load(path, hashlib.sha256(payload).hexdigest())


def test_each_booster_must_declare_the_complete_ranker_feature_order(
    tmp_path: Path,
) -> None:
    payload = pickle.dumps({"features": ["wrong"], "boosters": [ranker_text(0)]})
    path = tmp_path / "ranker.pkl"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="feature"):
        TreeBank.load(path, hashlib.sha256(payload).hexdigest())


class PreparedPaths:
    """Serve staged terminal paths and nullable identities from plain tables."""

    def __init__(
        self,
        rows: dict[tuple[str, Combo], tuple[ProposalPath, ...]] | None = None,
        identities: dict[str, tuple[str | None, str | None]] | None = None,
    ) -> None:
        self.rows: dict[tuple[str, Combo], tuple[ProposalPath, ...]] = dict(rows or {})
        self.identities: dict[str, tuple[str | None, str | None]] = dict(
            identities or {},
        )

    def paths(self, parent_smiles: str, combo: Combo) -> tuple[ProposalPath, ...]:
        """Require a staged pair, including an explicitly empty tuple."""
        return self.rows[parent_smiles, combo]

    def identity(self, smiles: str) -> tuple[str | None, str | None]:
        """Require an explicitly staged nullable molecular identity."""
        return self.identities[smiles]


def path(
    raw: str | None,
    standardized: str | None,
    *environments: tuple[int, int, int],
) -> ProposalPath:
    """Stage one terminal path whose identity the caller resolves."""
    return {
        "raw": raw,
        "standardized": standardized,
        "key": None,
        "skeleton": None,
        "environments": environments,
    }


def derivation_priors() -> DerivationPriors:
    """Back methyl ethers off to radius one and demethylation to its transform rate."""
    proposals = PreparedPaths(
        {
            ("CCO", ("methyl_O",)): (
                path("COCC", "CCOC", (11, 12, 13)),
                path("COC", "COC", (99, 99, 99)),
                path(None, "lost", (11, 12, 13)),
                path("unstandardized", None, (11, 12, 13)),
                path("CCOC", "CCOC", (99, 99, 99)),
            ),
            ("CCCCO", ("demethyl_O",)): (path("CCCO", "CCCO", (5, 5, 5)),),
        },
        {
            "CCCO": ("K1", "S1"),
            "CCOC": ("K2", "S2"),
            "COC": ("K3", "S3"),
            "C(C)OC": ("K2", "S2"),
            "COC(C)": ("K9", "S2"),
        },
    )
    return DerivationPriors(
        {
            "glob": 0.2,
            "tf": {"methyl_O": (3.0, 40.0), "demethyl_O": (4.0, 20.0)},
            "env": {
                1: {("methyl_O", 11): (10.0, 30.0)},
                2: {("methyl_O", 12): (1.0, 10.0)},
                3: {},
            },
        },
        proposals=proposals,
    )


# Smoothed rates (success + 2 * 0.2) / (count + 2) and the radius-one backoff.
METHYL: Final = (3.0 + 2 * 0.2) / (40.0 + 2)
DEMETHYL: Final = (4.0 + 2 * 0.2) / (20.0 + 2)
SITE: Final = (10.0 + 2 * METHYL) / (30.0 + 2)


def test_prior_groups_keep_each_products_best_site_and_sibling_rank() -> None:
    priors = derivation_priors()
    assert priors.p_transform("methyl_O") == METHYL
    assert priors.p_transform("unseen") == 0.2
    assert priors.p_site("methyl_O", (11, 12, 13)) == SITE
    assert priors.p_site("methyl_O", (99, 99, 99)) == METHYL
    group = priors.group("CCO", ("methyl_O",))
    assert tuple(group) == ("CCOC", "COC")
    assert group["CCOC"] == PriorFeatures(
        tf_logfr=math.log(METHYL),
        site_logfr=math.log(SITE),
        sibling_rank=1,
        siblings=2,
    )
    assert group["COC"] == PriorFeatures(
        tf_logfr=math.log(METHYL),
        site_logfr=math.log(METHYL),
        sibling_rank=2,
        siblings=2,
    )
    assert priors.group("CCO", ("methyl_O",)) is group
    assert combo_mass(("methyl_O",)) == pytest.approx(12.0 + 2 * 1.00782503207)
    assert combo_mass(("methyl_O", "demethyl_O")) == 0.0
    assert combo_mass(("dehexose2",)) < 0


def test_site_priors_back_off_through_all_three_radii_and_sum_over_steps() -> None:
    best_site, worse_site = (1, 2, 3), (1, 9, 9)
    proposals = PreparedPaths(
        {
            ("CCO", ("a", "b")): (
                path("x", "X", best_site, (9, 9, 9)),
                path("x", "X", worse_site, (9, 9, 9)),
            ),
        },
    )
    priors = DerivationPriors(
        {
            "glob": 0.2,
            "tf": {"a": (0.0, 20.0), "b": (10.0, 20.0)},
            "env": {
                1: {("a", 1): (10.0, 20.0)},
                2: {("a", 2): (15.0, 20.0)},
                3: {("a", 3): (20.0, 20.0)},
            },
        },
        proposals=proposals,
    )
    transform = {"a": 0.4 / 22.0, "b": 10.4 / 22.0}
    first = (10.0 + 2 * transform["a"]) / 22.0
    second = (15.0 + 2 * first) / 22.0
    third = (20.0 + 2 * second) / 22.0
    assert priors.p_site("a", (1, 9, 9)) == pytest.approx(first)
    assert priors.p_site("a", (1, 2, 9)) == pytest.approx(second)
    assert priors.p_site("a", (1, 2, 3)) == pytest.approx(third)
    row = priors.group("CCO", ("a", "b"))["X"]
    assert row.site_logfr == pytest.approx(math.log(third) + math.log(transform["b"]))
    assert row.tf_logfr == pytest.approx(
        math.log(transform["a"]) + math.log(transform["b"]),
    )


def derivation_context() -> DerivationContext:
    """Bind a supported pool alcohol, two generated ethers and an unsupported row."""
    return DerivationContext(
        smiles=("CCCO", "CCOC", "COC", "OCC"),
        keys=("K1", "K2", "K3", None),
        formulas=("C3H8O", "C3H8O", "C2H6O", "C2H6O"),
        generated=np.array([False, True, True, False]),
        parent_sid=np.array([-1, 0, 0, -1], np.int64),
        similarities=np.array([0.0, 0.9, 0.5, 0.0]),
        combos=(None, ("methyl_O",), ("methyl_O",), None),
        analog_sid=np.array([0, 1], np.int64),
        model_score=np.array([0.1, 0.3, 0.2, 0.0], np.float32),
        parent_smiles=("CCO", "CCCCO"),
        logs=(
            DerivationLog(
                parent=1,
                similarity=0.6,
                combo=("demethyl_O",),
                kind="pool",
                how="smi",
                identity="CCCO",
            ),
        ),
    )


def test_aggregates_take_each_supports_parent_combo_and_best_prior() -> None:
    priors = derivation_priors()
    context = derivation_context()
    evidence = supports(context, proposals=priors.proposals)
    assert evidence == [
        [(1, 0.6, ("demethyl_O",))],
        [(0, 0.9, ("methyl_O",))],
        [(0, 0.5, ("methyl_O",))],
        [],
    ]
    values = aggregate(context, priors=priors, evidence=evidence)
    expected = {
        "n_par": [1, 1, 1, 0],
        "best_sim": [0.6, 0.9, 0.5, 0.0],
        "sum_sim4": [0.6**4, 0.9**4, 0.5**4, 0.0],
        "min_steps": [1, 1, 1, 0],
        "par_rank": [1, 0, 0, 10],
        "n_combo": [1, 1, 1, 0],
        "tf_logfr": [math.log(DEMETHYL), math.log(METHYL), math.log(METHYL), -25],
        "site_logfr": [math.log(DEMETHYL), math.log(SITE), math.log(METHYL), -25],
        "sib_rank": [1, 1, 2, 0],
        "n_sib": [1, 2, 2, 0],
        "sib_frac": [0, 0, 1, -1],
        "prior_miss": [0, 0, 0, 0],
        "best_sim_nz": [0.6, 0.9, 0.5, 0.0],
        "best_sim_zd": [0, 0, 0, 0],
        "zd_only": [0, 0, 0, 0],
    }
    assert set(values) == set(expected)
    for name, wanted in expected.items():
        assert values[name].tolist() == pytest.approx(wanted), name
    features = derivation_features(context, priors=priors)
    assert len(features) == 41
    assert all(array.dtype == np.float32 for array in features.values())
    rows = {
        "dp_hit": [1, 0, 0, 0],
        "dp_n_par": [1, 0, 0, 0],
        "dp_best_sim": [0.6, 0, 0, 0],
        "dp_rank_sim": [0, -1, -1, 1],
        "dp_iso_n_hit": [math.log(2), math.log(2), 0, 0],
        "dp_q_n_hit": [math.log(2)] * 4,
        "dg_n_par": [0, 1, 1, 0],
        "dg_sib_rank": [0, 1, 2, 0],
        "dp_rank_fz_hit": [0, -1, -1, -1],
        "dg_rank_sup": [-1, 0, 1, -1],
        "dj_rank_site_der": [0.5, 0, 1, -1],
        "dj_rank_fz_der": [1, 0, 0.5, -1],
        "dg_rank_site": [-1, 0, 1, -1],
        "dj_rank_sim": [1 / 3, 0, 2 / 3, 1],
        "ds_n": [math.log(2), math.log(3), math.log(3), 0],
        "ds_fz_rank": [0, 0, 1, -1],
        "ds_fz_gap": [0, 0, -0.1 / 100, -10],
        "ds_site_rank": [0, 0, 1, -1],
        "ds_fm_site_rank": [1, 0, 0, -1],
    }
    for name, wanted in rows.items():
        assert features[name].tolist() == pytest.approx(wanted, abs=1e-6), name


def test_pool_isomers_gap_their_support_and_far_siblings_are_clipped() -> None:
    context = replace(
        derivation_context(),
        formulas=("C3H8O",) * 4,
        model_score=np.array([0.0, 5000.0, 0.0, 0.0], np.float32),
    )
    features = derivation_features(context, priors=derivation_priors())
    for name in ("dp_iso_sim_gap", "dp_iso_nz_gap"):
        assert features[name].tolist() == pytest.approx([0.0, 0.0, 0.0, -0.6])
    assert features["ds_fz_gap"].tolist() == [0.0, 0.0, -10.0, -10.0]


def test_nonfinite_derivation_evidence_is_published_as_zero() -> None:
    context = derivation_context()
    (log,) = context.logs
    with np.errstate(invalid="ignore"):
        features = derivation_features(
            replace(
                context,
                formulas=("C3H8O",) * 4,
                logs=(replace(log, similarity=math.inf),),
            ),
            priors=derivation_priors(),
        )
    assert features["dp_best_sim"].tolist() == [0.0] * 4
    assert features["dp_iso_sim_gap"].tolist() == [0.0] * 4


def test_aggregates_keep_the_best_support_of_each_parent() -> None:
    single, double = ("methyl_O",), ("methyl_O", "demethyl_O")
    values = aggregated(
        [(0, 0.9, single), (0, 0.4, single), (0, 0.7, double)],
        priors=unproposed_priors(double),
    )
    assert (values["n_par"], values["best_sim"], values["n_combo"]) == (1, 0.9, 2)
    assert (values["best_sim_nz"], values["best_sim_zd"]) == (0.9, 0.7)
    assert (values["zd_only"], values["par_rank"]) == (0, 1)


def test_only_transforms_that_move_no_mass_count_as_neutral() -> None:
    returned, oxygen_for_methylene = ("methyl_O", "demethyl_O"), ("deketo", "methyl_c")
    names = ("best_sim_nz", "best_sim_zd", "zd_only")
    for combo, expected in (
        (returned, [0, 0.7, 1]),
        (oxygen_for_methylene, [0.7, 0, 0]),
    ):
        values = aggregated([(0, 0.7, combo)], priors=unproposed_priors(combo))
        assert [values[name] for name in names] == expected, combo


def unproposed_priors(combo: Combo) -> DerivationPriors:
    """Return the priors with a staged transform that yields no product."""
    priors = derivation_priors()
    assert isinstance(priors.proposals, PreparedPaths)
    priors.proposals.rows["CCO", combo] = ()
    return priors


def aggregated(
    items: list[Support],
    *,
    priors: DerivationPriors,
    key: str | None = "K2",
) -> dict[str, float]:
    """Aggregate one candidate's supports, listed after an unsupported candidate."""
    context = replace(
        derivation_context(),
        smiles=("OCC", "CCOC"),
        keys=(None, key),
        analog_sid=np.array([1, 0], np.int64),
    )
    values = aggregate(context, priors=priors, evidence=[[], items])
    return {name: column.item(1) for name, column in values.items()}


def test_unranked_parents_and_impossible_transforms_stop_at_their_sentinels() -> None:
    proposals = PreparedPaths({("CCO", ("methyl_O",)): ()}, {"CCOC": ("K2", "S2")})
    priors = DerivationPriors(
        {"glob": 0.2, "tf": {"methyl_O": (0.0, 1e13)}, "env": {1: {}, 2: {}, 3: {}}},
        proposals=proposals,
    )
    context = replace(
        derivation_context(),
        smiles=("CCOC", "", "", ""),
        keys=("K2", None, None, None),
        parent_smiles=("unranked", "unranked", "CCO"),
    )
    values = aggregate(
        context,
        priors=priors,
        evidence=[[(2, 0.5, ("methyl_O",))], [], [], []],
    )
    assert values["par_rank"].tolist() == [10.0] * 4
    assert values["tf_logfr"].item(0) == values["site_logfr"].item(0) == -25.0
    assert values["prior_miss"].item(0) == 1.0


@pytest.mark.parametrize("key", ["K2", None])
def test_a_candidates_own_product_prior_outranks_its_better_aliases(
    key: str | None,
) -> None:
    proposals = PreparedPaths(
        {
            ("CCO", ("methyl_O",)): (
                path("a", "C(C)OC", (11, 0, 0)),
                path("b", "CCOC", (21, 0, 0)),
                path("c", "COC", (31, 0, 0)),
            ),
        },
        {"CCOC": ("K2", "S2"), "C(C)OC": ("K2", "S2"), "COC": ("K3", "S3")},
    )
    priors = DerivationPriors(
        {
            "glob": 0.2,
            "tf": {"methyl_O": (18.0, 40.0)},
            "env": {
                1: {
                    ("methyl_O", 11): (30.0, 30.0),
                    ("methyl_O", 21): (15.0, 30.0),
                    ("methyl_O", 31): (1.0, 30.0),
                },
                2: {},
                3: {},
            },
        },
        proposals=proposals,
    )
    rate = (15.0 + 2 * (18.0 + 0.4) / 42.0) / 32.0
    values = aggregated([(0, 0.9, ("methyl_O",))], key=key, priors=priors)
    assert values["site_logfr"] == pytest.approx(math.log(rate))
    assert (values["sib_rank"], values["n_sib"], values["sib_frac"]) == (2, 3, 0.5)
    assert values["prior_miss"] == 0.0


def test_a_generated_log_may_resolve_to_pool_candidates_alone() -> None:
    proposals = PreparedPaths(identities={"alias": ("K1", "S1")})
    (log,) = derivation_context().logs
    context = replace(
        derivation_context(),
        logs=(replace(log, kind="gen", identity="alias"),),
    )
    assert supports(context, proposals=proposals)[0] == [(1, 0.6, ("demethyl_O",))]


def test_support_identity_routes_keep_generated_duplicates_and_known_invalid_keys() -> (
    None
):
    proposals = PreparedPaths()
    proposals.identities.update(
        fallback=("shared", "skeleton"),
        known_invalid=(None, None),
    )
    routes: tuple[
        tuple[Combo | None, Literal["pool", "gen"], Literal["smi", "key"], str | None],
        ...,
    ] = (
        (("a",), "pool", "smi", "pool"),
        (None, "pool", "smi", "pool"),
        (("a",), "gen", "smi", "duplicate"),
        (("b",), "pool", "key", "shared"),
        (("b",), "gen", "key", "shared"),
        (("a",), "gen", "smi", "fallback"),
        (("a",), "gen", "smi", "known_invalid"),
        (("a",), "gen", "key", None),
    )
    context = DerivationContext(
        smiles=("pool", "duplicate", "duplicate", "earlier", "invalid"),
        keys=("shared", "shared", "shared", "shared", None),
        formulas=("",) * 5,
        generated=np.array([False, True, True, True, True]),
        parent_sid=np.array([-1, -1, 2, 3, 4], np.int64),
        similarities=np.array([0, 0.2, 0.3, 0.4, 0.5]),
        combos=(None, ("a",), None, ("a",), ("b",)),
        analog_sid=np.zeros(0, np.int64),
        model_score=np.zeros(5),
        parent_smiles=(),
        logs=tuple(
            DerivationLog(
                parent=7,
                similarity=0.75,
                combo=combo,
                kind=kind,
                how=how,
                identity=identity,
            )
            for combo, kind, how, identity in routes
        ),
    )
    a, b = (7, 0.75, ("a",)), (7, 0.75, ("b",))
    assert supports(context, proposals=proposals) == [
        [a, b, a],
        [a, b, a],
        [a, b, a],
        [(3, 0.4, ("a",)), b, a],
        [(4, 0.5, ("b",)), a],
    ]
    with pytest.raises(ValueError, match="zip"):
        supports(replace(context, keys=()), proposals=proposals)
    invalid = DerivationLog(
        parent=0,
        similarity=1.0,
        combo=("a",),
        kind="gen",
        how="smi",
        identity=None,
    )
    with pytest.raises(ValueError, match=r"^A generated SMILES log has no SMILES\.$"):
        supports(replace(context, logs=(invalid,)), proposals=proposals)


def test_group_rejects_invalid_paths_preserves_empty_products_and_evicts_only_after5000() -> (
    None
):
    proposals = PreparedPaths()
    row: ProposalPath = {
        "raw": "",
        "standardized": "",
        "key": None,
        "skeleton": "",
        "environments": ((-1, -1, -1),),
    }
    serialization_failure: ProposalPath = {**row, "raw": None}
    standardization_failure: ProposalPath = {**row, "standardized": None}
    proposals.rows["", ("a",)] = (serialization_failure, standardization_failure, row)
    priors = DerivationPriors(
        {"glob": 0.2, "tf": {}, "env": {1: {}, 2: {}, 3: {}}},
        proposals=proposals,
    )
    assert tuple(priors.group("", ("a",))) == ("",)
    first = priors.group("", ("a",))
    for index in range(5_000):
        proposals.rows[str(index), ("a",)] = ()
        assert priors.group(str(index), ("a",)) == {}
    assert priors.group("", ("a",)) is first
    proposals.rows["last", ("a",)] = ()
    assert priors.group("last", ("a",)) == {}
    assert priors.group("", ("a",)) == first
    assert priors.group("", ("a",)) is not first


def test_prior_asset_pin_preserves_all_tables_and_metadata_without_runtime_objects(
    tmp_path: Path,
) -> None:
    proposals = PreparedPaths()
    tables: PriorTables = {
        "glob": 0.2,
        "tf": {"a": (3.0, 30.0)},
        "env": {1: {("a", 4): (2.0, 20.0)}, 2: {}, 3: {}},
        "meta": {"description": "complete tiny table", "rows": 2},
    }
    path = tmp_path / "prior.pkl"
    path.write_bytes(pickle.dumps(tables))
    seal = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = DerivationPriors.load(path, expected_sha256=seal, proposals=proposals)
    assert loaded.tables == tables
    assert loaded.proposals is proposals
    assert loaded.p_site("a", (4, 5, 6)) == (
        2.0 + 2.0 * ((3.0 + 2.0 * 0.2) / (30.0 + 2.0))
    ) / (20.0 + 2.0)
    with pytest.raises(RuntimeError, match="hashes to"):
        DerivationPriors.load(path, expected_sha256="invalid", proposals=proposals)
    path.write_bytes(pickle.dumps(Path("forbidden-runtime-object")))
    with pytest.raises(pickle.UnpicklingError, match="plain data"):
        DerivationPriors.load(
            path,
            expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            proposals=proposals,
        )


def test_complete_paths_keep_invalids_multiplicity_zero_pairs_and_missing_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    header = {"format_version": 1, "rdkit": IDENTITY_RDKIT}
    (tmp_path / "manifest.json").write_text(json_dumps(header))
    requests: list[dict[str, object]] = [
        {
            "parent_smiles": "parent",
            "combo": ["a", "b"],
            "max_first": 32,
            "max_second": 16,
            "max_mols": 24,
            "terminal_count": 2,
            "applications": "parent\ta\t32\t2",
        },
        {
            "parent_smiles": "empty",
            "combo": ["a"],
            "max_first": 32,
            "max_second": 16,
            "max_mols": 24,
            "terminal_count": 0,
            "applications": "empty\ta\t32\t0",
        },
    ]
    requests.append({**requests[0], "terminal_count": 0, "max_mols": 0})
    paths = [
        {
            "request": 0,
            "position": index,
            "raw": "raw" if index == 0 else None,
            "standardized": "product" if index == 0 else None,
            "key": "key" if index == 0 else None,
            "skeleton": "skeleton" if index == 0 else None,
            "environments": [[-1, 7, 7], [2, 3, 4]],
        }
        for index in range(2)
    ]
    identities = [
        {"smiles": "candidate", "key": "key", "skeleton": "skeleton"},
        {"smiles": "candidate", "key": "later", "skeleton": "later"},
        {"smiles": "invalid", "key": None, "skeleton": None},
    ]
    parquet.write_table(Table.from_pylist(requests), tmp_path / "requests.parquet")
    parquet.write_table(Table.from_pylist(paths), tmp_path / "paths.parquet")
    parquet.write_table(Table.from_pylist(identities), tmp_path / "identities.parquet")
    table = DerivationTable(tmp_path)
    assert table.paths("parent", ("a", "b")) == (
        {
            "request": 0,
            "position": 0,
            "raw": "raw",
            "standardized": "product",
            "key": "key",
            "skeleton": "skeleton",
            "environments": ((-1, 7, 7), (2, 3, 4)),
        },
        {
            "request": 0,
            "position": 1,
            "raw": None,
            "standardized": None,
            "key": None,
            "skeleton": None,
            "environments": ((-1, 7, 7), (2, 3, 4)),
        },
    )
    assert table.paths("empty", ("a",)) == ()
    assert table.identity("candidate") == ("key", "skeleton")
    assert table.identity("invalid") == (None, None)
    for call in (
        lambda: table.paths("unstaged", ("a",)),
        lambda: table.identity("unstaged"),
    ):
        with pytest.raises(KeyError, match="unstaged"):
            call()
    for altered in ([{**requests[0], "terminal_count": 1}, requests[1]], [requests[1]]):
        parquet.write_table(Table.from_pylist(altered), tmp_path / "requests.parquet")
        with pytest.raises(
            ValueError,
            match=r"^Derivation terminal path layout differs from its headers\.$",
        ):
            DerivationTable(tmp_path)
    parquet.write_table(Table.from_pylist(requests), tmp_path / "requests.parquet")
    parquet.write_table(
        Table.from_pylist([*paths, {**paths[0], "request": 99}]),
        tmp_path / "paths.parquet",
    )
    with pytest.raises(
        ValueError,
        match=r"^Derivation terminal path layout differs from its headers\.$",
    ):
        DerivationTable(tmp_path)
    parquet.write_table(
        Table.from_pylist([{**row, "position": 0} for row in paths]),
        tmp_path / "paths.parquet",
    )
    with pytest.raises(
        ValueError,
        match=r"^Derivation terminal path layout differs from its headers\.$",
    ):
        DerivationTable(tmp_path)
    for altered_header in (
        {"format_version": 2, "rdkit": IDENTITY_RDKIT},
        {"format_version": 1, "rdkit": SIMULATOR_RDKIT},
    ):
        (tmp_path / "manifest.json").write_text(json_dumps(altered_header))
        with pytest.raises(
            ValueError,
            match=r"^Derivation data requires format 1 and RDKit 2026\.03\.3\.$",
        ):
            DerivationTable(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json_dumps({"format_version": True, "rdkit": IDENTITY_RDKIT}),
    )
    with pytest.raises(ValueError, match="cannot read True as int"):
        DerivationTable(tmp_path)


def test_selected_features_preserve_duplicates_order_dtype_and_empty_rows() -> None:
    values = {
        "base": np.array([3, 7, 3], np.float32),
        "family__value": np.array([11, 13, 11], np.float32),
    }
    result = select_features(values, names=("family__value", "base"), count=3)
    np.testing.assert_array_equal(result, [[11, 3], [13, 7], [11, 3]])
    assert result.dtype == np.float32
    assert result.flags.c_contiguous
    empty = select_features({"x": np.zeros(0, np.float32)}, names=("x",), count=0)
    assert empty.shape == (0, 1)
    no_columns = select_features({}, names=(), count=2)
    assert no_columns.shape == (2, 0)
    assert no_columns.dtype == np.float32
    with pytest.raises(ValueError, match=r"missing.*absent"):
        select_features(values, names=("absent",), count=3)
    with pytest.raises(
        ValueError,
        match=r"^Feature vectors differ from the candidate positions\.$",
    ):
        select_features(values, names=("base",), count=2)
    with pytest.raises(ValueError, match=r"^Every feature must be one-dimensional\.$"):
        # select_features must reject a column matrix in place of a flat vector.
        select_features({"x": np.zeros((3, 1), np.float32)}, names=("x",), count=3)


def test_representatives_keep_the_richest_spectrum_per_structure_mode_and_library() -> (
    None
):
    library, _, _ = retrieval_inputs()
    expected = [8, 10, 2, 1, 12, 4, 3, 5, 6, 7, 9, 11]
    for merge in (PolarityMerge.Config(), None):
        config = MainRetrieval.Config()
        config.merge = merge
        assert config.make().representatives(library).tolist() == expected
    count = 37
    ties = replace(
        library,
        sid=np.arange(count, dtype=np.int64)[::-1],
        mode=np.array([-1, 0, 1], dtype=np.int8)[np.arange(count) % 3],
        library=(np.arange(count) % 11).astype(np.int8),
        peak_count=(np.arange(count) % 4 + 2).astype(np.int32),
        mass=np.full(count, 100.0, dtype=np.float64),
    )
    representatives = MainRetrieval.Config().make().representatives(ties)
    assert representatives.tolist() == list(range(count))[::-1]
    empty = replace(
        ties,
        sid=ties.sid[:0],
        mode=ties.mode[:0],
        library=ties.library[:0],
        peak_count=ties.peak_count[:0],
        mass=ties.mass[:0],
    )
    assert MainRetrieval.Config().make().representatives(empty).shape == (0,)


def test_analogs_keep_strict_best_structures_and_every_exclusion() -> None:
    library, _, spectra = retrieval_inputs()
    for merge in (PolarityMerge.Config(), None):
        config = MainRetrieval.Config()
        config.n_analog = 2
        config.merge = merge
        search = config.make()
        analogs = search.analogs(spectra, library=library, target=100.0)
        assert 0 < len(analogs) <= 2
        assert len({analog.sid for analog in analogs}) == len(analogs)
        similarity = [analog.similarity for analog in analogs]
        assert similarity == sorted(similarity, reverse=True)
        assert analogs[0] == Analog(
            sid=5,
            similarity=1.0,
            shift=-10.0,
            natural_product=True,
        )
        for analog in analogs:
            assert analog.shift == 100.0 - library.structure_mass[analog.sid]
        withheld = search.analogs(
            spectra,
            library=library,
            target=100.0,
            excluded_sid=analogs[0].sid,
        )
        assert analogs[0].sid not in {analog.sid for analog in withheld}
        masked = search.analogs(
            spectra,
            library=library,
            target=100.0,
            excluded=np.ones(13, np.bool_),
        )
        assert masked == ()
        other_library = search.analogs(
            spectra,
            library=library,
            target=100.0,
            excluded_sid=analogs[0].sid,
            excluded_library=99,
        )
        assert other_library == analogs
        assert search.analogs(spectra, library=library, target=900.0) == ()
        assert search.analogs(spectra[2:], library=library, target=100.0) == ()
    partition_library = replace(library, library=library.library.copy())
    partition_library.library[0] = 1
    config = MainRetrieval.Config()
    config.n_analog = 2
    partition = config.make()
    representatives = partition.representatives(partition_library)
    assert (
        len(representatives[partition_library.mode[representatives] == 1])
        > 4 * config.n_analog
    )
    assert (
        0
        < len(partition.analogs(spectra, library=partition_library, target=100.0))
        <= 2
    )


def test_analogs_keep_the_first_equal_row_and_replace_on_a_better_one() -> None:
    library = SpectralLibrary(
        offsets=np.arange(0, 9, 2, dtype=np.int64),
        mz=np.array([20, 30, 20, 30, 20, 50, 20, 30], np.float32),
        intensity=np.tile(np.array([1, 2], np.float32), 4),
        structure_mass=np.array([100.0, 100.0]),
        keys=("first", "second"),
        smiles=("C", "CC"),
        sid=np.array([0, 0, 1, 1], np.int64),
        library=np.array([0, 2, 0, 10], np.int8),
        mode=np.ones(4, np.int8),
        instrument=np.zeros(4, np.int8),
        adduct=np.zeros(4, np.int16),
        precursor=np.full(4, 101.0),
        peak_count=np.full(4, 2, np.int32),
        mass=np.full(4, 100.0),
        order=np.arange(4, dtype=np.int64),
        mass_sorted=np.full(4, 100.0),
    )
    query: SpectrumRequest = {
        "mz": [20.0, 30.0],
        "it": [1.0, 2.0],
        "mode": 1,
        "prec": 101.0,
        "adduct": "[M+H]+",
    }
    analogs = (
        MainRetrieval.Config().make().analogs([query], library=library, target=100.0)
    )
    assert [(analog.sid, analog.natural_product) for analog in analogs] == [
        (0, False),
        (1, True),
    ]
    assert analogs[0].similarity == analogs[1].similarity
    assert [analog.shift for analog in analogs] == [0.0, 0.0]


def test_analogs_are_natural_products_by_their_source_library() -> None:
    codes = range(12)
    analogs = (
        MainRetrieval.Config()
        .make()
        .analogs(
            [retrieval_query([20.0, 30.0])],
            library=uniform_library(sids=codes, sources=codes),
            target=100.0,
        )
    )
    natural = {analog.sid for analog in analogs if analog.natural_product}
    assert len(analogs) == len(codes)
    assert natural == {2, 3, 4, 5, 6, 7, 10}


def test_a_withheld_structure_and_flagged_spectra_are_both_excluded() -> None:
    library = uniform_library(sids=(0, 1, 2), sources=(0, 0, 1))
    search = MainRetrieval.Config().make()
    query = [retrieval_query([20.0, 30.0])]
    for source, flagged, expected in (
        (0, False, {1, 2}),
        (1, False, {0, 1, 2}),
        (0, True, {2}),
    ):
        analogs = search.analogs(
            query,
            library=library,
            target=100.0,
            excluded=np.array([False, flagged, False]),
            excluded_sid=0,
            excluded_library=source,
        )
        assert {analog.sid for analog in analogs} == expected


def test_the_analog_window_includes_its_upper_mass() -> None:
    library = uniform_library(sids=(0, 1, 2), masses=(100.0, 300.0, 300.5))
    analogs = (
        MainRetrieval.Config()
        .make()
        .analogs([retrieval_query([20.0, 30.0])], library=library, target=100.0)
    )
    assert {analog.sid for analog in analogs} == {0, 1}


@pytest.mark.parametrize("positive_peaks", [[], [20.0, 30.0]])
def test_a_polarity_without_peaks_or_library_spectra_does_not_stop_the_next(
    positive_peaks: list[float],
) -> None:
    library = uniform_library(sids=(0,), mode=-1)
    negative: SpectrumRequest = {**retrieval_query([20.0, 30.0]), "mode": -1}
    analogs = (
        MainRetrieval.Config()
        .make()
        .analogs(
            [retrieval_query(positive_peaks), negative],
            library=library,
            target=100.0,
        )
    )
    assert [analog.sid for analog in analogs] == [0]


def test_analogs_match_peaks_shifted_by_the_mass_difference() -> None:
    library = uniform_library(sids=(0,), masses=(85.0,))
    analogs = (
        MainRetrieval.Config()
        .make()
        .analogs([retrieval_query([35.0, 45.0])], library=library, target=100.0)
    )
    assert [analog.shift for analog in analogs] == [15.0]
    assert analogs[0].similarity == pytest.approx(1.0)


def test_spectra_of_one_polarity_search_as_one_merged_query() -> None:
    library = uniform_library(sids=(0,))
    halves = [retrieval_query([20.0]), retrieval_query([30.0])]
    config = MainRetrieval.Config()
    merged = config.make().analogs(halves, library=library, target=100.0)
    config.merge = None
    separate = config.make().analogs(halves, library=library, target=100.0)
    assert merged[0].similarity == pytest.approx(1.0)
    assert separate[0].similarity < 0.9


def test_the_best_scored_library_rows_survive_the_analog_cap() -> None:
    library = uniform_library(sids=range(6))
    library.mz[:-2] = 500.0 + np.arange(10)
    config = MainRetrieval.Config()
    config.n_analog = 1
    query = [retrieval_query([20.0, 30.0])]
    analogs = config.make().analogs(query, library=library, target=100.0)
    assert [analog.sid for analog in analogs] == [5]


def uniform_library(
    *,
    sids: Sequence[int],
    sources: Sequence[int] = (),
    masses: Sequence[float] = (),
    mode: int = 1,
) -> SpectralLibrary:
    """Hold the peaks 20 and 30 Da once per structure, in increasing mass."""
    count = len(sids)
    mass = np.array(masses or [100.0] * count)
    return SpectralLibrary(
        offsets=2 * np.arange(count + 1, dtype=np.int64),
        mz=np.array([20, 30] * count, np.float32),
        intensity=np.ones(2 * count, np.float32),
        structure_mass=mass,
        keys=tuple(f"key{sid}" for sid in sids),
        smiles=tuple("C" * (sid + 1) for sid in sids),
        sid=np.array(sids, np.int64),
        library=np.array(sources or [0] * count, np.int8),
        mode=np.full(count, mode, np.int8),
        instrument=np.zeros(count, np.int8),
        adduct=np.zeros(count, np.int16),
        precursor=mass + 1.0,
        peak_count=np.full(count, 2, np.int32),
        mass=mass,
        order=np.arange(count, dtype=np.int64),
        mass_sorted=mass,
    )


def retrieval_query(peaks: Sequence[float]) -> SpectrumRequest:
    """Observe equally strong positive peaks at the given ion masses."""
    return {
        "mz": list(peaks),
        "it": [1.0] * len(peaks),
        "prec": 101.0,
        "adduct": "[M+H]+",
        "mode": 1,
    }


def generated_candidates() -> list[GeneratedCandidate]:
    """Return an alias of pool key a and a new structure, both near 100 Da."""
    return [
        GeneratedCandidate(
            smiles="C",
            key="a",
            formula="CH4",
            mass=100.0,
            heavy_atoms=1,
            fingerprint=np.arange(7, dtype=np.float32) % 2,
            fragments=np.array([12, 13, 14], dtype=np.float64),
            parent_similarity=0.75,
            steps=1,
            parent_tanimoto=0.5,
        ),
        GeneratedCandidate(
            smiles="CC",
            key="new",
            formula="C2H6",
            mass=100.001,
            heavy_atoms=2,
            fingerprint=np.equal(np.arange(7) % 3, 0).astype(np.float32),
            fragments=np.array([22, 23], dtype=np.float64),
            parent_similarity=0.5,
            steps=2,
            parent_tanimoto=0.25,
        ),
    ]


def test_candidates_append_products_to_the_window_or_its_fallback() -> None:
    _, pool, _ = retrieval_inputs()
    generated = generated_candidates()
    rows = candidates(
        pool,
        target=100.0,
        ppm=10.0,
        fallback_ppm=30.0,
        generated=generated,
    )
    identities = rows.candidates
    assert identities.smiles == ("C", "CC", "C", "C", "CC")
    assert identities.keys == ("a", "b", "a", "a", "new")
    assert identities.formulas == ("CH4", "C2H6", "CH4", "CH4", "C2H6")
    assert identities.sources == ("pool", "pool", "pool", "generated", "generated")
    assert identities.pool_rows.tolist() == [0, 1, 2, -1, -1]
    assert identities.generated.tolist() == [False] * 3 + [True] * 2
    assert rows.mass.tolist() == [99.999, 100.0, 100.001, 100.0, 100.001]
    assert rows.heavy_atoms.tolist() == [1, 2, 1, 1, 2]
    assert rows.train_sid.tolist() == [0, 1, 2, -1, -1]
    assert rows.fingerprints.tolist() == [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 1, 0],
        [1, 0, 0, 1, 0, 0, 1],
    ]
    assert rows.fingerprints.dtype == np.float32
    assert rows.fragments[:3] == (None, None, None)
    assert [row.tolist() for row in rows.fragments[3:] if row is not None] == [
        [12, 13, 14],
        [22, 23],
    ]
    assert rows.parent_similarity.tolist() == [0, 0, 0, 0.75, 0.5]
    assert rows.steps.tolist() == [0, 0, 0, 1, 2]
    assert rows.parent_tanimoto.tolist() == [0, 0, 0, 0.5, 0.25]
    fallback = candidates(pool, target=100.004, ppm=10.0, fallback_ppm=30.0)
    assert fallback.candidates.pool_rows.tolist() == [2, 3]
    dropped = candidates(pool, target=100.0, ppm=10.0, fallback_ppm=30.0, drop_row=0)
    assert dropped.candidates.pool_rows.tolist() == [1, 2]
    distant = candidates(pool, target=900.0, ppm=10.0, fallback_ppm=30.0)
    assert distant.mass.shape == (0,)
    assert distant.fingerprints.shape == (0, 7)
    only = candidates(
        pool,
        target=900.0,
        ppm=10.0,
        fallback_ppm=30.0,
        generated=generated,
    )
    assert only.candidates.sources == ("generated", "generated")


def test_candidate_metadata_retains_each_admitted_parent_and_path() -> None:
    _, pool, _ = retrieval_inputs()
    product = GeneratedCandidate(
        smiles="CCOC",
        key="generated",
        formula="C3H8O",
        mass=100.0,
        heavy_atoms=4,
        fingerprint=np.zeros(7, np.float32),
        fragments=np.array([15.0, 30.0]),
        parent_similarity=0.75,
        steps=1,
        parent_tanimoto=0.5,
        parent_sid=7,
        combo=("methyl_O",),
        raw="COCC",
    )
    rows = candidates(
        pool,
        target=100.0,
        ppm=10.0,
        fallback_ppm=30.0,
        generated=(product, product),
    )
    np.testing.assert_array_equal(rows.parent_sid, [-1, -1, -1, 7, 7])
    assert rows.combos == (None, None, None, ("methyl_O",), ("methyl_O",))
    assert rows.raw == (None, None, None, "COCC", "COCC")
    empty = candidates(pool, target=900.0, ppm=10.0, fallback_ppm=30.0)
    assert empty.parent_sid.shape == (0,)
    assert empty.parent_sid.dtype == np.int64
    assert empty.combos == empty.raw == ()


def full_bank(directory: Path) -> MainBank:
    """Pin the seeded Full1 checkpoint with its released merged-spectrum rules."""
    path = directory / "full1.pt"
    torch.save(source_checkpoint(index=0), path)
    config = MainBank.Config()
    config.checkpoints = [checkpoint_config(path, index=0)]
    config.merged_adduct = modal_adduct
    config.single_count = keep_count
    with torch.random.fork_rng(devices=[]):
        return config.make()


def _base(
    spectra: Sequence[SpectrumRequest],
    *,
    target: float = 100.0,
    bank: MainBank | None = None,
    fragments: int | None = 600,
    excluded: NDArray[np.bool_] | None = None,
    generated: Sequence[GeneratedCandidate] = (),
) -> MainBase:
    library, pool, _ = retrieval_inputs()
    config = MainEngine.Config()
    if fragments is None:
        config.fragments = config.subformulas = None
    else:
        assert config.fragments is not None
        config.fragments.max_candidates = fragments
    return config.make().base(
        spectra,
        target=target,
        library=library,
        pool=pool,
        train_fingerprints=(np.arange(9)[:, None] * 17 % 251).astype(np.uint8),
        bank=bank,
        excluded=excluded,
        generated=generated,
        merged_counts=[0, 12, 2][: len(spectra)],
    )


def test_main_base_binds_library_analog_model_and_fragment_columns(
    tmp_path: Path,
) -> None:
    _, _, spectra = retrieval_inputs()
    names = main_feature_names()
    bank = full_bank(tmp_path)
    product = replace(
        generated_candidates()[0],
        fingerprint=np.array([0, 0, 1, 1, 0, 0, 0], np.float32),
    )
    base = _base(spectra, bank=bank, generated=(product,))
    rows = base.rows
    assert base.features.shape == (4, 94)
    assert base.features.dtype == np.float32
    np.testing.assert_array_equal(rows.candidates.pool_rows, [0, 1, 2, -1])
    _, scores = _main_model_features(
        rows,
        views=bank.views(spectra, merged_counts=[0, 12, 2]),
    )
    assert scores[0] == scores[2]
    assert scores[3] == np.float32(
        np.float64(scores.item(0)) + np.float64(scores.item(1)),
    )
    np.testing.assert_array_equal(base.features[:, names.index("fz")], scores / 100)
    diagnostics = base.diagnostics
    assert (diagnostics.n_cand, diagnostics.n_gen) == (4, 1)
    assert diagnostics.fzmax == scores.max()
    assert diagnostics.lib_max == base.features[:, names.index("lib_max")].max()
    assert base.analogs
    assert diagnostics.top_sim == float(np.float32(base.analogs[0].similarity))
    library = base.features[:, names.index("lib_max")]
    assert np.all((library >= 0) & (library <= 1))
    assert np.all(base.features[:, names.index("lib_mean")] <= library)
    assert library[3] == 0
    assert base.features[:, names.index("n_query")].tolist() == [3.0] * 4
    assert base.features[:, names.index("n_pos")].tolist() == [2.0] * 4
    assert base.features[:, names.index("is_gen")].tolist() == [0, 0, 0, 1]
    assert (
        base.features[:, names.index("target_mass")].tolist() == [np.float32(0.1)] * 4
    )
    assert base.features[:, names.index("n_formula")].tolist() == [2.0] * 4
    assert base.features[:, names.index("formula_share")].tolist() == [
        np.float32(3 / 4),
        np.float32(1 / 4),
        np.float32(3 / 4),
        np.float32(3 / 4),
    ]
    assert base.features[:, names.index("fr_n")].tolist() == [
        np.float32(cast(np.float64, np.log1p(2.0))),
        np.float32(cast(np.float64, np.log1p(2.0))),
        np.float32(cast(np.float64, np.log1p(2.0))),
        np.float32(cast(np.float64, np.log1p(3.0))),
    ]
    unscored = _base(spectra)
    assert not unscored.features[:, names.index("fz")].any()
    assert unscored.diagnostics.fzmax == 0.0
    np.testing.assert_array_equal(
        unscored.features[:, names.index("lib_max")],
        library[:3],
    )
    capped = _base(spectra, bank=bank, fragments=2)
    counted = capped.features[:, names.index("fr_n")] > 0
    assert np.flatnonzero(~counted).tolist() == [1 if scores[0] > scores[1] else 2]
    disabled = _base(spectra, bank=bank, fragments=None)
    for name in ("fr_int", "fr_n", "sf_int", "sf_cnt", "formula_is_top"):
        assert not disabled.features[:, names.index(name)].any(), name
    silent = _base([], fragments=None)
    assert silent.features[:, names.index("n_query")].tolist() == [0.0] * 3
    withheld = _base(spectra, excluded=np.isin(np.arange(13), [0, 1, 2, 5]))
    assert 0 not in {analog.sid for analog in withheld.analogs}
    assert withheld.features[0, names.index("lib_max")] == 0
    empty = _base(spectra, target=900.0, bank=bank)
    assert empty.features.shape == (0, 94)
    assert empty.diagnostics.n_cand == 0
    assert empty.diagnostics.lib_max == empty.diagnostics.top_sim == 0.0
    assert empty.diagnostics.fzmax == 0.0


def test_a_base_without_candidates_still_reports_its_analogs() -> None:
    _, _, spectra = retrieval_inputs()
    base = _base(spectra, target=250.0)
    assert base.rows.candidates.smiles == ()
    assert base.analogs


def test_a_base_without_spectra_holds_no_evidence() -> None:
    silent = _base([], fragments=None)
    assert silent.diagnostics.top_sim == 0.0
    columns = named_columns(silent)
    for name in ("n_query", "q_npeaks", "n_analog_hi", "agree_lib", "agree_ap"):
        assert columns[name] == [0.0] * 3, name


def named_columns(base: MainBase) -> dict[str, list[float]]:
    """Return the base feature columns as lists by name."""
    return {
        name: cast(list[float], base.features[:, index].tolist())
        for index, name in enumerate(main_feature_names())
    }


def test_library_columns_average_each_querys_best_match_per_candidate() -> None:
    first_library_row: SpectrumRequest = {
        "mz": [20, 30, 40],
        "it": [1, 2, 3],
        "prec": 101.0,
        "adduct": "[M+H]+",
        "mode": "positive",
    }
    columns = named_columns(_base([first_library_row] * 2, fragments=None))
    for name in ("lib_max", "lib_mean", "lib_top3"):
        assert columns[name][0] == pytest.approx(1.0)
        assert 0.0 < columns[name][1] < 1.0
        assert columns[name][2] == 0.0
    assert columns["lib_nspec"] == pytest.approx([math.log1p(2), math.log1p(1), 0.0])


def test_library_columns_separate_the_cosine_and_the_matching_adduct() -> None:
    library, _, _ = retrieval_inputs()
    second_library_row: SpectrumRequest = {
        "mz": [20, 30, 40, 50],
        "it": [1, 2, 3, 1],
        "prec": 101.0,
        "adduct": "[M+H]+",
        "mode": 1,
    }
    query = (np.array([20.0, 30.0, 40.0, 50.0]), np.array([1.0, 2.0, 3.0, 1.0]))
    search = MainEngine.Config().retrieval.make().search
    store = PeakStore(
        offsets=library.offsets,
        mz=library.mz,
        intensity=library.intensity,
    )
    protonated_row, ethane_row = np.array([0]), np.array([3])
    same_adduct = search.score(query, store=store, candidates=protonated_row)
    cosine = search.score(query, store=store, candidates=ethane_row, cosine=True)
    columns = named_columns(_base([second_library_row], fragments=None))
    assert columns["lib_max"][0] == pytest.approx(1.0)
    assert columns["lib_same_adduct"][0] == same_adduct.item()
    assert columns["lib_cos"][1] == cosine.item()


def test_a_negative_query_matches_the_negative_library_spectra() -> None:
    query: SpectrumRequest = {
        "mz": [20, 30, 40],
        "it": [1, 2, 3],
        "prec": 99.0,
        "adduct": "[M-H]-",
        "mode": -1,
    }
    columns = named_columns(_base([query], fragments=None))
    assert columns["lib_max"][0] == pytest.approx(1.0)
    assert columns["lib_nspec"] == pytest.approx([math.log1p(1), math.log1p(1), 0.0])


def test_the_base_scores_analogs_fragments_and_subformulas_of_its_queries() -> None:
    fragment, methane = 10.0, 12.0 + 4 * HYDROGEN_MASS
    columns = named_columns(
        _base([observed([fragment, methane, 50.0], intensity=[4.0, 1.0, 0.25])]),
    )
    total_weight = 2.0 + 1.0 + 0.5
    assert columns["fr_int"][0] == pytest.approx(2.0 / total_weight)
    assert columns["sf_int"][0] == pytest.approx(1.0 / total_weight)
    _, _, spectra = retrieval_inputs()
    assert any(named_columns(_base(spectra, fragments=None))["ap"])


def test_ion_deltas_follow_the_adduct_polarity_and_named_carriers() -> None:
    proton = adduct_parameters("[M+H]+")[2]
    deprotonation = adduct_parameters("[M-H]-")[2]
    assert main_ion_deltas("[M+H]+") == (proton,)
    assert main_ion_deltas("unknown+") == (proton,)
    assert main_ion_deltas("unknown") == (deprotonation,)
    assert main_ion_deltas("[M-H]-") == (deprotonation,)
    for adduct in ("[M+Na]+", "[M+K]+", "[M+NH4]+"):
        assert main_ion_deltas(adduct) == (proton, adduct_parameters(adduct)[2])
    assert main_ion_deltas("[M+Cl]-") == (
        deprotonation,
        adduct_parameters("[M+Cl]-")[2],
    )
    carrier = 12.0 + 2 * 1.00782503207 + 2 * 15.9949146196 - proton
    for adduct in ("[M+CH2O2-H]-", "[M+HCOO]-"):
        assert main_ion_deltas(adduct) == (deprotonation, carrier)


def test_fragment_channels_count_shifted_and_strict_matches_by_hand() -> None:
    proton = main_ion_deltas("[M+H]+")[0]
    hydrogen = 1.00782503207
    masses = np.array([10.0, 20.0, 30.0 - 2 * hydrogen, 9000.0])
    peaks = [
        (np.array([10.0, 20.0, 30.0, 40.0]) + proton, np.ones(4), "[M+H]+"),
        (np.array([9000.0, 10.0]) + proton, np.array([1.0, 0.25]), "[M+H]+"),
    ]
    features = main_fragment_features(masses, peaks=peaks)
    assert features.dtype == np.float32
    assert features.tolist() == [1.0, 0.875, 1.0, 1.0, 1.0]
    first = main_fragment_features(masses, peaks=peaks[:1])
    assert first.tolist() == [0.75, 0.75, 0.75, 0.75, 0.5]
    for empty in (
        main_fragment_features(np.zeros(0), peaks=peaks),
        main_fragment_features(masses, peaks=[]),
    ):
        assert empty.tolist() == [0.0] * 5


@pytest.mark.parametrize(
    ("fragment", "offset", "explained"),
    [
        (100.0, -2 * HYDROGEN_MASS, 1.0),
        (100.0, 2 * HYDROGEN_MASS, 1.0),
        (100.0, 3 * HYDROGEN_MASS, 0.0),
        (1000.0, 0.0145, 1.0),
        (1000.0, 0.0155, 0.0),
    ],
)
def test_fragments_match_within_two_hydrogens_and_fifteen_ppm(
    fragment: float,
    offset: float,
    explained: float,
) -> None:
    ions = np.array([fragment + offset]) + main_ion_deltas("[M+H]+")[0]
    features = main_fragment_features(
        np.array([fragment]),
        peaks=[(ions, np.ones(1), "[M+H]+")],
    )
    assert features.item(0) == explained


def test_fragments_match_on_any_carrier_of_the_adduct() -> None:
    proton, sodium = main_ion_deltas("[M+Na]+")
    ions = np.array([10.0 + proton, 20.0 + sodium])
    features = main_fragment_features(
        np.array([10.0, 20.0]),
        peaks=[(ions, np.ones(2), "[M+Na]+")],
    )
    assert features.tolist() == [1.0] * 5


def test_the_top_fraction_reads_the_first_ten_of_the_strongest_peaks() -> None:
    masses = np.arange(10.0, 210.0, 5.0)
    first_ten_strong = masses[1:20:2]
    features = main_fragment_features(
        first_ten_strong,
        peaks=[
            (
                masses + main_ion_deltas("[M+H]+")[0],
                np.array([1.0, 2.0] * 20),
                "[M+H]+",
            ),
        ],
    )
    assert features.item(2) == 10 / 40
    assert features.item(3) == 1.0


def test_channels_score_each_candidates_own_fragments_and_formula() -> None:
    _, pool, _ = retrieval_inputs()
    rows = candidates(
        pool,
        target=100.0,
        ppm=10.0,
        fallback_ppm=30.0,
        generated=generated_candidates(),
    )
    proton = main_ion_deltas("[M+H]+")[0]
    masses = [
        pool.fragments(rows.candidates.pool_rows.item(index)) if own is None else own
        for index, own in enumerate(rows.fragments)
    ]
    observed_masses = np.append(masses[0], 12.0) + proton
    peaks = [(observed_masses, np.ones(len(observed_masses)), "[M+H]+")]
    fragment, counts = FragmentChannels.Config().make()(
        rows,
        pool=pool,
        peaks=peaks,
        model_score=np.zeros(len(masses), np.float32),
    )
    assert fragment.dtype == counts.dtype == np.float32
    assert np.any(fragment[:1])
    assert counts.tolist() == [len(own) for own in masses]
    np.testing.assert_array_equal(
        fragment,
        np.stack([main_fragment_features(own, peaks=peaks) for own in masses]),
    )
    subformulas = SubformulaChannels.Config().make()(rows, peaks=peaks)
    assert np.any(subformulas)
    np.testing.assert_array_equal(
        subformulas,
        np.stack(
            [
                main_subformula_features(formula, peaks=peaks, max_out=2_000_000)
                for formula in rows.candidates.formulas
            ],
        ),
    )


def test_the_fragment_cap_admits_equal_scores_in_candidate_order() -> None:
    _, pool, _ = retrieval_inputs()
    rows = replace(
        candidates(pool, target=100.0, ppm=10.0, fallback_ppm=30.0),
        mass=np.full(40, 100.0),
        fragments=(np.array([10.0]),) * 40,
    )
    config = FragmentChannels.Config()
    config.max_candidates = 25
    _, counts = config.make()(
        rows,
        pool=pool,
        peaks=[(np.array([11.0]), np.ones(1), "[M+H]+")],
        model_score=np.array([0.0, 1.0] * 20, np.float32),
    )
    assert np.flatnonzero(counts).tolist() == sorted([*range(1, 40, 2), 0, 2, 4, 6, 8])


def test_subformulas_enumerate_bounded_hydrogens_and_score_their_peaks() -> None:
    hydrogen = 1.00782503207
    counts = engine_formula_vector("CH4")
    assert counts is not None
    complete = [
        hydrogen,
        2 * hydrogen,
        12.0,
        *(12.0 + h * hydrogen for h in range(1, 5)),
    ]
    assert main_subformula_masses(counts, max_out=2_000_000).tolist() == complete
    assert main_subformula_masses(counts, max_out=3).tolist() == [
        hydrogen,
        2 * hydrogen,
        12.0,
    ]
    proton = main_ion_deltas("[M+H]+")[0]
    peaks = [(np.array([12.0 + 3 * hydrogen + proton, 50.0]), np.ones(2), "[M+H]+")]
    features = main_subformula_features("CH4", peaks=peaks, max_out=2_000_000)
    assert features.tolist() == [0.5, 0.5, 0.5, 0.5]
    for formula, query in (("NaCl", peaks), ("CH4", peaks[:0])):
        assert (
            main_subformula_features(formula, peaks=query, max_out=10).tolist()
            == [0.0] * 4
        )


@pytest.mark.parametrize(
    ("formula", "elements"),
    [("CNOPS", ("C", "N", "O", "P", "S")), ("FClBrI", ("F", "Cl", "Br", "I"))],
)
def test_heavy_atoms_enumerate_every_nonempty_subset(
    formula: str,
    elements: tuple[str, ...],
) -> None:
    counts = engine_formula_vector(formula)
    assert counts is not None
    subsets = [
        sum(ELEMENT_MASSES[element] for element in subset)
        for size in range(1, len(elements) + 1)
        for subset in combinations(elements, size)
    ]
    masses = main_subformula_masses(counts, max_out=100)
    assert masses.tolist() == pytest.approx(sorted(subsets), rel=1e-12)


@pytest.mark.parametrize(
    ("formula", "heaviest"),
    [
        ("H9", {"H": 2}),
        ("H9N", {"N": 1, "H": 3}),
        ("H9P", {"P": 1, "H": 4}),
        ("CH9", {"C": 1, "H": 4}),
        ("Br5", {"Br": 4}),
        ("NBr6", {"N": 1, "Br": 5}),
        ("PBr6", {"P": 1, "Br": 5}),
        ("CBr7", {"C": 1, "Br": 6}),
    ],
)
def test_valence_bounds_the_hydrogens_and_halogens_of_a_subformula(
    formula: str,
    heaviest: dict[str, int],
) -> None:
    counts = engine_formula_vector(formula)
    assert counts is not None
    masses = main_subformula_masses(counts, max_out=100)
    assert masses.item(-1) == pytest.approx(
        sum(ELEMENT_MASSES[element] * count for element, count in heaviest.items()),
    )


@pytest.mark.parametrize(
    ("formula", "mass", "explained"),
    [
        ("O", ELEMENT_MASSES["O"] + 0.0045, 1.0),
        ("O", ELEMENT_MASSES["O"] + 0.0055, 0.0),
        ("O", ELEMENT_MASSES["O"] + HYDROGEN_MASS, 0.0),
        ("C90", 90 * 12.0 + 0.0105, 1.0),
        ("C90", 90 * 12.0 + 0.0113, 0.0),
    ],
)
def test_subformulas_match_unshifted_within_five_millidaltons_or_ten_ppm(
    formula: str,
    mass: float,
    explained: float,
) -> None:
    ions = np.array([mass]) + main_ion_deltas("[M+H]+")[0]
    features = main_subformula_features(
        formula,
        peaks=[(ions, np.ones(1), "[M+H]+")],
        max_out=100,
    )
    assert features.item(0) == explained


def test_main_engine_empty_candidates_preserve_all94_columns() -> None:
    library, pool, spectra = retrieval_inputs()
    evidence = (
        MainEngine.Config()
        .make()
        .base(
            spectra,
            target=900.0,
            library=library,
            pool=pool,
            # MainEngine.base consumes seven selected bits packed into one byte.
            train_fingerprints=np.zeros((9, 1), np.uint8),
        )
    )
    assert evidence.features.shape == (0, 94)
    assert len(evidence.rows.candidates.smiles) == 0


def test_library_aggregation_skips_empty_queries_but_retains_query_denominator() -> (
    None
):
    library, pool, _ = retrieval_inputs()
    library = replace(
        library,
        offsets=np.array([0, 2], np.int64),
        mz=np.array([20, 30], np.float32),
        intensity=np.array([1, 1], np.float32),
        sid=np.array([0], np.int64),
        library=np.array([2], np.int8),
        mode=np.array([1], np.int8),
        adduct=np.array([0], np.int16),
        precursor=np.array([101.0]),
        peak_count=np.array([2], np.int32),
        mass=np.array([100.0]),
        order=np.array([0], np.int64),
        mass_sorted=np.array([100.0]),
    )
    rows = candidates(pool, target=100.0, ppm=10.0, fallback_ppm=30.0)
    position = np.flatnonzero(np.equal(rows.train_sid, 0)).item()
    search = MainSearch.Config().make()
    store = PeakStore(
        offsets=library.offsets,
        mz=library.mz,
        intensity=library.intensity,
    )

    def request(
        mass: list[float],
        intensity: list[float],
        mode: int | str,
    ) -> SpectrumRequest:
        return {
            "mz": mass,
            "it": intensity,
            "prec": 101.0,
            "mode": mode,
            "adduct": "[M+H]+",
        }

    queries = [
        request([], [], 1),
        request([20, 30], [1, 1], -1),
        request([20, 30], [1, 1], "positive"),
        request([20], [1], 1),
        request([30], [1], 1),
        request([20, 30], [2, 1], 1),
        request([70, 80], [1, 1], 1),
    ]
    scores = np.array(
        [
            search.score(
                (np.array(query["mz"]), np.array(query["it"])),
                store=store,
                candidates=np.array([0], np.int64),
            ).item(0)
            for query in queries[2:6]
        ],
    )

    def evidence(query: list[SpectrumRequest]) -> MainLibraryEvidence:
        return _main_library(
            query,
            rows=rows,
            library=library,
            target=100.0,
            search=search,
            ppm=10.0,
            excluded=None,
        )

    combined = evidence(queries)
    assert combined.mean.item(position) == sum(
        scores.item(i) for i in range(len(scores))
    ) / len(queries)
    assert combined.top3.item(position) == np.mean(np.sort(scores)[-3:])
    positive = evidence(queries[2:3])
    assert positive.mean.item(position) == scores.item(0)
    empty_reference = replace(
        library,
        offsets=np.array([0, 2, 2], np.int64),
        sid=np.array([0, 0], np.int64),
        library=np.array([2, 2], np.int8),
        mode=np.array([1, -1], np.int8),
        adduct=np.array([0, 6], np.int16),
        mass=np.array([100.0, 100.0]),
        order=np.array([0, 1], np.int64),
        mass_sorted=np.array([100.0, 100.0]),
    )
    zero = _main_library(
        [queries[2], queries[1]],
        rows=rows,
        library=empty_reference,
        target=100.0,
        search=search,
        ppm=10.0,
        excluded=None,
    )
    assert zero.top3.item(position) == scores.item(0)
    assert zero.mean.item(position) == scores.item(0) / 2


def test_complete_depth_pair_reader_preserves_duplicates_and_invalid_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    _fragments_write(tmp_path)
    table = MainFragmentTable(tmp_path)
    rows: tuple[tuple[int, tuple[list[int], list[int]]], ...] = (
        (0, ([1, 3], [3])),
        (1, ([], [])),
        (2, ([4], [1, 4])),
    )
    for row, expected in rows:
        for actual, values in zip(table.row(row), expected, strict=True):
            np.testing.assert_array_equal(actual, values)
            assert actual.dtype == np.float32
            assert not actual.flags.writeable
    for actual, values in zip(table.for_smiles("same"), ([1, 3], [3]), strict=True):
        np.testing.assert_array_equal(actual, values)
    assert all(len(row) == 0 for row in table.for_smiles("invalid"))
    for index in (-1, 3):
        with pytest.raises(IndexError) as caught:
            table.row(index)
        assert caught.value.args == (index,)
    with pytest.raises(KeyError, match="absent"):
        table.for_smiles("absent")


def test_depth_pair_reader_rejects_wrong_types_offsets_and_provenance(
    tmp_path: Path,
) -> None:
    _fragments_write(tmp_path)
    for name, malformed, error in (
        ("frag_mass", np.array([1, 3, 4], dtype=np.float64), TypeError),
        # MainFragmentTable requires a flat mass vector, not a column matrix.
        ("f1_mass", np.zeros((3, 1), dtype=np.float32), ValueError),
        ("frag_off", np.array([0, 2, 2], dtype=np.int64), ValueError),
        ("frag_off", np.array([1, 2, 2, 3], dtype=np.int64), ValueError),
        ("frag_off", np.array([0, 2, 2, 4], dtype=np.int64), ValueError),
        ("f1_off", np.array([0, 2, 1, 3], dtype=np.int64), ValueError),
        ("f1_off", np.array([0, 1, 1, 3], dtype=np.int32), TypeError),
    ):
        path = tmp_path / f"{name}.npy"
        correct = cast("NDArray[np.generic]", np.load(path, allow_pickle=False))
        np.save(path, malformed, allow_pickle=False)
        with pytest.raises(error, match=r"Main fragment|expected"):
            MainFragmentTable(tmp_path)
        np.save(path, correct, allow_pickle=False)
    for version, release in ((2, IDENTITY_RDKIT), (1, SIMULATOR_RDKIT)):
        (tmp_path / "manifest.json").write_text(
            json_dumps({"format_version": version, "rdkit": release}),
        )
        with pytest.raises(ValueError, match="Main fragment"):
            MainFragmentTable(tmp_path)
    (tmp_path / "manifest.json").write_text(
        json_dumps({"format_version": True, "rdkit": IDENTITY_RDKIT}),
    )
    with pytest.raises(ReadError):
        MainFragmentTable(tmp_path)


def test_main_base_rows_are_distinct_readonly_float64_and_missing_data_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    _fragments_write(tmp_path)
    values = np.array([1.000001, 3.000001, 4.000001], dtype=np.float64)
    np.save(tmp_path / "base_mass.npy", values, allow_pickle=False)
    table = MainFragmentTable(tmp_path)
    row = table.base_for_smiles("same")
    np.testing.assert_array_equal(row, values[:2])
    assert row.dtype == np.float64
    assert not row.flags.writeable
    assert row[0] != table.for_smiles("same")[0][0]
    assert len(table.base_for_smiles("invalid")) == 0
    with pytest.raises(KeyError, match="absent"):
        table.base_for_smiles("absent")
    for wrong, error in (
        (values.astype(np.float32), TypeError),
        (values[:2], ValueError),
    ):
        np.save(tmp_path / "base_mass.npy", wrong, allow_pickle=False)
        with pytest.raises(error, match=r"Main fragment|expected"):
            MainFragmentTable(tmp_path).base_for_smiles("same")
    (tmp_path / "base_mass.npy").unlink()
    with pytest.raises(FileNotFoundError):
        MainFragmentTable(tmp_path).base_for_smiles("same")


def _fragments_write(directory: Path) -> None:
    parquet.write_table(
        Table.from_pydict({"smiles": ["same", "invalid", "same"]}),
        directory / "molecules.parquet",
    )
    for name, values in (
        ("frag_off", np.array([0, 2, 2, 3], dtype=np.int64)),
        ("frag_mass", np.array([1, 3, 4], dtype=np.float32)),
        ("f1_off", np.array([0, 1, 1, 3], dtype=np.int64)),
        ("f1_mass", np.array([3, 1, 4], dtype=np.float32)),
    ):
        np.save(directory / f"{name}.npy", values, allow_pickle=False)
    (directory / "manifest.json").write_text(
        json_dumps({"format_version": 1, "rdkit": IDENTITY_RDKIT}),
    )


def test_complete_family_positions_keep_pool_duplicates_generated_aliases_and_sids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rdkit", None)
    data, rows = _inputs(tmp_path)
    provider: MainFamilyProvider = data
    result = provider.select(
        rows,
        (Analog(sid=2, similarity=0.9), Analog(sid=0, similarity=0.8)),
    )
    assert [row.hashes.item(0) for row in result.candidate_structures] == [
        1,
        2,
        3,
        7,
        8,
    ]
    assert [row.hashes.item(0) for row in result.analog_structures] == [6, 4]
    assert result.train_smiles == ("parent0", "parent1", "parent0")
    for actual, expected in zip(
        result.depth1,
        ([10, 11], [12, 13], [14, 15], [70, 71], list[int]()),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float64
    for position, actual in enumerate(result.depth2):
        expected = (
            data.pool.fragments(position)
            if position < 3
            else data.generated_fragments.row(position - 3)[0].astype(np.float64)
        )
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.float64
    np.testing.assert_array_equal(
        result.capabilities,
        np.repeat(np.array([1, 2, 3, 7, 0], np.uint8)[:, None], 22, axis=1),
    )
    assert result.capabilities.dtype == np.uint8
    np.testing.assert_array_equal(
        result.candidate_structures[3].formula,
        family_data_formula_vector("C2H6O"),
    )
    assert result.candidate_structures[3].formula_input == "C2H6O"
    assert result.fragnet[-1] is None
    assert [row["mass"] for row in result.fragnet[:-1] if row is not None] == [2] * 4
    assert result.priors is data.priors
    np.testing.assert_array_equal(rows.parent_sid, [-1, -1, -1, 2, 1])
    assert rows.combos == (None, None, None, ("step0",), ("step1",))
    assert rows.raw == (None, None, None, "raw0", "raw1")
    empty = provider.select(
        candidates(data.pool, target=900, ppm=10.0, fallback_ppm=30.0),
        (),
    )
    assert empty.candidate_structures == empty.analog_structures == ()
    assert empty.depth1 == empty.depth2 == empty.fragnet == ()
    assert empty.capabilities.shape == (0, 22)
    assert empty.train_smiles == result.train_smiles


def test_unstaged_or_misaligned_family_evidence_is_an_error(tmp_path: Path) -> None:
    data, rows = _inputs(tmp_path)
    for sid in (-1, 3):
        with pytest.raises(IndexError) as error:
            data.select(rows, (Analog(sid=sid, similarity=0.5),))
        assert error.value.args == (sid,)
    with pytest.raises(ValueError, match="training SID"):
        replace(data, train_smiles=("parent1", "parent0", "parent0"))
    with pytest.raises(ValueError, match="pool positions"):
        replace(data, pool=replace(data.pool, smiles=("wrong", "C", "CCO")))
    with pytest.raises(ValueError, match="capability vocabulary"):
        replace(data, pool_families=replace(data.pool_families, names=("wrong",)))
    with pytest.raises(ValueError, match="capability vocabulary"):
        replace(
            data,
            pool_families=replace(
                data.pool_families,
                names=data.pool_families.names[::-1],
            ),
        )
    with pytest.raises(ValueError, match="pool positions"):
        replace(
            data,
            pool_families=replace(
                data.pool_families,
                offsets=np.array([0, 2, 4], np.int64),
                mass=data.pool_families.mass[:4],
                capabilities=data.pool_families.capabilities[:2],
            ),
        )
    changed = replace(
        rows,
        candidates=replace(
            rows.candidates,
            smiles=("wrong", *rows.candidates.smiles[1:]),
        ),
    )
    with pytest.raises(ValueError, match="pool identity"):
        data.select(changed, ())
    changed = replace(
        rows,
        candidates=replace(
            rows.candidates,
            smiles=(*rows.candidates.smiles[:-1], "missing"),
        ),
    )
    with pytest.raises(KeyError, match="missing"):
        data.select(changed, ())
    with pytest.raises(ValueError, match="generated positions"):
        data.select(
            replace(
                rows,
                candidates=replace(rows.candidates, generated=np.zeros(5, bool)),
            ),
            (),
        )
    with pytest.raises(IndexError) as error:
        data.select(replace(rows, parent_sid=np.array([-1, -1, -1, 3, 1])), ())
    assert error.value.args == (3,)
    with pytest.raises(KeyError, match="unstaged"):
        data.select(replace(rows, raw=(*rows.raw[:-1], "unstaged")), ())
    with pytest.raises(KeyError, match="unstaged"):
        data.select(replace(rows, combos=(*rows.combos[:-1], ("unstaged",))), ())
    with pytest.raises(ValueError, match="candidate positions"):
        data.select(replace(rows, raw=()), ())
    for absent_row in (len(data.pool.mass), 9):
        with pytest.raises(IndexError) as error:
            data.select(
                replace(
                    rows,
                    candidates=replace(
                        rows.candidates,
                        pool_rows=np.array([absent_row, 1, 2, -1, -1]),
                    ),
                ),
                (),
            )
        assert error.value.args == (absent_row,)
    with pytest.raises(KeyError, match="step1"):
        data.select(replace(rows, parent_sid=np.array([-1, -1, -1, 2, 0])), ())


def test_training_sid_reader_reorders_rows_and_rejects_gaps_or_duplicates(
    tmp_path: Path,
) -> None:
    path = tmp_path / "structures.parquet"
    parquet.write_table(
        Table.from_pydict({"sid": [2, 0, 1], "smiles": ["alias", "alias", "other"]}),
        path,
    )
    assert training_smiles(path) == ("alias", "other", "alias")
    for indices in ([0, 0, 2], [0, 1, 3], [-1, 0, 1]):
        parquet.write_table(
            Table.from_pydict({"sid": indices, "smiles": ["a", "b", "c"]}),
            path,
        )
        with pytest.raises(
            ValueError,
            match=r"^.+ must hold one structure per SID 0\.\.N-1\.$",
        ) as error:
            training_smiles(path)
        assert error.value.args == (f"{path} must hold one structure per SID 0..N-1.",)
    parquet.write_table(Table.from_pydict({"sid": [], "smiles": []}), path)
    assert training_smiles(path) == ()


def test_provided_pool_family_reader_checks_every_shape_dtype_and_offset(
    tmp_path: Path,
) -> None:
    offsets = np.array([0, 2, 2, 5], np.int64)
    mass = np.array([1, 2, 3, 4, 5], np.float32)
    capabilities = np.arange(66, dtype=np.uint8).reshape(3, 22)
    names = tuple(f"cap{index}" for index in range(22))
    for filename, array in (
        ("pool_f1_off.npy", offsets),
        ("pool_f1_mass.npy", mass),
        ("pool_cap.npy", capabilities),
    ):
        np.save(tmp_path / filename, array)
    (tmp_path / "caps.txt").write_text("\n".join(names))
    result = MainPoolFamilies.load(tmp_path, count=3)
    np.testing.assert_array_equal(result.offsets, offsets)
    np.testing.assert_array_equal(result.mass, mass)
    np.testing.assert_array_equal(result.capabilities, capabilities)
    assert result.names == names
    assert not result.mass.flags.writeable
    with pytest.raises(ValueError, match="pool family count"):
        MainPoolFamilies.load(tmp_path, count=2)
    for filename, wrong, error, message in (
        ("pool_f1_off.npy", np.array([0, 2, 1, 5], np.int64), ValueError, "pool"),
        ("pool_f1_off.npy", offsets.astype(np.int32), TypeError, "expected int64"),
        ("pool_f1_off.npy", offsets[:-1], ValueError, "pool"),
        ("pool_f1_off.npy", np.array([0, 2, 5], np.int64), ValueError, "pool"),
        ("pool_f1_off.npy", np.array([1, 2, 2, 5], np.int64), ValueError, "pool"),
        ("pool_f1_off.npy", offsets + 1, ValueError, "pool"),
        ("pool_f1_mass.npy", mass.astype(np.float64), TypeError, "expected float32"),
        ("pool_f1_mass.npy", mass[None], ValueError, "pool"),
        ("pool_cap.npy", capabilities.astype(np.int16), TypeError, "expected uint8"),
        ("pool_cap.npy", capabilities[:-1], ValueError, "pool"),
        ("pool_cap.npy", capabilities[:, :-1], ValueError, "pool"),
    ):
        original = (tmp_path / filename).read_bytes()
        np.save(tmp_path / filename, wrong)
        with pytest.raises(error, match=message):
            MainPoolFamilies.load(tmp_path, count=3)
        (tmp_path / filename).write_bytes(original)


def _inputs(tmp_path: Path) -> tuple[MainFamilyData, CandidateRows]:
    pool = CandidatePool(
        mass=np.full(3, 100.0),
        keys=("a", "b", "a"),
        smiles=("CCO", "C", "CCO"),
        formulas=("C2H6O", "CH4", "C2H6O"),
        heavy_atoms=np.array([3, 1, 3], np.int32),
        source=np.zeros(3, np.int8),
        train_sid=np.array([0, 1, 2], np.int64),
        packed=np.array([[32], [64], [32]], np.uint8),
        bits=np.arange(3, dtype=np.int64),
        fragment_offsets=np.arange(4, dtype=np.int64) * 2,
        fragment_mass=np.arange(6, dtype=np.float32) + np.float32(0.123),
        key_to_pid={"a": 2, "b": 1},
    )
    names = tuple(f"cap{index}" for index in range(22))
    fragment_dir = tmp_path / "fragments"
    fragment_dir.mkdir()
    _header(fragment_dir)
    parquet.write_table(
        Table.from_pydict({"smiles": ["CCO", "bad"]}),
        fragment_dir / "molecules.parquet",
    )
    for name, array in (
        ("frag_off", np.array([0, 2, 2], np.int64)),
        ("f1_off", np.array([0, 2, 2], np.int64)),
        ("frag_mass", np.array([70.123, 71.123], np.float32)),
        ("f1_mass", np.array([70, 71], np.float32)),
    ):
        np.save(fragment_dir / f"{name}.npy", array)
    generated_fragments = MainFragmentTable(fragment_dir)
    intrinsic_dir = tmp_path / "intrinsic"
    intrinsic_dir.mkdir()
    parquet.write_table(
        Table.from_pydict({"smiles": ["CCO", "bad"]}),
        intrinsic_dir / "molecules.parquet",
    )
    np.save(intrinsic_dir / "records.npy", np.zeros((2, 34), np.float32))
    np.save(
        intrinsic_dir / "capabilities.npy",
        np.repeat(np.array([7, 0], np.uint8)[:, None], 22, axis=1),
    )
    (intrinsic_dir / "record_names.txt").write_text("\n".join(record_fields()))
    (intrinsic_dir / "capability_names.txt").write_text("\n".join(names))
    data = MainFamilyData(
        pool=pool,
        train_smiles=("parent0", "parent1", "parent0"),
        pool_structures=_analog(
            tmp_path / "pool",
            pool.smiles,
            pool.formulas,
            (1, 2, 3),
        ),
        train_structures=_analog(
            tmp_path / "train",
            ("parent0", "parent1", "parent0"),
            (None,) * 3,
            (4, 5, 6),
        ),
        generated_structures=_analog(
            tmp_path / "generated",
            ("CCO", "bad"),
            (None, None),
            (7, 8),
        ),
        pool_families=MainPoolFamilies(
            offsets=np.arange(4, dtype=np.int64) * 2,
            mass=np.arange(6, dtype=np.float32) + 10,
            capabilities=np.repeat(np.array([1, 2, 3], np.uint8)[:, None], 22, axis=1),
            names=names,
        ),
        generated_fragments=generated_fragments,
        generated_intrinsic=IntrinsicTable.load(intrinsic_dir),
        fragnet=_fragnet(tmp_path / "fragnet"),
        priors=DerivationPriors(
            {"glob": 0.2, "tf": {}, "env": {1: {}, 2: {}, 3: {}}},
            proposals=_FamilyDataProposals(),
        ),
    )
    generated = tuple(
        GeneratedCandidate(
            smiles=smiles,
            key="a" if index == 0 else "invalid",
            formula="C2H6O" if index == 0 else "",
            mass=100,
            heavy_atoms=3,
            fingerprint=np.zeros(3, np.float32),
            fragments=generated_fragments.row(index)[0].astype(np.float64),
            parent_similarity=0.7,
            steps=1,
            parent_tanimoto=0.5,
            parent_sid=2 - index,
            combo=(f"step{index}",),
            raw=f"raw{index}",
        )
        for index, smiles in enumerate(("CCO", "bad"))
    )
    return data, candidates(
        pool,
        target=100,
        ppm=10.0,
        fallback_ppm=30.0,
        generated=generated,
    )


def _analog(
    directory: Path,
    smiles: tuple[str, ...],
    formulas: tuple[str | None, ...],
    markers: tuple[int, ...],
) -> AnalogTable:
    directory.mkdir()
    _header(directory)
    parquet.write_table(
        Table.from_pylist(
            [
                {
                    "smiles": value,
                    "formula_input": formula,
                    "core_smiles": "",
                    "element_smiles": "",
                    "query_smiles": "",
                }
                for value, formula in zip(smiles, formulas, strict=True)
            ],
        ),
        directory / "molecules.parquet",
    )
    for name, array in (
        ("hashes", np.repeat(np.array(markers, np.int64)[:, None], 8, axis=1)),
        ("numbers", np.zeros((len(smiles), 8), np.int16)),
        (
            "formula",
            np.stack([family_data_formula_vector(value) for value in formulas]),
        ),
        ("core_mask", np.zeros(0, bool)),
    ):
        np.save(directory / f"{name}.npy", array)
    for prefix in ("graph", "core"):
        for name, array in (
            ("elements", np.zeros(0, np.int16)),
            ("bonds", np.zeros((0, 2), np.int32)),
            ("atom_off", np.zeros(len(smiles) + 1, np.int64)),
            ("bond_off", np.zeros(len(smiles) + 1, np.int64)),
        ):
            np.save(directory / f"{prefix}_{name}.npy", array)
    return AnalogTable(directory)


def _fragnet(directory: Path) -> FragnetTable:
    directory.mkdir()
    _header(directory)
    parquet.write_table(
        Table.from_pydict(
            {
                "smiles": ["CCO", "C", "bad"],
                "parsed": [True, True, False],
                "valid": [True, True, False],
            },
        ),
        directory / "molecules.parquet",
    )
    for name, array in (
        ("amass", np.ones(4, np.float64)),
        ("mass", np.array([2, 2, 0], np.float64)),
        ("atom_off", np.array([0, 2, 4, 4], np.int64)),
        ("bond_off", np.array([0, 1, 2, 2], np.int64)),
        ("bonds", np.array([[0, 1], [0, 1]], np.int32)),
        ("bring", np.zeros(2, np.int8)),
        *((name, np.zeros(4, np.int8)) for name in ("kind", "el", "nh")),
        ("el10", np.zeros(4, np.uint8)),
    ):
        np.save(directory / f"{name}.npy", array)
    return FragnetTable(directory)


def _header(directory: Path) -> None:
    (directory / "manifest.json").write_text(
        json_dumps({"format_version": 1, "rdkit": IDENTITY_RDKIT}),
    )


class _FamilyDataProposals:
    def paths(
        self,
        parent_smiles: str,
        combo: tuple[str, ...],
    ) -> tuple[ProposalPath, ...]:
        paths: dict[tuple[str, tuple[str, ...]], tuple[ProposalPath, ...]] = {
            ("parent0", ("step0",)): (),
            ("parent1", ("step1",)): (),
        }
        return paths[parent_smiles, combo]

    def identity(self, smiles: str) -> tuple[str | None, str | None]:
        if smiles not in ("CCO", "C", "bad", "raw0", "raw1"):
            raise KeyError(smiles)
        return (None, None) if smiles == "bad" else ("key", "skeleton")


def screen_analogs() -> tuple[Analog, ...]:
    """Rank four parents; the second falls below the 0.3 similarity floor."""
    return (
        Analog(sid=1, similarity=0.9),
        Analog(sid=0, similarity=0.2),
        Analog(sid=2, similarity=0.5),
        Analog(sid=3, similarity=0.3),
    )


@pytest.mark.parametrize(("parents", "chosen"), [(6, (1, 2, 3)), (2, (1, 2)), (0, ())])
def test_planned_requests_keep_parent_order_and_every_budget(
    parents: int,
    chosen: tuple[int, ...],
) -> None:
    config = ReactionScreen.Config()
    config.parents = parents
    train_mass = np.array([46.0, 60.0, 74.0, 1000.0])
    planned = config.make().plan(
        screen_analogs(),
        target=100.0,
        train_smiles=("p0", "p1", "p2", "p3"),
        train_mass=train_mass,
    )
    assert tuple(analog.sid for analog, _ in planned) == chosen
    for analog, request in planned:
        assert request == {
            "smiles": f"p{analog.sid}",
            "delta": 100.0 - train_mass.item(analog.sid),
            "tolerance": 0.004,
            "max_steps": 2,
            "max_products": 60,
            "allow_isomerization": True,
            "application_budget": 800,
            "stage_parents": 24,
            "first_products": 32,
            "later_products": 16,
        }
    wide = config.make().plan(
        screen_analogs()[:1],
        target=1000.0,
        train_smiles=("p0", "p1"),
        train_mass=np.array([0.0, 900.0]),
    )
    assert len(wide) == min(parents, 1)
    for _, request in wide:
        assert "tolerance" in request
        assert request["tolerance"] == 0.01


class _Generation:
    """Serve every parent the same proposals and plain-table chemistry."""

    def __init__(self, products: Sequence[str]) -> None:
        self.products_ = tuple(products)
        self.requests: list[ReactionRequest] = []

    def products(self, request: ReactionRequest) -> tuple[ReactionProduct, ...]:
        self.requests.append(request)
        return tuple({"raw": raw, "combo": ("methyl_O",)} for raw in self.products_)

    def standardize(self, smiles: str) -> str | None:
        return smiles.upper()

    def key(self, smiles: str) -> str | None:
        return "key-" + smiles

    def properties(self, smiles: str) -> tuple[str, float, int] | None:
        return ("C3H8O", 100.0, len(smiles))

    def fingerprint(self, smiles: str) -> NDArray[np.uint8] | None:
        del smiles
        return np.packbits(np.array([1, 0, 1, 0, 0, 0, 0, 0], np.uint8))

    def base_for_smiles(self, smiles: str) -> NDArray[np.float64]:
        return np.array([float(len(smiles))])


def test_generation_admits_each_key_once_logs_repeats_and_stops_at_the_total() -> None:
    table = _Generation(["ccoc", "CCOC", "coc"])
    config = ReactionScreen.Config()
    config.total = 3
    result = config.make().run(
        screen_analogs(),
        target=100.0,
        excluded={"key-COC"},
        train_smiles=("p0", "p1", "p2", "p3"),
        train_mass=np.array([46.0, 60.0, 74.0, 86.0]),
        train_fingerprints=np.packbits(np.eye(4, 8, dtype=np.uint8), axis=1),
        bits=np.arange(4, dtype=np.int64),
        proposals=table,
        chemistry=table,
        fragments=table,
    )
    assert [candidate.smiles for candidate in result.candidates] == ["CCOC"]
    assert [(log.parent, log.kind, log.identity) for log in result.logs] == [
        (1, "gen", "key-CCOC"),
        (1, "pool", "key-COC"),
        (2, "gen", "key-CCOC"),
        (2, "gen", "key-CCOC"),
        (2, "pool", "key-COC"),
        (3, "gen", "key-CCOC"),
        (3, "gen", "key-CCOC"),
        (3, "pool", "key-COC"),
    ]
    (candidate,) = result.candidates
    assert (candidate.parent_sid, candidate.parent_similarity) == (1, 0.9)
    assert (candidate.key, candidate.formula, candidate.mass) == (
        "key-CCOC",
        "C3H8O",
        100.0,
    )
    assert (candidate.raw, candidate.combo, candidate.heavy_atoms) == (
        "ccoc",
        ("methyl_O",),
        4,
    )
    assert candidate.fingerprint.tolist() == [1, 0, 1, 0]
    assert candidate.parent_tanimoto == 0.0
    assert candidate.fragments.tolist() == [4.0]
    assert len(table.requests) == 3
    config.total = 1
    stopped = config.make().run(
        screen_analogs(),
        target=100.0,
        excluded=set(),
        train_smiles=("p0", "p1", "p2", "p3"),
        train_mass=np.array([46.0, 60.0, 74.0, 86.0]),
        train_fingerprints=np.packbits(np.eye(4, 8, dtype=np.uint8), axis=1),
        bits=np.arange(4, dtype=np.int64),
        proposals=table,
        chemistry=table,
        fragments=table,
    )
    assert [candidate.smiles for candidate in stopped.candidates] == ["CCOC"]
    assert stopped.logs == ()
    assert len(table.requests) == 4


def test_seen_keys_are_logged_before_missing_properties_and_mass_checks() -> None:
    table = _Table({})
    result = (
        ReactionScreen.Config()
        .make()
        .run(
            [Analog(sid=0, similarity=0.75)],
            target=100.0,
            excluded={"seen"},
            train_smiles=("parent",),
            train_mass=np.array([0.0]),
            train_fingerprints=np.array([[0]], np.uint8),
            bits=np.array([0], np.int64),
            proposals=_SeenProducts(),
            chemistry=table,
            fragments=table,
        )
    )
    assert not result.candidates
    assert [
        (row.parent, row.similarity, row.combo, row.kind, row.how, row.identity)
        for row in result.logs
    ] == [(0, 0.75, ("first", "second"), "pool", "key", "seen")]


class _SeenProducts:
    def products(self, request: ReactionRequest) -> tuple[ReactionProduct, ...]:
        assert request["smiles"] == "parent"
        return ({"raw": "seen", "combo": ("first", "second")},)


class _Table:
    """Serve one parent's proposals and every prepared decision from plain tables."""

    def __init__(self, masses: dict[str, float]) -> None:
        self.masses = masses

    def products(self, request: ReactionRequest) -> tuple[ReactionProduct, ...]:
        assert request["smiles"] == "parent"
        return tuple({"raw": raw, "combo": ("rule",)} for raw in self.masses)

    def standardize(self, smiles: str) -> str | None:
        return None if smiles == "unstandardizable" else smiles

    def key(self, smiles: str) -> str | None:
        return {"keyless": None, "seen": "seen"}.get(smiles, "key-" + smiles)

    def properties(self, smiles: str) -> tuple[str, float, int] | None:
        return ("C2H6O", self.masses[smiles], 3)

    def fingerprint(self, smiles: str) -> NDArray[np.uint8] | None:
        if smiles == "unprinted":
            return None
        return np.packbits(np.array([1, 1, 0, 1, 1, 0, 0, 0], np.uint8))

    def base_for_smiles(self, smiles: str) -> NDArray[np.float64]:
        return np.array([self.masses[smiles]])


def test_each_rejected_product_skips_only_itself_inside_the_exact_mass_window() -> None:
    def admit(
        masses: dict[str, float],
        *,
        tolerance: float,
        ppm: float,
        target: float,
    ) -> GenerationResult:
        config = ReactionScreen.Config()
        config.tolerance, config.ppm = tolerance, ppm
        table = _Table(masses)
        return config.make().run(
            [Analog(sid=0, similarity=0.9)],
            target=target,
            excluded={"seen"},
            train_smiles=("parent",),
            train_mass=np.array([0.0]),
            train_fingerprints=np.packbits(
                np.array([[1, 1, 1, 0, 0, 0, 0, 0]], np.uint8),
                axis=1,
            ),
            bits=np.arange(8),
            proposals=table,
            chemistry=table,
            fragments=table,
        )

    result = admit(
        {
            "unstandardizable": 100.0,
            "keyless": 100.0,
            "seen": 100.0,
            "far": 102.0,
            "edge": 100.5,
            "unprinted": 100.0,
            "good": 100.0,
        },
        tolerance=0.5,
        ppm=0.0,
        target=100.0,
    )
    assert [candidate.raw for candidate in result.candidates] == ["edge", "good"]
    assert [(row.kind, row.identity) for row in result.logs] == [("pool", "seen")]
    for candidate in result.candidates:
        assert candidate.parent_tanimoto == float(np.float32(0.4))
        assert (candidate.parent_sid, candidate.steps) == (0, 1)
        assert candidate.combo == ("rule",)
    relative = admit(
        {"inside": 1000.05, "outside": 1000.5},
        tolerance=0.0,
        ppm=100.0,
        target=1000.0,
    )
    assert [candidate.raw for candidate in relative.candidates] == ["inside"]


def pipeline_stage_a() -> StageA:
    """Back off from a shared mode/type table to a carbon-count table."""
    table = np.full((8, 6), 2.0, np.float32)
    return StageA(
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


def pipeline_stage_b() -> str:
    """Split the Fragnet booster on its sixth column, the explained peak weight."""
    return model_text(stump(5, left=-1.0, right=1.0), features=stage_b_names())


RANKER_NAMES: Final = (
    *main_feature_names(),
    "derivation__dg_n_combo",
    "derivation__dp_hit",
    "frag2__disc_max",
    "analog_struct__st_ap",
    "model_views__fzA_gap",
    "fragnet__fn_score",
)


def ranker_texts(names: Sequence[str] = RANKER_NAMES) -> list[str]:
    """Serialize four three-stump rankers over the released feature names."""
    columns = [names.index(name) for name in ("fz", "lib_max", "derivation__dp_hit")]
    return [
        model_text(
            stump(columns[index % 3], left=-0.5, right=0.5 * (index + 1)),
            stump(columns[(index + 1) % 3], left=0.25, right=-0.25),
            stump(names.index("frag2__disc_max"), left=0.0, right=1.0),
            features=names,
        )
        for index in range(4)
    ]


def _fragnet_record(
    groups: Sequence[tuple[str, int]],
    bonds: Sequence[tuple[int, int]],
) -> FragnetRecord:
    """Weigh heavy atoms with their hydrogens; codes C=0 and O=2."""
    amass: NDArray[np.float64] = np.array(
        [
            ELEMENT_MASSES[symbol] + count * ELEMENT_MASSES["H"]
            for symbol, count in groups
        ],
    )
    codes = np.array([2 if symbol == "O" else 0 for symbol, _ in groups], np.int8)
    return {
        "amass": amass,
        "kind": np.zeros(len(groups), np.int8),
        "el": codes,
        "nh": np.array([count for _, count in groups], np.int8),
        "bonds": np.array(bonds, np.int32),
        "bring": np.zeros(len(bonds), np.int8),
        "mass": float(amass.sum()),
        "el10": codes.astype(np.uint8),
    }


PIPELINE_MOLECULES: Final = {
    "CCCO": (
        (("C", 3), ("C", 2), ("C", 2), ("O", 1)),
        ((0, 1), (1, 2), (2, 3)),
        "BDERNNFJNOPAEC",
    ),
    "CCOC": (
        (("C", 3), ("C", 2), ("O", 0), ("C", 3)),
        ((0, 1), (1, 2), (2, 3)),
        "XOBKSJJDNFUZPF",
    ),
    "CC(C)O": (
        (("C", 3), ("C", 1), ("C", 3), ("O", 1)),
        ((0, 1), (1, 2), (1, 3)),
        "KFZMGEQAYNKOFK",
    ),
}


@dataclass(frozen=True, kw_only=True, slots=True)
class _Provider:
    """Serve literal prepared rows of propanol, its ether and its isomer."""

    priors: DerivationPriors

    def select(self, rows: CandidateRows, analogs: Sequence[Analog]) -> MainFamilyRows:
        smiles = rows.candidates.smiles
        records = [_fragnet_record(*PIPELINE_MOLECULES[value][:2]) for value in smiles]
        train = (ethanol(), propanol())
        capabilities = np.zeros((len(smiles), 22), np.uint8)
        capabilities[:, 0] = [value != "CCOC" for value in smiles]
        capabilities[:, 7] = [value == "CCOC" for value in smiles]
        return MainFamilyRows(
            candidate_structures=tuple(
                structure(
                    [8 if symbol == "O" else 6 for symbol, _ in groups],
                    bonds,
                    hashes=(0,) * 8,
                    numbers=(0,) * 7 + (4,),
                    formula=(3, 8, 0, 1),
                )
                for groups, bonds, _ in (PIPELINE_MOLECULES[value] for value in smiles)
            ),
            analog_structures=tuple(train[analog.sid] for analog in analogs),
            train_smiles=("CCO", "CCCO"),
            depth1=tuple(
                fragment_masses(row["amass"], bonds=row["bonds"], depth=1)
                for row in records
            ),
            depth2=tuple(
                fragment_masses(row["amass"], bonds=row["bonds"]) for row in records
            ),
            capabilities=capabilities,
            fragnet=tuple(records),
            priors=self.priors,
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class Pipeline:
    """Hold one complete tiny main-engine release and its three queries."""

    target: float
    spectra: list[SpectrumRequest]
    library: SpectralLibrary
    pool: CandidatePool
    train_fingerprints: NDArray[np.uint8]
    generated: tuple[GeneratedCandidate, ...]
    logs: tuple[DerivationLog, ...]
    provider: _Provider
    bank: MainBank
    views_bank: MainBank


def pipeline(directory: Path) -> Pipeline:
    """Build the propanol query against ethanol and propanol training spectra."""
    train_mass: NDArray[np.float64] = np.array([46.041864812, 60.057514876])
    mass = np.repeat(train_mass, 2)
    order = np.argsort(mass, kind="mergesort")
    counts = np.array([3, 4, 2, 5], np.int32)
    library = SpectralLibrary(
        offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        mz=np.concatenate(
            [
                np.arange(count, dtype=np.float32) * 10 + 20
                for count in cast(list[int], counts.tolist())
            ],
        ),
        intensity=np.concatenate(
            [
                np.arange(count, dtype=np.float32) % 3 + 1
                for count in cast(list[int], counts.tolist())
            ],
        ),
        structure_mass=train_mass,
        keys=("LFQSCWFLJHTTHZ", "BDERNNFJNOPAEC"),
        smiles=("CCO", "CCCO"),
        sid=np.array([0, 0, 1, 1], np.int64),
        library=np.array([2, 3, 0, 2], np.int8),
        mode=np.array([1, -1, 1, -1], np.int8),
        instrument=np.array([0, 1, 2, 0], np.int8),
        adduct=np.array([0, 6, 0, 6], np.int16),
        precursor=mass + 1.00727645217,
        peak_count=counts,
        mass=mass,
        order=order,
        mass_sorted=mass[order],
    )
    propanol_fragments = fragment_masses(
        _fragnet_record(*PIPELINE_MOLECULES["CCCO"][:2])["amass"],
        bonds=np.array(PIPELINE_MOLECULES["CCCO"][1], np.int32),
    )
    bits = np.array([807, 4903, 8192, 10_802, 12_912, 15_164, 16_466], np.int64)
    pool = CandidatePool(
        mass=train_mass[1:],
        keys=("BDERNNFJNOPAEC",),
        smiles=("CCCO",),
        formulas=("C3H8O",),
        heavy_atoms=np.array([4], np.int32),
        source=np.array([0], np.int8),
        train_sid=np.array([1], np.int64),
        packed=np.array([[254]], np.uint8),
        bits=bits,
        fragment_offsets=np.array([0, len(propanol_fragments)], np.int64),
        fragment_mass=propanol_fragments.astype(np.float32),
        key_to_pid={"BDERNNFJNOPAEC": 0},
    )
    generated = tuple(
        GeneratedCandidate(
            smiles=smiles,
            key=PIPELINE_MOLECULES[smiles][2],
            formula="C3H8O",
            mass=60.057514876,
            heavy_atoms=4,
            fingerprint=np.unpackbits(np.array([packed], np.uint8))[:7].astype(
                np.float32,
            ),
            fragments=fragment_masses(
                _fragnet_record(*PIPELINE_MOLECULES[smiles][:2])["amass"],
                bonds=np.array(PIPELINE_MOLECULES[smiles][1], np.int32),
            ),
            parent_similarity=similarity,
            steps=1,
            parent_tanimoto=tanimoto,
            parent_sid=parent,
            combo=combo,
            raw=smiles,
        )
        for smiles, packed, similarity, tanimoto, parent, combo in (
            ("CCOC", 48, 0.98, 0.4, 0, ("methyl_O",)),
        )
    )
    proposals = PreparedPaths(
        {
            ("CCO", ("methyl_O",)): (path("CCOC", "CCOC", (1, 1, 1)),),
            ("CCCO", ("hydroxyl_aliph", "dehydroxyl_aliph")): (
                path("CCCO", "CCCO", (2, 2, 2), (3, 3, 3)),
                path("CC(C)O", "CC(C)O", (4, 4, 4), (5, 5, 5)),
            ),
        },
        {
            **{smiles: (row[2], smiles) for smiles, row in PIPELINE_MOLECULES.items()},
            "COCC": ("XOBKSJJDNFUZPF", "CCOC"),
        },
    )
    logs = (
        DerivationLog(
            parent=1,
            similarity=0.74,
            combo=("hydroxyl_aliph", "dehydroxyl_aliph"),
            kind="pool",
            how="key",
            identity="BDERNNFJNOPAEC",
        ),
        DerivationLog(
            parent=0,
            similarity=0.98,
            combo=("methyl_O",),
            kind="gen",
            how="smi",
            identity="COCC",
        ),
    )
    full = directory / "full0.pt"
    checkpoint = source_checkpoint(index=0)
    state = {
        name: value.clone()
        for name, value in from_plain(checkpoint["model"], dict[str, Tensor]).items()
    }
    state["head.3.bias"] += 0.125
    state["elem_head.2.bias"] += 0.25
    torch.save({**checkpoint, "model": state}, full)
    config = MainBank.Config()
    config.checkpoints = [checkpoint_config(full, index=0)]
    config.merged_adduct = modal_adduct
    config.single_count = keep_count
    views = directory / "views.pt"
    torch.save(checkpoint, views)
    views_config = MainBank.Config()
    views_config.checkpoints = [checkpoint_config(views, index=0)]
    with torch.random.fork_rng(devices=[]):
        bank, views_bank = config.make(), views_config.make()
    target = train_mass.item(1)
    spectra: list[SpectrumRequest] = [
        {
            "mz": [20, 30, 40, 105],
            "it": [1, 2, 3, 0.01],
            "prec": target + 1.00727645217,
            "mode": 1,
            "adduct": "[M+H]+",
            "ce": 10.0,
            "ce_n": 0,
        },
        {
            "mz": [20, 40, 50],
            "it": [3, 1, 2],
            "prec": target - 1.00727645217,
            "mode": -1,
            "adduct": "[M-H]-",
            "ce": float("nan"),
            "ce_n": 12,
        },
        {
            "mz": [],
            "it": [],
            "prec": target + 1.00727645217,
            "mode": 1,
            "adduct": "[M+H]+",
            "ce": float("nan"),
            "ce_n": 2,
        },
    ]
    return Pipeline(
        target=target,
        spectra=spectra,
        library=library,
        pool=pool,
        train_fingerprints=np.array([[242], [254]], np.uint8),
        generated=generated,
        logs=logs,
        provider=_Provider(
            priors=DerivationPriors(
                {
                    "glob": 0.2,
                    "tf": {"methyl_O": (3.0, 40.0), "demethyl_O": (4.0, 20.0)},
                    "env": {1: {}, 2: {}, 3: {}},
                },
                proposals=proposals,
            ),
        ),
        bank=bank,
        views_bank=views_bank,
    )


def _run(
    engine: MainEngine,
    inputs: Pipeline,
    rankers: TreeBank,
    *,
    spectra: Sequence[SpectrumRequest] | None = None,
    target: float | None = None,
    merged_counts: Sequence[int] = (),
    generated: Sequence[GeneratedCandidate] | None = None,
    excluded: NDArray[np.bool_] | None = None,
    excluded_sid: int = -1,
    excluded_library: int = -1,
    drop_row: int = -1,
) -> EngineResult:
    return engine.run(
        inputs.spectra if spectra is None else spectra,
        target=inputs.target if target is None else target,
        library=inputs.library,
        pool=inputs.pool,
        train_fingerprints=inputs.train_fingerprints,
        bank=inputs.bank,
        views_bank=inputs.views_bank,
        provider=inputs.provider,
        stage_a=pipeline_stage_a(),
        stage_b=LightGBMModel.parse(pipeline_stage_b()),
        rankers=rankers,
        generated=inputs.generated if generated is None else generated,
        logs=inputs.logs,
        merged_counts=merged_counts,
        excluded=excluded,
        excluded_sid=excluded_sid,
        excluded_library=excluded_library,
        drop_row=drop_row,
    )


def test_complete_main_public_pipeline_all_families_and_four_rankers(
    tmp_path: Path,
) -> None:
    inputs = pipeline(tmp_path)
    engine = MainEngine.Config().make()
    base = engine.base(
        inputs.spectra,
        target=inputs.target,
        library=inputs.library,
        pool=inputs.pool,
        train_fingerprints=inputs.train_fingerprints,
        bank=inputs.bank,
        generated=inputs.generated,
    )
    rows = base.rows
    assert rows.candidates.smiles == ("CCCO", "CCOC")
    assert rows.candidates.sources == ("pool", "generated")
    np.testing.assert_array_equal(rows.candidates.pool_rows, [0, -1])
    np.testing.assert_array_equal(rows.train_sid, [1, -1])
    np.testing.assert_array_equal(rows.parent_sid, [-1, 0])
    np.testing.assert_array_equal(
        rows.parent_similarity,
        np.array([0, 0.98], np.float32),
    )
    assert rows.raw == (None, "CCOC")
    assert base.diagnostics.n_gen == 1
    values, views = family_features(
        base,
        inputs.spectra,
        provider=inputs.provider,
        views_bank=inputs.views_bank,
        train_fingerprints=inputs.train_fingerprints,
        bits=inputs.pool.bits,
        stage_a=pipeline_stage_a(),
        stage_b=LightGBMModel.parse(pipeline_stage_b()),
        logs=inputs.logs,
        search=engine.fragment_search,
        query_floor=engine.config.query_floor,
        query_max_peaks=engine.config.query_max_peaks,
        query_over=engine.config.query_over,
        max_candidates=engine.config.family_max_candidates,
        pairwise_rank_limit=engine.config.pairwise_rank_limit,
    )
    families = ("derivation", "frag2", "analog_struct", "model_views", "fragnet")
    names = tuple(values)
    assert tuple(dict.fromkeys(name.split("__")[0] for name in names)) == families
    for family in families:
        members = [name for name in names if name.startswith(family + "__")]
        assert members == sorted(members)
    assert all(
        value.shape == (2,) and value.dtype == np.float32 for value in values.values()
    )
    assert sum(name.startswith("derivation__") for name in names) == 41
    assert sum(name.startswith("frag2__") for name in names) == 31
    assert sum(name.startswith("analog_struct__") for name in names) == 36
    assert views.single.shape[0] == views.merged.shape[0] == 1
    assert views.modes.tolist() == [1.0, -1.0]
    assert values["derivation__dp_hit"].tolist() == [1, 0]
    assert values["derivation__dg_n_par"].tolist() == [0, 1]
    rankers = TreeBank(
        features=RANKER_NAMES,
        models=tuple(LightGBMModel.parse(text) for text in ranker_texts()),
    )
    selected = select_features(
        {name: base.features[:, i] for i, name in enumerate(main_feature_names())}
        | values,
        names=RANKER_NAMES,
        count=2,
    )
    # `_run` states every withholding argument; production relies on their defaults.
    ranked = engine.run(
        inputs.spectra,
        target=inputs.target,
        library=inputs.library,
        pool=inputs.pool,
        train_fingerprints=inputs.train_fingerprints,
        bank=inputs.bank,
        views_bank=inputs.views_bank,
        provider=inputs.provider,
        stage_a=pipeline_stage_a(),
        stage_b=LightGBMModel.parse(pipeline_stage_b()),
        rankers=rankers,
        generated=inputs.generated,
        logs=inputs.logs,
    )
    np.testing.assert_array_equal(ranked.features, selected)
    np.testing.assert_array_equal(ranked.scores, rankers.score(selected, RANKER_NAMES))
    assert ranked.feature_names == RANKER_NAMES
    assert ranked.features.dtype == np.float32
    assert ranked.scores.dtype == np.float64
    assert ranked.candidates.smiles == rows.candidates.smiles
    assert ranked.candidates.keys == rows.candidates.keys
    assert ranked.candidates.formulas == rows.candidates.formulas
    assert ranked.candidates.sources == rows.candidates.sources
    np.testing.assert_array_equal(
        ranked.candidates.pool_rows,
        rows.candidates.pool_rows,
    )
    np.testing.assert_array_equal(
        ranked.candidates.generated,
        rows.candidates.generated,
    )
    assert ranked.diagnostics == base.diagnostics
    limited_config = MainEngine.Config()
    limited_config.max_query_spectra = 3
    limited = _run(
        limited_config.make(),
        inputs,
        rankers,
        spectra=[*inputs.spectra, inputs.spectra[0]],
        merged_counts=(0, 12, 2, 99),
    )
    np.testing.assert_array_equal(limited.features, ranked.features)
    np.testing.assert_array_equal(limited.scores, ranked.scores)
    assert [spectrum.get("ce_n") for spectrum in inputs.spectra] == [0, 12, 2]
    empty = _run(engine, inputs, rankers, target=900.0, generated=())
    assert empty.features.shape == (0, len(RANKER_NAMES))
    assert empty.features.dtype == np.float32
    assert empty.scores.shape == (0,)
    assert empty.scores.dtype == np.float64
    assert empty.feature_names == RANKER_NAMES
    assert empty.candidates.smiles == ()
    assert empty.diagnostics.n_cand == 0


def test_excluded_library_spectra_leave_no_library_or_analog_evidence(
    tmp_path: Path,
) -> None:
    columns = [RANKER_NAMES.index(name) for name in ("lib_max", "top_sim")]
    inputs, rankers = pipeline(tmp_path), pipeline_rankers()
    engine = MainEngine.Config().make()
    assert np.any(_run(engine, inputs, rankers).features[:, columns])
    masked = _run(engine, inputs, rankers, excluded=np.ones(4, np.bool_))
    assert not np.any(masked.features[:, columns])


def test_a_training_structure_is_withheld_only_within_the_excluded_library(
    tmp_path: Path,
) -> None:
    inputs, rankers = pipeline(tmp_path), pipeline_rankers()
    engine = MainEngine.Config().make()
    complete = _run(engine, inputs, rankers)
    withheld = _run(engine, inputs, rankers, excluded_sid=0)
    assert not np.array_equal(withheld.features, complete.features)
    unused_library = _run(engine, inputs, rankers, excluded_sid=0, excluded_library=9)
    np.testing.assert_array_equal(unused_library.features, complete.features)


def test_a_dropped_pool_row_is_not_ranked(tmp_path: Path) -> None:
    engine = MainEngine.Config().make()
    dropped = _run(engine, pipeline(tmp_path), pipeline_rankers(), drop_row=0)
    assert dropped.candidates.sources == ("generated",)
    lone_gap = dropped.features[:, RANKER_NAMES.index("fz_grp_gap")]
    assert lone_gap.tolist() == [0.0]


def test_explicit_merge_counts_replace_those_the_spectra_record(tmp_path: Path) -> None:
    inputs, rankers = pipeline(tmp_path), pipeline_rankers()
    engine = MainEngine.Config().make()
    stale = [spectrum.copy() for spectrum in inputs.spectra]
    for spectrum in stale:
        spectrum["ce_n"] = 5
    complete = _run(engine, inputs, rankers).features
    recorded = [spectrum.get("ce_n", 1) for spectrum in inputs.spectra]
    replaced = _run(engine, inputs, rankers, spectra=stale, merged_counts=recorded)
    np.testing.assert_array_equal(replaced.features, complete)
    kept = _run(engine, inputs, rankers, spectra=stale)
    assert not np.array_equal(kept.features, complete)


def pipeline_rankers() -> TreeBank:
    """Parse the four rankers over their declared features."""
    return TreeBank(
        features=RANKER_NAMES,
        models=tuple(LightGBMModel.parse(text) for text in ranker_texts()),
    )


def test_products_of_one_parent_compete_as_siblings_on_the_model_score(
    tmp_path: Path,
) -> None:
    inputs = pipeline(tmp_path)
    base = sibling_base(inputs)
    values = pipeline_families(base, inputs=inputs, spectra=inputs.spectra)
    score = base.features[1:, main_feature_names().index("fz")]
    assert len(np.unique(score)) == 2
    np.testing.assert_allclose(
        values["derivation__ds_fz_gap"][1:],
        score - np.max(score),
        rtol=1e-5,
    )


def test_families_read_both_polarities_but_no_peak_beyond_the_precursor(
    tmp_path: Path,
) -> None:
    inputs = pipeline(tmp_path)
    base = sibling_base(inputs)
    values = pipeline_families(base, inputs=inputs, spectra=inputs.spectra)
    for name in ("frag2__top5_unexpl", "model_views__pol_pos_gap"):
        assert np.any(values[name]), name
    assert np.any(values["model_views__pol_neg_gap"])
    noisy = [spectrum.copy() for spectrum in inputs.spectra]
    noisy[0]["mz"] = [*noisy[0]["mz"], noisy[0]["prec"] + 100.0]
    noisy[0]["it"] = [*noisy[0]["it"], 50.0]
    cleaned = pipeline_families(base, inputs=inputs, spectra=noisy)
    for name, column in cleaned.items():
        np.testing.assert_array_equal(column, values[name], err_msg=name)


def sibling_base(inputs: Pipeline) -> MainBase:
    """Rank the pipeline's ether beside an isomer made by the same transform."""
    ether = inputs.generated[0]
    isomer = replace(
        ether,
        smiles="CC(C)O",
        key="KFZMGEQAYNKOFK",
        fingerprint=np.array([1, 1, 0, 0, 0, 1, 1], np.float32),
        raw="CC(C)O",
    )
    return (
        MainEngine.Config()
        .make()
        .base(
            inputs.spectra,
            target=inputs.target,
            library=inputs.library,
            pool=inputs.pool,
            train_fingerprints=inputs.train_fingerprints,
            bank=inputs.bank,
            generated=(ether, isomer),
        )
    )


def pipeline_families(
    base: MainBase,
    *,
    inputs: Pipeline,
    spectra: Sequence[SpectrumRequest],
) -> dict[str, NDArray[np.float32]]:
    """Compute every family of the given base rows at the engine's settings."""
    engine = MainEngine.Config().make()
    return family_features(
        base,
        spectra,
        provider=inputs.provider,
        views_bank=inputs.views_bank,
        train_fingerprints=inputs.train_fingerprints,
        bits=inputs.pool.bits,
        stage_a=pipeline_stage_a(),
        stage_b=LightGBMModel.parse(pipeline_stage_b()),
        logs=inputs.logs,
        search=engine.fragment_search,
        query_floor=engine.config.query_floor,
        query_max_peaks=engine.config.query_max_peaks,
        query_over=engine.config.query_over,
        max_candidates=engine.config.family_max_candidates,
        pairwise_rank_limit=engine.config.pairwise_rank_limit,
    )[0]


def test_library_columns_rank_and_gap_the_spectral_matches() -> None:
    assert_base_columns(
        {
            "lib_max": [0.5, 0.0, 0.25, 0.0],
            "lib_mean": [0.25, 0.0, 0.125, 0.0],
            "lib_top3": [0.375, 0.0, 0.2, 0.0],
            "lib_nspec": [math.log(3), 0.0, math.log(2), 0.0],
            "lib_cos": [0.4, 0.0, 0.3, 0.0],
            "lib_max_rank": [0.0, 2 / 3, 1 / 3, 1.0],
            "lib_gap": [0.0, -0.5, -0.25, -0.5],
            "lib_grp_max": [0.5] * 4,
            "lib_hit": [1, 0, 1, 0],
            "lib_same_adduct": [0.45, 0.0, 0.0, 0.0],
        },
    )


def test_analog_columns_weigh_the_tanimoto_by_the_squared_similarity() -> None:
    near, half = 0.8**2, 0.5**2
    total = near + half
    propagated = [near + half / 4, near / 4 + half]
    assert_base_columns(
        {
            "ap": [near, half, near, 0.0],
            "a1": [0.8, 0.5, 0.8, 0.0],
            "best_tan": [1, 1, 1, 0],
            "top_tan": [1, 0.25, 1, 0],
            "mean_tan": [
                propagated[0] / total,
                propagated[1] / total,
                propagated[0] / total,
                0.0,
            ],
            "ap_rank": [0.0, 2 / 3, 1 / 3, 1.0],
            "ap_gap": [0.0, half - near, 0.0, -near],
            "ap_grp_max": [near] * 4,
            "top_sim": [0.8] * 4,
            "ap_np": [half / 4, half, half / 4, 0.0],
            "best_tan_np": [0.25, 1, 0.25, 0],
            "top_sim_np": [0.5] * 4,
            "ap_np_gap": [half / 4 - half, 0.0, half / 4 - half, -half],
            "ap_sum": [
                math.log1p(propagated[0]),
                math.log1p(propagated[1]),
                math.log1p(propagated[0]),
                0.0,
            ],
            "n_analog_hi": [1] * 4,
            "tan_zero_shift": [0.5 / 4, 0.5, 0.5 / 4, 0.0],
        },
    )


def test_model_score_columns_standardize_rank_and_soften_the_logit_sums() -> None:
    scores = (2.0, 3.0, 2.0, -1.0)
    weights = [math.exp((score - 3.0) / 7**0.5 * 4) for score in scores]
    soft = [weight / sum(weights) for weight in weights]
    assert_base_columns(
        {
            "fz": [score / 100 for score in scores],
            "fz_z": [(score - 1.5) / 1.5 for score in scores],
            "fz_rank": [1 / 3, 0.0, 2 / 3, 1.0],
            "fz_gap": [(score - 3.0) / 100 for score in scores],
            "fz_norm": [2 / 2**0.5 / 10, 3 / 3**0.5 / 10, 2 / 2**0.5 / 10, -1 / 10],
            "fz_top": [0, 1, 0, 0],
            "fz_softmax": soft,
            "fz_grp_ent": [-sum(share * math.log(share) for share in soft)] * 4,
            "fz_grp_gap": [(3.0 - 2.0) / 100] * 4,
            "fz_single": [0.02, 0.04, 0.02, -0.02],
            "fz_single_gap": [-0.02, 0.0, -0.02, -0.06],
            "fz_merged": [0.02, 0.02, 0.02, 0.0],
            "fz_merged_gap": [0.0, 0.0, 0.0, -0.02],
        },
    )


def test_fingerprint_columns_compare_bits_to_the_predicted_probabilities() -> None:
    logits = np.array([1.0, 1.0, 2.0, 0.0, -1.0, 0.0, 0.0])
    probability = 1 / (1 + np.exp(-logits))
    bits = hand_rows().fingerprints.astype(np.float64)
    likelihood = np.log(np.where(bits > 0, probability, 1 - probability)) @ np.ones(7)
    norms = np.sqrt(bits @ np.ones(7) * (probability @ probability))
    assert_base_columns(
        {
            "fp_cos": bits @ probability / norms,
            "fp_tan": [2 / 3, 1 / 2, 2 / 3, 0.0],
            "fp_ll": likelihood / 7 * 100,
            "fp_ll_gap": (likelihood - np.max(likelihood)) / 100,
            "fp_bits": [0.02, 0.03, 0.02, 0.01],
        },
    )


def test_element_columns_measure_the_log_counts_against_the_prediction() -> None:
    methane, ethane = abs(math.log(1 + 1) - 0.5), abs(math.log(2 + 1) - 0.5)
    methane_sum = methane + math.log(4 + 1) + 0.3 + 0.1
    ethane_sum = ethane + math.log(6 + 1) + 0.3 + 0.1
    assert_base_columns(
        {
            "el_c": [methane, ethane, methane, ethane],
            "el_n": [0.3] * 4,
            "el_o": [0.1] * 4,
            "el_sum": [methane_sum, ethane_sum, methane_sum, ethane_sum],
            "el_rank": [0.0, 2 / 3, 1 / 3, 1.0],
        },
    )


def test_fragment_columns_rank_gap_and_standardize_the_explained_intensity() -> None:
    explained = [0.5, 0.9, 0.0, 0.25]
    mean = sum(explained) / 4
    deviation = pstdev(explained)
    assert_base_columns(
        {
            "fr_int": explained,
            "fr_int_mean": [0.4, 0.1, 0.0, 0.8],
            "fr_cnt": [0.3, 0.7, 0.0, 0.35],
            "fr_top10": [0.2, 0.6, 0.0, 0.45],
            "fr_strict": [0.1, 0.55, 0.0, 0.05],
            "fr_rank": [1 / 3, 0.0, 1.0, 2 / 3],
            "fr_gap": [value - 0.9 for value in explained],
            "fr_z": [(value - mean) / deviation for value in explained],
            "fr_n": [math.log1p(count) for count in (1, 3, 0, 7)],
            "sf_int": [0.2, 0.2, 0.1, 0.0],
            "sf_cnt": [0.3, 0.5, 0.2, 0.0],
            "sf_top10": [0.4, 0.6, 0.3, 0.1],
            "sf_rank": [0.0, 1 / 3, 2 / 3, 1.0],
            "sf_gap": [0.0, 0.0, -0.1, -0.2],
        },
    )


def test_context_columns_describe_the_formulas_masses_and_query() -> None:
    assert_base_columns(
        {
            "formula_share": [0.5] * 4,
            "n_formula": [2] * 4,
            "formula_is_top": [1, 1, 0, 0],
            "mass_ppm": [-5000, 0, 10_000, 2500],
            "mass_ppm_rank": [2 / 3, 0.0, 1.0, 1 / 3],
            "n_heavy": [1, 2, 1, 2],
            "n_cand": [math.log(4)] * 4,
            "n_query": [2] * 4,
            "n_pos": [1] * 4,
            "n_neg": [1] * 4,
            "target_mass": [0.1] * 4,
            "q_npeaks": [math.log1p((3 + 1) / 2)] * 4,
        },
    )


def test_crossed_columns_link_each_evidence_to_the_model_rank() -> None:
    assert_base_columns(
        {
            "lib_x_fz": [0.5 * 2 / 3, 0.0, 0.25 / 3, 0.0],
            "ap_x_fz": [0.64 * 2 / 3, 0.25, 0.64 / 3, 0.0],
            "fr_x_fz": [0.5 * 2 / 3, 0.9, 0.0, 0.0],
            "agree_lib": [2 / 3] * 4,
            "agree_ap": [2 / 3] * 4,
        },
    )


def test_generation_columns_describe_only_the_generated_rows() -> None:
    assert_base_columns(
        {
            "is_gen": [0, 0, 1, 1],
            "gen_parent_sim": [0, 0, 0.75, 0.5],
            "gen_steps": [0, 0, 1, 2],
            "gen_parent_tan": [0, 0, 0.5, 0.25],
            "n_gen": [2] * 4,
            "gen_rank_fz": [0, 0, 0, 1],
        },
    )


def test_the_cross_encoder_columns_are_declared_but_never_filled() -> None:
    names = [name for name in main_feature_names() if name.startswith("xs_")]
    assert len(names) == 8
    assert_base_columns({name: [0.0] * 4 for name in names})


@pytest.mark.parametrize("logit", [-100.0, 100.0])
def test_saturated_logits_keep_a_bounded_likelihood(logit: float) -> None:
    hand = hand_views()
    logits = np.full_like(hand.single, logit)
    views = replace(hand, single=logits, merged=logits)
    bits = np.array([2, 3, 2, 1])
    agreeing = bits if logit > 0 else 7 - bits
    column = hand_features(views)[:, main_feature_names().index("fp_ll")]
    expected = (7 - agreeing) * math.log(1e-6) / 7 * 100
    np.testing.assert_allclose(column, expected, rtol=2e-3)


def assert_base_columns(
    expected: Mapping[str, Sequence[float] | NDArray[np.float64]],
) -> None:
    """Compare columns of two pool and two generated candidates by name."""
    features, names = hand_features(hand_views()), main_feature_names()
    assert features.dtype == np.float32
    for name, wanted in expected.items():
        np.testing.assert_allclose(
            features[:, names.index(name)],
            wanted,
            rtol=2e-6,
            atol=2e-7,
            err_msg=name,
        )


def hand_features(views: ModelViews) -> NDArray[np.float32]:
    """Compute the base columns of the hand-made rows and evidence."""
    return main_features(
        hand_rows(),
        target=100.0,
        spectra=[
            {**observed([1, 2, 3], intensity=[1, 1, 1]), "mode": "positive"},
            {**observed([1], intensity=[1]), "mode": -1},
        ],
        library=hand_library(),
        analogs=(
            Analog(sid=0, similarity=0.8, shift=0.5),
            Analog(sid=1, similarity=0.5, shift=0.005, natural_product=True),
        ),
        train_fingerprints=np.array([[0b11000000], [0b01110000]], np.uint8),
        views=views,
        fragments=np.array(
            [
                [0.5, 0.4, 0.3, 0.2, 0.1],
                [0.9, 0.1, 0.7, 0.6, 0.55],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.25, 0.8, 0.35, 0.45, 0.05],
            ],
            np.float32,
        ),
        fragment_counts=np.array([1, 3, 0, 7], np.float32),
        subformulas=np.array(
            [
                [0.2, 0.6, 0.3, 0.4],
                [0.2, 0.7, 0.5, 0.6],
                [0.1, 0.8, 0.2, 0.3],
                [0.0, 0.9, 0.0, 0.1],
            ],
            np.float32,
        ),
        similarity_power=2.0,
    )


def hand_library() -> MainLibraryEvidence:
    """Match the pool and the generated methane in the library."""
    return MainLibraryEvidence(
        maximum=np.array([0.5, 0.0, 0.25, 0.0]),
        mean=np.array([0.25, 0.0, 0.125, 0.0]),
        top3=np.array([0.375, 0.0, 0.2, 0.0]),
        count=np.array([2.0, 0.0, 1.0, 0.0]),
        cosine=np.array([0.4, 0.0, 0.3, 0.0]),
        same_adduct=np.array([0.45, 0.0, 0.0, 0.0]),
    )


def hand_rows() -> CandidateRows:
    """Return a pool and a generated methane beside a pool and a generated ethane."""
    _, pool, _ = retrieval_inputs()
    rows = candidates(
        pool,
        target=100.0,
        generated=generated_candidates(),
        drop_row=2,
        ppm=10.0,
        fallback_ppm=30.0,
    )
    assert rows.candidates.formulas == ("CH4", "C2H6", "CH4", "C2H6")
    return replace(
        rows,
        fingerprints=np.array(
            [
                [1, 1, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0],
            ],
            np.float32,
        ),
        mass=np.array([99.5, 100.0, 101.0, 100.25]),
    )


def hand_views() -> ModelViews:
    """Predict logits averaging (1, 1, 2, 0, -1, 0, 0) from two unequal spectra."""
    single = np.array([2, 0, 4, 0, -2, 0, 0], np.float32)
    merged = np.array([0, 2, 0, 0, 0, 0, 0], np.float32)
    elements = np.array([0.6, 0, 0.4, 0.1, *[0] * 6], np.float32)
    merged_elements = np.array([0.4, 0, 0.2, 0.1, *[0] * 6], np.float32)
    return ModelViews(
        single=np.stack([single - 1, single + 1])[None],
        merged=np.stack([merged + 2, merged - 2])[None],
        single_elements=np.stack([elements * 2, elements * 0])[None],
        merged_elements=np.stack([merged_elements * 0, merged_elements * 2])[None],
        modes=np.array([1, -1], np.float32),
    )


def test_halogen_subformulas_skip_unavailable_iodine() -> None:
    counts = engine_formula_vector("CF")
    assert counts is not None
    fluorine = 18.99840322
    assert main_subformula_masses(counts, max_out=100).tolist() == [
        12.0,
        fluorine,
        12.0 + fluorine,
    ]


def test_aggregates_fall_back_to_a_product_with_the_same_key_and_skeleton() -> None:
    priors = derivation_priors()
    context = DerivationContext(
        smiles=("C(C)OC", "COC(C)"),
        keys=("K2", "K9"),
        formulas=("C3H8O", "C3H8O"),
        generated=np.array([True, True]),
        parent_sid=np.array([0, 0], np.int64),
        similarities=np.array([0.9, 0.8]),
        combos=(("methyl_O",), ("methyl_O",)),
        analog_sid=np.array([0], np.int64),
        model_score=np.zeros(2, np.float32),
        parent_smiles=("CCO",),
        logs=(),
    )
    values = aggregate(
        context,
        priors=priors,
        evidence=supports(context, proposals=priors.proposals),
    )
    assert values["site_logfr"].tolist() == pytest.approx(
        [math.log(SITE), math.log(METHYL)],
    )
    assert values["prior_miss"].tolist() == [0.0, 1.0]
    assert values["n_sib"].tolist() == [2.0, 0.0]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
