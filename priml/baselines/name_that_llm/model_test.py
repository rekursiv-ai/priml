"""Production numerical paths at small row and embedding dimensions."""

from __future__ import annotations

from typing import cast
from unittest import mock

import numpy as np
import pytest

from priml.baselines.mlsbench.dl.vision.testing import Returning
from priml.baselines.name_that_llm.calibration import SigmoidCalibration
from priml.baselines.name_that_llm.model import (
    DocumentFeatures,
    LogBlend,
    QwenHeads,
    StyleCounts,
    center,
    random_chunks,
)
from priml.baselines.name_that_llm.testing import (
    centred_branch,
    miniature,
    miniature_split,
    plain_branch,
    recipe,
    svm_branch,
)


def test_style_features_include_case_unicode_and_empty_passages() -> None:
    actual = StyleCounts().transform(["A\N{EM DASH}b!\n\nC...", ""])
    assert actual.shape == (2, 25)
    assert actual.dtype == np.float64
    assert actual[0, 2] == 2 / len("A\N{EM DASH}b!\n\nC...") * 100
    assert actual[0, 3:6].tolist() == [1, 1, 0]
    assert actual[0, 18] == 2 / len("A\N{EM DASH}b!\n\nC...")
    assert actual[0, 21:].tolist() == [1, 0, 0, 1]
    assert np.count_nonzero(cast("np.ndarray", actual[1])) == 0


def test_style_features_count_every_column() -> None:
    actual = StyleCounts().transform(
        [
            "Abc DEF\n\n« • ;:,'’“\"*#( - !?…...\N{EM DASH}–",
            "one\tTWO  three\r\nFour",
            "",
        ],
    )
    # 34 and 20 characters over 7 and 4 words; "..." holds the only three periods
    # and three of the five sentence marks.
    first = [np.log(35), np.log(8), 2 / 34 * 100, 1, 1, 1, 1, 3, *[1] * 10]
    second = [np.log(21), np.log(5), 1 / 20 * 100, *[0] * 15]
    expected = np.array(
        [
            [*first, 4 / 34, 27 / 7, 5 / 7, *[1] * 4],
            [*second, 4 / 20, 15 / 4, *[0] * 5],
            [0] * 25,
        ],
    )
    assert np.array_equal(actual, a2=expected)


def test_style_rates_of_a_single_character_or_word_divide_by_one() -> None:
    actual = StyleCounts().transform(["A", "?"])
    assert actual[:, 18:21].tolist() == [[1, 1, 0], [0, 1, 1]]


def test_document_features_multiply_standardized_style_on_fit_and_prediction() -> None:
    config = DocumentFeatures.Config()
    config.style_weight = 2.0
    features = config.make()
    training = features.fit_transform(["a b", "a b!"])
    prediction = features.transform(["a b!!", "a b"])
    exclamation_column = training.shape[1] - 4

    assert np.array_equal(
        training.data[training.indices == exclamation_column],
        a2=[-2.0, 2.0],
    )
    assert np.array_equal(
        prediction.data[prediction.indices == exclamation_column],
        a2=[6.0, -2.0],
    )


def test_blend_clips_upper_overshoots_and_uses_the_configured_floor() -> None:
    config = LogBlend.Config()
    config.weights = {"plain": 0.5}
    config.minimum_probability = 0.25
    blend = config.make()
    probabilities = np.array([[0.0, 0.125, 1.5], [0.25, 0.5, 2.0]])

    assert np.array_equal(
        blend({"plain": probabilities}),
        a2=0.5 * np.log(np.array([[0.25, 0.25, 1.0], [0.25, 0.5, 1.0]])),
    )


def test_center_preserves_input_and_uses_each_group_mean() -> None:
    features = np.arange(30, dtype=np.float32).reshape(6, 5)
    original = features.copy()
    actual = center(features, groups=np.array(["b", "a", "b", "a", "c", "c"]))
    assert np.array_equal(features, a2=original)
    assert np.array_equal(
        actual,
        a2=np.array(
            [[-5] * 5, [-5] * 5, [5] * 5, [5] * 5, [-2.5] * 5, [2.5] * 5],
            dtype=np.float32,
        ),
    )


def test_chunks_consume_one_continuing_generator() -> None:
    rng = np.random.default_rng(42)
    groups = np.array(["a", "a", "a", "b", "b", "b"])
    first = random_chunks(groups, size=2, rng=rng)
    second = random_chunks(groups, size=3, rng=rng)
    assert first.tolist() == ["a_1", "a_0", "a_0", "b_0", "b_1", "b_0"]
    assert second.tolist() == ["a_0"] * 3 + ["b_0"] * 3


def test_chunks_of_one_separate_every_passage() -> None:
    chunks = random_chunks(
        np.array(["a", "b", "a", "a"]),
        size=1,
        rng=np.random.default_rng(42),
    )
    assert sorted(cast("list[str]", chunks.tolist())) == ["a_0", "a_1", "a_2", "b_0"]


@pytest.mark.parametrize("size", argvalues=[0, -1, -5])
def test_invalid_chunk_sizes_leave_the_random_stream_unchanged(size: int) -> None:
    random = np.random.default_rng(42)
    before = random.bit_generator.state
    with pytest.raises(ValueError, match="Chunk size must be positive"):
        random_chunks(np.array(["a", "a", "a", "b", "b", "b"]), size=size, rng=random)
    assert random.bit_generator.state == before


def test_blend_uses_all_three_branches_and_clips_probabilities() -> None:
    blend = recipe().blend.make()
    svm = np.array([[0.0, 0.4, 0.6], [0.6, 0.3, 0.1]])
    plain = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]])
    centred = np.array([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    assert np.array_equal(
        blend({"svm": svm, "plain": plain, "centred": centred}),
        a2=0.4 * np.log(np.clip(svm, a_min=1e-12, a_max=1))
        + 0.3 * np.log(np.clip(plain, a_min=1e-12, a_max=1))
        + 0.3 * np.log(np.clip(centred, a_min=1e-12, a_max=1)),
    )


@pytest.mark.parametrize("branches", argvalues=[["svm", "plain"], ["svm", "x", "y"]])
def test_blend_requires_one_weight_per_branch(branches: list[str]) -> None:
    blend = recipe().blend.make()
    probabilities = dict.fromkeys(branches, np.full((2, 3), 1 / 3))
    with pytest.raises(ValueError, match="must name the branches"):
        blend(probabilities)


def test_plain_heads_average_a_head_fitted_on_every_layer() -> None:
    model = plain_branch().make()
    assert model.fitted == []
    split = miniature_split()
    probabilities = model(split, {})
    # The miniature predicts three rows over three classes.
    assert probabilities.shape == (3, 3)
    assert len(model.fitted) == 4
    layers = [
        head.predict_proba(scaler.transform(split.predict_embeddings[:, layer]))
        for layer, (scaler, head) in enumerate(model.fitted)
    ]
    np.testing.assert_allclose(probabilities, np.mean(layers, axis=0), rtol=1e-6)


def test_heads_require_a_saved_layer() -> None:
    with pytest.raises(ValueError, match="at least one saved layer"):
        QwenHeads.Config().make()


def test_centered_heads_fit_all_chunks_and_keep_singletons() -> None:
    model = centred_branch().make()
    _, targets, groups, features = miniature()
    # Four rows over the miniature's three classes; cluster 3 is a singleton.
    plain = np.arange(12, dtype=np.float64).reshape(4, 3) / 48
    probabilities = model.predict(
        features,
        targets=targets,
        groups=groups,
        predict=features[:4],
        clusters=np.array([2, 2, 2, 3]),
        plain=plain,
    )
    assert probabilities.shape == (4, 3)
    assert len(model.heads.fitted) == 4
    assert np.array_equal(
        cast("np.ndarray", probabilities[3]),
        a2=cast("np.ndarray", plain[3]),
    )
    assert not np.array_equal(probabilities[:3], a2=plain[:3])


def test_centered_heads_stack_each_chunking_and_centre_by_cluster() -> None:
    config = centred_branch()
    config.chunk_sizes = [2, 3]
    config.minimum_cluster = 1
    split = miniature_split()
    # miniature_split predicts 3 texts, each over QwenHeads' 3 classes.
    probabilities = config.make()(split, {"plain": np.zeros((3, 3))})
    rng = np.random.default_rng(config.seed)
    centred = [
        center(split.embeddings, groups=random_chunks(split.groups, size=size, rng=rng))
        for size in (2, 3)
    ]
    expected = config.heads.make().predict(
        np.concatenate(centred),
        targets=np.tile(split.targets, reps=2),
        predict=center(split.predict_embeddings, groups=split.clusters),
    )
    assert np.array_equal(probabilities, a2=expected)


def test_only_a_singleton_cluster_keeps_the_fallback_probability() -> None:
    split = miniature_split()
    assert split.clusters.tolist() == [2, 2, 3]
    # miniature_split predicts 3 texts, each over QwenHeads' 3 classes.
    earlier = np.arange(9, dtype=np.float64).reshape(3, 3) + 1
    with mock.patch.object(QwenHeads, "predict", Returning(np.zeros((3, 3)))):
        probabilities = centred_branch().make()(split, {"plain": earlier})
    assert probabilities.tolist() == [[0, 0, 0], [0, 0, 0], [7, 8, 9]]


def test_centered_heads_read_their_fallback_from_the_earlier_branches() -> None:
    centred = centred_branch()
    centred.fallback = "other"
    with pytest.raises(KeyError, match="other"):
        centred.make()(miniature_split(), {"plain": np.zeros((2, 3))})


def test_svm_branch_ranks_each_passage_s_own_class_first() -> None:
    model = svm_branch().make()
    assert model.fitted is None
    assert model.calibrators == []
    split = miniature_split()
    probabilities = model(split, {})
    assert probabilities.shape == (3, 3)
    assert np.array_equal(split.predict_texts, a2=split.texts[:3])
    assert probabilities.argmax(axis=1).tolist() == split.targets[:3].tolist()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-12)
    assert model.fitted is not None
    assert len(model.calibrators) == 3


def test_svm_branch_normalizes_class_scores_and_spreads_an_all_zero_row() -> None:
    columns = [
        np.array([0, 0.25, 0.5]),
        np.array([0, 0.25, 0.25]),
        np.array([0, 0.5, 0.25]),
    ]
    with mock.patch.object(SigmoidCalibration, "predict", side_effect=columns):
        probabilities = svm_branch().make()(miniature_split(), {})
    assert probabilities.tolist() == [
        [1 / 3, 1 / 3, 1 / 3],
        [0.25, 0.25, 0.5],
        [0.5, 0.25, 0.25],
    ]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
