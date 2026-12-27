"""Check the shared wellbore test fixtures and replay tools."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import csv

import numpy as np
import pytest
import torch

from priml.baselines.wellbore_geology.custom_types import Batch
from priml.baselines.wellbore_geology.data import discover_wells, load_split
from priml.baselines.wellbore_geology.metrics import PooledRMSE
from priml.baselines.wellbore_geology.model import SequenceModel
from priml.baselines.wellbore_geology.recipes import (
    _model,
    _paths,
    family_0719_v1,
    family_0724_v1,
    family_0729_v3,
    family_0801_v1,
    family_0801_v2,
    family_0803_v2,
)
from priml.baselines.wellbore_geology.scripts.prepare_data import geographic_map
from priml.baselines.wellbore_geology.testing import (
    BatchedFoldData,
    EvalIdentityDropout,
    ProbeModel,
    capture_training,
    freeze_record,
    numerical_tensors,
    probe_batches,
    probe_recipe,
    tiny_batches,
    tiny_family,
    tiny_model_config,
    tiny_recipe,
    write_study_inputs,
    write_tiny_wells,
    write_training_wells,
)
from priml.cost import cost
from priml.runtime import SingleProcess
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.golden import PinnedDropout, assert_tensor_golden, mismatches
from priml.train.epoch_loop import EarlyStopping
from priml.train.profiler import PhaseTimer


if TYPE_CHECKING:
    from collections.abc import Callable

    from priml.baselines.wellbore_geology.train_loop import WellboreFoldLoop


_CWD: Final[Path] = Path(__file__).resolve().parent


@pytest.mark.parametrize("rows", [None, 13])
def test_complete_study_fixture_keeps_every_original_target_identifier(
    tmp_path: Path,
    rows: int | None,
) -> None:
    if rows is None:
        write_study_inputs(tmp_path)
    else:
        write_study_inputs(tmp_path, rows=rows)
    expected_rows = 33 if rows is None else rows
    assert discover_wells(tmp_path / "train") == tuple(
        f"well{index}" for index in range(4)
    )
    assert discover_wells(tmp_path / "test") == tuple(
        f"well{index}" for index in range(4)
    )
    wells = load_split(tmp_path / "train")
    assert [len(well.horizontal["MD"]) for well in wells.values()] == [
        expected_rows,
    ] * 4
    with (tmp_path / "sample_submission.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["id", "tvt"]
        records = list(reader)
        assert {record["tvt"] for record in records} == {"0"}
        identifiers = [row["id"] for row in records]
    assert identifiers == [
        f"well{number}_{row}"
        for number in range(3, -1, -1)
        for row in range(expected_rows - 1, 3, -1)
    ]
    assert (tmp_path / "sample_submission.csv").read_bytes() == (
        "id,tvt\n" + "".join(f"{identifier},0\n" for identifier in identifiers)
    ).encode()
    assert (tmp_path / "train_png_typewell_map.csv").read_text() == (
        "well_id,horizontal_avg_X,horizontal_avg_Y\n"
        "well0,0,0\nwell1,1,1\nwell2,40,14\nwell3,41,15\n"
    )


def test_a_smaller_test_split_keeps_every_training_well(tmp_path: Path) -> None:
    write_study_inputs(tmp_path, rows=17, test_wells=2)
    assert discover_wells(tmp_path / "train") == ("well0", "well1", "well2", "well3")
    test = load_split(tmp_path / "test")
    assert tuple(test) == ("well0", "well1")
    assert [len(well.horizontal["MD"]) for well in test.values()] == [17, 17]
    identifiers = (tmp_path / "sample_submission.csv").read_text().splitlines()[1:]
    assert identifiers[0] == "well1_16,0"
    assert identifiers[-1] == "well0_4,0"


def test_tiny_native_geometry_preserves_all_stages_and_complete_input_shapes(
    tmp_path: Path,
) -> None:
    for particle in (False, True):
        family = tiny_family(particle=particle).finalized()
        assert family.cv.folds == family.cv.clusters == 2
        assert family.cv.repeats == family.training.max_epochs == 1
        assert family.training.dataset.loader.num_workers == 0
        assert (
            family.training.dataset.loader.batch_size
            == family.training.dataset.validation_batch_size
            == 2
        )
        assert _model(family).unet.channels_hidden == (2, 3, 4, 5)
        assert _model(family).unet.backbone.network.blocks_per_stage == (1, 1, 1, 1)
        assert _model(family).unet.kernel_size == 1
        stages = _model(family).unet.backbone.network.stage
        assert isinstance(stages, list)
        for stage in stages:
            assert isinstance(stage.block, list)
            assert all(block.conv_dw.kernel_size == 3 for block in stage.block)
        assert _model(family).channels_hidden == 2
        assert _model(family).unet.backbone.checkpoint is None
        if particle:
            assert family.particle is not None
            assert family.particle.particles == 3
            assert family.particle.seeds == 5
            assert family.particle.paths == 2
        else:
            assert family.particle is None
        assert _model(family).reference_columns == 32
        assert family.prediction.expansion.prefix_rows == 4
        assert family.prediction.expansion.target_rows == 28
        assert family.prediction.expansion.downsample == 2
        assert family.training.step.dtype_autocast is None
        runtime = family.training.runtime
        assert isinstance(runtime, SingleProcess.Config)
        assert runtime.device == "cpu"
        assert _paths(family).trend.minimum_suffix_rows == 8
    write_training_wells(tmp_path / "train", count=2)
    wells = load_split(tmp_path / "train")
    assert list(wells) == ["well0", "well1"]
    assert len(wells["well0"].horizontal["MD"]) == 13
    assert wells["well1"].horizontal["TVT_input"][:4].tolist() == [101, 109, 117, 125]
    assert wells["well1"].horizontal["TVT"][4] == 125.03125
    assert len(wells["well1"].reference_depth) == 600
    write_tiny_wells(tmp_path / "map")
    assert discover_wells(tmp_path / "map") == ("aaaaaaaa", "bbbbbbbb")


def test_training_wells_hide_every_depth_past_the_visible_prefix(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "raw/train"
    write_training_wells(directory, count=2)
    write_training_wells(directory, count=2)
    well = load_split(directory)["well1"]
    hidden = np.isnan(well.horizontal["TVT_input"])
    assert hidden.tolist() == [False] * 4 + [True] * 9
    assert {name: values[12] for name, values in well.horizontal.items()} == {
        "MD": 12,
        "X": 20 + 12 / 4,
        "Y": 7 + 12 / 8,
        "Z": -(125 + 9 / 32) + 12 / 64,
        "GR": 50 + 12 / 8,
        "TVT_input": pytest.approx(np.nan, nan_ok=True),
        "TVT": 125 + 9 / 32,
    }
    np.testing.assert_array_equal(well.reference_gamma[:2], [40, 40 + 1 / 8])


def test_tiny_wells_map_to_sorted_six_decimal_centroids(tmp_path: Path) -> None:
    directory = tmp_path / "raw/map"
    write_tiny_wells(directory)
    write_tiny_wells(directory)
    assert geographic_map(directory) == (
        b"well_id,horizontal_avg_X,horizontal_avg_Y\n"
        b"aaaaaaaa,3.666667,3.500000\n"
        b"bbbbbbbb,7.333333,7.666667\n"
    )


def test_collect_every_field_and_one_ulp_including_float64() -> None:
    fp32 = torch.tensor([1.0, -2.0, 0.0])
    fp64 = torch.tensor([1.0, 2.0], dtype=torch.float64)
    expected = {"fp32": fp32, "fp64": fp64, "missing": 3, "shape": torch.zeros(2, 3)}
    actual = {
        "fp32": torch.nextafter(fp32, torch.tensor(float("inf"))),
        "fp64": torch.nextafter(fp64, torch.tensor(float("inf"))),
        "extra": 4,
        "shape": torch.zeros(3, 2),
    }
    report = mismatches(
        numerical_tensors(expected),
        numerical_tensors(actual),
        ulps=True,
    )
    assert set(report) == {
        "missing missing",
        "unexpected extra",
        "fp32: 3/3 differ; max_ulp=1",
        "fp64: 2/2 differ; max_ulp=1",
        "shape: torch.float32[3, 2] vs torch.float32[2, 3]",
    }


def test_compare_bits_retains_nan_payload_and_signed_zero() -> None:
    expected = torch.tensor([0, -2_147_483_648, 2_143_289_345], dtype=torch.int32)
    actual = expected.clone()
    actual[0] = -2_147_483_648
    actual[2] += 1
    report = mismatches(
        numerical_tensors({"value": expected.view(torch.float32)}),
        numerical_tensors({"value": actual.view(torch.float32)}),
        ulps=True,
    )
    assert len(report) == 1
    assert report[0] == "value: 2/3 differ; max_ulp=nan"
    assert (
        mismatches(
            numerical_tensors({"value": expected.view(torch.float32)}),
            numerical_tensors({"value": expected.view(torch.float32).clone()}),
            ulps=True,
        )
        == []
    )


def test_records_copy_every_element_and_survive_weights_only_load(
    tmp_path: Path,
) -> None:
    value = torch.arange(30, dtype=torch.float64).reshape(2, 3, 5)
    record = freeze_record({"nested": [{"full": value}], "empty": (), "none": None})
    value.add_(100)
    saved = record["nested/0/full"]
    assert isinstance(saved, torch.Tensor)
    assert torch.equal(saved, value - 100)
    path = tmp_path / "record.pt"
    torch.save(record, path)
    assert (
        mismatches(
            numerical_tensors(record),
            numerical_tensors(
                cast("dict[str, object]", torch.load(path, weights_only=True)),
            ),
            ulps=True,
        )
        == []
    )
    assert record["empty"] == "tuple:0"
    assert record["none"] is None


def test_records_preserve_numpy_precision_scalars_and_empty_mappings() -> None:
    record = freeze_record(
        {
            "array": np.asarray([1, 2], dtype=np.float64),
            "scalar": np.int64(7),
            "scalar_float": np.float32(0.5),
            "map": {},
        },
    )
    array = record["array"]
    assert isinstance(array, torch.Tensor)
    assert array.dtype is torch.float64
    assert record["scalar"] == 7
    scalar_float = record["scalar_float"]
    assert isinstance(scalar_float, torch.Tensor)
    assert scalar_float.dtype is torch.float32
    assert record["map"] == "dict:0"
    with pytest.raises(
        TypeError,
        match=r"^Unsupported numerical trace value at : <class 'object'>\.$",
    ):
        freeze_record(object())


def test_record_paths_strip_only_the_leading_separator() -> None:
    assert freeze_record([5]) == {"@sequence": "list:1", "0": 5}
    assert freeze_record({"Xs": [5], "Xa": 1}) == {
        "Xs/@sequence": "list:1",
        "Xs/0": 5,
        "Xa": 1,
    }


def test_scalar_types_float_bits_and_nonfloating_tensor_differences() -> None:
    report = mismatches(
        numerical_tensors(
            {
                "scalar": 1,
                "zero": -0.0,
                "dtype": torch.zeros(2),
                "int": torch.tensor([3, 4]),
            },
        ),
        numerical_tensors(
            {
                "scalar": 1.0,
                "zero": 0.0,
                "dtype": torch.zeros(2, dtype=torch.float64),
                "int": torch.tensor([3, 5]),
            },
        ),
        ulps=True,
    )
    assert len(report) == 4
    assert (
        mismatches(numerical_tensors({"x": 3}), numerical_tensors({"x": 3}), ulps=True)
        == []
    )


def test_complete_native_record_retains_every_tensor_scalar_and_container() -> None:
    vector = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    values = numerical_tensors(
        {
            "value": vector,
            "rate": 0.000_000_000_000_000_123,
            "empty": {},
            "unset": None,
            "enabled": True,
            "count": 7,
            "name": "native",
        },
    )
    assert torch.equal(values["value"], vector)
    assert values["value"].data_ptr() != vector.data_ptr()
    assert values["rate"].dtype == torch.float64
    assert values["rate"].item() == 0.000_000_000_000_000_123
    assert values["empty/@str"].tolist() == list(b"dict:0")
    assert values["unset/@none"].numel() == 0
    assert values["enabled"].dtype == torch.bool
    assert values["enabled"].item() is True
    assert values["count"].dtype == torch.int64
    assert values["count"].item() == 7
    assert values["name/@str"].tolist() == list(b"native")


@pytest.fixture(
    scope="module",
    params=[
        pytest.param("0719_V1", id="0719_V1"),
        pytest.param("0803_V2", id="0803_V2"),
        pytest.param("0801_V2", id="0801_V2"),
    ],
)
def owned_record_expected(
    request: pytest.FixtureRequest,
) -> tuple[str, dict[str, torch.Tensor]]:
    name = cast("str", request.param)
    recipe = _family_recipe(name)
    recipe.max_epochs = 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return name, capture_training(recipe=recipe)


def test_owned_record_ignores_constructor_sampler_changes(
    owned_record_expected: tuple[str, dict[str, torch.Tensor]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name, expected = owned_record_expected
    recipe = _family_recipe(name)
    recipe.max_epochs = 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)

        def different_sampler(
            tensor: torch.Tensor,
            *args: object,
            **kwargs: object,
        ) -> torch.Tensor:
            del args, kwargs
            with torch.no_grad():
                torch.rand(17)
                return tensor.uniform_(-0.1, 0.1)

        monkeypatch.setattr(torch.Tensor, "erfinv_", different_sampler)
        actual = capture_training(recipe=recipe)
    assert not mismatches(expected, actual)


def test_nexus_family_training_golden(regenerate_b4b: bool) -> None:
    with host_agnostic_numerics():
        record = capture_training(recipe=_family_recipe("0803_V2"))
    assert_tensor_golden(
        _CWD / "testdata" / "train_step.pt",
        record,
        regenerate=regenerate_b4b,
    )


@pytest.mark.parametrize(
    "name",
    ["0719_V1", "0724_V1", "0729_V3", "0801_V1", "0801_V2"],
)
def test_each_family_trains_like_the_nexus_except_for_dropout(name: str) -> None:
    """Every other setting a three-update replay reads matches the nexus family's.

    Early stopping is excluded: no family may stop inside three epochs.
    """
    nexus, other = _family_recipe("0803_V2"), _family_recipe(name)
    assert isinstance(nexus.step.model, SequenceModel.Config)
    assert isinstance(other.step.model, SequenceModel.Config)
    nexus.step.model.dropout = other.step.model.dropout
    nexus, other = nexus.finalized(), other.finalized()
    for recipe in (nexus, other):
        assert isinstance(recipe.early_stopping, EarlyStopping.Config)
        assert recipe.early_stopping.min_epochs > recipe.max_epochs
        recipe.early_stopping = None
    assert repr(nexus) == repr(other)


def _family_recipe(name: str) -> WellboreFoldLoop.Config:
    family = {
        "0719_V1": family_0719_v1,
        "0724_V1": family_0724_v1,
        "0729_V3": family_0729_v3,
        "0801_V1": family_0801_v1,
        "0801_V2": family_0801_v2,
        "0803_V2": family_0803_v2,
    }[name]()
    recipe = tiny_recipe(family)
    model = recipe.step.model
    assert isinstance(model, SequenceModel.Config)
    model.channels_hidden = 5
    model.reference_columns = 6
    model.unet.channels_hidden = (5,)
    model.unet.backbone.network.blocks_per_stage = (1,)
    model.unet.up_blocks = []
    dataset = recipe.dataset
    assert isinstance(dataset, BatchedFoldData.Config)
    dataset.batches = _small_training_batches
    metric = recipe.metrics_eval[""]
    assert isinstance(metric, PooledRMSE.Config)
    metric.expansion.prefix_rows = 2
    metric.expansion.target_rows = 6
    metric.expansion.downsample = 2
    recipe.phase_timer = PhaseTimer.Config(heartbeat_interval_sec=0)
    return recipe


def _small_training_batches() -> list[dict[str, object]]:
    target = (torch.arange(2 * 4).reshape(2, 4) % 7).float() / 11
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[:, :2] = False
    probability = (torch.arange(2 * 4 * 6).reshape(2, 4, 6) % 13 + 1).float()
    probability.div_(probability.sum(-1, keepdim=True))
    return [
        {
            "media": (torch.arange(2 * 3 * 4 * 6).reshape(2, 3, 4, 6) % 17).float()
            / 19,
            "typewell_aux": torch.zeros(
                2,
                2,
                6,
            ),  # ImageFeatures stacks value and mask.
            "z_rel": target / 3,
            "bin_count": torch.full((2, 4), 2.0),
            "label": target,
            "typewell_target_probs": probability,
            "aux_targets": {
                "GR_penalty_error": probability,
                "unet_GR_RMSE": target.abs(),
                "unet_GR_RMSE_mask": mask,
                "gr_corr_weight_gr": target,
                "gr_corr_weight_mask": mask,
            },
            "target_mask": mask,
            "row_mask": torch.ones(2, 4),
            "meta": [
                {
                    "well_id": f"golden{index}",
                    "suffix_len": 6,
                    "submit_indices": np.arange(6),
                    "suffix_z": np.linspace(0, 1, 6, dtype=np.float32),
                    "tvt0": 100.0 + index,
                    "TVT": np.linspace(99, 103, 6, dtype=np.float32),
                }
                for index in range(2)
            ],
        },
    ]


def test_pinned_dropout_draws_at_each_decoder_site_and_never_in_evaluation() -> None:
    model = tiny_model_config(dropout=0.05).make()
    media = tiny_batches()[0]["media"]
    assert isinstance(media, torch.Tensor)
    pins = EvalIdentityDropout(model)
    with pins:
        model(media)
    blocks = [f"up_blocks.{index}.block" for index in range(3)]
    assert pins.sites == [
        f"unet.{block}.{part}"
        for block in ("stem", *blocks, "full_up_block.block", "out")
        for part in ("conv1.drop", "drop")
    ] + ["unet_gr_rmse_head.3"]
    model.eval()
    with torch.inference_mode():
        expected, _ = model(media)
        with pins:
            actual, _ = model(media)
    assert pins.calls == 13
    assert torch.equal(actual, expected)


def test_lowest_random_pin_preserves_scaling_gradients_and_call_order() -> None:
    value = torch.ones(2, 3, 4, 5, requires_grad=True)
    pins = PinnedDropout(torch.nn.Identity())
    with pins:
        actual = torch.nn.functional.dropout2d(value, p=0.8, training=True)
        second = torch.nn.functional.dropout2d(value, p=0.8, training=True)
        actual.sum().backward()
    expected = (
        torch.tensor([[1, 1, 1], [1, 0, 0]], dtype=torch.float32)[
            ...,
            None,
            None,
        ].expand_as(value)
        * 5
    )
    assert torch.equal(actual, expected)
    assert value.grad is not None
    assert torch.equal(value.grad, expected)
    assert torch.equal(second, torch.zeros_like(second))
    assert pins.calls == 2
    assert pins.sites == ["functional", "functional"]
    with pins, pytest.raises(ValueError, match=r"aten\.rand"):
        torch.rand(2, 3)


@pytest.mark.parametrize("make", [tiny_batches, probe_batches])
def test_batches_fill_the_whole_schema_with_matching_shapes(
    make: Callable[[], list[dict[str, object]]],
) -> None:
    for values in make():
        assert values.keys() == Batch.__annotations__.keys()
        batch = cast("Batch", values)
        rows = batch["label"].shape
        assert len(batch["meta"]) == len(batch["media"]) == rows[0]
        assert len(batch["typewell_aux"]) == rows[0]
        for name in ("z_rel", "bin_count", "target_mask", "row_mask"):
            assert batch[name].shape == rows, name
        probabilities = batch["typewell_target_probs"]
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(rows))
        assert (probabilities > 0).all()
        assert batch["aux_targets"]["GR_penalty_error"].shape == probabilities.shape


@pytest.mark.parametrize("make", [tiny_batches, probe_batches])
def test_batch_metadata_describes_every_suffix_row(
    make: Callable[[], list[dict[str, object]]],
) -> None:
    for values in make():
        for meta in cast("Batch", values)["meta"]:
            rows = (meta["suffix_len"],)
            assert np.asarray(meta["submit_indices"]).shape == rows
            for name in ("suffix_z", "TVT"):
                column = np.asarray(meta[name])
                assert (column.shape, column.dtype) == (rows, np.float32), name


def test_tiny_batches_hide_the_prefix_bins() -> None:
    batch = cast("Batch", tiny_batches()[0])
    expected = torch.arange(16) >= 2
    assert torch.equal(batch["target_mask"], expected.expand(2, -1))


def test_probe_metric_scores_the_probe_labels_as_perfect() -> None:
    metric = probe_recipe().finalized().metrics_eval[""].make()
    for values in probe_batches():
        batch = cast("Batch", values)
        metric.update(batch["label"], **values)
    assert metric.compute() == {"rmse": 0.0}


def test_probe_retains_unequal_complete_samples_and_all_loss_inputs() -> None:
    batches = [cast("Batch", value) for value in probe_batches()]
    assert [len(batch["meta"]) for batch in batches] == [3, 3, 2]
    for batch in batches:
        count = len(batch["meta"])
        assert batch["media"].shape == (count, 2)
        assert batch["label"].shape == (count, 4)
        assert batch["typewell_target_probs"].shape == (count, 4, 6)
        assert batch["aux_targets"]["GR_penalty_error"].shape == (count, 4, 6)
        assert batch["target_mask"].dtype is torch.bool


def test_probe_makes_fresh_runtime_objects_from_named_constructors() -> None:
    config = probe_recipe()
    assert isinstance(config.dataset, BatchedFoldData.Config)
    first, second = config.dataset.make(), config.dataset.make()
    assert first.train is not second.train
    assert first.validation is not None
    assert len(first.train) == len(first.validation) == 3
    config.dataset.has_validation = False
    assert config.dataset.make().validation is None
    assert first.train_dataloader() is first.train
    assert first.eval_dataloader() is first.validation
    assert first.state_dict() == {"timer_epoch": {"global_count": 0, "global_sec": 0.0}}


def test_probe_step_runs_eager_without_inductor() -> None:
    step = probe_recipe().step.make()
    assert step._compile_fn is None


def test_probe_model_traces_and_places_its_forward() -> None:
    config = ProbeModel.Config()
    value = torch.randn(3, 2, requires_grad=True)
    module = config.make()
    assert cost(config, value).params == sum(p.numel() for p in module.parameters())


def test_probe_model_maps_each_sample_to_four_depths_and_six_logits() -> None:
    model = ProbeModel.Config().make()
    depths, extra = model(torch.zeros(3, 2))
    assert depths.shape == (3, 4)
    assert extra["alignment_logits"].shape == (3, 4, 6)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
