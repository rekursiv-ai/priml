"""The corpus preparer builds exactly what the experiment declares."""

from __future__ import annotations

from dataclasses import field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Final, TypedDict, override
from unittest.mock import Mock

import hashlib
import shutil

from configgle import Fig, Makeable
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional
from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.speedrundit.corpus import (
    CODEC_TABLE,
    RECEIPT,
    CorpusMismatchError,
    save_stored,
)
from priml.baselines.speedrundit.data import PairedImageLatentDataset
from priml.baselines.speedrundit.latent_codec import (
    FloatCodec,
    LatentCodec,
    ScalarTableCodec,
)
from priml.baselines.speedrundit.scripts import prepare_data
from priml.model.ae.distribution import PointMass
from priml.model.ae.invae import INVAE
from priml.model.ae.invae_test import tiny
from priml.model.ae.latent_norm import LatentNormalizer, ScaleLatents


_CWD: Final[Path] = Path(__file__).resolve().parent
_SIZE: Final = 16
"""Crop side the fake autoencoder asks for; square because center_crop cuts squares."""

_GRID: Final = (2, 3)
"""The fake latent's height and width."""


def test_prepared_corpus_loads_back_as_the_encoder_wrote_it(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=3)
    config = _source(tmp_path)
    assert prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2) == 3
    dataset = config.make()
    assert len(dataset) == 3
    sample = dataset[1]
    expected = _MeanAutoencoder.Config().make().encode(sample["image"][None]).mode()[0]
    assert torch.equal(sample["latent"], expected)


def test_center_crop_box_downsamples_before_center_crop() -> None:
    image = _gradient((12, 8))

    cropped = prepare_data.center_crop(image, size=4)
    expected = image.resize((6, 4), Image.Resampling.BOX).crop((1, 0, 5, 4))

    assert cropped.size == (4, 4)
    assert cropped.tobytes() == expected.tobytes()


def test_center_crop_resizes_short_axis_and_centers_both_axes() -> None:
    image = Image.new("RGB", (7, 5))
    for x in range(image.width):
        for y in range(image.height):
            image.putpixel((x, y), (x * 30, y * 40, 0))

    cropped = prepare_data.center_crop(image, size=4)
    expected = image.resize((6, 4), Image.Resampling.BICUBIC).crop((1, 0, 5, 4))

    assert cropped.size == (4, 4)
    assert cropped.tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    ("source_size", "resized_size", "crop_box"),
    [
        ((14, 8), (7, 4), (1, 0, 5, 4)),
        ((8, 14), (4, 7), (0, 1, 4, 5)),
        ((8, 16), (4, 8), (0, 2, 4, 6)),
    ],
)
def test_center_crop_floors_odd_center_offsets(
    source_size: tuple[int, int],
    resized_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
) -> None:
    image = _gradient(source_size)
    resized = image.resize(resized_size, Image.Resampling.BOX)
    expected = resized.crop(crop_box)

    assert prepare_data.center_crop(image, size=4).tobytes() == expected.tobytes()


def test_images_are_center_cropped_to_the_autoencoder_size(tmp_path: Path) -> None:
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=_imagenet(tmp_path, count=1), device="cpu")
    with Image.open(Path(config.working_dir) / "images/00000/img00000000.png") as image:
        assert image.size == (_SIZE, _SIZE)


def test_a_grayscale_image_is_read_as_rgb_new_or_stored(tmp_path: Path) -> None:
    gray = Image.new("L", (_SIZE, _SIZE), 90)
    gray.save(tmp_path / "gray.png")
    record = prepare_data.Record(
        source=str(tmp_path / "gray.png"),
        label=0,
        stem="00000000",
    )
    stored = tmp_path / "stored" / "images" / "00000" / "img00000000.png"
    stored.parent.mkdir(parents=True)
    gray.save(stored)
    for root in (tmp_path / "new", tmp_path / "stored"):
        [(_, images)] = prepare_data.batches([record], root, size=_SIZE, batch_size=2)
        # ``batches`` yields the one record as a batch of one square RGB image.
        assert torch.equal(images, torch.full((1, 3, _SIZE, _SIZE), 90).byte())


def test_a_rerun_keeps_what_is_already_encoded(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    encoding = from_plain(_receipt(config)["details"], dict[str, object])["encoding"]
    assert from_plain(encoding, dict[str, object])["newly_encoded"] == 0


def test_a_second_corpus_reuses_the_shared_images(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    prepare_data.prepare(_source(tmp_path), imagenet=raw, device="cpu")
    image = tmp_path / "corpus/images/00000/img00000001.png"
    before = image.stat().st_mtime_ns
    other = _source(tmp_path, latent_subdir="other")
    prepare_data.prepare(other, imagenet=raw, device="cpu")
    assert image.stat().st_mtime_ns == before
    assert len(other.make()) == 2


def test_receipt_details_state_how_the_corpus_was_made(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=3)
    config = _source(tmp_path, seed=11)
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2, limit=2)
    assert _receipt(config)["details"] == {
        "provenance": "encoded",
        "preparation": {"seed": 11, "batch_size": 2},
        "fit": None,
        "images": {
            "source": str(raw.resolve()),
            "split": "train",
            "selected": 2,
            "resolution": _SIZE,
            "crop": "adm_center_crop",
        },
        "encoding": {"device": "cpu", "torch": torch.__version__, "newly_encoded": 2},
        "error": {"mse": 0.0, "max_abs": 0.0, "saturated_fraction": 0.0},
    }


def test_receipt_error_pools_every_stored_latent(tmp_path: Path) -> None:
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=1))
    raw = _imagenet(tmp_path, count=3)
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2)
    dataset = config.make()
    samples = [dataset[index] for index in range(3)]
    encoded = _MeanAutoencoder.Config().make()(
        torch.stack([s["image"] for s in samples]),
    )
    error = (torch.stack([s["latent"] for s in samples]) - encoded).double()
    assert _receipt(config)["details"]["error"] == pytest.approx(
        {
            "mse": float(error.square().mean()),
            "max_abs": float(error.abs().max()),
            "saturated_fraction": float((error != 0).double().mean()),
        },
    )


def test_receipt_records_the_producers_and_error(tmp_path: Path) -> None:
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=_imagenet(tmp_path, count=2), device="cpu")
    receipt = _receipt(config)
    identity = from_plain(receipt["identity"], dict[str, object])
    autoencoder = from_plain(identity["autoencoder"], dict[str, object])
    assert autoencoder["latent_shape"] == [4, *_GRID]
    error = from_plain(
        from_plain(receipt["details"], dict[str, object])["error"],
        dict[str, object],
    )
    assert error["mse"] == 0.0


def test_fitted_codec_writes_its_table_before_the_latents(tmp_path: Path) -> None:
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=2))
    prepare_data.prepare(config, imagenet=_imagenet(tmp_path, count=3), device="cpu")
    assert (Path(config.working_dir) / "vae-in" / CODEC_TABLE).is_file()
    latent = config.make()[0]["latent"]
    assert latent.dtype == torch.float32


def test_a_table_left_without_a_receipt_is_refitted_for_its_new_producer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=2))
    config.autoencoder = tiny()
    raw = _imagenet(tmp_path, count=3)
    with monkeypatch.context() as scoped:
        scoped.setattr(prepare_data, "write_receipt", _interrupted)
        with pytest.raises(OSError, match="interrupted"):
            prepare_data.prepare(config, imagenet=raw, device="cpu")
    table = Path(config.working_dir) / config.latent_subdir / CODEC_TABLE
    orphan = table.read_bytes()
    config.sample = False
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    assert table.read_bytes() != orphan
    assert len(config.make()) == 3


def _interrupted(*args: object, **kwargs: object) -> None:
    del args, kwargs
    raise OSError("interrupted")


@pytest.mark.parametrize(
    "codec",
    [FloatCodec.Config(), ScalarTableCodec.Config(num_fit_images=2)],
    ids=["float", "fitted"],
)
def test_an_interrupted_preparation_never_loads_as_a_finished_corpus(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: Makeable[LatentCodec],
) -> None:
    raw = _imagenet(tmp_path, count=6)
    config = _source(tmp_path, codec=codec)
    prepare_data.prepare(config, imagenet=raw, device="cpu", limit=2)
    saves: list[Path] = []
    with monkeypatch.context() as scoped:
        scoped.setattr(prepare_data, "save_stored", partial(_save_twice, saves=saves))
        with pytest.raises(OSError, match="interrupted"):
            prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2)
    with pytest.raises(CorpusMismatchError, match="unfinished"):
        config.make()
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2)
    assert len(config.make()) == 6


def _save_twice(path: Path, stored: Tensor, *, saves: list[Path]) -> None:
    if len(saves) == 2:
        raise OSError("interrupted")
    saves.append(path)
    save_stored(path, stored=stored)


def test_latents_without_a_receipt_are_refused(tmp_path: Path) -> None:
    config = _source(tmp_path)
    latent = Path(config.working_dir) / config.latent_subdir / "00000/x.npy"
    latent.parent.mkdir(parents=True)
    save_stored(latent, stored=torch.zeros(1))
    with pytest.raises(CorpusMismatchError, match="no receipt"):
        prepare_data.prepare(
            config,
            imagenet=_imagenet(tmp_path, count=1),
            device="cpu",
        )


@pytest.mark.parametrize("limits", [{"batch_size": 0}, {"limit": 0}])
def test_preparation_needs_positive_batch_size_and_limit(
    tmp_path: Path,
    limits: dict[str, int],
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        prepare_data.prepare(
            _source(tmp_path),
            imagenet=tmp_path,
            device="cpu",
            **limits,
        )


def test_a_limited_run_fits_the_table_on_the_whole_source(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=4)
    codec = ScalarTableCodec.Config(num_fit_images=4)
    limited = _source(tmp_path / "limited", codec=codec)
    full = _source(tmp_path / "full", codec=codec.copy_tree())
    prepare_data.prepare(limited, imagenet=raw, device="cpu", limit=1)
    prepare_data.prepare(full, imagenet=raw, device="cpu")
    tables = [
        (Path(c.working_dir) / c.latent_subdir / CODEC_TABLE).read_bytes()
        for c in (limited, full)
    ]
    assert tables[0] == tables[1]


def test_a_rerun_keeps_the_fit_and_error_records(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=3)
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=2))
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    first = _receipt(config)["details"]
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    second = _receipt(config)["details"]
    chosen = ",".join(map(str, prepare_data.fit_sample_indices(3, num_images=2)))
    assert first["fit"] == {
        "num_images": 2,
        "indices_sha256": hashlib.sha256(chosen.encode()).hexdigest(),
    }
    assert (second["fit"], second["error"]) == (first["fit"], first["error"])


def test_fitting_and_encoding_run_on_the_named_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    autoencoder = _RecordingAutoencoder()
    monkeypatch.setattr(_MeanAutoencoder.Config, "make", Mock(return_value=autoencoder))
    prepare_data.prepare(
        _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=1)),
        imagenet=_imagenet(tmp_path, count=2),
        device="meta",
    )
    assert autoencoder.devices["encode"] == {"meta"}


def test_the_fit_and_each_window_draw_from_the_seed_and_their_first_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    autoencoder = _RecordingAutoencoder()
    monkeypatch.setattr(_MeanAutoencoder.Config, "make", Mock(return_value=autoencoder))
    prepare_data.prepare(
        _source(tmp_path, seed=7, codec=ScalarTableCodec.Config(num_fit_images=1)),
        imagenet=_imagenet(tmp_path, count=3),
        device="cpu",
        batch_size=2,
    )
    assert autoencoder.seeds == [7, 7 + 0, 7 + 2]


def test_a_corpus_seed_draws_the_autoencoder_s_random_weights(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=1)
    first = _source(tmp_path / "first", seed=1, sample=False)
    second = _source(tmp_path / "second", seed=2, sample=False)
    first.autoencoder = tiny()
    second.autoencoder = first.autoencoder.copy_tree()
    for config in (first, second):
        prepare_data.prepare(config, imagenet=raw, device="cpu")
    assert not torch.equal(first.make()[0]["latent"], second.make()[0]["latent"])


def test_a_sampled_corpus_stores_draws_and_not_modes(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=1)
    drawn, mode = _source(tmp_path / "drawn"), _source(tmp_path / "mode", sample=False)
    drawn.autoencoder = tiny()
    mode.autoencoder = drawn.autoencoder.copy_tree()
    for config in (drawn, mode):
        prepare_data.prepare(config, imagenet=raw, device="cpu")
    assert not torch.equal(drawn.make()[0]["latent"], mode.make()[0]["latent"])


def test_latents_of_the_wrong_shape_are_refused_before_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_MeanAutoencoder, "encode", _three_channel_encode)
    config = _source(tmp_path)
    with pytest.raises(ValueError, match="declares"):
        prepare_data.prepare(
            config,
            imagenet=_imagenet(tmp_path, count=1),
            device="cpu",
        )
    assert not any((Path(config.working_dir) / config.latent_subdir).rglob("*.npy"))


def _three_channel_encode(model: nn.Module, images: Tensor) -> PointMass:
    del model
    return PointMass(torch.zeros(images.shape[0], 3, *_GRID))


def test_fit_sample_is_distinct_sorted_and_in_range() -> None:
    chosen = prepare_data.fit_sample_indices(1_000, num_images=37)
    assert len(chosen) == 37
    assert chosen == sorted(set(chosen))
    assert chosen[0] >= 0
    assert chosen[-1] < 1_000
    assert prepare_data.fit_sample_indices(1_000, num_images=37) == chosen


def test_fit_sample_takes_every_image_of_a_small_corpus() -> None:
    assert prepare_data.fit_sample_indices(5, num_images=37) == [0, 1, 2, 3, 4]


def test_fit_sample_reaches_across_the_synset_sorted_order() -> None:
    """Images arrive grouped by class; a prefix would fit on the first classes only."""
    chosen = prepare_data.fit_sample_indices(1_000, num_images=10)
    assert chosen[-1] >= 500


def test_receipt_only_admits_an_existing_reg_corpus(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    (Path(config.working_dir) / "vae-in" / RECEIPT).unlink()
    assert prepare_data.record_receipt(config) == 2
    assert len(config.make()) == 2


def test_receipt_only_pins_a_fitted_table_and_marks_the_corpus_unverified(
    tmp_path: Path,
) -> None:
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=2))
    prepare_data.prepare(config, imagenet=_imagenet(tmp_path, count=3), device="cpu")
    latent_dir = Path(config.working_dir) / config.latent_subdir
    (latent_dir / RECEIPT).unlink()
    assert prepare_data.record_receipt(config) == 3
    receipt = _receipt(config)
    assert receipt["details"] == {"provenance": "imported, unverified", "latents": 3}
    identity = from_plain(receipt["identity"], dict[str, dict[str, object]])
    table = (latent_dir / CODEC_TABLE).read_bytes()
    assert identity["codec"]["table_sha256"] == hashlib.sha256(table).hexdigest()
    assert prepare_data.record_receipt(config) == 3


def test_rerun_refuses_to_relabel_another_producers_bytes(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    receipt = Path(config.working_dir) / config.latent_subdir / RECEIPT
    before = receipt.read_bytes()
    config.codec = FloatCodec.Config(dtype=torch.float16)
    with pytest.raises(CorpusMismatchError):
        prepare_data.prepare(config, imagenet=raw, device="cpu")
    assert receipt.read_bytes() == before


def test_receipt_only_never_replaces_a_receipt(tmp_path: Path) -> None:
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=_imagenet(tmp_path, count=2), device="cpu")
    receipt = Path(config.working_dir) / config.latent_subdir / RECEIPT
    before = receipt.read_bytes()
    config.codec = FloatCodec.Config(dtype=torch.float16)
    with pytest.raises(CorpusMismatchError):
        prepare_data.record_receipt(config)
    assert receipt.read_bytes() == before


def test_rerun_refuses_changed_encoding_seed(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    config.autoencoder = tiny()
    config.seed = 1
    prepare_data.prepare(config, imagenet=raw, device="cpu", limit=1)
    config.seed = 2
    with pytest.raises(CorpusMismatchError, match=r"other settings:\n  seed"):
        prepare_data.prepare(config, imagenet=raw, device="cpu")


def test_resume_ignores_device_and_an_unseeded_batch_size(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=3)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2, limit=1)
    prepare_data.prepare(config, imagenet=raw, device="cpu:0", batch_size=3)
    assert len(config.make()) == 3


def test_shared_images_refuse_a_different_source(tmp_path: Path) -> None:
    first, second = (
        _imagenet(tmp_path / "first", count=2),
        _imagenet(tmp_path / "second", count=3),
    )
    prepare_data.prepare(_source(tmp_path), imagenet=first, device="cpu")
    other = _source(tmp_path, latent_subdir="other")
    with pytest.raises(CorpusMismatchError, match="records_sha256"):
        prepare_data.prepare(other, imagenet=second, device="cpu")


def test_shared_images_accept_the_same_source_at_another_path(tmp_path: Path) -> None:
    first = _imagenet(tmp_path / "first", count=2)
    second = Path(shutil.copytree(first, tmp_path / "second"))
    prepare_data.prepare(_source(tmp_path), imagenet=first, device="cpu")
    other = _source(tmp_path, latent_subdir="other")
    assert prepare_data.prepare(other, imagenet=second, device="cpu") == 2


def test_an_image_source_is_named_by_its_catalog_and_crop(tmp_path: Path) -> None:
    """``source.json`` persists this, so a change orphans every existing corpus."""
    listed = [
        prepare_data.Record(source=str(tmp_path / name), label=label, stem="unused")
        for name, label in (("train/a/1.JPEG", 3), ("train/b/2.JPEG", 5))
    ]
    identity = prepare_data.image_source_identity(tmp_path, listed, size=_SIZE)
    assert identity == {
        "records_sha256": hashlib.sha256(
            b"train/a/1.JPEG:3\ntrain/b/2.JPEG:5",
        ).hexdigest(),
        "resolution": _SIZE,
        "crop": "adm_center_crop",
    }


def test_a_corpus_root_not_made_yet_is_bound_to_its_source(tmp_path: Path) -> None:
    root = tmp_path / "corpora" / "new"
    prepare_data.ensure_image_source(root, identity={"resolution": 4})
    prepare_data.ensure_image_source(root, identity={"resolution": 4})
    with pytest.raises(CorpusMismatchError, match="resolution"):
        prepare_data.ensure_image_source(root, identity={"resolution": 5})


def test_crops_that_record_no_source_are_refused_until_adopted(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    (Path(config.working_dir) / "images" / prepare_data.IMAGE_SOURCE).unlink()
    other = _source(tmp_path, latent_subdir="other")
    with pytest.raises(CorpusMismatchError, match="record no source"):
        prepare_data.prepare(other, imagenet=raw, device="cpu")
    assert prepare_data.record_receipt(config, imagenet=raw) == 2
    assert prepare_data.prepare(other, imagenet=raw, device="cpu") == 2


def test_lower_limit_preserves_labels_for_existing_latents(tmp_path: Path) -> None:
    raw = _imagenet(tmp_path, count=3)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu")
    prepare_data.prepare(config, imagenet=raw, device="cpu", limit=2)
    assert len(config.make()) == 3


def test_non_finite_encoder_output_is_refused_before_coding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_MeanAutoencoder, "encode", _non_finite_encode)
    config = _source(tmp_path, codec=ScalarTableCodec.Config(num_fit_images=1))
    with pytest.raises(ValueError, match="non-finite"):
        prepare_data.prepare(
            config,
            imagenet=_imagenet(tmp_path, count=1),
            device="cpu",
        )
    assert not (Path(config.working_dir) / config.latent_subdir / CODEC_TABLE).exists()


def _non_finite_encode(model: nn.Module, images: Tensor) -> PointMass:
    del model
    return PointMass(torch.full((images.shape[0], 4, *_GRID), float("nan")))


def test_seeded_posterior_is_stable_after_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A limit inside a window still encodes the whole window, as a full run does.

    At 4px the latent has 8 values, below the size where torch's CPU normal
    sampler draws a batch's first rows identically to a smaller batch.
    """
    raw = _imagenet(tmp_path, count=3)
    full, resumed = _source(tmp_path / "full"), _source(tmp_path / "resumed")
    full.autoencoder = tiny()
    full.autoencoder.image_size = 4
    resumed.autoencoder = full.autoencoder.copy_tree()
    full.seed = resumed.seed = 7
    autoencoder_config = INVAE.Config
    make = autoencoder_config.make
    autoencoders: dict[int, INVAE] = {}

    def make_once(config: INVAE.Config) -> INVAE:
        key = id(config)
        if key not in autoencoders:
            autoencoders[key] = make(config)
        return autoencoders[key]

    monkeypatch.setattr(autoencoder_config, "make", make_once)
    prepare_data.prepare(full, imagenet=raw, device="cpu", batch_size=2)
    prepare_data.prepare(resumed, imagenet=raw, device="cpu", batch_size=2, limit=1)
    prepare_data.prepare(resumed, imagenet=raw, device="cpu", batch_size=2)
    for index in range(3):
        assert torch.equal(
            full.make()[index]["latent"],
            resumed.make()[index]["latent"],
        )


def test_an_unseeded_resume_encodes_with_the_same_random_weights(
    tmp_path: Path,
) -> None:
    """The mode is deterministic, so only the weights can differ."""
    raw = _imagenet(tmp_path, count=2)
    full, resumed = _source(tmp_path / "full"), _source(tmp_path / "resumed")
    full.autoencoder = tiny()
    full.sample = resumed.sample = False
    resumed.autoencoder = full.autoencoder.copy_tree()
    prepare_data.prepare(full, imagenet=raw, device="cpu", batch_size=1)
    prepare_data.prepare(resumed, imagenet=raw, device="cpu", batch_size=1, limit=1)
    torch.rand(1)
    prepare_data.prepare(resumed, imagenet=raw, device="cpu", batch_size=1)
    assert torch.equal(full.make()[1]["latent"], resumed.make()[1]["latent"])


def test_resume_keeps_latents_already_saved_in_a_reencoded_window(
    tmp_path: Path,
) -> None:
    """Every save renames a new file into place, so a rewrite changes the inode."""
    raw = _imagenet(tmp_path, count=2)
    config = _source(tmp_path)
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2, limit=1)
    latent = Path(config.working_dir) / config.latent_subdir / "00000"
    before = (latent / "img-latents-00000000.npy").stat().st_ino
    prepare_data.prepare(config, imagenet=raw, device="cpu", batch_size=2)
    assert (latent / "img-latents-00000000.npy").stat().st_ino == before
    assert (latent / "img-latents-00000001.npy").is_file()


def test_dataset_config_is_the_experiments_resolved_corpus() -> None:
    config = prepare_data.dataset_config("exp000")
    assert Path(config.working_dir) == Path("/opt/scratch/datasets/speedrundit")
    assert config.latent_subdir == "vae-in"


def test_main_requires_a_source_unless_recording_a_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("sys.argv", ["prepare_data", "--experiment", "exp000"])
    with pytest.raises(SystemExit):
        prepare_data.main()


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], {"device": "cuda", "batch_size": 64, "limit": None}),
        (
            ["--device", "cpu", "--batch-size", "3", "--limit", "2"],
            {"device": "cpu", "batch_size": 3, "limit": 2},
        ),
    ],
    ids=["defaults", "given"],
)
def test_main_hands_the_experiment_corpus_to_the_preparer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    flags: list[str],
    expected: dict[str, object],
) -> None:
    called: list[tuple[PairedImageLatentDataset.Config, Path, dict[str, object]]] = []

    def fake(
        config: PairedImageLatentDataset.Config,
        imagenet: Path,
        **options: object,
    ) -> int:
        called.append((config, imagenet, options))
        return 0

    raw = tmp_path / "raw"
    for synset in _two_synsets(monkeypatch):
        (raw / "train" / synset).mkdir(parents=True)
    monkeypatch.setattr(prepare_data, "prepare", fake)
    monkeypatch.setattr(
        "sys.argv",
        [
            *("prepare_data", "--source", str(raw), "--directory", str(tmp_path / "c")),
            *flags,
        ],
    )
    assert prepare_data.main() == 0
    config, source, options = called[0]
    assert source == raw
    assert Path(config.working_dir) == tmp_path / "c"
    assert options == expected


def test_main_refuses_a_partial_imagenet_before_preparing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = tmp_path / "raw" / "train"
    (train / _two_synsets(monkeypatch)[1]).mkdir(parents=True)
    (train / "n00000000").mkdir()
    prepare = Mock()
    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_data", "--source", str(tmp_path / "raw"), "--directory", "out"],
    )

    with pytest.raises(ValueError, match="1 are missing and 1 are unexpected"):
        prepare_data.main()
    prepare.assert_not_called()


def test_main_refuses_a_corpus_directory_over_its_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    prepare = Mock()
    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_data", "--source", str(raw), "--directory", str(raw)],
    )

    with pytest.raises(ValueError, match="aliases protected input"):
        prepare_data.main()
    prepare.assert_not_called()
    assert list(raw.iterdir()) == []


def test_main_records_a_receipt_without_encoding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called: list[tuple[Path, Path | None]] = []

    def fake(
        config: PairedImageLatentDataset.Config,
        imagenet: Path | None = None,
    ) -> int:
        called.append((Path(config.working_dir), imagenet))
        return 5

    prepare = Mock()
    monkeypatch.setattr(prepare_data, "record_receipt", fake)
    monkeypatch.setattr(prepare_data, "prepare", prepare)
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_data", "--receipt-only", "--directory", str(tmp_path / "c")],
    )
    assert prepare_data.main() == 0
    assert called == [(tmp_path / "c", None)]
    assert capsys.readouterr().out == "5\n"
    prepare.assert_not_called()


def test_main_binds_a_receipt_s_crops_to_the_named_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    for synset in _two_synsets(monkeypatch):
        (raw / "train" / synset).mkdir(parents=True)
    record = Mock(return_value=5)
    monkeypatch.setattr(prepare_data, "record_receipt", record)
    monkeypatch.setattr(
        "sys.argv",
        ["prepare_data", "--receipt-only", "--source", str(raw), "--directory", "c"],
    )
    assert prepare_data.main() == 0
    assert record.call_args.kwargs == {"imagenet": raw}


def test_receipt_only_needs_the_latent_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="vae-in does not exist"):
        prepare_data.record_receipt(_source(tmp_path))


def test_a_source_without_training_images_is_refused(tmp_path: Path) -> None:
    (tmp_path / "raw" / "train").mkdir(parents=True)
    with pytest.raises(ValueError, match="holds no training images"):
        prepare_data.prepare(_source(tmp_path), imagenet=tmp_path / "raw")


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        ({"label": "n00000000", "file_path": "a.JPEG"}, "integer ImageNet label"),
        ({"label": 3, "file_path": None}, "ImageNet file path"),
    ],
)
def test_records_refuse_an_untyped_label_or_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sample: dict[str, object],
    message: str,
) -> None:
    monkeypatch.setattr(
        prepare_data,
        "ExtractedImageNetSource",
        SimpleNamespace(Config=partial(_FakeSourceConfig, sample=sample)),
    )
    with pytest.raises(TypeError, match=message):
        prepare_data.records(tmp_path)


class _FakeSourceConfig:
    """Builds a source yielding one fixed sample."""

    def __init__(self, *, sample: dict[str, object], **_: object) -> None:
        self.sample = sample

    def make(self) -> list[dict[str, object]]:
        return [self.sample]


def test_a_stored_crop_of_the_wrong_size_is_refused(tmp_path: Path) -> None:
    stored = tmp_path / "images" / "00000" / "img00000000.png"
    stored.parent.mkdir(parents=True)
    Image.new("RGB", (_SIZE, _SIZE + 1)).save(stored)
    record = prepare_data.Record(source="unused.JPEG", label=0, stem="00000000")
    with pytest.raises(ValueError, match=rf"autoencoder needs {_SIZE}x{_SIZE}"):
        list(prepare_data.batches([record], root=tmp_path, size=_SIZE, batch_size=2))


def test_an_empty_error_tally_reports_nothing_measured() -> None:
    assert prepare_data._ErrorTally().summary() == {
        "mse": None,
        "max_abs": None,
        "saturated_fraction": None,
    }


def test_main_help_keeps_every_description_line(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(prepare_data, "__doc__", "a\nb\nfirst line\nsecond line\n")
    monkeypatch.setattr("sys.argv", ["prepare_data", "--help"])

    with pytest.raises(SystemExit):
        prepare_data.main()

    assert "first line\nsecond line\n" in capsys.readouterr().out


class _MeanAutoencoder(nn.Module):
    """Encodes an image as its pooled channel means, the first repeated as a fourth."""

    class Config(Fig["_MeanAutoencoder"]):
        image_size: int = _SIZE
        """Crop side."""

        latent_norm: Makeable[LatentNormalizer] = field(
            default_factory=ScaleLatents.Config,
        )
        """The identity scale."""

        def latent_shape(self) -> tuple[int, int, int]:
            """Return four channels on the fake's grid."""
            return 4, *_GRID

    def __init__(self, config: Config) -> None:
        super().__init__()
        del config

    def encode(self, image: Tensor, /) -> PointMass:
        """Return ``[B, 4, 2, 3]`` pooled channel means."""
        means = functional.adaptive_avg_pool2d(image.float(), _GRID)
        return PointMass(torch.cat([means, means[:, :1]], dim=1))

    def decode(self, latent: Tensor, /) -> Tensor:
        """Return a flat image of the first three channels' means."""
        means = latent[:, :3].mean(dim=(2, 3), keepdim=True)
        return (means / 255).expand(-1, -1, _SIZE, _SIZE)

    @override
    def forward(self, image: Tensor) -> Tensor:
        return self.encode(image).mode()


class _RecordingAutoencoder(_MeanAutoencoder):
    """Returns host zeros, recording where each call ran and the seed it drew from."""

    def __init__(self) -> None:
        super().__init__(_MeanAutoencoder.Config())
        self.weight = nn.Parameter(torch.zeros(2))
        self.devices: dict[str, set[str]] = {"encode": set(), "decode": set()}
        self.seeds: list[int] = []

    @override
    def encode(self, image: Tensor, /) -> PointMass:
        self.devices["encode"] |= {self.weight.device.type, image.device.type}
        self.seeds.append(torch.initial_seed())
        return PointMass(torch.zeros(image.shape[0], 4, *_GRID))

    @override
    def decode(self, latent: Tensor, /) -> Tensor:
        self.devices["decode"] |= {self.weight.device.type, latent.device.type}
        return torch.zeros(latent.shape[0], 3, _SIZE, _SIZE)


def _gradient(size: tuple[int, int]) -> Image.Image:
    """Return an RGB image whose every pixel differs, so a misplaced crop shows."""
    image = Image.new("RGB", size)
    for x in range(image.width):
        for y in range(image.height):
            image.putpixel((x, y), (x * 18, y * 18, (x + y) * 9))
    return image


# Two, not the 1,000: the source check compares sets, and ``labels_test`` checks the
# shipped table.
def _two_synsets(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Make the source check expect the first two shipped synsets; return them."""
    first, second = _synsets()[:2]
    table = SimpleNamespace(synset_to_idx={first: 0, second: 1})
    monkeypatch.setattr(
        prepare_data,
        "ImagenetSynsetToIndex",
        SimpleNamespace(Config=lambda: SimpleNamespace(make=lambda: table)),
    )
    return first, second


def _synsets() -> list[str]:
    """Return the 1,000 ImageNet synsets in the shipped label order."""
    labels = _CWD.parents[2] / "data/processors/labels_imagenet.txt"
    return labels.read_text(encoding="utf-8").splitlines()


def _imagenet(root: Path, count: int) -> Path:
    """Write ``count`` distinct training JPEGs under the first synset."""
    synset = _synsets()[0]
    directory = root / "raw" / "train" / synset
    directory.mkdir(parents=True)
    for index in range(count):
        colour = (40 * index, 64, 32)
        Image.new("RGB", (40, 30), colour).save(directory / f"{synset}_{index}.JPEG")
    return root / "raw"


def _source(root: Path, **fields: object) -> PairedImageLatentDataset.Config:
    config = PairedImageLatentDataset.Config(working_dir=root / "corpus")
    config.autoencoder = _MeanAutoencoder.Config()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _receipt(config: PairedImageLatentDataset.Config) -> _Receipt:
    path = Path(config.working_dir) / config.latent_subdir / RECEIPT
    return json_loads(path.read_text(), _Receipt)


class _Receipt(TypedDict):
    """The file ``write_receipt`` leaves beside a corpus."""

    format: int
    identity: dict[str, object]
    config: dict[str, str]
    suggested_latent_norm: str
    details: dict[str, object]


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
