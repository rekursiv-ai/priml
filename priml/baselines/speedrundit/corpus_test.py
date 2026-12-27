"""Stored latents round-trip, and a receipt pins the corpus's producers."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, cast

import json
import pickle

from configgle import Makes
from configgle.pprinting import pformat
from torch.nn import functional
from treekle import from_plain, json_loads

import pytest
import torch

from priml.baselines.speedrundit.corpus import (
    CorpusMismatchError,
    autoencoder_identity,
    codec_identity,
    load_stored,
    load_table,
    mismatches,
    save_stored,
    save_table,
    verify_receipt,
    write_receipt,
)
from priml.baselines.speedrundit.latent_codec import (
    NUM_LEVELS,
    FloatCodec,
    ScalarTableCodec,
)
from priml.data.ensure import FileSpec
from priml.model.ae.checkpoint import HubFile, LocalFile, UrlFile
from priml.model.ae.invae import INVAE
from priml.model.ae.latent_norm import ScaleLatents
from priml.model.ae.rae import RAE
from priml.model.ae.vtp import VTP


if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor


@pytest.fixture(autouse=True)
def no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that builds an autoencoder: identities come from configs alone."""

    def path(self: HubFile | UrlFile) -> Path:
        pytest.fail(f"Unexpected download: {self.config}")

    monkeypatch.setattr(HubFile, "path", path)
    monkeypatch.setattr(UrlFile, "path", path)


@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.uint8],
)
def test_every_stored_dtype_round_trips(tmp_path: Path, dtype: torch.dtype) -> None:
    """bfloat16 has no NumPy dtype and rides as its int16 bit pattern."""
    stored = (torch.arange(120).reshape(2, 3, 4, 5) % 7).to(dtype)
    path = tmp_path / "latent.npy"
    save_stored(path, stored=stored)
    loaded = load_stored(path, dtype=dtype)
    assert loaded.dtype == dtype
    assert torch.equal(loaded, stored)


@pytest.mark.parametrize(
    ("held", "expected"),
    [
        (torch.float32, torch.float16),
        (torch.float32, torch.bfloat16),
        (torch.int16, torch.float16),
    ],
)
def test_a_file_of_another_dtype_is_refused(
    tmp_path: Path,
    held: torch.dtype,
    expected: torch.dtype,
) -> None:
    path = tmp_path / "latent.npy"
    save_stored(path, stored=torch.zeros(2, dtype=held))
    with pytest.raises(ValueError, match="the codec stores"):
        load_stored(path, dtype=expected)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_latents_are_refused_before_publication(
    tmp_path: Path,
    value: float,
) -> None:
    path = tmp_path / "latent.npy"
    with pytest.raises(ValueError, match="finite"):
        save_stored(path, stored=torch.tensor([value]))
    assert not path.exists()


def test_identity_collects_only_encoding_checkpoints() -> None:
    """Raw encoding depends on the encoder, not on decoding or normalization."""
    identity = autoencoder_identity(RAE.Config(), sample=True)
    encoding = from_plain(identity["encoding"], dict[str, object])
    assert "decoder" not in encoding
    assert "latent_norm" not in encoding
    assert "model.safetensors" in json.dumps(encoding)
    assert identity["latent_shape"] == [768, 16, 16]


def test_an_autoencoder_is_identified_by_the_class_its_config_makes() -> None:
    identity = autoencoder_identity(INVAE.Config(), sample=True)
    encoding = cast(dict[str, object], identity["encoding"])
    assert set(identity) == {"class", "latent_shape", "sample", "encoding"}
    assert identity["class"] == encoding["class"] == "priml.model.ae.invae.INVAE"


def test_a_codec_is_identified_by_its_class_dtype_and_table() -> None:
    codec_config = FloatCodec.Config(dtype=torch.float16)
    assert codec_identity(
        codec_config,
        codec=codec_config.make(),
        table_sha256="digest",
    ) == {
        "class": "priml.baselines.speedrundit.latent_codec.FloatCodec",
        "stored_dtype": "torch.float16",
        "table_sha256": "digest",
    }


@pytest.mark.parametrize(
    ("value", "identity"),
    [
        ((2, 3), ["2", "3"]),
        (
            FileSpec(rel_path="a.npy"),
            {
                "class": "priml.data.ensure.FileSpec",
                "rel_path": "'a.npy'",
                "size": "None",
                "sha256": "None",
            },
        ),
        (LocalFile.Config(path="model.pt", sha256="a" * 64), {"sha256": "a" * 64}),
        (partial(functional.relu), pformat(partial(functional.relu))),
        (
            {"codec": ScalarTableCodec.Config()},
            pformat({"codec": ScalarTableCodec.Config()}, hide_default_values=False),
        ),
    ],
    ids=["sequence", "dataclass", "checkpoint", "partial", "mapping"],
)
def test_an_encoding_input_is_identified_by_what_can_change_a_byte(
    value: object,
    identity: object,
) -> None:
    config = _HeldInput.Config(held=value)
    encoding = autoencoder_identity(config, sample=True)["encoding"]
    assert cast(dict[str, object], encoding)["held"] == identity


class _HeldInput(INVAE):
    """An autoencoder with one more encoding input, of any kind."""

    class Config(Makes["_HeldInput"], INVAE.Config):
        held: object = None
        """The input under test."""


def test_draw_or_mode_is_part_of_identity() -> None:
    assert autoencoder_identity(INVAE.Config(), sample=True) != autoencoder_identity(
        INVAE.Config(),
        sample=False,
    )


def test_normalization_and_decoding_do_not_change_raw_identity() -> None:
    config = RAE.Config()
    before = autoencoder_identity(config, sample=True)
    config.latent_norm = ScaleLatents.Config()
    config.decoder = None
    assert autoencoder_identity(config, sample=True) == before


def test_vtp_decoder_does_not_change_raw_identity() -> None:
    config = VTP.Config()
    before = autoencoder_identity(config, sample=True)
    config.decoder = None
    assert autoencoder_identity(config, sample=True) == before
    config.encoder = VTP.Config().encoder
    assert config.encoder is not None
    config.encoder.patch_size = 8
    assert autoencoder_identity(config, sample=True) != before


def test_a_matching_receipt_verifies(tmp_path: Path) -> None:
    autoencoder, codec_config = INVAE.Config(), FloatCodec.Config()
    codec = codec_config.make()
    write_receipt(
        tmp_path,
        autoencoder=autoencoder,
        sample=True,
        codec_config=codec_config,
        codec=codec,
        table_sha256=None,
        details={},
    )
    verify_receipt(
        tmp_path,
        autoencoder=autoencoder,
        sample=True,
        codec_config=codec_config,
        codec=codec,
        table_sha256=None,
    )


def test_a_receipt_describes_its_corpus_for_a_reader(tmp_path: Path) -> None:
    autoencoder, codec_config = INVAE.Config(), ScalarTableCodec.Config()
    path = write_receipt(
        tmp_path,
        autoencoder=autoencoder,
        sample=True,
        codec_config=codec_config,
        codec=codec_config.make(),
        table_sha256=None,
        details={"source": tmp_path},
    )
    assert path == tmp_path / "corpus.json"
    receipt = json_loads(path.read_text(), dict[str, object])
    del receipt["format"], receipt["identity"]
    assert receipt == {
        "config": {
            "autoencoder": pformat(autoencoder, hide_default_values=False),
            "codec": pformat(codec_config, hide_default_values=False),
        },
        "suggested_latent_norm": pformat(
            autoencoder.latent_norm,
            hide_default_values=False,
        ),
        "details": {"source": str(tmp_path)},
    }


def test_a_corpus_stored_with_another_table_is_refused(tmp_path: Path) -> None:
    codec_config = ScalarTableCodec.Config()
    codec = codec_config.make()
    write_receipt(
        tmp_path,
        autoencoder=INVAE.Config(),
        sample=True,
        codec_config=codec_config,
        codec=codec,
        table_sha256="first",
        details={"provenance": "encoded"},
    )
    verify = partial(
        verify_receipt,
        tmp_path,
        autoencoder=INVAE.Config(),
        sample=True,
        codec_config=codec_config,
        codec=codec,
    )
    assert verify(table_sha256="first") == {"provenance": "encoded"}
    with pytest.raises(CorpusMismatchError, match=r"\n  codec\.table_sha256"):
        verify(table_sha256="second")


def test_every_mismatched_identity_is_named(tmp_path: Path) -> None:
    codec_config = FloatCodec.Config()
    write_receipt(
        tmp_path,
        autoencoder=INVAE.Config(),
        sample=True,
        codec_config=codec_config,
        codec=codec_config.make(),
        table_sha256=None,
        details={},
    )
    other = FloatCodec.Config(dtype=torch.float16)
    with pytest.raises(CorpusMismatchError) as caught:
        verify_receipt(
            tmp_path,
            autoencoder=INVAE.Config(image_size=128),
            sample=False,
            codec_config=other,
            codec=other.make(),
            table_sha256=None,
        )
    message = str(caught.value)
    assert "autoencoder.latent_shape" in message
    assert "autoencoder.sample" in message
    assert "codec.stored_dtype" in message


@pytest.mark.parametrize(
    ("recorded", "expected"),
    [
        pytest.param({}, {"checkpoint": None}, id="missing-recorded"),
        pytest.param({"checkpoint": None}, {}, id="missing-expected"),
    ],
)
def test_missing_identity_field_differs_from_null(
    recorded: dict[str, object],
    expected: dict[str, object],
) -> None:
    assert len(mismatches(recorded, expected=expected)) == 1


def test_a_path_matches_the_text_its_receipt_holds(tmp_path: Path) -> None:
    held, declared = {"root": str(tmp_path)}, {"root": tmp_path}
    assert mismatches(held, expected=declared) == []
    assert mismatches(declared, expected=held) == []


def test_a_corpus_without_a_receipt_is_refused(tmp_path: Path) -> None:
    codec_config = FloatCodec.Config()
    with pytest.raises(FileNotFoundError, match="receipt-only"):
        verify_receipt(
            tmp_path,
            autoencoder=INVAE.Config(),
            sample=True,
            codec_config=codec_config,
            codec=codec_config.make(),
            table_sha256=None,
        )


def test_a_table_is_pinned_by_its_digest(tmp_path: Path) -> None:
    codec = ScalarTableCodec.Config().make()
    codec.fit(torch.randn(8, 2, 3, 5, generator=torch.Generator().manual_seed(0)))
    digest = save_table(tmp_path, codec=codec)
    restored = ScalarTableCodec.Config().make()
    assert load_table(tmp_path, codec=restored) == digest
    assert torch.equal(restored.table()["levels"], codec.table()["levels"])


def test_load_table_refuses_decreasing_persisted_levels(tmp_path: Path) -> None:
    levels = torch.linspace(1, 0, NUM_LEVELS).unsqueeze(0)
    torch.save({"levels": levels}, tmp_path / "codec.pt")
    with pytest.raises(ValueError, match="non-decreasing"):
        load_table(tmp_path, codec=ScalarTableCodec.Config().make())


def test_a_receipt_of_another_format_is_refused(tmp_path: Path) -> None:
    codec_config = FloatCodec.Config()
    path = write_receipt(
        tmp_path,
        autoencoder=INVAE.Config(),
        sample=True,
        codec_config=codec_config,
        codec=codec_config.make(),
        table_sha256=None,
        details={},
    )
    receipt = json_loads(path.read_text(), dict[str, object])
    path.write_text(json.dumps({**receipt, "format": 1}))
    with pytest.raises(CorpusMismatchError, match="format 1"):
        verify_receipt(
            tmp_path,
            autoencoder=INVAE.Config(),
            sample=True,
            codec_config=codec_config,
            codec=codec_config.make(),
            table_sha256=None,
        )


@pytest.mark.parametrize("held", [lambda: 2, [lambda: 2]], ids=["bare", "list"])
def test_a_lambda_cannot_identify_a_corpus(held: object) -> None:
    with pytest.raises(ValueError, match="module-level function"):
        autoencoder_identity(_HeldInput.Config(held=held), sample=True)


def test_a_lambda_in_a_nested_encoder_cannot_identify_a_corpus() -> None:
    config = RAE.Config()
    assert config.encoder is not None
    config.encoder.activation = lambda x: x
    with pytest.raises(ValueError, match="module-level function"):
        autoencoder_identity(config, sample=True)


def test_a_closure_cannot_identify_a_corpus() -> None:
    def closure(x: Tensor) -> Tensor:
        return x

    config = RAE.Config()
    assert config.encoder is not None
    config.encoder.activation = closure
    with pytest.raises(ValueError, match="module-level function"):
        autoencoder_identity(config, sample=True)


def test_a_table_carrying_pickled_code_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicitly, so an environment that relaxes torch's default cannot lift it."""
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    levels = torch.linspace(0, 1, NUM_LEVELS).expand(2, -1)
    torch.save({"levels": levels, "payload": tmp_path}, tmp_path / "codec.pt")
    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_table(tmp_path, codec=ScalarTableCodec.Config().make())


def test_a_fitted_codec_without_its_table_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="table"):
        load_table(tmp_path, codec=ScalarTableCodec.Config().make())


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
