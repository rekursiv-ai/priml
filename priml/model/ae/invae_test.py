"""INVAE: the published architecture, its checkpoint names, and its arithmetic.

``testdata/invae.pt`` freezes the round trip at golden size.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final

import json

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from treekle import json_loads, to_plain

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randint
from priml.model.ae.checkpoint import HubFile, LocalFile
from priml.model.ae.distribution import DiagonalGaussian
from priml.model.ae.invae import INVAE, remap_hf_state_dict
from priml.model.ae.latent_norm import ScaleLatents
from priml.testing.bfb import assert_bfb_against_golden
from priml.testing.devices import assert_forward_placed
from priml.testing.golden import assert_pprint_golden


if TYPE_CHECKING:
    from collections.abc import Generator


_CWD: Final[Path] = Path(__file__).resolve().parent

_TESTDATA: Final = _CWD / "testdata"


def tiny() -> INVAE.Config:
    """Return the published layout at golden size: widths 2 and 4, 16px."""
    config = INVAE.Config()
    assert config.encoder is not None
    assert config.decoder is not None
    for half in (config.encoder, config.decoder):
        half.channels_hidden = (2, 4)
        half.attention = (False, True)
        half.channels_latent = 2
        half.num_groups = 2
        half.checkpoint = None
    config.encoder.blocks_per_stage = 1
    config.decoder.blocks_per_stage = 2
    config.image_size = 16
    return config


def _published() -> INVAE.Config:
    return INVAE.Config.from_hf(
        json_loads(
            (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
            dict[str, object],
        ),
    )


def _published_keys() -> dict[str, tuple[int, ...]]:
    """Every tensor in the published safetensors, by name, with its shape."""
    lines = (_TESTDATA / "e2e_invae_hf_keys.txt").read_text().splitlines()
    return {
        name: tuple(int(n) for n in shape.split("x"))
        for name, shape in (line.split() for line in lines)
    }


# The posterior draw reads the global generator, which the harness reseeds before
# building the module; an input drawn from it would shift that draw between mint and
# replay, since replay loads the stored input instead of rebuilding it.
def _image() -> Tensor:
    torch.Generator().manual_seed(0)
    return weyl_randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8)


def _round_trip(module: nn.Module, image: Tensor) -> Tensor:
    assert isinstance(module, INVAE)
    latent = module.encode(image).sample()
    return torch.cat([latent.flatten(), module.decode(latent).flatten()])


def test_invae_round_trip_bfb() -> None:
    assert_bfb_against_golden(
        golden_dir=_TESTDATA,
        golden_name="invae",
        build_module=lambda: tiny().make(),
        build_input=_image,
        run=_round_trip,
    )


def test_satisfies_the_autoencoder_protocol() -> None:
    model = tiny().make()
    assert isinstance(model.encode(_image()), DiagonalGaussian)


def test_from_hf_parses_the_published_architecture_into_the_defaults() -> None:
    parsed, default = _published(), INVAE.Config()
    assert parsed.latent_shape() == (32, 16, 16)
    assert default.encoder is not None
    assert default.decoder is not None
    default.encoder.checkpoint = default.decoder.checkpoint = None
    assert parsed == default


@pytest.mark.parametrize(
    "field",
    ["act_fn", "mid_block_add_attention", "use_quant_conv", "use_post_quant_conv"],
)
@pytest.mark.parametrize("null", [False, True], ids=["missing", "null"])
def test_from_hf_defaults_missing_or_null_supported_options(
    field: str,
    null: bool,
) -> None:
    config = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    if null:
        config[field] = None
    else:
        del config[field]
    assert INVAE.Config.from_hf(config).finalized() == _published().finalized()


@pytest.mark.parametrize(
    "field",
    ["mid_block_add_attention", "use_quant_conv", "use_post_quant_conv"],
)
def test_from_hf_refuses_each_disabled_architecture_component(field: str) -> None:
    config = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    config[field] = False
    with pytest.raises(ValueError, check=lambda error: error.__class__ is ValueError):
        _ = INVAE.Config.from_hf(config)


def test_published_halves_load_exactly_the_published_tensors() -> None:
    """Remapped, the diffusers names and shapes are each half's state, strictly."""
    published = _published_keys()
    with torch.device("meta"):
        model = _published().make()
        state = {name: torch.empty(shape) for name, shape in published.items()}
    for half, module in (("encoder", model.encoder), ("decoder", model.decoder)):
        assert module is not None
        expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
        remapped = remap_hf_state_dict(state, half=half)
        assert {k: tuple(v.shape) for k, v in remapped.items()} == expected
    assert len(published) == 342


def test_the_published_checkpoint_is_pinned_on_both_halves() -> None:
    config = INVAE.Config()
    assert config.encoder is not None
    assert config.decoder is not None
    assert isinstance(config.encoder.checkpoint, HubFile.Config)
    assert config.encoder.checkpoint == config.decoder.checkpoint


def test_each_half_loads_from_a_file_holding_only_its_own_tensors(
    tmp_path: Path,
) -> None:
    """A half reads its own prefixes: the other half's absence never matters."""
    source = tiny().make()
    assert source.encoder is not None
    assert source.decoder is not None
    halves = {
        "encoder": _to_diffusers(source.encoder.state_dict(), half="encoder"),
        "decoder": _to_diffusers(source.decoder.state_dict(), half="decoder"),
    }
    config = tiny()
    assert config.encoder is not None
    assert config.decoder is not None
    for half, state in halves.items():
        save_file(state, str(tmp_path / f"{half}.safetensors"))
    config.encoder.checkpoint = LocalFile.Config(path=tmp_path / "encoder.safetensors")
    config.decoder.checkpoint = LocalFile.Config(path=tmp_path / "decoder.safetensors")
    loaded = config.make()
    image = _image()
    latent = source.encode(image).mode()
    assert torch.equal(loaded.encode(image).mode(), latent)
    assert torch.equal(loaded.decode(latent), source.decode(latent))


@pytest.mark.parametrize(
    ("half", "prefixes"),
    [
        ("encoder", ("encoder.", "quant_conv.")),
        ("decoder", ("decoder.", "post_quant_conv.")),
    ],
)
def test_each_half_materializes_only_its_tensors_from_a_combined_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    half: str,
    prefixes: tuple[str, ...],
) -> None:
    source = tiny().make()
    assert source.encoder is not None
    assert source.decoder is not None
    state = {
        **_to_diffusers(source.encoder.state_dict(), half="encoder"),
        **_to_diffusers(source.decoder.state_dict(), half="decoder"),
    }
    path = tmp_path / "combined.safetensors"
    save_file(state, str(path))
    materialized: list[str] = []
    monkeypatch.setattr(
        "priml.model.ae.checkpoint.safetensors",
        SimpleNamespace(
            safe_open=partial(_recorded_safe_open, materialized=materialized),
        ),
    )
    config = tiny()
    selected = config.encoder if half == "encoder" else config.decoder
    expected = source.encoder if half == "encoder" else source.decoder
    assert selected is not None
    selected.checkpoint = LocalFile.Config(path=path)
    loaded = selected.make().state_dict()
    assert loaded.keys() == expected.state_dict().keys()
    for name, tensor in expected.state_dict().items():
        assert torch.equal(loaded[name], tensor), name
    assert sorted(materialized) == sorted(
        name for name in state if name.startswith(prefixes)
    )


@contextmanager
def _recorded_safe_open(
    path: Path,
    *,
    framework: str,
    materialized: list[str],
) -> Generator[SimpleNamespace]:
    with safe_open(path, framework=framework) as stream:
        yield SimpleNamespace(
            keys=stream.keys,
            get_tensor=partial(
                _record_tensor,
                stream=stream,
                materialized=materialized,
            ),
        )


def _record_tensor(name: str, *, stream: safe_open, materialized: list[str]) -> Tensor:
    materialized.append(name)
    return stream.get_tensor(name)


def test_either_half_can_be_left_out() -> None:
    encode_only, decode_only = tiny(), tiny()
    encode_only.decoder = None
    decode_only.encoder = None
    encoder = encode_only.make()
    decoder = decode_only.make()
    assert encoder.decoder is None
    assert decoder.encoder is None
    with pytest.raises(ValueError, match=r"^This INVAE was built without a decoder\.$"):
        _ = encoder.decode(torch.zeros(3, 2, 8, 6))
    with pytest.raises(
        ValueError,
        match=r"^This INVAE was built without an encoder\.$",
    ):
        _ = decoder.encode(_image())


def test_leading_dimensions_pass_through() -> None:
    model = tiny().make()
    generator = torch.Generator().manual_seed(1)
    image = torch.randint(
        0,
        256,
        (2, 5, 3, 16, 12),
        generator=generator,
        dtype=torch.uint8,
    )
    flat = model.encode(image.flatten(0, 1)).mode()
    nested = model.encode(image).mode()
    assert nested.shape == (2, 5, *flat.shape[1:])
    assert torch.equal(nested.flatten(0, 1), flat)
    assert model.decode(nested).shape == (2, 5, 3, 16, 12)


def test_five_latent_channels_preserve_posterior_and_decoded_shapes() -> None:
    config = tiny()
    assert config.encoder is not None
    assert config.decoder is not None
    config.encoder.channels_latent = config.decoder.channels_latent = 5
    config.image_size = 6
    model = config.make()
    image = torch.zeros(2, 3, 6, 8, dtype=torch.uint8)
    posterior = model.encode(image)
    expected = (image.shape[0], 5, image.shape[-2] // 2, image.shape[-1] // 2)
    assert posterior.mean.shape == expected
    assert posterior.logvar.shape == expected
    assert model.decode(posterior.mode()).shape == image.shape


def test_mode_is_the_mean_and_a_draw_follows_its_generator() -> None:
    posterior = tiny().make().encode(_image())
    first = posterior.sample(generator=torch.Generator().manual_seed(3))
    second = posterior.sample(generator=torch.Generator().manual_seed(3))
    assert torch.equal(first, second)
    assert not torch.equal(first, posterior.mode())
    assert torch.equal(posterior.mode(), posterior.mean)


def test_decode_returns_the_image_in_the_unit_interval() -> None:
    model = tiny().make()
    image = model.decode(model.encode(_image()).mode())
    assert image.shape == (2, 3, 16, 16)
    assert image.min() >= 0
    assert image.max() <= 1


def test_encode_refuses_a_float_image() -> None:
    with pytest.raises(TypeError, match="uint8"):
        _ = tiny().make().encode(torch.rand(2, 3, 16, 12))


def test_every_norm_takes_its_half_s_epsilon() -> None:
    config = tiny()
    assert config.encoder is not None
    assert config.decoder is not None
    config.encoder.eps = 1e-4
    config.decoder.eps = 1e-3
    model = config.make()
    assert model.encoder is not None
    assert model.decoder is not None
    for half, eps in ((model.encoder, 1e-4), (model.decoder, 1e-3)):
        norms = [m for m in half.modules() if isinstance(m, nn.GroupNorm)]
        assert norms
        assert {norm.eps for norm in norms} == {eps}


def test_train_leaves_the_frozen_model_in_eval_mode() -> None:
    model = tiny().make()
    _ = model.train()
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_latent_norm_is_the_published_scale() -> None:
    norm = INVAE.Config().latent_norm
    assert isinstance(norm, ScaleLatents.Config)
    assert norm.scale == 0.3099


def test_rejects_an_image_size_the_stages_cannot_halve() -> None:
    config = tiny()
    config.image_size = 15
    with pytest.raises(ValueError, match="divisible by 2"):
        _ = config.make()


def test_rejects_halves_that_disagree_on_the_latent() -> None:
    config = tiny()
    assert config.decoder is not None
    config.decoder.channels_latent = 3
    with pytest.raises(
        ValueError,
        match=r"^The encoder and decoder disagree on channels_latent\.$",
    ):
        _ = config.make()


def test_rejects_halves_that_disagree_on_the_grid() -> None:
    """A decoder with another stage count would return another image size."""
    config = tiny()
    assert config.decoder is not None
    config.decoder.channels_hidden = (2, 4, 4)
    config.decoder.attention = (False, True, True)
    with pytest.raises(
        ValueError,
        match=(
            r"^The encoder and decoder disagree on their number of stages, so the "
            r"decoder would not return image_size\.$"
        ),
    ):
        _ = config.make()


@pytest.mark.parametrize("half", ["encoder", "decoder"])
@pytest.mark.parametrize("attention", [(False,), (False, True, False)])
def test_each_half_refuses_attention_without_one_entry_per_stage(
    half: str,
    attention: tuple[bool, ...],
) -> None:
    config = tiny()
    selected = config.encoder if half == "encoder" else config.decoder
    assert selected is not None
    selected.attention = attention
    with pytest.raises(ValueError, check=lambda error: error.__class__ is ValueError):
        _ = selected.make()


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        (
            "_class_name",
            "AutoencoderTiny",
            r"^Expected _class_name 'AutoencoderKL', got 'AutoencoderTiny'\.$",
        ),
        ("act_fn", "gelu", r"^Only the swish \(silu\) AutoencoderKL is supported\.$"),
        ("use_quant_conv", False, r"^use_quant_conv=false is unsupported\.$"),
        (
            "down_block_types",
            ["CrossAttnDownBlock2D"],
            r"^Unsupported down_block_types: \['CrossAttnDownBlock2D'\]\.$",
        ),
    ],
)
def test_from_hf_refuses_an_architecture_it_does_not_build(
    field: str,
    value: object,
    match: str,
) -> None:
    config = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    config[field] = value
    with pytest.raises(ValueError, match=match):
        _ = INVAE.Config.from_hf(config)


def test_load_reads_a_local_diffusers_directory(tmp_path: Path) -> None:
    """``load`` parses ``config.json`` and gives both halves the weights file."""
    source = tiny().make()
    assert source.encoder is not None
    assert source.decoder is not None
    hf = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    hf.update(
        block_out_channels=[2, 4],
        down_block_types=["DownEncoderBlock2D", "AttnDownEncoderBlock2D"],
        up_block_types=["AttnUpDecoderBlock2D", "UpDecoderBlock2D"],
        layers_per_block=1,
        latent_channels=2,
        norm_num_groups=2,
    )
    _ = (tmp_path / "config.json").write_text(json.dumps(hf))
    state = {
        **_to_diffusers(source.encoder.state_dict(), half="encoder"),
        **_to_diffusers(source.decoder.state_dict(), half="decoder"),
    }
    save_file(state, str(tmp_path / "diffusion_pytorch_model.safetensors"))
    loaded = INVAE.load(tmp_path)
    image = _image()
    assert torch.equal(loaded.encode(image).mode(), source.encode(image).mode())


def test_load_reads_both_halves_from_a_pinned_hub_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tiny().make()
    assert source.encoder is not None
    assert source.decoder is not None
    hf = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    hf.update(
        block_out_channels=[2, 4],
        down_block_types=["DownEncoderBlock2D", "AttnDownEncoderBlock2D"],
        up_block_types=["AttnUpDecoderBlock2D", "UpDecoderBlock2D"],
        layers_per_block=1,
        latent_channels=2,
        norm_num_groups=2,
    )
    _ = (tmp_path / "config.json").write_text(json.dumps(to_plain(hf)))
    state = {
        **_to_diffusers(source.encoder.state_dict(), half="encoder"),
        **_to_diffusers(source.decoder.state_dict(), half="decoder"),
    }
    save_file(state, str(tmp_path / "diffusion_pytorch_model.safetensors"))
    calls: list[tuple[str, str, str]] = []

    def download(*, repo_id: str, filename: str, revision: str) -> str:
        calls.append((repo_id, filename, revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(
        "priml.model.ae.checkpoint.huggingface_hub",
        SimpleNamespace(hf_hub_download=download),
    )
    revision = "0123456789abcdef0123456789abcdef01234567"
    loaded = INVAE.load("owner/test-repo", revision=revision)
    assert loaded.encoder is not None
    assert loaded.decoder is not None
    for actual, expected in (
        (loaded.encoder, source.encoder),
        (loaded.decoder, source.decoder),
    ):
        assert actual.state_dict().keys() == expected.state_dict().keys()
        for name, tensor in expected.state_dict().items():
            assert torch.equal(actual.state_dict()[name], tensor), name
    assert calls == [
        ("owner/test-repo", "config.json", revision),
        ("owner/test-repo", "diffusion_pytorch_model.safetensors", revision),
        ("owner/test-repo", "diffusion_pytorch_model.safetensors", revision),
    ]


def _to_diffusers(state: dict[str, Tensor], *, half: str) -> dict[str, Tensor]:
    """Invert :func:`remap_hf_state_dict` for one half, as diffusers saves it."""
    out: dict[str, Tensor] = {}
    for key, tensor in state.items():
        if key.startswith(("quant_conv.", "post_quant_conv.")):
            out[key] = tensor.contiguous()
            continue
        name = f"{half}.{key}".replace(".to_out.", ".to_out.0.")
        projection = any(f".to_{p}.weight" in name for p in ("q", "k", "v", "out.0"))
        out[name] = (tensor.flatten(1) if projection else tensor).contiguous()
    return out


@pytest.mark.parametrize(
    ("half", "shape"),
    [("encoder", (5, 3, 8, 8)), ("decoder", (3, 2, 4, 4))],
)
def test_each_half_places_its_forward_and_traces_on_meta(
    half: str,
    shape: tuple[int, ...],
) -> None:
    config = tiny()
    selected = config.encoder if half == "encoder" else config.decoder
    assert selected is not None
    module = selected.make()
    params = sum(p.numel() for p in module.parameters())
    inputs = torch.randn(shape, requires_grad=True)
    assert_forward_placed(module, inputs)
    assert cost(selected, inputs).params == params


def test_round_trip_places_its_forward() -> None:
    assert_forward_placed(tiny().make(), _image(), _round_trip_decode)


def _round_trip_decode(module: nn.Module, image: Tensor) -> Tensor:
    assert isinstance(module, INVAE)
    return module.decode(module.encode(image).sample())


def test_invae_config_pprint() -> None:
    assert_pprint_golden(test_file=__file__, name="invae_config", config=INVAE.Config())


def test_config_needs_a_half_for_its_latent_shape() -> None:
    config = tiny()
    config.encoder = config.decoder = None
    with pytest.raises(
        ValueError,
        match=r"^INVAE\.Config needs an encoder or a decoder\.$",
    ):
        _ = config.latent_shape()
    with pytest.raises(ValueError, match=r"^INVAE needs an encoder or a decoder\.$"):
        _ = config.make()


@pytest.mark.parametrize("dropped", ["encoder", "decoder"])
def test_either_half_alone_gives_the_latent_shape(dropped: str) -> None:
    config = tiny()
    if dropped == "encoder":
        config.encoder = None
    else:
        config.decoder = None
    assert config.latent_shape() == (2, 16 // 2, 16 // 2)


def test_from_hf_reads_the_pixel_channels_of_each_half() -> None:
    hf = json_loads(
        (_TESTDATA / "e2e_invae_hf_config.json").read_text(),
        dict[str, object],
    )
    hf.update(in_channels=1, out_channels=4)
    parsed = INVAE.Config.from_hf(hf)
    assert parsed.encoder is not None
    assert parsed.decoder is not None
    assert (parsed.encoder.channels_in, parsed.decoder.channels_out) == (1, 4)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
