"""RAE: the published architectures, their checkpoint names, and the reference's bits.

``testdata/rae_reference.pt`` holds the reference at ``a4d18c4``: a tiny DINOv2-with-registers and decoder,
their weights, an input, and the reference's latent and unclamped pixels, the
reference's encoder pinned to HF's eager attention. Replaying it here proves
the port against the reference itself. ``testdata/rae.pt`` freezes the port's
own round trip.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, override

import json
import re

from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional
from treekle import json_loads

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randint
from priml.model.ae.checkpoint import HubFile, LocalFile
from priml.model.ae.latent_norm import ElementwiseLatentStats
from priml.model.ae.rae import (
    _DECODER_LAYER_NAMES,
    _ENCODER_LAYER_NAMES,
    _ENCODER_NAMES,
    RAE,
    Decoder,
    Encoder,
    remap_decoder_state_dict,
    remap_encoder_state_dict,
)
from priml.model.attention.kernel import (
    SdpaNaive,
    divide_by_root,
    multiply_by_inverse_root,
)
from priml.testing.bfb import assert_bfb_against_golden, host_agnostic_numerics
from priml.testing.eager_dispatch import EagerDispatchMode
from priml.testing.golden import assert_pprint_golden, mismatches, read_tensors


if TYPE_CHECKING:
    from torch._ops import OpOverload


_CWD: Final[Path] = Path(__file__).resolve().parent

_TESTDATA: Final = _CWD / "testdata"
_REFERENCE_COMMIT: Final = "a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041"


def tiny() -> RAE.Config:
    """Return the published recipe at golden size: width 8, 2x2 latent grid, 8px out.

    The encoder's position table is 3x3 against a 2x2 grid, and the input is
    16px against an 8px encoder side, so both resizes run as at 518 -> 224.
    """
    config = RAE.Config()
    assert config.encoder is not None
    assert config.decoder is not None
    config.encoder.channels_hidden = 8
    config.encoder.num_layers = 1
    config.encoder.heads = 2
    config.encoder.patch_size = 4
    config.encoder.image_size = 12
    config.encoder.checkpoint = None
    config.encoder_image_size = 8
    config.decoder.channels_in = 8
    config.decoder.num_patches = 4
    config.decoder.channels_hidden = 8
    config.decoder.channels_hidden_mlp = 16
    config.decoder.num_layers = 1
    config.decoder.heads = 2
    config.decoder.patch_size = 4
    config.decoder.checkpoint = None
    config.image_size = 8
    return config


def _json(name: str) -> dict[str, object]:
    return json_loads((_TESTDATA / name).read_text(), dict[str, object])


# A private generator: the harness reseeds the global one before building the module,
# and replay loads the stored input rather than rebuilding it.
def _image() -> Tensor:
    """Return a uint8 image batch larger than the encoder side."""
    # ``testdata/rae.pt`` stores the upstream outputs for this input; a new shape
    # re-mints that golden on x86-64.
    return weyl_randint(0, 256, (2, 3, 16, 16), dtype=torch.uint8)


def _round_trip(module: nn.Module, image: Tensor) -> Tensor:
    assert isinstance(module, RAE)
    latent = module.encode(image).mode()
    return torch.cat([latent.flatten(), module.decode(latent).flatten()])


def test_rae_round_trip_bfb(regenerate_b4b: bool) -> None:
    assert_bfb_against_golden(
        regenerate=regenerate_b4b,
        golden_dir=_TESTDATA,
        golden_name="rae",
        build_module=lambda: tiny().make(),
        build_input=_image,
        run=_round_trip,
    )


def test_matches_the_reference_implementation() -> None:
    reference = read_tensors(_TESTDATA / "rae_reference.pt")
    commit = reference.pop("source_commit").numpy().tobytes().decode()
    assert commit == _REFERENCE_COMMIT
    # Inside the unit interval, so the port's clamp leaves every compared bit visible.
    assert reference["decoded"].min() > 0
    assert reference["decoded"].max() < 1
    encoder = {
        key.removeprefix("state.encoder.encoder."): value
        for key, value in reference.items()
        if key.startswith("state.encoder.encoder.")
    }
    decoder = {
        key.removeprefix("state.decoder."): value
        for key, value in reference.items()
        if key.startswith("state.decoder.")
    }
    model = tiny().make()
    assert model.encoder is not None
    assert model.decoder is not None
    model.encoder.load_state_dict(remap_encoder_state_dict(encoder, heads=2))
    model.decoder.load_state_dict(remap_decoder_state_dict(decoder, heads=2))
    with host_agnostic_numerics():
        latent = model.encode(reference["image"]).mode()
        decoded = model.decode(latent)
    expected = {"latent": reference["latent"], "decoded": reference["decoded"]}
    report = mismatches(expected, actual={"latent": latent, "decoded": decoded})
    assert not report, report


def test_satisfies_the_autoencoder_protocol_with_a_point_mass() -> None:
    model = tiny().make()
    code = model.encode(_image())
    assert code.sample() is code.mode()


def test_from_hf_parses_the_published_architecture_into_the_defaults() -> None:
    parsed = RAE.Config.from_hf(
        _json("dinov2_with_registers_base_config.json"),
        _json("rae_vitxl_decoder_config.json"),
        decoder_patch_size=16,
    )
    default = RAE.Config()
    assert default.encoder is not None
    assert default.decoder is not None
    default.encoder.checkpoint = default.decoder.checkpoint = None
    assert parsed == default
    assert parsed.latent_shape() == (768, 16, 16)


def test_published_halves_load_exactly_the_published_tensors() -> None:
    """Remapped, each published file's names and shapes are its half's state, strictly."""
    with torch.device("meta"):
        config = RAE.Config()
        assert config.encoder is not None
        assert config.decoder is not None
        config.encoder.checkpoint = config.decoder.checkpoint = None
        model = config.make()
    for module, remap, listing, count in (
        (
            model.encoder,
            partial(remap_encoder_state_dict, heads=12),
            (_TESTDATA / "dinov2_with_registers_base_keys.txt").read_text(),
            224,
        ),
        (
            model.decoder,
            partial(remap_decoder_state_dict, heads=16),
            (_TESTDATA / "rae_vitxl_n08_keys.txt").read_text(),
            456,
        ),
    ):
        assert module is not None
        published = {
            key: tuple(int(n) for n in shape.split("x"))
            for key, shape in (line.split() for line in listing.splitlines())
        }
        assert len(published) == count
        state = {
            name: torch.empty(shape, device="meta") for name, shape in published.items()
        }
        expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
        assert {k: tuple(v.shape) for k, v in remap(state).items()} == expected


def test_encoder_remap_refuses_an_unknown_tensor() -> None:
    with pytest.raises(KeyError, match=r"pooler\.dense\.weight"):
        remap_encoder_state_dict({"pooler.dense.weight": torch.zeros(2, 3)}, heads=2)


def test_encoder_remap_drops_the_final_norm_and_keeps_what_follows() -> None:
    tensor = torch.zeros(2, 3)
    remapped = remap_encoder_state_dict(
        {"layernorm.weight": tensor, "embeddings.cls_token": tensor},
        heads=2,
    )
    assert list(remapped) == ["cls_token"]
    assert remapped["cls_token"] is tensor


def test_decoder_remap_refuses_an_unknown_layer_tensor() -> None:
    with pytest.raises(KeyError, match=r"decoder_layers\.0\.unknown\.weight"):
        remap_decoder_state_dict(
            {"decoder_layers.0.unknown.weight": torch.zeros(2)},
            heads=2,
        )


def test_the_published_checkpoints_are_pinned() -> None:
    config = RAE.Config()
    assert config.encoder is not None
    assert config.decoder is not None
    assert isinstance(config.encoder.checkpoint, HubFile.Config)
    assert isinstance(config.decoder.checkpoint, HubFile.Config)
    assert config.encoder.checkpoint.repo_id == "facebook/dinov2-with-registers-base"


def test_either_half_can_be_left_out() -> None:
    encode_only, decode_only = tiny(), tiny()
    encode_only.decoder = None
    decode_only.encoder = None
    encoder, decoder = encode_only.make(), decode_only.make()
    latent = encoder.encode(_image()).mode()
    assert decoder.decode(latent).shape == (2, 3, 8, 8)
    with pytest.raises(ValueError, match=r"^This RAE was built without a decoder\.$"):
        encoder.decode(latent)
    with pytest.raises(ValueError, match=r"^This RAE was built without an encoder\.$"):
        decoder.encode(_image())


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
    nested = model.encode(image).mode()
    assert torch.equal(nested.flatten(0, 1), model.encode(image.flatten(0, 1)).mode())
    assert model.decode(nested).shape == (2, 5, 3, 8, 8)


def test_encode_matches_the_configured_latent_shape() -> None:
    config = tiny()
    latent = config.make().encode(_image()).mode()
    assert tuple(latent.shape[1:]) == config.latent_shape()


def test_decode_returns_the_decoder_size_in_the_unit_interval() -> None:
    model = tiny().make()
    image = model.decode(model.encode(_image()).mode())
    assert image.shape == (2, 3, 8, 8)
    assert image.min() >= 0
    assert image.max() <= 1


@pytest.mark.parametrize("shape", [(2, 8, 3, 3), (2, 8, 1, 4), (2, 16, 2, 2)])
def test_decode_rejects_a_latent_shape_the_model_was_not_built_for(
    shape: tuple[int, ...],
) -> None:
    message = (
        f"RAE decodes latents of shape (8, 2, 2), got {shape[-3:]}; the reference "
        "would reshape them silently."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        tiny().make().decode(torch.zeros(shape))


def test_decoder_rejects_a_token_count_it_was_not_built_for() -> None:
    decoder = tiny().make().decoder
    assert decoder is not None
    with pytest.raises(ValueError, match="built for 4 latent tokens, got 9"):
        decoder(torch.zeros(2, 9, 8))


@pytest.mark.parametrize("num_patches", [0, -1, 8])
def test_decoder_refuses_a_patch_count_that_is_not_a_positive_square(
    num_patches: int,
) -> None:
    config = tiny().decoder
    assert config is not None
    config.num_patches = num_patches
    with pytest.raises(ValueError, match="must be a positive square"):
        config.make()


def test_decoder_builds_on_a_single_patch() -> None:
    config = tiny().decoder
    assert config is not None
    # The smallest positive square ``Decoder.__init__`` accepts.
    config.num_patches = 1
    assert config.make().grid_size == 1


def test_decoder_position_table_is_frozen() -> None:
    decoder = tiny().decoder
    assert decoder is not None
    frozen = [
        name
        for name, parameter in decoder.make().named_parameters()
        if not parameter.requires_grad
    ]
    assert frozen == ["decoder_pos_embed"]


def test_decoder_attention_divides_by_the_root_and_the_encoder_multiplies() -> None:
    """The decoder's reference divides by ``sqrt(d)``; DINOv2 multiplies by its inverse."""
    model = tiny().make()
    for half, expected in (
        (model.encoder, multiply_by_inverse_root),
        (model.decoder, divide_by_root),
    ):
        assert half is not None
        kernels = [m for m in half.modules() if isinstance(m, SdpaNaive)]
        assert [kernel.scale_logits for kernel in kernels] == [expected]


def test_attention_refuses_heads_that_do_not_divide_the_width() -> None:
    config = tiny().encoder
    assert config is not None
    config.heads = 3
    with pytest.raises(ValueError, match="channels_in=8 not divisible by num_heads=3"):
        config.make()


def test_train_leaves_the_frozen_model_in_eval_mode() -> None:
    model = tiny().make()
    model.train()
    assert not model.training
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_rejects_an_image_size_the_decoder_does_not_produce() -> None:
    config = tiny()
    config.image_size = 16
    with pytest.raises(ValueError, match="decoder patch 4 times the latent grid 2"):
        config.make()


def test_rejects_an_encoder_side_the_patch_does_not_divide() -> None:
    config = tiny()
    config.encoder_image_size = 10
    with pytest.raises(ValueError, match="divisible by the encoder patch 4"):
        config.make()


def test_rejects_a_decoder_built_for_another_encoder() -> None:
    config = tiny()
    assert config.decoder is not None
    config.decoder.channels_in = 16
    with pytest.raises(
        ValueError,
        match=(
            r"^The decoder reads 16-wide tokens on 4 patches; the encoder produces "
            r"8-wide tokens on 4\.$"
        ),
    ):
        config.make()


@pytest.mark.parametrize(
    ("mean", "std"),
    [
        ((0.5, 0.5, 0.5), (0.2, 0.0, 0.2)),
        ((0.5, 0.5, 0.5), (0.2, float("nan"), 0.2)),
        ((0.5, float("inf"), 0.5), (0.2, 0.2, 0.2)),
    ],
    ids=["zero-std", "nan-std", "inf-mean"],
)
def test_rejects_pixel_statistics_that_would_make_latents_nonfinite(
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> None:
    config = tiny()
    config.pixel_mean = mean
    config.pixel_std = std
    message = (
        f"RAE needs finite pixel statistics and a nonzero std; got mean {mean}, "
        f"std {std}."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config.make()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "model_type",
            "dinov2",
            "Expected model_type 'dinov2_with_registers', got 'dinov2'.",
        ),
        ("use_swiglu_ffn", True, "The SwiGLU DINOv2 MLP is unsupported."),
        ("qkv_bias", False, "Bias-free query, key, and value are unsupported."),
        ("hidden_act", "silu", "Only the exact GELU DINOv2 MLP is supported."),
    ],
)
def test_encoder_from_hf_refuses_an_architecture_it_does_not_build(
    field: str,
    value: object,
    message: str,
) -> None:
    config = _json("dinov2_with_registers_base_config.json")
    config[field] = value
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        Encoder.Config.from_hf(config)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("model_type", "vit", "Expected model_type 'vit_mae', got 'vit'."),
        ("hidden_act", "relu", "Only the exact GELU ViTMAE decoder is supported."),
        ("qkv_bias", False, "Bias-free query, key, and value are unsupported."),
    ],
)
def test_decoder_from_hf_refuses_an_architecture_it_does_not_build(
    field: str,
    value: object,
    message: str,
) -> None:
    config = _json("rae_vitxl_decoder_config.json")
    config[field] = value
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        Decoder.Config.from_hf(config, patch_size=16)


def test_encoder_from_hf_reads_every_field_and_defaults_the_optional_ones() -> None:
    """Values off the defaults, and no SwiGLU, query-key-value bias, or activation keys."""
    config = _json("dinov2_with_registers_base_config.json")
    for optional in ("use_swiglu_ffn", "qkv_bias", "hidden_act"):
        config.pop(optional, None)
    config["hidden_size"] = 6
    config["num_hidden_layers"] = 2
    config["num_attention_heads"] = 3
    config["mlp_ratio"] = 5
    config["patch_size"] = 7
    config["image_size"] = 21
    config["num_register_tokens"] = 8
    config["layer_norm_eps"] = 1e-3
    expected = Encoder.Config()
    expected.channels_hidden = 6
    expected.num_layers = 2
    expected.heads = 3
    expected.expansion = 5
    expected.patch_size = 7
    expected.image_size = 21
    expected.num_register_tokens = 8
    expected.eps = 1e-3
    expected.checkpoint = None
    assert Encoder.Config.from_hf(config) == expected


def test_decoder_from_hf_reads_every_field_and_defaults_the_optional_ones() -> None:
    """Values off the defaults, and no activation or query-key-value bias keys."""
    config = _json("rae_vitxl_decoder_config.json")
    for optional in ("hidden_act", "qkv_bias"):
        config.pop(optional, None)
    config["hidden_size"] = 6
    config["decoder_hidden_size"] = 10
    config["decoder_intermediate_size"] = 12
    config["decoder_num_hidden_layers"] = 2
    config["decoder_num_attention_heads"] = 5
    config["layer_norm_eps"] = 1e-3
    expected = Decoder.Config()
    expected.channels_in = 6
    expected.channels_hidden = 10
    expected.channels_hidden_mlp = 12
    expected.num_layers = 2
    expected.heads = 5
    expected.patch_size = 3
    expected.eps = 1e-3
    expected.checkpoint = None
    assert Decoder.Config.from_hf(config, patch_size=3) == expected


def test_encoder_runs_the_injected_activation() -> None:
    config = tiny()
    reference = config.make()
    assert config.encoder is not None
    config.encoder.activation = functional.silu
    swapped = config.make()
    swapped.load_state_dict(reference.state_dict())
    image = _image()
    assert not torch.equal(swapped.encode(image).mode(), reference.encode(image).mode())


@pytest.mark.parametrize(
    "shape",
    # 10x12 resizes the 3x3 position table; the patch drops the 10px height's
    # remainder rows. ``Encoder._positions`` skips the resize on its own square
    # 12x12 grid.
    [(2, 3, 10, 12), (2, 3, 12, 12)],
    ids=["resized", "table-grid"],
)
def test_encoder_places_its_forward_and_traces_on_meta(shape: tuple[int, ...]) -> None:
    config = tiny().encoder
    assert config is not None
    module = config.make()
    image = torch.randn(shape, requires_grad=True)
    assert cost(config, image).params == sum(p.numel() for p in module.parameters())


def test_decoder_places_its_forward_and_traces_on_meta() -> None:
    config = tiny().decoder
    assert config is not None
    module = config.make()
    tokens = torch.randn(2, 4, 8, requires_grad=True)
    assert cost(config, tokens).params == sum(p.numel() for p in module.parameters())


class _Ops(EagerDispatchMode):
    """Record the name of every aten op dispatched."""

    def __init__(self) -> None:
        super().__init__()
        self.names: list[str] = []

    @override
    def _dispatch(
        self,
        func: OpOverload[..., object],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> object:
        self.names.append(func.name())
        return func(*args, **kwargs)


@pytest.mark.parametrize(
    ("height", "width", "resized"),
    [
        # ``Encoder._positions`` skips the resize only on its square position grid.
        (16, 16, False),
        (8, 32, True),
    ],
)
def test_encoder_resizes_its_position_table_off_the_table_grid(
    height: int,
    width: int,
    resized: bool,
) -> None:
    config = tiny().encoder
    assert config is not None
    config.image_size = 16
    encoder = config.make()
    image = torch.randn(2, 3, height, width)
    with torch.no_grad(), _Ops() as ops:
        encoder(image)
    assert ("aten::_upsample_bicubic2d_aa" in ops.names) is resized


@pytest.mark.parametrize(("side", "resized"), [(8, False), (16, True)])
def test_encode_resizes_only_an_image_off_the_encoder_side(
    side: int,
    resized: bool,
) -> None:
    model = tiny().make()
    # ``RAE.encode`` resizes to a square encoder side.
    image = weyl_randint(0, 256, (2, 3, side, side), dtype=torch.uint8)
    with _Ops() as ops:
        model.encode(image)
    assert ("aten::upsample_bicubic2d" in ops.names) is resized


def test_a_bfloat16_encoder_returns_bfloat16_tokens_off_its_table_grid() -> None:
    config = tiny().encoder
    assert config is not None
    encoder = config.make().to(torch.bfloat16)
    with torch.no_grad():
        tokens = encoder(torch.randn(2, 3, 8, 12))
    assert tokens.dtype == torch.bfloat16


def test_latent_norm_is_the_published_imagenet_stats() -> None:
    norm = RAE.Config().latent_norm
    assert isinstance(norm, ElementwiseLatentStats.Config)
    assert norm.eps == 1e-5
    assert isinstance(norm.stats, HubFile.Config)
    assert norm.stats.filename == "stats/dinov2/wReg_base/imagenet1k/stat.pt"


def test_rae_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="rae_config",
        config=RAE.Config(),
    )


def test_encode_refuses_a_float_image() -> None:
    with pytest.raises(TypeError, match="uint8"):
        tiny().make().encode(torch.rand(2, 3, 4, 5))


def test_config_needs_a_half() -> None:
    config = tiny()
    config.encoder = config.decoder = None
    with pytest.raises(
        ValueError,
        match=r"^RAE\.Config needs an encoder or a decoder\.$",
    ):
        config.latent_shape()
    with pytest.raises(ValueError, match=r"^RAE needs an encoder or a decoder\.$"):
        config.make()


def test_halves_load_their_checkpoints_and_load_reads_local_directories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Published names in, the same weights out, each half from its own file.

    The encoder file also holds a pooler, which the encoder never reads.
    """
    source = tiny().make()
    assert source.encoder is not None
    assert source.decoder is not None
    encoder_dir, decoder_dir = tmp_path / "encoder", tmp_path / "decoder"
    decoder_file = decoder_dir / "decoders/dinov2/wReg_base/ViTXL_n08/model.pt"
    decoder_file.parent.mkdir(parents=True)
    encoder_dir.mkdir()
    save_file(
        {
            **_published_encoder(source.encoder.state_dict()),
            "layernorm.weight": torch.ones(8),
            "layernorm.bias": torch.zeros(8),
            "pooler.dense.weight": torch.zeros(8, 6),
        },
        str(encoder_dir / "model.safetensors"),
    )
    torch.save(_published_decoder(source.decoder.state_dict()), decoder_file)
    config = tiny()
    assert config.encoder is not None
    assert config.decoder is not None
    config.encoder.checkpoint = LocalFile.Config(path=encoder_dir / "model.safetensors")
    config.decoder.checkpoint = LocalFile.Config(path=decoder_file)
    loaded = config.make()
    assert mismatches(source.state_dict(), actual=loaded.state_dict()) == []

    (encoder_dir / "config.json").write_text(
        json.dumps(_json("dinov2_with_registers_base_config.json")),
    )
    monkeypatch.setattr(RAE.Config, "make", _built_config)
    built = RAE.load(encoder_dir, decoder_dir)
    assert isinstance(built, RAE.Config)
    assert built.encoder is not None
    assert built.decoder is not None
    assert built.encoder.checkpoint == LocalFile.Config(
        path=encoder_dir / "model.safetensors",
    )
    assert built.decoder.checkpoint == LocalFile.Config(path=decoder_file)


def test_load_reads_each_hub_repository_at_its_own_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources: list[object] = []
    monkeypatch.setattr(
        "priml.model.ae.rae.read_json",
        partial(_published_encoder_config, sources),
    )
    monkeypatch.setattr(RAE.Config, "make", _built_config)
    built = RAE.load(
        "owner/encoder",
        "owner/decoder",
        encoder_revision="a" * 40,
        decoder_revision="b" * 40,
    )
    assert isinstance(built, RAE.Config)
    assert built.encoder is not None
    assert built.decoder is not None
    sources += [built.encoder.checkpoint, built.decoder.checkpoint]
    assert [
        (source.repo_id, source.revision)
        for source in sources
        if isinstance(source, HubFile.Config)
    ] == [("owner/encoder", "a" * 40)] * 2 + [("owner/decoder", "b" * 40)]


def test_encoder_refuses_a_final_norm_tensor_it_has_no_place_for(
    tmp_path: Path,
) -> None:
    config = tiny().encoder
    assert config is not None
    path = tmp_path / "model.safetensors"
    save_file(
        {
            **_published_encoder(config.make().state_dict()),
            "layernorm.extra": torch.zeros(8),
        },
        str(path),
    )
    config.checkpoint = LocalFile.Config(path=path)
    with pytest.raises(
        KeyError,
        match=r"^'No encoder parameter takes layernorm\.extra\.'$",
    ):
        config.make()


def _published_encoder(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Rename an :class:`RaeEncoder` state to the published DINOv2 names."""
    inverse = {v: k for k, v in _ENCODER_NAMES.items()}
    layer = {v: k for k, v in _ENCODER_LAYER_NAMES.items() if "_proj" not in k}
    out: dict[str, Tensor] = {}
    for key, tensor in _separate_projections(state).items():
        if key in inverse:
            out[inverse[key]] = tensor
            continue
        _, index, rest = key.split(".", 2)
        out[f"encoder.layer.{index}.{layer[rest]}"] = tensor
    return out


def _published_decoder(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Rename a :class:`Decoder` state to the published ViTMAE names."""
    layer = {v: k for k, v in _DECODER_LAYER_NAMES.items()}
    out: dict[str, Tensor] = {}
    for key, tensor in _separate_projections(state).items():
        name = key
        if key.startswith("decoder_layers."):
            _, index, rest = key.split(".", 2)
            name = f"decoder_layers.{index}.{layer[rest]}"
        out[name] = tensor
    return out


def _separate_projections(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """Split each fused projection of a :func:`tiny` half, which has two heads."""
    out: dict[str, Tensor] = {}
    for key, tensor in state.items():
        if ".proj_qkv." not in key:
            out[key] = tensor
            continue
        for role, part in zip(("query", "key", "value"), tensor.split(2), strict=True):
            out[key.replace("proj_qkv", role)] = part.flatten(0, 1).contiguous()
    return out


def _built_config(config: RAE.Config) -> RAE.Config:
    """Stand in for ``make``: return the config ``load`` built."""
    return config


def _published_encoder_config(
    sources: list[object],
    source: object,
) -> dict[str, object]:
    """Stand in for ``read_json``: record the source, return DINOv2's ``config.json``."""
    sources.append(source)
    return _json("dinov2_with_registers_base_config.json")


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
