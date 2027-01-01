"""Muse Glimmer's goldens, its config parsing, and its packed and cached rows."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import json
import re

from safetensors.torch import save_file
from torch import Tensor
from treekle import ReadError

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.gated_attention import GatedAttention
from priml.model.attention.kernel import Sdpa
from priml.model.attention.kvcache import alloc_layer_cache
from priml.model.embedding import Embedding
from priml.model.linear import Linear
from priml.model.norm import RMSNorm
from priml.model.transformer.muse_glimmer import (
    MuseGlimmer,
    MuseGlimmerBlock,
    NormedEmbedding,
)
from priml.testing.bfb import fill_parameters, host_agnostic_numerics
from priml.testing.golden import (
    assert_pprint_golden,
    assert_tensor_golden,
    rng_fingerprint,
)
from priml.testing.muse_glimmer import HF_CONFIG, PUBLISHED_HF_CONFIG, hf_reference


_CWD: Final[Path] = Path(__file__).resolve().parent


def test_muse_glimmer_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="muse_glimmer",
        config=MuseGlimmer.Config.from_hf(HF_CONFIG),
    )


def test_muse_glimmer_traces_on_meta_and_places_on_the_accelerator() -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    parameters = sum(p.numel() for p in config.make().parameters())
    assert cost(config, torch.arange(13)[None]).params == parameters


def test_muse_glimmer_golden(regenerate_b4b: bool) -> None:
    # Everything goes by its checkpoint name, so a native tensor renamed or
    # registered elsewhere keeps the golden; a changed draw or result does not.
    config = MuseGlimmer.Config.from_hf(
        HF_CONFIG
        | {
            "vocab_size": 11,
            "hidden_size": 6,
            "intermediate_size": 5,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "sliding_window": 3,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [10_000.0, 0],
        },
    )
    plan = config.hf.make().plan(config)
    with host_agnostic_numerics():
        torch.manual_seed(0)
        model = config.make()
        state = model.state_dict()
        initial = {tensor.name: tensor.read(state).clone() for tensor in plan}
        record = {f"init/{name}": tensor for name, tensor in initial.items()}
        record["init/next_draws"] = rng_fingerprint()
        names = sorted(initial)
        sizes = [initial[name].numel() for name in names]
        filled = dict(
            zip(names, weyl_randn(sum(sizes)).mul(0.5).split(sizes), strict=True),
        )
        filled = {name: x.reshape(initial[name].shape) for name, x in filled.items()}
        model.load_state_dict(config.hf.make().remap(filled, config))
        tokens = torch.arange(2 * 7).reshape(2, 7) * 5 % 11
        logits = model(tokens)
        logits.square().sum().backward()
    record["logits"] = logits
    parameters = dict(model.named_parameters())
    gradients = {
        name: parameter.grad
        for name, parameter in parameters.items()
        if parameter.grad is not None
    }
    record |= {f"grad/{tensor.name}": tensor.read(gradients) for tensor in plan}
    assert_tensor_golden(
        _CWD / "testdata" / "muse_glimmer.pt",
        record,
        regenerate=regenerate_b4b,
    )


def test_packed_rows_score_as_each_row_alone_in_float64() -> None:
    # Rows longer than the window of five, whose positions each restart.
    model = _float64_model()
    rows = [torch.arange(9)[None], torch.arange(12, 19)[None]]
    positions = [torch.arange(row.shape[1])[None, :, None] for row in rows]
    packed = model(
        torch.cat(rows, dim=1),
        positions=torch.cat(positions, dim=1),
        cu_seqlens=torch.tensor([0, 9, 16], dtype=torch.int32),
    )
    # A leak across rows moves logits by 1e-2 or more; a matmul's rounding by 1e-15.
    torch.testing.assert_close(
        packed,
        torch.cat([model(row) for row in rows], dim=1),
        rtol=0,
        atol=1e-12,
    )


def test_positions_may_leave_out_the_axis_attention_reads() -> None:
    model = MuseGlimmer.Config.from_hf(HF_CONFIG).make()
    fill_parameters(model, std=0.5)
    tokens = torch.arange(26).reshape(2, 13)
    positions = torch.arange(3, 16).expand(2, 13)
    assert torch.equal(
        model(tokens, positions=positions),
        model(tokens, positions=positions.unsqueeze(-1)),
    )


def test_a_cached_continuation_scores_as_the_whole_row() -> None:
    model = _float64_model().eval()
    tokens = torch.arange(26).reshape(2, 13)
    cache = alloc_layer_cache(model, batch=2, max_seq=13)
    with torch.no_grad():
        chunks = [model(chunk, cache=cache) for chunk in tokens.split([7, 5, 1], dim=1)]
        whole = model(tokens)
    torch.testing.assert_close(torch.cat(chunks, dim=1), whole, rtol=0, atol=1e-12)


def test_config_defaults_are_the_published_checkpoint() -> None:
    # Every field but the widths, which a config states for itself, as Qwen3's does.
    ours = MuseGlimmer.Config()
    published = MuseGlimmer.Config.from_hf(PUBLISHED_HF_CONFIG)
    assert ours.channels_in == ours.channels_out == -1
    assert (published.channels_in, published.channels_out) == (6656, 202_048)
    ours.channels_in, ours.channels_out = published.channels_in, published.channels_out
    assert not ours.udiff(published, mode="fields", finalize=False)


def test_a_layer_slides_and_rotates_as_the_config_or_the_pattern_says() -> None:
    config = HF_CONFIG | {
        "num_hidden_layers": 5,
        "layer_types": [*["full_attention"] * 2, *["sliding_attention"] * 3],
        "layer_rope_theta": [0, 10_000.0, 0, 10_000.0, 10_000.0],
    }
    assert _kinds(config) == [(-1, False), (-1, True), (4, False), (4, True), (4, True)]
    # Unstated, every fourth layer back from the last is global, without positions.
    del config["layer_types"], config["layer_rope_theta"]
    pattern = [(4, True), (-1, False), *[(4, True)] * 3, (-1, False)]
    assert _kinds(config | {"num_hidden_layers": 6}) == pattern


def test_every_layer_takes_the_configs_dropout() -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG | {"attention_dropout": 0.25})
    assert [attention.dropout for attention in _attentions(config)] == [0.25] * 4


def test_the_embedding_normalizes_what_it_gathers() -> None:
    config = NormedEmbedding.Config(5, 3)
    config.norm = RMSNorm.Config(eps=1e-5)
    embedding = config.make()
    plain = Embedding.Config(5, 3).make()
    plain.load_state_dict(embedding.state_dict())
    tokens = torch.tensor([[4, 1]])
    expected = RMSNorm.Config(3, eps=1e-5).make()(plain(tokens))
    assert torch.equal(embedding(tokens), expected)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"model_type": "gemma2"},
            "Expected a Muse Glimmer text config, got 'gemma2'.",
        ),
        (
            {"hidden_activation": "gelu"},
            "Only the SwiGLU/silu architecture is supported.",
        ),
        ({"attention_bias": True}, "Attention projection biases are unsupported."),
        ({"tie_word_embeddings": True}, "Tied embeddings are unsupported."),
        (
            {"rope_parameters": {"rope_type": "yarn", "factor": 2.0}},
            "Only default rotary frequencies are supported.",
        ),
        (
            {"quantization_config": {"bits": 4}},
            "Quantized checkpoint configurations are unsupported.",
        ),
        ({"output_multiplier": 0.0}, "output_multiplier must be finite and positive."),
        (
            {"layer_types": ["sliding_attention"] * 3},
            "layer_types must name one supported attention type per layer.",
        ),
        (
            {"layer_types": [*["sliding_attention"] * 3, "linear_attention"]},
            "layer_types must name one supported attention type per layer.",
        ),
        (
            {"layer_rope_theta": [10_000.0, 10_000.0, 500.0, 0]},
            "layer_rope_theta must be 0 or rope_theta for every layer.",
        ),
        (
            {"layer_rope_theta": [10_000.0, 0]},
            "layer_rope_theta must be 0 or rope_theta for every layer.",
        ),
    ],
)
def test_from_hf_refuses_an_unsupported_config(
    change: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        MuseGlimmer.Config.from_hf(HF_CONFIG | change)


def test_from_hf_fills_what_a_config_leaves_out_as_hugging_face_does() -> None:
    text = HF_CONFIG | {"num_hidden_layers": 2}
    for name in (
        "layer_types",
        "layer_rope_theta",
        "rope_parameters",
        "hidden_activation",
        "rms_norm_eps",
        "post_norm_eps",
        "tie_word_embeddings",
    ):
        del text[name]
    whole = text | {"qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404}
    whole |= {
        "final_logit_softcapping": 20.0,
        "rms_norm_eps": 1e-5,
        "post_norm_eps": 1e-8,
        "initializer_range": 0.02,
        "attention_dropout": 0.0,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10_000.0},
    }
    for name in ("qk_scale_factor", "output_multiplier", "final_logit_softcapping"):
        del text[name]
    assert not MuseGlimmer.Config.from_hf(text).udiff(
        MuseGlimmer.Config.from_hf(whole),
        mode="fields",
    )


def test_load_reads_a_checkpoint_directory(tmp_path: Path) -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    native = config.make()
    fill_parameters(native, std=0.5)
    state = native.state_dict()
    checkpoint = {
        tensor.name: tensor.read(state).contiguous()
        for tensor in config.hf.make().plan(config)
    }
    checkpoint["model.vision_projection.weight"] = torch.zeros(2)
    embedding = "model.language_model.embed_tokens.weight"
    checkpoint[embedding] = checkpoint[embedding].bfloat16()
    save_file(checkpoint, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text(json.dumps(HF_CONFIG))
    loaded = MuseGlimmer.load(tmp_path)
    # The embedding's dtype is the checkpoint's: every other tensor takes it.
    for name, tensor in state.items():
        assert torch.equal(loaded.state_dict()[name], tensor.bfloat16()), name
    moved = MuseGlimmer.load(tmp_path, device="meta", dtype=torch.float32)
    assert {(p.dtype, p.device.type) for p in moved.parameters()} == {
        (torch.float32, "meta"),
    }


def test_load_refuses_a_config_json_that_is_no_object(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("[]")
    with pytest.raises(ReadError):
        MuseGlimmer.load(tmp_path)


def test_the_plan_names_every_text_tensor_of_the_reference() -> None:
    pytest.importorskip("transformers")
    reference = hf_reference().state_dict()
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    native = config.hf.make().remap(reference, config, non_text="discard")
    plan = config.hf.make().plan(config)
    assert {tensor.name for tensor in plan} == {
        name for name in reference if not name.startswith("model.vision_")
    }
    for tensor in plan:
        assert torch.equal(tensor.read(native), reference[tensor.name]), tensor.name


@pytest.mark.parametrize("prefix", ["model.language_model.", "model."])
def test_a_checkpoint_loads_back_every_native_tensor(prefix: str) -> None:
    config, state, checkpoint = _native_checkpoint(prefix)
    mapped = config.hf.make().remap(checkpoint, config)
    assert mapped.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name
    # A tensor stored whole is the checkpoint's own, uncopied.
    assert mapped["proj_in.weight"] is checkpoint[f"{prefix}embed_tokens.weight"]


def test_fused_attention_inputs_load_from_the_same_checkpoint() -> None:
    config, state, checkpoint = _native_checkpoint()
    for attention in _attentions(config):
        attention.proj_qkv = Linear.Config()
    mapped = config.hf.make().remap(checkpoint, config)
    for layer in range(4):
        base = f"blocks.{layer}.attn.proj_"
        expected = torch.cat([state[f"{base}{name}.weight"] for name in "qkv"])
        assert torch.equal(mapped[f"{base}qkv.weight"], expected)
    fused, apart = config.make(), _native_checkpoint()[0].make()
    fused.load_state_dict(mapped)
    apart.load_state_dict(state)
    tokens = torch.arange(26).reshape(2, 13)
    torch.testing.assert_close(fused(tokens), apart(tokens))


def test_vision_tensors_load_only_when_discarded() -> None:
    config, state, checkpoint = _native_checkpoint()
    for subtree in ("vision_tower.ln_pre", "vision_adapter.fc1", "vision_projection"):
        extended = checkpoint | {f"model.{subtree}.weight": torch.zeros(2)}
        with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
            config.hf.make().remap(extended, config)
        assert config.hf.make().remap(extended, config, non_text="discard").keys() == (
            state.keys()
        )


def test_malformed_checkpoints_are_refused() -> None:
    config, _, checkpoint = _native_checkpoint()
    with pytest.raises(ValueError, match="exactly one embed_tokens"):
        config.hf.make().remap({}, config)
    gate = "model.language_model.layers.0.mlp.gate_proj.weight"
    with pytest.raises(ValueError, match=r"gate_proj.weight has shape \(3, 16\)"):
        config.hf.make().remap(checkpoint | {gate: torch.zeros(3, 16)}, config)
    del checkpoint[gate]
    with pytest.raises(ValueError, match=f"Missing checkpoint weight: {gate}"):
        config.hf.make().remap(checkpoint, config)


def test_the_plan_refuses_a_parameter_hugging_face_does_not_hold() -> None:
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    config.block = [Linear.Config()]
    with pytest.raises(ValueError, match=r"MuseGlimmer has no blocks\.0\.weight"):
        config.hf.make().plan(config)


def _kinds(config: dict[str, object]) -> list[tuple[int, bool]]:
    """Return each layer's window and whether it rotates."""
    return [
        (attention.window, attention.rope is not None)
        for attention in _attentions(MuseGlimmer.Config.from_hf(config))
    ]


def _float64_model() -> MuseGlimmer:
    """Return the filled model in float64 throughout."""
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    # The default kernel takes its softmax in float32, whose rounding can turn a matmul's
    # 1e-16 into 1e-7: whether it does depends on the CPU (AVX2 does, AVX-512 does not).
    for attention in _attentions(config):
        attention.attn_kernel = Sdpa.Config()
    model = config.make().to(torch.float64)
    fill_parameters(model, std=0.5)
    return model


def _attentions(config: MuseGlimmer.Config) -> list[GatedAttention.Config]:
    """Return each layer's attention."""
    assert isinstance(config.block, list)
    attentions: list[GatedAttention.Config] = []
    for block in config.block:
        assert isinstance(block, MuseGlimmerBlock.Config)
        assert isinstance(block.attn, GatedAttention.Config)
        attentions.append(block.attn)
    return attentions


def _native_checkpoint(
    prefix: str = "model.language_model.",
) -> tuple[MuseGlimmer.Config, dict[str, Tensor], dict[str, Tensor]]:
    """Return the tiny config, random native weights, and their checkpoint."""
    config = MuseGlimmer.Config.from_hf(HF_CONFIG)
    native = config.make()
    fill_parameters(native, std=0.5)
    state = native.state_dict()
    config.hf.prefix = prefix
    plan = config.hf.make().plan(config)
    return config, state, {tensor.name: tensor.read(state) for tensor in plan}


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
