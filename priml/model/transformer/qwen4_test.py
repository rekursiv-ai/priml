"""Qwen4's goldens, its config parsing, and packed rows that each restart."""

from functools import partial
from pathlib import Path
from typing import Final, cast

import json
import re

from configgle import Fig
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional
from treekle import ReadError

import pytest
import torch

from priml.cost import cost
from priml.math.probability import weyl_randn
from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.attention.indexed_attention import IndexedAttention
from priml.model.custom_types import ChannelsInOutConfig
from priml.model.embedding import Embedding
from priml.model.hyper_connection import HyperConnectionBlock, HyperConnectionMixer
from priml.model.linear import Linear
from priml.model.moe import MoE, SigmoidRouter, SoftmaxRouter
from priml.model.norm import GroupedCenteredRMSNorm, RMSNormGated
from priml.model.ple import HashedNgramEmbedding, PerLayerEmbedding
from priml.model.special import TiedLinear
from priml.model.state_dict import (
    export_hf_plan,
    export_hf_state_dict,
    remap_hf_state_dict,
)
from priml.model.transformer.qwen4 import GatedSharedMoE, Qwen4
from priml.testing.bfb import fill_parameters, host_agnostic_numerics
from priml.testing.golden import (
    assert_pprint_golden,
    assert_tensor_golden,
    rng_fingerprint,
)
from priml.testing.qwen4 import hf_config, hf_reference, published_hf_config


_CWD: Final[Path] = Path(__file__).resolve().parent

EOS: Final = 3
"""The tiny configuration's end-of-text token."""

FIRST: Final = 17
"""The first packed row: past the indexer's two blocks of four, and the PLE
convolution's reach of 9, so a leak of either would reach the second row."""

SECOND: Final = 14
"""The second packed row."""


def test_qwen4_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="qwen4",
        config=Qwen4.Config.from_hf(hf_config()),
    )


def test_gated_shared_moe_config_pprint(regenerate_golden: bool) -> None:
    assert_pprint_golden(
        regenerate=regenerate_golden,
        test_file=__file__,
        name="gated_shared_moe",
        config=GatedSharedMoE.Config(6),
    )


def test_qwen4_traces_on_meta_and_places_on_the_accelerator() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    parameters = sum(p.numel() for p in config.make().parameters())
    assert cost(config, _tokens(13, seed=0)).params == parameters


def test_qwen4_golden(regenerate_b4b: bool) -> None:
    # Everything goes by its checkpoint name: the initial draw, the weights the
    # forward runs on, the gradients. A native tensor renamed or registered
    # elsewhere then keeps the golden; a changed draw or result does not.
    config = Qwen4.Config.from_hf(_golden_hf_config())
    with host_agnostic_numerics():
        torch.manual_seed(0)
        model = config.make()
        initial = export_hf_state_dict(model.state_dict(), config)
        record = {f"init/{name}": tensor.clone() for name, tensor in initial.items()}
        record["init/next_draws"] = rng_fingerprint()
        offset = 0
        values = weyl_randn(sum(tensor.numel() for tensor in initial.values()))
        for name in sorted(initial):
            if initial[name].is_floating_point():
                count = initial[name].numel()
                filled = values[offset : offset + count].reshape(initial[name].shape)
                initial[name] = filled * 0.5
                offset += count
        model.load_state_dict(remap_hf_state_dict(initial, config))
        tokens = torch.arange(2 * 9).reshape(2, 9) * 5 % 7 + 4
        tokens[:, 3] = EOS
        logits = model(tokens)
        packed = model(
            tokens.reshape(1, -1)[:, :12],
            cu_seqlens=torch.tensor([0, 7, 12]),
        )
        (logits.square().sum() + packed.square().sum()).backward()
    gradients = model.state_dict(keep_vars=True)
    for name, tensor in gradients.items():
        gradients[name] = (
            torch.zeros_like(tensor) if tensor.grad is None else tensor.grad
        )
    record |= {"logits": logits, "packed": packed}
    record |= {
        f"grad/{name}": gradient
        for name, gradient in export_hf_state_dict(gradients, config).items()
        if gradient.is_floating_point()
    }
    assert_tensor_golden(
        _CWD / "testdata" / "qwen4.pt",
        record,
        regenerate=regenerate_b4b,
    )


def test_a_packed_row_reads_nothing_from_the_row_before() -> None:
    # One expert: routing then cannot depend on the other row's tokens.
    config = Qwen4.Config.from_hf(
        {**hf_config(), "num_experts": 1, "num_experts_per_tok": 1},
    )
    model = config.make()
    # Filled: the PLE convolution starts at zero, which would hide a leak through it.
    fill_parameters(model, std=0.5)
    second = _tokens(SECOND, seed=2)
    bounds = torch.tensor([0, FIRST, FIRST + SECOND], dtype=torch.int32)
    embedded: list[Tensor] = []
    assert isinstance(model.proj_in, nn.Module)
    hook = model.proj_in.register_forward_hook(partial(_kept, embedded))
    logits = [
        model(torch.cat((_tokens(FIRST, seed=seed), second), dim=-1), cu_seqlens=bounds)
        for seed in (0, 1)
    ]
    hook.remove()
    assert torch.equal(logits[0][:, FIRST:], logits[1][:, FIRST:])
    logits[0][:, FIRST:].square().sum().backward()
    gradient = embedded[0].grad
    assert gradient is not None
    assert torch.equal(gradient[:, :FIRST], torch.zeros_like(gradient[:, :FIRST]))
    assert gradient[:, FIRST:].abs().sum() > 0


def test_packed_rows_score_as_each_row_alone_in_float64() -> None:
    # A matmul rounds a row by how many rows share its operand. Measured packed
    # against alone in float64: 0 on macOS (Accelerate); at most 1.3e-15 on Linux
    # x86 over 24 row pairs and fills, logits near 4. A leak across rows moves
    # logits by 1e-2 or more, so a bound of 1e-12 separates the two.
    model = Qwen4.Config.from_hf(hf_config()).make().to(torch.float64)
    fill_parameters(model, std=0.5)
    rows = [_tokens(FIRST, seed=0), _tokens(SECOND + 8, seed=1)]
    packed = model(
        torch.cat(rows, dim=-1),
        cu_seqlens=torch.tensor([0, FIRST, FIRST + SECOND + 8], dtype=torch.int32),
    )
    torch.testing.assert_close(
        packed,
        torch.cat([model(row) for row in rows], dim=-2),
        rtol=0,
        atol=1e-12,
    )


def test_config_defaults_are_the_published_checkpoint() -> None:
    # Every field but the widths, which a config states for itself, as Qwen3's does.
    ours, published = Qwen4.Config(), Qwen4.Config.from_hf(published_hf_config())
    assert ours.channels_in == ours.channels_out == -1
    ours.channels_in, ours.channels_out = published.channels_in, published.channels_out
    layers = [_layers(ours), _layers(published)]
    ours.block = published.block = list[ChannelsInOutConfig]()
    assert ours.pformat(finalize=False) == published.pformat(finalize=False)
    # A layer's index sets only its kind, so one layer of each kind covers every
    # field; printing all forty takes 140 ms.
    kinds = [[(type(block.attn), block.ple is None) for block in x] for x in layers]
    assert kinds[0] == kinds[1]
    for index in sorted(kinds[0].index(kind) for kind in set(kinds[0])):
        ours_layer, published_layer = (x[index].pformat(finalize=False) for x in layers)
        assert ours_layer == published_layer


def test_from_hf_reads_a_conditional_generation_config() -> None:
    # The published layout: the text config nested, the tie flag outside it, and
    # layer types and the end-of-text token as lists.
    text = hf_config() | {"eos_token_id": [EOS, 5], "output_gate_type": "silu"}
    del text["layer_types"]
    config = Qwen4.Config.from_hf(
        {"model_type": "qwen4_moe", "text_config": text, "tie_word_embeddings": True},
    )
    assert isinstance(config.proj_out, TiedLinear.Config)
    assert isinstance(config.block, list)
    blocks = [b for b in config.block if isinstance(b, HyperConnectionBlock.Config)]
    kinds = [type(block.attn) for block in blocks]
    assert kinds == [*[GatedDeltaNet.Config] * 3, IndexedAttention.Config]
    delta = blocks[0].attn
    assert isinstance(delta, GatedDeltaNet.Config)
    assert isinstance(delta.norm, RMSNormGated.Config)
    assert delta.norm.activation is functional.silu
    ple = blocks[1].ple
    assert isinstance(ple, PerLayerEmbedding.Config)
    assert isinstance(ple.ngram, HashedNgramEmbedding.Config)
    assert ple.ngram.eos == EOS


def test_the_vocabulary_and_the_streams_reach_every_layer_that_states_none() -> None:
    config = Qwen4.Config.from_hf(hf_config() | {"ple_layer_ids": [1, 2]})
    config.channels_out = 71
    config.num_streams = 3
    first, second, *_ = _layers(config)
    assert isinstance(second.ple, PerLayerEmbedding.Config)
    assert isinstance(second.ple.ngram, HashedNgramEmbedding.Config)
    second.ple.ngram.num_tokens = 97
    second.ple.num_streams = 5
    config = config.copy_tree().finalize()
    assert isinstance(config.proj_in, Embedding.Config)
    assert config.proj_in.channels_in == 71
    assert isinstance(config.norm, HyperConnectionMixer.Config)
    assert config.norm.num_streams == 3
    first, second, *_ = _layers(config)
    assert first.num_streams == second.num_streams == 3
    sizes: list[tuple[int, int]] = []
    for ple in (first.ple, second.ple):
        assert isinstance(ple, PerLayerEmbedding.Config)
        assert isinstance(ple.ngram, HashedNgramEmbedding.Config)
        sizes.append((ple.ngram.num_tokens, ple.num_streams))
    assert sizes == [(71, 3), (97, 5)]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"model_type": "qwen3_5_text"},
            "Expected a Qwen4 MoE text config, got 'qwen3_5_text'.",
        ),
        ({"hidden_act": "gelu"}, "Only the SwiGLU/silu architecture is supported."),
        ({"indexer_kv_heads": 2}, "The block indexer reads one key head."),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps must be finite and positive."),
        ({"initializer_range": -1.0}, "initializer_range must be finite and positive."),
        (
            {"layer_types": ["linear_attention"] * 3},
            "layer_types must name one supported attention type per layer.",
        ),
        ({"output_gate_type": "tanh"}, "Unsupported output_gate_type 'tanh'."),
        (
            {"quantization_config": {"bits": 4}},
            "Quantized checkpoint configurations are unsupported.",
        ),
        (
            {"output_router_logits": True},
            (
                "output_router_logits trains with a load-balancing loss, which the loader "
                "does not wire."
            ),
        ),
        ({"ple_layer_ids": [2, 5]}, "ple_layer_ids must lie in [1, 4]; got [5]."),
        ({"ple_layer_ids": [0]}, "ple_layer_ids must lie in [1, 4]; got [0]."),
        (
            {"layer_types": None, "full_attention_interval": 0},
            "full_attention_interval must be positive.",
        ),
        (
            {"linear_num_value_heads": 3},
            "linear_num_value_heads must be a multiple of linear_num_key_heads.",
        ),
    ],
)
def test_from_hf_refuses_an_unsupported_config(
    change: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        Qwen4.Config.from_hf(hf_config() | change)


def test_from_hf_reads_an_indexed_layer_under_either_name() -> None:
    # A checkpoint says "full_attention"; a config Hugging Face saves, "indexed_...".
    saved = ["linear_attention"] * 3 + ["indexed_attention"]
    config = Qwen4.Config.from_hf(hf_config() | {"layer_types": saved})
    assert not Qwen4.Config.from_hf(hf_config()).udiff(config, mode="fields")


def test_from_hf_fills_what_a_config_leaves_out_as_hugging_face_does() -> None:
    text = hf_config()
    for name in (
        "indexer_kv_heads",
        "norm_topk_prob",
        "split_ngram_parts",
        "output_gate_type",
        "rms_norm_eps",
    ):
        del text[name]
    first, second, *_ = _layers(Qwen4.Config.from_hf(text))
    assert isinstance(first.attn, GatedDeltaNet.Config)
    assert isinstance(first.attn.norm, RMSNormGated.Config)
    assert first.attn.norm.activation is functional.silu
    assert first.attn.norm.eps == 1e-6
    assert isinstance(first.ffn, GatedSharedMoE.Config)
    assert isinstance(first.ffn.router, SoftmaxRouter.Config)
    assert first.ffn.router.norm_topk_prob is True
    assert isinstance(second.ple, PerLayerEmbedding.Config)
    assert isinstance(second.ple.ngram, HashedNgramEmbedding.Config)
    assert (second.ple.ngram.table_shards, second.ple.ngram.seed) == (512, 1234)
    del text["ple_layer_ids"]
    assert all(block.ple is None for block in _layers(Qwen4.Config.from_hf(text)))


def test_from_hf_reads_the_hash_seed_the_router_and_a_ple_on_the_last_layer() -> None:
    change = {"seed": 77, "norm_topk_prob": False, "ple_layer_ids": [4]}
    *_, last = _layers(Qwen4.Config.from_hf(hf_config() | change))
    assert isinstance(last.ple, PerLayerEmbedding.Config)
    assert isinstance(last.ple.ngram, HashedNgramEmbedding.Config)
    assert last.ple.ngram.seed == 77
    assert isinstance(last.ffn, GatedSharedMoE.Config)
    assert isinstance(last.ffn.router, SoftmaxRouter.Config)
    assert last.ffn.router.norm_topk_prob is False


def test_a_layer_of_another_kind_is_told_no_vocabulary() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    config.block = [Linear.Config()]
    finalized = config.copy_tree().finalize()
    assert isinstance(finalized.block, list)
    assert [type(block) for block in finalized.block] == [Linear.Config]


def test_from_hf_refuses_a_nested_config_of_another_model() -> None:
    nested = hf_config() | {"model_type": "qwen3_5_text"}
    with pytest.raises(ValueError, match="model_type='qwen4_moe_text'"):
        Qwen4.Config.from_hf({"model_type": "qwen4_moe", "text_config": nested})


def test_from_hf_refuses_quantization_stated_beside_the_text_config() -> None:
    config = {"model_type": "qwen4_moe", "text_config": hf_config()}
    with pytest.raises(ValueError, match="Quantized checkpoint"):
        Qwen4.Config.from_hf(config | {"quantization_config": {"bits": 4}})


def test_from_hf_numbers_ple_layers_by_depth_whatever_order_they_are_listed_in() -> (
    None
):
    # Hugging Face sorts the ids; a PLE layer's number seeds its hash.
    config = Qwen4.Config.from_hf(hf_config() | {"ple_layer_ids": [3, 2, 3]})
    ples = [block.ple for block in _layers(config)]
    assert [
        ple.ngram.layer
        if isinstance(ple, PerLayerEmbedding.Config)
        and isinstance(ple.ngram, HashedNgramEmbedding.Config)
        else None
        for ple in ples
    ] == [None, 0, 1, None]


def test_the_model_refuses_a_cache_or_a_missing_embedding() -> None:
    model = Qwen4.Config.from_hf(hf_config()).make()
    with pytest.raises(ValueError, match="keeps no cache"):
        model(_tokens(5, seed=0), cache=object())
    config = Qwen4.Config.from_hf(hf_config())
    config.proj_in = None
    with pytest.raises(ValueError, match="through its embedding"):
        config.make()(_tokens(5, seed=0))


def test_load_reads_a_checkpoint_directory(tmp_path: Path) -> None:
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    fill_parameters(native, std=0.5)
    state = export_hf_state_dict(native.state_dict(), config)
    save_file(
        {**state, "mtp.fc.weight": torch.zeros(2)},
        tmp_path / "model.safetensors",
    )
    (tmp_path / "config.json").write_text(json.dumps(hf_config()))
    loaded = Qwen4.load(tmp_path)
    for name, tensor in native.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], tensor), name
    tokens = _tokens(13, seed=0)
    assert torch.equal(loaded(tokens), native(tokens))
    moved = Qwen4.load(tmp_path, device="meta", dtype=torch.bfloat16)
    assert {(p.dtype, p.device.type) for p in moved.parameters()} == {
        (torch.bfloat16, "meta"),
    }
    # The embedding's dtype is the checkpoint's: every other tensor takes it.
    embedding = "model.language_model.embed_tokens.weight"
    save_file(
        {**state, embedding: state[embedding].bfloat16()},
        tmp_path / "model.safetensors",
    )
    assert {p.dtype for p in Qwen4.load(tmp_path).parameters()} == {torch.bfloat16}


def test_load_refuses_a_config_json_that_is_no_object(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("[]")
    with pytest.raises(ReadError):
        Qwen4.load(tmp_path)


def test_from_checkpoint_takes_the_checkpoints_own_tensors() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    state = export_hf_state_dict(config.make().state_dict(), config)
    model = Qwen4.from_checkpoint(config, state, non_text="reject")
    head = model.get_parameter("proj_out.weight")
    assert head.data_ptr() == state["lm_head.weight"].data_ptr()
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        Qwen4.from_checkpoint(
            config,
            state | {"mtp.fc.weight": torch.zeros(2)},
            non_text="reject",
        )


def test_reset_parameters_resets_the_final_mixer() -> None:
    model = Qwen4.Config.from_hf(hf_config()).make()
    fill_parameters(model, std=0.5)
    model.reset_parameters()
    assert isinstance(model.norm, HyperConnectionMixer)
    assert isinstance(model.norm.norm, GroupedCenteredRMSNorm)
    assert not model.norm.norm.weight.any()


def test_gated_shared_moe_keeps_moe_load_balancing_and_runs_without_shared() -> None:
    config = GatedSharedMoE.Config(16)
    config.router.num_experts = 3
    config.router.top_k = 2
    config.num_shared_experts = 0
    config.aux_loss_weight = 0.01
    moe = config.make()
    fill_parameters(moe, std=0.5)
    moe.train()
    x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(0))
    routed = moe(x)
    assert moe.aux_loss > 0
    plain = MoE.Config(16)
    plain.router = config.router.copy_tree()
    plain.expert = config.expert.copy_tree()
    plain.aux_loss_weight = config.aux_loss_weight
    reference = plain.make()
    reference.load_state_dict(
        {k: v for k, v in moe.state_dict().items() if not k.startswith("shared_gate")},
    )
    reference.train()
    assert torch.equal(routed, reference(x))


def test_gated_shared_moe_gates_the_sum_of_its_shared_experts() -> None:
    config = GatedSharedMoE.Config(16)
    config.router.num_experts = 3
    config.router.top_k = 2
    config.num_shared_experts = 2
    moe = config.make()
    fill_parameters(moe, std=0.5)
    x = torch.randn(7, 16, generator=torch.Generator().manual_seed(0))
    first, second = moe.shared_experts
    weights, indices, _ = moe.router(x)
    routed = moe._dispatch_routed(x, weights, indices, 7)
    gate = torch.sigmoid(moe.shared_gate(x))
    shared = cast(Tensor, first(x)) + cast(Tensor, second(x))
    assert torch.equal(moe(x), routed + gate * shared)


class _ThreesKernel:
    """Answers 3 for every feature in place of the routed experts."""

    class Config(Fig["_ThreesKernel"]):
        pass

    def __init__(self, config: Config) -> None:
        del config

    def bind(self, experts: nn.ModuleList, /) -> None:
        del experts

    def __call__(
        self,
        x: Tensor,
        weights: Tensor,
        indices: Tensor,
        /,
        **kwargs: object,
    ) -> Tensor:
        del weights, indices, kwargs
        return torch.full_like(x, 3.0)


def test_gated_shared_moe_runs_its_routed_experts_through_the_kernel() -> None:
    config = GatedSharedMoE.Config(16)
    config.router.num_experts = 3
    config.router.top_k = 2
    config.num_shared_experts = 0
    config.experts_kernel = _ThreesKernel.Config()
    x = torch.randn(2, 5, 16, generator=torch.Generator().manual_seed(0))
    assert torch.equal(config.make()(x), torch.full_like(x, 3.0))


def _golden_hf_config() -> dict[str, object]:
    """Return ``hf_config`` small enough for a 32 KB golden, its widths still apart."""
    return hf_config() | {
        "vocab_size": 11,
        "hidden_size": 6,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 3,
        "linear_value_head_dim": 2,
        "linear_conv_kernel_dim": 3,
        "moe_intermediate_size": 5,
        "shared_expert_intermediate_size": 7,
        "num_experts": 3,
        "hc_count": 3,
        "hc_lowrank": 2,
        "ple_layer_ids": [1],
        "ple_embed_dim": 8,
        "ple_conv_kernel_size": 2,
        "ngram_vocab_size_base": 13,
        "indexer_head_dim": 10,
        "indexer_budget": 2,
        "indexer_compress_ratio": 2,
    }


def _layers(config: Qwen4.Config) -> list[HyperConnectionBlock.Config]:
    """Return a config's layers."""
    assert isinstance(config.block, list)
    blocks: list[HyperConnectionBlock.Config] = []
    for block in config.block:
        assert isinstance(block, HyperConnectionBlock.Config)
        blocks.append(block)
    return blocks


def _kept(
    embedded: list[Tensor],
    module: nn.Module,
    args: tuple[object, ...],
    output: Tensor,
) -> None:
    """Keep the embedding's output and its gradient."""
    del module, args
    output.retain_grad()
    embedded.append(output)


def _tokens(length: int, *, seed: int) -> Tensor:
    """Return one row of random tokens with an end-of-text a third of the way in."""
    tokens = torch.randint(
        4,
        67,
        (1, length),
        generator=torch.Generator().manual_seed(seed),
    )
    tokens[:, length // 3] = EOS
    return tokens


TEXT: Final = "model.language_model."
"""The published checkpoint's text prefix."""

SHARDS: Final = 2
"""The tiny configuration's ``split_ngram_parts``."""


def test_export_writes_the_published_checkpoint_layout() -> None:
    # The in-memory reference holds one n-gram table; the checkpoint, its chunks.
    reference = hf_reference()
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    native.load_state_dict(remap_hf_state_dict(reference.state_dict(), config))
    exported = export_hf_state_dict(native.state_dict(), config)
    expected: dict[str, Tensor] = {}
    for name, tensor in reference.state_dict().items():
        renamed = name.replace("model.", TEXT, 1)
        if name.endswith("ngram_embedding.weight"):
            stem = renamed.removesuffix(".weight")
            for index, chunk in enumerate(tensor.chunk(SHARDS)):
                expected[f"{stem}.shard_{index}.weight"] = chunk
        else:
            expected[renamed] = tensor
    assert list(exported) == [source.name for source in export_hf_plan(config)]
    assert exported.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(exported[name], tensor), name


def test_a_checkpoint_loads_back_every_native_tensor() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make()
    fill_parameters(native, std=0.5)
    state = native.state_dict()
    mapped = remap_hf_state_dict(export_hf_state_dict(state, config), config)
    assert mapped.keys() == state.keys()
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_each_layers_whole_table_loads_into_its_own() -> None:
    # An in-memory model holds one table a PLE layer, where a checkpoint holds chunks.
    config = Qwen4.Config.from_hf(hf_config() | {"ple_layer_ids": [1, 2]})
    native = config.make()
    fill_parameters(native, std=0.5)
    state = native.state_dict()
    chunked = export_hf_state_dict(state, config)
    whole = {name: x for name, x in chunked.items() if ".shard_" not in name}
    for layer in (0, 1):
        table = f"{TEXT}layers.{layer}.ple.ple_embedding.ngram_embedding"
        whole[f"{table}.weight"] = torch.cat(
            [chunked[f"{table}.shard_{index}.weight"] for index in range(SHARDS)],
        )
    mapped = remap_hf_state_dict(whole, config)
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_the_maps_take_a_prefix_and_copy_no_whole_tensor() -> None:
    config = Qwen4.Config.from_hf(
        hf_config() | {"num_experts": 2, "num_experts_per_tok": 1},
    )
    state = config.make().state_dict()
    exported = export_hf_state_dict(state, config, prefix="model.")
    assert "model.embed_tokens.weight" in exported
    assert exported["model.layers.0.mlp.experts.down_proj"].shape == (2, 16, 12)
    mapped = remap_hf_state_dict(exported, config)
    assert mapped["proj_out.weight"] is exported["lm_head.weight"]
    for name, tensor in state.items():
        assert torch.equal(mapped[name], tensor), name


def test_vision_and_mtp_tensors_load_only_when_discarded() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    state = export_hf_state_dict(config.make().state_dict(), config)
    state |= {
        "mtp.fc.weight": torch.zeros(2),
        "model.visual.patch.weight": torch.zeros(3),
    }
    with pytest.raises(ValueError, match="Unexpected checkpoint weights"):
        remap_hf_state_dict(state, config)
    assert remap_hf_state_dict(state, config, non_text="discard").keys() == (
        config.make().state_dict().keys()
    )


def test_malformed_checkpoints_are_refused() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    state = export_hf_state_dict(config.make().state_dict(), config)
    with pytest.raises(ValueError, match="Unsupported non_text policy"):
        remap_hf_state_dict(state, config, non_text="keep")
    with pytest.raises(ValueError, match="exactly one embed_tokens"):
        remap_hf_state_dict({}, config)
    missing = dict(state)
    del missing[f"{TEXT}layers.0.mlp.gate.weight"]
    with pytest.raises(ValueError, match="Missing checkpoint weight"):
        remap_hf_state_dict(missing, config)
    resized = state | {"lm_head.weight": torch.zeros(3, 16)}
    with pytest.raises(ValueError, match=r"lm_head.weight has shape \(3, 16\)"):
        remap_hf_state_dict(resized, config)
    experts = f"{TEXT}layers.0.mlp.experts.down_proj"
    quantized = state | {experts: state[experts].to(torch.int8)}
    with pytest.raises(ValueError, match="must be an unquantized floating-point"):
        remap_hf_state_dict(quantized, config)
    offsets = f"{TEXT}layers.1.ple.ple_embedding.ngram_heads_offsets"
    rounded = state | {offsets: state[offsets].float()}
    with pytest.raises(ValueError, match="offsets must be an integer tensor"):
        remap_hf_state_dict(rounded, config)


def test_export_refuses_a_tensor_it_cannot_name() -> None:
    config = Qwen4.Config.from_hf(hf_config())
    native = config.make().state_dict()
    with pytest.raises(ValueError, match="Unexpected native weights"):
        export_hf_state_dict(native | {"extra": torch.zeros(2)}, config)
    # A sigmoid router's correction bias has no Hugging Face Qwen4 name.
    assert isinstance(config.block, list)
    block = config.block[0]
    assert isinstance(block, HyperConnectionBlock.Config)
    moe = block.ffn
    assert isinstance(moe, GatedSharedMoE.Config)
    router = SigmoidRouter.Config()
    router.num_experts = moe.router.num_experts
    router.top_k = moe.router.top_k
    moe.router = router
    with pytest.raises(
        ValueError,
        match=r"Qwen4 has no blocks\.0\.ffn\.router\.e_score",
    ):
        export_hf_plan(config)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
