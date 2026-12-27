"""Qwen4's packed rows: each row restarts, and nothing crosses between rows."""

from functools import partial
from pathlib import Path
from typing import Final, cast

import json

from configgle import Fig
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.nn import functional

import pytest
import torch

from priml.model.attention.gated_delta_net import GatedDeltaNet
from priml.model.attention.indexed_attention import IndexedAttention
from priml.model.custom_types import ChannelsInOutConfig
from priml.model.embedding import Embedding
from priml.model.hyper_connection import HyperConnectionBlock
from priml.model.linear import Linear
from priml.model.moe import MoE
from priml.model.norm import GroupedCenteredRMSNorm, RMSNormGated
from priml.model.ple import PerLayerEmbedding
from priml.model.special import TiedLinear
from priml.model.transformer.qwen4 import GatedSharedMoE, Qwen4
from priml.model.transformer.qwen4_weights import export_hf_state_dict
from priml.testing.bfb import fill_parameters
from priml.testing.qwen4 import hf_config, published_hf_config


EOS: Final = 3
"""The tiny configuration's end-of-text token."""

FIRST: Final = 17
"""The first packed row: past the indexer's two blocks of four, and the PLE
convolution's reach of 9, so a leak of either would reach the second row."""

SECOND: Final = 14
"""The second packed row."""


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
    assert isinstance(ours.proj_in, Embedding.Config)
    ours.proj_in.channels_in = published.channels_out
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
    assert ple.ngram.eos == EOS


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model_type": "qwen3_5_text"}, "Expected a Qwen4 MoE text config"),
        ({"hidden_act": "gelu"}, "Only the SwiGLU/silu"),
        ({"indexer_kv_heads": 2}, "reads one key head"),
        ({"rms_norm_eps": 0.0}, "rms_norm_eps must be finite"),
        ({"initializer_range": -1.0}, "initializer_range must be finite"),
        ({"layer_types": ["linear_attention"] * 3}, "one supported attention type"),
        ({"output_gate_type": "tanh"}, "Unsupported output_gate_type"),
    ],
)
def test_from_hf_refuses_an_unsupported_config(
    change: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        Qwen4.Config.from_hf(hf_config() | change)


def test_from_hf_refuses_a_nested_config_of_another_model() -> None:
    nested = hf_config() | {"model_type": "qwen3_5_text"}
    with pytest.raises(ValueError, match="model_type='qwen4_moe_text'"):
        Qwen4.Config.from_hf({"model_type": "qwen4_moe", "text_config": nested})


def test_the_model_refuses_a_cache_a_missing_embedding_or_a_writing_last_mixer() -> (
    None
):
    model = Qwen4.Config.from_hf(hf_config()).make()
    with pytest.raises(ValueError, match="keeps no cache"):
        model(_tokens(5, seed=0), cache=object())
    config = Qwen4.Config.from_hf(hf_config())
    config.proj_in = None
    with pytest.raises(ValueError, match="through its embedding"):
        config.make()(_tokens(5, seed=0))
    config = Qwen4.Config.from_hf(hf_config())
    config.norm.proj_inject = Linear.Config()
    with pytest.raises(ValueError, match="writes nothing back"):
        config.make()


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


def test_reset_parameters_resets_the_final_mixer() -> None:
    model = Qwen4.Config.from_hf(hf_config()).make()
    fill_parameters(model, std=0.5)
    model.reset_parameters()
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


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
