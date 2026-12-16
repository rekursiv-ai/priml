"""Every CASMI network that is not a promoted architecture, checked together."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast, override

import itertools
import math
import re
import warnings

from configgle import InlineConfig
from torch import Tensor, nn
from torch.nn import functional
from torch.utils._python_dispatch import TorchDispatchMode

import pytest
import torch

from priml.baselines.casmi2026.isolated import SIMULATOR_HYDROGEN_MASS
from priml.baselines.casmi2026.model import (
    Block,
    Breakpoints,
    Decoder,
    DreamAttention,
    DreamBackbone,
    DreamEncoder,
    DreamFFN,
    DreamsFP,
    Encoder,
    FormulaEncoding,
    FourierFeatures,
    FPNet,
    FragmentAttention,
    FragmentBlock,
    GenerationBatch,
    Glacier,
    GlacierBatch,
    GlacierOutput,
    GraphConditions,
    GraphGenerator,
    GraphInput,
    GraphIntensity,
    IntensityBatch,
    MolecularGraph,
    MoleculeEncoder,
    MoleculeMLP,
    PackedAttention,
    PeakAttention,
    ReleasedModel,
    SecondFPNet,
    SinEmb,
    Slots,
    feed_forward,
    fragment_feed_forward,
    intensity_ggnn,
    pad_atoms,
    precise_float,
    rectified_stack,
    released_ggnn,
    released_graphormer,
    released_swiglu,
    size_stack,
)
from priml.baselines.casmi2026.testing import float32_comparands, set_heads
from priml.cost import cost
from priml.model.attention.kernel import SdpaFused, SdpaNaive
from priml.model.embedding import Embedding
from priml.model.ggnn import GraphBatch, count_edge_types
from priml.model.graphormer import GraphBlock
from priml.model.linear import Linear
from priml.model.norm import LayerNorm
from priml.model.sequential import Sequential
from priml.model.special import Activation, Dropout, Identity
from priml.model.swiglu import SwiGLU, gelu, relu
from priml.model.transformer.block import TransformerBlock
from priml.testing.bfb import host_agnostic_numerics
from priml.testing.devices import Unchecked, assert_forward_placed
from priml.testing.golden import assert_tensor_golden, mismatches, rng_fingerprint


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from _typeshed import DataclassInstance
    from torch._ops import OpOverload


_CWD: Final[Path] = Path(__file__).resolve().parent


def tiny_model() -> FPNet.Config:
    """Preserve the reference recipe while reducing every configurable geometry."""
    config = FPNet.Config()
    config.channels_hidden = 8
    config.channels_out = 7
    config.num_layers = 1  # The golden holds one complete block.
    set_heads(config.block.attn, 2)
    config.adduct.channels_in = 11
    config.head.channels_hidden = 9
    config.head_elements.channels_hidden = 10
    config.head_elements.channels_out = 6
    return config


def inputs() -> tuple[Tensor, ...]:
    """Construct three distinct spectra with five peak slots and both polarities."""
    mz = torch.arange(15, dtype=torch.float32).reshape(3, 5) + 20
    return (
        mz,
        torch.arange(15, dtype=torch.float32).reshape(3, 5) / 15,
        torch.tensor([[False] * 5, [False, False, True, True, True], [False] * 5]),
        torch.tensor([100.0, 200.0, 30.0]),
        torch.tensor([0, 2, 4]),
        torch.tensor([10.0, 0.0, 30.0]),
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([0.25, 0.5, 1.0]),
        torch.tensor([1.0, -1.0, 1.0]),
    )


def released_record(model: ReleasedModel) -> dict[str, Tensor]:
    """Record every weight under its released name and the generator position."""
    record = {
        f"released/{name}": value.clone()
        for name, value in model.released_state().items()
    }
    record["initial/rng"] = rng_fingerprint()
    return record


def test_forward_emits_fingerprints_and_elements() -> None:
    model = tiny_model().make().eval()
    fingerprints, elements = model.forward(*inputs())
    assert fingerprints.shape == (3, 7)
    assert elements.shape == (3, 6)
    mz, it, padding, prec, ad, ce, ce_known, merged, mode = inputs()
    tokens, pad = model.encode(
        mz,
        it=it,
        pad=padding,
        prec=prec,
        ad=ad,
        ce=ce,
        ce_known=ce_known,
        merged=merged,
        mode=mode,
    )
    assert tokens.shape == (3, 6, 8)
    assert torch.equal(pad[:, 0], torch.zeros(3, dtype=torch.bool))


def test_fpnet_composes_priml_primitives() -> None:
    model = tiny_model().make()
    assert isinstance(model.pk, Linear)
    assert isinstance(model.int_emb, Linear)
    assert isinstance(model.adduct, Embedding)
    assert isinstance(model.norm, LayerNorm)
    assert isinstance(model.head, SwiGLU)
    assert isinstance(model.head_elements, SwiGLU)
    assert isinstance(model.blocks[0], TransformerBlock)


@pytest.mark.parametrize(
    "config",
    [Block.Config(), GraphBlock.Config(), FragmentBlock.Config()],
)
def test_transformer_finalization_preserves_an_injected_feedforward(
    config: TransformerBlock.Config,
) -> None:
    config.channels_in = 8
    config.ffn = Identity.Config()
    finalized = config.copy_tree().finalize()
    assert isinstance(finalized.ffn, Identity.Config)
    assert finalized.ffn.channels_in == finalized.ffn.channels_out == 8


def test_padding_values_do_not_change_pooled_predictions() -> None:
    model = tiny_model().make().eval()
    original = inputs()
    expected = model.forward(*original)
    changed = list(original)
    changed[0] = changed[0].masked_fill(original[2], 900)
    changed[1] = changed[1].masked_fill(original[2], 200)
    actual = model.forward(*changed)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


def test_parameter_registration_order() -> None:
    model = tiny_model().make()
    assert list(model._modules) == [
        "mz_emb",
        "nl_emb",
        "int_emb",
        "pk",
        "prec_emb",
        "adduct",
        "ce_emb",
        "gl",
        "blocks",
        "norm",
        "head",
        "head_elements",
    ]
    source_names = list(model.checkpoint_names())
    assert source_names[11:23] == [
        f"blocks.0.{name}.{suffix}"
        for name in ("n1", "qkv", "o", "n2", "ff.0", "ff.3")
        for suffix in ("weight", "bias")
    ]


@pytest.mark.parametrize("damage", ["missing", "unexpected", "shape", "dtype"])
def test_released_checkpoint_validation_precedes_loading(damage: str) -> None:
    model = tiny_model().make()
    original = {name: tensor.clone() for name, tensor in model.released_state().items()}
    malformed = {name: tensor + 1 for name, tensor in original.items()}
    if damage == "missing":
        del malformed["norm.bias"]
    elif damage == "unexpected":
        malformed["surprise"] = torch.zeros(2, 3)
    elif damage == "shape":
        malformed["norm.bias"] = torch.zeros(2, 3)
    else:
        malformed["norm.bias"] = malformed["norm.bias"].double()
    with pytest.raises(ValueError, match="Checkpoint"):
        model.load_released_state(malformed)
    assert all(
        torch.equal(tensor, original[name])
        for name, tensor in model.released_state().items()
    )


def test_released_checkpoint_remap_loads_every_tensor() -> None:
    model = tiny_model().make()
    expected = {name: tensor + 1 for name, tensor in model.released_state().items()}
    model.load_released_state(expected)
    assert all(
        torch.equal(tensor, expected[name])
        for name, tensor in model.released_state().items()
    )


def test_checkpoint_schema_rejects_an_unmapped_native_tensor() -> None:
    model = tiny_model().make()
    model.register_buffer("unmapped", torch.zeros(2, 3))
    with pytest.raises(ValueError, match="Native FPNet state"):
        model.checkpoint_names()


def test_checkpoint_mapping_rejects_collisions_before_any_weight_changes() -> None:
    model = _CollisionMap(tiny_model().copy_tree().finalize())
    before = {name: value.clone() for name, value in model.state_dict().items()}
    proposed = {name: value + 1 for name, value in model.released_state().items()}
    with pytest.raises(ValueError, match="duplicate native"):
        model.load_released_state(proposed)
    assert not mismatches(before, model.state_dict())


def test_sinusoidal_basis_matches_the_closed_form_expression() -> None:
    config = SinEmb.Config()
    config.channels_out = 6
    config.power = 2.0
    layer = config.make()
    values = torch.tensor([0.0, 11.0])
    phase = values[:, None] * (
        (2 * torch.pi) / torch.pow(10.0, 5.3 * torch.linspace(0, 1, 3).pow(2) - 2)
    )
    assert torch.equal(layer.forward(values), torch.cat([phase.sin(), phase.cos()], -1))


@pytest.mark.parametrize("width", [0, 4, 12])
def test_invalid_mass_embedding_geometry_fails_before_training(width: int) -> None:
    config = tiny_model()
    config.channels_hidden = width
    with pytest.raises(
        ValueError,
        match=r"^channels_hidden must be a positive multiple of eight\.$",
    ):
        config.make()


def test_fpnet_encoding_feeds_each_child_its_released_feature() -> None:
    """The arithmetic ``encode`` applies before its embeddings and projections.

    The neutral loss is the precursor less the peak mass, floored at zero. The
    collision energy enters as ``ce / 10 + 1``. The global projection reads,
    after the two embeddings, the measured-energy flag, the merged count, the
    polarity and ``log1p(prec) / 10``; the adduct row is added to its output.
    """
    model = tiny_model().make().eval()
    seen: dict[str, Tensor] = {}

    names: dict[nn.Module, str] = {
        model.nl_emb: "loss",
        model.ce_emb: "energy",
        model.gl: "context",
        model.blocks[0]: "tokens",
    }

    def keep(module: nn.Module, args: tuple[Tensor, ...]) -> None:
        seen[names[module]] = args[0]

    for module in names:
        module.register_forward_pre_hook(keep)
    mz, it, padding, prec, ad, ce, ce_known, merged, mode = inputs()
    model.encode(
        mz,
        it=it,
        pad=padding,
        prec=prec,
        ad=ad,
        ce=ce,
        ce_known=ce_known,
        merged=merged,
        mode=mode,
    )
    assert seen["loss"].tolist() == [
        [80.0, 79.0, 78.0, 77.0, 76.0],
        [175.0, 174.0, 173.0, 172.0, 171.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    assert seen["energy"].tolist() == [2.0, 1.0, 4.0]
    context = seen["context"]
    assert context[:, -4:-1].tolist() == [
        [1.0, 0.25, 1.0],
        [0.0, 0.5, -1.0],
        [1.0, 1.0, 1.0],
    ]
    torch.testing.assert_close(
        context[:, -1],
        torch.tensor([math.log(101.0), math.log(201.0), math.log(31.0)]) / 10,
    )
    assert torch.equal(seen["tokens"][:, 0], model.gl(context) + model.adduct(ad))


def test_fpnet_encoding_puts_the_global_padding_slot_on_the_mask_device() -> None:
    """A meta default would capture any tensor made without naming a device."""
    model = tiny_model().make().eval()
    mz, it, padding, prec, ad, ce, ce_known, merged, mode = inputs()
    with torch.device("meta"):
        _, pad = model.encode(
            mz,
            it=it,
            pad=padding,
            prec=prec,
            ad=ad,
            ce=ce,
            ce_known=ce_known,
            merged=merged,
            mode=mode,
        )
    assert pad.device == padding.device
    assert not pad[:, 0].any()
    assert torch.equal(pad[:, 1:], padding)


def test_sinusoidal_embedding_traces_on_meta_and_keeps_its_devices() -> None:
    config = SinEmb.Config()
    config.channels_out = 8
    masses = torch.randn(3, 5, requires_grad=True)
    model = config.make()
    assert cost(config, masses).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, masses)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_block_traces_on_meta_and_keeps_its_devices(dropout: float) -> None:
    config = Block.Config()
    config.channels_in = 8
    set_heads(config.attn, 2)
    set_dropout(config, dropout)
    states = torch.randn(3, 5, 8, requires_grad=True)
    model = config.make()
    assert cost(config, states).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, states)


def test_fpnet_traces_on_meta_and_keeps_its_devices() -> None:
    config = tiny_model()
    values = _differentiable(inputs())
    model = config.make()
    assert cost(config, *values).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, values, _both_heads)


def set_dropout(block: Block.Config, dropout: float) -> None:
    """Set all three drop sites of the block, which the child configs own."""
    assert isinstance(block.attn, PeakAttention.Config)
    assert isinstance(block.ffn, Sequential.Config)
    assert isinstance(block.ffn.elements, list)
    swiglu, residual = block.ffn.elements
    assert isinstance(swiglu, SwiGLU.Config)
    assert isinstance(swiglu.middle, Dropout.Config)
    assert isinstance(residual, Dropout.Config)
    block.attn.drop.p = swiglu.middle.p = residual.p = dropout


def _differentiable(values: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return tuple(
        value.requires_grad_() if value.is_floating_point() else value
        for value in values
    )


def _both_heads(model: torch.nn.Module, values: tuple[Tensor, ...]) -> Tensor:
    assert isinstance(model, FPNet)
    return torch.cat(model(*values), dim=-1)


class _CollisionMap(FPNet):
    @override
    def checkpoint_names(self) -> dict[str, str]:
        names = super().checkpoint_names()
        names["duplicate"] = names["norm.weight"]
        return names


def test_fourier_basis_and_zero_mass_features() -> None:
    config = FourierFeatures.Config()
    config.num_fractional = 2
    config.num_integer = 3
    basis = config.make()
    assert config.channels_out == -1
    assert config.finalized().channels_out == 10
    assert torch.equal(basis.b, torch.tensor([[5_000.0, 2_500.0, 0.5, 1 / 3, 0.25]]))
    # FourierFeatures.forward consumes a scalar mass on its final axis.
    output = basis.forward(torch.zeros(2, 3, 1))
    assert torch.equal(output[..., :5], torch.ones(2, 3, 5))
    assert torch.equal(output[..., 5:], torch.zeros(2, 3, 5))
    exact = torch.zeros(2, 3, dtype=torch.float64)
    assert precise_float(exact) is exact
    reduced = torch.arange(6, dtype=torch.float16).reshape(2, 3)
    promoted = precise_float(reduced)
    assert promoted.dtype == torch.float32
    assert torch.equal(promoted, reduced.float())


def test_rectified_stack_preserves_hidden_dropout_before_activation() -> None:
    config = rectified_stack(2, 4, 0.1)
    size_stack(config, channels_in=3, channels_out=5)
    stack = config.make()
    assert [type(layer) for layer in stack] == [
        Linear,
        Dropout,
        Activation,
        Linear,
        Activation,
    ]
    assert stack(torch.randn(2, 7, 3)).shape == (2, 7, 5)
    assert isinstance(config.elements, list)
    config.elements = config.elements[:-1]
    assert [type(layer) for layer in config.make()] == [
        Linear,
        Dropout,
        Activation,
        Linear,
    ]


def test_mass_attention_and_feedforward_preserve_residual_geometry() -> None:
    config = DreamAttention.Config()
    config.channels_in = 6
    config.attention.num_heads = 2
    attention = config.make().eval()
    input = torch.randn(4, 5, 6)
    # DreamAttention.forward broadcasts query masks over heads and keys.
    query_mask = torch.zeros(4, 1, 5, 1, dtype=torch.bool)
    query_mask[:, :, -2:] = True
    # DreamAttention.forward uses equal self-attention axes and one broadcast head.
    # Host-agnostic: macOS's Accelerate rounds two equal rows of one matmul 1 ULP
    # apart, so natively the masked rows match only where the BLAS keeps them equal.
    with host_agnostic_numerics():
        output = attention(input, bias=torch.zeros(4, 1, 5, 5), query_mask=query_mask)
    assert output.shape == input.shape
    assert torch.equal(output[:, -1], output[:, -2])
    ffn = DreamFFN.Config()
    ffn.channels_in = 6
    assert ffn.make()(input).shape == input.shape


def test_released_dream_precision_requires_its_actual_kernel_policy() -> None:
    config = DreamAttention.Config()
    config.attention.attn_kernel = SdpaFused.Config()
    with pytest.raises(TypeError, match=r"requires DreamKernel\.Config"):
        _ = config.precision


def test_feedforward_traces_on_meta_and_keeps_its_devices() -> None:
    config = DreamFFN.Config()
    config.channels_in = 6
    assert isinstance(config.ffn.middle, Dropout.Config)
    config.ffn.middle.p = 0.0
    states = torch.randn(3, 5, 6, requires_grad=True)
    model = config.make()
    assert cost(config, states).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, states)


def test_feedforward_reset_repeats_the_constructor_draws() -> None:
    config = DreamFFN.Config()
    config.channels_in = 6
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = config.make()
        initial = {name: value.clone() for name, value in model.state_dict().items()}
        torch.manual_seed(7)
        model.reset_parameters()
        assert not mismatches(initial, model.state_dict())


def test_feedforward_preserves_an_injected_final_initializer() -> None:
    config = DreamFFN.Config()
    config.channels_in = 6
    config.init_final = nn.init.zeros_
    model = config.make()
    assert torch.equal(
        model.ffn.up_proj.weight,
        torch.zeros_like(model.ffn.up_proj.weight),
    )
    assert torch.equal(
        model.ffn.down_proj.weight,
        torch.zeros_like(model.ffn.down_proj.weight),
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fourier_basis_traces_on_meta_and_keeps_its_devices(dtype: torch.dtype) -> None:
    config = FourierFeatures.Config()
    config.num_fractional = 2
    config.num_integer = 3
    # FourierFeatures.forward requires scalar masses on its final axis.
    masses = torch.randn(3, 5, 1, dtype=dtype, requires_grad=True)
    model = config.make()
    assert cost(config, masses).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, masses)


def test_dream_attention_adds_its_float_bias_to_every_head_and_sums_it_back() -> None:
    """Torch's dispatch of the attention bias, through the explicit kernel.

    Forward, one add joins the ``[batch, heads, queries, keys]`` scores with
    the ``[batch, 1, queries, keys]`` bias. Backward, one sum over the head
    axis returns the bias's gradient.
    """

    class Dispatched(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.seen: list[tuple[str, tuple[torch.Size, ...]]] = []

        @override
        def __torch_dispatch__(
            self,
            func: OpOverload[..., object],
            types: tuple[type, ...],
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
        ) -> object:
            del types
            shapes = tuple(value.shape for value in args if isinstance(value, Tensor))
            self.seen.append((func.name(), shapes))
            return func(*args, **(kwargs or {}))

    config = DreamAttention.Config()
    config.channels_in = 8
    config.attention.num_heads = 2
    config.attention.dropout = 0.0
    config.dropout.p = 0.0
    config.precision.kernel = SdpaNaive.Config()
    module = config.make()
    states = torch.randn(3, 5, 8, requires_grad=True)
    # DreamAttention.forward broadcasts one square bias and one mask across heads.
    bias = torch.zeros(3, 1, 5, 5, requires_grad=True)
    mask = torch.zeros(3, 1, 5, 1, dtype=torch.bool)
    dispatched = Dispatched()
    with dispatched:
        module(states, bias=bias, query_mask=mask).sum().backward()
    scores = torch.Size((3, 2, 5, 5))
    assert dispatched.seen.count(("aten::add.Tensor", (scores, bias.shape))) == 1
    assert dispatched.seen.count(("aten::sum.dim_IntList", (scores,))) == 1
    assert bias.grad is not None


@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dream_attention_traces_on_meta_and_keeps_its_devices(
    fp32: bool,
    dtype: torch.dtype,
) -> None:
    config = DreamAttention.Config()
    config.channels_in = 8
    config.attention.num_heads = 2
    config.attention.dropout = 0.0
    config.dropout.p = 0.0
    config.precision.dtype = torch.float32 if fp32 else None
    config.precision.kernel = SdpaNaive.Config()
    autocast = dtype if dtype == torch.bfloat16 else None

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, DreamAttention)
        states, bias, mask = inputs
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast is not None):
            return module.forward(states, bias=bias, query_mask=mask)

    # DreamAttention.forward broadcasts the bias and mask across heads.
    states = torch.randn(3, 5, 8, requires_grad=True)
    bias = torch.zeros(3, 1, 5, 5, requires_grad=True)
    mask = torch.zeros(3, 1, 5, 1, dtype=torch.bool)
    model = config.make()
    traced = cost(
        config,
        states,
        keywords={"bias": bias, "query_mask": mask},
        dtype=autocast,
    )
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (states, bias, mask), run)


DREAMS_GOLDEN: Final = _CWD / "testdata" / "dreams.pt"


def tiny_dreams() -> DreamsFP.Config:
    """Keep every selected numerical mechanism while reducing only geometry."""
    config = DreamsFP.Config()
    config.channels_out = 7
    config.num_elements = 6
    config.max_peaks = 4
    for head, hidden in ((config.head, 3), (config.elements, 2), (config.condition, 2)):
        assert isinstance(head.elements, list)
        first = head.elements[0]
        assert isinstance(first, Linear.Config)
        first.channels_out = hidden
    config.adduct.channels_in = 11
    config.ce.channels_out = 6
    config.backbone.channels_fourier = 6
    config.backbone.channels_peak = 2
    config.backbone.fourier = rectified_stack(2, 2, 0.1)
    config.backbone.basis.num_fractional = 2
    config.backbone.basis.num_integer = 3
    config.backbone.encoder.num_layers = (
        1  # The golden holds one complete encoder layer.
    )
    block = config.backbone.encoder.block
    assert isinstance(block, TransformerBlock.Config)
    set_heads(block.attn, 2)
    return config


def test_encoder_traces_on_meta_and_keeps_its_devices() -> None:
    config = tiny_dreams().backbone.encoder
    config.channels_in = 8
    config.num_layers = 2

    def run(module: nn.Module, values: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, DreamEncoder)
        states, bias, mask = values
        return module.forward(states, bias=bias, query_mask=mask)

    # DreamEncoder.forward uses dense self-attention and broadcast masks.
    states = torch.randn(3, 5, 8, requires_grad=True)
    bias = torch.zeros(3, 1, 5, 5, requires_grad=True)
    mask = torch.zeros(3, 1, 5, 1, dtype=torch.bool)
    model = config.make()
    traced = cost(config, states, keywords={"bias": bias, "query_mask": mask})
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (states, bias, mask), run)


@pytest.mark.parametrize("chunk_size", [None, 7])
def test_backbone_traces_on_meta_and_keeps_its_devices(chunk_size: int | None) -> None:
    config = tiny_dreams().backbone
    config.chunk_size = chunk_size
    config.checkpoint_fourier = False

    def run(module: nn.Module, values: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, DreamBackbone)
        spectrum, condition = values
        return module.forward(spectrum, condition=condition)

    spectrum = torch.rand(3, 5, 2, requires_grad=True)
    condition = torch.randn(3, 8, requires_grad=True)
    model = config.make()
    traced = cost(config, spectrum, keywords={"condition": condition})
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (spectrum, condition), run)


def test_dreams_traces_on_meta_and_keeps_its_devices() -> None:
    config = tiny_dreams()
    config.backbone.checkpoint_fourier = False
    config.backbone.chunk_size = 7

    def run(module: nn.Module, values: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, DreamsFP)
        logits, elements = module(*values)
        return torch.cat([logits, elements], dim=-1)

    values = _differentiable(inputs())
    model = config.make()
    assert cost(config, *values).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, values, run)


def test_condition_and_prediction_heads_preserve_injected_activations() -> None:
    config = tiny_dreams()
    for head in (config.condition, config.head, config.elements):
        assert isinstance(head.elements, list)
        head.elements[1] = Activation.Config(act=relu)
    model = config.make()
    for head in (model.condition, model.head, model.elements):
        activation = head[1]
        assert isinstance(activation, Activation)
        assert activation.act is relu


def test_spectrum_preparation_keeps_positive_subunit_masses_and_float32_output() -> (
    None
):
    config = tiny_dreams()
    config.max_peaks = 2
    model = config.make()
    mass = torch.tensor(
        [
            [0.0, 0.5, 1.5, 2.5, 3.5],
            [0.0, 0.25, 1.25, 2.25, 3.25],
            [0.0, 0.125, 1.125, 2.125, 3.125],
            [0.0, 0.375, 1.375, 2.375, 3.375],
        ],
        dtype=torch.float64,
    )
    intensity = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.125], dtype=torch.float64).repeat(
        4,
        1,
    )
    precursor = torch.tensor([100.0, 200.0, 300.0, 400.0], dtype=torch.float64)
    mode = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    output = model.prepare_spectrum(
        mass,
        intensity=intensity,
        pad=torch.zeros(4, 5, dtype=torch.bool),
        precursor=precursor,
        mode=mode,
    )
    shift = torch.tensor(
        [0.0, config.negative_mass_shift, 0.0, config.negative_mass_shift],
        dtype=torch.float64,
    )
    expected_mass = torch.cat(
        [(precursor + shift)[:, None].float(), (mass[:, 1:3] + shift[:, None]).float()],
        dim=1,
    )
    expected_intensity = torch.full((4, 3), config.precursor_intensity)
    expected_intensity[:, 1] = 1
    expected_intensity[:, 2] = torch.tensor(0.5).square() / torch.tensor(0.75).square()
    assert output.dtype == torch.float32
    assert torch.equal(output, torch.stack([expected_mass, expected_intensity], dim=-1))


def test_spectrum_preparation_keeps_every_allocation_on_the_input_device() -> None:
    model = tiny_dreams().make()
    output = model.prepare_spectrum(
        torch.ones(3, 7, device="meta"),
        intensity=torch.ones(3, 7, device="meta"),
        pad=torch.zeros(3, 7, dtype=torch.bool, device="meta"),
        precursor=torch.ones(3, device="meta"),
        mode=torch.ones(3, device="meta"),
    )
    assert output.device.type == "meta"
    # DreamsFP.prepare_spectrum prepends one precursor and stacks mass/intensity.
    assert output.shape == (3, model.config.max_peaks + 1, 2)


def test_dreams_initialization_and_forward_match_the_golden() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(42)
        model = tiny_dreams().make().eval()
        actual = released_record(model)
        with torch.inference_mode():
            actual["logits"], actual["elements"] = model.forward(*inputs())
    assert_tensor_golden(DREAMS_GOLDEN, actual)


@pytest.mark.parametrize("damage", ["missing", "shape", "none"])
def test_complete_checkpoint_split_and_preload_validation(damage: str) -> None:
    model = tiny_dreams().make()
    original = {name: tensor.clone() for name, tensor in model.released_state().items()}
    expected = {name: value + 1 for name, value in original.items()}
    if damage == "missing":
        del expected["head.0.bias"]
    elif damage == "shape":
        expected["backbone.transformer_encoder.atts.0.weights"] = torch.zeros(2, 3)
    if damage != "none":
        message = (
            "Checkpoint keys differ: missing=['head.0.bias'], unexpected=[]."
            if damage == "missing"
            else "DreamsFP checkpoint shapes differ: ['backbone.transformer_encoder.atts.0.weights']."
        )
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            model.load_released_state(expected)
        expected = original
    else:
        model.load_released_state(expected)
    assert not mismatches(expected, model.released_state())


def test_the_zeroed_condition_projection_must_have_a_bias() -> None:
    config = tiny_dreams()
    assert isinstance(config.condition.elements, list)
    output = config.condition.elements[-1]
    assert isinstance(output, Linear.Config)
    output.bias = False
    with pytest.raises(ValueError, match=r"condition projection's bias"):
        config.make()


def test_dreams_checkpoint_numbers_two_norms_per_block_then_the_final_norm() -> None:
    config = tiny_dreams()
    config.backbone.encoder.num_layers = 2
    parts = config.make().checkpoint_parts()
    blocks = "backbone.encoder.blocks"
    assert [
        parts[f"backbone.transformer_encoder.scales.{index}.weight"]
        for index in range(5)
    ] == [
        (f"{blocks}.0.norm1.weight",),
        (f"{blocks}.0.norm2.weight",),
        (f"{blocks}.1.norm1.weight",),
        (f"{blocks}.1.norm2.weight",),
        ("backbone.encoder.proj_out.weight",),
    ]


def test_full_record_detects_one_packed_projection_ulp() -> None:
    model = tiny_dreams().make()
    expected = {name: tensor.clone() for name, tensor in model.released_state().items()}
    block = model.backbone.encoder.blocks[0]
    assert isinstance(block, TransformerBlock)
    attn = block.attn
    assert isinstance(attn, DreamAttention)
    weight = attn.attention.proj_qkv.weight
    with torch.no_grad():
        weight.view(torch.int32).reshape(-1)[0].bitwise_xor_(1)
    assert mismatches(expected, model.released_state()) == [
        "backbone.transformer_encoder.atts.0.weights: 1/256 differ",
    ]
    model.register_buffer("unmapped", torch.zeros(2, 3))
    with pytest.raises(ValueError, match="unmapped"):
        model.load_released_state(model.released_state())


def test_dream_checkpoint_mapping_rejects_collisions_before_loading() -> None:
    model = _DreamCollision(tiny_dreams().finalized())
    before = {name: value.clone() for name, value in model.state_dict().items()}
    proposed = {name: value + 1 for name, value in model.released_state().items()}
    with pytest.raises(
        ValueError,
        match=r"^Checkpoint mapping has duplicate native tensor names\.$",
    ):
        model.load_released_state(proposed)
    assert not mismatches(before, model.state_dict())


class _DreamCollision(DreamsFP):
    @override
    def checkpoint_parts(self) -> dict[str, tuple[str, ...]]:
        parts = super().checkpoint_parts()
        parts["duplicate"] = ("head.0.weight",)
        return parts


SECOND_GOLDEN: Final = _CWD / "testdata" / "second_fpnet.pt"


def tiny_second() -> SecondFPNet.Config:
    """Reduce only the geometry of the second engine's released model family."""
    config = SecondFPNet.Config()
    config.channels_hidden = 8
    config.channels_out = 7
    config.num_layers = 1  # The golden holds one complete block.
    config.head.channels_hidden = 9
    config.adduct.channels_in = 11
    set_heads(config.block.attn, 2)
    return config


def second_inputs() -> tuple[Tensor, ...]:
    """Use the recorded spectra with three different instrument families."""
    mz, intensity, pad, precursor, adduct, ce, _, _, polarity = inputs()
    return mz, intensity, pad, precursor, adduct, torch.tensor([0, 2, 4]), ce, polarity


def test_second_initialization_and_forward_match_the_golden() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(42)
        model = tiny_second().make().eval()
        actual = released_record(model)
        with torch.inference_mode():
            actual["logits"] = model.forward(*second_inputs())
    assert_tensor_golden(SECOND_GOLDEN, actual)


def test_second_traces_on_meta_and_keeps_its_devices() -> None:
    config = tiny_second()
    values = _differentiable(second_inputs())
    model = config.make()
    assert cost(config, *values).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, values)


def test_checkpoint_remap_is_complete_and_detects_a_single_ulp() -> None:
    expected = {
        name: value + 1 for name, value in tiny_second().make().released_state().items()
    }
    model = tiny_second().make()
    model.load_released_state(expected)
    assert not mismatches(expected, model.released_state())
    with torch.no_grad():
        model.instrument.weight.view(torch.int32).reshape(-1)[0].bitwise_xor_(1)
    assert mismatches(expected, model.released_state()) == ["ins.weight: 1/40 differ"]
    model.register_buffer("unmapped", torch.zeros(2, 3))
    with pytest.raises(ValueError, match="checkpoint schema"):
        model.checkpoint_names()


@pytest.mark.parametrize("oversized", [0, 12, 40])
@pytest.mark.parametrize("counts_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("token_dtype", [None, torch.float16])
def test_formula_encoding_traces_on_meta_and_keeps_its_devices(
    oversized: int,
    counts_dtype: torch.dtype,
    token_dtype: torch.dtype | None,
) -> None:
    config = FormulaEncoding.Config()
    config.max_count = 7
    config.extra.dtype = token_dtype
    counts = torch.arange(40, dtype=counts_dtype).remainder(7)
    counts[:oversized] = 9
    model = config.make()
    traced = cost(config, counts.reshape(2, 5, 4).clone())
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, counts.reshape(2, 5, 4).clone())


@pytest.mark.parametrize("missing_collision", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_graph_conditions_trace_on_meta_and_keep_their_devices(
    missing_collision: bool,
    dtype: torch.dtype,
) -> None:
    config = GraphConditions.Config()
    config.adduct_groups = [[0, 1], [2, 3], [1]]
    config.collision_channels = 10
    config.num_instruments = 8
    values = (
        torch.tensor(
            [2.0, 3.0, float("nan") if missing_collision else 4.0, 5.0, 7.0, 11.0],
            dtype=dtype,
            requires_grad=True,
        ),
        torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.int32),
        torch.tensor([0, 2, 4, 0, 2, 4], dtype=torch.int32),
    )
    model = config.make()
    assert cost(config, *values).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, values)


def test_attention_rejects_indivisible_head_geometry() -> None:
    config = PackedAttention.Config()
    config.projections.channels_in = 3
    config.projections.num_heads = 2
    with pytest.raises(ValueError, match="channels_in=3 not divisible by num_heads=2"):
        config.make()


@pytest.mark.parametrize("cross", [False, True])
def test_packed_attention_traces_on_meta_and_keeps_its_devices(cross: bool) -> None:
    config = PackedAttention.Config()
    config.projections.channels_in = 8
    config.projections.num_heads = 2
    config.projections.dropout = 0.0

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, PackedAttention)
        query, memory = inputs
        # PackedAttention's self-attention dispatch requires identical Q/K/V objects.
        key = memory if cross else query
        output, _ = module.forward(query, key, key, need_weights=False)
        return output

    query = torch.randn(3, 5, 8, requires_grad=True)
    memory = torch.randn(3, 7, 8, requires_grad=True)
    key = memory if cross else query
    model = config.make()
    traced = cost(config, query, key, key, keywords={"need_weights": False})
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (query, memory), run)


@pytest.mark.parametrize("cross", [False, True])
def test_transformer_layer_traces_on_meta_and_keeps_its_devices(cross: bool) -> None:
    config = Decoder.Config() if cross else Encoder.Config()
    config.channels_in = 8
    config.attention.projections.num_heads = 2
    config.attention.projections.dropout = 0.0
    config.dropout.p = 0.0

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        query, memory = inputs
        if isinstance(module, Decoder):
            return module.forward(query, memory)
        assert isinstance(module, Encoder)
        return module.forward(query)

    query = torch.randn(3, 5, 8, requires_grad=True)
    memory = torch.randn(3, 7, 8, requires_grad=True)
    model = config.make()
    traced = cost(config, *((query, memory) if cross else (query,)))
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (query, memory), run)


def test_slots_trace_on_meta_and_keep_their_devices() -> None:
    config = Slots.Config()
    config.count = 5
    config.num_layers = 2
    config.decoder.channels_in = 8
    config.decoder.attention.projections.num_heads = 2
    config.decoder.attention.projections.dropout = 0.0
    config.decoder.dropout.p = 0.0
    values = (
        torch.randn(3, 2, 8, requires_grad=True),
        torch.randn(3, 7, 8, requires_grad=True),
        torch.zeros(3, 9, dtype=torch.bool),
    )
    model = config.make()
    assert cost(config, *values).params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, values)


GLACIER_GOLDEN: Final = _CWD / "testdata" / "glacier.pt"


def tiny_glacier() -> Glacier.Config:
    """Reduce geometry while retaining every selected neural family."""
    config = Glacier.Config()
    config.channels_hidden = 4
    config.heads = 2
    config.channels_in = 4
    config.root.edge.channels_in = 3
    config.root.num_layers = 1
    config.root.degree.channels_in = 5
    config.root.spatial.channels_in = 7
    config.root.edge_distances = config.root.max_hops = 3
    config.queries.count = 2
    config.queries.num_layers = config.intensity_decoder_layers = (
        config.intensity_encoder_layers
    ) = 1
    config.max_broken = 3
    config.num_elements = 2
    config.formula.max_count = 3
    config.conditions.adduct_groups = [[0, 3], [0, 2], [1, 4]]
    config.conditions.collision_channels = 4
    config.conditions.num_instruments = 2
    return config


def prepared_batch() -> GlacierBatch:
    """Cover multi-hop paths, padded atoms, a full graph and all tiny contexts."""
    counts = torch.tensor([4, 5, 5])
    # Glacier.forward consumes square atom adjacency axes.
    adjacency = torch.zeros(3, 5, 5)
    for graph, count in enumerate([4, 5, 5]):
        for source in range(count):
            for target in range(count):
                if source != target and (graph == 2 or abs(source - target) == 1):
                    adjacency[graph, source, target] = 1
    features = torch.arange(60).reshape(3, 5, 4).float() / 60
    features[0, 4] = 0
    # Glacier.forward adds its graph token to both square attention axes.
    bias = torch.zeros(3, 6, 6)
    bias[0, 5, :] = bias[0, :, 5] = -99_999
    spatial = (
        (torch.arange(5)[:, None] - torch.arange(5)[None, :])
        .abs()
        .expand(3, -1, -1)
        .clone()
    )
    spatial[2] = 1 - torch.eye(5, dtype=torch.long)
    spatial[0, 4, :] = spatial[0, :, 4] = 0
    # Glacier.forward consumes paired source/target atom axes in path features.
    edges = torch.zeros(3, 5, 5, 3, 3)
    direct = torch.zeros(3, 5, 5, 3)
    for graph, count in enumerate([4, 5, 5]):
        for source in range(count):
            for target in range(count):
                if source == target:
                    continue
                path = (
                    [source, target]
                    if graph == 2
                    else list(
                        range(
                            source,
                            target + (1 if target > source else -1),
                            1 if target > source else -1,
                        ),
                    )
                )
                for hop, (start, end) in enumerate(itertools.pairwise(path)):
                    if hop < 3:
                        edges[graph, source, target, hop, (start + end) % 3] = 1
                if adjacency[graph, source, target]:
                    direct[graph, source, target, (source + target) % 3] = 1
    hs = torch.tensor([[0, 1, 2, 0, 0], [0, 1, 2, 0, 1], [1, 0, 1, 2, 0]])
    atom_forms = torch.stack([torch.ones_like(hs), hs], dim=-1)
    return GlacierBatch(
        graph=GraphInput(
            features=features,
            bias=bias,
            edges=direct,
            spatial=spatial,
            degrees=adjacency.sum(-1).long(),
            paths=edges,
        ),
        atom_counts=counts,
        adduct=torch.tensor([0.0, 2.0, 1.0]),
        collision_energy=torch.tensor([10.0, float("nan"), 60.0]),
        instrument=torch.tensor([0.0, 1.0, 0.0]),
        root_forms=torch.tensor([[4, 3], [5, 4], [5, 4]]),
        atom_forms=torch.cat(
            [atom_forms[index, :count] for index, count in enumerate([4, 5, 5])],
        ),
        masses=torch.tensor(
            [
                [12.0, 13.007825032, 14.015650064, 12.0, 0.0],
                [12.0, 13.007825032, 14.015650064, 12.0, 13.007825032],
                [13.007825032, 12.0, 13.007825032, 14.015650064, 12.0],
            ],
        ),
        adduct_shifts=torch.tensor(
            [
                [1.007276452, -0.00054858],
                [-1.007276452, 0.00054858],
                [22.98922070, -0.00054858],
            ],
        ),
        adjacency=adjacency,
        atom_hs=hs,
        total_hs=hs.sum(-1),
    )


def glacier_inference(model: Glacier, batch: GlacierBatch) -> GlacierOutput:
    """Run inference, admitting only torch's nested-tensor prototype notice."""
    with warnings.catch_warnings(record=True) as emitted, torch.inference_mode():
        # Pytest raises warnings before record=True can capture them. Admit
        # only this measured standard-torch prototype notice into the log.
        warnings.filterwarnings(
            "always",
            message="The PyTorch API of nested tensors is in prototype stage.*",
            category=UserWarning,
        )
        output = model.forward(batch)
    assert all(
        "nested tensors is in prototype stage" in str(warning.message)
        for warning in emitted
    )
    return output


def test_glacier_initialization_and_forward_match_the_golden() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(42)
        model = tiny_glacier().make().eval()
        actual = released_record(model)
        output = glacier_inference(model, prepared_batch())
    breakpoints = output["breakpoints_pred"]
    actual["frag_logits"] = breakpoints["frag_logits"]
    actual["frag_card_logits"] = breakpoints["frag_card_logits"]
    actual["spectrum"] = output["inten_pred_end_to_end"]["output"]
    actual["fragments"] = output["frags_pred"]["fragments"]
    actual["fragment_count"] = output["frags_pred"]["fragment_count"]
    assert_tensor_golden(GLACIER_GOLDEN, actual)


def test_complete_checkpoint_mapping_and_atomic_shape_rejection() -> None:
    with torch.random.fork_rng(devices=[]):
        source = {
            name: value + 1
            for name, value in tiny_glacier().make().released_state().items()
        }
        model = tiny_glacier().make()
    model.load_released_state(source)
    assert not mismatches(source, model.released_state())
    invalid = dict(source)
    invalid["formula_mapper.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="shape"):
        model.load_released_state(invalid)
    assert not mismatches(source, model.released_state())
    with torch.no_grad():
        parameter = model.formula_mapper.weight
        parameter[0, 0] = parameter[0, 0].nextafter(parameter.new_tensor(float("inf")))
    assert mismatches(source, model.released_state()) == [
        "formula_mapper.weight: 1/32 differ",
    ]
    model.register_parameter("unexpected", nn.Parameter(torch.zeros(2)))
    with pytest.raises(ValueError, match="differs from its checkpoint schema"):
        model.checkpoint_names()


@pytest.mark.parametrize("bias", [False, True])
def test_fragment_attention_reset_repeats_complete_constructor(bias: bool) -> None:
    config = FragmentAttention.Config()
    config.attention.channels_in = 4
    config.attention.num_heads = 2
    assert isinstance(config.attention.proj_qkv, Linear.Config)
    assert isinstance(config.attention.proj_out, Linear.Config)
    config.attention.proj_qkv.bias = config.attention.proj_out.bias = bias
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        attention = config.make()
        initial = {
            name: value.clone() for name, value in attention.state_dict().items()
        }
        torch.manual_seed(42)
        attention.reset_parameters()
        assert not mismatches(initial, attention.state_dict())


def test_fragment_attention_rejects_missing_padding_at_its_message_boundary() -> None:
    config = FragmentAttention.Config()
    config.attention.channels_in = 4
    config.attention.num_heads = 2
    with pytest.raises(TypeError, match="requires a padding tensor"):
        config.make()(torch.ones(2, 3, 4))


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_fragment_attention_traces_on_meta_and_keeps_its_devices(
    dropout: float,
) -> None:
    config = FragmentAttention.Config()
    config.channels_in = 4
    config.attention.num_heads = 2
    config.attention.dropout = dropout
    config.drop.p = dropout

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, FragmentAttention)
        return module(inputs[0], padding=inputs[1])

    states = torch.randn(3, 5, 4, requires_grad=True)
    padding = torch.zeros(3, 5, dtype=torch.bool)
    model = config.make()
    traced = cost(config, states, keywords={"padding": padding})
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (states, padding), run)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
def test_fragment_block_traces_on_meta_and_keeps_its_devices(dropout: float) -> None:
    config = FragmentBlock.Config()
    config.channels_in = 4
    assert isinstance(config.attn, FragmentAttention.Config)
    config.attn.attention.num_heads = 2
    config.attn.attention.dropout = dropout
    config.attn.drop.p = dropout
    assert isinstance(config.ffn, Sequential.Config)
    assert isinstance(config.ffn.elements, list)
    swiglu, residual = config.ffn.elements
    assert isinstance(swiglu, SwiGLU.Config)
    assert isinstance(swiglu.middle, Dropout.Config)
    assert isinstance(residual, Dropout.Config)
    swiglu.middle.p = residual.p = dropout

    def run(module: nn.Module, inputs: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, FragmentBlock)
        return module(inputs[0], padding=inputs[1])

    states = torch.randn(3, 5, 4, requires_grad=True)
    padding = torch.zeros(3, 5, dtype=torch.bool)
    model = config.make()
    traced = cost(config, states, keywords={"padding": padding})
    assert traced.params == sum(p.numel() for p in model.parameters())
    assert_forward_placed(model, (states, padding), run)


GEN_GOLDEN: Final = _CWD / "testdata" / "gen.pt"


def tiny_generator() -> GraphGenerator.Config:
    """Reduce only graph, vocabulary, formula-count and recurrent geometry."""
    config = GraphGenerator.Config()
    config.channels_in = 8
    config.channels_hidden = 5
    config.num_elements = 2
    config.max_broken = 3
    config.formula.max_count = 7
    config.conditions.adduct_groups = [[0, 3], [0, 2], [1, 4]]
    config.conditions.collision_channels = 4
    config.conditions.num_instruments = 2
    config.encoder.messages.num_layers = 2
    return config


def molecular_graph(counts: list[int], *, offset: int) -> MolecularGraph:
    """Construct deterministic directed typed chains for the source input geometry."""
    source: list[int] = []
    destination: list[int] = []
    start = 0
    for count in counts:
        for index in range(start, start + count - 1):
            source.extend((index, index + 1))
            destination.extend((index + 1, index))
        start += count
    edge_type = torch.arange(len(source)).remainder(4)
    return MolecularGraph(
        topology=GraphBatch(
            source=torch.tensor(source),
            destination=torch.tensor(destination),
            edge_type=edge_type,
            node_counts=torch.tensor(counts),
            edge_type_counts=count_edge_types(edge_type),
        ),
        features=(
            torch.arange(start * 8, dtype=torch.float32).reshape(start, 8) + offset
        )
        / (start * 8 + offset),
    )


def generation_batch() -> GenerationBatch:
    """Cover nonfinite CE, positive/negative adducts and oversized formula counts."""
    return GenerationBatch(
        roots=molecular_graph([4, 5], offset=0),
        fragments=molecular_graph([2, 3, 4], offset=1),
        root_index=torch.tensor([0, 1, 1]),
        broken=torch.tensor([0, 1, 5]),
        collision_energy=torch.tensor([10.0, float("nan")]),
        precursor=torch.tensor([100.0, 200.0]),
        adduct=torch.tensor([0, 2]),
        instrument=torch.tensor([0, 1]),
        root_forms=torch.tensor([[9, 2], [6, 8]]),
        fragment_forms=torch.tensor([[7, 0], [3, 1], [0, 8]]),
    )


def test_generator_initialization_and_forward_match_the_golden() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(42)
        model = tiny_generator().make().eval()
        actual = released_record(model)
        with torch.inference_mode():
            actual["output"] = model.forward(generation_batch())
    assert_tensor_golden(GEN_GOLDEN, actual)


def test_generator_keeps_its_devices() -> None:
    batch = generation_batch()

    def run(module: nn.Module, tensors: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, GraphGenerator)
        return module(_rebuilt(batch, iter(tensors)))

    assert_forward_placed(
        tiny_generator().make(),
        _batch_tensors(batch),
        run,
        unchecked=Unchecked(
            operation="aten::_local_scalar_dense",
            reason="pad_atoms pads every fragment to the largest atom count.",
        ),
    )


def test_complete_checkpoint_loading_rejects_alias_conflicts_atomically() -> None:
    state = {
        name: value + 1
        for name, value in tiny_generator().make().released_state().items()
    }
    model = tiny_generator().make()
    model.load_released_state(state)
    assert not mismatches(state, model.released_state())
    assert model.encoder is model.root_encoder
    assert any(not parameter.requires_grad for parameter in model.parameters())
    conflict = {
        **state,
        "root_module.input_project.weight": state["gnn.input_project.weight"] + 1,
    }
    with pytest.raises(ValueError, match="Shared root checkpoint tensors differ"):
        model.load_released_state(conflict)
    with pytest.raises(ValueError, match="Checkpoint keys differ"):
        model.load_released_state(
            {key: value for key, value in state.items() if key != "broken_onehot"},
        )
    with pytest.raises(ValueError, match="Checkpoint tensor shape or dtype differs"):
        model.load_released_state({**state, "broken_onehot": torch.zeros(3)})
    assert not mismatches(state, model.released_state())
    model.register_buffer("undeclared", torch.zeros(1))
    with pytest.raises(ValueError, match="checkpoint schema"):
        model.checkpoint_names()


def test_molecule_mlp_excludes_constructor_only_discarded_affine() -> None:
    config = MoleculeMLP.Config()
    config.channels_in = 5
    config.channels_hidden = 7
    config.channels_out = 11
    features = torch.randn(2, 3, 5, requires_grad=True)
    model = config.make()
    assert cost(config, features).params == (5 * 7 + 7) + (7 * 11 + 11)
    assert_forward_placed(model, features)


@pytest.mark.parametrize("edge_counts", [(2, 3, 0, 0), (0, 0, 0, 0)])
def test_molecule_encoder_traces_on_meta_and_keeps_its_devices(
    edge_counts: tuple[int, ...],
) -> None:
    config = MoleculeEncoder.Config()
    config.channels_in = 7
    config.channels_out = 5
    config.messages.num_layers = 2
    # MolecularGGNN.finalize forces its message/state widths to channels_out.
    source = torch.arange(sum(edge_counts)).remainder(6)
    graph = GraphBatch(
        source=source,
        destination=(source + 1).remainder(6),
        edge_type=torch.repeat_interleave(torch.arange(4), torch.tensor(edge_counts)),
        node_counts=torch.tensor([2, 4]),
        edge_type_counts=edge_counts,
    )
    features = torch.randn(6, 7, requires_grad=True)
    model = config.make()
    assert cost(config, graph, features).params == (
        7 * 5 + 5 + 4 * (5 * 5 + 5) + 3 * 5 * (5 + 5) + 6 * 5
    )
    assert_forward_placed(
        model,
        (features, *_batch_tensors(graph)),
        lambda module, moved: cast(
            Tensor,
            module(_rebuilt(graph, iter(moved[1:])), moved[0]),
        ),
    )


INTENSITY_GOLDEN: Final = _CWD / "testdata" / "intensity.pt"


def tiny_intensity() -> GraphIntensity.Config:
    """Reduce only graph, vocabulary, formula, attention and bin geometry."""
    config = GraphIntensity.Config()
    config.channels_in = 8
    config.channels_hidden = 4
    config.num_elements = 2
    config.max_broken = 2
    config.formula.max_count = 3
    config.conditions.adduct_groups = [[0, 3], [0, 2], [1, 4]]
    config.conditions.collision_channels = 4
    config.conditions.num_instruments = 2
    config.encoder.messages.num_layers = 2
    config.num_layers = 2
    set_heads(config.block.attn, 2)
    config.num_buckets = 23
    return config


def intensity_batch() -> IntensityBatch:
    """Cover shared roots, padded fragments, NaN CE and colliding shifted masses."""
    # GraphIntensity.forward fixes two mass groups before hydrogen-shift bins.
    masses = torch.arange(104).remainder(29).reshape(2, 2, 2, 13).float() * 67
    masses[0, 1] = 0
    return IntensityBatch(
        roots=molecular_graph([4, 5], offset=0),
        fragments=molecular_graph([2, 3, 4], offset=1),
        root_index=torch.tensor([0, 1, 1]),
        fragment_counts=torch.tensor([1, 2]),
        broken=torch.tensor([[0, 9], [1, 5]]),
        collision_energy=torch.tensor([10.0, float("nan")]),
        precursor=torch.tensor([100.0, 200.0]),
        adduct=torch.tensor([0, 2]),
        instrument=torch.tensor([0, 1]),
        max_add_h=torch.tensor([[2, 0], [1, 6]]),
        max_remove_h=torch.tensor([[1, 0], [2, 5]]),
        masses=masses,
        root_forms=torch.tensor([[9, 2], [6, 8]]),
        fragment_forms=torch.tensor([[[3, 0], [0, 0]], [[2, 1], [0, 8]]]),
    )


def test_intensity_initialization_and_forward_match_the_golden() -> None:
    with torch.random.fork_rng(devices=[]), host_agnostic_numerics():
        torch.manual_seed(42)
        model = tiny_intensity().make().eval()
        actual = released_record(model)
        with torch.inference_mode():
            for name, value in model.forward(intensity_batch()).items():
                actual[f"output/{name}"] = value.float()
    assert_tensor_golden(INTENSITY_GOLDEN, float32_comparands(actual))


def test_intensity_keeps_its_devices() -> None:
    batch = intensity_batch()

    def run(module: nn.Module, tensors: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, GraphIntensity)
        return module(_rebuilt(batch, iter(tensors)))["output"]

    assert_forward_placed(
        tiny_intensity().make(),
        _batch_tensors(batch),
        run,
        unchecked=Unchecked(
            operation="aten::nonzero",
            reason="Each molecule's real broken-bond counts are kept by a boolean mask.",
        ),
    )


def test_checkpoint_schema_rejects_extra_registration() -> None:
    model = tiny_intensity().make()
    model.register_parameter("unexpected", torch.nn.Parameter(torch.zeros(1)))
    with pytest.raises(
        ValueError,
        match=r"^Native intensity state differs from its checkpoint schema\.$",
    ):
        model.checkpoint_names()


def test_intensity_checkpoint_loading_and_clone_identity() -> None:
    state = {
        name: value + 1
        for name, value in tiny_intensity().make().released_state().items()
    }
    model = tiny_intensity().make()
    model.load_released_state(state)
    assert not mismatches(state, model.released_state())
    assert model.encoder is model.root_encoder
    for first, second in zip(
        model.blocks[0].parameters(),
        model.blocks[1].parameters(),
        strict=True,
    ):
        assert first is not second
        assert torch.equal(first, second)
    assert model.output.weight is not model.isomer.weight
    assert torch.equal(model.output.weight, model.isomer.weight)
    conflict = {
        **state,
        "root_module.input_project.weight": state["gnn.input_project.weight"] + 1,
    }
    with pytest.raises(ValueError, match="Shared root checkpoint tensors differ"):
        model.load_released_state(conflict)
    with pytest.raises(ValueError, match="Checkpoint keys differ"):
        model.load_released_state(
            {key: value for key, value in state.items() if key != "inten_buckets"},
        )
    with pytest.raises(ValueError, match="Checkpoint tensor shape or dtype differs"):
        model.load_released_state({**state, "inten_buckets": torch.zeros(3)})
    assert not mismatches(state, model.released_state())
    model.register_buffer("undeclared", torch.zeros(1))
    with pytest.raises(ValueError, match="checkpoint schema"):
        model.checkpoint_names()


def test_rank_projects_equal_logits_equally_and_zeroes_padded_atoms() -> None:
    breakpoints = Breakpoints.Config().make()
    ranked = breakpoints.rank(torch.zeros(2, 3, 7), torch.tensor([7, 5]))
    assert ranked.shape == (2, 3, 7, 4)
    assert torch.equal(ranked[..., 0], torch.zeros(2, 3, 7))
    assert torch.equal(ranked[0], ranked[0, :1, :1].expand(3, 7, 4))
    assert torch.equal(ranked[1, :, :5], ranked[1, :1, :1].expand(3, 5, 4))
    # Breakpoints.rank masks every atom at or beyond the molecule's count.
    assert torch.equal(ranked[1, :, 5:], torch.zeros(3, 2, 4))
    projections = ranked[0, 0, 0, 1:]
    assert bool((projections[:-1] < projections[1:]).all())


def test_rank_scales_logits_by_the_temperature_before_each_projection() -> None:
    config = Breakpoints.Config()
    logits = torch.zeros(2, 3, 4)
    logits[0, 1, 0] = config.tau * math.log(3)
    ranked = config.make().rank(logits, torch.tensor([3, 4]))
    expected = torch.tensor(
        [
            [0.0, 4 / 9, 12 / 17, 36 / 41],
            [0.0, 4 / 19, 4 / 9, 12 / 17],
            [0.0, 4 / 19, 4 / 9, 12 / 17],
            [0.0, 0.0, 0.0, 0.0],
        ],
    )
    # The float32 chain lands within 1 ulp of every value.
    torch.testing.assert_close(ranked[0, 1], expected, rtol=2.0**-23, atol=0)


def test_rank_masks_padded_atoms_to_the_released_sentinel() -> None:
    """Padding is the released ``-1e9`` logit, visible beside logits that large."""
    breakpoints = Breakpoints.Config().make()
    tau = breakpoints.config.tau
    logits = -1e9 + tau * torch.arange(24, dtype=torch.float64).reshape(2, 3, 4) / 7
    sentinel = logits.clone()
    sentinel[0, :, 2:] = -1e9
    assert torch.equal(
        breakpoints.rank(logits, torch.tensor([2, 4])),
        breakpoints.rank(sentinel, torch.tensor([4, 4])),
    )


def test_rank_removes_every_atom_when_the_cardinality_is_the_atom_count() -> None:
    ranked = (
        Breakpoints.Config().make().rank(torch.zeros(2, 4, 3), torch.tensor([3, 3]))
    )
    assert torch.equal(ranked[..., 3], torch.ones(2, 4, 3))


def test_patterns_ignore_bonds_between_padded_atoms_and_keep_a_lone_first_atom() -> (
    None
):
    breakpoints = Breakpoints.Config().make()
    # Breakpoints.patterns reshapes each bond matrix to (atoms, atoms).
    adjacency = torch.zeros(2, 5, 5)
    adjacency[0, 0, 1] = adjacency[0, 1, 0] = 1
    adjacency[0, 3, 4] = adjacency[0, 4, 3] = 1
    adjacency[1, 1, 0] = 1
    patterns, sizes = breakpoints.patterns(
        torch.zeros(2, 3, 5, dtype=torch.bool),
        adjacency,
        torch.tensor([3, 5]),
    )
    assert sizes.tolist() == [1, 1]
    assert patterns.tolist() == [[[1, 1, 0, 0, 0]], [[1, 0, 0, 0, 0]]]


def test_breakpoints_make_every_index_on_the_device_of_their_inputs() -> None:
    """A meta default would capture any tensor made without naming a device."""
    breakpoints = Breakpoints.Config().make()
    logits = torch.arange(30.0).reshape(2, 3, 5).remainder(7)
    cards = functional.one_hot(
        torch.tensor([[2, 3, 1], [1, 0, 2]]),
        num_classes=4,
    ).float()
    counts = torch.tensor([5, 3])
    chain = torch.arange(4)
    # Breakpoints.patterns reshapes each bond matrix to (atoms, atoms).
    adjacency = torch.zeros(2, 5, 5)
    adjacency[:, chain, chain + 1] = adjacency[:, chain + 1, chain] = 1
    removed = breakpoints.select(logits, cards, counts)
    expected = (
        breakpoints.rank(logits, counts),
        removed,
        *breakpoints.patterns(removed, adjacency, counts),
        breakpoints.closure(adjacency, counts=counts),
    )
    with torch.device("meta"):
        actual = (
            breakpoints.rank(logits, counts),
            breakpoints.select(logits, cards, counts),
            *breakpoints.patterns(removed, adjacency, counts),
            breakpoints.closure(adjacency, counts=counts),
        )
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_select_removes_one_atom_per_slot_at_cardinality_one() -> None:
    breakpoints = Breakpoints.Config().make()
    logits = torch.tensor(
        [
            [
                [3.0, 1.0, 2.0, 0.0, 5.0],
                [0.0, 4.0, 1.0, 3.0, 2.0],
                [2.0, 0.0, 1.0, 3.0, 4.0],
            ],
            [
                [1.0, 2.0, 3.0, 9.0, 8.0],
                [2.0, 1.0, 0.0, 8.0, 7.0],
                [0.0, 3.0, 1.0, 7.0, 6.0],
            ],
        ],
    )
    cards = functional.one_hot(torch.ones(2, 3, dtype=torch.long), num_classes=4)
    removed = breakpoints.select(logits, cards.float(), torch.tensor([5, 3]))
    assert removed.int().tolist() == [
        [[0, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 0, 0, 1]],
        [[0, 0, 1, 0, 0], [1, 0, 0, 0, 0], [0, 1, 0, 0, 0]],
    ]


def test_select_removes_the_largest_real_logits_at_the_chosen_cardinality() -> None:
    breakpoints = Breakpoints.Config().make()
    logits = torch.tensor(
        [
            [
                [3.0, 1.0, 2.0, 0.0, 5.0],
                [0.0, 4.0, 1.0, 3.0, 2.0],
                [2.0, 0.0, 1.0, 3.0, 4.0],
            ],
            [
                [1.0, 2.0, 3.0, 9.0, 9.0],
                [2.0, 1.0, 0.0, 8.0, 8.0],
                [0.0, 3.0, 1.0, 7.0, 6.0],
            ],
        ],
    )
    cards = functional.one_hot(
        torch.tensor([[2, 3, 1], [1, 0, 2]]),
        num_classes=4,
    ).float()
    removed = breakpoints.select(logits, cards, torch.tensor([4, 3]))
    assert removed.int().tolist() == [
        [[1, 0, 1, 0, 0], [0, 1, 1, 1, 0], [0, 0, 0, 1, 0]],
        [[0, 0, 1, 0, 0], [0, 0, 0, 0, 0], [0, 1, 1, 0, 0]],
    ]
    nothing = breakpoints.select(logits, torch.zeros(2, 3, 4), torch.tensor([4, 3]))
    assert not nothing.any()


def test_patterns_keep_unique_components_and_fall_back_to_the_whole_root() -> None:
    breakpoints = Breakpoints.Config().make()
    chain = torch.arange(4)
    # Breakpoints.patterns reshapes each bond matrix to (atoms, atoms).
    adjacency = torch.zeros(2, 5, 5)
    adjacency[0, chain, chain + 1] = adjacency[0, chain + 1, chain] = 1
    adjacency[1, 0, 1] = adjacency[1, 1, 0] = 1
    removed = torch.zeros(2, 3, 5, dtype=torch.bool)
    removed[0, :2, 2] = True
    removed[0, 2, 1] = removed[0, 2, 3] = True
    removed[1, :, 0] = True
    patterns, sizes = breakpoints.patterns(removed, adjacency, torch.tensor([5, 3]))
    assert sizes.tolist() == [2, 1]
    assert patterns.tolist() == [
        [[0, 0, 0, 1, 1], [1, 1, 0, 0, 0]],
        [[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]],
    ]


def test_closure_reaches_through_bonds_without_isolated_self_loops() -> None:
    breakpoints = Breakpoints.Config().make()
    # Breakpoints.closure joins atom rows to atom columns, so bond matrices are square.
    adjacency = torch.zeros(2, 4, 4)
    adjacency[0, 0, 1] = adjacency[0, 1, 0] = adjacency[0, 1, 2] = adjacency[
        0,
        2,
        1,
    ] = 1
    adjacency[1, 0, 1] = adjacency[1, 1, 0] = adjacency[1, 2, 3] = adjacency[
        1,
        3,
        2,
    ] = 1
    assert breakpoints.closure(adjacency).int().tolist() == [
        [[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]],
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]],
    ]
    limited = breakpoints.closure(adjacency, counts=torch.tensor([4, 3]))
    assert limited.int().tolist() == [
        [[1, 1, 1, 0], [1, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]],
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
    ]


@pytest.mark.parametrize(
    "config",
    [Dropout.Config(p=0.1), Activation.Config(act=gelu), Activation.Config(act=relu)],
)
def test_parameterless_leaves_accept_bus_and_reset(
    config: Dropout.Config | Activation.Config,
) -> None:
    config.channels_in = 5
    module = config.make()
    module.reset_parameters()
    assert module(torch.zeros(2, 3, 5), unused="bus").shape == (2, 3, 5)
    values = torch.randn(2, 3, 5, requires_grad=True)
    assert cost(config, values).params == 0
    assert_forward_placed(module, values)


def test_feed_forward_is_the_released_affine_gelu_affine_pair_with_two_dropouts() -> (
    None
):
    config = feed_forward()
    config.channels_in = 6
    model = config.make()
    model.eval()
    elements = config.elements
    assert isinstance(elements, list)
    swiglu, residual = elements
    assert isinstance(swiglu, SwiGLU.Config)
    assert swiglu.act is gelu
    assert not swiglu.gate
    assert isinstance(swiglu.middle, Dropout.Config)
    assert swiglu.middle.p == 0.1
    assert isinstance(residual, Dropout.Config)
    assert residual.p == 0.1
    state = model.state_dict()
    input = torch.randn(2, 3, 6)
    hidden = torch.nn.functional.gelu(
        torch.nn.functional.linear(
            input,
            state["0.up_proj.weight"],
            state["0.up_proj.bias"],
        ),
    )
    expected = torch.nn.functional.linear(
        hidden,
        state["0.down_proj.weight"],
        state["0.down_proj.bias"],
    )
    assert torch.allclose(model(input), expected, atol=1e-6)


def test_residual_width_reaches_the_kernel_and_is_read_back_from_it() -> None:
    pushed = PeakAttention.Config()
    pushed.channels_out = 8
    pushed = pushed.copy_tree().finalize()
    assert pushed.channels_in == pushed.attention.channels_in == pushed.drop.channels_in
    assert pushed.attention.channels_out == 8
    read = PeakAttention.Config()
    read.attention.channels_in = 6
    read = read.copy_tree().finalize()
    assert read.channels_in == read.channels_out == read.drop.channels_in == 6


def test_attention_trace_placement_and_reset_cover_the_complete_branch() -> None:
    config = PeakAttention.Config()
    config.attention.channels_in = 6
    config.attention.num_heads = 2
    attention = config.make()
    expected = attention.attention.proj_qkv.weight.clone()
    attention.reset_parameters()
    assert not torch.equal(attention.attention.proj_qkv.weight, expected)
    states = torch.randn(4, 5, 6, requires_grad=True)
    params = sum(p.numel() for p in attention.parameters())
    assert cost(config, states).params == params
    assert_forward_placed(attention, states)


def test_attention_uses_the_injected_kernel_before_the_real_output_affine() -> None:
    config = PeakAttention.Config()
    config.attention.channels_in = 8
    config.attention.num_heads = 2
    config.attention.attn_kernel = InlineConfig(_ZeroAttention)
    attention = config.make().eval()
    values = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8) / 17
    assert attention.attention.proj_out.bias is not None
    assert torch.equal(
        attention(values),
        attention.attention.proj_out.bias.expand_as(values),
    )


@pytest.mark.parametrize("heads", [0, 5])
def test_invalid_head_geometry_fails_before_projection_allocation(heads: int) -> None:
    config = PeakAttention.Config()
    config.attention.channels_in = 6
    config.attention.num_heads = heads
    with pytest.raises(ValueError, match="num_heads"):
        config.make()


class _ZeroAttention(nn.Module):
    @override
    def forward(self, q: Tensor, k: Tensor, v: Tensor, **kwargs: object) -> Tensor:
        del k, v, kwargs
        return torch.zeros_like(q)


def test_fpnet_heads_default_to_the_released_ungated_gelu_geometry() -> None:
    config = FPNet.Config()
    # SwiGLU.Config.finalize would round 4 * 65 up to 512, off either released width.
    config.head.channels_in = config.head_elements.channels_in = 65
    config.head.channels_out = 3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        fingerprints = config.head.make()
        elements = config.head_elements.make().eval()
    assert fingerprints.up_proj.weight.shape == (2_048, 65)
    assert isinstance(fingerprints.middle, Dropout)
    assert fingerprints.middle.p == 0.1
    assert elements.up_proj.weight.shape == (256, 65)
    assert elements.down_proj.weight.shape == (10, 256)
    assert elements.middle is None
    for projection, fan_in in ((elements.up_proj, 65), (elements.down_proj, 256)):
        assert projection.bias is not None
        assert 0 < projection.bias.abs().max() <= fan_in**-0.5
    features = torch.randn(2, 65)
    assert torch.equal(
        elements(features),
        elements.down_proj(functional.gelu(elements.up_proj(features))),
    )


def test_dreams_heads_default_to_the_released_hidden_widths() -> None:
    config = DreamsFP.Config()
    for head, hidden in (
        (config.condition, 256),
        (config.head, 2_048),
        (config.elements, 256),
    ):
        head.channels_in = 3
        head.channels_out = 5
        first = head.make()[0]
        assert isinstance(first, Linear)
        assert first.weight.shape == (hidden, 3)


@pytest.mark.parametrize("factory", [feed_forward, fragment_feed_forward])
def test_block_feed_forwards_keep_an_unrounded_hidden_width(
    factory: Callable[[], Sequential.Config],
) -> None:
    config = factory()
    assert isinstance(config.elements, list)
    swiglu = config.elements[0]
    assert isinstance(swiglu, SwiGLU.Config)
    swiglu.channels_in = 3
    swiglu.expansion = 3.5
    assert swiglu.make().up_proj.weight.shape == (11, 3)


def test_released_swiglu_keeps_default_draws_and_an_unrounded_hidden_width() -> None:
    config = released_swiglu()
    config.channels_in = 3
    config.expansion = 3.5
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = config.make()
    assert model.up_proj.weight.shape == (11, 3)
    assert model.down_proj.weight.shape == (3, 11)
    assert 0 < model.up_proj.weight.abs().max() <= 3**-0.5
    assert 0 < model.down_proj.weight.abs().max() <= 11**-0.5


@pytest.mark.parametrize(
    ("owner", "steps"),
    [(GraphIntensity.Config, 4), (GraphGenerator.Config, 6)],
)
def test_released_message_networks_reach_exactly_their_step_count(
    owner: type[GraphIntensity.Config | GraphGenerator.Config],
    steps: int,
) -> None:
    """A change at the head of a directed chain moves one bond per step."""
    config = owner().encoder.messages
    config.channels_hidden = 3
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = config.make()
    nodes = steps + 2
    chain = torch.arange(nodes - 1)
    graph = GraphBatch(
        source=chain,
        destination=chain + 1,
        edge_type=chain.remainder(4),
        node_counts=torch.tensor([nodes]),
        edge_type_counts=count_edge_types(chain.remainder(4)),
    )
    features = torch.ones(nodes, 3)
    moved_head = features.clone()
    moved_head[0] = 2.0
    changed = (model(graph, features) != model(graph, moved_head)).any(dim=-1)
    assert changed.tolist() == [True] * (steps + 1) + [False]


def test_released_factories_carry_the_released_geometry_on_their_own() -> None:
    graph = released_graphormer()
    assert (graph.channels_hidden, graph.heads, graph.num_layers) == (256, 8, 5)
    messages = released_ggnn()
    assert (messages.channels_hidden, messages.num_layers) == (256, 4)
    deeper = intensity_ggnn()
    assert (deeper.channels_hidden, deeper.num_layers) == (256, 6)


def test_glacier_root_defaults_to_the_released_graphormer_geometry() -> None:
    root = Glacier.Config().root
    root.channels_in = 7
    root.channels_hidden = 6
    root.heads = 2
    model = root.make()
    assert len(model.blocks) == 5
    assert model.degree.weight.shape == (8, 6)
    assert model.spatial.weight.shape == (1_025, 2)
    assert model.edge.weight.shape == (2, 28)
    assert model.distance.weight.shape == (10 * 2 * 2, 1)
    # Graphormer.attention_bias adds the graph token to both square node axes.
    bias = torch.zeros(3, 5, 5)
    # Graphormer.attention_bias reads one distance per ordered node pair.
    spatial = torch.ones(3, 4, 4, dtype=torch.long)
    # Eleven hops of bond features per node pair: one more than is retained.
    paths = torch.randn(3, 4, 4, 11, 28)
    assert torch.equal(
        model.attention_bias(bias, spatial, paths),
        model.attention_bias(bias, spatial, paths[..., :10, :]),
    )


def test_only_the_physical_tables_are_frozen() -> None:
    shared = {
        "broken",
        "conditions.adduct",
        "conditions.collision_denominators",
        "conditions.collision_missing",
        "conditions.instrument",
        "formula.table",
    }
    generator, intensity = (
        {
            name
            for name, parameter in model.named_parameters()
            if not parameter.requires_grad
        }
        for model in (tiny_generator().make(), tiny_intensity().make())
    )
    assert generator == shared
    assert intensity == shared | {"boundaries"}


def test_packed_attention_keeps_the_stock_multihead_state() -> None:
    config = PackedAttention.Config()
    config.projections.channels_in = 6
    config.projections.num_heads = 2
    assert isinstance(config.projections.proj_qkv, Linear.Config)
    config.projections.proj_qkv.init_bias = nn.init.ones_
    attention = config.make()
    assert attention.head_dim == 3
    # Torch reads the three split matrices by name, absent when one is packed.
    assert [
        attention._parameters[name]
        for name in ("q_proj_weight", "k_proj_weight", "v_proj_weight")
    ] == [None, None, None]
    assert attention.in_proj_bias is not None
    assert torch.equal(attention.in_proj_bias, torch.zeros(3 * 6))


def test_glacier_makes_every_index_on_the_device_of_its_batch() -> None:
    """A meta default would capture any tensor made without naming a device."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = tiny_glacier().make().eval()
    expected = glacier_inference(model, prepared_batch())
    batch = prepared_batch()
    with torch.device("meta"):
        actual = glacier_inference(model, batch)
    # Torch's encoder takes its slower layer path under a meta default, so the
    # spectrum agrees to rounding and not to the bit.
    torch.testing.assert_close(
        actual["inten_pred_end_to_end"]["output"],
        expected["inten_pred_end_to_end"]["output"],
    )
    assert torch.equal(
        actual["frags_pred"]["fragments"],
        expected["frags_pred"]["fragments"],
    )

    def run(module: nn.Module, tensors: tuple[Tensor, ...]) -> Tensor:
        assert isinstance(module, Glacier)
        output = module(_rebuilt(batch, iter(tensors)))
        return output["inten_pred_end_to_end"]["output"]

    assert_forward_placed(
        model,
        _batch_tensors(batch),
        run,
        unchecked=Unchecked(
            operation="aten::_local_scalar_dense",
            reason="Breakpoints.select sizes its top-k by the largest cardinality.",
        ),
    )


def test_intensities_place_each_unbroken_fragment_at_its_adduct_mass() -> None:
    """Massless fragments without hydrogens or broken bonds, one atom each.

    Every fragment's mass is then its adduct offset plus the hydrogen shift,
    kept where positive, and only the unshifted position is permitted.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = tiny_glacier().make().eval()
        # Glacier.intensities reads one root token per molecule.
        root = torch.randn(3, 1, 4)
        atoms = torch.randn(3, 6, 4)
    counts = torch.tensor([1, 5, 2])
    masks = torch.zeros(8, 6, dtype=torch.bool)
    masks[torch.arange(8), torch.arange(8).remainder(4)] = True
    chemistry = {
        "root_forms": torch.full((3, 2), 2),
        "atom_forms": torch.ones(15, 2, dtype=torch.long),
        "atom_counts": torch.tensor([6, 4, 5]),
        "atom_hs": torch.zeros(3, 6, dtype=torch.long),
        "total_hs": torch.zeros(3, dtype=torch.long),
        # Glacier.intensities reads one bond per ordered atom pair.
        "adjacency": torch.zeros(3, 6, 6),
        "adduct_shifts": torch.full((3, 2), 0.5),
        "masses": torch.zeros(3, 6),
    }
    with torch.device("meta"), torch.inference_mode():
        spectrum = model.intensities(
            root=root,
            atoms=atoms,
            masks=masks,
            counts=counts,
            **chemistry,
        )
    # Five padded fragments, two ion groups and seven hydrogen shifts.
    mass, values = spectrum.reshape(3, 5, 2, 7, 2).unbind(-1)
    shifts = torch.arange(-3, 4) * SIMULATOR_HYDROGEN_MASS + 0.5
    torch.testing.assert_close(mass, shifts.clamp(min=0).expand(3, 5, 2, 7))
    real = torch.arange(5)[None, :] < counts[:, None]
    unshifted = torch.arange(7) == 3
    assert torch.equal(
        values != 0,
        (real[:, :, None, None] & unshifted).expand_as(mass),
    )


def test_packed_rows_scatter_into_zero_padded_segments_in_encounter_order() -> None:
    features = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
    padded = pad_atoms(features, torch.tensor([2, 1]))
    assert padded.shape == (2, 2, 2)
    assert padded.tolist() == [[[1, 2], [3, 4]], [[5, 6], [0, 0]]]


def test_padding_stays_on_the_features_device_whatever_the_default() -> None:
    """A meta default moves only what is made without naming the features' device."""
    features = torch.arange(1, 7, dtype=torch.float32).reshape(3, 2)
    counts = torch.tensor([2, 1])
    with torch.device("meta"):
        padded = pad_atoms(features, counts)
    assert padded.device == features.device
    assert padded.tolist() == [[[1, 2], [3, 4]], [[5, 6], [0, 0]]]


def test_dreams_spectra_rank_peaks_shift_negative_mode_and_pad_to_the_cap() -> None:
    with torch.random.fork_rng(devices=[]):
        model = tiny_dreams().make()
    spectrum = model.prepare_spectrum(
        torch.tensor([[50.0, 30.0], [-1.0, 40.0], [20.0, 60.0], [70.0, 10.0]]),
        intensity=torch.tensor([[0.5, 1.0], [0.9, 0.6], [0.4, 0.8], [0.0, 0.3]]),
        pad=torch.tensor(
            [[False, False], [False, False], [False, True], [False, False]],
        ),
        precursor=torch.tensor([100.0, 200.0, 150.0, 120.0]),
        mode=torch.tensor([-1.0, 1.0, -1.0, 0.0]),
    )
    assert spectrum.shape == (4, 5, 2)
    shift = 2 * 1.007276467
    masses = [
        [100.0 + shift, 30.0 + shift, 50.0 + shift, 0.0, 0.0],
        [200.0, 40.0, 0.0, 0.0, 0.0],
        [150.0 + shift, 20.0 + shift, 0.0, 0.0, 0.0],
        [120.0, 10.0, 0.0, 0.0, 0.0],
    ]
    assert spectrum[..., 0].tolist() == [pytest.approx(row, abs=1e-4) for row in masses]
    intensities = [
        [1.1, 1.0, 0.5**2 / 1.0**2, 0.0, 0.0],
        [1.1, 1.0, 0.0, 0.0, 0.0],
        [1.1, 1.0, 0.0, 0.0, 0.0],
        [1.1, 1.0, 0.0, 0.0, 0.0],
    ]
    assert spectrum[..., 1].tolist() == [pytest.approx(row) for row in intensities]


def _batch_tensors(batch: DataclassInstance) -> tuple[Tensor, ...]:
    """Flatten a batch, nested batches included, to its tensors in field order."""
    tensors: list[Tensor] = []
    for field in fields(batch):
        value = cast(object, getattr(batch, field.name))
        if isinstance(value, Tensor):
            tensors.append(value)
        elif is_dataclass(value) and not isinstance(value, type):
            tensors.extend(_batch_tensors(value))
    return tuple(tensors)


def _rebuilt[B: DataclassInstance](template: B, tensors: Iterator[Tensor]) -> B:
    """Replace each tensor of ``template``, in field order, by the next of ``tensors``."""
    changes: dict[str, object] = {}
    for field in fields(template):
        value = cast(object, getattr(template, field.name))
        if isinstance(value, Tensor):
            changes[field.name] = next(tensors)
        elif is_dataclass(value) and not isinstance(value, type):
            changes[field.name] = _rebuilt(value, tensors)
    return replace(template, **changes)


if __name__ == "__main__":
    from priml.lib.testing.runner import test_main

    test_main(__file__)
